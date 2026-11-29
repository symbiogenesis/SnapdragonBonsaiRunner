//! Cargo owns target discovery; bounded Rustfmt workers only split its check call.

use std::ffi::OsString;
use std::path::Path;
#[cfg(windows)]
use std::path::PathBuf;

use crate::Result;

pub(super) const IMAGE: &str = "BONSAI_PUSH_RUSTFMT_IMAGE";
#[cfg(windows)]
pub(super) const BUDGET: &str = "BONSAI_PUSH_RUSTFMT_MILLISECONDS";

pub(super) fn selected(arguments: &[OsString]) -> bool {
    std::env::var_os(IMAGE).is_some()
        && arguments
            .first()
            .is_some_and(|argument| Path::new(argument).is_absolute())
}

#[cfg(windows)]
pub(super) fn toolchain(root: &Path) -> Result<String> {
    let channel = crate::impact::workspace::pinned_toolchain_channel(root).map_err(|error| {
        if error == "Toolchain pin requires a dated nightly channel." {
            "Push formatting requires the outgoing source's dated compiler pin.".into()
        } else {
            error
        }
    })?;
    Ok(format!("{channel}-aarch64-pc-windows-msvc"))
}

#[cfg(any(windows, test))]
fn handoff(arguments: &[OsString]) -> Result<(&[OsString], &[OsString])> {
    let suffix = arguments
        .len()
        .checked_sub(3)
        .filter(|count| (1..=4096).contains(count))
        .ok_or("Invalid Cargo Rustfmt check handoff.")?;
    let (roots, flags) = arguments.split_at(suffix);
    if flags[0] != "--edition"
        || !matches!(flags[1].to_str(), Some("2015" | "2018" | "2021" | "2024"))
        || flags[2] != "--check"
        || roots
            .iter()
            .any(|argument| !Path::new(argument).is_absolute())
    {
        return Err("Unsupported Cargo Rustfmt check handoff; no input was skipped.".into());
    }
    Ok((roots, flags))
}

#[cfg(any(windows, test))]
fn groups(roots: &[OsString], flags: &[OsString], workers: usize) -> Vec<Vec<OsString>> {
    let count = workers.clamp(1, 4).min(roots.len());
    let mut grouped = vec![Vec::new(); count];
    for (index, argument) in roots.iter().enumerate() {
        grouped[index % count].push(argument.clone());
    }
    for group in &mut grouped {
        group.extend_from_slice(flags);
    }
    grouped
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    #[cfg(windows)]
    {
        let image = std::env::var_os(IMAGE).ok_or("Missing native Rustfmt image.")?;
        let milliseconds = std::env::var(BUDGET)
            .map_err(|error| error.to_string())?
            .parse::<u64>()
            .map_err(|error| error.to_string())?;
        execute(&PathBuf::from(image), arguments, milliseconds)
    }
    #[cfg(not(windows))]
    {
        let _ = arguments;
        Err("Native push formatting requires Windows ARM64.".into())
    }
}

#[cfg(windows)]
fn execute(image: &Path, arguments: &[OsString], milliseconds: u64) -> Result<String> {
    use std::collections::BTreeMap;
    use std::fs;
    use std::io::Write as _;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};

    const MAX_OUTPUT: u64 = 4 * 1024 * 1024;
    let started = Instant::now();
    if !cfg!(target_arch = "aarch64")
        || !image.is_absolute()
        || !image.is_file()
        || image
            .file_name()
            .is_none_or(|name| !name.eq_ignore_ascii_case("rustfmt.exe"))
        || !(6000..=270_000).contains(&milliseconds)
    {
        return Err("Invalid native Rustfmt image or remaining allowance.".into());
    }
    let (roots, flags) = handoff(arguments)?;
    let work_limit = Duration::from_millis(milliseconds - 5000);
    let temporary = super::push_sanity::canonical_path(std::env::temp_dir())?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| error.to_string())?
        .as_nanos();
    let directory = temporary.join(format!("bonsai-push-format-{}-{nonce}", std::process::id()));
    let working = super::push_sanity::canonical_path(
        std::env::current_dir().map_err(|error| error.to_string())?,
    )?;
    // Preserve Rustfmt's single-session ordering for external targets or local
    // configuration overrides. The normal workspace shares its root config.
    let workers = if shared_configuration(roots, &working) {
        std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
    } else {
        1
    };
    let groups = groups(roots, flags, workers);
    fs::create_dir(&directory).map_err(|error| error.to_string())?;
    let mut jobs = Vec::<(OwnedProcess, PathBuf, PathBuf, Option<u32>)>::new();
    let result: Result<()> = (|| {
        for (number, arguments) in groups.iter().enumerate() {
            if started.elapsed() >= work_limit {
                return Err("Native Rustfmt startup exhausted its remaining allowance.".into());
            }
            let stdout = directory.join(format!("{number}.stdout"));
            let stderr = directory.join(format!("{number}.stderr"));
            let child = OwnedProcess::start_tool(&ToolProcessSpec {
                executable: image.into(),
                arguments: arguments.clone(),
                working_directory: working.clone(),
                stdout: stdout.clone(),
                stderr: stderr.clone(),
                environment: BTreeMap::new(),
            })
            .map_err(|error| format!("Cannot start native Rustfmt: {error}"))?;
            jobs.push((child, stdout, stderr, None));
        }
        loop {
            let total = jobs.iter().try_fold(0_u64, |sum, (_, stdout, stderr, _)| {
                let bytes = fs::metadata(stdout)
                    .and_then(|output| {
                        fs::metadata(stderr).map(|errors| output.len().saturating_add(errors.len()))
                    })
                    .map_err(|error| error.to_string())?;
                sum.checked_add(bytes)
                    .ok_or_else(|| "Rustfmt output length overflow.".to_owned())
            })?;
            if started.elapsed() >= work_limit || total > MAX_OUTPUT {
                return Err("Native Rustfmt exceeded its shared allowance or output bound.".into());
            }
            for (child, _, _, code) in &mut jobs {
                if code.is_none() {
                    *code = child.try_wait().map_err(|error| error.to_string())?;
                }
            }
            if jobs
                .iter()
                .any(|(_, _, _, code)| code.is_some_and(|code| code != 0))
                || jobs.iter().all(|(_, _, _, code)| code.is_some())
            {
                return Ok(());
            }
            let wait = work_limit
                .saturating_sub(started.elapsed())
                .min(Duration::from_millis(25));
            if let Some((child, _, _, code)) =
                jobs.iter_mut().find(|(_, _, _, code)| code.is_none())
            {
                *code = child
                    .wait_for_exit(wait)
                    .map_err(|error| error.to_string())?;
            }
        }
    })();
    let cleanup_started = Instant::now();
    let mut cleanup = Ok(());
    for (child, _, _, _) in &jobs {
        let stop = Duration::from_secs(5)
            .checked_sub(cleanup_started.elapsed())
            .filter(|remaining| !remaining.is_zero())
            .ok_or_else(|| "Native Rustfmt cleanup reserve exhausted.".to_owned())
            .and_then(|remaining| child.stop(remaining).map_err(|error| error.to_string()));
        if let Err(error) = stop {
            cleanup = Err(error);
        }
    }
    let output: Result<String> = (|| {
        match (result, cleanup) {
            (Err(error), Err(cleanup)) => {
                return Err(format!("{error}; cleanup also failed: {cleanup}"));
            }
            (Err(error), Ok(())) | (Ok(()), Err(error)) => return Err(error),
            (Ok(()), Ok(())) => {}
        }
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        for (_, output, errors, _) in &jobs {
            if fs::metadata(output)
                .map_err(|error| error.to_string())?
                .len()
                .saturating_add(
                    fs::metadata(errors)
                        .map_err(|error| error.to_string())?
                        .len(),
                )
                > MAX_OUTPUT
            {
                return Err("Native Rustfmt exceeded its final output bound.".into());
            }
            stdout.extend(fs::read(output).map_err(|error| error.to_string())?);
            stderr.extend(fs::read(errors).map_err(|error| error.to_string())?);
            if stdout.len().saturating_add(stderr.len())
                > usize::try_from(MAX_OUTPUT).map_err(|error| error.to_string())?
            {
                return Err("Native Rustfmt exceeded its final output bound.".into());
            }
        }
        std::io::stderr()
            .lock()
            .write_all(&stderr)
            .map_err(|error| error.to_string())?;
        if jobs
            .iter()
            .any(|(_, _, _, code)| code.is_some_and(|code| code != 0))
        {
            return Err(format!(
                "Native Rustfmt rejected an outgoing target.\n{}",
                String::from_utf8_lossy(&stdout)
            ));
        }
        String::from_utf8(stdout).map_err(|error| error.to_string())
    })();
    let directory_cleanup = cleanup_temp_directory(&temporary, &directory, jobs);
    combine_format_result(output, directory_cleanup)
}

#[cfg(any(windows, test))]
fn retry_remove_dir_with(
    delays_ms: &[u64],
    mut remove: impl FnMut() -> std::io::Result<()>,
) -> std::io::Result<()> {
    for &delay_ms in delays_ms {
        match remove() {
            Ok(()) => return Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error)
                if error.kind() == std::io::ErrorKind::PermissionDenied
                    || matches!(error.raw_os_error(), Some(5 | 32 | 33 | 145)) =>
            {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
            }
            Err(error) => return Err(error),
        }
    }
    match remove() {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

#[cfg(any(windows, test))]
fn cleanup_temp_directory<J>(temporary: &Path, directory: &Path, jobs: J) -> Result<()> {
    if directory.parent() != Some(temporary) {
        return Err("Native Rustfmt cleanup escaped temporary storage.".to_owned());
    }
    // Drop remaining OwnedProcess/Job handles before directory removal so any
    // unstopped workers terminate and release log handles on Windows.
    drop(jobs);
    retry_remove_dir_with(&[10_u64, 25, 50, 100], || {
        std::fs::remove_dir_all(directory)
    })
    .map_err(|error| format!("Native Rustfmt cleanup failed: {error}"))
}

#[cfg(any(windows, test))]
fn combine_format_result(output: Result<String>, cleanup: Result<()>) -> Result<String> {
    match (output, cleanup) {
        (Ok(text), Ok(())) => Ok(text),
        (Err(primary), Ok(())) => Err(primary),
        (Ok(_), Err(cleanup_err)) => Err(cleanup_err),
        (Err(primary), Err(cleanup_err)) => Err(format!("{primary}; {cleanup_err}")),
    }
}

#[cfg(windows)]
fn shared_configuration(roots: &[OsString], working: &Path) -> bool {
    let mut clean_dirs = std::collections::BTreeSet::new();
    roots.iter().all(|argument| {
        let Ok(root) = super::push_sanity::canonical_path(PathBuf::from(argument)) else {
            return false;
        };
        if !root.starts_with(working) {
            return false;
        }
        for parent in root
            .ancestors()
            .skip(1)
            .take_while(|parent| *parent != working)
        {
            if !clean_dirs.contains(parent) {
                if ["rustfmt.toml", ".rustfmt.toml"]
                    .iter()
                    .any(|name| parent.join(name).is_file())
                {
                    return false;
                }
                clean_dirs.insert(parent.to_path_buf());
            }
        }
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_format_covers_every_cargo_root_with_identical_flags() -> Result<()> {
        let roots: Vec<_> = (0..11)
            .map(|index| {
                std::env::temp_dir()
                    .join(format!("root {index}.rs"))
                    .into_os_string()
            })
            .collect();
        let mut arguments = roots.clone();
        arguments.extend(["--edition".into(), "2024".into(), "--check".into()]);
        let (inputs, flags) = handoff(&arguments)?;
        let planned = groups(inputs, flags, 12);
        assert_eq!(planned.len(), 4);
        let mut observed = Vec::new();
        for group in planned {
            assert_eq!(&group[group.len() - 3..], &arguments[roots.len()..]);
            observed.extend_from_slice(&group[..group.len() - 3]);
        }
        observed.sort();
        let mut expected = roots;
        expected.sort();
        assert_eq!(observed, expected);
        for option in ["--emit=files", "--skip-children", "--help"] {
            let mut poisoned = arguments.clone();
            poisoned.push(option.into());
            assert!(handoff(&poisoned).is_err());
        }
        assert!(handoff(&arguments[..1]).is_err());
        assert!(
            handoff(&[
                "relative.rs".into(),
                "--edition".into(),
                "2024".into(),
                "--check".into()
            ])
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn cleanup_temp_directory_rejects_escape_and_retries_transient_errors() -> Result<()> {
        let err = cleanup_temp_directory(Path::new("C:/temp/a"), Path::new("C:/temp/b/c"), ())
            .err()
            .ok_or("expected escape error")?;
        assert!(err.contains("escaped temporary storage"));

        for code in [5_i32, 32, 33, 145] {
            let mut attempts = 0_usize;
            retry_remove_dir_with(&[1, 1], || {
                attempts += 1;
                if attempts < 3 {
                    Err(std::io::Error::from_raw_os_error(code))
                } else {
                    Ok(())
                }
            })
            .map_err(|e| e.to_string())?;
            assert_eq!(attempts, 3);
        }

        let mut nf_attempts = 0_usize;
        retry_remove_dir_with(&[1], || {
            nf_attempts += 1;
            Err(std::io::Error::from(std::io::ErrorKind::NotFound))
        })
        .map_err(|e| e.to_string())?;
        assert_eq!(nf_attempts, 1);

        let mut perm_attempts = 0_usize;
        assert!(
            retry_remove_dir_with(&[1, 1], || {
                perm_attempts += 1;
                Err(std::io::Error::from(std::io::ErrorKind::InvalidInput))
            })
            .is_err()
        );
        assert_eq!(perm_attempts, 1);
        Ok(())
    }

    #[test]
    fn combine_format_result_preserves_primary_error_across_cleanup_failure() {
        assert_eq!(
            combine_format_result(Ok("formatted".into()), Ok(())),
            Ok("formatted".into())
        );
        assert_eq!(
            combine_format_result(Err("primary".into()), Ok(())),
            Err("primary".into())
        );
        assert_eq!(
            combine_format_result(Ok("formatted".into()), Err("cleanup".into())),
            Err("cleanup".into())
        );
        assert_eq!(
            combine_format_result(Err("primary".into()), Err("cleanup".into())),
            Err("primary; cleanup".into())
        );
    }
}
