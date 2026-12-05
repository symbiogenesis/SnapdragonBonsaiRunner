//! Bounded compiler/tool execution with inherited Windows profile settings.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Private startup modules expose only a crate-local implementation API."
)]

use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    fs::{self, File, OpenOptions},
    io::{Read as _, Write as _},
    path::{Path, PathBuf},
    string::FromUtf8Error,
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[cfg(not(windows))]
use std::process::{Child, Command, Stdio};

#[cfg(windows)]
use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};

use bonsai_artifacts::validate_external_path;

const MAX_OUTPUT: u64 = 16 * 1024 * 1024;
static SERIAL: AtomicU64 = AtomicU64::new(0);

pub(crate) struct ProcessOutput {
    pub(crate) stdout: String,
    pub(crate) stderr: String,
    pub(crate) code: u32,
    #[cfg(windows)]
    pub(crate) elapsed_through_owned_exit: Duration,
}

impl ProcessOutput {
    pub(crate) fn failure_summary(&self) -> String {
        format!(
            "exit code {} (0x{:08X}); stdout: {}; stderr: {}",
            self.code,
            self.code,
            capture_summary(&self.stdout),
            capture_summary(&self.stderr),
        )
    }
}

fn capture_summary(text: &str) -> String {
    // Tool output can contain inherited environment values. Returned errors may
    // reach presentation or receipts; leave raw bytes in their local capture.
    if text.is_empty() {
        return "<empty>".into();
    }
    let classification = if text.trim().is_empty() {
        "whitespace-only; "
    } else {
        ""
    };
    format!("{classification}{} captured bytes; see log", text.len())
}

pub(crate) fn unique() -> String {
    format!(
        "{}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    )
}

fn github_release_context(value: impl Fn(&str) -> String) -> bool {
    value("BONSAI_RELEASE_BUILD") == "true"
        && value("RUNNER_ENVIRONMENT") == "github-hosted"
        && value("RUNNER_OS") == "Windows"
        && crate::ci_context::is_main_arm64(|name| Some(value(name)))
        && crate::ci_context::repository().is_some_and(|repository| {
            value("GITHUB_WORKFLOW_REF")
                .strip_prefix(repository)
                .is_some_and(|suffix| suffix == "/.github/workflows/release.yml@refs/heads/main")
        })
}

// Only build/preparation callers opt in. HTTP, model and teardown deadlines keep
// their ordinary bounds, even when running inside the release workflow.
pub(crate) fn build_timeout(ordinary: Duration) -> Duration {
    if github_release_build() {
        Duration::ZERO
    } else {
        ordinary
    }
}

/// Identify only the explicit hosted Windows ARM64 release build context.
fn github_release_build() -> bool {
    github_release_context(|name| std::env::var(name).unwrap_or_default())
}

pub(crate) fn resolve(executable: &OsStr) -> crate::Result<PathBuf> {
    let path = Path::new(executable);
    if path.is_absolute() {
        return path
            .is_file()
            .then(|| native_path(path))
            .ok_or_else(|| "Required executable is missing.".into());
    }
    if path.components().count() != 1 {
        return Err("Executable must be absolute or a single PATH name.".into());
    }
    let search = std::env::var_os("PATH").ok_or("PATH is unavailable.")?;
    for directory in std::env::split_paths(&search) {
        if !directory.is_absolute() {
            continue;
        }
        let candidate = directory.join(executable);
        if candidate.is_file() {
            return Ok(native_path(&candidate));
        }
    }
    Err(format!(
        "Required executable is missing from PATH: {}",
        executable.to_string_lossy()
    ))
}

fn native_path(path: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::{OsStrExt as _, OsStringExt as _};
        // CMD parses a slash in argv[0] as a switch even though CreateProcess
        // accepts it as a path separator. Preserve every other UTF-16 unit.
        let units: Vec<_> = path
            .as_os_str()
            .encode_wide()
            .map(|unit| if unit == 47 { 92 } else { unit })
            .collect();
        PathBuf::from(OsString::from_wide(&units))
    }
    #[cfg(not(windows))]
    {
        path.to_owned()
    }
}

struct ChildGuard {
    #[cfg(windows)]
    child: OwnedProcess,
    #[cfg(not(windows))]
    child: Child,
    cleanup: CleanupState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CleanupState {
    Pending,
    Confirmed,
    Unconfirmed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExitPolicy {
    StopDescendants,
    RejectSurvivors,
}

impl ChildGuard {
    #[cfg_attr(
        windows,
        expect(
            clippy::needless_pass_by_ref_mut,
            reason = "The non-Windows std::process::Child wait API requires a mutable borrow."
        )
    )]
    fn try_wait(&mut self) -> crate::Result<Option<u32>> {
        #[cfg(windows)]
        {
            self.child.try_wait().map_err(|error| error.to_string())
        }
        #[cfg(not(windows))]
        {
            self.child
                .try_wait()
                .map(|status| {
                    status.map(|status| {
                        status
                            .code()
                            .map_or(1, |code| u32::from_ne_bytes(code.to_ne_bytes()))
                    })
                })
                .map_err(|error| error.to_string())
        }
    }

    fn stop(&mut self) -> crate::Result<()> {
        let child = &mut self.child;
        cleanup_once(&mut self.cleanup, || {
            #[cfg(windows)]
            {
                child
                    .stop(Duration::from_secs(5))
                    .map_err(|error| error.to_string())
            }
            #[cfg(not(windows))]
            {
                let _ = child.kill();
                child.wait().map(|_| ()).map_err(|error| error.to_string())
            }
        })
    }

    fn stop_after_exit(&mut self, policy: ExitPolicy) -> crate::Result<Option<(u32, String)>> {
        // A successful compiler root can exit just before its normal children.
        // Retain ownership through a short grace, then terminate the complete
        // tree and report any surviving members as a failed tool invocation.
        #[cfg(windows)]
        let survivors = if policy == ExitPolicy::RejectSurvivors {
            let grace = Instant::now();
            loop {
                let active = self
                    .child
                    .active_processes()
                    .map_err(|error| error.to_string())?;
                if active == 0 {
                    break None;
                }
                if grace.elapsed() >= Duration::from_millis(250) {
                    break Some((active, self.child.surviving_member_observations(active)));
                }
                thread::sleep(poll_step(grace.elapsed(), Duration::from_millis(10)));
            }
        } else {
            None
        };
        #[cfg(not(windows))]
        let survivors = {
            let _ = policy;
            None
        };
        self.stop()?;
        Ok(survivors)
    }
}

fn cleanup_once(
    state: &mut CleanupState,
    cleanup: impl FnOnce() -> crate::Result<()>,
) -> crate::Result<()> {
    // Mark the allowance spent before calling native code, including a failed
    // natural-root-exit stop. Drop may close the Job but must not renew its wait.
    if *state != CleanupState::Pending {
        return Err("Owned process cleanup allowance was already spent.".into());
    }
    *state = CleanupState::Unconfirmed;
    let result = cleanup();
    if result.is_ok() {
        *state = CleanupState::Confirmed;
    }
    result
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if self.cleanup == CleanupState::Pending {
            let _ = self.stop();
        }
    }
}

#[cfg(not(windows))]
fn capture(path: &Path) -> crate::Result<File> {
    validate_external_path(path).map_err(|error| error.to_string())?;
    OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| error.to_string())
}

fn text(path: &Path) -> crate::Result<String> {
    let file = File::open(path).map_err(|error| error.to_string())?;
    let length = file
        .metadata()
        .map_err(|error| error.to_string())?
        .len()
        .min(MAX_OUTPUT + 1);
    let mut bytes = Vec::with_capacity(usize::try_from(length).map_err(|error| error.to_string())?);
    file.take(MAX_OUTPUT + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if u64::try_from(bytes.len()).map_err(|error| error.to_string())? > MAX_OUTPUT {
        return Err("Tool output exceeded its bound.".into());
    }
    // Size ordinary completed captures exactly. If the file changed after its
    // metadata read, do not retain a speculative read_to_end growth allocation.
    bytes.shrink_to_fit();
    Ok(decode_text(bytes))
}

fn decode_text(bytes: Vec<u8>) -> String {
    // Tool output is normally UTF-8. Transfer its allocation instead of keeping
    // the capture bytes alive while copying the complete decoded text.
    // Lossy fallback resumes validation after the already validated prefix.
    String::from_utf8(bytes).unwrap_or_else(FromUtf8Error::into_utf8_lossy)
}

fn write_log(log: &Path, output: &ProcessOutput) -> crate::Result<()> {
    let mut file = File::create(log).map_err(|error| error.to_string())?;
    // Keep the established stdout-then-stderr byte order without constructing
    // another allocation as large as both retained streams together.
    file.write_all(output.stdout.as_bytes())
        .and_then(|()| file.write_all(output.stderr.as_bytes()))
        .map_err(|error| error.to_string())
}

fn reject_survivors(
    survivors: Option<(u32, String)>,
    status: u32,
    log: &Path,
) -> crate::Result<()> {
    let Some((survivors, observations)) = survivors else {
        return Ok(());
    };
    let message = format!(
        "Tool root exited with code {status} (0x{status:08X}) and {survivors} surviving owned Job members; descendants were stopped. {observations}"
    );
    OpenOptions::new()
        .append(true)
        .open(log)
        .and_then(|mut file| writeln!(file, "\n{message}"))
        .map_err(|error| error.to_string())?;
    Err(format!("{message} Evidence: {}", log.display()))
}

pub(crate) fn run(
    executable: &OsStr,
    args: &[OsString],
    working: &Path,
    environment: &BTreeMap<String, String>,
    timeout: Duration,
    log: &Path,
) -> crate::Result<ProcessOutput> {
    run_with_checkpoint(
        executable,
        args,
        working,
        environment,
        timeout,
        log,
        crate::startup_cancel::checkpoint,
    )
}

pub(crate) fn run_with_checkpoint(
    executable: &OsStr,
    args: &[OsString],
    working: &Path,
    environment: &BTreeMap<String, String>,
    timeout: Duration,
    log: &Path,
    checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<ProcessOutput> {
    run_owned(
        &RunSpec {
            executable,
            args,
            working,
            environment,
            removed: &[],
            log,
        },
        ExitPolicy::StopDescendants,
        timeout,
        checkpoint,
    )
}

pub(crate) fn run_strict(
    executable: &OsStr,
    args: &[OsString],
    working: &Path,
    environment: &BTreeMap<String, String>,
    timeout: Duration,
    log: &Path,
) -> crate::Result<ProcessOutput> {
    run_strict_with_checkpoint(
        executable,
        args,
        working,
        environment,
        timeout,
        log,
        crate::startup_cancel::checkpoint,
    )
}

pub(crate) fn run_strict_with_checkpoint(
    executable: &OsStr,
    args: &[OsString],
    working: &Path,
    environment: &BTreeMap<String, String>,
    timeout: Duration,
    log: &Path,
    checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<ProcessOutput> {
    run_owned(
        &RunSpec {
            executable,
            args,
            working,
            environment,
            removed: &[],
            log,
        },
        ExitPolicy::RejectSurvivors,
        timeout,
        checkpoint,
    )
}

#[cfg(windows)]
pub(crate) fn run_strict_with_removed(
    executable: &OsStr,
    args: &[OsString],
    working: &Path,
    environment: &BTreeMap<String, String>,
    removed: &[String],
    timeout: Duration,
    log: &Path,
) -> crate::Result<ProcessOutput> {
    run_owned(
        &RunSpec {
            executable,
            args,
            working,
            environment,
            removed,
            log,
        },
        ExitPolicy::RejectSurvivors,
        timeout,
        crate::startup_cancel::checkpoint,
    )
}

struct RunSpec<'a> {
    executable: &'a OsStr,
    args: &'a [OsString],
    working: &'a Path,
    environment: &'a BTreeMap<String, String>,
    removed: &'a [String],
    log: &'a Path,
}

fn write_failure_log(
    log: &Path,
    message: &str,
    status: &crate::Result<Option<u32>>,
    cleanup: &crate::Result<()>,
    stdout: &Path,
    stderr: &Path,
) -> crate::Result<()> {
    // Observe the root before forced teardown. A cleanup termination code must
    // never be presented as the cause of a compiler's original failure.
    let status = match status {
        Ok(Some(code)) => format!("exited-0x{code:08X}"),
        Ok(None) => "running".into(),
        Err(_) => "status-unavailable".into(),
    };
    let cleanup = if cleanup.is_ok() {
        "confirmed"
    } else {
        "unconfirmed"
    };
    fs::write(
        log,
        format!(
            "{message}\nRoot process before cleanup: {status}\nOwned process cleanup: {cleanup}\nstdout: {}\nstderr: {}\n",
            stdout.display(),
            stderr.display()
        ),
    )
    .map_err(|error| error.to_string())
}

fn fail_owned(
    guard: &mut ChildGuard,
    log: &Path,
    message: &str,
    stdout: &Path,
    stderr: &Path,
) -> crate::Result<ProcessOutput> {
    let status = guard.try_wait();
    let cleanup = if guard.cleanup == CleanupState::Confirmed {
        Ok(())
    } else {
        guard.stop()
    };
    let evidence = write_failure_log(log, message, &status, &cleanup, stdout, stderr);
    Err(failure_error(log, message, &cleanup, &evidence))
}

fn failure_error(
    log: &Path,
    message: &str,
    cleanup: &crate::Result<()>,
    evidence: &crate::Result<()>,
) -> String {
    let cleanup = if cleanup.is_ok() {
        ""
    } else {
        " Owned process cleanup could not be confirmed."
    };
    let evidence = if evidence.is_ok() {
        ""
    } else {
        " Failure evidence could not be written."
    };
    format!("{message}{cleanup}{evidence} Evidence: {}", log.display())
}

fn poll_step(elapsed: Duration, max: Duration) -> Duration {
    let step = if elapsed < Duration::from_millis(25) {
        Duration::from_millis(1)
    } else if elapsed < Duration::from_millis(250) {
        Duration::from_millis(5)
    } else {
        max
    };
    step.min(max)
}

fn run_owned(
    spec: &RunSpec<'_>,
    policy: ExitPolicy,
    timeout: Duration,
    checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<ProcessOutput> {
    run_owned_with_timeout(
        spec,
        policy,
        |started| !timeout.is_zero() && started.elapsed() >= timeout,
        checkpoint,
    )
}

fn run_owned_with_timeout(
    spec: &RunSpec<'_>,
    policy: ExitPolicy,
    mut is_timed_out: impl FnMut(Instant) -> bool,
    mut checkpoint: impl FnMut() -> crate::Result<()>,
) -> crate::Result<ProcessOutput> {
    let &RunSpec {
        executable,
        args,
        working,
        environment,
        removed,
        log,
    } = spec;
    checkpoint()?;
    validate_external_path(working).map_err(|error| error.to_string())?;
    validate_external_path(log).map_err(|error| error.to_string())?;
    if !working.is_dir() {
        return Err("Native working directory must exist.".into());
    }
    let serial = unique();
    let stdout_path = log.with_extension(format!("{serial}.stdout"));
    let stderr_path = log.with_extension(format!("{serial}.stderr"));
    let executable = resolve(executable)?;
    checkpoint()?;
    #[cfg(windows)]
    let tool_spec = ToolProcessSpec {
        executable,
        arguments: args.to_vec(),
        working_directory: working.to_owned(),
        stdout: stdout_path.clone(),
        stderr: stderr_path.clone(),
        environment: environment.clone(),
    };
    #[cfg(windows)]
    let before_launch = Instant::now();
    #[cfg(windows)]
    let child = if removed.is_empty() {
        OwnedProcess::start_tool(&tool_spec)
    } else {
        OwnedProcess::start_tool_with_removed(&tool_spec, removed)
    }
    .map_err(|error| error.to_string())?;
    #[cfg(not(windows))]
    let child = {
        let stdout = capture(&stdout_path)?;
        let stderr = capture(&stderr_path)?;
        let mut command = Command::new(&executable);
        command.args(args).current_dir(working);
        for name in removed {
            command.env_remove(name);
        }
        command
            .envs(environment)
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(stderr)
            .spawn()
            .map_err(|error| error.to_string())?
    };
    let mut guard = ChildGuard {
        child,
        cleanup: CleanupState::Pending,
    };
    let started = Instant::now();
    let status = loop {
        if let Err(error) = checkpoint() {
            return fail_owned(&mut guard, log, &error, &stdout_path, &stderr_path);
        }
        if let Some(status) = guard.try_wait()? {
            break status;
        }
        if is_timed_out(started)
            || fs::metadata(&stdout_path)
                .map_err(|error| error.to_string())?
                .len()
                > MAX_OUTPUT
            || fs::metadata(&stderr_path)
                .map_err(|error| error.to_string())?
                .len()
                > MAX_OUTPUT
        {
            return fail_owned(
                &mut guard,
                log,
                "Tool timed out or exceeded its output bound.",
                &stdout_path,
                &stderr_path,
            );
        }
        let wait = poll_step(started.elapsed(), Duration::from_millis(20));
        #[cfg(windows)]
        if policy == ExitPolicy::RejectSurvivors {
            if let Some(status) = guard
                .child
                .wait_for_exit(wait)
                .map_err(|error| error.to_string())?
            {
                break status;
            }
            continue;
        }
        thread::sleep(wait);
    };
    let survivors = match guard.stop_after_exit(policy) {
        Ok(survivors) => survivors,
        Err(error) => return fail_owned(&mut guard, log, &error, &stdout_path, &stderr_path),
    };
    #[cfg(windows)]
    let elapsed_through_owned_exit = before_launch.elapsed();
    if let Err(error) = checkpoint() {
        return fail_owned(&mut guard, log, &error, &stdout_path, &stderr_path);
    }
    let output = ProcessOutput {
        stdout: text(&stdout_path)?,
        stderr: text(&stderr_path)?,
        code: status,
        #[cfg(windows)]
        elapsed_through_owned_exit,
    };
    write_log(log, &output)?;
    reject_survivors(survivors, status, log)?;
    if let Err(error) = checkpoint() {
        return fail_owned(&mut guard, log, &error, &stdout_path, &stderr_path);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    use std::os::windows::process::CommandExt as _;

    #[test]
    fn failed_explicit_cleanup_spends_its_allowance_before_drop() {
        for outcome in [Ok(()), Err("Synthetic native cleanup failure.".into())] {
            let mut cleanup = CleanupState::Pending;
            let mut calls = 0;
            let expected = outcome.clone();
            assert_eq!(
                cleanup_once(&mut cleanup, || {
                    calls += 1;
                    outcome
                }),
                expected
            );
            assert_eq!(
                cleanup,
                if expected.is_ok() {
                    CleanupState::Confirmed
                } else {
                    CleanupState::Unconfirmed
                }
            );
            // This is the same state checked by ChildGuard::drop after a root
            // has exited. A failed native stop cannot grant another wait.
            if cleanup == CleanupState::Pending {
                let _cleanup = cleanup_once(&mut cleanup, || {
                    calls += 1;
                    Ok(())
                });
            }
            assert!(
                cleanup_once(&mut cleanup, || {
                    calls += 1;
                    Ok(())
                })
                .is_err_and(|error| error == "Owned process cleanup allowance was already spent.")
            );
            assert_eq!(calls, 1);
        }
    }

    #[test]
    fn failure_evidence_write_error_preserves_cause_and_unconfirmed_cleanup() -> crate::Result<()> {
        let scratch = std::env::temp_dir().join(format!("Bonsai-Process-Failure-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let status = Ok(None);
        let cleanup = Err("private native cleanup error".into());
        // Writing a file over an existing directory fails independently of
        // device permissions; no process or timing fixture is needed.
        let evidence = write_failure_log(
            &scratch,
            "Original startup cancellation.",
            &status,
            &cleanup,
            &scratch.join("capture.stdout"),
            &scratch.join("capture.stderr"),
        );
        assert!(evidence.is_err());
        let returned = failure_error(
            &scratch,
            "Original startup cancellation.",
            &cleanup,
            &evidence,
        );
        assert!(returned.starts_with("Original startup cancellation."));
        assert!(returned.contains("Owned process cleanup could not be confirmed."));
        assert!(returned.contains("Failure evidence could not be written."));
        assert!(!returned.contains("private native cleanup error"));
        assert!(returned.ends_with(&format!("Evidence: {}", scratch.display())));
        fs::remove_dir(scratch).map_err(|error| error.to_string())
    }

    #[test]
    fn failure_summary_preserves_exit_code_without_copying_capture_contents() {
        let mut output = ProcessOutput {
            stdout: "\u{1f331}private-stdout".into(),
            stderr: " \r\n\t".into(),
            code: 0xc000_0142,
            #[cfg(windows)]
            elapsed_through_owned_exit: Duration::ZERO,
        };
        assert_eq!(
            output.failure_summary(),
            "exit code 3221225794 (0xC0000142); stdout: 18 captured bytes; see log; stderr: whitespace-only; 4 captured bytes; see log"
        );
        output.stdout.clear();
        output.stderr = format!("{}private-stderr", "\u{1f331}".repeat(1024));
        let summary = output.failure_summary();
        assert!(summary.contains("stdout: <empty>"));
        assert!(summary.contains("stderr: 4110 captured bytes; see log"));
        assert!(!summary.contains("private"));
        assert!(!summary.contains('\u{1f331}'));
        assert!(summary.len() < 200);
    }

    #[test]
    fn failure_receipt_keeps_pre_cleanup_exit_and_unknown_status_distinct() -> crate::Result<()> {
        let scratch = std::env::temp_dir().join(format!("Bonsai-Process-Failure-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let log = scratch.join("failure.log");
        let stdout = scratch.join("capture.stdout");
        let stderr = scratch.join("capture.stderr");
        for (status, cleanup, expected) in [
            (
                Ok(Some(0xc000_0142)),
                Ok(()),
                "Root process before cleanup: exited-0xC0000142\nOwned process cleanup: confirmed",
            ),
            (
                Ok(None),
                Ok(()),
                "Root process before cleanup: running\nOwned process cleanup: confirmed",
            ),
            (
                Err("private status error".into()),
                Err("private cleanup error".into()),
                "Root process before cleanup: status-unavailable\nOwned process cleanup: unconfirmed",
            ),
        ] {
            write_failure_log(&log, "Fixed failure.", &status, &cleanup, &stdout, &stderr)?;
            let evidence = fs::read_to_string(&log).map_err(|error| error.to_string())?;
            assert!(evidence.starts_with("Fixed failure.\n"));
            assert!(evidence.contains(expected));
            assert!(!evidence.contains("private"));
            assert!(evidence.contains(&format!("stdout: {}", stdout.display())));
            assert!(evidence.contains(&format!("stderr: {}", stderr.display())));
        }
        fs::remove_file(log).map_err(|error| error.to_string())?;
        fs::remove_dir(scratch).map_err(|error| error.to_string())
    }

    #[test]
    fn build_deadlines_require_the_explicit_exact_hosted_release() {
        let environment = BTreeMap::from([
            ("BONSAI_RELEASE_BUILD", "true"),
            ("GITHUB_ACTIONS", "true"),
            ("RUNNER_ENVIRONMENT", "github-hosted"),
            ("RUNNER_OS", "Windows"),
            ("RUNNER_ARCH", "ARM64"),
            ("GITHUB_REPOSITORY", "symbiogenesis/SnapdragonBonsaiRunner"),
            ("GITHUB_REF", "refs/heads/main"),
            (
                "GITHUB_WORKFLOW_REF",
                "symbiogenesis/SnapdragonBonsaiRunner/.github/workflows/release.yml@refs/heads/main",
            ),
        ]);
        assert!(github_release_context(|name| environment[name].into()));
        for key in environment.keys() {
            assert!(!github_release_context(|name| {
                if name == *key {
                    String::new()
                } else {
                    environment[name].into()
                }
            }));
        }
        assert!(!github_release_context(|_| String::new()));
    }

    #[test]
    fn utf8_capture_reuses_bytes_and_preserves_lossy_fallback() {
        let mut bytes = Vec::with_capacity(1024 * 1024);
        bytes.extend_from_slice("\u{feff}caf\u{e9} \u{1f331}\0\r\n\n".as_bytes());
        let pointer = bytes.as_ptr();
        let capacity = bytes.capacity();
        let decoded = decode_text(bytes);
        assert_eq!(decoded, "\u{feff}caf\u{e9} \u{1f331}\0\r\n\n");
        assert_eq!(decoded.as_ptr(), pointer);
        assert_eq!(decoded.capacity(), capacity);

        for bytes in [
            vec![],
            vec![0xff],
            vec![0xc3, 0x28],
            vec![b'a', 0xf0, 0x9f, b'\n'],
            vec![0xed, 0xa0, 0x80, 0xff, b'z'],
        ] {
            let expected = String::from_utf8_lossy(&bytes).into_owned();
            assert_eq!(decode_text(bytes), expected);
        }
    }

    #[test]
    fn combined_capture_log_preserves_exact_stream_order_and_truncates() -> crate::Result<()> {
        let scratch = std::env::temp_dir().join(format!("Bonsai-Process-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let log = scratch.join("capture.log");
        fs::write(&log, "stale log contents that must disappear")
            .map_err(|error| error.to_string())?;
        let output = ProcessOutput {
            stdout: "\u{feff}caf\u{e9} \u{1f331}\0\r\n".into(),
            stderr: "diagnostic\u{fffd}\n\n".into(),
            code: 7,
            #[cfg(windows)]
            elapsed_through_owned_exit: Duration::ZERO,
        };
        write_log(&log, &output)?;
        let captured = text(&log)?;
        assert_eq!(captured.capacity(), captured.len());
        assert_eq!(
            fs::read(&log).map_err(|error| error.to_string())?,
            "\u{feff}caf\u{e9} \u{1f331}\0\r\ndiagnostic\u{fffd}\n\n".as_bytes()
        );
        write_log(
            &log,
            &ProcessOutput {
                stdout: String::new(),
                stderr: String::new(),
                code: 0,
                #[cfg(windows)]
                elapsed_through_owned_exit: Duration::ZERO,
            },
        )?;
        assert_eq!(
            fs::metadata(&log).map_err(|error| error.to_string())?.len(),
            0
        );
        assert!(write_log(&scratch, &output).is_err());
        fs::remove_file(log).map_err(|error| error.to_string())?;
        fs::remove_dir(scratch).map_err(|error| error.to_string())
    }

    #[test]
    fn relative_native_working_directories_reject_before_spawn() {
        assert!(
            run(
                OsStr::new("missing"),
                &[],
                Path::new("relative"),
                &BTreeMap::new(),
                Duration::ZERO,
                Path::new("relative.log")
            )
            .is_err()
        );
    }

    #[test]
    fn captures_both_streams_and_nonzero_exit() -> crate::Result<()> {
        let scratch = std::env::temp_dir().join(format!("Bonsai-Process-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        #[cfg(windows)]
        let (exe, args) = (
            std::env::var_os("SystemRoot")
                .map(|value| PathBuf::from(value).join("System32/cmd.exe"))
                .ok_or("Missing Windows directory.")?,
            vec![
                "/d".into(),
                "/c".into(),
                "echo output & echo diagnostic 1>&2 & exit /b 7".into(),
            ],
        );
        #[cfg(not(windows))]
        let (exe, args) = (
            PathBuf::from("/bin/sh"),
            vec![
                "-c".into(),
                "printf output; printf diagnostic >&2; exit 7".into(),
            ],
        );
        let result = run(
            exe.as_os_str(),
            &args,
            &scratch,
            &BTreeMap::new(),
            Duration::from_secs(5),
            &scratch.join("capture.log"),
        )?;
        assert_eq!(result.code, 7);
        assert!(result.stdout.contains("output"));
        assert!(result.stderr.contains("diagnostic"));
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn command_batch_path_preserves_spaces() -> crate::Result<()> {
        let scratch =
            std::env::temp_dir().join(format!("Bonsai-Process with spaces & (group)-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let batch = scratch.join("environment with spaces & (group).cmd");
        fs::write(&batch, "@echo batch-output\r\n@exit /b 0\r\n")
            .map_err(|error| error.to_string())?;
        let exe =
            PathBuf::from(std::env::var_os("SystemRoot").ok_or("Missing Windows directory.")?)
                .join("System32/cmd.exe");
        let output = run(
            exe.as_os_str(),
            &["/d".into(), "/c".into(), batch.into_os_string()],
            &scratch,
            &BTreeMap::new(),
            Duration::from_secs(5),
            &scratch.join("batch.log"),
        )?;
        assert_eq!(output.code, 0);
        assert!(output.stdout.contains("batch-output"));
        Ok(())
    }

    #[test]
    fn cancelled_before_spawn_has_no_filesystem_side_effects() -> crate::Result<()> {
        let scratch = std::env::temp_dir().join(format!("Bonsai-Process-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let result = run_with_checkpoint(
            OsStr::new("missing"),
            &[],
            &scratch,
            &BTreeMap::new(),
            Duration::ZERO,
            &scratch.join("not-created.log"),
            || Err("Synthetic caller cancellation.".into()),
        );
        assert!(result.is_err_and(|error| error == "Synthetic caller cancellation."));
        assert_eq!(
            fs::read_dir(&scratch)
                .map_err(|error| error.to_string())?
                .count(),
            0
        );
        Ok(())
    }

    #[cfg(windows)]
    fn process_tree(
        scratch: &Path,
        wait: bool,
    ) -> crate::Result<(PathBuf, Vec<OsString>, PathBuf)> {
        let executable = std::env::current_exe().map_err(|error| error.to_string())?;
        let marker = scratch.join("descendant.txt");
        fs::write(scratch.join("wait-for-descendant"), wait.to_string())
            .map_err(|error| error.to_string())?;
        Ok((
            executable,
            vec![
                "--exact".into(),
                "startup_process::tests::compiler_tree_parent".into(),
                "--ignored".into(),
                "--nocapture".into(),
            ],
            marker,
        ))
    }

    #[cfg(windows)]
    fn compiler_tree_wait() -> std::io::Result<bool> {
        fs::read_to_string("wait-for-descendant")?
            .parse()
            .map_err(std::io::Error::other)
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "subprocess entry point; invoked only in a process-tree fixture directory"]
    fn compiler_tree_leaf() -> std::io::Result<()> {
        let _ = compiler_tree_wait()?;
        let creation = bonsai_windows_process::current_process_creation_time()?;
        fs::write(
            "descendant.partial",
            format!("{}\n{creation}", std::process::id()),
        )?;
        std::io::stderr().write_all(b"Synthetic compiler descendant ready.\n")?;
        fs::rename("descendant.partial", "descendant.txt")?;
        thread::sleep(Duration::from_secs(30));
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "subprocess entry point; invoked only in a process-tree fixture directory"]
    fn compiler_tree_parent() -> std::io::Result<()> {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let wait = compiler_tree_wait()?;
        std::io::stderr().write_all(b"Synthetic compiler parent started.\n")?;
        let mut child = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "startup_process::tests::compiler_tree_leaf",
                "--ignored",
                "--nocapture",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()?;
        while !Path::new("descendant.txt").is_file() {
            if child.try_wait()?.is_some() {
                return Err(std::io::Error::other("Compiler descendant failed."));
            }
            thread::sleep(Duration::from_millis(1));
        }
        if wait {
            child.wait()?;
        }
        Ok(())
    }

    #[cfg(windows)]
    fn descendant(marker: &Path) -> crate::Result<Option<bonsai_windows_process::ParentProcess>> {
        if !marker.is_file() {
            return Ok(None);
        }
        let identity = fs::read_to_string(marker).map_err(|error| error.to_string())?;
        let (id, creation) = identity
            .split_once('\n')
            .ok_or("Incomplete descendant identity.")?;
        let id = id
            .trim()
            .parse()
            .map_err(|error| format!("Invalid descendant PID: {error}"))?;
        let creation = creation
            .trim()
            .parse()
            .map_err(|error| format!("Invalid descendant creation identity: {error}"))?;
        bonsai_windows_process::ParentProcess::open(id, creation)
            .map(Some)
            .map_err(|error| error.to_string())
    }

    #[cfg(windows)]
    #[test]
    fn cancelled_build_stops_descendants_before_releasing_lock() -> crate::Result<()> {
        let scratch = std::env::temp_dir().join(format!("Bonsai-Process-Cancel-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let (executable, args, marker) = process_tree(&scratch, true)?;
        let lock_path = scratch.join("build.lock");
        let lock = crate::startup_cache::lock_file(&lock_path)?;
        let mut child = None;
        let result = run_with_checkpoint(
            executable.as_os_str(),
            &args,
            &scratch,
            &BTreeMap::new(),
            Duration::from_secs(30),
            &scratch.join("cancel.log"),
            || {
                child = descendant(&marker)?;
                if child.is_some() {
                    Err("Synthetic caller cancellation.".into())
                } else {
                    Ok(())
                }
            },
        );
        assert!(result.is_err_and(|error| error.contains("Synthetic caller cancellation.")));
        let child = child.ok_or("Synthetic compiler descendant never became ready.")?;
        assert!(
            child.ensure_alive().is_err(),
            "Compiler descendant survived cancellation."
        );
        assert!(crate::startup_cache::lock_file(&lock_path).is_err());
        drop(lock);
        let _next_build = crate::startup_cache::lock_file(&lock_path)?;
        let evidence =
            fs::read_to_string(scratch.join("cancel.log")).map_err(|error| error.to_string())?;
        assert!(evidence.contains("Synthetic caller cancellation."));
        assert!(evidence.contains("Root process before cleanup: running"));
        assert!(evidence.contains("Owned process cleanup: confirmed"));
        let captured = evidence
            .lines()
            .find_map(|line| line.strip_prefix("stderr: "))
            .ok_or("Missing compiler stderr capture identity.")?;
        let captured = fs::read_to_string(captured).map_err(|error| error.to_string())?;
        assert!(captured.contains("Synthetic compiler parent started."));
        assert!(captured.contains("Synthetic compiler descendant ready."));
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn timed_out_build_stops_descendants() -> crate::Result<()> {
        let scratch = std::env::temp_dir().join(format!("Bonsai-Process-Timeout-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let (executable, args, marker) = process_tree(&scratch, true)?;
        let mut child = None;
        let ready_at = std::cell::Cell::new(None::<Instant>);
        let result = run_owned_with_timeout(
            &RunSpec {
                executable: executable.as_os_str(),
                args: &args,
                working: &scratch,
                environment: &BTreeMap::new(),
                removed: &[],
                log: &scratch.join("timeout.log"),
            },
            ExitPolicy::StopDescendants,
            |started| {
                ready_at
                    .get()
                    .is_some_and(|ready| ready.elapsed() >= Duration::from_millis(50))
                    || started.elapsed() >= Duration::from_secs(10)
            },
            || {
                if child.is_none() {
                    child = descendant(&marker)?;
                    if child.is_some() {
                        ready_at.set(Some(Instant::now()));
                    }
                }
                Ok(())
            },
        );
        assert!(result.is_err_and(|error| error.contains("timed out")));
        let child = child.ok_or("Synthetic compiler descendant never became ready.")?;
        assert!(
            child.ensure_alive().is_err(),
            "Compiler descendant survived timeout."
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn completed_root_cannot_leave_compiler_descendants() -> crate::Result<()> {
        let scratch = std::env::temp_dir().join(format!("Bonsai-Process-RootExit-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let (executable, args, marker) = process_tree(&scratch, false)?;
        let output = run(
            executable.as_os_str(),
            &args,
            &scratch,
            &BTreeMap::new(),
            Duration::from_secs(10),
            &scratch.join("root-exit.log"),
        )?;
        assert_eq!(output.code, 0);
        assert!(marker.is_file());
        assert!(
            descendant(&marker).is_err(),
            "Compiler descendant survived root exit."
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn strict_completed_root_rejects_and_stops_compiler_descendants() -> crate::Result<()> {
        let scratch =
            std::env::temp_dir().join(format!("Bonsai-Process-StrictRootExit-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let (executable, args, marker) = process_tree(&scratch, false)?;
        let result = run_strict(
            executable.as_os_str(),
            &args,
            &scratch,
            &BTreeMap::new(),
            Duration::from_secs(10),
            &scratch.join("root-exit.log"),
        );
        let error = result
            .err()
            .ok_or("Strict compiler teardown accepted a survivor.")?;
        let basename = executable
            .file_name()
            .and_then(OsStr::to_str)
            .ok_or("Missing compiler fixture executable basename.")?;
        assert!(error.contains("surviving owned Job members"));
        assert!(error.contains(&format!("{basename} (exit unsignaled)")));
        assert!(!error.contains(executable.to_string_lossy().as_ref()));
        assert!(marker.is_file());
        assert!(
            descendant(&marker).is_err(),
            "Compiler descendant survived root exit."
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    #[ignore]
    fn compiler_env_probe() -> crate::Result<()> {
        let env_or = |name: &str| std::env::var(name).map_err(|error| error.to_string());
        let payload = serde_json::json!({
            "Value": env_or("BONSAI_STARTUP_UNICODE")?,
            "Path": env_or("PATH")?,
            "SystemRoot": env_or("SystemRoot")?,
            "Local": env_or("LOCALAPPDATA")?,
            "Roaming": env_or("APPDATA")?,
        });
        writeln!(std::io::stdout().lock(), "BONSAI_ENV_JSON={payload}")
            .map_err(|error| error.to_string())?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn compiler_overlay_preserves_inherited_profile_and_unicode() -> crate::Result<()> {
        let scratch = std::env::temp_dir().join(format!("Bonsai-Process-Environment-{}", unique()));
        fs::create_dir(&scratch).map_err(|error| error.to_string())?;
        let executable = std::env::current_exe().map_err(|error| error.to_string())?;
        let original_path = std::env::var("PATH").map_err(|error| error.to_string())?;
        let overlay = BTreeMap::from([
            (
                "BONSAI_STARTUP_UNICODE".into(),
                "\u{30d1}\u{30b9}\u{1f332}".into(),
            ),
            (
                "pAtH".into(),
                format!("{original_path};C:\\compiler-marker"),
            ),
        ]);
        let output = run(
            executable.as_os_str(),
            &[
                "--exact".into(),
                "startup_process::tests::compiler_env_probe".into(),
                "--ignored".into(),
                "--nocapture".into(),
            ],
            &scratch,
            &overlay,
            Duration::from_secs(10),
            &scratch.join("environment.log"),
        )?;
        assert_eq!(output.code, 0, "{}", output.stderr);
        let json_line = output
            .stdout
            .lines()
            .find_map(|line| line.strip_prefix("BONSAI_ENV_JSON="))
            .ok_or("Missing compiler environment probe output.")?;
        let actual: serde_json::Value =
            serde_json::from_str(json_line).map_err(|error| error.to_string())?;
        assert_eq!(actual["Value"], overlay["BONSAI_STARTUP_UNICODE"]);
        assert_eq!(actual["Path"], overlay["pAtH"]);
        for (field, name) in [
            ("SystemRoot", "SystemRoot"),
            ("Local", "LOCALAPPDATA"),
            ("Roaming", "APPDATA"),
        ] {
            assert_eq!(
                actual[field],
                std::env::var(name).map_err(|error| error.to_string())?
            );
        }
        assert_eq!(
            std::env::var("PATH").map_err(|error| error.to_string())?,
            original_path
        );
        Ok(())
    }
}
