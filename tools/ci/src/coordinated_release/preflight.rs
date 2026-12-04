//! Local bounded preflight checks for Prism and Runner before cutting tags.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::Path;
#[cfg(windows)]
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::Result;
use crate::impact::workspace::pinned_toolchain_channel;

use super::log;

const PREFLIGHT_BUDGET: Duration = Duration::from_secs(300);

#[derive(Debug, Eq, PartialEq)]
struct PreflightCommand {
    program: &'static str,
    args: Vec<String>,
    environment: BTreeMap<String, String>,
}

fn power_snapshot() -> String {
    #[cfg(windows)]
    {
        use bonsai_windows_process::EnergySaverStatus;

        let power = bonsai_windows_process::power_status().ok();
        let ac = match power.and_then(|status| status.ac_online) {
            Some(true) => "Online",
            Some(false) => "Offline",
            None => "unknown",
        };
        let charge = power
            .and_then(|status| status.battery_percent)
            .map_or_else(|| "unknown".into(), |percent| format!("{percent}%"));
        let saver = match bonsai_windows_process::energy_saver_status() {
            Ok(EnergySaverStatus::Off) => "off",
            Ok(EnergySaverStatus::Standard) => "on (standard)",
            Ok(EnergySaverStatus::HighSavings) => "on (high savings)",
            Err(_) => "unknown",
        };
        format!("AC={ac}; charge={charge}; Energy Saver={saver}")
    }
    #[cfg(not(windows))]
    {
        "AC=unknown; charge=unknown; Energy Saver=unknown".to_owned()
    }
}

fn prism_commands(channel: &str) -> [PreflightCommand; 2] {
    let toolchain = format!("+{channel}");
    let base_env = BTreeMap::from([("RUSTUP_AUTO_INSTALL".to_owned(), "0".to_owned())]);
    let mut doc_env = base_env.clone();
    doc_env.insert("RUSTDOCFLAGS".to_owned(), "-D warnings".to_owned());

    [
        PreflightCommand {
            program: "cargo",
            args: [
                toolchain.as_str(),
                "check",
                "--locked",
                "--offline",
                "-p",
                "prism-inference",
                "--lib",
                "--no-default-features",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            environment: base_env,
        },
        PreflightCommand {
            program: "cargo",
            args: [
                toolchain.as_str(),
                "doc",
                "--locked",
                "--offline",
                "--workspace",
                "--no-deps",
            ]
            .into_iter()
            .map(str::to_owned)
            .collect(),
            environment: doc_env,
        },
    ]
}

fn runner_broker_command(
    channel: &str,
    fallback_target_dir: Option<&Path>,
    inherited_target_dir: Option<&OsString>,
) -> Result<PreflightCommand> {
    let mut args = [
        format!("+{channel}"),
        "test".into(),
        "--locked".into(),
        "--offline".into(),
        "-p".into(),
        "bonsai-broker".into(),
        "--lib".into(),
        "inference::tests::".into(),
    ]
    .to_vec();
    if inherited_target_dir.is_none_or(|value| value.is_empty())
        && let Some(target_dir) = fallback_target_dir
    {
        let text = target_dir
            .to_str()
            .ok_or("Runner Cargo target path must be UTF-8.")?;
        args.push("--target-dir".into());
        args.push(text.to_owned());
    }
    Ok(PreflightCommand {
        program: "cargo",
        args,
        environment: BTreeMap::from([("RUSTUP_AUTO_INSTALL".to_owned(), "0".to_owned())]),
    })
}

#[cfg(windows)]
fn resolve_cargo_executable() -> Result<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(search) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&search) {
            candidates.push(dir.join("cargo.exe"));
        }
    }
    if let Some(cargo_home) = std::env::var_os("CARGO_HOME").filter(|value| !value.is_empty()) {
        candidates.push(PathBuf::from(cargo_home).join("bin").join("cargo.exe"));
    }
    if let Some(profile) = std::env::var_os("USERPROFILE").filter(|value| !value.is_empty()) {
        candidates.push(
            PathBuf::from(profile)
                .join(".cargo")
                .join("bin")
                .join("cargo.exe"),
        );
    }
    candidates
        .into_iter()
        .find(|path| path.is_absolute() && path.is_file())
        .ok_or_else(|| "Preflight requires cargo.exe on PATH or under CARGO_HOME/bin.".into())
}

fn read_tail(path: &Path) -> Option<String> {
    use std::io::{Read as _, Seek as _, SeekFrom};

    const TAIL_BYTES: u64 = 8192;
    let mut file = std::fs::File::open(path).ok()?;
    let start = file.metadata().ok()?.len().saturating_sub(TAIL_BYTES);
    file.seek(SeekFrom::Start(start)).ok()?;
    let mut bytes = Vec::new();
    file.take(TAIL_BYTES).read_to_end(&mut bytes).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let trimmed = text.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

#[cfg(windows)]
fn run_bounded_command(root: &Path, command: &PreflightCommand, deadline: Instant) -> Result<()> {
    use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};

    if Instant::now() >= deadline {
        return Err(format!(
            "Preflight budget exhausted before starting {} {}.",
            command.program,
            command.args.join(" ")
        ));
    }
    let executable = resolve_cargo_executable()?;
    let working_directory = super::canonical_path(root.to_path_buf())?;
    let scratch = crate::impact::workspace::ScratchDir::new("Bonsai-ReleasePreflight")?;
    let scratch_dir = super::canonical_path(scratch.path().to_path_buf())?;
    let stdout = scratch_dir.join("stdout.log");
    let stderr = scratch_dir.join("stderr.log");
    let child = OwnedProcess::start_tool(&ToolProcessSpec {
        executable,
        arguments: command.args.iter().map(OsString::from).collect(),
        working_directory,
        stdout: stdout.clone(),
        stderr: stderr.clone(),
        environment: command.environment.clone(),
    })
    .map_err(|error| {
        format!(
            "Cannot start {} {}: {error}",
            command.program,
            command.args.join(" ")
        )
    })?;

    const POLL_INTERVAL: Duration = Duration::from_millis(50);
    let code = loop {
        let now = Instant::now();
        if now >= deadline {
            let _ = child.stop(Duration::from_secs(5));
            let tail = read_tail(&stderr)
                .or_else(|| read_tail(&stdout))
                .unwrap_or_default();
            return Err(format!(
                "Preflight timed out after {PREFLIGHT_BUDGET:?} running {} {}.\n{tail}",
                command.program,
                command.args.join(" "),
            ));
        }
        let wait = deadline.saturating_duration_since(now).min(POLL_INTERVAL);
        if let Some(code) = child
            .wait_for_exit(wait)
            .map_err(|error| error.to_string())?
        {
            break code;
        }
    };
    child
        .stop(Duration::from_secs(5))
        .map_err(|error| error.to_string())?;
    if code != 0 {
        let mut detail = String::new();
        if let Some(tail) = read_tail(&stderr) {
            detail.push_str("\n[stderr tail]\n");
            detail.push_str(&tail);
        }
        if let Some(tail) = read_tail(&stdout) {
            detail.push_str("\n[stdout tail]\n");
            detail.push_str(&tail);
        }
        return Err(format!(
            "Preflight command {} {} failed (exit {code}).{detail}",
            command.program,
            command.args.join(" ")
        ));
    }
    Ok(())
}

#[cfg(not(windows))]
fn run_bounded_command(root: &Path, command: &PreflightCommand, deadline: Instant) -> Result<()> {
    use std::process::{Command, Stdio};

    if Instant::now() >= deadline {
        return Err(format!(
            "Preflight budget exhausted before starting {} {}.",
            command.program,
            command.args.join(" ")
        ));
    }
    let scratch = crate::impact::workspace::ScratchDir::new("Bonsai-ReleasePreflight")?;
    let stdout_path = scratch.path().join("stdout.log");
    let stderr_path = scratch.path().join("stderr.log");
    let stdout_file = std::fs::File::create(&stdout_path).map_err(|error| error.to_string())?;
    let stderr_file = std::fs::File::create(&stderr_path).map_err(|error| error.to_string())?;
    let mut child = Command::new(command.program)
        .current_dir(root)
        .args(&command.args)
        .envs(&command.environment)
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .spawn()
        .map_err(|error| {
            format!(
                "Cannot start {} {}: {error}",
                command.program,
                command.args.join(" ")
            )
        })?;
    const POLL_INTERVAL: Duration = Duration::from_millis(50);
    loop {
        if let Some(status) = child.try_wait().map_err(|error| error.to_string())? {
            if status.success() {
                return Ok(());
            }
            let mut detail = String::new();
            if let Some(tail) = read_tail(&stderr_path) {
                detail.push_str("\n[stderr tail]\n");
                detail.push_str(&tail);
            }
            if let Some(tail) = read_tail(&stdout_path) {
                detail.push_str("\n[stdout tail]\n");
                detail.push_str(&tail);
            }
            return Err(format!(
                "Preflight command {} {} failed ({status}).{detail}",
                command.program,
                command.args.join(" ")
            ));
        }
        let now = Instant::now();
        if now >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            let tail = read_tail(&stderr_path)
                .or_else(|| read_tail(&stdout_path))
                .unwrap_or_default();
            return Err(format!(
                "Preflight timed out after {PREFLIGHT_BUDGET:?} running {} {}.\n{tail}",
                command.program,
                command.args.join(" ")
            ));
        }
        std::thread::sleep(deadline.saturating_duration_since(now).min(POLL_INTERVAL));
    }
}

fn with_power_and_budget(label: &str, work: impl FnOnce(Instant) -> Result<()>) -> Result<()> {
    let started = Instant::now();
    let deadline = started + PREFLIGHT_BUDGET;
    let before = power_snapshot();
    log(&format!("{label} started (power: {before})."))?;
    let outcome = work(deadline);
    let after = power_snapshot();
    let elapsed = started.elapsed();
    let status = if outcome.is_ok() { "passed" } else { "failed" };
    log(&format!(
        "{label} {status} (power before [{before}], after [{after}], elapsed {elapsed:?})."
    ))?;
    outcome
}

pub(super) fn run(prism_root: &Path, runner_root: &Path, include_prism: bool) -> Result<()> {
    with_power_and_budget("Coordinated release preflight", |deadline| {
        if include_prism {
            let prism_tc = pinned_toolchain_channel(prism_root)?;
            for command in prism_commands(&prism_tc) {
                log(&format!(
                    "Running Prism preflight: cargo {}",
                    command.args.join(" ")
                ))?;
                run_bounded_command(prism_root, &command, deadline)?;
            }
        }
        let runner_tc = pinned_toolchain_channel(runner_root)?;
        let inherited = std::env::var_os("CARGO_TARGET_DIR");
        let broker_cmd = runner_broker_command(&runner_tc, None, inherited.as_ref())?;
        log(&format!(
            "Running Runner preflight: cargo {}",
            broker_cmd.args.join(" ")
        ))?;
        run_bounded_command(runner_root, &broker_cmd, deadline)
    })
}

pub(super) fn run_broker_capability_tests(
    root: &Path,
    fallback_target_dir: Option<&Path>,
) -> Result<()> {
    with_power_and_budget("Runner bonsai-broker capability tests", |deadline| {
        let runner_tc = pinned_toolchain_channel(root)?;
        let inherited = std::env::var_os("CARGO_TARGET_DIR");
        let broker_cmd =
            runner_broker_command(&runner_tc, fallback_target_dir, inherited.as_ref())?;
        log(&format!(
            "Running bonsai-broker capability tests: cargo {}",
            broker_cmd.args.join(" ")
        ))?;
        run_bounded_command(root, &broker_cmd, deadline)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preflight_commands_bind_exact_toolchains_and_flags() -> Result<()> {
        let prism = prism_commands("nightly-2026-11-09");
        assert_eq!(
            prism[0].args,
            vec![
                "+nightly-2026-11-09",
                "check",
                "--locked",
                "--offline",
                "-p",
                "prism-inference",
                "--lib",
                "--no-default-features",
            ]
        );
        assert_eq!(
            prism[0]
                .environment
                .get("RUSTUP_AUTO_INSTALL")
                .map(String::as_str),
            Some("0")
        );
        assert_eq!(
            prism[1].args,
            vec![
                "+nightly-2026-11-09",
                "doc",
                "--locked",
                "--offline",
                "--workspace",
                "--no-deps",
            ]
        );
        assert_eq!(
            prism[1].environment.get("RUSTDOCFLAGS").map(String::as_str),
            Some("-D warnings")
        );

        let fallback = Path::new("C:/Runner/target");
        let without_inherited = runner_broker_command("nightly-2026-11-29", Some(fallback), None)?;
        assert_eq!(
            without_inherited.args,
            vec![
                "+nightly-2026-11-29",
                "test",
                "--locked",
                "--offline",
                "-p",
                "bonsai-broker",
                "--lib",
                "inference::tests::",
                "--target-dir",
                "C:/Runner/target",
            ]
        );

        let inherited = OsString::from("C:/SharedTarget");
        let with_inherited =
            runner_broker_command("nightly-2026-11-29", Some(fallback), Some(&inherited))?;
        assert!(!with_inherited.args.contains(&"--target-dir".to_owned()));
        Ok(())
    }

    #[test]
    fn power_snapshot_formats_explicit_fields() {
        let snapshot = power_snapshot();
        assert!(snapshot.contains("AC="));
        assert!(snapshot.contains("charge="));
        assert!(snapshot.contains("Energy Saver="));
    }

    #[test]
    fn run_bounded_command_executes_cargo_version_and_checks_budget() -> Result<()> {
        let temp = crate::impact::workspace::ScratchDir::new("Bonsai-PreflightCmdTest")?;
        let command = PreflightCommand {
            program: "cargo",
            args: vec!["--version".into()],
            environment: BTreeMap::new(),
        };
        run_bounded_command(
            temp.path(),
            &command,
            Instant::now() + Duration::from_secs(30),
        )?;

        let expired = run_bounded_command(temp.path(), &command, Instant::now());
        assert!(expired.is_err());
        Ok(())
    }
}
