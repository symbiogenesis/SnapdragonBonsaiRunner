//! One owner-authorized, already-built libtest case under the original deadline.
//!
//! The reviewed caller binds the executable digest to its build receipt and
//! declares the workload before entry. This command never invokes Cargo.
use std::{
    ffi::OsString,
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::Result;

const MAX_BUDGET_MS: u64 = 300_000;
const MAX_IMAGE_BYTES: u64 = 256 * 1024 * 1024;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    source_revision: String,
    executable: PathBuf,
    executable_sha256: String,
    executable_bytes: u64,
    case: String,
    ignored_only: bool,
    owner_started_unix_ms: u64,
    deadline_unix_ms: u64,
    evidence: PathBuf,
}

fn lowercase_hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn absolute_path(path: &Path, extension: &str) -> bool {
    path.is_absolute()
        && path
            .extension()
            .is_some_and(|value| value.eq_ignore_ascii_case(extension))
        && !path
            .components()
            .any(|component| matches!(component, Component::ParentDir))
}

fn case_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 1024
        && name.split("::").all(|segment| {
            segment
                .bytes()
                .next()
                .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
                && segment
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        })
}

impl Request {
    fn validate(&self) -> Result<()> {
        if !lowercase_hex(&self.source_revision, 40)
            || !lowercase_hex(&self.executable_sha256, 64)
            || !(1..=MAX_IMAGE_BYTES).contains(&self.executable_bytes)
            || !absolute_path(&self.executable, "exe")
            || !absolute_path(&self.evidence, "json")
            || !case_name(&self.case)
            || !self
                .deadline_unix_ms
                .checked_sub(self.owner_started_unix_ms)
                .is_some_and(|budget| (1..=MAX_BUDGET_MS).contains(&budget))
        {
            return Err(
                "Invalid prebuilt test identity, exact case, evidence path or owner deadline."
                    .into(),
            );
        }
        Ok(())
    }

    #[cfg(any(all(windows, target_arch = "aarch64"), test))]
    fn arguments(&self) -> Vec<OsString> {
        let mut args = vec![
            self.case.clone().into(),
            "--exact".into(),
            "--test-threads=1".into(),
            "--format=pretty".into(),
            "--color=never".into(),
        ];
        if self.ignored_only {
            args.push("--ignored".into());
        }
        args
    }
}

pub(super) fn run(arguments: &[OsString]) -> Result<String> {
    const USAGE: &str =
        "Use prebuilt-test --json REQUEST (an already-built, digest-bound native ARM64 test).";
    let mut cursor = super::ArgCursor::new(arguments, USAGE);
    cursor.skip_command()?;
    cursor.expect_flag("--json")?;
    let raw = cursor.next_str()?;
    cursor.finish()?;
    if raw.len() > 16 * 1024 {
        return Err("Prebuilt test request exceeds its byte limit.".into());
    }
    let request: Request = serde_json::from_str(raw).map_err(|error| error.to_string())?;
    request.validate()?;
    #[cfg(all(windows, target_arch = "aarch64"))]
    {
        windows::execute(&request)
    }
    #[cfg(not(all(windows, target_arch = "aarch64")))]
    {
        Err("Prebuilt test execution requires native Windows ARM64.".into())
    }
}

#[cfg(all(windows, target_arch = "aarch64"))]
mod windows {
    use super::{Request, Result};
    use crate::command::native_source_inventory::{plain_ancestors, plain_metadata};
    use crate::impact::workspace::{ScratchDir, read_bounded_stream_with_checkpoint};
    use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};
    use serde_json::{Value, json};
    use std::{
        collections::BTreeMap,
        fs::{File, OpenOptions},
        io::{self, Read as _, Seek as _, SeekFrom, Write as _},
        os::windows::fs::OpenOptionsExt as _,
        time::{Duration, Instant, SystemTime, UNIX_EPOCH},
    };

    const RESERVE: Duration = Duration::from_secs(10);
    const MAX_OUTPUT: u64 = 1024 * 1024;

    struct Deadline {
        end: Instant,
        utc: SystemTime,
    }

    impl Deadline {
        fn new(request: &Request) -> Result<Self> {
            let now = SystemTime::now();
            let start_utc = UNIX_EPOCH
                .checked_add(Duration::from_millis(request.owner_started_unix_ms))
                .ok_or("Owner start time overflow.")?;
            let utc = UNIX_EPOCH
                .checked_add(Duration::from_millis(request.deadline_unix_ms))
                .ok_or("Owner deadline overflow.")?;
            if now < start_utc {
                return Err("Owner workload has not started.".into());
            }
            let remaining = utc
                .duration_since(now)
                .map_err(|_| "Owner deadline expired.")?;
            let end = Instant::now()
                .checked_add(remaining)
                .ok_or("Monotonic deadline overflow.")?;
            let deadline = Self { end, utc };
            deadline.work()?;
            Ok(deadline)
        }

        fn remaining(&self) -> Duration {
            self.end.saturating_duration_since(Instant::now()).min(
                self.utc
                    .duration_since(SystemTime::now())
                    .unwrap_or_default(),
            )
        }

        fn work(&self) -> Result<Duration> {
            self.remaining()
                .checked_sub(RESERVE)
                .filter(|remaining| !remaining.is_zero())
                .ok_or_else(|| "Prebuilt test exhausted its original work allowance.".into())
        }
    }

    fn power() -> Value {
        let status = bonsai_windows_process::power_status().ok();
        let saver = bonsai_windows_process::energy_saver_status()
            .ok()
            .map(|value| match value {
                bonsai_windows_process::EnergySaverStatus::Off => "off",
                bonsai_windows_process::EnergySaverStatus::Standard => "standard",
                bonsai_windows_process::EnergySaverStatus::HighSavings => "high-savings",
            });
        json!({"source":"GetSystemPowerStatus","observed":status.is_some(),
            "acOnline":status.and_then(|value| value.ac_online),
            "batterySaver":status.map(|value| value.battery_saver),
            "batteryPercent":status.and_then(|value| value.battery_percent),
            "energySaver":saver})
    }

    fn require_arm64_image(file: &mut File, bytes: u64) -> Result<()> {
        let mut dos = [0_u8; 64];
        file.read_exact(&mut dos)
            .map_err(|error| error.to_string())?;
        let pe_offset = u64::from(u32::from_le_bytes([dos[60], dos[61], dos[62], dos[63]]));
        if dos[..2] != *b"MZ"
            || pe_offset < 64
            || pe_offset.checked_add(6).is_none_or(|end| end > bytes)
        {
            return Err("Invalid PE image header.".into());
        }
        file.seek(SeekFrom::Start(pe_offset))
            .map_err(|error| error.to_string())?;
        let mut pe = [0_u8; 6];
        file.read_exact(&mut pe)
            .map_err(|error| error.to_string())?;
        if pe != *b"PE\0\0\x64\xaa" {
            return Err("Prebuilt test is not a native ARM64 PE image.".into());
        }
        file.rewind().map_err(|error| error.to_string())
    }

    fn hold_image(request: &Request, deadline: &Deadline) -> Result<File> {
        plain_ancestors(&request.executable)?;
        let mut file = OpenOptions::new()
            .read(true)
            .share_mode(1)
            .custom_flags(0x0020_0000) // FILE_FLAG_OPEN_REPARSE_POINT
            .open(&request.executable)
            .map_err(|error| error.to_string())?;
        let metadata = file.metadata().map_err(|error| error.to_string())?;
        if !metadata.is_file()
            || crate::impact::workspace::is_link(&metadata)
            || metadata.len() != request.executable_bytes
        {
            return Err("Prebuilt test image is not the declared plain file.".into());
        }
        require_arm64_image(&mut file, request.executable_bytes)?;
        let digest = bonsai_native_hash::hash_reader(
            &mut file,
            request.executable_bytes,
            &mut vec![0; 65_536],
            &mut || deadline.work().map(|_| ()).map_err(io::Error::other),
        )
        .map(const_hex::encode)
        .map_err(|error| error.to_string())?;
        if digest != request.executable_sha256 {
            return Err("Prebuilt test image digest mismatch.".into());
        }
        deadline.work()?;
        Ok(file)
    }

    fn wait_case(child: &OwnedProcess, spec: &ToolProcessSpec, deadline: &Deadline) -> Result<u32> {
        loop {
            let wait = deadline.work()?.min(Duration::from_millis(20));
            let code = child
                .wait_for_exit(wait)
                .map_err(|error| error.to_string())?;
            deadline.work()?;
            for path in [&spec.stdout, &spec.stderr] {
                if plain_metadata(path)?.len() > MAX_OUTPUT {
                    return Err("Prebuilt test output exceeds its byte bound.".into());
                }
            }
            if let Some(code) = code {
                return Ok(code);
            }
        }
    }

    fn run_owned(spec: &ToolProcessSpec, deadline: &Deadline, report: &mut Value) -> Result<u32> {
        let removed = [
            "RUST_TEST_THREADS",
            "RUST_TEST_NOCAPTURE",
            "RUST_TEST_TIME_UNIT",
            "RUST_TEST_TIME_INTEGRATION",
            "RUST_TEST_TIME_DOCTEST",
            "RUST_TEST_SHUFFLE",
            "RUST_TEST_SHUFFLE_SEED",
        ]
        .map(String::from);
        report["armPowerBefore"] = power();
        deadline.work()?;
        let child = match OwnedProcess::start_tool_with_removed(spec, &removed) {
            Ok(child) => child,
            Err(error) => {
                report["armPowerAfter"] = power();
                return Err(error.to_string());
            }
        };
        report["jobStarted"] = json!(true);
        let result = wait_case(&child, spec, deadline);
        if let Ok(code) = result {
            report["exitCode"] = json!(code);
        }
        let drain_started = Instant::now();
        let active_before = loop {
            let active = child.active_processes().ok();
            if result.is_err()
                || active.is_none_or(|count| count == 0)
                || drain_started.elapsed() >= Duration::from_millis(250)
                || deadline.work().is_err()
            {
                break active;
            }
            std::thread::sleep(Duration::from_millis(5));
        };
        report["activeBeforeStop"] = json!(active_before);
        let remaining = deadline.remaining().min(Duration::from_secs(5));
        let cleanup = if remaining.is_zero() {
            Err("No time remained to confirm Job teardown.".to_owned())
        } else {
            child.stop(remaining).map_err(|error| error.to_string())
        };
        let empty = child.active_processes().ok().map(|count| count == 0);
        report["jobEmpty"] = json!(empty);
        report["cleanupConfirmed"] = json!(cleanup.is_ok() && empty == Some(true));
        if let Err(error) = &cleanup {
            report["cleanupError"] = json!(error);
        }
        drop(child);
        report["armPowerAfter"] = power();
        cleanup?;
        if empty != Some(true) {
            return Err("Owned Job emptiness could not be confirmed.".into());
        }
        if result.is_ok() && active_before != Some(0) {
            return Err("Test root exited with surviving or unobserved Job members.".into());
        }
        result
    }

    fn capture(path: &std::path::Path, deadline: &Deadline) -> Result<String> {
        let file = File::open(path).map_err(|error| error.to_string())?;
        let bytes = read_bounded_stream_with_checkpoint(
            file,
            MAX_OUTPUT,
            "Test output limit exceeded.",
            || {
                if deadline.remaining().is_zero() {
                    Err("Owner deadline expired during output intake.".into())
                } else {
                    Ok(())
                }
            },
        )?;
        String::from_utf8(bytes).map_err(|error| error.to_string())
    }

    fn run_case(request: &Request, deadline: &Deadline, report: &mut Value) -> Result<()> {
        let _image = hold_image(request, deadline)?;
        report["imageVerified"] = json!(true);
        let scratch = ScratchDir::new("Bonsai-PrebuiltTest")?;
        let root = scratch.path().to_path_buf();
        let spec = ToolProcessSpec {
            executable: request.executable.clone(),
            arguments: request.arguments(),
            working_directory: root.clone(),
            stdout: root.join("stdout"),
            stderr: root.join("stderr"),
            environment: BTreeMap::new(),
        };
        let outcome = run_owned(&spec, deadline, report);
        let stdout = capture(&spec.stdout, deadline);
        let stderr = capture(&spec.stderr, deadline);
        let admitted = (|| {
            let code = i32::try_from(outcome?).map_err(|_| "Test exited outside signed range.")?;
            stderr.as_ref().map_err(Clone::clone)?;
            let output = stdout.as_ref().map_err(Clone::clone)?;
            let lines = output.lines().map(str::to_owned).collect::<Vec<_>>();
            super::super::native_acceptance_guard::test_case_output(&lines, code, &request.case)?;
            Ok::<(), String>(())
        })();
        for (name, capture) in [("stdout", stdout), ("stderr", stderr)] {
            match capture {
                Ok(text) if !text.trim().is_empty() => {
                    report[name] = if admitted.is_ok() {
                        json!(
                            text.lines()
                                .filter(|line| line.starts_with("test ")
                                    || line.starts_with("test result:"))
                                .collect::<Vec<_>>()
                        )
                    } else {
                        json!(text)
                    };
                }
                Ok(_) => report[format!("{name}Empty")] = json!(true),
                Err(error) => report[format!("{name}Error")] = json!(error),
            }
        }
        drop(scratch);
        let removed = !root.exists();
        report["scratchRemoved"] = json!(removed);
        if !removed {
            return Err("Prebuilt-test scratch cleanup could not be confirmed.".into());
        }
        admitted
    }

    pub(super) fn execute(request: &Request) -> Result<String> {
        let deadline = Deadline::new(request)?;
        let mut report = json!({
            "schemaVersion":1, "kind":"prebuilt-exact-native-test",
            "request":request, "sourceClaim":"caller-bound build receipt; executable independently hashed",
            "powerBefore":power(), "powerAfter":null, "armPowerBefore":null, "armPowerAfter":null,
            "imageVerified":false, "jobStarted":false, "jobEmpty":null, "cleanupConfirmed":null,
            "exitCode":null, "passed":false, "performanceQualified":false,
        });
        let parent = request
            .evidence
            .parent()
            .ok_or("Evidence directory missing.")?;
        plain_ancestors(parent)?;
        if !plain_metadata(parent)?.is_dir() || request.evidence.exists() {
            return Err(
                "Evidence requires an existing plain directory and a new receipt path.".into(),
            );
        }
        let result = run_case(request, &deadline, &mut report);
        report["powerAfter"] = power();
        let remaining = deadline.remaining();
        let in_budget = !remaining.is_zero();
        report["remainingBeforeReceiptMs"] = json!(remaining.as_millis());
        report["passed"] = json!(result.is_ok() && in_budget);
        if let Err(error) = &result {
            report["failure"] = json!(error);
        }
        let text = serde_json::to_string_pretty(&report).map_err(|error| error.to_string())?;
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&request.evidence)
            .and_then(|mut file| file.write_all(text.as_bytes()))
            .map_err(|error| error.to_string())?;
        if !in_budget || deadline.remaining().is_zero() {
            return Err(
                "Original owner deadline expired; receipt is not a qualifying verdict.".into(),
            );
        }
        result.map(|()| text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prebuilt_test_requires_exact_case_and_explicit_ignored_selection() {
        assert!(case_name("graph::tests::live_case"));
        for invalid in ["", "a:", "a::", "--ignored", "a::b c", "a*b", "a:::b"] {
            assert!(!case_name(invalid));
        }
        let request = Request {
            source_revision: "a".repeat(40),
            executable: PathBuf::from("test.exe"),
            executable_sha256: "a".repeat(64),
            executable_bytes: 10,
            case: "graph::tests::live_case".into(),
            ignored_only: true,
            owner_started_unix_ms: 100,
            deadline_unix_ms: 300_100,
            evidence: PathBuf::from("receipt.json"),
        };
        assert_eq!(
            request.arguments(),
            [
                "graph::tests::live_case",
                "--exact",
                "--test-threads=1",
                "--format=pretty",
                "--color=never",
                "--ignored"
            ]
        );
        assert!(request.validate().is_err()); // Relative executable/evidence paths.
    }
}
