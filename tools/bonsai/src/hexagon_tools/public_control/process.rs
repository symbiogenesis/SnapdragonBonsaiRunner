//! Native hosted compiler supervision with one absolute allowance and bounded files.
use crate::Result;
use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs,
    path::Path,
    thread,
    time::{Duration, Instant},
};

pub(super) struct Spec<'a> {
    pub(super) executable: &'a Path,
    pub(super) arguments: &'a [OsString],
    pub(super) directory: &'a Path,
    pub(super) environment: &'a BTreeMap<String, String>,
    pub(super) removed: &'a [String],
    pub(super) stdout: &'a Path,
    pub(super) stderr: &'a Path,
    pub(super) deadline: Instant,
}
pub(super) fn run(spec: &Spec<'_>, record: &mut Value) -> Result<String> {
    let started = Instant::now();
    let child = OwnedProcess::start_tool_with_removed(
        &ToolProcessSpec {
            executable: spec.executable.to_owned(),
            arguments: spec.arguments.to_vec(),
            working_directory: spec.directory.to_owned(),
            stdout: spec.stdout.to_owned(),
            stderr: spec.stderr.to_owned(),
            environment: spec.environment.clone(),
        },
        spec.removed,
    )
    .map_err(|error| error.to_string())?;
    let result: Result<()> = (|| {
        loop {
            let extent = fs::metadata(spec.stdout)
                .map_err(|error| error.to_string())?
                .len()
                .checked_add(
                    fs::metadata(spec.stderr)
                        .map_err(|error| error.to_string())?
                        .len(),
                )
                .ok_or("Hosted output extent overflow.")?;
            if extent > 4 * 1024 * 1024 || Instant::now() >= spec.deadline {
                return Err(
                    "Hosted command exceeded its original aggregate/output allowance.".into(),
                );
            }
            if let Some(code) = child.try_wait().map_err(|error| error.to_string())? {
                record["completed"] = json!(true);
                record["exitCode"] = json!(code);
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        Ok(())
    })();
    let cleanup = child.stop(Duration::from_secs(5));
    record["cleanupConfirmed"] = json!(cleanup.is_ok());
    record["elapsedMilliseconds"] = json!(started.elapsed().as_millis());
    let mut stdout = String::new();
    let mut captured = 0_u64;
    let retain = record["exitCode"] != 0
        || [
            "wire-capture",
            "wire-rust-encoding",
            "queue-abi-capture",
            "queue-abi-rust-capture",
            "start-stop-wire-capture",
            "start-stop-rust-capture",
        ]
        .iter()
        .any(|name| record["name"] == *name);
    for (field, path) in [("log", spec.stdout), ("stderr", spec.stderr)] {
        if let Ok(metadata) = fs::metadata(path) {
            captured = captured.saturating_add(metadata.len());
            if metadata.len() == 0 {
                fs::remove_file(path).map_err(|error| error.to_string())?;
                record[format!("{field}Empty")] = json!(true);
            } else {
                record[field] = super::identity(path)?;
                if field == "log" && metadata.len() <= 4 * 1024 * 1024 {
                    stdout = String::from_utf8_lossy(
                        &fs::read(path).map_err(|error| error.to_string())?,
                    )
                    .into_owned();
                }
                if !retain {
                    record[format!("{field}Observation")] = record[field].take();
                    record
                        .as_object_mut()
                        .ok_or("Hosted command record must remain an object.")?
                        .remove(field);
                    record[format!("{field}Retained")] = json!(false);
                    fs::remove_file(path).map_err(|error| error.to_string())?;
                }
            }
        } else {
            record[format!("{field}Unavailable")] = json!(true);
        }
    }
    result?;
    cleanup.map_err(|error| error.to_string())?;
    super::require(
        captured <= 4 * 1024 * 1024,
        "Hosted command output exceeded its original combined bound.",
    )?;
    Ok(stdout)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hosted_control_expired_deadline_stops_owned_command() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "Bonsai-Hexagon-Control-{}",
            crate::startup_process::unique()
        ));
        fs::create_dir(&root).map_err(|error| error.to_string())?;
        let executable = crate::startup_process::resolve(std::ffi::OsStr::new("cmd.exe"))?;
        let arguments = vec!["/d".into(), "/c".into(), "exit 0".into()];
        let spec = Spec {
            executable: &executable,
            arguments: &arguments,
            directory: &root,
            environment: &BTreeMap::new(),
            removed: &[],
            stdout: &root.join("stdout.log"),
            stderr: &root.join("stderr.log"),
            deadline: Instant::now(),
        };
        let mut record = json!({"completed":false});
        let result = run(&spec, &mut record);
        assert!(result.is_err());
        assert_eq!(record["cleanupConfirmed"], true);
        fs::remove_dir_all(root).map_err(|error| error.to_string())?;
        Ok(())
    }
}
