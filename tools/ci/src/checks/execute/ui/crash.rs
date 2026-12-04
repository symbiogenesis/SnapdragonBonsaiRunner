//! Hosted Windows ARM64 dump capture under the existing Rust check Job.

use std::{
    ffi::OsString,
    fs::{self, File, OpenOptions},
    io::{Read as _, Seek as _, SeekFrom, Write as _},
    os::windows::fs::OpenOptionsExt as _,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use bonsai_windows_process::{OwnedProcess, ToolProcessSpec};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::super::{
    Execution, MAX_LOG_BYTES, read_log, run_command_with_deadline, validate_external_output_path,
};
use crate::Result;

const ACCESS_VIOLATION: u32 = 0xC000_0005;
const DUMP_MAX: u64 = 16 * 1024 * 1024;
const IMAGE_MAX: u64 = 64 * 1024 * 1024;
const SYMBOLS_MAX: u64 = 128 * 1024 * 1024;
const PROBE_BUDGET: Duration = Duration::from_secs(10);
const WORKER: &str = "hosted-ui-debug-worker";
const PROBE: &str = "hosted-ui-debug-probe";

pub(super) fn hosted() -> bool {
    std::env::var("GITHUB_ACTIONS").as_deref() == Ok("true")
        && std::env::var("RUNNER_ENVIRONMENT").as_deref() == Ok("github-hosted")
        && std::env::var("RUNNER_OS").as_deref() == Ok("Windows")
        && std::env::var("RUNNER_ARCH").as_deref() == Ok("ARM64")
}

pub(super) fn find_symbols(messages: &str, executable: &Path, root: &Path) -> Result<PathBuf> {
    let manifest =
        fs::canonicalize(root.join("src/chat-ui/Cargo.toml")).map_err(|error| error.to_string())?;
    let symbols = executable.with_extension("pdb");
    for event in messages
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
    {
        if event["reason"] != "compiler-artifact"
            || event["executable"].as_str().map(Path::new) != Some(executable)
            || event["profile"]["test"] != true
            || event["target"]["name"] != "bonsai-chat"
        {
            continue;
        }
        let source = event["manifest_path"]
            .as_str()
            .ok_or("UI test artifact lacks a manifest.")?;
        if fs::canonicalize(source).map_err(|error| error.to_string())? != manifest {
            return Err(
                "UI debugging symbols came from a different Cargo package manifest.".into(),
            );
        }
        if event["filenames"].as_array().is_some_and(|files| {
            files
                .iter()
                .any(|value| value.as_str().map(Path::new) == Some(symbols.as_path()))
        }) {
            validate_external_output_path(&symbols)?;
            let metadata = fs::symlink_metadata(&symbols).map_err(|error| error.to_string())?;
            if metadata.is_file()
                && !super::super::is_link(&metadata)
                && (1..=SYMBOLS_MAX).contains(&metadata.len())
            {
                return Ok(symbols);
            }
        }
    }
    Err("Cargo did not identify the exact UI test PDB alongside its executable.".into())
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    executable: PathBuf,
    arguments: Vec<String>,
    working_directory: PathBuf,
    stdout: PathBuf,
    stderr: PathBuf,
    dump: PathBuf,
    timeout_millis: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct DebugExit {
    exit_code: u32,
    fault: Option<Fault>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Fault {
    thread_id: u32,
    address: u64,
    dump_bytes: Option<u64>,
    dump_error: Option<String>,
}

fn validate_debug_working_directory(
    path: &Path,
    request_directory: &Path,
    workspace: Option<&Path>,
) -> Result<()> {
    let package = workspace.map(|root| root.join("src/chat-ui"));
    if path != request_directory && package.as_deref() != Some(path) {
        return Err("UI debugger working directory differs from its fixture or package.".into());
    }
    if !path.is_absolute()
        || !matches!(
            path.components().next(),
            Some(std::path::Component::Prefix(prefix))
                if matches!(prefix.kind(), std::path::Prefix::Disk(_))
        )
    {
        return Err("UI debugger working directory must use an absolute local drive path.".into());
    }
    crate::command::native_source_inventory::plain_ancestors(path)?;
    if !path.is_dir() {
        return Err("UI debugger working directory must be an existing directory.".into());
    }
    Ok(())
}

pub(in crate::command) fn run_worker(arguments: &[OsString]) -> Result<String> {
    if !hosted() {
        return Err("The UI dump worker is confined to hosted Windows ARM64 CI.".into());
    }
    if arguments.len() == 1 && arguments.first().is_some_and(|value| value == PROBE) {
        bonsai_windows_process::raise_debug_fixture_exception();
        return Err("Synthetic native exception unexpectedly returned.".into());
    }
    let [command, request_path] = arguments else {
        return Err("Expected the hosted UI debugger and a bounded request path.".into());
    };
    if command != WORKER {
        return Err("Unexpected hosted debugger command.".into());
    }
    let request_path = Path::new(request_path);
    validate_external_output_path(request_path)?;
    let file = File::open(request_path).map_err(|error| error.to_string())?;
    let bytes = crate::impact::workspace::read_bounded_stream(
        file,
        64 * 1024,
        "Hosted debugger request exceeded its byte bound.",
    )?;
    let request: Request = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
    if request.timeout_millis == 0 {
        return Err("Hosted debugger requires a remaining time allowance.".into());
    }
    let deadline = Instant::now()
        .checked_add(Duration::from_millis(request.timeout_millis))
        .ok_or("Hosted debugger deadline overflowed.")?;
    let request_directory = request_path
        .parent()
        .ok_or("UI debugger request directory is missing.")?;
    let workspace = std::env::var_os("GITHUB_WORKSPACE").map(PathBuf::from);
    validate_debug_working_directory(
        &request.working_directory,
        request_directory,
        workspace.as_deref(),
    )?;
    for path in [
        &request.executable,
        &request.stdout,
        &request.stderr,
        &request.dump,
    ] {
        validate_external_output_path(path)?;
    }
    let spec = ToolProcessSpec {
        executable: request.executable,
        arguments: request.arguments.into_iter().map(Into::into).collect(),
        working_directory: request.working_directory,
        stdout: request.stdout,
        stderr: request.stderr,
        // The worker already received the owning check's child-only overlay.
        environment: std::collections::BTreeMap::new(),
    };
    let result = OwnedProcess::run_tool_with_crash_dump(&spec, &request.dump, deadline, DUMP_MAX)
        .map_err(|error| error.to_string())?;
    let outcome = DebugExit {
        exit_code: result.exit_code,
        fault: result.fault.map(|fault| Fault {
            thread_id: fault.thread_id,
            address: fault.address,
            dump_bytes: fault.dump_bytes,
            dump_error: fault.dump_error,
        }),
    };
    serde_json::to_string(&outcome).map_err(|error| error.to_string())
}

impl Execution<'_> {
    pub(super) fn qualify_ui_dump(&self, deadline: Instant, record: &mut Value) -> Result<()> {
        let revision = std::env::var("GITHUB_SHA").map_err(|error| error.to_string())?;
        if !crate::impact::workspace::is_lower_hex(&revision, 40) {
            return Err("Hosted debugger requires the exact checked source revision.".into());
        }
        let probe_deadline = deadline.min(Instant::now() + PROBE_BUDGET);
        let dump = self.work.join("ui-dump-probe.dmp");
        let spec = ToolProcessSpec {
            executable: std::env::current_exe().map_err(|error| error.to_string())?,
            arguments: vec![PROBE.into()],
            working_directory: self.work.to_path_buf(),
            stdout: self.work.join("ui-dump-probe.stdout"),
            stderr: self.work.join("ui-dump-probe.stderr"),
            environment: std::collections::BTreeMap::new(),
        };
        let result = self.debug_tool(&spec, &dump, "ui-dump-probe", probe_deadline);
        match result.and_then(|outcome| {
            let fault = outcome
                .fault
                .ok_or("Synthetic exception did not report an access violation.")?;
            if outcome.exit_code != ACCESS_VIOLATION {
                return Err("Synthetic exception did not preserve its native exit status.".into());
            }
            validate_dump(&dump, &fault)?;
            fs::remove_file(&dump).map_err(|error| error.to_string())?;
            Ok(outcome.exit_code)
        }) {
            Ok(code) => {
                record["CrashProbe"] = json!({"Passed": true, "ExitCode": code});
                Ok(())
            }
            Err(error) => {
                record["CrashProbe"] = json!({"Passed": false, "Error": error});
                Err(error)
            }
        }
    }

    pub(super) fn run_debugged_ui(
        &self,
        spec: &ToolProcessSpec,
        symbols: &Path,
        deadline: Instant,
        log: &Path,
        record: &mut Value,
    ) -> Result<(u32, String)> {
        // Deny write/delete access to the exact Cargo outputs until the native
        // process and any selected evidence copies have finished.
        let _image = OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(&spec.executable)
            .map_err(|error| error.to_string())?;
        let _symbols = OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(symbols)
            .map_err(|error| error.to_string())?;
        let pending = self.work.join("ui-crash.dmp");
        let outcome = self.debug_tool(spec, &pending, "ui-test-debugger", deadline)?;
        if let Some(fault) = outcome.fault.as_ref() {
            let mut evidence = json!({
                "FaultThreadId": fault.thread_id,
                "FaultAddress": format!("0x{:016x}", fault.address),
                "ExitCode": outcome.exit_code,
            });
            match validate_dump(&pending, fault).and_then(|()| {
                retain_crash_files(&spec.executable, symbols, &pending, self.evidence, deadline)
            }) {
                Ok(files) => evidence["Files"] = files,
                Err(error) => evidence["Error"] = error.into(),
            }
            record["CrashCapture"] = evidence;
        } else if outcome.exit_code == ACCESS_VIOLATION {
            record["CrashCapture"] = json!({
                "ExitCode": outcome.exit_code,
                "Error": "The process exited with an access-violation status without a second-chance debug event."
            });
        }

        let stdout = read_log(&spec.stdout)?;
        let stderr = read_log(&spec.stderr)?;
        let mut combined = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(log)
            .map_err(|error| error.to_string())?;
        combined
            .write_all(&stdout)
            .and_then(|()| combined.write_all(&stderr))
            .map_err(|error| error.to_string())?;
        if outcome.exit_code != 0 {
            super::super::write_failure_logs(&mut std::io::stderr().lock(), spec);
        }
        Ok((
            outcome.exit_code,
            String::from_utf8_lossy(&stdout).into_owned(),
        ))
    }

    fn debug_tool(
        &self,
        spec: &ToolProcessSpec,
        dump: &Path,
        name: &str,
        deadline: Instant,
    ) -> Result<DebugExit> {
        let arguments = spec
            .arguments
            .iter()
            .map(|value| {
                value
                    .to_str()
                    .map(str::to_owned)
                    .ok_or("Hosted debugger arguments must be Unicode.")
            })
            .collect::<std::result::Result<_, _>>()?;
        let request = Request {
            executable: spec.executable.clone(),
            arguments,
            working_directory: spec.working_directory.clone(),
            stdout: spec.stdout.clone(),
            stderr: spec.stderr.clone(),
            dump: dump.to_path_buf(),
            timeout_millis: u64::try_from(
                deadline
                    .saturating_duration_since(Instant::now())
                    .as_millis(),
            )
            .map_err(|error| error.to_string())?,
        };
        let request_path = self.work.join(format!("{name}.json"));
        let mut request_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&request_path)
            .map_err(|error| error.to_string())?;
        serde_json::to_writer(&mut request_file, &request).map_err(|error| error.to_string())?;
        drop(request_file);
        let helper = ToolProcessSpec {
            executable: std::env::current_exe().map_err(|error| error.to_string())?,
            arguments: vec![WORKER.into(), request_path.into_os_string()],
            working_directory: self.work.to_path_buf(),
            stdout: self.work.join(format!("{name}-debugger.stdout")),
            stderr: self.work.join(format!("{name}-debugger.stderr")),
            environment: spec.environment.clone(),
        };
        let log = self.work.join(format!("{name}-debugger.log"));
        let watched = [
            (spec.stdout.clone(), MAX_LOG_BYTES),
            (spec.stderr.clone(), MAX_LOG_BYTES),
            (dump.to_path_buf(), DUMP_MAX),
        ];
        let (code, out) = run_command_with_deadline(
            &helper,
            Some(deadline),
            &["GITHUB_TOKEN".into(), "GH_TOKEN".into()],
            &watched,
            true,
            &log,
        )?;
        if code != 0 {
            let detail = String::from_utf8_lossy(&read_log(&helper.stderr)?)
                .trim()
                .to_owned();
            return Err(format!(
                "Hosted UI debugger failed with exit status {code}. {detail}"
            ));
        }
        serde_json::from_str(&out).map_err(|error| error.to_string())
    }
}

fn take_u32(bytes: &[u8]) -> Result<u32> {
    let value: [u8; 4] = bytes.try_into().map_err(|_| "Malformed minidump field.")?;
    Ok(u32::from_le_bytes(value))
}

fn validate_dump(path: &Path, fault: &Fault) -> Result<()> {
    let len = fault.dump_bytes.ok_or_else(|| {
        fault
            .dump_error
            .clone()
            .unwrap_or_else(|| "DbgHelp produced no bounded dump.".into())
    })?;
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    if !(32..=DUMP_MAX).contains(&len) || file.metadata().map_err(|e| e.to_string())?.len() != len {
        return Err("Minidump length disagrees with the bounded capture receipt.".into());
    }
    let mut header = [0; 32];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    let streams = take_u32(&header[8..12])?;
    let directory = u64::from(take_u32(&header[12..16])?);
    if &header[..4] != b"MDMP"
        || !(1..=64).contains(&streams)
        || directory < 32
        || directory.saturating_add(u64::from(streams) * 12) > len
    {
        return Err("Malformed minidump header or stream directory.".into());
    }
    file.seek(SeekFrom::Start(directory))
        .map_err(|e| e.to_string())?;
    let mut exception = None;
    for _ in 0..streams {
        let mut item = [0; 12];
        file.read_exact(&mut item).map_err(|e| e.to_string())?;
        let kind = take_u32(&item[..4])?;
        let size = u64::from(take_u32(&item[4..8])?);
        let offset = u64::from(take_u32(&item[8..])?);
        // Stream kind 6 holds the original exception and faulting context.
        if kind == 6
            && (size < 32
                || offset.saturating_add(size) > len
                || exception.replace(offset).is_some())
        {
            return Err("Malformed minidump exception stream.".into());
        }
    }
    let offset = exception.ok_or("Minidump lacks an exception stream.")?;
    let mut data = [0; 32];
    file.seek(SeekFrom::Start(offset))
        .and_then(|_| file.read_exact(&mut data))
        .map_err(|e| e.to_string())?;
    let address = u64::from_le_bytes(
        data[24..32]
            .try_into()
            .map_err(|_| "Malformed minidump exception address.")?,
    );
    if take_u32(&data[..4])? != fault.thread_id
        || take_u32(&data[8..12])? != ACCESS_VIOLATION
        || address != fault.address
    {
        return Err("Minidump exception disagrees with the retained debug event.".into());
    }
    Ok(())
}

fn retain_crash_files(
    image: &Path,
    pdb: &Path,
    dump: &Path,
    evidence: &Path,
    deadline: Instant,
) -> Result<Value> {
    let image_name = image
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or("Missing UI image name.")?;
    let pdb_name = pdb
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .ok_or("Missing UI PDB name.")?;
    let destination = evidence.join("ui-crash");
    fs::create_dir(&destination).map_err(|error| error.to_string())?;
    let result = (|| -> Result<Value> {
        let files = [
            ("ui-test.dmp", dump, DUMP_MAX),
            (image_name, image, IMAGE_MAX),
            (pdb_name, pdb, SYMBOLS_MAX),
        ];
        let retained = files
            .into_iter()
            .map(|(name, path, limit)| {
                copy_bound(path, &destination.join(name), name, limit, deadline)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(json!(retained))
    })();
    if result.is_err() {
        // This invocation owns the freshly created, fixed-child directory.
        for name in ["ui-test.dmp", image_name, pdb_name] {
            match fs::remove_file(destination.join(name)) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.to_string()),
            }
        }
        fs::remove_dir(&destination).map_err(|error| error.to_string())?;
    }
    result
}

fn copy_bound(
    source: &Path,
    destination: &Path,
    name: &str,
    limit: u64,
    deadline: Instant,
) -> Result<Value> {
    validate_external_output_path(source)?;
    let mut input = File::open(source).map_err(|error| error.to_string())?;
    let expected = input.metadata().map_err(|error| error.to_string())?.len();
    if !(1..=limit).contains(&expected) {
        return Err(format!(
            "Crash input {name} is empty or exceeds its byte bound."
        ));
    }
    let mut output = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(destination)
        .map_err(|error| error.to_string())?;
    let mut buffer = vec![0; 64 * 1024];
    let buffer_len = u64::try_from(buffer.len()).map_err(|error| error.to_string())?;
    let mut left = expected;
    while left != 0 {
        if Instant::now() >= deadline {
            return Err("Crash evidence retention exceeded its original deadline.".into());
        }
        let chunk_bytes = left.min(buffer_len);
        let count = usize::try_from(chunk_bytes).map_err(|error| error.to_string())?;
        input
            .read_exact(&mut buffer[..count])
            .and_then(|()| output.write_all(&buffer[..count]))
            .map_err(|error| error.to_string())?;
        left -= chunk_bytes;
    }
    if input.metadata().map_err(|error| error.to_string())?.len() != expected {
        return Err(format!(
            "Crash input {name} changed length during retention."
        ));
    }
    output
        .flush()
        .and_then(|()| output.rewind())
        .map_err(|error| error.to_string())?;
    let sha256 = bonsai_native_hash::hash_reader(&mut output, expected, &mut buffer, &mut || {
        if Instant::now() >= deadline {
            return Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "Crash evidence deadline expired.",
            ));
        }
        Ok(())
    })
    .map(const_hex::encode)
    .map_err(|error| error.to_string())?;
    Ok(json!({"Name": name, "Bytes": expected, "Sha256": sha256}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debugger_preserves_the_package_working_directory_and_external_artifact_policy() -> Result<()>
    {
        let scratch = crate::impact::workspace::ScratchDir::new("BonsaiUiDebuggerPaths")?;
        let workspace = scratch.0.join("workspace");
        let package = workspace.join("src/chat-ui");
        let request = scratch.0.join("request");
        fs::create_dir_all(&package).map_err(|error| error.to_string())?;
        fs::create_dir(workspace.join(".git")).map_err(|error| error.to_string())?;
        fs::create_dir(&request).map_err(|error| error.to_string())?;

        assert!(validate_external_output_path(&package).is_err());
        validate_debug_working_directory(&package, &request, Some(&workspace))?;
        validate_debug_working_directory(&request, &request, None)?;
        assert!(validate_debug_working_directory(&workspace, &request, Some(&workspace)).is_err());
        assert!(validate_debug_working_directory(&package, &request, None).is_err());
        assert!(validate_external_output_path(&package.join("untrusted.dmp")).is_err());
        validate_external_output_path(&request.join("fixture.dmp"))
    }
}
