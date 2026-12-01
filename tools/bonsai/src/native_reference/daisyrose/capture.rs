//! Source-bound owner capture for the active PQ2 DaisyRose CPU control.

use std::{
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use bonsai_artifacts::{ArtifactError, VerifiedFile};
use bonsai_cpu_policy::{hardware::SnapdragonFamily, power};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    TOKEN, checker, compare_with_layout, configured_scale, decode, directory, integer,
    is_lower_hex, read_match, require, sha256, state_layout, text,
};

const BUDGET_SECONDS: u64 = 300;
const ARM_EXECUTION_SECONDS: u64 = 55;
const ARM_SUPERVISION_SECONDS: u64 = 68;
const ARM_RESERVE_SECONDS: u64 = 70;
const RETENTION_RESERVE_SECONDS: u64 = 30;
const LOG_LIMIT: u64 = 65_536;
const LANES: [&str; 3] = ["absent", "loaded-zero", "configured"];
const FIXED_WORK: &str = "Verify the pinned native checker, PQ2 weights and DaisyRose adapter. Run three fresh one-token F16 CPU forwards, compare absent and loaded-zero state and configured logits, and retain the source, power and teardown receipts under one deadline.";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    operation: String,
    evidence_directory: PathBuf,
    capture_tools: PathBuf,
    capture_tools_sha256: String,
    capture_runner_revision: String,
    model_path: PathBuf,
    adapter_path: PathBuf,
    backend: String,
    row_workers: u8,
    workload_predeclared: bool,
    estimated_seconds: u64,
}

struct Clock {
    frequency: u64,
    started: u64,
    deadline: u64,
}

impl Clock {
    fn start() -> crate::Result<Self> {
        let (started, frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
        require(
            (1..=1_000_000_000_000).contains(&frequency),
            "Invalid native clock frequency.",
        )?;
        let deadline = started
            .checked_add(BUDGET_SECONDS * frequency)
            .ok_or("DaisyRose capture deadline overflowed.")?;
        Ok(Self {
            frequency,
            started,
            deadline,
        })
    }

    fn reserve(&self, seconds: u64) -> crate::Result<u64> {
        let (now, frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
        require(
            frequency == self.frequency
                && now >= self.started
                && self.deadline.saturating_sub(now) > seconds * self.frequency,
            "Original DaisyRose allowance cannot fit the remaining fixed work.",
        )?;
        Ok(now)
    }

    fn verify(&self, path: &Path, bytes: u64, hash: &str) -> crate::Result<VerifiedFile> {
        let reserve = ARM_RESERVE_SECONDS * 3 + RETENTION_RESERVE_SECONDS;
        VerifiedFile::verify_with(path, bytes, hash, || {
            self.reserve(reserve)
                .map(|_| ())
                .map_err(|_| ArtifactError::Cancelled)
        })
        .map_err(|error| format!("Verify {}: {error}", path.display()))
    }
}

impl Request {
    fn arguments(&self, directory: &Path, scale: Option<f32>) -> crate::Result<Vec<String>> {
        let argument = |path: &Path| {
            path.to_str()
                .map(str::to_owned)
                .ok_or("Checker paths must be Unicode.")
        };
        let mut args = vec![
            "--bonsai-2-5".into(),
            "pq2".into(),
            "--row-workers".into(),
            self.row_workers.to_string(),
        ];
        if let Some(scale) = scale {
            args.extend([
                "--multi-rank-adapter".into(),
                format!("{}:{scale}", argument(&self.adapter_path)?),
            ]);
        }
        args.extend([
            "forward".into(),
            argument(&self.model_path)?,
            argument(directory)?,
            self.backend.clone(),
            TOKEN.to_string(),
        ]);
        Ok(args)
    }

    fn compare_request(&self) -> Value {
        json!({
            "captureTools": self.capture_tools, "captureToolsSha256": self.capture_tools_sha256,
            "captureRunnerRevision": self.capture_runner_revision, "backend": self.backend,
            "rowWorkers": self.row_workers, "absent": self.evidence_directory.join(LANES[0]),
            "loadedZero": self.evidence_directory.join(LANES[1]),
            "configured": self.evidence_directory.join(LANES[2]),
        })
    }
}

pub(in crate::native_reference) fn run(value: Value) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    require(
        cfg!(target_arch = "aarch64")
            && request.operation == "daisyrose-cpu-capture"
            && request.workload_predeclared
            && (241..=BUDGET_SECONDS).contains(&request.estimated_seconds)
            && ["scalar", "neon"].contains(&request.backend.as_str())
            && [1, 4].contains(&request.row_workers)
            && is_lower_hex(&request.capture_runner_revision, 40)
            && is_lower_hex(&request.capture_tools_sha256, 64),
        "Select the predeclared native DaisyRose CPU capture and reviewed checker producer.",
    )?;
    let clock = Clock::start()?;
    let before = crate::host_cpu::power_snapshot();
    let root = &request.evidence_directory;
    let setup = bonsai_artifacts::validate_external_path(root)
        .map_err(|error| error.to_string())
        .and_then(|()| fs::create_dir(root).map_err(|error| error.to_string()));
    if let Err(error) = setup {
        return Err(format!(
            "DaisyRose evidence setup failed: {error}. Power before: {before}. Power after: {}.",
            crate::host_cpu::power_snapshot()
        ));
    }
    let output = root.join("owner.json");
    let mut report = json!({
        "schemaVersion": 1, "status": "running", "fixedWork": FIXED_WORK,
        "budgetSeconds": BUDGET_SECONDS, "estimatedSeconds": request.estimated_seconds,
        "clockFrequency": clock.frequency, "startedTick": clock.started, "deadlineTick": clock.deadline,
        "captureRunnerRevision": request.capture_runner_revision, "captureToolsSha256": request.capture_tools_sha256,
        "backend": request.backend, "rowWorkers": request.row_workers, "token": TOKEN, "kvCache": "f16",
        "powerBefore": before, "powerAfter": power::unknown_snapshot(), "arms": [],
        "captureExecutionAuthenticated": false, "performanceQualified": false,
        "writerBasisQualified": false, "rollbackQualified": false, "tiledQualified": false,
        "acceleratorQualified": false, "defaultMayChange": false,
    });
    let result = crate::native_qualification::save_report(&output, &report)
        .and_then(|()| capture(&request, &clock, &mut report))
        .and_then(|()| clock.reserve(2).map(|_| ()));
    report["powerAfter"] = crate::host_cpu::power_snapshot();
    report["powerConditions"] =
        power::compare_endpoints(&report["powerBefore"], &report["powerAfter"]);
    report["armPowerConditions"] = power::compare_samples(
        report["arms"]
            .as_array()
            .ok_or("Missing DaisyRose arm receipts.")?,
    );
    match &result {
        Ok(()) => {
            report["captureExecutionAuthenticated"] = json!(true);
            report["status"] = report["comparison"]["status"].clone();
        }
        Err(error) => {
            report["status"] = json!("capture-failed");
            report["failure"] = json!(error);
        }
    }
    crate::native_qualification::save_report(&output, &report)?;
    if result.is_ok() && clock.reserve(0).is_err() {
        report["status"] = json!("capture-failed");
        report["captureExecutionAuthenticated"] = json!(false);
        report["failure"] = json!("Owner receipt publication exhausted the original allowance.");
        crate::native_qualification::save_report(&output, &report)?;
        return Err(format!(
            "DaisyRose capture exceeded its allowance. Evidence: {}",
            output.display()
        ));
    }
    result.map_err(|error| format!("{error} Evidence: {}", output.display()))?;
    Ok(report)
}

fn capture(request: &Request, clock: &Clock, report: &mut Value) -> crate::Result<()> {
    let host = bonsai_windows_process::native_build_host().map_err(|error| error.to_string())?;
    let device = SnapdragonFamily::from_processor_name(&host.processor_name)
        .ok_or("DaisyRose owner capture requires Snapdragon X Elite or X2 Elite Extreme.")?;
    report["deviceModel"] = json!(device.device_model());
    report["processorName"] = json!(host.processor_name);
    report["windowsVersion"] = json!(host.windows_version);
    let available = bonsai_windows_process::available_disk_bytes(&request.evidence_directory)
        .map_err(|error| error.to_string())?;
    require(
        available >= 1_073_741_824,
        "DaisyRose capture requires 1 GiB of free evidence storage.",
    )?;

    let model_lock = decode(include_bytes!(
        "../../../../../config/bonsai-2-5-27b.lock.json"
    ))?;
    let model = &model_lock["variants"]["pq2"];
    let adapter = decode(include_bytes!(
        "../../../../../config/daisyrose-lora.lock.json"
    ))?;
    let runtime = decode(include_bytes!(
        "../../../../../config/prism-inference.lock.json"
    ))?;
    crate::bounded_input::validate_plain_absolute(&request.capture_tools)?;
    let receipt = decode(&read_match(
        &request.capture_tools,
        LOG_LIMIT,
        None,
        Some(&request.capture_tools_sha256),
    )?)?;
    require(
        receipt["SchemaVersion"] == 4 && adapter["baseModelSha256"] == model["sha256"],
        "DaisyRose capture requires the current checker package and active PQ2 adapter lock.",
    )?;
    let image = checker(
        &receipt,
        &runtime,
        &request.capture_runner_revision,
        request.row_workers,
    )?;
    let executable = request.capture_tools.with_file_name(text(&image, "Name")?);
    let _checker = clock.verify(
        &executable,
        integer(&image, "Bytes")?,
        text(&image, "Sha256")?,
    )?;
    crate::startup_cache::assert_arm64(&executable)?;
    let _model = clock.verify(
        &request.model_path,
        integer(model, "bytes")?,
        text(model, "sha256")?,
    )?;
    let _adapter = clock.verify(
        &request.adapter_path,
        integer(&adapter, "bytes")?,
        text(&adapter, "sha256")?,
    )?;
    report["checker"] = image;
    report["prismSource"] = receipt["RustSource"].clone();
    report["modelSha256"] = model["sha256"].clone();
    report["adapterSha256"] = adapter["sha256"].clone();
    let parent_creation = bonsai_windows_process::current_process_creation_time()
        .map_err(|error| error.to_string())?;
    let scale = configured_scale(&adapter)?;
    for (index, (lane, scale)) in LANES
        .into_iter()
        .zip([None, Some(0.0), Some(scale)])
        .enumerate()
    {
        let remaining = u64::try_from(LANES.len() - index).map_err(|error| error.to_string())?;
        clock.reserve(remaining * ARM_RESERVE_SECONDS + RETENTION_RESERVE_SECONDS)?;
        let directory = request.evidence_directory.join(lane);
        fs::create_dir(&directory).map_err(|error| error.to_string())?;
        let arguments = request.arguments(&directory, scale)?;
        let start = clock.reserve(1)?;
        let deadline = start + ARM_EXECUTION_SECONDS * clock.frequency;
        let before = crate::host_cpu::power_snapshot();
        let arm = json!({
            "name": lane, "arguments": arguments, "startedTick": start, "executionDeadlineTick": deadline,
            "powerBefore": before, "powerAfter": power::unknown_snapshot(),
        });
        report["arms"]
            .as_array_mut()
            .ok_or("Missing DaisyRose arm receipts.")?
            .push(arm);
        crate::native_qualification::save_report(
            &request.evidence_directory.join("owner.json"),
            report,
        )?;
        let result = crate::completion::run_before_tick(
            json!({
                "schemaVersion": 1, "executable": executable, "arguments": arguments,
                "workingDirectory": directory, "evidenceDirectory": directory,
                "artifacts": [], "memoryLimitBytes": 12_884_901_888_u64,
                "requiredAvailableBytes": 17_179_869_184_u64, "physicalReserveBytes": 4_294_967_296_u64,
                "timeoutSeconds": ARM_EXECUTION_SECONDS, "totalTimeoutSeconds": ARM_SUPERVISION_SECONDS,
                "stdoutLimitBytes": LOG_LIMIT, "stderrLimitBytes": LOG_LIMIT, "requireNonemptyStdout": true,
                "ciOnly": false, "parentProcessId": std::process::id(), "parentCreationTimeFileTime": parent_creation,
            }),
            deadline,
            clock.frequency,
        );
        let after = crate::host_cpu::power_snapshot();
        let arm = &mut report["arms"][index];
        arm["powerAfter"] = after.clone();
        arm["powerConditions"] = power::compare_endpoints(&before, &after);
        let supervision = read_match(&directory.join("supervision.json"), LOG_LIMIT, None, None);
        if let Ok(bytes) = &supervision {
            arm["supervisionSha256"] = json!(sha256(bytes));
            if let Ok(receipt) = decode(bytes) {
                for field in [
                    "ModelProcessStarted",
                    "ExitCode",
                    "OwnedJobEmpty",
                    "CleanupSucceeded",
                ] {
                    arm[field] = receipt[field].clone();
                }
            }
        }
        let stderr = retain_capture(&directory.join("stderr.txt"));
        if let Ok(bytes) = &stderr {
            arm["stderrBytes"] = json!(bytes);
        }
        let stdout = retain_capture(&directory.join("stdout.txt"));
        if let Ok(bytes) = &stdout {
            arm["stdoutBytes"] = json!(bytes);
        }
        let completion = result?;
        supervision?;
        stderr?;
        stdout?;
        require(
            completion["OwnedJobEmpty"] == true && completion["CleanupSucceeded"] == true,
            "DaisyRose supervision did not prove Job teardown.",
        )?;
    }

    let layout = state_layout();
    let comparison = compare_with_layout(&request.compare_request(), &layout, || {
        clock.reserve(5).map(|_| ())
    })?;
    report["comparison"] = comparison;
    // The configured control has no state replay consumer. Its forward emits
    // these same fixed components, so remove them by name without recursing.
    let configured = request.evidence_directory.join(LANES[2]);
    self::directory(&configured.join("state-0"))?;
    for (name, _) in layout {
        clock.reserve(5)?;
        fs::remove_file(configured.join(name)).map_err(|error| error.to_string())?;
    }
    fs::remove_dir(configured.join("state-0")).map_err(|error| error.to_string())?;
    Ok(())
}

fn retain_capture(path: &Path) -> crate::Result<Option<usize>> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.to_string()),
        Ok(_) => {}
    }
    let bytes = read_match(path, LOG_LIMIT, None, None)?;
    if bytes.iter().all(u8::is_ascii_whitespace) {
        fs::remove_file(path).map_err(|error| error.to_string())?;
    }
    Ok(Some(bytes.len()))
}
