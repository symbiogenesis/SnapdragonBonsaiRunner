//! Source-bound owner capture for the active PQ2 DaisyRose CPU control.

use std::{
    cell::Cell,
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

use crate::native_acceptance_budget::utc_ticks;

use bonsai_artifacts::{ArtifactError, VerifiedFile};
use bonsai_cpu_policy::{hardware::SnapdragonFamily, power};
use serde::Deserialize;
use serde_json::{Value, json};

use super::owner::{JOB_FIELDS, LANES};
use super::rollback;
use super::{
    TOKEN, checker, compare_with_layout, configured_scale, decode, directory, integer,
    is_lower_hex, read_match, require, sha256, state_layout, text,
};

const BUDGET_SECONDS: u64 = 300;
const UTC_TICKS_PER_SECOND: u128 = 10_000_000;
const LOG_LIMIT: u64 = 65_536;
const ROLLBACK_CAPTURE: &str = "daisyrose-rollback-capture";

struct Workload {
    mode: &'static str,
    description: &'static str,
    execution_seconds: u64,
    retention_seconds: u64,
}

impl Workload {
    fn for_operation(operation: &str) -> Option<Self> {
        match operation {
            "daisyrose-cpu-capture" => Some(Self {
                mode: "forward",
                description: "Verify the pinned native checker, PQ2 weights and DaisyRose adapter. Run three fresh one-token F16 CPU forwards, compare absent and loaded-zero state and configured logits, and retain the source, power and teardown receipts under one deadline.",
                execution_seconds: 55,
                retention_seconds: 30,
            }),
            ROLLBACK_CAPTURE => Some(Self {
                mode: "rollback",
                description: "Verify the pinned native checker, PQ2 weights and DaisyRose adapter. Run one configured-scale F16 CPU cancellation and fresh-continuation check, replay four complete snapshots, and retain the source, power and teardown receipts under one deadline.",
                execution_seconds: 180,
                retention_seconds: 35,
            }),
            _ => None,
        }
    }

    const fn supervision_seconds(&self) -> u64 {
        self.execution_seconds + 13
    }

    const fn reserve(&self, remaining_arms: u64) -> u64 {
        remaining_arms * (self.supervision_seconds() + 2) + self.retention_seconds
    }
}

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
    owner_started_tick: u64,
    owner_started_utc: String,
    owner_clock_frequency: u64,
    owner_work_seconds: u64,
    work_deadline_tick: Option<u64>,
}

struct Clock {
    frequency: u64,
    started: u64,
    started_utc: u64,
    deadline: u64,
    effective_deadline: Cell<u64>,
}

impl Clock {
    fn from_owner(request: &Request) -> crate::Result<Self> {
        let clock = Self::from_request(request)?;
        clock.reserve(0)?;
        Ok(clock)
    }

    fn from_request(request: &Request) -> crate::Result<Self> {
        let frequency = request.owner_clock_frequency;
        require(
            (1..=1_000_000_000_000).contains(&frequency)
                && (1..=900).contains(&request.owner_work_seconds),
            "DaisyRose capture requires the original native clock frequency and owner allowance.",
        )?;
        let started = request.owner_started_tick;
        let started_utc = utc_ticks(&request.owner_started_utc)?;
        let deadline = started
            .checked_add(request.owner_work_seconds.min(BUDGET_SECONDS) * frequency)
            .ok_or("DaisyRose capture deadline overflowed.")?
            .min(request.work_deadline_tick.unwrap_or(u64::MAX));
        require(
            deadline > started && request.estimated_seconds <= (deadline - started) / frequency,
            "The predeclared estimate must fit the original DaisyRose allowance.",
        )?;
        Ok(Self {
            frequency,
            started,
            started_utc,
            deadline,
            effective_deadline: Cell::new(deadline),
        })
    }

    fn reserve(&self, seconds: u64) -> crate::Result<u64> {
        let (now, frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
        require(
            frequency == self.frequency,
            "The original DaisyRose native clock frequency differs.",
        )?;
        self.observe(now, utc_ticks(&bonsai_windows_process::utc_now())?, seconds)?;
        Ok(now)
    }

    fn observe(&self, now: u64, now_utc: u64, reserve: u64) -> crate::Result<()> {
        let monotonic_elapsed = now
            .checked_sub(self.started)
            .ok_or("The original DaisyRose monotonic start is in the future.")?;
        let wall_elapsed = now_utc
            .checked_sub(self.started_utc)
            .ok_or("The original DaisyRose UTC start is in the future.")?;
        let wall_elapsed =
            (u128::from(wall_elapsed) * u128::from(self.frequency)).div_ceil(UTC_TICKS_PER_SECOND);
        let charged = u128::from(monotonic_elapsed).max(wall_elapsed);
        let allowance = u128::from(self.deadline - self.started);
        let remaining =
            u64::try_from(allowance.saturating_sub(charged)).map_err(|error| error.to_string())?;
        let deadline = self
            .effective_deadline
            .get()
            .min(now.saturating_add(remaining));
        self.effective_deadline.set(deadline);
        require(
            deadline.saturating_sub(now) > reserve * self.frequency,
            "Original DaisyRose allowance cannot fit the remaining fixed work.",
        )
    }

    fn verify(
        &self,
        path: &Path,
        bytes: u64,
        hash: &str,
        reserve: u64,
    ) -> crate::Result<VerifiedFile> {
        VerifiedFile::verify_with(path, bytes, hash, || {
            self.reserve(reserve)
                .map(|_| ())
                .map_err(|_| ArtifactError::Cancelled)
        })
        .map_err(|error| format!("Verify {}: {error}", path.display()))
    }
}

impl Request {
    fn arguments(
        &self,
        mode: &str,
        directory: &Path,
        scale: Option<f32>,
    ) -> crate::Result<Vec<String>> {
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
            mode.into(),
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
            "rollback": self.evidence_directory.join(rollback::LANE),
        })
    }
}

pub(in crate::native_reference) fn run(value: Value) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    let workload =
        Workload::for_operation(&request.operation).ok_or("Unsupported DaisyRose CPU workload.")?;
    let rollback = request.operation == ROLLBACK_CAPTURE;
    let arm_count = if rollback { 1 } else { 3 };
    require(
        cfg!(target_arch = "aarch64")
            && request.workload_predeclared
            && (workload.reserve(arm_count) + 1..=BUDGET_SECONDS)
                .contains(&request.estimated_seconds)
            && ["scalar", "neon"].contains(&request.backend.as_str())
            && [1, 4].contains(&request.row_workers)
            && is_lower_hex(&request.capture_runner_revision, 40)
            && is_lower_hex(&request.capture_tools_sha256, 64),
        "Select the predeclared native DaisyRose CPU capture and reviewed checker producer.",
    )?;
    let clock = Clock::from_owner(&request)?;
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
    let awake = bonsai_windows_process::SystemAwakeGuard::acquire()
        .map_err(|error| format!("Inhibit idle sleep during DaisyRose capture: {error}"));
    let mut report = json!({
        "schemaVersion": 1, "status": "running", "fixedWork": workload.description,
        "operation": request.operation,
        "maximumBudgetSeconds": BUDGET_SECONDS, "estimatedSeconds": request.estimated_seconds,
        "ownerWorkSeconds": request.owner_work_seconds, "inheritedDeadlineTick": request.work_deadline_tick,
        "clockFrequency": clock.frequency, "startedTick": clock.started,
        "startedUtc": request.owner_started_utc, "deadlineTick": clock.deadline,
        "captureRunnerRevision": request.capture_runner_revision, "captureToolsSha256": request.capture_tools_sha256,
        "backend": request.backend, "rowWorkers": request.row_workers, "token": TOKEN, "kvCache": "f16",
        "powerBefore": before, "powerAfter": power::unknown_snapshot(), "arms": [],
        "sleepInhibitionActive": awake.is_ok(),
        "captureExecutionAuthenticated": false, "performanceQualified": false,
        "writerBasisQualified": false, "rollbackQualified": false, "tiledQualified": false,
        "acceleratorQualified": false, "defaultMayChange": false,
    });
    let result = crate::native_qualification::save_report(&output, &report)
        .and_then(|()| awake.as_ref().map(|_| ()).map_err(Clone::clone))
        .and_then(|()| capture(&request, &clock, &workload, &mut report))
        .and_then(|()| clock.reserve(2).map(|_| ()));
    report["powerAfter"] = crate::host_cpu::power_snapshot();
    report["effectiveDeadlineTick"] = json!(clock.effective_deadline.get());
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

fn capture(
    request: &Request,
    clock: &Clock,
    workload: &Workload,
    report: &mut Value,
) -> crate::Result<()> {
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
    let scale = configured_scale(&adapter)?;
    let forward_arms = [
        (LANES[0], None),
        (LANES[1], Some(0.0)),
        (LANES[2], Some(scale)),
    ];
    let rollback_arms = [(rollback::LANE, Some(scale))];
    let arms: &[(&str, Option<f32>)] = if request.operation == ROLLBACK_CAPTURE {
        &rollback_arms
    } else {
        &forward_arms
    };
    let reserve = workload.reserve(u64::try_from(arms.len()).map_err(|error| error.to_string())?);
    let executable = request.capture_tools.with_file_name(text(&image, "Name")?);
    let _checker = clock.verify(
        &executable,
        integer(&image, "Bytes")?,
        text(&image, "Sha256")?,
        reserve,
    )?;
    crate::startup_cache::assert_arm64(&executable)?;
    let _model = clock.verify(
        &request.model_path,
        integer(model, "bytes")?,
        text(model, "sha256")?,
        reserve,
    )?;
    let _adapter = clock.verify(
        &request.adapter_path,
        integer(&adapter, "bytes")?,
        text(&adapter, "sha256")?,
        reserve,
    )?;
    report["checker"] = image;
    report["prismSource"] = receipt["RustSource"].clone();
    report["modelSha256"] = model["sha256"].clone();
    report["adapterSha256"] = adapter["sha256"].clone();
    let parent_creation = bonsai_windows_process::current_process_creation_time()
        .map_err(|error| error.to_string())?;
    for (index, &(lane, scale)) in arms.iter().enumerate() {
        let remaining = u64::try_from(arms.len() - index).map_err(|error| error.to_string())?;
        let reserve = workload.reserve(remaining);
        clock.reserve(reserve)?;
        let directory = request.evidence_directory.join(lane);
        fs::create_dir(&directory).map_err(|error| error.to_string())?;
        let arguments = request.arguments(workload.mode, &directory, scale)?;
        let start = clock.reserve(1)?;
        let deadline = start + workload.execution_seconds * clock.frequency;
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
        clock.reserve(reserve)?;
        let result = crate::completion::run_before_tick(
            json!({
                "schemaVersion": 1, "executable": executable, "arguments": arguments,
                "workingDirectory": directory, "evidenceDirectory": directory,
                "artifacts": [], "memoryLimitBytes": 12_884_901_888_u64,
                "requiredAvailableBytes": 17_179_869_184_u64, "physicalReserveBytes": 4_294_967_296_u64,
                "timeoutSeconds": workload.execution_seconds, "totalTimeoutSeconds": workload.supervision_seconds(),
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
                for field in JOB_FIELDS {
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

    if request.operation == ROLLBACK_CAPTURE {
        report["comparison"] =
            rollback::compare(&request.compare_request(), || clock.reserve(5).map(|_| ()))?;
        return Ok(());
    }
    let layout = state_layout("state-0/");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn daisyrose_owner_clock_caps_and_charges_original_deadlines() -> crate::Result<()> {
        let mut request: Request = serde_json::from_value(json!({
            "operation": "daisyrose-cpu-capture", "evidenceDirectory": "evidence",
            "captureTools": "tools", "captureToolsSha256": "hash", "captureRunnerRevision": "revision",
            "modelPath": "model", "adapterPath": "adapter", "backend": "neon", "rowWorkers": 4,
            "workloadPredeclared": true, "estimatedSeconds": 275,
            "ownerStartedTick": 100, "ownerStartedUtc": "2026-11-30T18:30:00.0000000Z",
            "ownerClockFrequency": 1000, "ownerWorkSeconds": 900,
        })).map_err(|error| error.to_string())?;
        assert_eq!(Clock::from_request(&request)?.deadline, 300_100);

        request.owner_work_seconds = 290;
        assert_eq!(Clock::from_request(&request)?.deadline, 290_100);
        request.work_deadline_tick = Some(280_100);
        let clock = Clock::from_request(&request)?;
        assert_eq!(clock.deadline, 280_100);

        // Five seconds of wall time and one second of monotonic time consume
        // five seconds. A later adjustment cannot extend that deadline.
        clock.observe(1_100, clock.started_utc + 50_000_000, 274)?;
        assert_eq!(clock.effective_deadline.get(), 276_100);
        clock.observe(2_100, clock.started_utc + 20_000_000, 273)?;
        assert_eq!(clock.effective_deadline.get(), 276_100);

        let clock = Clock::from_request(&request)?;
        clock.observe(2_100, clock.started_utc + 10_000_000, 277)?;
        assert_eq!(clock.effective_deadline.get(), 280_100);

        let clock = Clock::from_request(&request)?;
        assert!(clock.observe(99, clock.started_utc, 0).is_err());
        assert!(clock.observe(100, clock.started_utc - 1, 0).is_err());
        assert!(
            clock
                .observe(100, clock.started_utc + 2_799_999_999, 0)
                .is_err()
        );
        assert!(clock.observe(100, clock.started_utc, 0).is_err());

        request.work_deadline_tick = Some(275_099);
        assert!(Clock::from_request(&request).is_err());
        Ok(())
    }
}
