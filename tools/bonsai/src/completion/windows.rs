//! Windows implementation using the separately audited native process boundary.

use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{Read as _, Write as _};
use std::os::windows::fs::OpenOptionsExt as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use bonsai_artifacts::{ArtifactError, RuntimeSpec, VerifiedFile, VerifiedRuntime};
use bonsai_windows_credentials::validate_external_path;
use bonsai_windows_process::{OwnedProcess, ParentProcess, ProcessSpec, available_memory_bytes};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::Result;

const INTERVAL: Duration = Duration::from_secs(1);
const STOP_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Artifact {
    path: PathBuf,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Sample {
    id: String,
    arguments: Vec<String>,
    evidence_directory: PathBuf,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent wire switches select capture validation, CI policy and optional observations."
)]
struct Request {
    schema_version: u32,
    executable: PathBuf,
    arguments: Vec<String>,
    working_directory: PathBuf,
    evidence_directory: PathBuf,
    artifacts: Vec<Artifact>,
    samples: Option<Vec<Sample>>,
    runtime: Option<RuntimeSpec>,
    memory_limit_bytes: usize,
    required_available_bytes: u64,
    physical_reserve_bytes: u64,
    timeout_seconds: u64,
    total_timeout_seconds: Option<u64>,
    stdout_limit_bytes: Option<u64>,
    stderr_limit_bytes: Option<u64>,
    require_nonempty_stdout: bool,
    ci_only: bool,
    #[serde(default)]
    observe_cpu_conditions: bool,
    #[serde(default)]
    observe_output_progress: bool,
    parent_process_id: u32,
    parent_creation_time_file_time: u64,
    #[serde(skip)]
    execution_deadline: Option<(u64, u64)>,
}

impl Request {
    fn execution_wait(&self) -> Result<Duration> {
        let Some((deadline, frequency)) = self.execution_deadline else {
            return Ok(INTERVAL);
        };
        let (now, observed_frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
        if frequency != observed_frequency || frequency == 0 || now >= deadline {
            return Err("Original native execution deadline was reached or changed.".into());
        }
        let nanos = u128::from(deadline - now) * 1_000_000_000 / u128::from(frequency);
        let wait = Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX));
        Ok(INTERVAL.min(wait))
    }

    fn validate(&self) -> Result<()> {
        if self.schema_version != 1
            || self.memory_limit_bytes == 0
            || !(1..=3600).contains(&self.timeout_seconds)
            || self
                .total_timeout_seconds
                .is_some_and(|seconds| !(1..=240).contains(&seconds))
            || self.physical_reserve_bytes > self.required_available_bytes
            || self.artifacts.len() > 256
            || self.arguments.len() > 4096
            || (self.observe_output_progress && self.stdout_limit_bytes.is_none())
        {
            return Err("Invalid completion schema, limits or input count.".into());
        }
        for path in [
            &self.executable,
            &self.working_directory,
            &self.evidence_directory,
        ] {
            validate_external_path(path).map_err(|error| error.to_string())?;
        }
        if !self.executable.is_file()
            || !self.working_directory.is_dir()
            || !self.evidence_directory.is_dir()
        {
            return Err("Executable and external working/evidence directories must exist.".into());
        }
        if self.ci_only {
            validate_ci()?;
        }
        if let Some(samples) = &self.samples {
            if samples.is_empty() || samples.len() > 128 || !self.arguments.is_empty() {
                return Err(
                    "Batch completion requires 1..128 samples and no shared arguments.".into(),
                );
            }
            for sample in samples {
                validate_external_path(&sample.evidence_directory)
                    .map_err(|error| error.to_string())?;
                if !sample.evidence_directory.is_dir()
                    || sample.arguments.len() > 4096
                    || sample.id.is_empty()
                    || sample.id.len() > 128
                    || !sample
                        .id
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte))
                    || sample.evidence_directory == self.evidence_directory
                {
                    return Err(
                        "Invalid batch sample identity, arguments or evidence directory.".into(),
                    );
                }
            }
        }
        Ok(())
    }
}

fn validate_ci() -> Result<()> {
    for (name, value) in [
        ("GITHUB_ACTIONS", "true"),
        ("GITHUB_REF", "refs/heads/main"),
        ("GITHUB_REPOSITORY", "symbiogenesis/SnapdragonBonsaiRunner"),
        ("RUNNER_ARCH", "ARM64"),
    ] {
        if std::env::var(name).as_deref() != Ok(value) {
            return Err(
                "Model evaluations require this repository's main Windows ARM64 CI lane.".into(),
            );
        }
    }
    let run = std::env::var("GITHUB_RUN_ID").unwrap_or_default();
    if std::env::consts::ARCH != "aarch64"
        || run.is_empty()
        || !run.bytes().all(|byte| byte.is_ascii_digit())
        || std::env::var("RUNNER_NAME")
            .unwrap_or_default()
            .trim()
            .is_empty()
    {
        return Err("Model evaluations require an identified native ARM64 CI runner.".into());
    }
    Ok(())
}

struct Budget {
    started: Instant,
    total: Option<Duration>,
}

impl Budget {
    fn new(seconds: Option<u64>) -> Self {
        Self {
            started: Instant::now(),
            total: seconds.map(Duration::from_secs),
        }
    }

    fn ensure(&self, reserve: Duration) -> Result<()> {
        if self
            .total
            .is_some_and(|total| self.started.elapsed().saturating_add(reserve) >= total)
        {
            return Err(
                "Complete native operation budget is exhausted; no further sample may start."
                    .into(),
            );
        }
        Ok(())
    }
}

fn verify_artifact(
    artifact: &Artifact,
    parent: &ParentProcess,
    budget: &Budget,
) -> Result<VerifiedFile> {
    if artifact.bytes == 0
        || artifact.sha256.len() != 64
        || !artifact.sha256.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err("Artifact identity requires positive bytes and SHA-256.".into());
    }
    let mut checked = Instant::now();
    let guard = VerifiedFile::verify_with(
        &artifact.path,
        artifact.bytes,
        &artifact.sha256.to_ascii_lowercase(),
        || verification_checkpoint(parent, &mut checked, budget),
    )
    .map_err(|error| error.to_string())?;
    parent.ensure_alive().map_err(|error| error.to_string())?;
    Ok(guard)
}

fn verification_checkpoint(
    parent: &ParentProcess,
    checked: &mut Instant,
    budget: &Budget,
) -> std::result::Result<(), ArtifactError> {
    if checked.elapsed() >= INTERVAL {
        budget
            .ensure(STOP_TIMEOUT)
            .map_err(|_| ArtifactError::Cancelled)?;
        parent
            .ensure_alive()
            .map_err(|_| ArtifactError::Cancelled)?;
        *checked = Instant::now();
    }
    Ok(())
}

fn check_output(path: &Path, limit: Option<u64>) -> Result<Option<u64>> {
    if let Some(limit) = limit {
        let bytes = fs::metadata(path).map_err(|error| error.to_string())?.len();
        if bytes > limit {
            return Err("Native operation exceeded its diagnostic output limit.".into());
        }
        return Ok(Some(bytes));
    }
    Ok(None)
}

fn save(path: &Path, receipt: &Value) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(receipt).map_err(|error| error.to_string())?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("Create supervision receipt: {error}"))?;
    file.write_all(&bytes).map_err(|error| error.to_string())?;
    file.sync_all().map_err(|error| error.to_string())
}

fn execute(request: &Request, receipt: &mut Value) -> Result<()> {
    let budget = Budget::new(request.total_timeout_seconds);
    let parent = ParentProcess::open(
        request.parent_process_id,
        request.parent_creation_time_file_time,
    )
    .map_err(|error| format!("Open calling process: {error}"))?;
    let mut checked = Instant::now();
    let runtime = request
        .runtime
        .as_ref()
        .map(|spec| {
            VerifiedRuntime::verify_with(spec, || {
                verification_checkpoint(&parent, &mut checked, &budget)
            })
            .map_err(|error| error.to_string())
        })
        .transpose()?;
    if let Some(runtime) = &runtime {
        if !runtime.contains_file(&request.executable) {
            return Err("Completion executable is outside the verified runtime.".into());
        }
        receipt["RuntimeFiles"] = crate::runtime::file_receipt(runtime);
        receipt["RuntimeVerification"] = json!("verified-and-retained-through-exit");
    }
    let _guards: Vec<VerifiedFile> = request
        .artifacts
        .iter()
        .map(|artifact| verify_artifact(artifact, &parent, &budget))
        .collect::<Result<_>>()?;
    if let Some(samples) = &request.samples {
        receipt["Samples"] = json!([]);
        for sample in samples {
            let mut captured = json!({"Id": sample.id, "Status": "running", "ModelProcessStarted": false,
                "EvidenceDirectory": sample.evidence_directory});
            let result = execute_one(
                request,
                &sample.arguments,
                &sample.evidence_directory,
                &parent,
                &mut captured,
                &budget,
            );
            if captured["ModelProcessStarted"] == true {
                receipt["ModelProcessStarted"] = json!(true);
            }
            match &result {
                Ok(()) => captured["Status"] = json!("completed"),
                Err(error) => {
                    captured["Status"] = json!("failed");
                    captured["Failure"] = json!(error);
                }
            }
            save(
                &sample.evidence_directory.join("supervision.json"),
                &captured,
            )?;
            receipt["Samples"]
                .as_array_mut()
                .ok_or("Missing batch receipt array.")?
                .push(captured);
            result?;
        }
        return Ok(());
    }
    execute_one(
        request,
        &request.arguments,
        &request.evidence_directory,
        &parent,
        receipt,
        &budget,
    )
}

fn execute_one(
    request: &Request,
    arguments: &[String],
    evidence_directory: &Path,
    parent: &ParentProcess,
    receipt: &mut Value,
    budget: &Budget,
) -> Result<()> {
    // Charge verification and earlier samples before admitting the next full
    // sample deadline, one watchdog interval and bounded owned teardown.
    budget.ensure(Duration::from_secs(request.timeout_seconds) + STOP_TIMEOUT + INTERVAL)?;
    if request.observe_cpu_conditions {
        receipt["CpuConditions"] = json!({
            "Before": crate::host_cpu::run(&json!({}))?,
        });
    }
    let available = available_memory_bytes().map_err(|error| error.to_string())?;
    receipt["MinimumAvailablePhysicalBytes"] = json!(available);
    if available < request.required_available_bytes {
        return Err("Available physical memory changed before native operation admission.".into());
    }
    parent.ensure_alive().map_err(|error| error.to_string())?;
    budget.ensure(Duration::from_secs(request.timeout_seconds) + STOP_TIMEOUT + INTERVAL)?;
    let _ = request.execution_wait()?;
    let spec = ProcessSpec {
        executable: request.executable.clone(),
        arguments: arguments.iter().map(OsString::from).collect(),
        working_directory: request.working_directory.clone(),
        stdout: evidence_directory.join("stdout.txt"),
        stderr: evidence_directory.join("stderr.txt"),
        memory_limit_bytes: request.memory_limit_bytes,
        active_process_limit: 1,
    };
    let start = Instant::now();
    let process =
        OwnedProcess::start(&spec).map_err(|error| format!("Start owned process: {error}"))?;
    receipt["ModelProcessStarted"] = json!(true);
    let result = supervise(request, &spec, &process, parent, start, receipt, budget);
    if let Ok(peak) = process.peak_job_memory_bytes() {
        receipt["PeakJobMemoryBytes"] = json!(peak);
    }
    receipt["WallMilliseconds"] = json!(start.elapsed().as_millis());
    let stopped = process
        .stop(STOP_TIMEOUT)
        .map_err(|error| format!("Stop owned process: {error}"));
    if request.execution_deadline.is_some() {
        receipt["OwnedJobEmpty"] = json!(stopped.is_ok().then_some(true));
        receipt["CleanupSucceeded"] = json!(stopped.is_ok());
    }
    if let Err(error) = stopped {
        receipt["CancellationFailure"] = json!(error);
        return result.and(Err(error));
    }
    // Observe after owned teardown, including failed samples, outside the
    // process wall timer. These are boundary observations, not in-sample
    // monitoring; a return to the same conditions within a sample is invisible.
    if request.observe_cpu_conditions {
        let after = crate::host_cpu::run(&json!({}))?;
        let comparison = crate::cpu_evaluation::run(json!({
            "operation": "compare-conditions",
            "before": receipt["CpuConditions"]["Before"], "after": after,
        }))?;
        receipt["CpuConditions"]["After"] = after;
        receipt["CpuConditions"]["Comparison"] = comparison;
    }
    if let Some(text) = result? {
        let captured = super::capture::assemble(text, receipt);
        // Publish both durable sidecars before the caller can publish a
        // completed supervision receipt. Failed writes leave a failed sample;
        // recovery never consumes a sidecar without that completion marker.
        save(&evidence_directory.join("capture.json"), &captured)?;
        save(
            &evidence_directory.join("diagnostics.json"),
            &captured["Diagnostics"],
        )?;
    }
    Ok(())
}

fn supervise(
    request: &Request,
    spec: &ProcessSpec,
    process: &OwnedProcess,
    parent: &ParentProcess,
    start: Instant,
    receipt: &mut Value,
    budget: &Budget,
) -> Result<Option<String>> {
    let mut minimum = receipt["MinimumAvailablePhysicalBytes"]
        .as_u64()
        .ok_or("Missing admission memory observation.")?;
    let mut memory = super::memory::Observation::new(request.observe_output_progress);
    receipt["ProcessMemory"] = memory.receipt(INTERVAL);
    let exit = loop {
        budget.ensure(STOP_TIMEOUT + INTERVAL)?;
        parent.ensure_alive().map_err(|error| error.to_string())?;
        if let Some(exit) = process
            .wait_for_exit(request.execution_wait()?)
            .map_err(|error| error.to_string())?
        {
            let _ = request.execution_wait()?;
            break exit;
        }
        if start.elapsed() >= Duration::from_secs(request.timeout_seconds) {
            return Err("Native operation exceeded its safety timeout.".into());
        }
        let stdout_bytes = check_output(&spec.stdout, request.stdout_limit_bytes)?;
        let _ = check_output(&spec.stderr, request.stderr_limit_bytes)?;
        if request.observe_output_progress
            && let Some(bytes) = stdout_bytes
        {
            memory.observe_stdout(bytes, start.elapsed(), false);
            receipt["ProcessMemory"] = memory.receipt(INTERVAL);
        }
        observe_memory(request, process, &mut minimum, &mut memory, false, receipt)?;
    };
    receipt["ExitCode"] = json!(exit);
    receipt["WallMilliseconds"] = json!(start.elapsed().as_millis());
    parent.ensure_alive().map_err(|error| error.to_string())?;
    let stdout_bytes = check_output(&spec.stdout, request.stdout_limit_bytes)?;
    let _ = check_output(&spec.stderr, request.stderr_limit_bytes)?;
    if request.observe_output_progress
        && let Some(bytes) = stdout_bytes
    {
        memory.observe_stdout(bytes, start.elapsed(), true);
        receipt["ProcessMemory"] = memory.receipt(INTERVAL);
    }
    observe_memory(request, process, &mut minimum, &mut memory, true, receipt)?;
    if exit != 0 {
        return Err(format!("Native operation failed with exit code {exit}."));
    }
    if request.ci_only {
        let text = read_capture(&spec.stdout)?;
        if text.trim().is_empty() {
            return Err("Paired native sample returned no captured response.".into());
        }
        let parsed = super::timing::parse(&read_capture(&spec.stderr)?)?;
        receipt["Timing"] = parsed["Timing"].clone();
        receipt["Counts"] = parsed["Counts"].clone();
        return Ok(Some(text));
    }
    if request.require_nonempty_stdout {
        let mut file = OpenOptions::new()
            .read(true)
            .share_mode(3)
            .open(&spec.stdout)
            .map_err(|error| error.to_string())?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)
            .map_err(|error| error.to_string())?;
        let text = String::from_utf8_lossy(&bytes);
        if text.trim_start_matches('\u{feff}').trim().is_empty() {
            return Err("Native operation returned no captured response.".into());
        }
    }
    Ok(None)
}

fn read_capture(path: &Path) -> Result<String> {
    let mut file = OpenOptions::new()
        .read(true)
        .share_mode(3)
        .open(path)
        .map_err(|error| error.to_string())?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    super::capture::decode(bytes)
}

fn observe_memory(
    request: &Request,
    process: &OwnedProcess,
    minimum: &mut u64,
    observation: &mut super::memory::Observation,
    root_exited: bool,
    receipt: &mut Value,
) -> Result<()> {
    *minimum = (*minimum).min(available_memory_bytes().map_err(|error| error.to_string())?);
    receipt["MinimumAvailablePhysicalBytes"] = json!(*minimum);
    if *minimum < request.physical_reserve_bytes {
        return Err("Native operation crossed its physical memory reserve.".into());
    }
    // A root can exit between the preceding wait and this observation.
    match process.memory_usage() {
        Ok(memory) => {
            // Retain even the observation that rejects a sample. This reuses
            // safety queries without adding a separate profiling poll loop.
            observation.observe(memory, root_exited);
            receipt["ProcessMemory"] = observation.receipt(INTERVAL);
            if memory.private_bytes > request.memory_limit_bytes
                || memory.working_set_bytes > request.memory_limit_bytes
            {
                Err("Native operation crossed its current process memory ceiling.".into())
            } else {
                Ok(())
            }
        }
        Err(_)
            if process
                .try_wait()
                .map_err(|error| error.to_string())?
                .is_some() =>
        {
            Ok(())
        }
        Err(error) => Err(format!("Observe process memory: {error}")),
    }
}

pub(super) fn run(value: Value) -> Result<Value> {
    run_with_deadline(value, None)
}

pub(super) fn run_with_deadline(value: Value, deadline: Option<(u64, u64)>) -> Result<Value> {
    let mut request: Request = serde_json::from_value(value)
        .map_err(|error| format!("Invalid completion request: {error}"))?;
    request.execution_deadline = deadline;
    request.validate()?;
    let path = request.evidence_directory.join("supervision.json");
    if path.exists() {
        return Err("Supervision evidence must be new; refusing to replace a receipt.".into());
    }
    let mut receipt = json!({
        "SchemaVersion": 1, "Status": "running", "ModelProcessStarted": false,
        "EvidenceDirectory": request.evidence_directory,
    });
    if let Some(seconds) = request.total_timeout_seconds {
        receipt["TotalTimeoutSeconds"] = json!(seconds);
    }
    match execute(&request, &mut receipt) {
        Ok(()) => {
            receipt["Status"] = json!("completed");
            save(&path, &receipt)?;
            Ok(receipt)
        }
        Err(error) => {
            receipt["Status"] = json!("failed");
            receipt["Failure"] = json!(error);
            if let Err(evidence_error) = save(&path, &receipt) {
                return Err(format!("{error}; {evidence_error}"));
            }
            Err(format!(
                "{error} Evidence: {}",
                request.evidence_directory.display()
            ))
        }
    }
}

#[cfg(test)]
mod budget_tests {
    use super::*;

    #[test]
    fn aggregate_budget_charges_elapsed_work_and_reserves_owned_teardown() -> Result<()> {
        let started = Instant::now()
            .checked_sub(Duration::from_secs(20))
            .ok_or("Cannot construct elapsed-work fixture.")?;
        let budget = Budget {
            started,
            total: Some(Duration::from_secs(40)),
        };
        assert!(budget.ensure(Duration::from_secs(1)).is_ok());
        assert!(budget.ensure(Duration::from_secs(21)).is_err());
        let exhausted = Budget {
            started,
            total: Some(Duration::from_secs(10)),
        };
        assert!(exhausted.ensure(Duration::ZERO).is_err());
        Ok(())
    }

    #[test]
    fn absent_aggregate_budget_preserves_existing_per_sample_only_calls() {
        assert!(Budget::new(None).ensure(Duration::MAX).is_ok());
    }
}
