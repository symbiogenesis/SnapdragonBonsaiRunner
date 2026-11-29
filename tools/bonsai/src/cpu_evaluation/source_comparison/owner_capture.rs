//! Native X1 owner capture for the reviewed current-source short workload.

use std::{
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

use bonsai_artifacts::{ArtifactError, VerifiedFile};
use bonsai_cpu_policy::{Bonsai25Variant, hardware::SnapdragonFamily};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    Arm, MAXIMUM_JOB_MEMORY_BYTES, MINIMUM_ADMISSION_BYTES, Owner, PHYSICAL_RESERVE_BYTES,
    Preparation, Reference, Result, SCHEDULE, arm_receipt, arm_timings, evaluate, json_bytes,
    load_preparation, member, output_identity, owner_identity, power, require,
    supervision_conditions,
};

const BUDGET_SECONDS: u64 = 600;
const ARM_EXECUTION_SECONDS: u64 = 60;
const ARM_SUPERVISION_SECONDS: u64 = 76;
const ARM_RESERVE_SECONDS: u64 = 82;
const RETENTION_RESERVE_SECONDS: u64 = 30;
const LOG_LIMIT: u64 = 1_048_576;
const FIXED_WORK: &str = "Verify reviewed preparation, two native collectors and one installed Bonsai 2.5 PQ2 model. Run one CPU-only ABBA short comparison with four fresh processes, four workers, seed 42, no adapter and at most 32 output tokens per arm. Reserve 82 seconds per arm including 60 seconds for execution, and 30 seconds for retention. Stop on the first rejection or infeasible remaining budget.";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Request {
    operation: String,
    preparation_path: PathBuf,
    preparation_sha256: String,
    evidence_directory: PathBuf,
    model_path: PathBuf,
    baseline_executable: PathBuf,
    candidate_executable: PathBuf,
    workload_predeclared: bool,
    estimated_seconds: u64,
    budget_reason: String,
}

struct Clock {
    frequency: u64,
    started: u64,
    deadline: u64,
    unix_deadline: u64,
}

impl Clock {
    fn start() -> Result<Self> {
        let (started, frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
        require(
            (1..=1_000_000_000_000).contains(&frequency),
            "Invalid native clock frequency.",
        )?;
        let unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|error| error.to_string())?;
        let unix_deadline = u64::try_from(unix.as_millis())
            .ok()
            .and_then(|value| value.checked_add(BUDGET_SECONDS * 1000))
            .ok_or("Original Unix deadline does not fit.")?;
        Ok(Self {
            frequency,
            started,
            deadline: started
                .checked_add(BUDGET_SECONDS * frequency)
                .ok_or("Original monotonic deadline does not fit.")?,
            unix_deadline,
        })
    }

    fn now(&self) -> Result<u64> {
        let (now, frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
        require(
            frequency == self.frequency && now >= self.started,
            "Original native clock changed.",
        )?;
        Ok(now)
    }

    fn reserve(&self, seconds: u64) -> Result<u64> {
        let now = self.now()?;
        require(
            self.deadline.saturating_sub(now) >= seconds * self.frequency && now < self.deadline,
            "Original aggregate budget cannot fit the remaining fixed work.",
        )?;
        Ok(now)
    }

    fn arm_deadline(&self, start: u64) -> Result<(u64, u64)> {
        let execution = start
            .checked_add(ARM_EXECUTION_SECONDS * self.frequency)
            .filter(|deadline| *deadline <= self.deadline)
            .ok_or("Arm deadline escapes the original allowance.")?;
        let offset = (self.deadline - execution) * 1000 / self.frequency;
        let unix = self
            .unix_deadline
            .checked_sub(offset)
            .ok_or("Arm Unix deadline underflowed.")?;
        Ok((execution, unix))
    }
}

struct Capture<'a> {
    request: &'a Request,
    clock: &'a Clock,
    expected_power: (bool, bool),
    parent_created: u64,
    packet: Preparation,
    messages: PathBuf,
}

pub(super) fn run(value: Value) -> Result<Value> {
    let request: Request = serde_json::from_value(value).map_err(|error| error.to_string())?;
    require(
        cfg!(target_arch = "aarch64"),
        "Capture requires native Windows ARM64.",
    )?;
    require(
        request.operation == "capture-source-comparison"
            && request.workload_predeclared
            && (301..=BUDGET_SECONDS).contains(&request.estimated_seconds)
            && !request.budget_reason.trim().is_empty()
            && request.budget_reason.len() <= 4096,
        "Record the fixed workload, conservative estimate and longer-allowance reason before capture.",
    )?;
    let clock = Clock::start()?;
    let mut owner = Owner {
        schema_version: 1,
        kind: "prism-cpu-source-comparison-owner".into(),
        preparation_sha256: request.preparation_sha256.clone(),
        workload_predeclared: true,
        completed: false,
        budget_seconds: BUDGET_SECONDS,
        fixed_work: FIXED_WORK.into(),
        estimated_seconds: request.estimated_seconds,
        budget_reason: request.budget_reason.clone(),
        clock_frequency: clock.frequency,
        started_tick: clock.started,
        deadline_tick: clock.deadline,
        original_deadline_unix_milliseconds: clock.unix_deadline,
        retention_completed_tick: clock.started,
        power_before: crate::host_cpu::power_snapshot(),
        power_after: bonsai_cpu_policy::power::unknown_snapshot(),
        arms: Vec::new(),
    };
    let path = request.evidence_directory.join("owner.json");
    let declaration = encode(&serde_json::to_value(&owner).map_err(|error| error.to_string())?)?;
    let intake = bonsai_artifacts::validate_external_path(&request.evidence_directory)
        .map_err(|error| error.to_string())
        .and_then(|()| {
            fs::create_dir(&request.evidence_directory).map_err(|error| error.to_string())
        })
        .and_then(|()| {
            crate::fs_guard::write_new_atomic_bytes(&path, &declaration)
                .map_err(|error| error.to_string())
        });
    if let Err(error) = intake {
        let power_after = crate::host_cpu::power_snapshot();
        return Err(format!(
            "Owner evidence setup failed: {error}. Power before: {}. Power after: {power_after}.",
            owner.power_before
        ));
    }
    let mut attempted_arm = Value::Null;
    let captured = collect(&request, &clock, &mut owner, &mut attempted_arm);
    owner.power_after = crate::host_cpu::power_snapshot();
    owner.retention_completed_tick = clock.now().unwrap_or(clock.deadline);
    let mut result = captured.and_then(|packet| {
        clock.reserve(1)?;
        owner.completed = true;
        evaluate(&packet, &owner, &request.evidence_directory)
    });
    if result.is_ok() {
        owner.power_after = crate::host_cpu::power_snapshot();
        result = result.and_then(|comparison| {
            owner.retention_completed_tick = clock.reserve(1)?;
            owner_identity(&owner)?;
            Ok(comparison)
        });
    }
    owner.completed = result.is_ok();
    let bytes = save_result(&path, &owner, &attempted_arm, &result)?;
    if result.is_ok() && clock.reserve(0).is_err() {
        owner.completed = false;
        let late = Err("Owner evidence was not retained within the original deadline.".into());
        save_result(&path, &owner, &attempted_arm, &late)?;
        return late;
    }
    let comparison =
        result.map_err(|error| format!("{error} Owner evidence: {}", path.display()))?;
    Ok(
        json!({"owner_path": path, "owner_sha256": crate::identity::sha256(&bytes), "comparison": comparison}),
    )
}

fn encode(value: &Value) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec_pretty(value).map_err(|error| error.to_string())?;
    bytes.push(b'\n');
    Ok(bytes)
}

fn save_result(
    path: &Path,
    owner: &Owner,
    attempted_arm: &Value,
    result: &Result<Value>,
) -> Result<Vec<u8>> {
    let mut value = serde_json::to_value(owner).map_err(|error| error.to_string())?;
    if let Err(error) = result {
        value["failure"] = json!(error);
        value["attempted_arm"] = attempted_arm.clone();
    }
    let bytes = encode(&value)?;
    crate::fs_guard::write_atomic_bytes(path, &bytes).map_err(|error| error.to_string())?;
    Ok(bytes)
}

fn collect(
    request: &Request,
    clock: &Clock,
    owner: &mut Owner,
    attempted_arm: &mut Value,
) -> Result<Preparation> {
    let expected_power = power(&owner.power_before)?;
    let (packet, messages, messages_bytes) = load_preparation(
        &request.preparation_path,
        &request.preparation_sha256,
        super::current_evaluator_path,
    )?;
    require(
        packet.schema_version == 2 && packet.device_model() == SnapdragonFamily::XElite,
        "Capture requires a reviewed current Bonsai 2.5 preparation for Snapdragon X Elite.",
    )?;
    let observation = crate::host_cpu::run(&json!({}))?;
    let comparison = super::super::conditions::compare(
        json!({"operation":"compare-conditions", "before":observation, "after":observation}),
    )?;
    require(
        comparison["Comparable"] == true
            && power(&observation["power_snapshot"])? == expected_power
            && observation["host_identity"]["processor_name"]
                .as_str()
                .and_then(SnapdragonFamily::from_processor_name)
                == Some(SnapdragonFamily::XElite),
        "Capture requires known matching Snapdragon X Elite CPU and power conditions.",
    )?;
    let intake = u64::try_from(SCHEDULE.len()).map_err(|error| error.to_string())?
        * ARM_RESERVE_SECONDS
        + RETENTION_RESERVE_SECONDS;
    let mut collectors = Vec::with_capacity(2);
    for (role, executable) in [
        ("baseline", &request.baseline_executable),
        ("candidate", &request.candidate_executable),
    ] {
        let build = &packet.arms[role];
        collectors.push(verify(
            executable,
            build.executable_bytes,
            &build.executable_sha256,
            clock,
            intake,
        )?);
        crate::startup_cache::assert_arm64(executable)?;
    }
    let _messages = verify(
        &messages,
        messages_bytes,
        &packet.messages.sha256,
        clock,
        intake,
    )?;
    let _model = verify(
        &request.model_path,
        Bonsai25Variant::Pq2.weight_bytes(),
        &packet.model_sha256,
        clock,
        intake,
    )?;
    let capture = Capture {
        request,
        clock,
        expected_power,
        packet,
        messages,
        parent_created: bonsai_windows_process::current_process_creation_time()
            .map_err(|error| error.to_string())?,
    };
    let mut reference_conditions = Some(observation);
    let mut first_output = None;
    for (index, role) in SCHEDULE.into_iter().enumerate() {
        let remaining = u64::try_from(SCHEDULE.len() - index).map_err(|error| error.to_string())?;
        clock.reserve(remaining * ARM_RESERVE_SECONDS + RETENTION_RESERVE_SECONDS)?;
        let arm = capture.arm(
            index,
            role,
            attempted_arm,
            &mut reference_conditions,
            &mut first_output,
        )?;
        owner.arms.push(arm);
        *attempted_arm = Value::Null;
    }
    drop(collectors);
    Ok(capture.packet)
}

fn verify(
    path: &Path,
    bytes: u64,
    sha256: &str,
    clock: &Clock,
    reserve: u64,
) -> Result<VerifiedFile> {
    VerifiedFile::verify_with(path, bytes, sha256, || {
        clock
            .reserve(reserve)
            .map(|_| ())
            .map_err(|_| ArtifactError::Cancelled)
    })
    .map_err(|error| format!("Verify {}: {error}", path.display()))
}

impl Capture<'_> {
    fn arm(
        &self,
        index: usize,
        role: &str,
        attempted: &mut Value,
        conditions: &mut Option<Value>,
        first_output: &mut Option<Value>,
    ) -> Result<Arm> {
        let id = format!("arm-{}", index + 1);
        let root = &self.request.evidence_directory;
        let lane = root.join(&id);
        let collector = lane.join("collector");
        let supervision = lane.join("supervision");
        fs::create_dir(&lane)
            .and_then(|()| fs::create_dir(&collector))
            .and_then(|()| fs::create_dir(&supervision))
            .map_err(|error| error.to_string())?;
        let start = self.clock.now()?;
        let (execution, unix) = self.clock.arm_deadline(start)?;
        let before = crate::host_cpu::power_snapshot();
        *attempted = json!({"id": id, "role": role, "started_tick": start, "execution_deadline_tick": execution,
            "collector_deadline_unix_milliseconds": unix, "power_before": before});
        let result = power(&before).and_then(|observed| {
            require(
                observed == self.expected_power,
                "Arm power changed before process admission.",
            )?;
            self.supervise(role, &lane, &collector, &supervision, (execution, unix))
        });
        let after = crate::host_cpu::power_snapshot();
        attempted["power_after"] = after.clone();
        let supervision_proof = proof_file(root, &id, "supervision/supervision.json");
        if let Ok((_, report)) = &supervision_proof {
            attempted["model_process_started"] = report["ModelProcessStarted"].clone();
            attempted["owned_job_empty"] = report["OwnedJobEmpty"].clone();
            attempted["cleanup_succeeded"] = report["CleanupSucceeded"].clone();
        } else {
            attempted["model_process_started"] = Value::Null;
            attempted["owned_job_empty"] = Value::Null;
            attempted["cleanup_succeeded"] = Value::Null;
        }
        let cleanup = self.clock.now()?;
        attempted["supervision_returned_tick"] = json!(cleanup);
        let proof = result.and_then(|_| {
            require(
                cleanup > start && power(&after)? == self.expected_power,
                "Arm clock or power changed during the owned workload.",
            )?;
            let (receipt, final_value) = proof_file(root, &id, "collector/cpu-candidate.json")?;
            let (started_receipt, started_value) =
                proof_file(root, &id, "collector/cpu-candidate-started.json")?;
            let (supervision, report) = supervision_proof?;
            require(
                report["OwnedJobEmpty"] == true && report["CleanupSucceeded"] == true,
                "Bounded native supervision did not prove Job teardown.",
            )?;
            let scratch = self.packet.profile.cpu_prefill_scratch_bytes;
            let arm = Arm {
                id,
                role: role.to_owned(),
                started_tick: start,
                execution_deadline_tick: execution,
                collector_deadline_unix_milliseconds: unix,
                cleanup_completed_tick: cleanup,
                power_before: before,
                power_after: after,
                owned_job_empty: true,
                cleanup_succeeded: true,
                minimum_admission_bytes: MINIMUM_ADMISSION_BYTES + scratch,
                maximum_job_memory_bytes: MAXIMUM_JOB_MEMORY_BYTES + scratch,
                receipt,
                started_receipt,
                supervision,
            };
            arm_receipt(&final_value, &started_value, &self.packet, &arm)?;
            supervision_conditions(
                &report,
                arm.maximum_job_memory_bytes,
                self.expected_power,
                self.packet.device_model(),
                conditions,
            )?;
            arm_timings(&final_value, &report, &arm, self.clock.frequency)?;
            let output = output_identity(&final_value);
            require(
                first_output.as_ref().is_none_or(|first| first == &output),
                "Output, rendered prompt counts or finish differ across source arms.",
            )?;
            let _ = first_output.get_or_insert(output);
            Ok(arm)
        });
        let stdout = retain_diagnostic(&supervision.join("stdout.txt"), proof.is_err());
        let stderr = retain_diagnostic(&supervision.join("stderr.txt"), proof.is_err());
        attempted["stdout"] = diagnostic_outcome(&stdout);
        attempted["stderr"] = diagnostic_outcome(&stderr);
        let arm = proof?;
        stdout?;
        stderr?;
        Ok(arm)
    }

    fn supervise(
        &self,
        role: &str,
        lane: &Path,
        collector: &Path,
        supervision: &Path,
        (execution, unix): (u64, u64),
    ) -> Result<Value> {
        let executable = if role == "baseline" {
            &self.request.baseline_executable
        } else {
            &self.request.candidate_executable
        };
        let build = &self.packet.arms[role];
        let profile = &self.packet.profile;
        crate::completion::run_before_tick(
            json!({
                "schemaVersion":1, "executable":executable,
                "arguments":[self.request.model_path, "--no-adapter", collector, self.messages,
                    self.packet.output_tokens.to_string(), unix.to_string(), build.source_revision,
                    profile.kv_cache, profile.cpu_prefill_tokens.to_string(), profile.cpu_prefill_scratch_bytes.to_string()],
                "workingDirectory":lane,"evidenceDirectory":supervision,
                // The owner holds verified model, message and executable handles through Job teardown.
                "artifacts":[],
                "memoryLimitBytes":MAXIMUM_JOB_MEMORY_BYTES + profile.cpu_prefill_scratch_bytes,
                "requiredAvailableBytes":MINIMUM_ADMISSION_BYTES + profile.cpu_prefill_scratch_bytes,
                "physicalReserveBytes":PHYSICAL_RESERVE_BYTES,
                "timeoutSeconds":ARM_EXECUTION_SECONDS,"totalTimeoutSeconds":ARM_SUPERVISION_SECONDS,
                "stdoutLimitBytes":LOG_LIMIT,"stderrLimitBytes":LOG_LIMIT,
                "requireNonemptyStdout":false,"ciOnly":false,"observeCpuConditions":true,
                "parentProcessId":std::process::id(),"parentCreationTimeFileTime":self.parent_created
            }),
            execution,
            self.clock.frequency,
        )
    }
}

fn diagnostic_outcome(outcome: &Result<Option<u64>>) -> Value {
    match outcome {
        Ok(bytes) => json!({"bytes": bytes}),
        Err(error) => json!({"cleanup_error": error}),
    }
}

fn proof_file(root: &Path, arm: &str, file: &str) -> Result<(Reference, Value)> {
    let name = format!("{arm}/{file}");
    let path = member(root, &name)?;
    let file = bonsai_artifacts::open_locked_file(&path).map_err(|error| error.to_string())?;
    let bytes = crate::bounded_input::read(file, 4 * 1024 * 1024)
        .map_err(|error| error.into_message("Arm proof exceeds its byte bound."))?;
    let value = json_bytes(&bytes)?;
    Ok((
        Reference {
            path: name,
            sha256: crate::identity::sha256(&bytes),
        },
        value,
    ))
}

fn retain_diagnostic(path: &Path, failure: bool) -> Result<Option<u64>> {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    let bytes = metadata.len();
    let keep = if failure && (1..=LOG_LIMIT).contains(&bytes) {
        let file = bonsai_artifacts::open_locked_file(path).map_err(|error| error.to_string())?;
        crate::bounded_input::read(file, LOG_LIMIT)
            .map_err(|error| error.into_message("Arm diagnostic exceeded its bound."))?
            .iter()
            .any(|byte| !byte.is_ascii_whitespace())
    } else {
        false
    };
    if !keep {
        crate::fs_guard::remove_file_with_retry(path).map_err(|error| error.to_string())?;
    }
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_comparison_owner_derives_every_arm_from_original_clock() -> Result<()> {
        let clock = Clock {
            frequency: 10_000_000,
            started: 40_000_000_000,
            deadline: 46_000_000_000,
            unix_deadline: 2_000_000_600_000,
        };
        assert_eq!(
            clock.arm_deadline(clock.started + 15_000_000)?,
            (40_615_000_000, 2_000_000_061_500)
        );
        assert_eq!(
            clock.arm_deadline(clock.started + 15_007_000)?,
            (40_615_007_000, 2_000_000_061_501)
        );
        assert!(clock.arm_deadline(clock.deadline - 599_999_999).is_err());
        Ok(())
    }
}
