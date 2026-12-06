//! Three independently fresh native ASR arms under one clock and Job boundary.

use super::{
    Ac, Arm, Artifact, FilePin, Plan, Power, native_clips,
    native_proof::{
        self, Entry, MEMORY_LIMIT_BYTES, PHYSICAL_RESERVE_BYTES, Proof, REQUIRED_AVAILABLE_BYTES,
        WORK_RESERVE_SECONDS, milliseconds,
    },
    validated_derivation,
};
use crate::{Result, bounded_input, identity, startup_cancel};
use bonsai_artifacts::{ArtifactError, VerifiedFile, asr_edit_capture, validate_external_path};
use bonsai_windows_process::{OwnedProcess, ParentProcess, ProcessSpec, available_memory_bytes};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

const LOG_BYTES: u64 = 65_536;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(in crate::speech_evaluation) struct Request {
    plan: FilePin,
    reference: FilePin,
    workload: FilePin,
    executable: PathBuf,
    executable_bytes: u64,
    reference_model: PathBuf,
    smaller_model: PathBuf,
    adapter: PathBuf,
    evidence_directory: PathBuf,
    workers: usize,
    owner_started_tick: u64,
    clock_frequency: u64,
    estimated_seconds: u64,
    parent_process_id: u32,
    parent_creation_time_file_time: u64,
}

struct Clock {
    start: u64,
    frequency: u64,
    work: u64,
    end: u64,
}

impl Clock {
    fn admit(request: &Request, plan: &Plan) -> Result<Self> {
        let (now, frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
        let budget = u64::from(plan.budget_ms) / 1000;
        if frequency == 0
            || frequency != request.clock_frequency
            || request.owner_started_tick == 0
            || request.owner_started_tick > now
            || plan.budget_ms % 1000 != 0
            || !(60..=900).contains(&budget)
            || !(WORK_RESERVE_SECONDS..=budget).contains(&request.estimated_seconds)
        {
            return Err("Invalid predeclared ASR aggregate clock, budget or estimate.".into());
        }
        let deadline = |seconds: u64| {
            frequency
                .checked_mul(seconds)
                .and_then(|ticks| request.owner_started_tick.checked_add(ticks))
                .ok_or_else(|| "ASR aggregate deadline overflow.".to_owned())
        };
        let work = deadline(budget - WORK_RESERVE_SECONDS)?;
        let end = deadline(budget)?;
        let estimate = frequency
            .checked_mul(request.estimated_seconds)
            .ok_or("ASR workload estimate overflow.")?;
        if now >= work
            || end
                .checked_sub(now)
                .is_none_or(|remaining| estimate > remaining)
        {
            return Err(
                "The three-arm ASR workload does not fit its original remaining allowance.".into(),
            );
        }
        Ok(Self {
            start: request.owner_started_tick,
            frequency,
            work,
            end,
        })
    }

    fn tick(&self) -> Result<u64> {
        let (tick, frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
        if frequency != self.frequency || tick < self.start {
            return Err("The original ASR aggregate clock changed.".into());
        }
        Ok(tick)
    }

    fn remaining(&self, deadline: u64) -> Result<Duration> {
        let ticks = deadline
            .checked_sub(self.tick()?)
            .filter(|ticks| *ticks != 0)
            .ok_or("The original ASR aggregate deadline expired.")?;
        let nanos = u32::try_from(
            u128::from(ticks % self.frequency) * 1_000_000_000 / u128::from(self.frequency),
        )
        .map_err(|error| error.to_string())?;
        let remaining = Duration::new(ticks / self.frequency, nanos);
        if remaining.is_zero() {
            return Err("The original ASR aggregate deadline expired.".into());
        }
        Ok(remaining)
    }
}

fn power() -> Power {
    bonsai_windows_process::power_status().map_or(
        Power {
            ac_status: Ac::Unknown,
            battery_saver: None,
            charge_percent: None,
        },
        |status| Power {
            ac_status: match status.ac_online {
                Some(true) => Ac::Connected,
                Some(false) => Ac::Disconnected,
                None => Ac::Unknown,
            },
            battery_saver: Some(status.battery_saver),
            charge_percent: status.battery_percent,
        },
    )
}

fn save(path: &Path, value: &Value) -> Result<FilePin> {
    let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
    crate::fs_guard::write_atomic_bytes(path, &bytes).map_err(|error| error.to_string())?;
    Ok(FilePin {
        path: path.to_owned(),
        sha256: identity::sha256(&bytes),
    })
}

fn pinned_file(pin: &FilePin, limit: u64) -> Result<Artifact> {
    let bytes = pin.read(limit)?;
    Ok(Artifact {
        path: pin.path.clone(),
        sha256: pin.sha256.clone(),
        bytes: u64::try_from(bytes.len()).map_err(|error| error.to_string())?,
    })
}

struct Prepared<'a> {
    request: &'a Request,
    clock: &'a Clock,
    plan: &'a Plan,
    parent: ParentProcess,
    models: [Artifact; 2],
    adapter: Artifact,
    derivation: Artifact,
    clips: Vec<Artifact>,
    _guards: Vec<VerifiedFile>,
}

impl Prepared<'_> {
    fn checkpoint(&self) -> Result<()> {
        self.clock.remaining(self.clock.work)?;
        self.parent
            .ensure_alive()
            .map_err(|error| error.to_string())?;
        startup_cancel::checkpoint()
    }
}

fn prepare<'a>(request: &'a Request, plan: &'a Plan, clock: &'a Clock) -> Result<Prepared<'a>> {
    if std::env::consts::ARCH != "aarch64"
        || request.executable_bytes == 0
        || plan.reference_sha256 != request.reference.sha256
        || plan.workload_sha256 != request.workload.sha256
        || asr_edit_capture::settings_sha256(request.workers).map_err(|error| error.to_string())?
            != plan.settings_sha256
    {
        return Err("Native ASR capture requires the reviewed ARM64 executable, reference, workload and settings.".into());
    }
    let parent = ParentProcess::open(
        request.parent_process_id,
        request.parent_creation_time_file_time,
    )
    .map_err(|error| error.to_string())?;
    let checkpoint = || {
        if clock.remaining(clock.work).is_err()
            || parent.ensure_alive().is_err()
            || startup_cancel::checkpoint().is_err()
        {
            Err(ArtifactError::Cancelled)
        } else {
            Ok(())
        }
    };
    let derive = validated_derivation(plan)?;
    let references =
        super::super::read_corpus(&request.reference, super::super::Role::Reference, None)?;
    let clips = native_clips(&request.workload, plan, &references)?;
    let reference: Value =
        serde_json::from_slice(asr_edit_capture::MODEL_LOCK).map_err(|error| error.to_string())?;
    let models = [
        Artifact {
            path: request.reference_model.clone(),
            bytes: reference["bytes"]
                .as_u64()
                .ok_or("Missing ASR reference size.")?,
            sha256: plan.reference_model_sha256.clone(),
        },
        Artifact {
            path: request.smaller_model.clone(),
            bytes: derive.base_pin().0,
            sha256: plan.smaller_model_sha256.clone(),
        },
    ];
    let adapter = Artifact {
        path: request.adapter.clone(),
        bytes: derive.adapter_pin().0,
        sha256: plan.adapter_sha256.clone(),
    };
    let derivation = pinned_file(&plan.derivation, 16 * 1024 * 1024)?;
    crate::startup_cache::assert_arm64(&request.executable)?;
    let reviewed = [
        Artifact {
            path: request.executable.clone(),
            bytes: request.executable_bytes,
            sha256: plan.executable_sha256.clone(),
        },
        pinned_file(&request.plan, 64 * 1024)?,
        pinned_file(&request.reference, 2 * 1024 * 1024)?,
        pinned_file(&request.workload, 64 * 1024)?,
    ];
    let guards = reviewed
        .iter()
        .chain(&models)
        .chain([&adapter, &derivation])
        .chain(&clips)
        .map(|pin| {
            VerifiedFile::verify_with(&pin.path, pin.bytes, &pin.sha256, checkpoint)
                .map_err(|error| error.to_string())
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Prepared {
        request,
        clock,
        plan,
        parent,
        models,
        adapter,
        derivation,
        clips,
        _guards: guards,
    })
}

fn process(prepared: &Prepared<'_>, spec: &ProcessSpec, entry: &mut Value) -> Result<()> {
    prepared.checkpoint()?;
    let memory_available = || available_memory_bytes().map_err(|error| error.to_string());
    // Do not begin another arm if the host can no longer meet the reserve.
    if memory_available()? < REQUIRED_AVAILABLE_BYTES {
        return Err("ASR edit capture requires 9 GiB available physical memory.".into());
    }
    let child = OwnedProcess::start(spec).map_err(|error| error.to_string())?;
    entry["processId"] = json!(child.id());
    let mut samples = 0_u64;
    let mut peak_private = 0_u64;
    let mut minimum_available = u64::MAX;
    let outcome = (|| {
        loop {
            prepared.checkpoint()?;
            if let Some(exit) = child.try_wait().map_err(|error| error.to_string())? {
                entry["exitCode"] = json!(exit);
                if exit != 0 {
                    return Err(format!("Native ASR capture exited with code {exit}."));
                }
                break;
            }
            let memory = child.memory_usage().map_err(|error| error.to_string())?;
            let available = memory_available()?;
            samples += 1;
            peak_private = peak_private
                .max(u64::try_from(memory.private_bytes).map_err(|error| error.to_string())?);
            minimum_available = minimum_available.min(available);
            if available < PHYSICAL_RESERVE_BYTES
                || memory.working_set_bytes > spec.memory_limit_bytes
                || memory.private_bytes > spec.memory_limit_bytes
            {
                return Err("ASR capture exceeded the process limit or physical reserve.".into());
            }
            for path in [&spec.stdout, &spec.stderr] {
                if fs::metadata(path).map_err(|error| error.to_string())?.len() > LOG_BYTES {
                    return Err("Native ASR child diagnostic output exceeded its bound.".into());
                }
            }
            std::thread::sleep(
                prepared
                    .clock
                    .remaining(prepared.clock.work)?
                    .min(Duration::from_millis(25)),
            );
        }
        Ok(())
    })();
    entry["memorySamples"] = json!(samples);
    entry["sampledPeakPrivateBytes"] = json!(peak_private);
    entry["minimumAvailablePhysicalBytes"] = json!((samples != 0).then_some(minimum_available));
    let peak = child
        .peak_job_memory_bytes()
        .map_err(|error| error.to_string());
    if let Ok(value) = &peak {
        entry["peakJobMemoryBytes"] = json!(value);
    }
    let stopped = prepared
        .clock
        .remaining(prepared.clock.end)
        .and_then(|remaining| {
            child
                .stop(remaining.min(Duration::from_secs(10)))
                .map_err(|error| error.to_string())
        });
    let members = child.active_processes().map_err(|error| error.to_string());
    entry["remainingJobMembers"] = json!(members.as_ref().ok());
    entry["teardownConfirmed"] = json!(stopped.is_ok() && matches!(members, Ok(0)));
    drop(child);
    outcome?;
    peak?;
    stopped?;
    if entry["teardownConfirmed"] != true || samples == 0 {
        return Err("Native ASR capture has no sample or confirmed process teardown.".into());
    }
    prepared.checkpoint()
}

fn capture_arm(prepared: &Prepared<'_>, arm: Arm, entry: &mut Value) -> Result<()> {
    let name = match arm {
        Arm::Original => "original",
        Arm::Smaller => "smaller",
        Arm::Edited => "edited",
    };
    let lane = prepared.request.evidence_directory.join(name);
    fs::create_dir(&lane).map_err(|error| error.to_string())?;
    let handoff = asr_edit_capture::Arm {
        schema_version: 1,
        arm,
        plan_sha256: prepared.request.plan.sha256.clone(),
        workload_sha256: prepared.plan.workload_sha256.clone(),
        executable_sha256: prepared.plan.executable_sha256.clone(),
        settings_sha256: prepared.plan.settings_sha256.clone(),
        workers: prepared.request.workers,
        model: prepared.models[usize::from(arm != Arm::Original)].clone(),
        derivation: prepared.derivation.clone(),
        adapter: (arm == Arm::Edited).then(|| prepared.adapter.clone()),
        adapter_scale: (arm == Arm::Edited).then_some(prepared.plan.adapter_scale),
        clips: prepared.clips.clone(),
        output: lane.join("recognition.json"),
        owner_started_tick: prepared.clock.start,
        work_deadline_tick: prepared.clock.work,
        clock_frequency: prepared.clock.frequency,
    };
    asr_edit_capture::validate_arm(&handoff).map_err(|error| error.to_string())?;
    let request_path = lane.join("request.json");
    let request = save(
        &request_path,
        &serde_json::to_value(&handoff).map_err(|error| error.to_string())?,
    )?;
    entry["request"] = json!(request);
    let spec = ProcessSpec {
        executable: prepared.request.executable.clone(),
        arguments: vec![
            OsString::from("--edit-capture"),
            "--request".into(),
            request_path.into_os_string(),
            "--sha256".into(),
            request.sha256.into(),
        ],
        working_directory: lane,
        stdout: prepared
            .request
            .evidence_directory
            .join(name)
            .join("receipt.json"),
        stderr: prepared
            .request
            .evidence_directory
            .join(name)
            .join("stderr.txt"),
        memory_limit_bytes: usize::try_from(MEMORY_LIMIT_BYTES)
            .map_err(|error| error.to_string())?,
        active_process_limit: 1,
    };
    let captured = process(prepared, &spec, entry);
    for (path, field) in [(&spec.stdout, "receipt"), (&spec.stderr, "stderr")] {
        if let Ok(bytes) = bounded_input::read_regular_file(
            path,
            LOG_BYTES,
            "ASR capture diagnostics exceeded the bound.",
        ) {
            if bytes.iter().all(u8::is_ascii_whitespace) {
                fs::remove_file(path).map_err(|error| error.to_string())?;
            } else {
                entry[field] = json!(FilePin {
                    path: path.clone(),
                    sha256: identity::sha256(&bytes)
                });
            }
        }
    }
    captured?;
    let corpus = bounded_input::read_regular_file(
        &handoff.output,
        u64::try_from(asr_edit_capture::CORPUS_LIMIT).map_err(|error| error.to_string())?,
        "ASR recognition corpus exceeded its bound.",
    )?;
    entry["recognition"] = json!(FilePin {
        path: handoff.output,
        sha256: identity::sha256(&corpus)
    });
    Ok(())
}

fn execute(
    request: &Request,
    plan: &Plan,
    clock: &Clock,
    proof: &mut Proof,
    partial: &mut Value,
) -> Result<()> {
    let prepared = prepare(request, plan, clock)?;
    for arm in plan.order {
        let before = power();
        let start = clock.tick()?;
        let mut entry =
            json!({"arm":arm,"before":before,"startedTick":start,"teardownConfirmed":false});
        let outcome = capture_arm(&prepared, arm, &mut entry);
        entry["after"] = json!(power());
        entry["finishedTick"] = json!(clock.tick().ok());
        // A nonblank successful stderr receipt is diagnostic only, not normal
        // proof data. Keep failures separately rather than accepting new fields.
        if let Err(error) = &outcome {
            entry["failure"] = json!(error);
        }
        partial
            .as_array_mut()
            .ok_or("Missing ASR attempt inventory.")?
            .push(entry.clone());
        outcome?;
        if entry["stderr"].is_object() {
            return Err("Unexpected native ASR helper diagnostic output on success.".into());
        }
        let entry: Entry = serde_json::from_value(entry).map_err(|error| error.to_string())?;
        native_proof::verify_arm(&entry, &request.plan, plan, proof, &prepared.clips)?;
        proof.arms.push(entry);
        prepared.checkpoint()?;
    }
    Ok(())
}

pub(in crate::speech_evaluation) fn capture(request: &Request) -> Result<Value> {
    let before = power();
    let plan: Plan = bounded_input::read_json_bytes(&request.plan.read(64 * 1024)?)?;
    let clock = Clock::admit(request, &plan)?;
    validate_external_path(&request.evidence_directory).map_err(|error| error.to_string())?;
    fs::create_dir(&request.evidence_directory).map_err(|error| error.to_string())?;
    let run_path = request.evidence_directory.join("capture-run.json");
    let mut proof = Proof {
        schema_version: 1,
        kind: "bonsai-asr-edit-capture-run".into(),
        status: "running".into(),
        plan_sha256: request.plan.sha256.clone(),
        workload_sha256: request.workload.sha256.clone(),
        workers: request.workers,
        owner_started_tick: clock.start,
        clock_frequency: clock.frequency,
        work_deadline_tick: clock.work,
        hard_deadline_tick: clock.end,
        estimated_seconds: request.estimated_seconds,
        finished_tick: clock.start,
        before,
        after: before,
        arms: Vec::new(),
    };
    let mut partial = json!([]);
    let result = execute(request, &plan, &clock, &mut proof, &mut partial).and_then(|()| {
        proof.after = power();
        proof.finished_tick = clock.tick()?;
        clock.remaining(clock.end)?;
        proof.status = "completed".into();
        let run = save(&run_path, &serde_json::to_value(&proof).map_err(|error| error.to_string())?)?;
        let endpoints = [proof.before, proof.after].into_iter().chain(proof.arms.iter().flat_map(|entry| [entry.before, entry.after]));
        let observed_power_change = endpoints.clone().any(|value| {
            value.ac_status != Ac::Unknown && endpoints.clone().any(|other| other.ac_status != Ac::Unknown && other.ac_status != value.ac_status)
        });
        let mut observations = Vec::new();
        for entry in &proof.arms {
            let request: asr_edit_capture::Arm = bounded_input::read_json_bytes(&entry.request.read(128 * 1024)?)?;
            observations.push(json!({
                "arm":entry.arm,"recognitionSha256":entry.recognition.sha256,
                "totalMs":milliseconds(entry.finished_tick - entry.started_tick, proof.clock_frequency)?,
                "peakPrivateBytes":entry.sampled_peak_private_bytes,"complete":true,"cleanupComplete":true,
                "pcmSha256s":request.clips.iter().map(|clip| &clip.sha256).collect::<Vec<_>>(),
                "before":entry.before,"after":entry.after
            }));
        }
        let resources = save(&request.evidence_directory.join("resources.json"), &json!({
            "schemaVersion":2,"planSha256":request.plan.sha256,"workloadSha256":request.workload.sha256,
            "aggregateMs":milliseconds(proof.finished_tick - clock.start, clock.frequency)?,
            "aggregateCleanupComplete":true,"observedPowerChange":observed_power_change,
            "before":proof.before,"after":proof.after,"observations":observations,"nativeRun":run
        }))?;
        let recognized = |arm| proof.arms.iter().find(|entry| entry.arm == arm).map(|entry| &entry.recognition).ok_or("Missing ASR arm.");
        let request = json!({
            "operation":"asr-edit-compare","reference":request.reference,
            "executableSha256":plan.executable_sha256,"settingsSha256":plan.settings_sha256,
            "referenceModelSha256":plan.reference_model_sha256,"smallerModelSha256":plan.smaller_model_sha256,
            "adapterSha256":plan.adapter_sha256,"adapterScale":plan.adapter_scale,
            "original":recognized(Arm::Original)?,"smaller":recognized(Arm::Smaller)?,"edited":recognized(Arm::Edited)?,
            "resourceAssessment":{"plan":request.plan,"capture":resources,"workload":request.workload}
        });
        clock.remaining(clock.end)?;
        Ok(json!({"comparisonRequest":request,"qualityVerdict":"pending-independent-assessment","productionQualified":false}))
    });
    if let Err(error) = &result {
        proof.status = "failed".into();
        proof.after = power();
        if let Ok(tick) = clock.tick() {
            proof.finished_tick = tick;
        }
        let mut failed = serde_json::to_value(&proof).map_err(|error| error.to_string())?;
        failed["attemptedArms"] = partial;
        failed["failure"] = json!(error);
        save(&run_path, &failed)?;
    }
    result
}
