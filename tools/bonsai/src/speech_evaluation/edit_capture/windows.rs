//! Parent owns the original aggregate deadline and both native process trees.

use super::{
    ClipEvidence, FilePin, MEMORY_LIMIT_BYTES, PHYSICAL_RESERVE_BYTES,
    REQUIRED_AVAILABLE_BYTES, Result, SAMPLE_INTERVAL_MILLISECONDS,
    WORK_RESERVE_SECONDS, listening, verify_run,
};
use crate::{bounded_input, identity, startup_cancel};
use bonsai_artifacts::tts_edit_capture::{ADAPTER_BYTES, ADAPTER_SHA256, Arm, Models, REQUESTS};
use bonsai_artifacts::{ArtifactError, VerifiedFile, validate_external_path};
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
    executable: PathBuf,
    executable_bytes: u64,
    data_directory: PathBuf,
    adapter_path: PathBuf,
    evidence_directory: PathBuf,
    workers: usize,
    owner_started_tick: u64,
    clock_frequency: u64,
    total_allowance_seconds: u64,
    estimated_seconds: u64,
    workload_reason: String,
    parent_process_id: u32,
    parent_creation_time_file_time: u64,
}

struct Clock {
    start: u64,
    work: u64,
    end: u64,
    frequency: u64,
}

impl Clock {
    fn admit(request: &Request, now: u64, frequency: u64) -> Result<Self> {
        let limit = request.total_allowance_seconds;
        let estimate = request.estimated_seconds;
        if !(60..=900).contains(&limit)
            || frequency == 0
            || frequency != request.clock_frequency
            || request.owner_started_tick == 0
            || request.owner_started_tick > now
            || estimate < WORK_RESERVE_SECONDS
            || estimate > limit
            || request.workload_reason.trim().is_empty()
            || request.workload_reason.len() > 1024
            || request.workload_reason.chars().any(char::is_control)
        {
            return Err("Invalid declared TTS paired capture clock or workload estimate.".into());
        }
        let deadline = |seconds: u64| -> Result<u64> {
            frequency
                .checked_mul(seconds)
                .and_then(|ticks| request.owner_started_tick.checked_add(ticks))
                .ok_or("TTS deadline overflow.".into())
        };
        let end = deadline(limit)?;
        let work = deadline(limit - WORK_RESERVE_SECONDS)?;
        let remaining = end
            .checked_sub(now)
            .ok_or("Original TTS workload has expired.")?;
        let estimate_ticks = frequency
            .checked_mul(estimate)
            .ok_or("TTS estimate overflow.")?;
        if estimate_ticks > remaining || now >= work {
            return Err(
                "The fixed TTS workload cannot fit the original remaining allowance.".into(),
            );
        }
        Ok(Self {
            start: request.owner_started_tick,
            work,
            end,
            frequency,
        })
    }

    fn tick(&self) -> Result<u64> {
        let (now, frequency) =
            bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
        if frequency != self.frequency || now < self.start {
            return Err("The original TTS paired capture clock changed.".into());
        }
        Ok(now)
    }

    fn remaining(&self, deadline: u64) -> Result<Duration> {
        let now = self.tick()?;
        if now >= deadline {
            return Err("The original TTS paired capture deadline has expired.".into());
        }
        let remaining = deadline - now;
        let seconds = remaining / self.frequency;
        let nanos = u32::try_from(
            u128::from(remaining % self.frequency) * 1_000_000_000 / u128::from(self.frequency),
        )
        .map_err(|error| error.to_string())?;
        let duration = Duration::new(seconds, nanos);
        if duration.is_zero() {
            return Err("The original TTS paired capture deadline has expired.".into());
        }
        Ok(duration)
    }

    fn close_span(&self, started: u64, report: &mut Value) {
        let finished = self.tick().ok();
        report["finishedTick"] = json!(finished);
        report["elapsedTicks"] = json!(finished.and_then(|tick| tick.checked_sub(started)));
    }
}

fn power() -> Value {
    bonsai_windows_process::power_status().map_or_else(
        |_| {
            json!({"Status":"unknown", "Source":"GetSystemPowerStatus",
            "AcConnected":null,"BatterySaver":null,"BatteryPercent":null})
        },
        |status| {
            json!({"Status":"observed", "Source":"GetSystemPowerStatus",
            "AcConnected":status.ac_online,"BatterySaver":status.battery_saver,
            "BatteryPercent":status.battery_percent})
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

struct Prepared<'a> {
    request: &'a Request,
    clock: &'a Clock,
    parent: ParentProcess,
    plan: Value,
    assessment: listening::Assessment,
    models: Models,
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

fn prepare<'a>(request: &'a Request, clock: &'a Clock) -> Result<Prepared<'a>> {
    if std::env::consts::ARCH != "aarch64" || request.executable_bytes == 0 {
        return Err("TTS paired capture requires a prebuilt native Windows ARM64 helper.".into());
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
    let plan_bytes = request.plan.read(128 * 1024)?;
    let (plan, assessment) = listening::admit_plan(&plan_bytes)?;
    let workload = assessment
        .workload
        .as_ref()
        .ok_or("New TTS capture requires an independently frozen workload allowance.")?;
    workload.verify_run(&json!({
        "totalAllowanceSeconds":request.total_allowance_seconds,
        "estimatedSeconds":request.estimated_seconds,
        "workloadReason":request.workload_reason,
    }))?;
    let common = super::profile(request.workers)?;
    if common["settingsSha256"] != assessment.settings_sha256
        || common["modelSetSha256"] != assessment.model_set_sha256
    {
        return Err("The actual TTS profile differs from the independently reviewed plan.".into());
    }
    crate::startup_cache::assert_arm64(&request.executable)?;
    let mut guards = vec![
        VerifiedFile::verify_with(
            &request.plan.path,
            u64::try_from(plan_bytes.len()).map_err(|error| error.to_string())?,
            &request.plan.sha256,
            checkpoint,
        )
        .map_err(|error| error.to_string())?,
        VerifiedFile::verify_with(
            &request.executable,
            request.executable_bytes,
            &assessment.executable_sha256,
            checkpoint,
        )
        .map_err(|error| error.to_string())?,
        VerifiedFile::verify_with(
            &request.adapter_path,
            ADAPTER_BYTES,
            ADAPTER_SHA256,
            checkpoint,
        )
        .map_err(|error| error.to_string())?,
    ];
    let model_plan = crate::speech::run(json!({
        "dataDirectory":request.data_directory, "model":"QwenTts", "ttsQuantization":"Q8_0"
    }))?;
    for artifact in model_plan["Plans"]
        .as_array()
        .ok_or("Missing compiled TTS model plan.")?
    {
        guards.push(
            VerifiedFile::verify_with(
                Path::new(artifact["Path"].as_str().ok_or("Missing model path.")?),
                artifact["Bytes"].as_u64().ok_or("Missing model size.")?,
                artifact["Sha256"].as_str().ok_or("Missing model hash.")?,
                checkpoint,
            )
            .map_err(|error| error.to_string())?,
        );
    }
    let path = |field: &str| -> Result<PathBuf> {
        Ok(PathBuf::from(
            model_plan[field]
                .as_str()
                .ok_or("Missing TTS model role.")?,
        ))
    };
    let models = Models {
        design: path("TtsModelPath")?,
        base: path("TtsVoiceModelPath")?,
        codec: path("TtsCodecPath")?,
    };
    Ok(Prepared {
        request,
        clock,
        parent,
        plan,
        assessment,
        models,
        _guards: guards,
    })
}

fn capture_process(prepared: &Prepared<'_>, spec: &ProcessSpec, entry: &mut Value) -> Result<()> {
    prepared.checkpoint()?;
    if available_memory_bytes().map_err(|error| error.to_string())? < REQUIRED_AVAILABLE_BYTES {
        return Err("TTS edit capture requires 9 GiB available physical memory.".into());
    }
    let process = OwnedProcess::start(spec).map_err(|error| error.to_string())?;
    entry["processId"] = json!(process.id());
    let mut samples = 0_u64;
    let mut peak_ws = 0;
    let mut peak_private = 0;
    let mut min_available = u64::MAX;
    let capture = (|| {
        loop {
            prepared.checkpoint()?;
            if let Some(exit) = process.try_wait().map_err(|error| error.to_string())? {
                entry["exitCode"] = json!(exit);
                if exit != 0 {
                    return Err(format!("TTS capture helper exited with code {exit}."));
                }
                break;
            }
            let memory = process.memory_usage().map_err(|error| error.to_string())?;
            let available = available_memory_bytes().map_err(|error| error.to_string())?;
            samples += 1;
            peak_ws = peak_ws.max(memory.peak_working_set_bytes);
            peak_private = peak_private.max(memory.private_bytes);
            min_available = min_available.min(available);
            if memory.working_set_bytes > spec.memory_limit_bytes
                || memory.private_bytes > spec.memory_limit_bytes
                || available < PHYSICAL_RESERVE_BYTES
            {
                return Err(
                    "TTS edit capture crossed its memory or physical reserve limit.".into(),
                );
            }
            for path in [&spec.stdout, &spec.stderr] {
                if fs::metadata(path).map_err(|error| error.to_string())?.len() > LOG_BYTES {
                    return Err("TTS edit capture exceeded bounded diagnostic output.".into());
                }
            }
            std::thread::sleep(
                prepared
                    .clock
                    .remaining(prepared.clock.work)?
                    .min(Duration::from_millis(SAMPLE_INTERVAL_MILLISECONDS)),
            );
        }
        Ok(())
    })();
    entry["memorySamples"] = json!(samples);
    entry["peakWorkingSetBytes"] = json!(peak_ws);
    entry["sampledPeakPrivateBytes"] = json!(peak_private);
    entry["minimumAvailablePhysicalBytes"] = json!((samples != 0).then_some(min_available));
    let job_peak = process
        .peak_job_memory_bytes()
        .map_err(|error| error.to_string());
    if let Ok(peak) = job_peak.as_ref() {
        entry["peakJobMemoryBytes"] = json!(peak);
    }
    // Always destroy the Job before releasing its source guards; never renew
    // the time budget on error or a spontaneous child exit.
    let stopped = prepared
        .clock
        .remaining(prepared.clock.end)
        .and_then(|remaining| {
            process
                .stop(remaining.min(Duration::from_secs(10)))
                .map_err(|error| error.to_string())
        });
    let active = process
        .active_processes()
        .map_err(|error| error.to_string());
    entry["teardownConfirmed"] = json!(stopped.is_ok() && matches!(active, Ok(0)));
    if matches!(active, Ok(0)) {
        entry["remainingJobMembers"] = json!(0);
    }
    drop(process);
    capture?;
    job_peak?;
    stopped?;
    if entry["teardownConfirmed"] != true || samples == 0 {
        return Err("Incomplete TTS capture process teardown or sampling.".into());
    }
    prepared.checkpoint()
}

fn capture_arm(prepared: &Prepared<'_>, edited: bool, entry: &mut Value) -> Result<()> {
    let name = if edited { "edited" } else { "original" };
    let lane = prepared.request.evidence_directory.join(name);
    fs::create_dir(&lane).map_err(|error| error.to_string())?;
    let clips = lane.join("clips");
    fs::create_dir(&clips).map_err(|error| error.to_string())?;
    let arm = Arm {
        schema_version: 1,
        executable_sha256: prepared.assessment.executable_sha256.clone(),
        model_set_sha256: prepared.assessment.model_set_sha256.clone(),
        settings_sha256: prepared.assessment.settings_sha256.clone(),
        plan_sha256: prepared.request.plan.sha256.clone(),
        assessment_sha256: prepared.plan["assessmentSha256"]
            .as_str()
            .ok_or("Missing assessment pin.")?
            .into(),
        workers: prepared.request.workers,
        models: Models {
            design: prepared.models.design.clone(),
            base: prepared.models.base.clone(),
            codec: prepared.models.codec.clone(),
        },
        adapter: edited.then(|| prepared.request.adapter_path.clone()),
        bodies: (0..REQUESTS.len())
            .map(|index| {
                prepared.plan["requests"][index]["bodyUtf8"]
                    .as_str()
                    .map(ToOwned::to_owned)
                    .ok_or("Missing frozen request body.".into())
            })
            .collect::<Result<Vec<_>>>()?,
        output_directory: clips,
        owner_started_tick: prepared.clock.start,
        work_deadline_tick: prepared.clock.work,
        clock_frequency: prepared.clock.frequency,
    };
    let request_path = lane.join("request.json");
    let handoff = save(
        &request_path,
        &serde_json::to_value(&arm).map_err(|error| error.to_string())?,
    )?;
    entry["request"] = json!(handoff);
    let spec = ProcessSpec {
        executable: prepared.request.executable.clone(),
        arguments: vec![
            OsString::from("--edit-capture"),
            "--request".into(),
            request_path.into_os_string(),
            "--sha256".into(),
            handoff.sha256.into(),
        ],
        working_directory: lane.clone(),
        stdout: lane.join("receipt.json"),
        stderr: lane.join("stderr.txt"),
        memory_limit_bytes: usize::try_from(MEMORY_LIMIT_BYTES)
            .map_err(|error| error.to_string())?,
        active_process_limit: 1,
    };
    let captured = capture_process(prepared, &spec, entry);
    // The receipt is a required replay input. Blank output is only an
    // observation, not an artifact or success marker.
    for (path, field) in [(&spec.stdout, "receipt"), (&spec.stderr, "stderr")] {
        if let Ok(bytes) =
            bounded_input::read_regular_file(path, LOG_BYTES, "TTS child output exceeds its bound.")
        {
            if bytes.iter().all(u8::is_ascii_whitespace) {
                fs::remove_file(path).map_err(|error| error.to_string())?;
                entry[format!("{field}Empty")] = json!(true);
            } else {
                entry[field] = json!(FilePin {
                    path: path.clone(),
                    sha256: identity::sha256(&bytes)
                });
            }
        }
    }
    captured
}

fn execute(
    request: &Request,
    clock: &Clock,
    report: &mut Value,
) -> Result<(Value, [Vec<ClipEvidence>; 2])> {
    let prepared = prepare(request, clock)?;
    report["assessmentSha256"] = prepared.plan["assessmentSha256"].clone();
    for edited in [false, true] {
        let started = clock.tick()?;
        let mut entry = json!({"arm":if edited {"edited"} else {"original"}, "status":"running",
            "startedTick":started,"powerBefore":power(), "teardownConfirmed":false, "exitCode":null});
        let result = capture_arm(&prepared, edited, &mut entry);
        entry["powerAfter"] = power();
        clock.close_span(started, &mut entry);
        entry["status"] = json!(if result.is_ok() {
            "completed"
        } else {
            "failed"
        });
        if let Err(error) = &result {
            entry["failure"] = json!(error);
        }
        report["arms"]
            .as_array_mut()
            .ok_or("Missing TTS arm inventory.")?
            .push(entry);
        result?;
    }
    prepared.checkpoint()?;
    // Read back and verify all original evidence before producing a listening
    // manifest. Equal endpoints alone do not qualify performance.
    report["powerAfter"] = power();
    clock.close_span(clock.start, report);
    report["status"] = json!("completed");
    let evidence = verify_run(&request.plan, &prepared.plan, &prepared.assessment, report)?;
    prepared.checkpoint()?;
    Ok((prepared.plan, evidence))
}

fn publish(
    request: &Request,
    report_pin: &FilePin,
    plan: &Value,
    evidence: [Vec<ClipEvidence>; 2],
) -> Result<Value> {
    let assessment_json = plan["assessmentJson"]
        .as_str()
        .ok_or("Missing frozen assessment.")?;
    let assessment_path = request.evidence_directory.join("assessment.json");
    crate::fs_guard::write_atomic_bytes(&assessment_path, assessment_json.as_bytes())
        .map_err(|error| error.to_string())?;
    let assessment_pin = FilePin {
        path: assessment_path,
        sha256: identity::sha256(assessment_json.as_bytes()),
    };
    let mut captures: Value =
        serde_json::from_str(assessment_json).map_err(|error| error.to_string())?;
    // The budget belongs to the independently pinned assessment, not a
    // producer-generated duplicate of that declaration.
    let _ = captures
        .as_object_mut()
        .ok_or("Missing frozen assessment object.")?
        .remove("workload");
    captures["schemaVersion"] = json!(2);
    captures["producer"] = json!({"plan":request.plan, "run":report_pin});
    let [original, edited] = evidence;
    for (index, pair) in captures["pairs"]
        .as_array_mut()
        .ok_or("Missing assessment pairs.")?
        .iter_mut()
        .enumerate()
    {
        pair["original"] = json!(original[index].wav);
        pair["edited"] = json!(edited[index].wav);
        pair["originalReference"] = json!(original[index].reference);
        pair["editedReference"] = json!(edited[index].reference);
    }
    let captures_pin = save(&request.evidence_directory.join("captures.json"), &captures)?;
    Ok(
        json!({"captures":captures_pin,"assessment":assessment_pin,"run":report_pin,
        "qualityVerdict":"pending-independent-blinded-listening","productionQualified":false}),
    )
}

pub(in crate::speech_evaluation) fn run(request: &Request) -> Result<Value> {
    let power_before = power();
    let (now, frequency) =
        bonsai_windows_process::monotonic_ticks().map_err(|error| error.to_string())?;
    let clock = Clock::admit(request, now, frequency)?;
    validate_external_path(&request.evidence_directory).map_err(|error| error.to_string())?;
    fs::create_dir(&request.evidence_directory).map_err(|error| error.to_string())?;
    let report_path = request.evidence_directory.join("capture-run.json");
    let mut report = json!({
        "schemaVersion":1,"kind":"bonsai-tts-edit-capture-run","status":"running",
        "planSha256":request.plan.sha256,"ownerStartedTick":clock.start,
        "workDeadlineTick":clock.work,"hardDeadlineTick":clock.end,
        "clockFrequency":clock.frequency,"totalAllowanceSeconds":request.total_allowance_seconds,
        "estimatedSeconds":request.estimated_seconds,"workloadReason":request.workload_reason,
        "fixedWork":"Two fresh supervised processes, each capturing both fixed held-out voice/text pairs; pinned intake, synthesis, teardown and evidence verification/publication.",
        "powerBefore":power_before,"powerAfter":null,"arms":[],"workers":request.workers,
        "powerStability":"unknown-between-endpoints","performanceQualified":false,
        "privateMemoryLimitBytes":MEMORY_LIMIT_BYTES,"requiredAvailableBytes":REQUIRED_AVAILABLE_BYTES,
        "physicalReserveBytes":PHYSICAL_RESERVE_BYTES,"sampleIntervalMilliseconds":SAMPLE_INTERVAL_MILLISECONDS,
    });
    let result = execute(request, &clock, &mut report);
    report["powerAfter"] = power();
    clock.close_span(clock.start, &mut report);
    let outcome = result.and_then(|(plan, evidence)| {
        if report["finishedTick"].is_null() {
            return Err("TTS aggregate completion clock is unavailable.".into());
        }
        clock.remaining(clock.end)?;
        let report_pin = save(&report_path, &report)?;
        let published = publish(request, &report_pin, &plan, evidence)?;
        clock.remaining(clock.end)?;
        Ok(published)
    });
    if let Err(error) = &outcome {
        report["status"] = json!("failed");
        report["failure"] = json!(error);
        // No failed run can publish an admissible manifest, even if the final
        // write was completed just as the original deadline expired.
        save(&report_path, &report)?;
    }
    outcome
}
