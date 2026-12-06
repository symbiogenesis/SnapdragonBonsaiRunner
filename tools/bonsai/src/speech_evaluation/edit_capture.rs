//! Source-bound paired TTS capture and independent retained-artifact admission.

use super::{FilePin, listening};
use crate::{Result, identity};
use bonsai_artifacts::tts_edit_capture::{
    ADAPTER_SCALE, ADAPTER_SHA256, Arm, MIN_REFERENCE_SAMPLES, MODEL_LOCK, REQUESTS, SAMPLE_RATE,
    settings, settings_sha256, sha256, validate_arm,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::path::Path;

const GIB: u64 = 1024 * 1024 * 1024;
const MEMORY_LIMIT_BYTES: u64 = 16 * GIB;
const REQUIRED_AVAILABLE_BYTES: u64 = 9 * GIB;
const PHYSICAL_RESERVE_BYTES: u64 = 5 * GIB;
const WORK_RESERVE_SECONDS: u64 = 30;
const SAMPLE_INTERVAL_MILLISECONDS: u64 = 25;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub(super) use windows::{Request, run};

/// Model-free derivation of canonical common settings for independent review.
pub(super) fn profile(workers: usize) -> Result<Value> {
    Ok(json!({
        "schemaVersion": 1,
        "modelSetSha256": sha256(MODEL_LOCK).map_err(|error| error.to_string())?,
        "settings": settings(workers).map_err(|error| error.to_string())?,
        "settingsSha256": settings_sha256(workers).map_err(|error| error.to_string())?,
        "adapterSha256": ADAPTER_SHA256,
        "adapterScale": ADAPTER_SCALE,
        "modelProcessStarted": false,
        "productionQualified": false,
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ArmReceipt {
    schema_version: u32,
    provider: String,
    phase: String,
    cases: Vec<CaseReceipt>,
    production_qualified: bool,
    arm_request_sha256: String,
    model_set_sha256: String,
    settings_sha256: String,
    executable_sha256: String,
    plan_sha256: String,
    assessment_sha256: String,
    arm: String,
    adapter_sha256: Option<String>,
    adapter_scale: Option<f32>,
    status: String,
    failure_kind: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CaseReceipt {
    pair_index: usize,
    request_sha256: String,
    design_reference_sha256: String,
    design_reference_samples: usize,
    design_reference_file: String,
    wav_sha256: String,
    wav_file: String,
    sample_count: usize,
    sample_rate: u32,
}

pub(super) struct ClipEvidence {
    pub(super) wav: FilePin,
    pub(super) reference: FilePin,
}

fn pin(path: &Path, digest: &str) -> FilePin {
    FilePin {
        path: path.to_owned(),
        sha256: digest.to_owned(),
    }
}

fn parse_pin(value: &Value) -> Result<FilePin> {
    serde_json::from_value(value.clone()).map_err(|error| error.to_string())
}

fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T> {
    let value = crate::strict_json::decode(bytes).map_err(|error| error.to_string())?;
    serde_json::from_value(value).map_err(|error| error.to_string())
}

fn verify_reference(file: &FilePin, samples: usize) -> Result<()> {
    let bytes = file.read(720_000 * 4)?;
    if !(MIN_REFERENCE_SAMPLES..=720_000).contains(&samples)
        || bytes.len() != samples * 4
        || bytes
            .as_chunks::<4>()
            .0
            .iter()
            .any(|sample| !f32::from_bits(u32::from_le_bytes(*sample)).is_finite())
    {
        return Err("Invalid complete Design-reference PCM.".into());
    }
    Ok(())
}

fn verify_wav(file: &FilePin, samples: usize) -> Result<()> {
    let bytes = file.read(5_760_044)?;
    let pcm = bonsai_audio::mono_pcm16_data(&bytes, SAMPLE_RATE, 2_880_000)
        .ok_or("Invalid complete TTS output WAV.")?;
    if samples == 0 || pcm.len() / 2 != samples {
        return Err("TTS WAV sample count differs from the producer receipt.".into());
    }
    Ok(())
}

fn valid_power(value: &Value) -> bool {
    if value["Source"] != "GetSystemPowerStatus"
        || !["AcConnected", "BatterySaver", "BatteryPercent"]
            .iter()
            .all(|field| value.get(*field).is_some())
    {
        return false;
    }
    match value["Status"].as_str() {
        Some("unknown") => ["AcConnected", "BatterySaver", "BatteryPercent"]
            .iter()
            .all(|field| value[*field].is_null()),
        Some("observed") => {
            (value["AcConnected"].is_null() || value["AcConnected"].is_boolean())
                && value["BatterySaver"].is_boolean()
                && (value["BatteryPercent"].is_null()
                    || value["BatteryPercent"]
                        .as_u64()
                        .is_some_and(|count| count <= 100))
        }
        _ => false,
    }
}

fn verify_arm(
    entry: &Value,
    edited: bool,
    plan_pin: &FilePin,
    plan: &Value,
    assessment: &listening::Assessment,
    run: &Value,
) -> Result<Vec<ClipEvidence>> {
    let name = if edited { "edited" } else { "original" };
    if entry["status"] != "completed"
        || entry["arm"] != name
        || entry["teardownConfirmed"] != true
        || entry["exitCode"] != 0
        || entry["remainingJobMembers"] != 0
        || entry["memorySamples"].as_u64().is_none_or(|n| n == 0)
        || entry["peakWorkingSetBytes"].as_u64().is_none_or(|n| n == 0)
        || entry["peakJobMemoryBytes"].as_u64().is_none_or(|n| n == 0)
        || !valid_power(&entry["powerBefore"])
        || !valid_power(&entry["powerAfter"])
    {
        return Err(
            "TTS arm did not complete with verified teardown and resource observations.".into(),
        );
    }
    if assessment.workload.is_some()
        && (entry["processId"]
            .as_u64()
            .is_none_or(|id| !(1..=u64::from(u32::MAX)).contains(&id))
            || [
                "peakWorkingSetBytes",
                "sampledPeakPrivateBytes",
                "peakJobMemoryBytes",
            ]
            .iter()
            .any(|field| {
                entry[*field]
                    .as_u64()
                    .is_none_or(|n| !(1..=MEMORY_LIMIT_BYTES).contains(&n))
            })
            || entry["minimumAvailablePhysicalBytes"]
                .as_u64()
                .is_none_or(|n| n < PHYSICAL_RESERVE_BYTES))
    {
        return Err("TTS arm lacks complete process and bounded memory evidence.".into());
    }
    let handoff = parse_pin(&entry["request"])?;
    let arm: Arm = decode(&handoff.read(64 * 1024)?)?;
    validate_arm(&arm).map_err(|error| error.to_string())?;
    if arm.executable_sha256 != assessment.executable_sha256
        || arm.model_set_sha256 != assessment.model_set_sha256
        || arm.settings_sha256 != assessment.settings_sha256
        || arm.plan_sha256 != plan_pin.sha256
        || plan["assessmentSha256"] != arm.assessment_sha256
        || arm.adapter.is_some() != edited
        || run["ownerStartedTick"] != arm.owner_started_tick
        || run["workDeadlineTick"] != arm.work_deadline_tick
        || run["clockFrequency"] != arm.clock_frequency
        || run["workers"] != arm.workers
    {
        return Err("TTS arm handoff differs from the frozen profile or original clock.".into());
    }
    let receipt_file = parse_pin(&entry["receipt"])?;
    let receipt: ArmReceipt = decode(&receipt_file.read(64 * 1024)?)?;
    if receipt.schema_version != 1
        || receipt.provider != "bonsai-tts-replay-edit-capture"
        || receipt.phase != "completed"
        || receipt.production_qualified
        || receipt.arm_request_sha256 != handoff.sha256
        || receipt.model_set_sha256 != arm.model_set_sha256
        || receipt.settings_sha256 != arm.settings_sha256
        || receipt.executable_sha256 != arm.executable_sha256
        || receipt.plan_sha256 != arm.plan_sha256
        || receipt.assessment_sha256 != arm.assessment_sha256
        || receipt.arm != name
        || receipt.adapter_sha256.as_deref() != edited.then_some(ADAPTER_SHA256)
        || receipt.adapter_scale != edited.then_some(ADAPTER_SCALE)
        || receipt.status != "completed"
        || receipt.failure_kind.is_some()
        || receipt.cases.len() != REQUESTS.len()
    {
        return Err("TTS producer receipt differs from its admitted arm handoff.".into());
    }
    let mut clips = Vec::with_capacity(REQUESTS.len());
    for (index, case) in receipt.cases.into_iter().enumerate() {
        if case.pair_index != index
            || case.request_sha256 != identity::sha256(arm.bodies[index].as_bytes())
            || case.sample_rate != SAMPLE_RATE
            || case.wav_file != format!("pair-{index}.wav")
            || case.design_reference_file != format!("pair-{index}-design.f32le")
        {
            return Err(
                "TTS producer returned an incomplete, reordered or substituted case.".into(),
            );
        }
        let wav = pin(&arm.output_directory.join(case.wav_file), &case.wav_sha256);
        let reference = pin(
            &arm.output_directory.join(case.design_reference_file),
            &case.design_reference_sha256,
        );
        verify_wav(&wav, case.sample_count)?;
        verify_reference(&reference, case.design_reference_samples)?;
        clips.push(ClipEvidence { wav, reference });
    }
    Ok(clips)
}

pub(super) fn verify_run(
    plan_pin: &FilePin,
    plan: &Value,
    assessment: &listening::Assessment,
    run: &Value,
) -> Result<[Vec<ClipEvidence>; 2]> {
    if run["schemaVersion"] != 1
        || run["kind"] != "bonsai-tts-edit-capture-run"
        || run["status"] != "completed"
        || run["planSha256"] != plan_pin.sha256
        || run["assessmentSha256"] != plan["assessmentSha256"]
        || run["performanceQualified"] != false
        || !valid_power(&run["powerBefore"])
        || !valid_power(&run["powerAfter"])
    {
        return Err("TTS paired capture run is incomplete or has mismatched identities.".into());
    }
    let count = |key: &str| -> Result<u64> {
        run[key]
            .as_u64()
            .ok_or_else(|| "Invalid TTS capture aggregate clock.".into())
    };
    let start = count("ownerStartedTick")?;
    let frequency = count("clockFrequency")?;
    let allowance = count("totalAllowanceSeconds")?;
    let work = count("workDeadlineTick")?;
    let hard = count("hardDeadlineTick")?;
    let estimated = count("estimatedSeconds")?;
    let finished = count("finishedTick")?;
    if let Some(workload) = &assessment.workload {
        workload.verify_run(run)?;
        if run["privateMemoryLimitBytes"] != MEMORY_LIMIT_BYTES
            || run["requiredAvailableBytes"] != REQUIRED_AVAILABLE_BYTES
            || run["physicalReserveBytes"] != PHYSICAL_RESERVE_BYTES
            || run["sampleIntervalMilliseconds"] != SAMPLE_INTERVAL_MILLISECONDS
        {
            return Err("TTS capture substituted its resource limits or sampling policy.".into());
        }
    }
    if start == 0
        || frequency == 0
        || !(60..=900).contains(&allowance)
        || !(WORK_RESERVE_SECONDS..=allowance).contains(&estimated)
        || finished < start
        || finished >= hard
        || count("elapsedTicks")? != finished - start
        || frequency
            .checked_mul(allowance)
            .and_then(|ticks| start.checked_add(ticks))
            != Some(hard)
        || frequency
            .checked_mul(allowance - WORK_RESERVE_SECONDS)
            .and_then(|ticks| start.checked_add(ticks))
            != Some(work)
    {
        return Err("TTS capture did not preserve its reviewed aggregate allowance.".into());
    }
    let arms = run["arms"]
        .as_array()
        .filter(|arms| arms.len() == 2)
        .ok_or("TTS capture requires exactly the two declared arms.")?;
    let mut previous = start;
    for entry in arms {
        let arm_start = entry["startedTick"]
            .as_u64()
            .ok_or("Missing TTS arm start.")?;
        let arm_end = entry["finishedTick"]
            .as_u64()
            .ok_or("Missing TTS arm finish.")?;
        if arm_start < previous
            || arm_end <= arm_start
            || arm_end >= work
            || arm_end > finished
            || entry["elapsedTicks"].as_u64() != Some(arm_end - arm_start)
        {
            return Err("TTS arms exceeded or renewed the original aggregate clock.".into());
        }
        previous = arm_end;
    }
    let original = verify_arm(&arms[0], false, plan_pin, plan, assessment, run)?;
    let edited = verify_arm(&arms[1], true, plan_pin, plan, assessment, run)?;
    for (baseline, candidate) in original.iter().zip(&edited) {
        if baseline.reference.path == candidate.reference.path
            || baseline.wav.path == candidate.wav.path
            || baseline.reference.sha256 != candidate.reference.sha256
        {
            return Err("The paired TTS arms did not independently generate the identical Design-reference PCM.".into());
        }
    }
    Ok([original, edited])
}

pub(super) fn read_run(pin: &FilePin) -> Result<Value> {
    decode(&pin.read(128 * 1024)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bounded_input;

    #[test]
    fn tts_edit_capture_profile_binds_common_settings_and_exact_frozen_plan() -> Result<()> {
        let first = profile(4)?;
        assert_eq!(
            first["modelSetSha256"],
            sha256(MODEL_LOCK).map_err(|e| e.to_string())?
        );
        assert_ne!(first["settingsSha256"], profile(8)?["settingsSha256"]);
        for count in [0, 257] {
            assert!(profile(count).is_err());
        }
        let mut plan = super::super::run(json!({"operation":"tts-edit-plan",
            "executableSha256":"a".repeat(64),
            "modelSetSha256":first["modelSetSha256"],
            "settingsSha256":first["settingsSha256"]}))?;
        listening::admit_plan(plan.to_string().as_bytes())?;
        plan["requests"][0]["bodyUtf8"] = json!("{}");
        assert!(listening::admit_plan(plan.to_string().as_bytes()).is_err());
        Ok(())
    }

    #[test]
    fn tts_edit_capture_reference_requires_complete_finite_original_float_bytes() -> Result<()> {
        let dir = bounded_input::ScratchDir::new("tts-edit-reference")?;
        let path = dir.join("reference.f32le");
        let mut bytes = 0.5_f32.to_le_bytes().repeat(MIN_REFERENCE_SAMPLES);
        bytes[..4].copy_from_slice(&(-0.0_f32).to_le_bytes());
        std::fs::write(&path, &bytes).map_err(|e| e.to_string())?;
        let pin = pin(&path, &identity::sha256(&bytes));
        verify_reference(&pin, MIN_REFERENCE_SAMPLES)?;
        assert!(verify_reference(&pin, MIN_REFERENCE_SAMPLES - 1).is_err());
        bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&path, &bytes).map_err(|e| e.to_string())?;
        assert!(verify_reference(&pin, MIN_REFERENCE_SAMPLES).is_err());
        let nan_pin = FilePin {
            path,
            sha256: identity::sha256(&bytes),
        };
        assert!(verify_reference(&nan_pin, MIN_REFERENCE_SAMPLES).is_err());
        Ok(())
    }

    #[test]
    fn tts_edit_capture_replays_exact_handoffs_receipts_and_matched_design_reference() -> Result<()>
    {
        use bonsai_artifacts::tts_edit_capture::{Models, request_body};
        let dir = bounded_input::ScratchDir::new("tts-edit-proof")?;
        let file = |path: &Path, bytes: &[u8]| -> Result<FilePin> {
            std::fs::write(path, bytes).map_err(|error| error.to_string())?;
            Ok(pin(path, &identity::sha256(bytes)))
        };
        let common = profile(4)?;
        let plan = super::super::run(json!({"operation":"tts-edit-plan",
            "executableSha256":"a".repeat(64),"modelSetSha256": common["modelSetSha256"],
            "settingsSha256":common["settingsSha256"],
            "workload":{"totalAllowanceSeconds":300,"estimatedSeconds":100,
                "workloadReason":"Two fixed pairs in fresh paired arms."}}))?;
        let plan_bytes = plan.to_string();
        let plan_pin = file(&dir.join("plan.json"), plan_bytes.as_bytes())?;
        let (_, assessment) = listening::admit_plan(plan_bytes.as_bytes())?;
        let mut arms = Vec::new();
        for (arm_index, name) in ["original", "edited"].into_iter().enumerate() {
            let lane = dir.join(name);
            std::fs::create_dir(&lane).map_err(|error| error.to_string())?;
            let arm = Arm {
                schema_version: 1,
                executable_sha256: assessment.executable_sha256.clone(),
                model_set_sha256: assessment.model_set_sha256.clone(),
                settings_sha256: assessment.settings_sha256.clone(),
                plan_sha256: plan_pin.sha256.clone(),
                assessment_sha256: plan["assessmentSha256"]
                    .as_str()
                    .ok_or("Missing assessment.")?
                    .into(),
                workers: 4,
                models: Models {
                    design: dir.join("design.gguf"),
                    base: dir.join("base.gguf"),
                    codec: dir.join("codec.gguf"),
                },
                adapter: (arm_index == 1).then(|| dir.join("adapter.json")),
                bodies: (0..REQUESTS.len())
                    .map(request_body)
                    .collect::<std::io::Result<Vec<_>>>()
                    .map_err(|e| e.to_string())?,
                output_directory: lane.clone(),
                owner_started_tick: 1000,
                work_deadline_tick: 271_000,
                clock_frequency: 1000,
            };
            let handoff = file(
                &lane.join("request.json"),
                &serde_json::to_vec(&arm).map_err(|e| e.to_string())?,
            )?;
            let mut cases = Vec::new();
            for index in 0..REQUESTS.len() {
                let reference_name = format!("pair-{index}-design.f32le");
                let reference = file(
                    &lane.join(&reference_name),
                    &0.5_f32.to_le_bytes().repeat(MIN_REFERENCE_SAMPLES),
                )?;
                let wav_name = format!("pair-{index}.wav");
                let mut wav = bonsai_audio::mono_pcm16_header(SAMPLE_RATE, 1)
                    .ok_or("WAV header.")?
                    .to_vec();
                wav.extend_from_slice(
                    &i16::try_from(arm_index * 2 + index)
                        .map_err(|e| e.to_string())?
                        .to_le_bytes(),
                );
                let wav_pin = file(&lane.join(&wav_name), &wav)?;
                cases.push(json!({"pairIndex":index,"requestSha256":identity::sha256(arm.bodies[index].as_bytes()),
                    "designReferenceSha256":reference.sha256,"designReferenceSamples":MIN_REFERENCE_SAMPLES,"designReferenceFile":reference_name,
                    "wavSha256":wav_pin.sha256,"wavFile":wav_name,"sampleCount":1,"sampleRate":SAMPLE_RATE}));
            }
            let receipt = json!({"schemaVersion":1,"provider":"bonsai-tts-replay-edit-capture",
                "phase":"completed","status":"completed","failureKind":null,"productionQualified":false,
                "cases":cases,"armRequestSha256":handoff.sha256,"modelSetSha256":arm.model_set_sha256,
                "settingsSha256":arm.settings_sha256,"executableSha256":arm.executable_sha256,
                "planSha256":arm.plan_sha256,"assessmentSha256":arm.assessment_sha256,"arm":name,
                "adapterSha256":(arm_index == 1).then_some(ADAPTER_SHA256),
                "adapterScale":(arm_index == 1).then_some(ADAPTER_SCALE)});
            let receipt = file(&lane.join("receipt.json"), receipt.to_string().as_bytes())?;
            let power = json!({"Status":"unknown","Source":"GetSystemPowerStatus","AcConnected":null,"BatterySaver":null,"BatteryPercent":null});
            arms.push(json!({"arm":name,"status":"completed","teardownConfirmed":true,
                "startedTick":2000+arm_index*2000,"finishedTick":3000+arm_index*2000,"elapsedTicks":1000,
                "processId":1,"remainingJobMembers":0,"exitCode":0,"memorySamples":1,"peakWorkingSetBytes":1,
                "sampledPeakPrivateBytes":1,"minimumAvailablePhysicalBytes":PHYSICAL_RESERVE_BYTES,
                "peakJobMemoryBytes":1,"request":handoff,"receipt":receipt,"powerBefore":power,"powerAfter":power}));
        }
        let power = json!({"Status":"unknown","Source":"GetSystemPowerStatus","AcConnected":null,"BatterySaver":null,"BatteryPercent":null});
        let mut run = json!({"schemaVersion":1,"kind":"bonsai-tts-edit-capture-run","status":"completed",
            "planSha256":plan_pin.sha256,"assessmentSha256":plan["assessmentSha256"],"performanceQualified":false,
            "powerBefore":power,"powerAfter":power,"workers":4,"ownerStartedTick":1000,"workDeadlineTick":271_000,
            "hardDeadlineTick":301_000,"clockFrequency":1000,"totalAllowanceSeconds":300,"estimatedSeconds":100,
            "workloadReason":"Two fixed pairs in fresh paired arms.",
            "finishedTick":6000,"elapsedTicks":5000,
            "privateMemoryLimitBytes":MEMORY_LIMIT_BYTES,"requiredAvailableBytes":REQUIRED_AVAILABLE_BYTES,
            "physicalReserveBytes":PHYSICAL_RESERVE_BYTES,"sampleIntervalMilliseconds":SAMPLE_INTERVAL_MILLISECONDS,
            "arms":arms});
        let verify = |value: &Value| verify_run(&plan_pin, &plan, &assessment, value);
        let evidence = verify(&run)?;
        assert_eq!(evidence[0].len(), 2);
        // Internally coherent producer arithmetic cannot replace the
        // independently reviewed estimate or reason.
        run["estimatedSeconds"] = json!(101);
        assert!(verify(&run).is_err());
        run["estimatedSeconds"] = json!(100);
        run["workloadReason"] = json!("Different declaration.");
        assert!(verify(&run).is_err());
        run["workloadReason"] = json!("Two fixed pairs in fresh paired arms.");
        run["privateMemoryLimitBytes"] = json!(MEMORY_LIMIT_BYTES + 1);
        assert!(verify(&run).is_err());
        run["privateMemoryLimitBytes"] = json!(MEMORY_LIMIT_BYTES);
        for (field, invalid, original) in [
            ("processId", json!(0), json!(1)),
            (
                "sampledPeakPrivateBytes",
                json!(MEMORY_LIMIT_BYTES + 1),
                json!(1),
            ),
            (
                "minimumAvailablePhysicalBytes",
                json!(PHYSICAL_RESERVE_BYTES - 1),
                json!(PHYSICAL_RESERVE_BYTES),
            ),
            (
                "peakJobMemoryBytes",
                json!(MEMORY_LIMIT_BYTES + 1),
                json!(1),
            ),
        ] {
            run["arms"][0][field] = invalid;
            assert!(verify(&run).is_err());
            run["arms"][0][field] = original;
        }
        run["arms"][0]["teardownConfirmed"] = json!(false);
        assert!(verify(&run).is_err());
        run["arms"][0]["teardownConfirmed"] = json!(true);
        run["workDeadlineTick"] = json!(272_000);
        assert!(verify(&run).is_err());
        run["workDeadlineTick"] = json!(271_000);
        let saved_power = run["arms"][1]["powerAfter"].clone();
        run["arms"][1]["powerAfter"] = json!({});
        assert!(verify(&run).is_err());
        run["arms"][1]["powerAfter"] = saved_power;
        let changed = evidence[1][0].reference.path.clone();
        let changed_bytes = 0.25_f32.to_le_bytes().repeat(MIN_REFERENCE_SAMPLES);
        std::fs::write(&changed, &changed_bytes).map_err(|error| error.to_string())?;
        assert!(verify(&run).is_err());
        // A producer cannot recalculate its own edited reference hashes to
        // disguise different speaker conditioning as a controlled pair.
        let receipt_path = dir.join("edited").join("receipt.json");
        let mut receipt = read_run(&parse_pin(&run["arms"][1]["receipt"])?)?;
        receipt["cases"][0]["designReferenceSha256"] = json!(identity::sha256(&changed_bytes));
        run["arms"][1]["receipt"] = json!(file(&receipt_path, receipt.to_string().as_bytes())?);
        assert!(verify(&run).is_err());
        Ok(())
    }
}
