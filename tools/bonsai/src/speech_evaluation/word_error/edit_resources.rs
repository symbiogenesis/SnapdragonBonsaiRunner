//! Conservative screening of a frozen ASR recovery workload and its retained
//! resource measurements. Independent provenance verification remains external.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

use super::{EditComparison, FilePin};
use crate::{Result, bounded_input, identity};
use bonsai_artifacts::asr_edit_capture::{self, ArmKind as Arm, Artifact};

#[cfg(windows)]
mod native;
mod native_proof;
#[cfg(windows)]
pub(in crate::speech_evaluation) use native::{Request as CaptureRequest, capture};

pub(in crate::speech_evaluation) fn profile(workers: usize) -> Result<Value> {
    Ok(json!({
        "schemaVersion":1,
        "settings":asr_edit_capture::settings(workers).map_err(|error| error.to_string())?,
        "settingsSha256":asr_edit_capture::settings_sha256(workers).map_err(|error| error.to_string())?,
        "modelProcessStarted":false,
        "productionQualified":false
    }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    plan: FilePin,
    capture: FilePin,
    // Historical screens can be replayed without reinterpreting their opaque
    // workload digest, but cannot pass the current exact-input gate.
    #[serde(default)]
    workload: Option<FilePin>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Plan {
    schema_version: u32,
    reference_sha256: String,
    executable_sha256: String,
    settings_sha256: String,
    reference_model_sha256: String,
    smaller_model_sha256: String,
    adapter_sha256: String,
    adapter_scale: f32,
    derivation: FilePin,
    workload_sha256: String,
    order: [Arm; 3],
    budget_ms: u32,
    budget_reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    estimated_seconds: Option<u64>,
    min_latency_savings_basis_points: u32,
    min_private_savings_bytes: u64,
}

/// Model-free native schedule preparation. Callers supply the independently
/// frozen reference, derivation and exact PCM inventory, not arbitrary model
/// labels; model file and executable authentication remain capture obligations.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(in crate::speech_evaluation) struct PlanRequest {
    reference: FilePin,
    workload: FilePin,
    derivation: FilePin,
    executable_sha256: String,
    workers: usize,
    adapter_scale: f32,
    order: [Arm; 3],
    budget_ms: u32,
    budget_reason: String,
    estimated_seconds: u64,
    min_latency_savings_basis_points: u32,
    min_private_savings_bytes: u64,
}

fn native_budget_seconds(plan: &Plan, estimated_seconds: u64) -> Result<u64> {
    let budget = u64::from(plan.budget_ms) / 1000;
    if plan.budget_ms % 1000 != 0
        || !(60..=900).contains(&budget)
        || !(native_proof::WORK_RESERVE_SECONDS..=budget).contains(&estimated_seconds)
        || plan
            .estimated_seconds
            .is_some_and(|frozen| frozen != estimated_seconds)
    {
        return Err("Invalid predeclared ASR aggregate budget or estimate.".into());
    }
    Ok(budget)
}

#[cfg(any(windows, test))]
fn current_native_budget_seconds(plan: &Plan, estimated_seconds: u64) -> Result<u64> {
    if plan.schema_version != 2 || plan.estimated_seconds.is_none() {
        return Err("New ASR capture requires an independently frozen aggregate estimate.".into());
    }
    native_budget_seconds(plan, estimated_seconds)
}

fn native_reference_words(references: &BTreeMap<String, String>) -> Result<usize> {
    let words = references
        .values()
        .map(|text| text.split_whitespace().count())
        .sum();
    if words == 0 {
        return Err("Native ASR recovery requires a nonempty reference-word denominator.".into());
    }
    Ok(words)
}

pub(in crate::speech_evaluation) fn plan(request: &PlanRequest) -> Result<Value> {
    let (reference_model_sha256, derivation) = locked_derivation(&request.derivation)?;
    let plan = Plan {
        schema_version: 2,
        reference_sha256: request.reference.sha256.clone(),
        executable_sha256: request.executable_sha256.clone(),
        settings_sha256: asr_edit_capture::settings_sha256(request.workers)
            .map_err(|error| error.to_string())?,
        reference_model_sha256,
        smaller_model_sha256: derivation.base_pin().1.to_owned(),
        adapter_sha256: derivation.adapter_pin().1.to_owned(),
        adapter_scale: request.adapter_scale,
        derivation: FilePin {
            path: request.derivation.path.clone(),
            sha256: request.derivation.sha256.clone(),
        },
        workload_sha256: request.workload.sha256.clone(),
        order: request.order,
        budget_ms: request.budget_ms,
        budget_reason: request.budget_reason.clone(),
        estimated_seconds: Some(request.estimated_seconds),
        min_latency_savings_basis_points: request.min_latency_savings_basis_points,
        min_private_savings_bytes: request.min_private_savings_bytes,
    };
    validated_derivation(&plan)?;
    let references = super::read_corpus(&request.reference, super::Role::Reference, None)?;
    let reference_words = native_reference_words(&references)?;
    let clips = native_clips(&request.workload, &plan, &references)?;
    let samples = clips.iter().map(|clip| clip.bytes / 4).sum::<u64>();
    let plan_json = serde_json::to_string(&plan).map_err(|error| error.to_string())?;
    Ok(json!({
        "schemaVersion":1,
        "kind":"bonsai-asr-edit-plan",
        "planJson":plan_json,
        "planSha256":identity::sha256(plan_json.as_bytes()),
        "referenceSha256":plan.reference_sha256,
        "workloadSha256":plan.workload_sha256,
        "derivationSha256":request.derivation.sha256,
        "workers":request.workers,
        "estimatedSeconds":request.estimated_seconds,
        "referenceWords":reference_words,
        "pcmSha256s":clips.iter().map(|clip| &clip.sha256).collect::<Vec<_>>(),
        "samplesPerArm":samples,
        "samplesAllArms":3*samples,
        "modelProcessStarted":false,
        "independentProvenanceVerified":false,
        "productionQualified":false,
    }))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Workload {
    schema_version: u32,
    reference_sha256: String,
    settings_sha256: String,
    clips: Vec<WorkloadClip>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct WorkloadClip {
    pcm: FilePin,
    sample_count: u32,
}

const MAX_CLIP_SAMPLES: u32 = 30 * 16_000;

fn admit_workload(
    pin: &FilePin,
    plan: &Plan,
    references: &BTreeMap<String, String>,
) -> Result<Vec<String>> {
    if pin.sha256 != plan.workload_sha256 {
        return Err("ASR PCM workload pin differs from the frozen plan.".into());
    }
    let workload: Workload = bounded_input::read_json_bytes(&pin.read(64 * 1024)?)?;
    if workload.schema_version != 1
        || workload.reference_sha256 != plan.reference_sha256
        || workload.settings_sha256 != plan.settings_sha256
        || workload.clips.len() != references.len()
    {
        return Err("ASR PCM workload differs from the independent reference or settings.".into());
    }
    let mut seen = BTreeSet::new();
    let mut order = Vec::with_capacity(workload.clips.len());
    for clip in workload.clips {
        if !(1..=MAX_CLIP_SAMPLES).contains(&clip.sample_count)
            || !references.contains_key(&clip.pcm.sha256)
            || !seen.insert(clip.pcm.sha256.clone())
        {
            return Err("ASR PCM workload contains a missing, duplicate or invalid clip.".into());
        }
        let bytes = clip.pcm.read(u64::from(clip.sample_count) * 4)?;
        let extent = usize::try_from(clip.sample_count).map_err(|error| error.to_string())? * 4;
        if bytes.len() != extent
            || bytes.chunks_exact(4).any(|sample| {
                !f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]).is_finite()
            })
        {
            return Err(
                "ASR PCM workload must contain exactly the declared finite F32 samples.".into(),
            );
        }
        order.push(clip.pcm.sha256);
    }
    Ok(order)
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Ac {
    Connected,
    Disconnected,
    Unknown,
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Power {
    ac_status: Ac,
    #[serde(default)]
    battery_saver: Option<bool>,
    #[serde(default)]
    charge_percent: Option<u8>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Observation {
    arm: Arm,
    recognition_sha256: String,
    total_ms: u32,
    peak_private_bytes: u64,
    complete: bool,
    cleanup_complete: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pcm_sha256s: Option<Vec<String>>,
    before: Power,
    after: Power,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Capture {
    schema_version: u32,
    plan_sha256: String,
    workload_sha256: String,
    aggregate_ms: u32,
    aggregate_cleanup_complete: bool,
    observed_power_change: bool,
    before: Power,
    after: Power,
    observations: [Observation; 3],
    #[serde(default)]
    native_run: Option<FilePin>,
}

fn native_clips(
    pin: &FilePin,
    plan: &Plan,
    references: &BTreeMap<String, String>,
) -> Result<Vec<Artifact>> {
    let order = admit_workload(pin, plan, references)?;
    let workload: Workload = bounded_input::read_json_bytes(&pin.read(64 * 1024)?)?;
    workload
        .clips
        .into_iter()
        .zip(order)
        .map(|(clip, expected)| {
            if clip.pcm.sha256 != expected {
                return Err("ASR native workload order changed.".into());
            }
            let bytes = u64::from(clip.sample_count) * 4;
            let original = clip.pcm.read(bytes)?;
            if original.len() != usize::try_from(bytes).map_err(|e| e.to_string())? {
                return Err("ASR native workload clip extent changed.".into());
            }
            asr_edit_capture::pcm(&original).map_err(|error| error.to_string())?;
            Ok(Artifact {
                path: clip.pcm.path,
                bytes,
                sha256: clip.pcm.sha256,
            })
        })
        .collect()
}

fn admit_plan(plan: &Plan, comparison: &EditComparison) -> Result<()> {
    if plan.reference_sha256 != comparison.reference.sha256
        || plan.executable_sha256 != comparison.executable_sha256
        || plan.settings_sha256 != comparison.settings_sha256
        || plan.reference_model_sha256 != comparison.reference_model_sha256
        || plan.smaller_model_sha256 != comparison.smaller_model_sha256
        || plan.adapter_sha256 != comparison.adapter_sha256
        || plan.adapter_scale != comparison.adapter_scale
    {
        return Err("ASR resource plan differs from the comparison profiles.".into());
    }
    validated_derivation(plan)?;
    Ok(())
}

fn validated_derivation(plan: &Plan) -> Result<bonsai_artifacts::speech_lora::AsrRecoveryReceipt> {
    if !matches!(
        (plan.schema_version, plan.estimated_seconds),
        (1, None) | (2, Some(_))
    ) || [
        &plan.reference_sha256,
        &plan.executable_sha256,
        &plan.settings_sha256,
        &plan.reference_model_sha256,
        &plan.smaller_model_sha256,
        &plan.adapter_sha256,
        &plan.workload_sha256,
    ]
    .into_iter()
    .any(|hash| !identity::is_lower_hex(hash, 64))
        || !(0.0 < plan.adapter_scale && plan.adapter_scale <= 2.0)
        || ![Arm::Original, Arm::Smaller, Arm::Edited]
            .iter()
            .all(|arm| plan.order.contains(arm))
        || !(1..=900_000).contains(&plan.budget_ms)
        || plan.budget_reason.trim().is_empty()
        || plan.budget_reason.len() > 1024
        || plan.budget_reason.contains('\0')
        || !(1..=9999).contains(&plan.min_latency_savings_basis_points)
        || plan.min_private_savings_bytes == 0
    {
        return Err("ASR resource plan must bind the comparison, a fixed three-arm workload, budget and positive savings thresholds.".into());
    }
    if let Some(estimate) = plan.estimated_seconds {
        native_budget_seconds(plan, estimate)?;
    }
    let (reference_sha256, derivation) = locked_derivation(&plan.derivation)?;
    if derivation.base_pin().1 != plan.smaller_model_sha256
        || reference_sha256 != plan.reference_model_sha256
        || derivation.adapter_pin().1 != plan.adapter_sha256
    {
        return Err(
            "ASR resource plan requires the source-bound recovery derivation receipt.".into(),
        );
    }
    Ok(derivation)
}

fn locked_derivation(
    pin: &FilePin,
) -> Result<(String, bonsai_artifacts::speech_lora::AsrRecoveryReceipt)> {
    let reference: Value =
        serde_json::from_slice(asr_edit_capture::MODEL_LOCK).map_err(|error| error.to_string())?;
    let reference_sha256 = reference["sha256"]
        .as_str()
        .ok_or("Missing ASR reference digest.")?;
    let reference_bytes = reference["bytes"]
        .as_u64()
        .ok_or("Missing ASR reference size.")?;
    let derivation = bonsai_artifacts::speech_lora::AsrRecoveryReceipt::decode(
        &pin.read(16 * 1024 * 1024)?,
        reference_sha256,
        reference_bytes,
    )
    .map_err(|error| error.to_string())?;
    Ok((reference_sha256.to_owned(), derivation))
}

fn recognition_pin(arm: Arm, comparison: &EditComparison) -> &str {
    match arm {
        Arm::Original => &comparison.original.sha256,
        Arm::Smaller => &comparison.smaller.sha256,
        Arm::Edited => &comparison.edited.sha256,
    }
}

fn admit_capture(
    capture: &Capture,
    plan: &Plan,
    plan_hash: &str,
    comparison: &EditComparison,
) -> Result<()> {
    if !matches!(
        (capture.schema_version, capture.native_run.is_some()),
        (1, false) | (2, true)
    ) || capture.plan_sha256 != plan_hash
        || capture.workload_sha256 != plan.workload_sha256
        || capture.aggregate_ms == 0
        || capture
            .observations
            .iter()
            .zip(plan.order)
            .any(|(record, arm)| {
                record.arm != arm
                    || record.recognition_sha256 != recognition_pin(arm, comparison)
                    || record.total_ms == 0
                    || record.peak_private_bytes == 0
            })
        || u64::from(capture.aggregate_ms)
            < capture
                .observations
                .iter()
                .map(|record| u64::from(record.total_ms))
                .sum::<u64>()
    {
        return Err("ASR resource capture differs from the frozen schedule, recognition pins or aggregate work.".into());
    }
    Ok(())
}

fn power_agreement(capture: &Capture) -> Result<bool> {
    let endpoints = [capture.before, capture.after].into_iter().chain(
        capture
            .observations
            .iter()
            .flat_map(|record| [record.before, record.after]),
    );
    let mut saver = None;
    let mut consistent = capture.before.ac_status != Ac::Unknown && !capture.observed_power_change;
    for power in endpoints {
        if power.charge_percent.is_some_and(|charge| charge > 100) {
            return Err("ASR power observations have a charge percentage outside 0..=100.".into());
        }
        consistent &= power.ac_status == capture.before.ac_status;
        if let Some(current) = power.battery_saver {
            consistent &= saver.is_none_or(|previous| previous == current);
            saver = Some(current);
        }
    }
    Ok(consistent)
}

pub(super) fn assess(
    request: &Request,
    comparison: &EditComparison,
    original_errors: u32,
    smaller_errors: u32,
    edited_errors: u32,
    references: &BTreeMap<String, String>,
) -> Result<Value> {
    let plan: Plan = bounded_input::read_json_bytes(&request.plan.read(64 * 1024)?)?;
    admit_plan(&plan, comparison)?;
    let capture: Capture = bounded_input::read_json_bytes(&request.capture.read(64 * 1024)?)?;
    admit_capture(&capture, &plan, &request.plan.sha256, comparison)?;
    let order = request
        .workload
        .as_ref()
        .map(|pin| admit_workload(pin, &plan, references))
        .transpose()?;
    let mut capture_order_verified = order.is_some();
    if let Some(order) = &order {
        for record in &capture.observations {
            match &record.pcm_sha256s {
                Some(observed) if observed != order => {
                    return Err(
                        "ASR resource arm input order differs from the frozen PCM workload.".into(),
                    );
                }
                None => capture_order_verified = false,
                Some(_) => {}
            }
        }
    }
    let find = |arm| {
        capture
            .observations
            .iter()
            .find(|record| record.arm == arm)
            .ok_or("Missing ASR resource arm.")
    };
    let original = find(Arm::Original)?;
    let edited = find(Arm::Edited)?;
    let matched_power = power_agreement(&capture)?;
    let within_budget = capture.aggregate_ms <= plan.budget_ms;
    let complete = capture.aggregate_cleanup_complete
        && capture
            .observations
            .iter()
            .all(|record| record.complete && record.cleanup_complete);
    let has_reference_words = references
        .values()
        .any(|text| text.split_whitespace().next().is_some());
    let accuracy_preserved = has_reference_words && edited_errors <= original_errors;
    let edit_improved_smaller = has_reference_words && edited_errors < smaller_errors;
    let latency_pass = u64::from(edited.total_ms) * 10_000
        <= u64::from(original.total_ms) * u64::from(10_000 - plan.min_latency_savings_basis_points);
    let memory_pass = original
        .peak_private_bytes
        .checked_sub(edited.peak_private_bytes)
        .is_some_and(|savings| savings >= plan.min_private_savings_bytes);
    let performance_eligible = matched_power && within_budget && complete && capture_order_verified;
    let source_bound = if let Some(native) = &capture.native_run {
        let workload = request
            .workload
            .as_ref()
            .ok_or("Source-bound ASR capture requires the independently pinned PCM workload.")?;
        native_proof::verify(
            native,
            &request.plan,
            &plan,
            &capture,
            comparison,
            &native_clips(workload, &plan, references)?,
        )?;
        true
    } else {
        false
    };
    let frozen_estimate_verified =
        source_bound && plan.schema_version == 2 && plan.estimated_seconds.is_some();
    Ok(json!({
        "planSha256":request.plan.sha256,
        "captureSha256":request.capture.sha256,
        "derivationSha256":plan.derivation.sha256,
        "workloadSha256":plan.workload_sha256,
        "workloadBytesVerified":order.is_some(),
        "captureOrderVerified":capture_order_verified,
        "observations":capture.observations,
        "aggregateMs":capture.aggregate_ms,
        "budgetMs":plan.budget_ms,
        "budgetReason":plan.budget_reason,
        "aggregatePower":{"before":capture.before,"after":capture.after,
            "observedPowerChange":capture.observed_power_change},
        "powerEndpointsAgree":matched_power,
        "withinBudget":within_budget,
        "allArmsCompleteAndCleanedUp":complete,
        "accuracyPreserved":accuracy_preserved,
        "editImprovedSmaller":edit_improved_smaller,
        "performanceEligible":performance_eligible,
        "latencyThresholdMet":performance_eligible.then_some(latency_pass),
        "memoryThresholdMet":performance_eligible.then_some(memory_pass),
        "screenPassed":performance_eligible && accuracy_preserved && edit_improved_smaller && latency_pass && memory_pass,
        "sourceBoundCaptureVerified":source_bound,
        "independentlyFrozenEstimateVerified":frozen_estimate_verified,
        "sourceBoundScreenPassed":source_bound.then_some(frozen_estimate_verified && performance_eligible && accuracy_preserved && edit_improved_smaller && latency_pass && memory_pass),
        "nativePrivateMemoryDefinition":source_bound.then_some("25 ms sampled root-process private commit peak; lower bound, excludes mapped residency"),
        "powerStability":"unknown-between-endpoints",
        "independentProvenanceVerified":false,
        "productionQualified":false
    }))
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    #[test]
    fn asr_edit_plan_freezes_native_workload_derivation_budget_and_estimate() -> Result<()> {
        let dir = crate::bounded_input::ScratchDir::new("asr-edit-plan")?;
        let pin = |name: &str, bytes: &[u8]| -> Result<Value> {
            let path = dir.join(name);
            std::fs::write(&path, bytes).map_err(|error| error.to_string())?;
            Ok(json!({"path":path,"sha256":identity::sha256(bytes)}))
        };
        let pin_json = |name: &str, value: &Value| -> Result<Value> {
            let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
            pin(name, &bytes)
        };
        let pcm = pin("one.f32le", &0.25_f32.to_le_bytes().repeat(201))?;
        let reference = pin_json(
            "reference.json",
            &json!({
                "schemaVersion":1,"role":"reference",
                "clips":[{"pcmSha256":pcm["sha256"],"text":"fixed words"}]
            }),
        )?;
        let settings = asr_edit_capture::settings_sha256(4).map_err(|error| error.to_string())?;
        let workload = pin_json(
            "workload.json",
            &json!({
                "schemaVersion":1,"settingsSha256":settings,"referenceSha256":reference["sha256"],
                "clips":[{"pcm":pcm,"sampleCount":201}]
            }),
        )?;
        let lock: Value = serde_json::from_slice(asr_edit_capture::MODEL_LOCK)
            .map_err(|error| error.to_string())?;
        let digest = |c: char| c.to_string().repeat(64);
        let derivation = pin_json(
            "derivation.json",
            &json!({
                "schemaVersion":2,"kind":"bonsai-speech-lora-diff-extract","target":"asr",
                "sourcePinsVerified":true,"asrRecoveryGeometryCompared":true,
                "asrRecoveryRetainedTensorBytes":1,"published":true,
                "baseGgufSha256":digest('a'),"baseGgufBytes":10,
                "tunedGgufSha256":lock["sha256"],"tunedGgufBytes":lock["bytes"],
                "artifactSha256":digest('b'),"artifactBytes":100
            }),
        )?;
        let mut request = json!({
            "operation":"asr-edit-plan","reference":reference,"workload":workload,
            "derivation":derivation,"executableSha256":digest('c'),"workers":4,
            "adapterScale":1.0,"order":["smaller","original","edited"],
            "budgetMs":300_000,"budgetReason":"Fixed synthetic fixture.","estimatedSeconds":120,
            "minLatencySavingsBasisPoints":1000,"minPrivateSavingsBytes":1024
        });
        let report = crate::speech_evaluation::run(request.clone())?;
        let bytes = report["planJson"]
            .as_str()
            .ok_or("Missing ASR plan JSON.")?
            .as_bytes();
        let mut plan: Plan = bounded_input::read_json_bytes(bytes)?;
        assert_eq!(report["planSha256"], identity::sha256(bytes));
        assert_eq!(plan.schema_version, 2);
        assert_eq!(
            plan.reference_model_sha256,
            lock["sha256"].as_str().ok_or("Missing locked digest.")?
        );
        assert_eq!(plan.smaller_model_sha256, digest('a'));
        assert_eq!(plan.estimated_seconds, Some(120));
        assert_eq!(native_budget_seconds(&plan, 120)?, 300);
        assert_eq!(current_native_budget_seconds(&plan, 120)?, 300);
        assert!(native_budget_seconds(&plan, 121).is_err());
        assert!(current_native_budget_seconds(&plan, 121).is_err());
        plan.schema_version = 1;
        plan.estimated_seconds = None;
        // Replay can still describe historical work, but the producer cannot
        // start a new qualification capture from an unpinned estimate.
        assert_eq!(native_budget_seconds(&plan, 120)?, 300);
        assert!(current_native_budget_seconds(&plan, 120).is_err());
        assert_eq!(report["samplesPerArm"], 201);
        assert_eq!(report["samplesAllArms"], 603);
        assert_eq!(report["referenceWords"], 2);
        assert_eq!(report["productionQualified"], false);
        for (field, bad) in [
            ("workers", json!(5)),
            ("order", json!(["original", "original", "edited"])),
            ("estimatedSeconds", json!(301)),
            ("budgetMs", json!(300_001)),
        ] {
            let mut mutated = request.clone();
            mutated[field] = bad;
            assert!(crate::speech_evaluation::run(mutated).is_err(), "{field}");
        }
        let short = pin("short.f32le", &0.25_f32.to_le_bytes())?;
        let short_reference = pin_json(
            "short-reference.json",
            &json!({
                "schemaVersion":1,"role":"reference",
                "clips":[{"pcmSha256":short["sha256"],"text":"short"}]
            }),
        )?;
        request["reference"] = short_reference.clone();
        request["workload"] = pin_json(
            "short-workload.json",
            &json!({
                "schemaVersion":1,"settingsSha256":settings,
                "referenceSha256":short_reference["sha256"],
                "clips":[{"pcm":short,"sampleCount":1}]
            }),
        )?;
        assert!(crate::speech_evaluation::run(request).is_err());
        Ok(())
    }
}
