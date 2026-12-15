//! Offline review of practical, selected-device compressed-KV comparisons.

use bonsai_cpu_policy::context::{
    MODEL_CONTEXT_TOKENS, RSQ4_KV_BYTES_PER_TOKEN, RSQ4K3V_KV_BYTES_PER_TOKEN,
};
use bonsai_cpu_policy::hardware::SnapdragonFamily;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::identity::{is_lower_hex, sha256};

#[derive(Deserialize)]
#[serde(
    tag = "operation",
    rename_all = "kebab-case",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum Request {
    Plan {
        declaration: Declaration,
    },
    Review {
        declaration: Declaration,
        evidence: Box<Evidence>,
        review_pins: [Vec<ReviewPin>; 3],
    },
    BlindPacket {
        packet: BlindPacket,
    },
    ReviewIdentity {
        assessment: QualityReview,
    },
    CapacityProjection {
        occupied_tokens: usize,
    },
}

fn capacity_projection(occupied_tokens: usize) -> crate::Result<Value> {
    const HEAD_RECORDS_PER_TOKEN: u64 = 16 * 4;
    const V3_BYTES_PER_HEAD: u64 = 256 * 3 / 8 + 4;
    const AFFINE_V2_BYTES_PER_HEAD: u64 = 256 * 2 / 8 + 2 * 4;
    require(
        (1..=MODEL_CONTEXT_TOKENS).contains(&occupied_tokens),
        "Occupied tokens must be within the verified model context.",
    )?;
    let tokens = u64::try_from(occupied_tokens).map_err(|error| error.to_string())?;
    let affine_v2 = RSQ4K3V_KV_BYTES_PER_TOKEN
        - HEAD_RECORDS_PER_TOKEN * (V3_BYTES_PER_HEAD - AFFINE_V2_BYTES_PER_HEAD);
    let account = |bytes_per_token| {
        json!({
            "bytesPerToken": bytes_per_token,
            "oneCopyBytes": tokens * bytes_per_token,
            "twoCopyBytes": 2 * tokens * bytes_per_token,
        })
    };
    Ok(json!({
        "status": "payload-projection-only",
        "occupiedTokens": occupied_tokens,
        "k4v4": account(RSQ4_KV_BYTES_PER_TOKEN),
        "k4v3": account(RSQ4K3V_KV_BYTES_PER_TOKEN),
        "k4AffineV2Head256F32MinStep": account(affine_v2),
    }))
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Declaration {
    identities: Identities,
    candidate_author_id: String,
    capture_producer_id: String,
    workloads: [Workload; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    responsiveness_ceilings: Option<ResponsivenessCeilings>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ResponsivenessCeilings {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_ttft_milliseconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_end_to_end_milliseconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    min_decode_tokens_per_second: Option<f64>,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Identities {
    runner_revision: String,
    prism_revision: String,
    runtime_sha256: String,
    model_sha256: String,
    adapter_profile: AdapterProfile,
    adapter_sha256: Option<String>,
    template_sha256: String,
    compiler_identity: String,
    device_identity: String,
    processor_name: String,
    driver_identity: String,
    codec_identity: String,
    sampler_sha256: String,
    adapter_scale: Option<f64>,
    seed: u32,
    context_tokens: u32,
    max_completion_tokens: u32,
    row_workers: u8,
    projection_backend: String,
}

#[derive(Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum AdapterProfile {
    AdapterFree,
    Daisyrose,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Workload {
    id: String,
    prompt_sha256: String,
    rubric_sha256: String,
    objective_checks: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    responsiveness_ceilings: Option<ResponsivenessCeilings>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Evidence {
    plan_sha256: String,
    controls: Controls,
    pairs: [Pair; 3],
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent evidence attestations are simultaneous checks, not mutually exclusive lifecycle states."
)]
struct Controls {
    exact_packed_restore: bool,
    cancellation_recovery: bool,
    edited_prefix_recovery: bool,
    adapter_scale_recovery: bool,
    explicit_f16_rollback: bool,
    owned_cleanup: bool,
    no_full_history_mirror: bool,
    comparable_whole_task_memory_coverage: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Pair {
    id: String,
    prompt: String,
    baseline: Arm,
    candidate: Arm,
    quality: Vec<QualityReview>,
    objective_checks: Vec<Check>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Arm {
    identities: Identities,
    kv_cache: String,
    graph_identity: String,
    input_tokens: u32,
    generated_tokens: u32,
    occupied_tokens: u32,
    complete: bool,
    answer: String,
    answer_sha256: String,
    peak_private_bytes: u64,
    peak_kv_bytes: u64,
    kv_observation_tokens: u32,
    extra_failed_or_retried_requests: u32,
    #[serde(default)]
    ttft_milliseconds: Option<f64>,
    end_to_end_milliseconds: Option<f64>,
    #[serde(default)]
    decode_tokens_per_second: Option<f64>,
    power_before: Power,
    power_after: Power,
    uninterrupted_power_observed: bool,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Power {
    ac_connected: Option<bool>,
    battery_saver: Option<bool>,
    battery_percent: Option<u8>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct QualityReview {
    review_method: ReviewMethod,
    reviewer_id: String,
    reviewer_model: Option<String>,
    reviewer_configuration_sha256: Option<String>,
    rubric_sha256: String,
    blind_packet_sha256: String,
    answers: [AnswerReview; 2],
}

#[derive(Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum ReviewMethod {
    IndependentAgent,
    IndependentHuman,
}

// The neutral answer order is frozen with the assessment before the caller
// supplies the independently retained unblinding mapping.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AnswerReview {
    answer_sha256: String,
    judgment: Judgment,
}

#[derive(Deserialize, Serialize)]
#[serde(
    tag = "status",
    rename_all = "kebab-case",
    rename_all_fields = "camelCase",
    deny_unknown_fields
)]
enum Judgment {
    Scored {
        usefulness: u8,
        material_defect: bool,
        observation: String,
        supporting_passage: String,
    },
    Abstained {
        reason: String,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BlindPacket {
    plan_sha256: String,
    workload_id: String,
    prompt: String,
    rubric_sha256: String,
    answers: [CapturedAnswer; 2],
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CapturedAnswer {
    answer: String,
    answer_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ReviewPin {
    decision_sha256: String,
    blind_packet_sha256: String,
    first_arm: ArmKind,
}

#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum ArmKind {
    Baseline,
    Candidate,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Check {
    id: String,
    baseline_passed: bool,
    candidate_passed: bool,
}

fn require(condition: bool, message: &str) -> crate::Result<()> {
    condition.ok_or_else(|| message.into())
}

fn concrete(value: &str) -> bool {
    !value.trim().is_empty()
        && value.len() <= 1024
        && !value.trim().eq_ignore_ascii_case("unknown")
        && !value.chars().any(char::is_control)
}

fn validate_identities(ids: &Identities) -> crate::Result<()> {
    require(
        [&ids.runner_revision, &ids.prism_revision]
            .iter()
            .all(|value| is_lower_hex(value, 40))
            && [
                &ids.runtime_sha256,
                &ids.model_sha256,
                &ids.template_sha256,
                &ids.codec_identity,
                &ids.sampler_sha256,
            ]
            .iter()
            .all(|value| is_lower_hex(value, 64)),
        "Comparison requires full source and numerical/artifact SHA identities.",
    )?;
    let model: Value =
        serde_json::from_str(include_str!("../../../config/bonsai-2-5-27b.lock.json"))
            .map_err(|error| error.to_string())?;
    let adapter: Value =
        serde_json::from_str(include_str!("../../../config/daisyrose-lora.lock.json"))
            .map_err(|error| error.to_string())?;
    require(
        model["variants"]["pq2"]["sha256"] == ids.model_sha256,
        "The K1 comparison is bound to the current Bonsai 2.5 PQ2 representation.",
    )?;
    let composition_matches = match (&ids.adapter_profile, &ids.adapter_sha256, ids.adapter_scale) {
        (AdapterProfile::AdapterFree, None, None) => true,
        (AdapterProfile::Daisyrose, Some(sha256), Some(scale)) => {
            adapter["sha256"] == *sha256
                && adapter["baseModelSha256"] == ids.model_sha256
                && adapter["defaultScaleTenths"]
                    .as_u64()
                    .and_then(|tenths| u16::try_from(tenths).ok())
                    .is_some_and(|tenths| {
                        (1..=20).contains(&tenths)
                            && (f64::from(tenths) / 10.0).to_bits() == scale.to_bits()
                    })
        }
        _ => false,
    };
    require(
        composition_matches,
        "Use either explicit adapter-free PQ2 or the exact configured DaisyRose composition; qualify them separately.",
    )?;
    require(
        [
            &ids.compiler_identity,
            &ids.device_identity,
            &ids.driver_identity,
        ]
        .iter()
        .all(|value| concrete(value))
            && matches!(
                SnapdragonFamily::from_processor_name(&ids.processor_name),
                Some(SnapdragonFamily::XElite | SnapdragonFamily::X2EliteExtreme)
            ),
        "Comparison requires a concrete compiler, device, driver and observed X1 Elite or X2 Elite Extreme.",
    )
}

fn validate_ceilings(ceilings: &ResponsivenessCeilings) -> crate::Result<()> {
    let valid_positive = |value: Option<f64>| value.is_none_or(|v| v.is_finite() && v > 0.0);
    require(
        (ceilings.max_ttft_milliseconds.is_some()
            || ceilings.max_end_to_end_milliseconds.is_some()
            || ceilings.min_decode_tokens_per_second.is_some())
            && valid_positive(ceilings.max_ttft_milliseconds)
            && valid_positive(ceilings.max_end_to_end_milliseconds)
            && valid_positive(ceilings.min_decode_tokens_per_second)
            && ceilings
                .max_ttft_milliseconds
                .zip(ceilings.max_end_to_end_milliseconds)
                .is_none_or(|(ttft, e2e)| ttft <= e2e),
        "Predeclared direct responsiveness ceilings must be finite positive limits with TTFT <= end-to-end.",
    )
}

fn effective_ceilings(
    declaration: &Declaration,
    workload: &Workload,
) -> Option<ResponsivenessCeilings> {
    match (
        declaration.responsiveness_ceilings.as_ref(),
        workload.responsiveness_ceilings.as_ref(),
    ) {
        (None, None) => None,
        (Some(base), None) => Some(base.clone()),
        (None, Some(task)) => Some(task.clone()),
        (Some(base), Some(task)) => Some(ResponsivenessCeilings {
            max_ttft_milliseconds: task.max_ttft_milliseconds.or(base.max_ttft_milliseconds),
            max_end_to_end_milliseconds: task
                .max_end_to_end_milliseconds
                .or(base.max_end_to_end_milliseconds),
            min_decode_tokens_per_second: task
                .min_decode_tokens_per_second
                .or(base.min_decode_tokens_per_second),
        }),
    }
}

fn policy(declaration: &Declaration) -> crate::Result<Value> {
    validate_identities(&declaration.identities)?;
    if let Some(ceilings) = &declaration.responsiveness_ceilings {
        validate_ceilings(ceilings)?;
    }
    require(
        concrete(&declaration.candidate_author_id) && concrete(&declaration.capture_producer_id),
        "Declare the candidate author and capture producer before review.",
    )?;
    let ids = &declaration.identities;
    require(
        ids.seed == 42
            && ids.context_tokens == 8192
            && (1..=4096).contains(&ids.max_completion_tokens)
            && matches!(ids.row_workers, 1 | 4 | 8 | 12)
            && concrete(&ids.projection_backend),
        "Declare the fixed seed and 8K bound, supported worker count and projection placement.",
    )?;
    for (workload, expected) in declaration.workloads.iter().zip([
        "deep-retrieval",
        "instructions",
        "creative-continuation",
    ]) {
        if let Some(ceilings) = &workload.responsiveness_ceilings {
            validate_ceilings(ceilings)?;
        }
        if let Some(effective) = effective_ceilings(declaration, workload) {
            validate_ceilings(&effective)?;
        }
        require(
            workload.id == expected
                && is_lower_hex(&workload.prompt_sha256, 64)
                && is_lower_hex(&workload.rubric_sha256, 64)
                && !workload.objective_checks.is_empty()
                && workload.objective_checks.len() <= 16
                && workload.objective_checks.iter().all(|id| concrete(id))
                && workload
                    .objective_checks
                    .iter()
                    .enumerate()
                    .all(|(index, id)| !workload.objective_checks[..index].contains(id)),
            "Declare the three ordered held-out prompts, rubrics and unique objective checks before capture.",
        )?;
    }
    Ok(json!({
        "schemaVersion": 2, "declaration": declaration,
        "profile": {"baseline": "f16", "candidate": "rsq4", "contextTokens": 8192,
            "weightRepresentation": "Bonsai-2.5-PQ2_0", "adapterProfile": ids.adapter_profile,
            "adapterScale": ids.adapter_scale, "seed": 42, "reserveTokens": 64, "target": "aarch64-pc-windows-msvc",
            "recurrentState": "unchanged-f32"},
        "thresholds": {"deepOccupiedTokensMinimum": 7168, "kvReductionPercentMinimum": 65,
            "deepPeakPrivateSavingsBytesMinimum": 134_217_728,
            "minimumUsefulness": 3, "meanUsefulnessDropMaximum": 0.5, "individualUsefulnessDropMaximum": 1,
            "qualifiedLatencyRegressionPercentMaximum": 10},
        "scope": "Three held-out pairs support selected-device development review only. No exact FP16 answer/logit parity, speedup or cross-device claim."
    }))
}

fn digest(value: &Value) -> crate::Result<String> {
    let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
    let result = sha256(&bytes);
    require(
        is_lower_hex(&result, 64),
        "Unable to compute comparison integrity digest.",
    )?;
    Ok(result)
}

fn validate_arm(arm: &Arm, ids: &Identities, profile: &str) -> crate::Result<()> {
    require(
        arm.identities == *ids
            && arm.kv_cache == profile
            && concrete(&arm.graph_identity)
            && arm.graph_identity.contains(&format!("kv-{profile}")),
        "Capture source, model, adapter, device or cache identity differs from the declaration.",
    )?;
    let total = arm
        .input_tokens
        .checked_add(arm.generated_tokens)
        .ok_or("Capture token counts overflow.")?;
    let reserved = arm
        .input_tokens
        .checked_add(ids.max_completion_tokens)
        .and_then(|count| count.checked_add(64))
        .ok_or("Capture reservation overflows.")?;
    require(
        arm.complete
            && !arm.answer.trim().is_empty()
            && arm.answer.len() <= 1024 * 1024
            && is_lower_hex(&arm.answer_sha256, 64)
            && sha256(arm.answer.as_bytes()) == arm.answer_sha256
            && (1..=8192).contains(&arm.input_tokens)
            && (1..=4096).contains(&arm.generated_tokens)
            && arm.occupied_tokens >= total.saturating_sub(1)
            && arm.occupied_tokens <= total
            && arm.generated_tokens <= ids.max_completion_tokens
            && arm.occupied_tokens <= 8192
            && total <= 8192
            && reserved <= 8192
            && arm.kv_observation_tokens > 0
            && arm.kv_observation_tokens <= arm.occupied_tokens
            && arm.extra_failed_or_retried_requests == 0,
        "Capture requires complete retained answer bytes, a matching digest and valid 8K token counts.",
    )?;
    require(
        arm.peak_private_bytes > 0
            && arm.peak_private_bytes <= (1 << 40)
            && arm.peak_kv_bytes > 0
            && arm.peak_kv_bytes <= arm.peak_private_bytes
            && [
                arm.power_before.battery_percent,
                arm.power_after.battery_percent,
            ]
            .iter()
            .all(|charge| charge.is_none_or(|value| value <= 100))
            && arm
                .ttft_milliseconds
                .is_none_or(|value| value.is_finite() && value > 0.0)
            && arm
                .end_to_end_milliseconds
                .is_none_or(|value| value.is_finite() && value > 0.0)
            && arm
                .decode_tokens_per_second
                .is_none_or(|value| value.is_finite() && value > 0.0)
            && arm
                .ttft_milliseconds
                .zip(arm.end_to_end_milliseconds)
                .is_none_or(|(ttft, e2e)| ttft <= e2e),
        "Capture has invalid complete-task peak memory, power or latency observations.",
    )
}

fn eligible_arm_power(arm: &Arm) -> bool {
    arm.uninterrupted_power_observed
        && arm.power_before.ac_connected.is_some()
        && arm.power_before.battery_saver.is_some()
        && arm.power_before.ac_connected == arm.power_after.ac_connected
        && arm.power_before.battery_saver == arm.power_after.battery_saver
}

fn evaluate_direct_responsiveness(
    candidate: &Arm,
    ceilings: Option<&ResponsivenessCeilings>,
) -> (Option<bool>, Value) {
    let eligible_power = eligible_arm_power(candidate);
    let Some(ceilings) = ceilings else {
        return (
            None,
            json!({
                "required": false,
                "eligiblePower": eligible_power,
            }),
        );
    };
    let check = |limit: Option<f64>, observed: Option<f64>, passes: fn(f64, f64) -> bool| {
        limit.map(|ceiling| {
            if eligible_power {
                observed.map(|value| passes(value, ceiling))
            } else {
                None
            }
        })
    };
    let ttft_passed = check(
        ceilings.max_ttft_milliseconds,
        candidate.ttft_milliseconds,
        |value, ceiling| value <= ceiling,
    );
    let e2e_passed = check(
        ceilings.max_end_to_end_milliseconds,
        candidate.end_to_end_milliseconds,
        |value, ceiling| value <= ceiling,
    );
    let decode_tps_passed = check(
        ceilings.min_decode_tokens_per_second,
        candidate.decode_tokens_per_second,
        |value, ceiling| value >= ceiling,
    );
    let checks = [ttft_passed, e2e_passed, decode_tps_passed];
    let overall = if checks
        .into_iter()
        .flatten()
        .any(|result| result == Some(false))
    {
        Some(false)
    } else if checks
        .into_iter()
        .flatten()
        .all(|result| result == Some(true))
    {
        Some(true)
    } else {
        None
    };
    (
        overall,
        json!({
            "required": true,
            "eligiblePower": eligible_power,
            "ceilings": ceilings,
            "observed": {
                "ttftMilliseconds": candidate.ttft_milliseconds,
                "endToEndMilliseconds": candidate.end_to_end_milliseconds,
                "decodeTokensPerSecond": candidate.decode_tokens_per_second,
            },
            "ttftPassed": ttft_passed.flatten(),
            "endToEndPassed": e2e_passed.flatten(),
            "decodeTokensPerSecondPassed": decode_tps_passed.flatten(),
            "passed": overall,
        }),
    )
}

fn comparable_power(baseline: &Arm, candidate: &Arm) -> bool {
    let observations = [
        &baseline.power_before,
        &baseline.power_after,
        &candidate.power_before,
        &candidate.power_after,
    ];
    baseline.uninterrupted_power_observed
        && candidate.uninterrupted_power_observed
        && observations[0].ac_connected.is_some()
        && observations[0].battery_saver.is_some()
        && observations.iter().all(|power| {
            power.ac_connected == observations[0].ac_connected
                && power.battery_saver == observations[0].battery_saver
        })
}

fn serialized_digest<T: Serialize>(value: &T) -> crate::Result<String> {
    digest(&serde_json::to_value(value).map_err(|error| error.to_string())?)
}

fn packet_identity(packet: &BlindPacket) -> crate::Result<String> {
    require(
        is_lower_hex(&packet.plan_sha256, 64)
            && is_lower_hex(&packet.rubric_sha256, 64)
            && matches!(
                packet.workload_id.as_str(),
                "deep-retrieval" | "instructions" | "creative-continuation"
            )
            && !packet.prompt.trim().is_empty()
            && packet.answers.iter().all(|answer| {
                !answer.answer.trim().is_empty()
                    && answer.answer.len() <= 1024 * 1024
                    && sha256(answer.answer.as_bytes()) == answer.answer_sha256
            }),
        "Blind packet requires complete prompts, answers and valid frozen identities.",
    )?;
    serialized_digest(packet)
}

fn answer_review(review: &AnswerReview, arm: &Arm) -> crate::Result<Option<(u8, bool)>> {
    require(
        review.answer_sha256 == arm.answer_sha256,
        "Assessment does not bind the exact answer in the frozen order.",
    )?;
    match &review.judgment {
        Judgment::Scored {
            usefulness,
            material_defect,
            observation,
            supporting_passage,
        } => {
            require(
                (1..=5).contains(usefulness)
                    && concrete(observation)
                    && !supporting_passage.trim().is_empty()
                    && supporting_passage.len() <= 4096
                    && arm.answer.contains(supporting_passage.as_str()),
                "Scored answer requires a 1..5 rating, observation and exact supporting passage.",
            )?;
            Ok(Some((*usefulness, *material_defect)))
        }
        Judgment::Abstained { reason } => {
            require(concrete(reason), "Abstention requires a concrete reason.")?;
            Ok(None)
        }
    }
}

struct PairQuality {
    passed: Option<bool>,
    drops: [Option<i16>; 2],
    review_verdicts: Vec<Value>,
}

fn quality_result(
    pair: &Pair,
    workload: &Workload,
    declaration: &Declaration,
    plan_sha256: &str,
    pins: &[ReviewPin],
) -> crate::Result<PairQuality> {
    require(
        pair.quality.len() <= 2 && pair.quality.len() == pins.len(),
        "The two independent assessments must have a one-to-one frozen pin inventory.",
    )?;
    if let ([first, second], [first_pin, second_pin]) = (&pair.quality[..], pins) {
        require(
            !first
                .reviewer_id
                .trim()
                .eq_ignore_ascii_case(second.reviewer_id.trim())
                && first_pin.decision_sha256 != second_pin.decision_sha256
                && first_pin.first_arm != second_pin.first_arm,
            "Assessments require distinct reviewers and decisions in opposite answer order.",
        )?;
    }
    let mut drops = [None; 2];
    let mut assessments = [None; 2];
    let mut review_verdicts = Vec::new();
    for (index, (review, pin)) in pair.quality.iter().zip(pins).enumerate() {
        require(
            concrete(&review.reviewer_id)
                && !review
                    .reviewer_id
                    .trim()
                    .eq_ignore_ascii_case(declaration.candidate_author_id.trim())
                && !review
                    .reviewer_id
                    .trim()
                    .eq_ignore_ascii_case(declaration.capture_producer_id.trim())
                && review
                    .reviewer_model
                    .as_ref()
                    .is_none_or(|model| concrete(model))
                && review
                    .reviewer_configuration_sha256
                    .as_ref()
                    .is_none_or(|digest| is_lower_hex(digest, 64))
                && review.rubric_sha256 == workload.rubric_sha256
                && serialized_digest(review)? == pin.decision_sha256,
            "Assessment must match its independently frozen decision digest, rubric and reviewer provenance.",
        )?;
        let (first, second) = match pin.first_arm {
            ArmKind::Baseline => (&pair.baseline, &pair.candidate),
            ArmKind::Candidate => (&pair.candidate, &pair.baseline),
        };
        let packet = BlindPacket {
            plan_sha256: plan_sha256.to_owned(),
            workload_id: workload.id.clone(),
            prompt: pair.prompt.clone(),
            rubric_sha256: workload.rubric_sha256.clone(),
            answers: [first, second].map(|arm| CapturedAnswer {
                answer: arm.answer.clone(),
                answer_sha256: arm.answer_sha256.clone(),
            }),
        };
        require(
            packet_identity(&packet)? == pin.blind_packet_sha256
                && review.blind_packet_sha256 == pin.blind_packet_sha256,
            "Frozen blind packet differs from the capture or independently retained unblinding order.",
        )?;
        let first = answer_review(&review.answers[0], first)?;
        let second = answer_review(&review.answers[1], second)?;
        if let (Some(first), Some(second)) = (first, second) {
            let (baseline, candidate) = match pin.first_arm {
                ArmKind::Baseline => (first, second),
                ArmKind::Candidate => (second, first),
            };
            let drop = i16::from(baseline.0) - i16::from(candidate.0);
            drops[index] = Some(drop);
            assessments[index] = Some((
                baseline.0 >= 3 && candidate.0 >= 3 && !baseline.1 && !candidate.1 && drop <= 1,
                baseline.1,
                candidate.1,
            ));
        }
        review_verdicts.push(json!({
            "reviewerId": review.reviewer_id,
            "reviewMethod": review.review_method,
            "reviewerModel": review.reviewer_model,
            "reviewerConfigurationSha256": review.reviewer_configuration_sha256,
            "rubricSha256": review.rubric_sha256,
            "binding": pin,
            "qualityPassed": assessments[index].map(|result| result.0),
            "usefulnessDrop": drops[index],
        }));
    }
    // Each independent assessment must pass and agree on material defects.
    // Missing/abstained or gate-changing disagreements remain unresolved.
    let passed = match assessments {
        [Some(first), Some(second)] if first == second => Some(first.0),
        _ => None,
    };
    Ok(PairQuality {
        passed,
        drops,
        review_verdicts,
    })
}

fn pair_result(
    pair: &Pair,
    workload: &Workload,
    declaration: &Declaration,
    quality: &PairQuality,
) -> crate::Result<Value> {
    let ids = &declaration.identities;
    require(
        pair.id == workload.id && sha256(pair.prompt.as_bytes()) == workload.prompt_sha256,
        "Capture prompt bytes or workload order differs from the declared held-out corpus.",
    )?;
    validate_arm(&pair.baseline, ids, "f16")?;
    validate_arm(&pair.candidate, ids, "rsq4")?;
    require(
        pair.baseline.input_tokens == pair.candidate.input_tokens
            && pair.baseline.graph_identity != pair.candidate.graph_identity
            && pair.baseline.kv_observation_tokens == pair.candidate.kv_observation_tokens,
        "Pairs must use identical input tokens and distinct cache graph identities.",
    )?;
    require(
        pair.objective_checks.len() == workload.objective_checks.len()
            && pair
                .objective_checks
                .iter()
                .zip(&workload.objective_checks)
                .all(|(check, id)| check.id == *id),
        "Review must retain every predeclared objective check in order.",
    )?;
    let objective_passed = pair
        .objective_checks
        .iter()
        .all(|check| check.baseline_passed && check.candidate_passed);
    let quality_passed = if objective_passed {
        quality.passed
    } else {
        Some(false)
    };
    let cache_memory = pair.id != "deep-retrieval"
        || pair.candidate.peak_kv_bytes * 100 <= pair.baseline.peak_kv_bytes * 35;
    let private_savings = pair
        .baseline
        .peak_private_bytes
        .checked_sub(pair.candidate.peak_private_bytes);
    let deep_memory = pair.id != "deep-retrieval"
        || (pair.baseline.kv_observation_tokens >= 7168
            && pair.candidate.kv_observation_tokens >= 7168
            && private_savings.is_some_and(|bytes| bytes >= 128 * 1024 * 1024));
    let latency = if comparable_power(&pair.baseline, &pair.candidate) {
        pair.baseline
            .end_to_end_milliseconds
            .zip(pair.candidate.end_to_end_milliseconds)
            .map(|(baseline, candidate)| candidate <= baseline * 1.10)
    } else {
        None
    };
    let ceilings = effective_ceilings(declaration, workload);
    let (direct_responsiveness, direct_responsiveness_details) =
        evaluate_direct_responsiveness(&pair.candidate, ceilings.as_ref());
    let passed = if quality_passed == Some(false)
        || !cache_memory
        || !deep_memory
        || latency == Some(false)
        || direct_responsiveness == Some(false)
    {
        Some(false)
    } else if quality_passed == Some(true)
        && latency == Some(true)
        && (ceilings.is_none() || direct_responsiveness == Some(true))
    {
        Some(true)
    } else {
        None
    };
    Ok(json!({"id": pair.id, "qualityPassed": quality_passed,
        "objectivePassed": objective_passed, "reviewVerdicts": quality.review_verdicts,
        "cacheMemoryPassed": cache_memory, "deepProcessMemoryPassed": deep_memory,
        "privateSavingsBytes": private_savings, "qualifiedLatencyPassed": latency,
        "directResponsivenessRequired": ceilings.is_some(),
        "directResponsivenessPassed": direct_responsiveness,
        "directResponsiveness": direct_responsiveness_details,
        "baselineAnswerSha256": pair.baseline.answer_sha256,
        "candidateAnswerSha256": pair.candidate.answer_sha256,
        "power": {"baselineBefore": pair.baseline.power_before, "baselineAfter": pair.baseline.power_after,
            "candidateBefore": pair.candidate.power_before, "candidateAfter": pair.candidate.power_after},
        "passed": passed}))
}

fn review(
    declaration: &Declaration,
    evidence: &Evidence,
    plan: &Value,
    review_pins: &[Vec<ReviewPin>; 3],
) -> crate::Result<Value> {
    require(
        evidence.plan_sha256 == digest(plan)?,
        "Evidence does not match the predeclared comparison plan.",
    )?;
    let mut reviewers: [Option<&QualityReview>; 2] = [None; 2];
    for pair in &evidence.pairs {
        for (index, assessment) in pair.quality.iter().take(2).enumerate() {
            require(
                reviewers[index].is_none_or(|previous| {
                    previous.reviewer_id == assessment.reviewer_id
                        && previous.review_method == assessment.review_method
                        && previous.reviewer_model == assessment.reviewer_model
                        && previous.reviewer_configuration_sha256
                            == assessment.reviewer_configuration_sha256
                }),
                "Keep the independent reviewer inventory consistent over the selected tasks.",
            )?;
            reviewers[index] = Some(assessment);
        }
    }
    let qualities = evidence
        .pairs
        .iter()
        .zip(&declaration.workloads)
        .zip(review_pins)
        .map(|((pair, workload), pins)| {
            quality_result(pair, workload, declaration, &evidence.plan_sha256, pins)
        })
        .collect::<crate::Result<Vec<_>>>()?;
    let pairs = evidence
        .pairs
        .iter()
        .zip(&declaration.workloads)
        .zip(&qualities)
        .map(|((pair, workload), quality)| pair_result(pair, workload, declaration, quality))
        .collect::<crate::Result<Vec<_>>>()?;
    // Three integer-usefulness pairs have a maximum total drop of 1, i.e.
    // mean <= 0.5. Never average away a failing assessment.
    let quality_drops: [Option<i16>; 2] =
        [0, 1].map(|index| qualities.iter().map(|quality| quality.drops[index]).sum());
    let mean_quality_passed = match quality_drops {
        [Some(first), Some(second)] if (first <= 1) == (second <= 1) => Some(first <= 1),
        _ => None,
    };
    let controls = serde_json::to_value(&evidence.controls).map_err(|error| error.to_string())?;
    let controls_pass = controls
        .as_object()
        .is_some_and(|fields| fields.values().all(|value| value == true));
    let no_go = !controls_pass
        || pairs.iter().any(|pair| pair["passed"] == false)
        || mean_quality_passed == Some(false);
    let passed = controls_pass
        && pairs.iter().all(|pair| pair["passed"] == true)
        && mean_quality_passed == Some(true);
    let direct_responsiveness_passed = if pairs
        .iter()
        .any(|pair| pair["directResponsivenessPassed"] == false)
    {
        Some(false)
    } else if pairs.iter().all(|pair| {
        pair["directResponsivenessRequired"] == true && pair["directResponsivenessPassed"] == true
    }) {
        Some(true)
    } else {
        None
    };
    let capacity_led_usability_passed = controls_pass
        && mean_quality_passed == Some(true)
        && direct_responsiveness_passed == Some(true)
        && pairs.iter().all(|pair| {
            pair["qualityPassed"] == true
                && pair["objectivePassed"] == true
                && pair["cacheMemoryPassed"] == true
                && pair["deepProcessMemoryPassed"] == true
                && pair["qualifiedLatencyPassed"] != false
        });
    let responsiveness_pending = pairs.iter().any(|pair| {
        pair["qualifiedLatencyPassed"].is_null()
            || (pair["directResponsivenessRequired"] == true
                && pair["directResponsivenessPassed"].is_null())
    });
    Ok(
        json!({"schemaVersion": 2, "planSha256": evidence.plan_sha256,
        "status": if no_go {"no-go"} else if passed {"packet-gates-met"} else {"pending"},
        "packetGatesMet": passed, "promotionApplied": false,
        "selectedDevice": declaration.identities.device_identity,
        "meanQualityPassed": mean_quality_passed, "assessmentQualityDrops": quality_drops,
        "worstAssessmentQualityDrop": quality_drops[0].zip(quality_drops[1]).map(|(first, second)| first.max(second)),
        "controlsPassed": controls_pass,
        "controls": controls, "pairs": pairs,
        "directResponsivenessPassed": direct_responsiveness_passed,
        "capacityLedUsabilityPassed": capacity_led_usability_passed,
        "responsivenessEvidencePending": responsiveness_pending,
        "limits": "Offline packet integrity and bounded technical thresholds only; does not authenticate reviewer or producer provenance, prove independent review, collect trials, qualify releases or change defaults. Three prompts have limited statistical confidence. Unknown/mismatched or endpoint-only power provides no comparative timing/energy verdict; capacity-led usability remains pending until eligible direct responsiveness evidence meets frozen absolute limits. Preserve explicit FP16 recovery and existing context/admission bounds."}),
    )
}

/// Freeze or review a practical three-prompt comparison, or project packed payload bytes.
///
/// This pure command never launches a model or enables a serving profile. The
/// declaration must precede capture; its digest binds all identities and prompts.
///
/// # Errors
/// Rejects malformed plans, mismatched identities or prompts, incomplete/tampered
/// answers and reviews not bound to those exact answer bytes. Valid losing
/// comparisons return `no-go` with their individual results retained.
pub fn run(request: Value) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(request).map_err(|error| error.to_string())?;
    match request {
        Request::Plan { declaration } => {
            let plan = policy(&declaration)?;
            Ok(json!({"planSha256": digest(&plan)?, "policy": plan,
                "captureRequired": true, "promotionApplied": false}))
        }
        Request::Review {
            declaration,
            evidence,
            review_pins,
        } => {
            let plan = policy(&declaration)?;
            review(&declaration, &evidence, &plan, &review_pins)
        }
        Request::BlindPacket { packet } => Ok(json!({
            "blindPacketSha256": packet_identity(&packet)?,
            "packet": packet,
        })),
        Request::ReviewIdentity { assessment } => Ok(json!({
            "decisionSha256": serialized_digest(&assessment)?,
            "assessment": assessment,
        })),
        Request::CapacityProjection { occupied_tokens } => capacity_projection(occupied_tokens),
    }
}

#[cfg(test)]
mod tests;
