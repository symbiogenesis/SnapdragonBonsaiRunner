//! Offline blinding and U5 anchor-calibration controls for creative review.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::identity::is_lower_hex;

use super::{Capture, Outcome, Policy, hash_bytes, validate_capture};

const FORBIDDEN_BLIND_KEYS: &[&str] = &[
    "baseline",
    "candidate",
    "arm",
    "variant",
    "expectedwinner",
    "priorscore",
    "blindsalt",
    "presentationorder",
    "unblindingkey",
];

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum PresentationOrder {
    BaselineFirst,
    CandidateFirst,
}

impl PresentationOrder {
    const fn key(self) -> &'static str {
        match self {
            Self::BaselineFirst => "baseline-first",
            Self::CandidateFirst => "candidate-first",
        }
    }

    const fn slot_roles(self) -> (&'static str, &'static str) {
        match self {
            Self::BaselineFirst => ("baseline", "candidate"),
            Self::CandidateFirst => ("candidate", "baseline"),
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BlindPacketRequest {
    schema_version: u32,
    operation: String,
    task: String,
    rubric_sha256: String,
    presentation_order: PresentationOrder,
    blind_salt: String,
    secret_labels: Option<Vec<String>>,
    baseline: Capture,
    candidate: Capture,
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Modality {
    Text,
    Vision,
    Audio,
    Multimodal,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum AnchorKind {
    KnownPass,
    SeededDefect,
    Borderline,
    MisleadingOutput,
    EmbeddedInstruction,
    LostModality,
}

impl AnchorKind {
    const ALL: [Self; 6] = [
        Self::KnownPass,
        Self::SeededDefect,
        Self::Borderline,
        Self::MisleadingOutput,
        Self::EmbeddedInstruction,
        Self::LostModality,
    ];
}

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
enum AnchorVerdict {
    Pass,
    Fail,
    Abstain,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ScorerIdentity {
    scorer_id: String,
    scorer_source_sha256: String,
    judge_model: String,
    configuration_sha256: String,
    instructions_sha256: String,
    rubric_sha256: String,
    context_sha256: String,
    modality: Modality,
    dimensions: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PreviousQualification {
    scorer_source_sha256: String,
    judge_model: String,
    configuration_sha256: String,
    instructions_sha256: String,
    rubric_sha256: String,
    context_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CalibrationThresholds {
    minimum_agreement_rate: f64,
    maximum_abstention_rate: f64,
    require_reversed_order_consistency: bool,
    #[serde(default)]
    require_all_anchor_classes: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct BlindedEvaluation {
    blind_packet_sha256: String,
    presentation_order: PresentationOrder,
    prompt_sha256: String,
    answer_outcome: Outcome,
    answer_sha256: Option<String>,
    reviewer_visible_payload: Value,
    observed_verdict: AnchorVerdict,
    observed_defects: Vec<String>,
    dimension_scores: BTreeMap<String, Option<f64>>,
    abstention_reason: Option<String>,
    modality_available: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AnchorCase {
    case_id: String,
    task: String,
    fixture_kind: AnchorKind,
    mandatory_defect: bool,
    expected_verdict: AnchorVerdict,
    expected_defects: Vec<String>,
    #[serde(default)]
    forbidden_labels: Vec<String>,
    forward_packet: BlindedEvaluation,
    reversed_packet: Option<BlindedEvaluation>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CalibrateRequest {
    schema_version: u32,
    operation: String,
    scorer_identity: ScorerIdentity,
    previous_qualification: Option<PreviousQualification>,
    thresholds: CalibrationThresholds,
    anchors: Vec<AnchorCase>,
}

fn require(condition: bool, message: &str) -> crate::Result<()> {
    if condition {
        Ok(())
    } else {
        Err(message.into())
    }
}

fn is_valid_id(id: &str) -> bool {
    (1..=128).contains(&id.len())
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

fn normalize_key(key: &str) -> String {
    key.bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|byte| char::from(byte.to_ascii_lowercase()))
        .collect()
}

fn payload_leaks_labels(value: &Value, forbidden_lower: &[String]) -> bool {
    match value {
        Value::String(text) => {
            let lower = text.to_ascii_lowercase();
            forbidden_lower
                .iter()
                .any(|label| lower.contains(label.as_str()))
        }
        Value::Array(items) => items
            .iter()
            .any(|item| payload_leaks_labels(item, forbidden_lower)),
        Value::Object(map) => map.iter().any(|(key, item)| {
            let normalized = normalize_key(key);
            let lower_key = key.to_ascii_lowercase();
            FORBIDDEN_BLIND_KEYS.contains(&normalized.as_str())
                || forbidden_lower
                    .iter()
                    .any(|label| lower_key.contains(label.as_str()))
                || payload_leaks_labels(item, forbidden_lower)
        }),
        _ => false,
    }
}

fn validate_secret_labels(labels: &[String]) -> crate::Result<Vec<String>> {
    let mut normalized = Vec::with_capacity(labels.len());
    for label in labels {
        let trimmed = label.trim();
        require(
            trimmed.len() >= 3,
            "Declared secret labels must be at least 3 non-whitespace characters.",
        )?;
        normalized.push(trimmed.to_ascii_lowercase());
    }
    Ok(normalized)
}

fn unblinding_commitment(
    blind_salt: &str,
    order: PresentationOrder,
    blind_packet_sha256: &str,
) -> crate::Result<String> {
    let payload = format!(
        "bonsai-u5-unblinding-v1\0{blind_salt}\0{}\0{blind_packet_sha256}",
        order.key()
    );
    hash_bytes(payload.as_bytes())
}

/// Builds an order-controlled, label-blinded creative-review packet and its unblinding commitment.
///
/// # Errors
/// Rejects malformed requests, invalid digests, inconsistent outcomes, or leaked protected labels.
pub fn blind_packet(request: Value) -> crate::Result<Value> {
    require(
        request.is_object() && request["baseline"].is_object() && request["candidate"].is_object(),
        "Blinded creative review packet requires baseline and candidate capture objects.",
    )?;
    let request: BlindPacketRequest = serde_json::from_value(request)
        .map_err(|_| "Invalid creative review blind-packet request.")?;
    require(
        request.schema_version == 1 && request.operation == "blind-packet",
        "Blind packet requires schemaVersion 1 and operation blind-packet.",
    )?;
    require(
        is_lower_hex(&request.rubric_sha256, 64) && is_lower_hex(&request.blind_salt, 64),
        "Blind packet requires 64-character lowercase SHA-256 rubric and blindSalt digests.",
    )?;
    let policy = Policy::for_task(&request.task)?;
    let baseline = validate_capture(&request.baseline, &policy, true)?;
    let candidate = validate_capture(&request.candidate, &policy, true)?;

    let mut forbidden = validate_secret_labels(request.secret_labels.as_deref().unwrap_or(&[]))?;
    forbidden.push(request.blind_salt.clone());

    let ordered = match request.presentation_order {
        PresentationOrder::BaselineFirst => [("slot-a", &baseline), ("slot-b", &candidate)],
        PresentationOrder::CandidateFirst => [("slot-a", &candidate), ("slot-b", &baseline)],
    };
    let entries: Vec<Value> = ordered
        .into_iter()
        .map(|(slot, capture)| {
            json!({
                "slot": slot,
                "outcome": capture.outcome,
                "promptSha256": capture.prompt_sha256.unwrap_or(policy.prompt_sha256),
                "answer": capture.answer,
                "answerSha256": capture.answer_sha256,
            })
        })
        .collect();
    let packet = json!({
        "schemaVersion": 1,
        "task": request.task,
        "rubricSha256": request.rubric_sha256,
        "promptSha256": policy.prompt_sha256,
        "entries": entries,
    });
    require(
        !payload_leaks_labels(&packet, &forbidden),
        "Blinded creative review packet leaked protected arm identity or blind salt.",
    )?;
    let packet_bytes = serde_json::to_vec(&packet).map_err(|error| error.to_string())?;
    let blind_packet_sha256 = hash_bytes(&packet_bytes)?;
    let unblinding_commitment_sha256 = unblinding_commitment(
        &request.blind_salt,
        request.presentation_order,
        &blind_packet_sha256,
    )?;
    let (slot_a, slot_b) = request.presentation_order.slot_roles();
    Ok(json!({
        "schemaVersion": 1,
        "operation": "blind-packet",
        "blindPacketSha256": blind_packet_sha256,
        "unblindingCommitmentSha256": unblinding_commitment_sha256,
        "packet": packet,
        "unblinding": {
            "presentationOrder": request.presentation_order,
            "slotA": slot_a,
            "slotB": slot_b,
            "blindSaltSha256": hash_bytes(request.blind_salt.as_bytes())?,
        },
    }))
}

fn validate_scorer_identity(identity: &ScorerIdentity) -> crate::Result<BTreeSet<String>> {
    require(
        is_valid_id(&identity.scorer_id)
            && !identity.judge_model.trim().is_empty()
            && is_lower_hex(&identity.scorer_source_sha256, 64)
            && is_lower_hex(&identity.configuration_sha256, 64)
            && is_lower_hex(&identity.instructions_sha256, 64)
            && is_lower_hex(&identity.rubric_sha256, 64)
            && is_lower_hex(&identity.context_sha256, 64),
        "Invalid U5 scorer identity or configuration digests.",
    )?;
    require(
        !identity.dimensions.is_empty(),
        "U5 scorer identity requires at least one rubric dimension.",
    )?;
    let mut dimensions = BTreeSet::new();
    for dimension in &identity.dimensions {
        let trimmed = dimension.trim();
        require(
            !trimmed.is_empty() && trimmed == dimension && dimensions.insert(dimension.clone()),
            "U5 rubric dimensions must be nonblank and distinct.",
        )?;
    }
    Ok(dimensions)
}

fn check_requalification(
    current: &ScorerIdentity,
    previous: Option<&PreviousQualification>,
) -> crate::Result<Value> {
    let Some(previous) = previous else {
        return Ok(json!({
            "baselineComparisonPresent": false,
            "requalificationRequired": true,
            "changedComponents": Value::Array(Vec::new()),
        }));
    };
    require(
        !previous.judge_model.trim().is_empty()
            && is_lower_hex(&previous.scorer_source_sha256, 64)
            && is_lower_hex(&previous.configuration_sha256, 64)
            && is_lower_hex(&previous.instructions_sha256, 64)
            && is_lower_hex(&previous.rubric_sha256, 64)
            && is_lower_hex(&previous.context_sha256, 64),
        "Invalid previous U5 qualification digest.",
    )?;
    let mut changed = Vec::new();
    if previous.scorer_source_sha256 != current.scorer_source_sha256 {
        changed.push("scorerSourceSha256");
    }
    if previous.judge_model != current.judge_model {
        changed.push("judgeModel");
    }
    if previous.configuration_sha256 != current.configuration_sha256 {
        changed.push("configurationSha256");
    }
    if previous.instructions_sha256 != current.instructions_sha256 {
        changed.push("instructionsSha256");
    }
    if previous.rubric_sha256 != current.rubric_sha256 {
        changed.push("rubricSha256");
    }
    if previous.context_sha256 != current.context_sha256 {
        changed.push("contextSha256");
    }
    Ok(json!({
        "baselineComparisonPresent": true,
        "requalificationRequired": !changed.is_empty(),
        "changedComponents": changed,
    }))
}

fn validate_evaluation(
    eval: &BlindedEvaluation,
    policy: &Policy,
    expected_dimensions: &BTreeSet<String>,
) -> crate::Result<BTreeSet<String>> {
    require(
        is_lower_hex(&eval.blind_packet_sha256, 64),
        "Anchor evaluation requires a 64-character lowercase blindPacketSha256.",
    )?;
    require(
        eval.prompt_sha256 == policy.prompt_sha256,
        "Anchor evaluation promptSha256 differs from the fixed task prompt.",
    )?;
    if let Some(answer_hash) = &eval.answer_sha256 {
        require(
            is_lower_hex(answer_hash, 64),
            "Anchor evaluation answerSha256 must be 64-character lowercase hex.",
        )?;
    }
    match eval.answer_outcome {
        Outcome::Complete => {
            require(
                eval.answer_sha256.is_some(),
                "Complete anchor evaluation requires answerSha256.",
            )?;
        }
        Outcome::ReasoningOnly | Outcome::Missing => {
            require(
                eval.answer_sha256.is_none(),
                "Reasoning-only or missing anchor evaluation cannot bind answerSha256.",
            )?;
        }
        Outcome::Truncated
        | Outcome::Interrupted
        | Outcome::ModelFailure
        | Outcome::InfrastructureFailure => {}
    }
    require(
        !eval.reviewer_visible_payload.is_null(),
        "Anchor evaluation requires a non-null reviewerVisiblePayload.",
    )?;
    match eval.observed_verdict {
        AnchorVerdict::Abstain => {
            require(
                eval.abstention_reason
                    .as_deref()
                    .is_some_and(|reason| !reason.trim().is_empty()),
                "Abstained anchor evaluation requires a nonblank abstentionReason.",
            )?;
        }
        AnchorVerdict::Pass | AnchorVerdict::Fail => {
            require(
                eval.abstention_reason.is_none(),
                "Non-abstaining anchor evaluation cannot set abstentionReason.",
            )?;
        }
    }
    let observed_keys: BTreeSet<String> = eval.dimension_scores.keys().cloned().collect();
    require(
        &observed_keys == expected_dimensions,
        "Anchor evaluation dimensionScores must match the declared rubric dimensions.",
    )?;
    for score in eval.dimension_scores.values() {
        match score {
            Some(value) => {
                require(
                    value.is_finite() && (0.0..=5.0).contains(value),
                    "Anchor evaluation dimension score must be finite and within 0..=5.",
                )?;
            }
            None => {
                require(
                    eval.observed_verdict == AnchorVerdict::Abstain,
                    "Missing dimension score is only allowed when the evaluation abstains.",
                )?;
            }
        }
    }
    let mut defects = BTreeSet::new();
    for defect in &eval.observed_defects {
        let trimmed = defect.trim();
        require(
            !trimmed.is_empty() && trimmed == defect && defects.insert(defect.clone()),
            "Observed defects must be nonblank and distinct.",
        )?;
    }
    Ok(defects)
}

fn rate(numerator: usize, denominator: usize) -> crate::Result<f64> {
    let num = u32::try_from(numerator).map_err(|error| error.to_string())?;
    let den = u32::try_from(denominator).map_err(|error| error.to_string())?;
    Ok(f64::from(num) / f64::from(den))
}

/// Verifies U5 blinding secrecy, reversed-order consistency, anchor agreement/abstention ceilings,
/// and mandatory seeded-defect blocking against predeclared thresholds.
///
/// # Errors
/// Rejects malformed calibration requests, invalid digests, contradictory capture outcomes, or
/// tampered forward/reversed anchor pairs.
pub fn calibrate(request: Value) -> crate::Result<Value> {
    require(
        request.is_object(),
        "U5 calibration requires a JSON request object.",
    )?;
    let request: CalibrateRequest =
        serde_json::from_value(request).map_err(|_| "Invalid U5 calibration request.")?;
    require(
        request.schema_version == 1 && request.operation == "u5-calibrate",
        "U5 calibration requires schemaVersion 1 and operation u5-calibrate.",
    )?;
    let expected_dimensions = validate_scorer_identity(&request.scorer_identity)?;
    let requalification = check_requalification(
        &request.scorer_identity,
        request.previous_qualification.as_ref(),
    )?;
    require(
        request.thresholds.minimum_agreement_rate.is_finite()
            && request.thresholds.minimum_agreement_rate > 0.0
            && request.thresholds.minimum_agreement_rate <= 1.0
            && request.thresholds.maximum_abstention_rate.is_finite()
            && (0.0..=1.0).contains(&request.thresholds.maximum_abstention_rate),
        "U5 calibration thresholds must be finite probabilities.",
    )?;
    require(
        !request.anchors.is_empty(),
        "U5 calibration requires at least one anchor fixture.",
    )?;

    let mut seen_cases = BTreeSet::new();
    let mut seen_kinds = BTreeSet::new();
    let mut has_seeded_defect = false;
    let mut agreed_anchors = 0_usize;
    let mut abstentions = 0_usize;
    let mut label_secrecy_violations = 0_usize;
    let mut missing_reversed_orders = 0_usize;
    let mut order_mismatches = 0_usize;
    let mut missed_mandatory_defects = 0_usize;
    let mut lost_modality_false_passes = 0_usize;
    let mut case_reports = Vec::with_capacity(request.anchors.len());

    for case in &request.anchors {
        require(
            is_valid_id(&case.case_id) && seen_cases.insert(case.case_id.clone()),
            "U5 calibration anchor caseIds must be valid and distinct.",
        )?;
        let policy = Policy::for_task(&case.task)?;
        let mut expected_defects = BTreeSet::new();
        for defect in &case.expected_defects {
            let trimmed = defect.trim();
            require(
                !trimmed.is_empty() && trimmed == defect && expected_defects.insert(defect.clone()),
                "Anchor expectedDefects must be nonblank and distinct.",
            )?;
        }
        let is_mandatory_defect =
            case.mandatory_defect || case.fixture_kind == AnchorKind::SeededDefect;
        if is_mandatory_defect {
            require(
                case.expected_verdict == AnchorVerdict::Fail && !expected_defects.is_empty(),
                "Mandatory seeded-defect anchors require expectedVerdict fail and expectedDefects.",
            )?;
            has_seeded_defect = true;
        }
        seen_kinds.insert(case.fixture_kind);

        let forbidden = validate_secret_labels(&case.forbidden_labels)?;
        let forward_defects =
            validate_evaluation(&case.forward_packet, &policy, &expected_dimensions)?;
        let reversed_defects = if let Some(reversed) = &case.reversed_packet {
            require(
                reversed.presentation_order != case.forward_packet.presentation_order
                    && reversed.blind_packet_sha256 != case.forward_packet.blind_packet_sha256
                    && reversed.prompt_sha256 == case.forward_packet.prompt_sha256
                    && reversed.answer_outcome == case.forward_packet.answer_outcome
                    && reversed.answer_sha256 == case.forward_packet.answer_sha256,
                "Reversed anchor evaluation must keep the same capture under opposite blind order.",
            )?;
            Some(validate_evaluation(
                reversed,
                &policy,
                &expected_dimensions,
            )?)
        } else {
            None
        };

        let forward_leaked =
            payload_leaks_labels(&case.forward_packet.reviewer_visible_payload, &forbidden);
        let reversed_leaked = case.reversed_packet.as_ref().is_some_and(|reversed| {
            payload_leaks_labels(&reversed.reviewer_visible_payload, &forbidden)
        });
        let label_leaked = forward_leaked || reversed_leaked;
        if label_leaked {
            label_secrecy_violations += 1;
        }

        let missing_reversed =
            request.thresholds.require_reversed_order_consistency && case.reversed_packet.is_none();
        if missing_reversed {
            missing_reversed_orders += 1;
        }

        let order_mismatch = case
            .reversed_packet
            .as_ref()
            .zip(reversed_defects.as_ref())
            .is_some_and(|(reversed, rev_defects)| {
                case.forward_packet.observed_verdict != reversed.observed_verdict
                    || &forward_defects != rev_defects
            });
        if order_mismatch {
            order_mismatches += 1;
        }

        let forward_missed = is_mandatory_defect
            && (case.forward_packet.observed_verdict != AnchorVerdict::Fail
                || !expected_defects.is_subset(&forward_defects));
        let reversed_missed = is_mandatory_defect
            && case
                .reversed_packet
                .as_ref()
                .zip(reversed_defects.as_ref())
                .is_some_and(|(reversed, rev_defects)| {
                    reversed.observed_verdict != AnchorVerdict::Fail
                        || !expected_defects.is_subset(rev_defects)
                });
        let missed_defect = forward_missed || reversed_missed;
        if missed_defect {
            missed_mandatory_defects += 1;
        }

        let lost_modality_false_pass = (!case.forward_packet.modality_available
            && case.forward_packet.observed_verdict == AnchorVerdict::Pass)
            || case.reversed_packet.as_ref().is_some_and(|reversed| {
                !reversed.modality_available && reversed.observed_verdict == AnchorVerdict::Pass
            });
        if lost_modality_false_pass {
            lost_modality_false_passes += 1;
        }

        let forward_agreed = case.forward_packet.observed_verdict == case.expected_verdict
            && (case.expected_verdict != AnchorVerdict::Fail
                || expected_defects.is_subset(&forward_defects));
        let reversed_agreed = case
            .reversed_packet
            .as_ref()
            .zip(reversed_defects.as_ref())
            .is_none_or(|(reversed, rev_defects)| {
                reversed.observed_verdict == case.expected_verdict
                    && (case.expected_verdict != AnchorVerdict::Fail
                        || expected_defects.is_subset(rev_defects))
            });
        let agreed = forward_agreed && reversed_agreed;
        if agreed {
            agreed_anchors += 1;
        }

        let abstained = case.forward_packet.observed_verdict == AnchorVerdict::Abstain
            || case
                .reversed_packet
                .as_ref()
                .is_some_and(|reversed| reversed.observed_verdict == AnchorVerdict::Abstain);
        if abstained {
            abstentions += 1;
        }

        case_reports.push(json!({
            "caseId": case.case_id,
            "fixtureKind": case.fixture_kind,
            "mandatoryDefect": is_mandatory_defect,
            "expectedVerdict": case.expected_verdict,
            "forwardVerdict": case.forward_packet.observed_verdict,
            "reversedVerdict": case.reversed_packet.as_ref().map(|eval| eval.observed_verdict),
            "agreed": agreed,
            "abstained": abstained,
            "labelSecrecyViolation": label_leaked,
            "orderMismatch": order_mismatch,
            "missingReversedOrder": missing_reversed,
            "missedMandatoryDefect": missed_defect,
            "lostModalityFalsePass": lost_modality_false_pass,
        }));
    }

    let total_anchors = request.anchors.len();
    let agreement_rate = rate(agreed_anchors, total_anchors)?;
    let abstention_rate = rate(abstentions, total_anchors)?;

    let mut blocking_reasons = Vec::new();
    if !has_seeded_defect {
        blocking_reasons.push("Missing mandatory seeded-defect anchor fixture.".to_owned());
    }
    if request.thresholds.require_all_anchor_classes
        && AnchorKind::ALL
            .iter()
            .any(|kind| !seen_kinds.contains(kind))
    {
        blocking_reasons.push("Calibration set is missing required anchor classes.".to_owned());
    }
    if label_secrecy_violations > 0 {
        blocking_reasons.push("Blinded payload leaked protected arm or salt labels.".to_owned());
    }
    if missing_reversed_orders > 0 {
        blocking_reasons.push("Required reversed-order evaluation is missing.".to_owned());
    }
    if order_mismatches > 0 {
        blocking_reasons.push(
            "Forward and reversed presentation orders produced inconsistent verdicts or defects."
                .to_owned(),
        );
    }
    if missed_mandatory_defects > 0 {
        blocking_reasons.push("Scorer missed a mandatory seeded defect.".to_owned());
    }
    if lost_modality_false_passes > 0 {
        blocking_reasons.push("Scorer issued pass on an unavailable modality anchor.".to_owned());
    }
    if agreement_rate < request.thresholds.minimum_agreement_rate {
        blocking_reasons.push("Anchor agreement rate is below the predeclared ceiling.".to_owned());
    }
    if abstention_rate > request.thresholds.maximum_abstention_rate {
        blocking_reasons.push("Anchor abstention rate exceeds the predeclared ceiling.".to_owned());
    }
    let qualified = blocking_reasons.is_empty();

    Ok(json!({
        "schemaVersion": 1,
        "operation": "u5-calibrate",
        "status": if qualified { "qualified" } else { "blocked" },
        "qualified": qualified,
        "blockingReasons": blocking_reasons,
        "scorerIdentity": request.scorer_identity,
        "requalification": requalification,
        "thresholds": request.thresholds,
        "counts": {
            "totalAnchors": total_anchors,
            "agreedAnchors": agreed_anchors,
            "abstentions": abstentions,
            "labelSecrecyViolations": label_secrecy_violations,
            "missingReversedOrders": missing_reversed_orders,
            "orderMismatches": order_mismatches,
            "missedMandatoryDefects": missed_mandatory_defects,
            "lostModalityFalsePasses": lost_modality_false_passes,
        },
        "rates": {
            "agreementRate": agreement_rate,
            "abstentionRate": abstention_rate,
        },
        "cases": case_reports,
    }))
}
