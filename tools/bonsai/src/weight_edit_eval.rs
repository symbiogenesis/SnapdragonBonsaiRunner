//! Native W2/W3/W5/W8 three-arm weight-edit evaluator (`plan` and `score`).
//!
//! Enforces the frozen W1 quality, resource, power and counterbalanced-pair gates
//! without raw local paths in emitted JSON receipts.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::Result;
use crate::identity::{Hasher, is_lower_hex};

const SCHEMA_VERSION: u32 = 1;
const DEFAULT_AGGREGATE_DEADLINE_SECONDS: u64 = 300;
const CEILING_AGGREGATE_DEADLINE_SECONDS: u64 = 900;
const CAPACITY_SAVINGS_MIN_BYTES: i128 = 128 * 1024 * 1024;
const LATENCY_PATH_MAX_RATIO: f64 = 0.90;
const CAPACITY_PATH_MAX_RATIO: f64 = 1.05;
const CATEGORY_MAX_LATENCY_RATIO: f64 = 1.05;
const MAX_PAIRED_LOSS_CAP: i32 = 1;
const RUBRIC_FLOOR: u8 = 3;
const RUBRIC_CEILING: u8 = 4;
const MAX_CATEGORY_MEAN_PAIRED_LOSS: f64 = 0.25;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    Plan(Box<PlanRequest>),
    Score(Box<ScoreRequest>),
}

/// Supported three-arm comparison families.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ComparisonFamily {
    /// W2/W5 weight-edit comparison (`original-dense`, `edited-dense`, `edited-sparse`).
    W2WeightEdit,
    /// W8 omitted-FFN comparison (`original`, `omitted`, `compensated`).
    W8OmittedFfn,
}

/// Supported control-arm identities across W2/W5 and W8 comparisons.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "kebab-case")]
pub enum ArmKind {
    /// Unmodified approved dense adapter.
    OriginalDense,
    /// Frozen edited candidate evaluated with the dense A reduction.
    EditedDense,
    /// The same frozen edited candidate evaluated with the sparse A reduction.
    EditedSparse,
    /// W8 original unomitted FFN baseline.
    Original,
    /// W8 FFN branch with selected groups omitted.
    Omitted,
    /// W8 omitted-FFN branch with fitted residual-compensation adapter.
    Compensated,
}

impl ArmKind {
    const fn family(self) -> ComparisonFamily {
        match self {
            Self::OriginalDense | Self::EditedDense | Self::EditedSparse => {
                ComparisonFamily::W2WeightEdit
            }
            Self::Original | Self::Omitted | Self::Compensated => ComparisonFamily::W8OmittedFfn,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::OriginalDense => "original-dense",
            Self::EditedDense => "edited-dense",
            Self::EditedSparse => "edited-sparse",
            Self::Original => "original",
            Self::Omitted => "omitted",
            Self::Compensated => "compensated",
        }
    }
}

/// Ordering schedule mode for comparison arms.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum OrderingMode {
    /// Fixed deterministic arm sequence (e.g., `["AB"]` or `["ABC"]`).
    Fixed,
    /// Counterbalanced arm sequences (e.g., `["AB", "BA"]` or `["ABC", "CBA"]`).
    Counterbalanced,
}

/// Pinned model/adapter/runtime SHA-256 digests for plan admission.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PinnedArtifacts {
    /// Lowercase SHA-256 of the base GGUF model.
    pub base_sha256: String,
    /// Lowercase SHA-256 of the parent/approved adapter or baseline artifact.
    pub parent_sha256: String,
    /// Lowercase SHA-256 of the frozen candidate artifact.
    pub candidate_sha256: String,
    /// Optional lowercase SHA-256 of the runtime lock or executable bundle.
    #[serde(default)]
    pub runtime_sha256: Option<String>,
}

/// Pairwise-disjoint prompt/group SHA-256 splits (`fit`, `development`, `heldout`).
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PromptSplits {
    /// Prompt/group digests reserved for fitting.
    pub fit: Vec<String>,
    /// Prompt/group digests reserved for development selection.
    pub development: Vec<String>,
    /// Prompt/group digests sealed for untouched held-out assessment.
    pub heldout: Vec<String>,
}

/// Predeclared W3 per-site numerical error and cosine similarity thresholds.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NumericalTolerances {
    /// Maximum allowed per-site correction vector max-abs error.
    #[serde(default)]
    pub max_correction_abs_error: Option<f64>,
    /// Maximum allowed final logit max-abs error.
    #[serde(default)]
    pub max_logit_abs_error: Option<f64>,
    /// Minimum allowed correction vector cosine similarity.
    #[serde(default)]
    pub min_correction_cosine: Option<f64>,
    /// Minimum allowed logit vector cosine similarity.
    #[serde(default)]
    pub min_logit_cosine: Option<f64>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PlanRequest {
    schema_version: u32,
    #[serde(default)]
    comparison_family: Option<ComparisonFamily>,
    pins: PinnedArtifacts,
    arms: Vec<ArmKind>,
    ordering_mode: OrderingMode,
    pair_orderings: Vec<String>,
    #[serde(default)]
    aggregate_deadline_seconds: Option<u64>,
    #[serde(default)]
    deadline_reason: Option<String>,
    splits: PromptSplits,
    #[serde(default)]
    graph_identities: BTreeMap<String, String>,
    #[serde(default)]
    numerical_tolerances: Option<NumericalTolerances>,
}

/// AC/battery power status observed at an arm or aggregate boundary.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum AcStatus {
    /// AC mains power confirmed connected.
    Connected,
    /// Running on battery power.
    Disconnected,
    /// Power state unavailable or unrecorded.
    Unknown,
}

impl AcStatus {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Connected => "connected",
            Self::Disconnected => "disconnected",
            Self::Unknown => "unknown",
        }
    }
}

/// Single power observation snapshot before or after an execution boundary.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PowerSnapshot {
    /// AC mains status (`connected`, `disconnected`, or `unknown`).
    pub ac_status: AcStatus,
    /// Optional Windows battery-saver flag.
    #[serde(default)]
    pub battery_saver: Option<bool>,
    /// Optional battery charge percentage (`0..=100`).
    #[serde(default)]
    pub charge_percent: Option<u8>,
}

/// Aggregate before/after power observations for the entire evaluation trial.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AggregatePower {
    /// Snapshot taken immediately before the trial.
    pub before: PowerSnapshot,
    /// Snapshot taken immediately after the trial.
    pub after: PowerSnapshot,
}

/// W3 per-site correction and logit numerical parity observations for one arm.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct NumericalCheck {
    /// Observed max-abs error on correction vectors.
    #[serde(default)]
    pub max_correction_abs_error: Option<f64>,
    /// Predeclared max-abs tolerance for correction vectors.
    #[serde(default)]
    pub max_correction_abs_tolerance: Option<f64>,
    /// Observed max-abs error on logits.
    #[serde(default)]
    pub max_logit_abs_error: Option<f64>,
    /// Predeclared max-abs tolerance for logits.
    #[serde(default)]
    pub max_logit_abs_tolerance: Option<f64>,
    /// Observed minimum cosine similarity on correction vectors.
    #[serde(default)]
    pub min_correction_cosine: Option<f64>,
    /// Predeclared minimum cosine similarity floor for correction vectors.
    #[serde(default)]
    pub min_correction_cosine_floor: Option<f64>,
    /// Observed minimum cosine similarity on logits.
    #[serde(default)]
    pub min_logit_cosine: Option<f64>,
    /// Predeclared minimum cosine similarity floor for logits.
    #[serde(default)]
    pub min_logit_cosine_floor: Option<f64>,
    /// Optional explicit boolean numerical pass flag.
    #[serde(default)]
    pub passed: Option<bool>,
}

/// Resource, power, numerical and rollback observations for a single control arm.
#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ArmObservation {
    arm: ArmKind,
    #[serde(default)]
    graph_identity: Option<String>,
    power_before: PowerSnapshot,
    power_after: PowerSnapshot,
    #[serde(default)]
    cold_startup_ms: Option<f64>,
    #[serde(default)]
    warm_request_ms: Option<f64>,
    #[serde(default)]
    peak_private_bytes: Option<u64>,
    #[serde(default)]
    working_set_bytes: Option<u64>,
    #[serde(default)]
    factor_payload_bytes: Option<u64>,
    #[serde(default)]
    gguf_bytes: Option<u64>,
    #[serde(default)]
    rollback_state_parity: Option<bool>,
    #[serde(default)]
    numerical_check: Option<NumericalCheck>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RubricRating {
    dimension: String,
    baseline_score: u8,
    candidate_score: u8,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PairedObservation {
    pair_id: String,
    ordering: String,
    category: String,
    group_id: String,
    baseline_arm: ArmKind,
    candidate_arm: ArmKind,
    #[serde(default)]
    baseline_power_before: Option<PowerSnapshot>,
    #[serde(default)]
    baseline_power_after: Option<PowerSnapshot>,
    #[serde(default)]
    candidate_power_before: Option<PowerSnapshot>,
    #[serde(default)]
    candidate_power_after: Option<PowerSnapshot>,
    #[serde(default)]
    baseline_latency_ms: Option<f64>,
    #[serde(default)]
    candidate_latency_ms: Option<f64>,
    #[serde(default)]
    baseline_peak_private_bytes: Option<u64>,
    #[serde(default)]
    candidate_peak_private_bytes: Option<u64>,
    #[serde(default)]
    baseline_working_set_bytes: Option<u64>,
    #[serde(default)]
    candidate_working_set_bytes: Option<u64>,
    baseline_complete: bool,
    candidate_complete: bool,
    #[serde(default)]
    mandatory_checks_passed: Option<bool>,
    #[serde(default)]
    objective_baseline_passed: Option<bool>,
    #[serde(default)]
    objective_candidate_passed: Option<bool>,
    #[serde(default)]
    rubric_ratings: Vec<RubricRating>,
    #[serde(default)]
    rollback_parity: Option<bool>,
    #[serde(default)]
    numerical_tolerance_passed: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ScoreRequest {
    schema_version: u32,
    #[serde(default)]
    plan_sha256: Option<String>,
    #[serde(default)]
    comparison_family: Option<ComparisonFamily>,
    #[serde(default)]
    infrastructure_valid: Option<bool>,
    aggregate_power: AggregatePower,
    arms: Vec<ArmObservation>,
    pairs: Vec<PairedObservation>,
    #[serde(default)]
    numerical_tolerances: Option<NumericalTolerances>,
}

/// Final W1/W2 evaluation verdict.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum Decision {
    /// Passed eligibility, quality, matched power and the `>= 10%` latency path.
    AdvanceLatency,
    /// Passed eligibility, quality, matched power and the `>= 128 MiB` capacity path.
    AdvanceCapacity,
    /// Eligible and power-valid (or quality-stopped), but failed quality or material-benefit gates.
    NoGo,
    /// Quality and eligibility passed, but power status was unknown or changed across boundaries.
    PendingPower,
    /// Missing measurements, failed rollback parity, numerical failure, or invalid infrastructure.
    Ineligible,
}

fn hash_domain_bytes(domain: &[u8], bytes: &[u8]) -> Result<String> {
    let mut hasher = Hasher::new()?;
    hasher.update(domain)?;
    hasher.update(bytes)?;
    hasher.finalize_hex()
}

fn require_sha256(value: &str, label: &str) -> Result<()> {
    if is_lower_hex(value, 64) {
        Ok(())
    } else {
        Err(format!(
            "{label} must be a 64-character lowercase SHA-256 hex digest."
        ))
    }
}

fn require_nonempty_token(value: &str, label: &str) -> Result<()> {
    if value.trim().is_empty() || value.len() > 256 || value.chars().any(char::is_control) {
        return Err(format!("{label} must be a concise non-empty string."));
    }
    Ok(())
}

fn validate_split_list(digests: &[String], label: &str) -> Result<BTreeSet<String>> {
    if digests.is_empty() {
        return Err(format!(
            "Prompt split '{label}' must contain at least one digest."
        ));
    }
    let mut unique = BTreeSet::new();
    for digest in digests {
        require_sha256(digest, label)?;
        if !unique.insert(digest.clone()) {
            return Err(format!(
                "Prompt split '{label}' contains duplicate digest {digest}."
            ));
        }
    }
    Ok(unique)
}

fn split_digest(digests: &BTreeSet<String>, domain: &[u8]) -> Result<String> {
    let joined = digests
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join("\n");
    hash_domain_bytes(domain, joined.as_bytes())
}

fn validate_arms(
    arms: &[ArmKind],
    explicit_family: Option<ComparisonFamily>,
) -> Result<ComparisonFamily> {
    if arms.len() != 3 {
        return Err("Three-arm plan requires exactly 3 distinct control arms.".into());
    }
    let mut seen = BTreeSet::new();
    for arm in arms {
        if !seen.insert(*arm) {
            return Err(format!(
                "Duplicate control arm '{}' in schedule.",
                arm.as_str()
            ));
        }
    }
    let inferred = arms[0].family();
    if arms.iter().any(|arm| arm.family() != inferred) {
        return Err("All three arms must belong to the same comparison family.".into());
    }
    if let Some(expected) = explicit_family
        && expected != inferred
    {
        return Err("Arm schedule does not match declared comparisonFamily.".into());
    }
    Ok(inferred)
}

fn is_valid_ordering_token(token: &str) -> bool {
    match token.as_bytes() {
        [a, b] => (*a == b'A' && *b == b'B') || (*a == b'B' && *b == b'A'),
        [a, b, c] => {
            let mut sorted = [*a, *b, *c];
            sorted.sort_unstable();
            sorted == [b'A', b'B', b'C']
        }
        _ => false,
    }
}

fn validate_pair_orderings(mode: OrderingMode, orderings: &[String]) -> Result<()> {
    if orderings.is_empty() {
        return Err("pairOrderings must contain at least one ordering token.".into());
    }
    for token in orderings {
        if !is_valid_ordering_token(token) {
            return Err(format!(
                "Invalid ordering token '{token}'; expected AB/BA or a permutation of ABC."
            ));
        }
    }
    let first_len = orderings[0].len();
    if orderings.iter().any(|token| token.len() != first_len) {
        return Err("pairOrderings cannot mix 2-arm and 3-arm ordering tokens.".into());
    }
    match mode {
        OrderingMode::Fixed => {
            if orderings.iter().any(|token| token != &orderings[0]) {
                return Err("Fixed ordering mode requires identical pairOrderings entries.".into());
            }
        }
        OrderingMode::Counterbalanced => {
            if first_len == 2 {
                let ab = orderings.iter().filter(|t| *t == "AB").count();
                let ba = orderings.iter().filter(|t| *t == "BA").count();
                if ab == 0 || ab != ba || ab + ba != orderings.len() {
                    return Err(
                        "Counterbalanced 2-arm schedule requires equal counts of AB and BA.".into(),
                    );
                }
            } else {
                let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
                for token in orderings {
                    *counts.entry(token.as_str()).or_insert(0) += 1;
                }
                if counts.len() < 2 {
                    return Err(
                        "Counterbalanced 3-arm schedule requires at least two opposing orderings (e.g. ABC and CBA).".into(),
                    );
                }
                let expected = counts.values().next().copied().unwrap_or(0);
                if counts.values().any(|&c| c != expected) {
                    return Err(
                        "Counterbalanced 3-arm schedule requires equal counts of each declared ordering.".into(),
                    );
                }
            }
        }
    }
    Ok(())
}

fn validate_tolerances(tolerances: &NumericalTolerances) -> Result<()> {
    for (val, label) in [
        (tolerances.max_correction_abs_error, "maxCorrectionAbsError"),
        (tolerances.max_logit_abs_error, "maxLogitAbsError"),
    ] {
        if let Some(v) = val
            && (!v.is_finite() || v < 0.0)
        {
            return Err(format!("{label} must be finite and non-negative."));
        }
    }
    for (val, label) in [
        (tolerances.min_correction_cosine, "minCorrectionCosine"),
        (tolerances.min_logit_cosine, "minLogitCosine"),
    ] {
        if let Some(v) = val
            && (!v.is_finite() || !(-1.0..=1.0).contains(&v))
        {
            return Err(format!("{label} must be finite and in [-1.0, 1.0]."));
        }
    }
    Ok(())
}

fn run_plan(request: PlanRequest) -> Result<Value> {
    if request.schema_version != SCHEMA_VERSION {
        return Err("weight-edit-eval plan requires schemaVersion 1.".into());
    }
    require_sha256(&request.pins.base_sha256, "pins.baseSha256")?;
    require_sha256(&request.pins.parent_sha256, "pins.parentSha256")?;
    require_sha256(&request.pins.candidate_sha256, "pins.candidateSha256")?;
    if let Some(runtime) = &request.pins.runtime_sha256 {
        require_sha256(runtime, "pins.runtimeSha256")?;
    }
    let family = validate_arms(&request.arms, request.comparison_family)?;
    validate_pair_orderings(request.ordering_mode, &request.pair_orderings)?;

    if !request.graph_identities.is_empty() {
        let mut distinct_ids = BTreeSet::new();
        for arm in &request.arms {
            let id = request
                .graph_identities
                .get(arm.as_str())
                .ok_or_else(|| format!("Missing graphIdentities entry for '{}'.", arm.as_str()))?;
            require_nonempty_token(id, "graphIdentities value")?;
            if !distinct_ids.insert(id.as_str()) {
                return Err(format!("Duplicate graph identity '{id}' across arms."));
            }
        }
    }

    let deadline = request
        .aggregate_deadline_seconds
        .unwrap_or(DEFAULT_AGGREGATE_DEADLINE_SECONDS);
    if deadline == 0 || deadline > CEILING_AGGREGATE_DEADLINE_SECONDS {
        return Err(format!(
            "aggregateDeadlineSeconds must be in 1..={CEILING_AGGREGATE_DEADLINE_SECONDS}."
        ));
    }
    if deadline > DEFAULT_AGGREGATE_DEADLINE_SECONDS {
        let reason = request
            .deadline_reason
            .as_deref()
            .ok_or("deadlineReason is required when aggregateDeadlineSeconds exceeds 300.")?;
        require_nonempty_token(reason, "deadlineReason")?;
    } else if let Some(reason) = &request.deadline_reason {
        require_nonempty_token(reason, "deadlineReason")?;
    }

    if let Some(tolerances) = &request.numerical_tolerances {
        validate_tolerances(tolerances)?;
    }

    let fit = validate_split_list(&request.splits.fit, "fit")?;
    let dev = validate_split_list(&request.splits.development, "development")?;
    let heldout = validate_split_list(&request.splits.heldout, "heldout")?;

    for (left_name, left, right_name, right) in [
        ("fit", &fit, "development", &dev),
        ("fit", &fit, "heldout", &heldout),
        ("development", &dev, "heldout", &heldout),
    ] {
        if let Some(overlap) = left.intersection(right).next() {
            return Err(format!(
                "Prompt splits '{left_name}' and '{right_name}' overlap on digest {overlap}."
            ));
        }
    }

    let fit_sha256 = split_digest(&fit, b"bonsai-weight-edit-split-fit-v1\0")?;
    let development_sha256 = split_digest(&dev, b"bonsai-weight-edit-split-dev-v1\0")?;
    let heldout_sha256 = split_digest(&heldout, b"bonsai-weight-edit-split-heldout-v1\0")?;

    let canonical_body = serde_json::to_vec(&json!({
        "schemaVersion": SCHEMA_VERSION,
        "comparisonFamily": family,
        "pins": request.pins,
        "arms": request.arms,
        "orderingMode": request.ordering_mode,
        "pairOrderings": request.pair_orderings,
        "aggregateDeadlineSeconds": deadline,
        "deadlineReason": request.deadline_reason,
        "fitSha256": fit_sha256,
        "developmentSha256": development_sha256,
        "heldoutSha256": heldout_sha256,
        "graphIdentities": request.graph_identities,
        "numericalTolerances": request.numerical_tolerances,
    }))
    .map_err(|err| err.to_string())?;
    let plan_sha256 = hash_domain_bytes(b"bonsai-weight-edit-eval-plan-v1\0", &canonical_body)?;

    let comparison_pairs = match family {
        ComparisonFamily::W2WeightEdit => json!([
            {"id": "weight-effect", "baseline": "original-dense", "candidate": "edited-dense"},
            {"id": "execution-effect", "baseline": "edited-dense", "candidate": "edited-sparse"},
            {"id": "end-to-end", "baseline": "original-dense", "candidate": "edited-sparse"}
        ]),
        ComparisonFamily::W8OmittedFfn => json!([
            {"id": "omission-loss", "baseline": "original", "candidate": "omitted"},
            {"id": "compensation-recovery", "baseline": "omitted", "candidate": "compensated"},
            {"id": "end-to-end", "baseline": "original", "candidate": "compensated"}
        ]),
    };

    Ok(json!({
        "schemaVersion": SCHEMA_VERSION,
        "kind": "bonsai-weight-edit-eval-plan",
        "planSha256": plan_sha256,
        "comparisonFamily": family,
        "pins": request.pins,
        "arms": request.arms,
        "orderingMode": request.ordering_mode,
        "pairOrderings": request.pair_orderings,
        "aggregateDeadlineSeconds": deadline,
        "defaultDeadlineSeconds": DEFAULT_AGGREGATE_DEADLINE_SECONDS,
        "ceilingDeadlineSeconds": CEILING_AGGREGATE_DEADLINE_SECONDS,
        "deadlineReason": request.deadline_reason,
        "splits": {
            "fitCount": fit.len(),
            "developmentCount": dev.len(),
            "heldoutCount": heldout.len(),
            "fitSha256": fit_sha256,
            "developmentSha256": development_sha256,
            "heldoutSha256": heldout_sha256,
            "pairwiseDisjoint": true,
        },
        "graphIdentities": request.graph_identities,
        "numericalTolerances": request.numerical_tolerances,
        "commandPlan": {
            "comparisonPairs": comparison_pairs,
            "coldStartupSeparate": true,
            "powerRequirement": "matched-ac-before-after-and-across-arms",
            "frozenThresholds": {
                "latencyPathMinReduction": 0.10,
                "latencyPathMaxPrivateByteIncrease": 0,
                "capacityPathMinPrivateByteSavings": CAPACITY_SAVINGS_MIN_BYTES,
                "capacityPathMaxLatencyIncrease": 0.05,
                "categoryMaxLatencyRegression": 0.05,
                "rubricFloor": RUBRIC_FLOOR,
                "maxPairedLoss": MAX_PAIRED_LOSS_CAP,
                "categoryMeanPairedLossCap": MAX_CATEGORY_MEAN_PAIRED_LOSS,
            },
            "pathFree": true,
        }
    }))
}

fn validate_power_snapshot(snapshot: &PowerSnapshot, label: &str) -> Result<()> {
    if let Some(pct) = snapshot.charge_percent
        && pct > 100
    {
        return Err(format!("{label}.chargePercent must be in 0..=100."));
    }
    Ok(())
}

fn validate_score_request(request: &ScoreRequest) -> Result<ComparisonFamily> {
    if request.schema_version != SCHEMA_VERSION {
        return Err("weight-edit-eval score requires schemaVersion 1.".into());
    }
    if let Some(plan) = &request.plan_sha256 {
        require_sha256(plan, "planSha256")?;
    }
    if request.pairs.is_empty() {
        return Err("Score requires at least one paired observation.".into());
    }
    validate_power_snapshot(&request.aggregate_power.before, "aggregatePower.before")?;
    validate_power_snapshot(&request.aggregate_power.after, "aggregatePower.after")?;
    if let Some(tolerances) = &request.numerical_tolerances {
        validate_tolerances(tolerances)?;
    }

    let mut seen_arms = BTreeSet::new();
    for arm in &request.arms {
        if !seen_arms.insert(arm.arm) {
            return Err(format!(
                "Duplicate arm observation for '{}'.",
                arm.arm.as_str()
            ));
        }
        validate_power_snapshot(&arm.power_before, "arm.powerBefore")?;
        validate_power_snapshot(&arm.power_after, "arm.powerAfter")?;
        if let Some(id) = &arm.graph_identity {
            require_nonempty_token(id, "arm.graphIdentity")?;
        }
        for (val, label) in [
            (arm.cold_startup_ms, "arm.coldStartupMs"),
            (arm.warm_request_ms, "arm.warmRequestMs"),
        ] {
            if let Some(ms) = val
                && (!ms.is_finite() || ms < 0.0)
            {
                return Err(format!("{label} must be finite and non-negative."));
            }
        }
        if let Some(check) = &arm.numerical_check {
            validate_numerical_check_fields(check)?;
        }
    }

    let inferred_family = request
        .comparison_family
        .or_else(|| request.arms.first().map(|a| a.arm.family()))
        .unwrap_or(request.pairs[0].baseline_arm.family());

    for arm in &request.arms {
        if arm.arm.family() != inferred_family {
            return Err("Arm observations mix incompatible comparison families.".into());
        }
    }

    let mut seen_pairs = BTreeSet::new();
    for pair in &request.pairs {
        require_nonempty_token(&pair.pair_id, "pair.pairId")?;
        if !seen_pairs.insert(pair.pair_id.as_str()) {
            return Err(format!("Duplicate pairId '{}'.", pair.pair_id));
        }
        if !is_valid_ordering_token(&pair.ordering) {
            return Err(format!("Invalid pair ordering '{}'.", pair.ordering));
        }
        require_nonempty_token(&pair.category, "pair.category")?;
        require_nonempty_token(&pair.group_id, "pair.groupId")?;
        if pair.baseline_arm == pair.candidate_arm {
            return Err(format!("Pair '{}' compares identical arms.", pair.pair_id));
        }
        if pair.baseline_arm.family() != inferred_family
            || pair.candidate_arm.family() != inferred_family
        {
            return Err(format!(
                "Pair '{}' arms do not match comparison family.",
                pair.pair_id
            ));
        }
        for (snap, label) in [
            (pair.baseline_power_before, "pair.baselinePowerBefore"),
            (pair.baseline_power_after, "pair.baselinePowerAfter"),
            (pair.candidate_power_before, "pair.candidatePowerBefore"),
            (pair.candidate_power_after, "pair.candidatePowerAfter"),
        ] {
            if let Some(s) = snap {
                validate_power_snapshot(&s, label)?;
            }
        }
        for (val, label) in [
            (pair.baseline_latency_ms, "pair.baselineLatencyMs"),
            (pair.candidate_latency_ms, "pair.candidateLatencyMs"),
        ] {
            if let Some(ms) = val
                && (!ms.is_finite() || ms <= 0.0)
            {
                return Err(format!("{label} must be finite and positive."));
            }
        }
        for rating in &pair.rubric_ratings {
            require_nonempty_token(&rating.dimension, "rubric.dimension")?;
            if rating.baseline_score > RUBRIC_CEILING || rating.candidate_score > RUBRIC_CEILING {
                return Err("Rubric scores must be in 0..=4.".into());
            }
        }
    }

    Ok(inferred_family)
}

fn validate_numerical_check_fields(check: &NumericalCheck) -> Result<()> {
    for (val, label) in [
        (check.max_correction_abs_error, "maxCorrectionAbsError"),
        (
            check.max_correction_abs_tolerance,
            "maxCorrectionAbsTolerance",
        ),
        (check.max_logit_abs_error, "maxLogitAbsError"),
        (check.max_logit_abs_tolerance, "maxLogitAbsTolerance"),
    ] {
        if let Some(v) = val
            && (!v.is_finite() || v < 0.0)
        {
            return Err(format!("{label} must be finite and non-negative."));
        }
    }
    for (val, label) in [
        (check.min_correction_cosine, "minCorrectionCosine"),
        (
            check.min_correction_cosine_floor,
            "minCorrectionCosineFloor",
        ),
        (check.min_logit_cosine, "minLogitCosine"),
        (check.min_logit_cosine_floor, "minLogitCosineFloor"),
    ] {
        if let Some(v) = val
            && (!v.is_finite() || !(-1.0..=1.0).contains(&v))
        {
            return Err(format!("{label} must be finite and in [-1.0, 1.0]."));
        }
    }
    Ok(())
}

fn check_arm_numerical(
    arm: &ArmObservation,
    global_tol: Option<NumericalTolerances>,
    reasons: &mut Vec<String>,
) {
    let Some(check) = arm.numerical_check else {
        return;
    };
    let name = arm.arm.as_str();
    if check.passed == Some(false) {
        reasons.push(format!("Arm '{name}' failed W3 numerical check."));
    }
    let corr_tol = check
        .max_correction_abs_tolerance
        .or_else(|| global_tol.and_then(|t| t.max_correction_abs_error));
    if let (Some(err), Some(tol)) = (check.max_correction_abs_error, corr_tol)
        && err > tol
    {
        reasons.push(format!(
            "Arm '{name}' correction max-abs error {err:.6e} exceeds tolerance {tol:.6e}."
        ));
    }
    let logit_tol = check
        .max_logit_abs_tolerance
        .or_else(|| global_tol.and_then(|t| t.max_logit_abs_error));
    if let (Some(err), Some(tol)) = (check.max_logit_abs_error, logit_tol)
        && err > tol
    {
        reasons.push(format!(
            "Arm '{name}' logit max-abs error {err:.6e} exceeds tolerance {tol:.6e}."
        ));
    }
    let corr_floor = check
        .min_correction_cosine_floor
        .or_else(|| global_tol.and_then(|t| t.min_correction_cosine));
    if let (Some(cos), Some(floor)) = (check.min_correction_cosine, corr_floor)
        && cos < floor
    {
        reasons.push(format!(
            "Arm '{name}' correction cosine {cos:.6} is below floor {floor:.6}."
        ));
    }
    let logit_floor = check
        .min_logit_cosine_floor
        .or_else(|| global_tol.and_then(|t| t.min_logit_cosine));
    if let (Some(cos), Some(floor)) = (check.min_logit_cosine, logit_floor)
        && cos < floor
    {
        reasons.push(format!(
            "Arm '{name}' logit cosine {cos:.6} is below floor {floor:.6}."
        ));
    }
}

fn check_eligibility(
    request: &ScoreRequest,
    family: ComparisonFamily,
    arm_map: &BTreeMap<ArmKind, &ArmObservation>,
    reasons: &mut Vec<String>,
) {
    if request.infrastructure_valid == Some(false) {
        reasons.push("Declared infrastructure is invalid.".into());
    }
    let expected_arms: [ArmKind; 3] = match family {
        ComparisonFamily::W2WeightEdit => [
            ArmKind::OriginalDense,
            ArmKind::EditedDense,
            ArmKind::EditedSparse,
        ],
        ComparisonFamily::W8OmittedFfn => {
            [ArmKind::Original, ArmKind::Omitted, ArmKind::Compensated]
        }
    };
    for expected in expected_arms {
        if !arm_map.contains_key(&expected) {
            reasons.push(format!(
                "Missing required arm '{}' for three-arm evaluation.",
                expected.as_str()
            ));
        }
    }
    for arm in &request.arms {
        match arm.rollback_state_parity {
            Some(true) => {}
            Some(false) => reasons.push(format!(
                "Arm '{}' failed complete-state rollback parity.",
                arm.arm.as_str()
            )),
            None => reasons.push(format!(
                "Arm '{}' is missing complete-state rollback parity observation.",
                arm.arm.as_str()
            )),
        }
        check_arm_numerical(arm, request.numerical_tolerances, reasons);
    }
    for pair in &request.pairs {
        if !pair.baseline_complete {
            reasons.push(format!(
                "Pair '{}' has an incomplete baseline answer.",
                pair.pair_id
            ));
        }
        if pair.rollback_parity == Some(false) {
            reasons.push(format!(
                "Pair '{}' failed complete-state rollback parity.",
                pair.pair_id
            ));
        }
        if pair.numerical_tolerance_passed == Some(false) {
            reasons.push(format!(
                "Pair '{}' failed numerical tolerance verification.",
                pair.pair_id
            ));
        }
        if pair.baseline_latency_ms.is_none() || pair.candidate_latency_ms.is_none() {
            reasons.push(format!(
                "Pair '{}' is missing required useful-answer latency observation.",
                pair.pair_id
            ));
        }
        let base_priv = pair.baseline_peak_private_bytes.or_else(|| {
            arm_map
                .get(&pair.baseline_arm)
                .and_then(|a| a.peak_private_bytes)
        });
        let cand_priv = pair.candidate_peak_private_bytes.or_else(|| {
            arm_map
                .get(&pair.candidate_arm)
                .and_then(|a| a.peak_private_bytes)
        });
        if base_priv.is_none() || cand_priv.is_none() {
            reasons.push(format!(
                "Pair '{}' is missing required sampled peak private-byte observation.",
                pair.pair_id
            ));
        }
    }
}

fn check_power(request: &ScoreRequest, reasons: &mut Vec<String>) -> (bool, Option<AcStatus>) {
    let mut snapshots: Vec<(&str, PowerSnapshot)> = Vec::new();
    snapshots.push(("aggregate.before", request.aggregate_power.before));
    snapshots.push(("aggregate.after", request.aggregate_power.after));

    for arm in &request.arms {
        snapshots.push((arm.arm.as_str(), arm.power_before));
        snapshots.push((arm.arm.as_str(), arm.power_after));
        if arm.power_before.ac_status != arm.power_after.ac_status {
            reasons.push(format!(
                "Arm '{}' AC status changed from {} to {}.",
                arm.arm.as_str(),
                arm.power_before.ac_status.as_str(),
                arm.power_after.ac_status.as_str()
            ));
        }
        if let (Some(b), Some(a)) = (
            arm.power_before.battery_saver,
            arm.power_after.battery_saver,
        ) && b != a
        {
            reasons.push(format!(
                "Arm '{}' battery-saver state changed during execution.",
                arm.arm.as_str()
            ));
        }
    }

    if request.aggregate_power.before.ac_status != request.aggregate_power.after.ac_status {
        reasons.push(format!(
            "Aggregate AC status changed from {} to {}.",
            request.aggregate_power.before.ac_status.as_str(),
            request.aggregate_power.after.ac_status.as_str()
        ));
    }
    if let (Some(b), Some(a)) = (
        request.aggregate_power.before.battery_saver,
        request.aggregate_power.after.battery_saver,
    ) && b != a
    {
        reasons.push("Aggregate battery-saver state changed during trial.".into());
    }

    for pair in &request.pairs {
        for (label, snap) in [
            ("pair.baselineBefore", pair.baseline_power_before),
            ("pair.baselineAfter", pair.baseline_power_after),
            ("pair.candidateBefore", pair.candidate_power_before),
            ("pair.candidateAfter", pair.candidate_power_after),
        ] {
            if let Some(s) = snap {
                snapshots.push((label, s));
            }
        }
        if let (Some(b), Some(a)) = (pair.baseline_power_before, pair.baseline_power_after)
            && b.ac_status != a.ac_status
        {
            reasons.push(format!(
                "Pair '{}' baseline AC status changed across boundary.",
                pair.pair_id
            ));
        }
        if let (Some(b), Some(a)) = (pair.candidate_power_before, pair.candidate_power_after)
            && b.ac_status != a.ac_status
        {
            reasons.push(format!(
                "Pair '{}' candidate AC status changed across boundary.",
                pair.pair_id
            ));
        }
    }

    let mut observed_status: Option<AcStatus> = None;
    let mut observed_saver: Option<bool> = None;
    for (label, snap) in &snapshots {
        if snap.ac_status == AcStatus::Unknown {
            reasons.push(format!(
                "Unknown AC power status recorded at '{label}'; speed verdicts rejected."
            ));
            return (false, Some(AcStatus::Unknown));
        }
        match observed_status {
            None => observed_status = Some(snap.ac_status),
            Some(prev) if prev != snap.ac_status => {
                reasons.push(format!(
                    "Mismatched AC power status across arms/boundaries ({} vs {}).",
                    prev.as_str(),
                    snap.ac_status.as_str()
                ));
            }
            Some(_) => {}
        }
        if let Some(saver) = snap.battery_saver {
            match observed_saver {
                None => observed_saver = Some(saver),
                Some(prev) if prev != saver => {
                    reasons.push("Mismatched battery-saver state across arms/boundaries.".into());
                }
                Some(_) => {}
            }
        }
    }

    (reasons.is_empty(), observed_status)
}

#[expect(
    clippy::as_conversions,
    reason = "Signed byte savings up to system RAM fit safely within f64 for median reporting."
)]
const fn i128_to_f64(value: i128) -> f64 {
    value as f64
}

fn median_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some(0.5 * (sorted[mid - 1] + sorted[mid]))
    } else {
        Some(sorted[mid])
    }
}

fn median_i128(values: &[i128]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some(0.5 * (i128_to_f64(sorted[mid - 1]) + i128_to_f64(sorted[mid])))
    } else {
        Some(i128_to_f64(sorted[mid]))
    }
}

fn count_as_f64(count: usize) -> Result<f64> {
    u32::try_from(count)
        .map(f64::from)
        .map_err(|_| "Sample count exceeds u32 bounds.".into())
}

struct QualityReport {
    passed: bool,
    reasons: Vec<String>,
    objective_regressions: usize,
    incomplete_candidates: usize,
    min_candidate_rating: Option<u8>,
    max_paired_loss: Option<i32>,
    category_dimension_mean_loss: BTreeMap<String, f64>,
}

fn evaluate_quality(request: &ScoreRequest) -> Result<QualityReport> {
    let mut reasons = Vec::new();
    let mut objective_regressions = 0_usize;
    let mut incomplete_candidates = 0_usize;
    let mut min_candidate_rating: Option<u8> = None;
    let mut max_paired_loss: Option<i32> = None;

    // Map (category, dimension) -> groupId -> Vec<paired_loss>
    let mut grouped_losses: BTreeMap<(&str, &str), BTreeMap<&str, Vec<i32>>> = BTreeMap::new();

    for pair in &request.pairs {
        if !pair.candidate_complete {
            incomplete_candidates += 1;
            reasons.push(format!(
                "Pair '{}' candidate answer was incomplete/truncated/interrupted.",
                pair.pair_id
            ));
        }
        if pair.mandatory_checks_passed == Some(false) {
            reasons.push(format!(
                "Pair '{}' failed mandatory objective checks.",
                pair.pair_id
            ));
        }
        if pair.objective_baseline_passed == Some(true)
            && pair.objective_candidate_passed == Some(false)
        {
            objective_regressions += 1;
            reasons.push(format!(
                "Pair '{}' regressed on an objective check passed by baseline.",
                pair.pair_id
            ));
        }
        for rating in &pair.rubric_ratings {
            min_candidate_rating = Some(match min_candidate_rating {
                Some(prev) => prev.min(rating.candidate_score),
                None => rating.candidate_score,
            });
            if rating.candidate_score < RUBRIC_FLOOR {
                reasons.push(format!(
                    "Pair '{}' dimension '{}' candidate rating {} is below 3/4 floor.",
                    pair.pair_id, rating.dimension, rating.candidate_score
                ));
            }
            let loss = i32::from(rating.baseline_score) - i32::from(rating.candidate_score);
            max_paired_loss = Some(match max_paired_loss {
                Some(prev) => prev.max(loss),
                None => loss,
            });
            if loss > MAX_PAIRED_LOSS_CAP {
                reasons.push(format!(
                    "Pair '{}' dimension '{}' paired loss {} exceeds 1-point cap.",
                    pair.pair_id, rating.dimension, loss
                ));
            }
            grouped_losses
                .entry((pair.category.as_str(), rating.dimension.as_str()))
                .or_default()
                .entry(pair.group_id.as_str())
                .or_default()
                .push(loss);
        }
    }

    let mut category_dimension_mean_loss = BTreeMap::new();
    for ((category, dimension), groups) in grouped_losses {
        let mut group_means = Vec::with_capacity(groups.len());
        for losses in groups.values() {
            let sum: i32 = losses.iter().sum();
            let count = count_as_f64(losses.len())?;
            group_means.push(f64::from(sum) / count);
        }
        let group_count = count_as_f64(group_means.len())?;
        let mean_loss: f64 = group_means.iter().sum::<f64>() / group_count;
        let key = format!("{category}:{dimension}");
        if mean_loss > MAX_CATEGORY_MEAN_PAIRED_LOSS + 1e-12 {
            reasons.push(format!(
                "Category/dimension '{key}' mean paired loss {mean_loss:.4} exceeds {MAX_CATEGORY_MEAN_PAIRED_LOSS:.2}."
            ));
        }
        category_dimension_mean_loss.insert(key, mean_loss);
    }

    Ok(QualityReport {
        passed: reasons.is_empty(),
        reasons,
        objective_regressions,
        incomplete_candidates,
        min_candidate_rating,
        max_paired_loss,
        category_dimension_mean_loss,
    })
}

struct PairedMetrics<'a> {
    latency_ratios: Vec<f64>,
    private_byte_savings: Vec<i128>,
    by_ordering: BTreeMap<&'a str, (Vec<f64>, Vec<i128>, Vec<Value>)>,
    by_category_ratios: BTreeMap<&'a str, Vec<f64>>,
    pair_details: Vec<Value>,
}

fn collect_metrics<'a>(
    request: &'a ScoreRequest,
    arm_map: &BTreeMap<ArmKind, &ArmObservation>,
) -> PairedMetrics<'a> {
    let mut latency_ratios = Vec::new();
    let mut private_byte_savings = Vec::new();
    let mut by_ordering: BTreeMap<&'a str, (Vec<f64>, Vec<i128>, Vec<Value>)> = BTreeMap::new();
    let mut by_category_ratios: BTreeMap<&'a str, Vec<f64>> = BTreeMap::new();
    let mut pair_details = Vec::with_capacity(request.pairs.len());

    for pair in &request.pairs {
        let ratio = match (pair.baseline_latency_ms, pair.candidate_latency_ms) {
            (Some(base), Some(cand)) if base > 0.0 => Some(cand / base),
            _ => None,
        };
        let base_priv = pair.baseline_peak_private_bytes.or_else(|| {
            arm_map
                .get(&pair.baseline_arm)
                .and_then(|a| a.peak_private_bytes)
        });
        let cand_priv = pair.candidate_peak_private_bytes.or_else(|| {
            arm_map
                .get(&pair.candidate_arm)
                .and_then(|a| a.peak_private_bytes)
        });
        let savings = match (base_priv, cand_priv) {
            (Some(b), Some(c)) => Some(i128::from(b) - i128::from(c)),
            _ => None,
        };

        let detail = json!({
            "pairId": pair.pair_id,
            "ordering": pair.ordering,
            "category": pair.category,
            "groupId": pair.group_id,
            "baselineArm": pair.baseline_arm,
            "candidateArm": pair.candidate_arm,
            "baselineLatencyMs": pair.baseline_latency_ms,
            "candidateLatencyMs": pair.candidate_latency_ms,
            "latencyRatio": ratio,
            "baselinePeakPrivateBytes": base_priv,
            "candidatePeakPrivateBytes": cand_priv,
            "privateByteSavings": savings.and_then(|s| i64::try_from(s).ok()),
            "baselineWorkingSetBytes": pair.baseline_working_set_bytes,
            "candidateWorkingSetBytes": pair.candidate_working_set_bytes,
        });
        pair_details.push(detail.clone());

        let ord_entry = by_ordering
            .entry(pair.ordering.as_str())
            .or_insert_with(|| (Vec::new(), Vec::new(), Vec::new()));
        if let Some(r) = ratio {
            latency_ratios.push(r);
            ord_entry.0.push(r);
            by_category_ratios
                .entry(pair.category.as_str())
                .or_default()
                .push(r);
        }
        if let Some(s) = savings {
            private_byte_savings.push(s);
            ord_entry.1.push(s);
        }
        ord_entry.2.push(detail);
    }

    PairedMetrics {
        latency_ratios,
        private_byte_savings,
        by_ordering,
        by_category_ratios,
        pair_details,
    }
}

fn run_score(request: ScoreRequest) -> Result<Value> {
    let family = validate_score_request(&request)?;
    let arm_map: BTreeMap<ArmKind, &ArmObservation> =
        request.arms.iter().map(|arm| (arm.arm, arm)).collect();

    let mut eligibility_reasons = Vec::new();
    check_eligibility(&request, family, &arm_map, &mut eligibility_reasons);
    let eligible = eligibility_reasons.is_empty();

    let quality = evaluate_quality(&request)?;

    let mut power_reasons = Vec::new();
    let (power_matched, observed_ac) = check_power(&request, &mut power_reasons);

    let metrics = collect_metrics(&request, &arm_map);
    let median_latency_ratio = median_f64(&metrics.latency_ratios);
    let median_private_byte_savings = median_i128(&metrics.private_byte_savings);

    let mut ordering_summaries = BTreeMap::new();
    for (&ordering, (ratios, savings, items)) in &metrics.by_ordering {
        ordering_summaries.insert(
            ordering,
            json!({
                "pairCount": items.len(),
                "medianLatencyRatio": median_f64(ratios),
                "medianPrivateByteSavings": median_i128(savings),
                "pairs": items,
            }),
        );
    }

    let mut category_summaries = BTreeMap::new();
    let mut category_cap_passed = true;
    let mut benefit_reasons = Vec::new();
    for (&category, ratios) in &metrics.by_category_ratios {
        let med = median_f64(ratios);
        let within_cap = med.is_some_and(|r| r <= CATEGORY_MAX_LATENCY_RATIO);
        if !within_cap {
            category_cap_passed = false;
            benefit_reasons.push(format!(
                "Category '{category}' median latency ratio exceeds 1.05 cap."
            ));
        }
        category_summaries.insert(
            category,
            json!({
                "pairCount": ratios.len(),
                "medianLatencyRatio": med,
                "withinLatencyRegressionCap": within_cap,
            }),
        );
    }

    let latency_path_raw = eligible
        && category_cap_passed
        && median_latency_ratio.is_some_and(|r| r <= LATENCY_PATH_MAX_RATIO)
        && median_private_byte_savings.is_some_and(|s| s >= 0.0);
    let capacity_path_raw = eligible
        && category_cap_passed
        && median_private_byte_savings
            .is_some_and(|s| s >= i128_to_f64(CAPACITY_SAVINGS_MIN_BYTES))
        && median_latency_ratio.is_some_and(|r| r <= CAPACITY_PATH_MAX_RATIO);

    let mut latency_order_reversal = false;
    let mut capacity_order_reversal = false;
    if metrics.by_ordering.len() >= 2 {
        for (ordering, (ratios, savings, _)) in &metrics.by_ordering {
            if latency_path_raw && median_f64(ratios).is_some_and(|r| r > 1.0) {
                latency_order_reversal = true;
                benefit_reasons.push(format!(
                    "Ordering '{ordering}' reverses latency improvement (median ratio > 1.0)."
                ));
            }
            if capacity_path_raw && median_i128(savings).is_some_and(|s| s < 0.0) {
                capacity_order_reversal = true;
                benefit_reasons.push(format!(
                    "Ordering '{ordering}' reverses private-byte savings (median savings < 0)."
                ));
            }
        }
    }

    let latency_path_passed = latency_path_raw && !latency_order_reversal;
    let capacity_path_passed = capacity_path_raw && !capacity_order_reversal;

    let decision = if !eligible {
        Decision::Ineligible
    } else if !quality.passed {
        Decision::NoGo
    } else if !power_matched {
        Decision::PendingPower
    } else if latency_path_passed {
        Decision::AdvanceLatency
    } else if capacity_path_passed {
        Decision::AdvanceCapacity
    } else {
        if !latency_path_raw && !capacity_path_raw {
            benefit_reasons.push(
                "Neither Latency path (>=10% speedup, <=0 private-byte increase) nor Capacity path (>=128 MiB savings, <=5% latency increase) was satisfied.".into(),
            );
        }
        Decision::NoGo
    };

    let arm_summaries: Vec<Value> = request
        .arms
        .iter()
        .map(|arm| {
            json!({
                "arm": arm.arm,
                "graphIdentity": arm.graph_identity,
                "coldStartupMs": arm.cold_startup_ms,
                "warmRequestMs": arm.warm_request_ms,
                "peakPrivateBytes": arm.peak_private_bytes,
                "workingSetBytes": arm.working_set_bytes,
                "factorPayloadBytes": arm.factor_payload_bytes,
                "ggufBytes": arm.gguf_bytes,
                "rollbackStateParity": arm.rollback_state_parity,
                "powerBefore": arm.power_before,
                "powerAfter": arm.power_after,
            })
        })
        .collect();

    Ok(json!({
        "schemaVersion": SCHEMA_VERSION,
        "kind": "bonsai-weight-edit-eval-verdict",
        "decision": decision,
        "comparisonFamily": family,
        "planSha256": request.plan_sha256,
        "eligible": eligible,
        "eligibilityReasons": eligibility_reasons,
        "power": {
            "matched": power_matched,
            "acStatus": observed_ac,
            "aggregateBefore": request.aggregate_power.before,
            "aggregateAfter": request.aggregate_power.after,
            "reasons": power_reasons,
        },
        "quality": {
            "passed": quality.passed,
            "objectiveRegressions": quality.objective_regressions,
            "incompleteCandidates": quality.incomplete_candidates,
            "minCandidateRating": quality.min_candidate_rating,
            "maxPairedLoss": quality.max_paired_loss,
            "categoryDimensionMeanPairedLoss": quality.category_dimension_mean_loss,
            "reasons": quality.reasons,
        },
        "benefit": {
            "medianLatencyRatio": median_latency_ratio,
            "medianPrivateByteSavings": median_private_byte_savings,
            "categoryLatencyCapPassed": category_cap_passed,
            "latencyPathPassed": latency_path_passed,
            "capacityPathPassed": capacity_path_passed,
            "byOrdering": ordering_summaries,
            "byCategory": category_summaries,
            "reasons": benefit_reasons,
        },
        "arms": arm_summaries,
        "pairs": metrics.pair_details,
        "pathFree": true,
    }))
}

/// Plans or scores a bounded three-arm W2/W3/W5/W8 weight-edit comparison.
///
/// # Errors
/// Rejects malformed requests, non-SHA256 digests, overlapping prompt splits,
/// invalid deadline bounds, out-of-range rubric scores, and nonfinite metrics.
pub fn run(request: Value) -> Result<Value> {
    let parsed: Request = serde_json::from_value(request).map_err(|err| err.to_string())?;
    match parsed {
        Request::Plan(plan) => run_plan(*plan),
        Request::Score(score) => run_score(*score),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_fill(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn base_plan_request() -> Value {
        json!({
            "operation": "plan",
            "schemaVersion": 1,
            "pins": {
                "baseSha256": hex_fill('a'),
                "parentSha256": hex_fill('b'),
                "candidateSha256": hex_fill('c'),
                "runtimeSha256": hex_fill('d'),
            },
            "arms": ["original-dense", "edited-dense", "edited-sparse"],
            "orderingMode": "counterbalanced",
            "pairOrderings": ["AB", "BA"],
            "aggregateDeadlineSeconds": 300,
            "splits": {
                "fit": [hex_fill('1'), hex_fill('2')],
                "development": [hex_fill('3'), hex_fill('4')],
                "heldout": [hex_fill('5'), hex_fill('6')],
            },
            "graphIdentities": {
                "original-dense": "graph-orig-dense",
                "edited-dense": "graph-edit-dense",
                "edited-sparse": "graph-edit-sparse",
            }
        })
    }

    fn ac_snap(ac: &str) -> Value {
        json!({
            "acStatus": ac,
            "batterySaver": false,
            "chargePercent": 100
        })
    }

    fn base_arms(ac: &str) -> Value {
        json!([
            {
                "arm": "original-dense",
                "graphIdentity": "graph-orig-dense",
                "powerBefore": ac_snap(ac),
                "powerAfter": ac_snap(ac),
                "coldStartupMs": 1200.0,
                "warmRequestMs": 450.0,
                "peakPrivateBytes": 2_000_000_000_u64,
                "workingSetBytes": 1_800_000_000_u64,
                "factorPayloadBytes": 9_682_464_u64,
                "ggufBytes": 9_682_464_u64,
                "rollbackStateParity": true,
            },
            {
                "arm": "edited-dense",
                "graphIdentity": "graph-edit-dense",
                "powerBefore": ac_snap(ac),
                "powerAfter": ac_snap(ac),
                "coldStartupMs": 1190.0,
                "warmRequestMs": 445.0,
                "peakPrivateBytes": 2_000_000_000_u64,
                "workingSetBytes": 1_800_000_000_u64,
                "factorPayloadBytes": 9_682_464_u64,
                "ggufBytes": 9_682_464_u64,
                "rollbackStateParity": true,
                "numericalCheck": {
                    "maxCorrectionAbsError": 1e-5,
                    "maxCorrectionAbsTolerance": 1e-3,
                    "maxLogitAbsError": 2e-5,
                    "maxLogitAbsTolerance": 1e-3,
                    "minCorrectionCosine": 0.9999,
                    "minCorrectionCosineFloor": 0.999,
                    "minLogitCosine": 0.9999,
                    "minLogitCosineFloor": 0.999,
                    "passed": true
                }
            },
            {
                "arm": "edited-sparse",
                "graphIdentity": "graph-edit-sparse",
                "powerBefore": ac_snap(ac),
                "powerAfter": ac_snap(ac),
                "coldStartupMs": 1000.0,
                "warmRequestMs": 380.0,
                "peakPrivateBytes": 1_900_000_000_u64,
                "workingSetBytes": 1_750_000_000_u64,
                "factorPayloadBytes": 4_000_000_u64,
                "ggufBytes": 9_682_464_u64,
                "rollbackStateParity": true,
                "numericalCheck": {
                    "maxCorrectionAbsError": 2e-5,
                    "maxCorrectionAbsTolerance": 1e-3,
                    "maxLogitAbsError": 3e-5,
                    "maxLogitAbsTolerance": 1e-3,
                    "minCorrectionCosine": 0.9998,
                    "minCorrectionCosineFloor": 0.999,
                    "minLogitCosine": 0.9998,
                    "minLogitCosineFloor": 0.999,
                    "passed": true
                }
            }
        ])
    }

    fn pair(
        id: &str,
        ordering: &str,
        category: &str,
        group: &str,
        base_ms: f64,
        cand_ms: f64,
        base_bytes: u64,
        cand_bytes: u64,
        base_score: u8,
        cand_score: u8,
    ) -> Value {
        json!({
            "pairId": id,
            "ordering": ordering,
            "category": category,
            "groupId": group,
            "baselineArm": "original-dense",
            "candidateArm": "edited-sparse",
            "baselineLatencyMs": base_ms,
            "candidateLatencyMs": cand_ms,
            "baselinePeakPrivateBytes": base_bytes,
            "candidatePeakPrivateBytes": cand_bytes,
            "baselineComplete": true,
            "candidateComplete": true,
            "mandatoryChecksPassed": true,
            "objectiveBaselinePassed": true,
            "objectiveCandidatePassed": true,
            "rubricRatings": [
                {"dimension": "adherence", "baselineScore": base_score, "candidateScore": cand_score}
            ],
            "rollbackParity": true,
            "numericalTolerancePassed": true
        })
    }

    #[test]
    fn plan_validates_disjoint_splits_and_computes_deterministic_hash() -> Result<()> {
        let req = base_plan_request();
        let out1 = run(req.clone())?;
        let out2 = run(req)?;
        assert_eq!(out1["kind"], "bonsai-weight-edit-eval-plan");
        assert_eq!(out1["planSha256"], out2["planSha256"]);
        assert_eq!(out1["splits"]["pairwiseDisjoint"], true);
        assert_eq!(out1["aggregateDeadlineSeconds"], 300);

        // Overlapping fit and heldout must fail.
        let mut overlap = base_plan_request();
        overlap["splits"]["heldout"] = json!([hex_fill('1')]);
        assert!(run(overlap).is_err());

        // Deadline > 900 must fail; > 300 without reason must fail; > 300 with reason succeeds.
        let mut too_long = base_plan_request();
        too_long["aggregateDeadlineSeconds"] = json!(901);
        assert!(run(too_long).is_err());

        let mut missing_reason = base_plan_request();
        missing_reason["aggregateDeadlineSeconds"] = json!(600);
        assert!(run(missing_reason).is_err());

        let mut with_reason = base_plan_request();
        with_reason["aggregateDeadlineSeconds"] = json!(600);
        with_reason["deadlineReason"] = json!("Extended W2 3-arm warm capture");
        let out3 = run(with_reason)?;
        assert_eq!(out3["aggregateDeadlineSeconds"], 600);
        Ok(())
    }

    #[test]
    fn plan_supports_w8_arms_and_fixed_abc_ordering() -> Result<()> {
        let req = json!({
            "operation": "plan",
            "schemaVersion": 1,
            "comparisonFamily": "w8-omitted-ffn",
            "pins": {
                "baseSha256": hex_fill('a'),
                "parentSha256": hex_fill('b'),
                "candidateSha256": hex_fill('c'),
            },
            "arms": ["original", "omitted", "compensated"],
            "orderingMode": "fixed",
            "pairOrderings": ["ABC"],
            "splits": {
                "fit": [hex_fill('1')],
                "development": [hex_fill('2')],
                "heldout": [hex_fill('3')],
            }
        });
        let out = run(req)?;
        assert_eq!(out["comparisonFamily"], "w8-omitted-ffn");
        assert_eq!(out["orderingMode"], "fixed");
        Ok(())
    }

    #[test]
    fn score_advances_latency_and_capacity_paths() -> Result<()> {
        // Latency path: >=10% faster (0.85 ratio), <=0 byte increase, passing quality & matched AC.
        let latency_req = json!({
            "operation": "score",
            "schemaVersion": 1,
            "aggregatePower": {"before": ac_snap("connected"), "after": ac_snap("connected")},
            "arms": base_arms("connected"),
            "pairs": [
                pair("p1", "AB", "facts", "g1", 1000.0, 850.0, 2_000_000_000, 1_990_000_000, 4, 4),
                pair("p2", "BA", "facts", "g2", 1000.0, 860.0, 2_000_000_000, 1_995_000_000, 4, 4),
            ]
        });
        let res = run(latency_req)?;
        assert_eq!(res["decision"], "advance-latency");
        assert_eq!(res["benefit"]["latencyPathPassed"], true);
        assert!(res["benefit"]["byOrdering"]["AB"].is_object());
        assert!(res["benefit"]["byOrdering"]["BA"].is_object());

        // Capacity path: >=128 MiB savings, <=5% latency increase (1.03 ratio).
        let cap_savings = 130_u64 * 1024 * 1024;
        let capacity_req = json!({
            "operation": "score",
            "schemaVersion": 1,
            "aggregatePower": {"before": ac_snap("connected"), "after": ac_snap("connected")},
            "arms": base_arms("connected"),
            "pairs": [
                pair("p1", "AB", "reasoning", "g1", 1000.0, 1020.0, 2_000_000_000, 2_000_000_000 - cap_savings, 4, 4),
                pair("p2", "BA", "reasoning", "g2", 1000.0, 1030.0, 2_000_000_000, 2_000_000_000 - cap_savings, 4, 4),
            ]
        });
        let cap_res = run(capacity_req)?;
        assert_eq!(cap_res["decision"], "advance-capacity");
        assert_eq!(cap_res["benefit"]["capacityPathPassed"], true);
        Ok(())
    }

    #[test]
    fn score_rejects_unknown_or_changed_power_as_pending_power() -> Result<()> {
        let unknown_req = json!({
            "operation": "score",
            "schemaVersion": 1,
            "aggregatePower": {"before": ac_snap("unknown"), "after": ac_snap("unknown")},
            "arms": base_arms("connected"),
            "pairs": [
                pair("p1", "AB", "facts", "g1", 1000.0, 800.0, 2_000_000_000, 1_900_000_000, 4, 4),
                pair("p2", "BA", "facts", "g2", 1000.0, 800.0, 2_000_000_000, 1_900_000_000, 4, 4),
            ]
        });
        assert_eq!(run(unknown_req)?["decision"], "pending-power");

        let changed_req = json!({
            "operation": "score",
            "schemaVersion": 1,
            "aggregatePower": {"before": ac_snap("connected"), "after": ac_snap("disconnected")},
            "arms": base_arms("connected"),
            "pairs": [
                pair("p1", "AB", "facts", "g1", 1000.0, 800.0, 2_000_000_000, 1_900_000_000, 4, 4),
            ]
        });
        assert_eq!(run(changed_req)?["decision"], "pending-power");
        Ok(())
    }

    #[test]
    fn score_enforces_quality_thresholds_and_eligibility() -> Result<()> {
        // Rubric floor violation (<3).
        let low_rubric = json!({
            "operation": "score",
            "schemaVersion": 1,
            "aggregatePower": {"before": ac_snap("connected"), "after": ac_snap("connected")},
            "arms": base_arms("connected"),
            "pairs": [
                pair("p1", "AB", "facts", "g1", 1000.0, 800.0, 2_000_000_000, 1_900_000_000, 3, 2),
            ]
        });
        assert_eq!(run(low_rubric)?["decision"], "no-go");

        // Mean paired loss > 0.25 across content groups.
        let high_mean_loss = json!({
            "operation": "score",
            "schemaVersion": 1,
            "aggregatePower": {"before": ac_snap("connected"), "after": ac_snap("connected")},
            "arms": base_arms("connected"),
            "pairs": [
                pair("p1", "AB", "facts", "g1", 1000.0, 800.0, 2_000_000_000, 1_900_000_000, 4, 3),
                pair("p2", "BA", "facts", "g2", 1000.0, 800.0, 2_000_000_000, 1_900_000_000, 4, 4),
            ]
        });
        assert_eq!(run(high_mean_loss)?["decision"], "no-go");

        // W3 numerical tolerance failure -> ineligible.
        let mut bad_num = base_arms("connected");
        bad_num[2]["numericalCheck"]["maxLogitAbsError"] = json!(0.05);
        let ineligible_req = json!({
            "operation": "score",
            "schemaVersion": 1,
            "aggregatePower": {"before": ac_snap("connected"), "after": ac_snap("connected")},
            "arms": bad_num,
            "pairs": [
                pair("p1", "AB", "facts", "g1", 1000.0, 800.0, 2_000_000_000, 1_900_000_000, 4, 4),
            ]
        });
        assert_eq!(run(ineligible_req)?["decision"], "ineligible");
        Ok(())
    }
}
