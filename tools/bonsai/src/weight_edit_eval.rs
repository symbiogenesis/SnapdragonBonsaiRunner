//! Native W2/W3/W5/W8 three-arm weight-edit evaluator (`plan`, `score`, and `execute`).
//!
//! Enforces the frozen W1 quality, resource, power and counterbalanced-pair gates
//! without raw local paths in emitted JSON receipts.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(windows)]
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::Result;
use crate::identity::{Hasher, is_lower_hex};
mod assessment;
mod logit_replay;
mod objective_replay;
mod review;
mod source_replay;
mod w1_inventory;
mod w8;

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
const BONSAI_VOCAB_SIZE: u32 = 248_320;
const BONSAI_LOGIT_BYTES: u64 = 248_320 * 4;
const MAX_PROMPTS: usize = 64;
const MAX_FORWARD_TOKENS: usize = 16;
const DEFAULT_MEMORY_LIMIT_BYTES: usize = 12 * 1024 * 1024 * 1024;
const MAX_STDOUT_BYTES: u64 = 16 * 1024 * 1024;
#[cfg(windows)]
const STOP_TIMEOUT: Duration = Duration::from_secs(10);
const POLL_INTERVAL: Duration = Duration::from_millis(25);

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    #[cfg(feature = "linalg")]
    PrepareDaisyrose(Box<crate::lora_diff_audit::transform::daisyrose::Prepare>),
    #[cfg(feature = "linalg")]
    #[serde(rename_all = "camelCase")]
    PrepareW2 {
        adapter_path: PathBuf,
        output_path: PathBuf,
    },
    W1Inventory(Box<w1_inventory::Request>),
    ObjectivePolicy(Box<objective_replay::PolicyRequest>),
    ObjectiveReplay(Box<objective_replay::ReplayRequest>),
    W8Screen(Box<w8::Screen>),
    Plan(Box<PlanRequest>),
    Score(Box<ScoreRequest>),
    Execute(Box<ExecuteRequest>),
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
    /// Exact prebuilt swift_model_check bytes required by native execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checker_sha256: Option<String>,
    /// Standard adapter shared by all W8 arms when one is selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub common_adapter_sha256: Option<String>,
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
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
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
    #[serde(default, rename = "operation")]
    _operation: Option<assessment::PlanOperation>,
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
    #[serde(default)]
    w1_assessment: Option<assessment::Assessment>,
    #[serde(default)]
    w8_assessment: Option<w8::Assessment>,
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
#[derive(Clone, Debug, Deserialize, Serialize)]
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

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RubricRating {
    dimension: String,
    baseline_score: u8,
    candidate_score: u8,
}

/// The per-task edited-dense control, retained separately from the two-arm
/// advancement calculation so a weight effect cannot be confused with a kernel
/// effect or an unobserved middle-arm power change.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct MiddleControl {
    capture_sha256: String,
    answer_sha256: Option<String>,
    review_sha256: Option<String>,
    power_before: PowerSnapshot,
    power_after: PowerSnapshot,
    latency_ms: f64,
    peak_private_bytes: u64,
    complete: bool,
    mandatory_checks_passed: Option<bool>,
    objective_checks_passed: Option<bool>,
    ratings: BTreeMap<String, u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    review_evidence: Option<review::AnswerReview>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PairedObservation {
    pair_id: String,
    ordering: String,
    category: String,
    group_id: String,
    #[serde(default)]
    task_sha256: Option<String>,
    #[serde(default)]
    baseline_capture_sha256: Option<String>,
    #[serde(default)]
    candidate_capture_sha256: Option<String>,
    #[serde(default)]
    baseline_answer_sha256: Option<String>,
    #[serde(default)]
    candidate_answer_sha256: Option<String>,
    #[serde(default)]
    review_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    baseline_review_evidence: Option<review::AnswerReview>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    candidate_review_evidence: Option<review::AnswerReview>,
    #[serde(default)]
    middle_control: Option<MiddleControl>,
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
    /// Optional independently retained digest of the exact admitted observations.
    #[serde(default)]
    expected_observations_sha256: Option<String>,
    /// Independently pinned manifest of the exact W1 policy, answer and review source files.
    #[serde(default)]
    source_replay: Option<source_replay::FilePin>,
    #[serde(default)]
    frozen_plan: Option<Box<PlanRequest>>,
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

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum SwiftBackend {
    #[default]
    Scalar,
    Auto,
    Neon,
}

impl SwiftBackend {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Auto => "auto",
            Self::Neon => "neon",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ExecutePrompt {
    prompt_id: String,
    category: String,
    group_id: String,
    token_ids: Vec<u32>,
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
struct ExecuteRequest {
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
    swift_model_check_path: PathBuf,
    model_path: PathBuf,
    #[serde(default)]
    weight_representation: Option<String>,
    #[serde(default)]
    backend: SwiftBackend,
    #[serde(default)]
    row_workers: Option<usize>,
    evidence_directory: PathBuf,
    #[serde(default)]
    parent_adapter_path: Option<PathBuf>,
    #[serde(default)]
    candidate_adapter_path: Option<PathBuf>,
    #[serde(default)]
    adapter_scale: Option<f32>,
    #[serde(default)]
    compacted_ffn_plan_path: Option<PathBuf>,
    #[serde(default)]
    ffn_compensation_path: Option<PathBuf>,
    #[serde(default)]
    memory_limit_bytes: Option<usize>,
    prompts: Vec<ExecutePrompt>,
    #[serde(default)]
    arm_rollback_parity: BTreeMap<ArmKind, bool>,
    #[serde(default)]
    arm_numerical_checks: BTreeMap<ArmKind, NumericalCheck>,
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
                for (left, right) in [(b'A', b'B'), (b'B', b'C'), (b'A', b'C')] {
                    let first = orderings
                        .iter()
                        .filter(|order| {
                            order.bytes().position(|b| b == left)
                                < order.bytes().position(|b| b == right)
                        })
                        .count();
                    if first != orderings.len() - first {
                        return Err(
                            "Three-arm counterbalancing must reverse every pair equally often."
                                .into(),
                        );
                    }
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

struct ValidatedPlan {
    family: ComparisonFamily,
    deadline_seconds: u64,
    fit_sha256: String,
    development_sha256: String,
    heldout_sha256: String,
    plan_sha256: String,
    fit_count: usize,
    development_count: usize,
    heldout_count: usize,
}

#[expect(
    clippy::too_many_arguments,
    reason = "Validates shared plan fields identically across plan and execute operations."
)]
fn validate_plan_core(
    schema_version: u32,
    comparison_family: Option<ComparisonFamily>,
    pins: &PinnedArtifacts,
    arms: &[ArmKind],
    ordering_mode: OrderingMode,
    pair_orderings: &[String],
    aggregate_deadline_seconds: Option<u64>,
    deadline_reason: Option<&str>,
    splits: &PromptSplits,
    graph_identities: &BTreeMap<String, String>,
    numerical_tolerances: Option<&NumericalTolerances>,
    op_label: &str,
) -> Result<ValidatedPlan> {
    if schema_version != SCHEMA_VERSION {
        return Err(format!(
            "weight-edit-eval {op_label} requires schemaVersion 1."
        ));
    }
    require_sha256(&pins.base_sha256, "pins.baseSha256")?;
    require_sha256(&pins.parent_sha256, "pins.parentSha256")?;
    require_sha256(&pins.candidate_sha256, "pins.candidateSha256")?;
    if let Some(runtime) = &pins.runtime_sha256 {
        require_sha256(runtime, "pins.runtimeSha256")?;
    }
    if let Some(checker) = &pins.checker_sha256 {
        require_sha256(checker, "pins.checkerSha256")?;
    }
    if let Some(adapter) = &pins.common_adapter_sha256 {
        require_sha256(adapter, "pins.commonAdapterSha256")?;
    }
    let family = validate_arms(arms, comparison_family)?;
    if family == ComparisonFamily::W2WeightEdit && pins.common_adapter_sha256.is_some() {
        return Err("commonAdapterSha256 applies only to a shared W8 adapter.".into());
    }
    validate_pair_orderings(ordering_mode, pair_orderings)?;

    if !graph_identities.is_empty() {
        if graph_identities.len() != arms.len() {
            return Err("graphIdentities must contain exactly one entry per control arm.".into());
        }
        let mut distinct_ids = BTreeSet::new();
        for arm in arms {
            let id = graph_identities
                .get(arm.as_str())
                .ok_or_else(|| format!("Missing graphIdentities entry for '{}'.", arm.as_str()))?;
            require_nonempty_token(id, "graphIdentities value")?;
            if !distinct_ids.insert(id.as_str()) {
                return Err(format!("Duplicate graph identity '{id}' across arms."));
            }
        }
    }

    let deadline_seconds = aggregate_deadline_seconds.unwrap_or(DEFAULT_AGGREGATE_DEADLINE_SECONDS);
    if deadline_seconds == 0 || deadline_seconds > CEILING_AGGREGATE_DEADLINE_SECONDS {
        return Err(format!(
            "aggregateDeadlineSeconds must be in 1..={CEILING_AGGREGATE_DEADLINE_SECONDS}."
        ));
    }
    if deadline_seconds > DEFAULT_AGGREGATE_DEADLINE_SECONDS {
        let reason = deadline_reason
            .ok_or("deadlineReason is required when aggregateDeadlineSeconds exceeds 300.")?;
        require_nonempty_token(reason, "deadlineReason")?;
    } else if let Some(reason) = deadline_reason {
        require_nonempty_token(reason, "deadlineReason")?;
    }

    if let Some(tolerances) = numerical_tolerances {
        validate_tolerances(tolerances)?;
    }

    let fit = validate_split_list(&splits.fit, "fit")?;
    let dev = validate_split_list(&splits.development, "development")?;
    let heldout = validate_split_list(&splits.heldout, "heldout")?;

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
        "pins": pins,
        "arms": arms,
        "orderingMode": ordering_mode,
        "pairOrderings": pair_orderings,
        "aggregateDeadlineSeconds": deadline_seconds,
        "deadlineReason": deadline_reason,
        "fitSha256": fit_sha256,
        "developmentSha256": development_sha256,
        "heldoutSha256": heldout_sha256,
        "graphIdentities": graph_identities,
        "numericalTolerances": numerical_tolerances,
    }))
    .map_err(|err| err.to_string())?;
    let plan_sha256 = hash_domain_bytes(b"bonsai-weight-edit-eval-plan-v1\0", &canonical_body)?;

    Ok(ValidatedPlan {
        family,
        deadline_seconds,
        fit_sha256,
        development_sha256,
        heldout_sha256,
        plan_sha256,
        fit_count: fit.len(),
        development_count: dev.len(),
        heldout_count: heldout.len(),
    })
}

fn validate_plan(request: &PlanRequest) -> Result<ValidatedPlan> {
    let mut validated = validate_plan_core(
        request.schema_version,
        request.comparison_family,
        &request.pins,
        &request.arms,
        request.ordering_mode,
        &request.pair_orderings,
        request.aggregate_deadline_seconds,
        request.deadline_reason.as_deref(),
        &request.splits,
        &request.graph_identities,
        request.numerical_tolerances.as_ref(),
        "plan",
    )?;
    if let Some(assessment) = &request.w1_assessment {
        assessment.validate(request, validated.family)?;
        let body = serde_json::to_vec(&(&validated.plan_sha256, &request.splits, assessment))
            .map_err(|e| e.to_string())?;
        validated.plan_sha256 = hash_domain_bytes(b"bonsai-weight-edit-w1-assessment-v2\0", &body)?;
    }
    if let Some(assessment) = &request.w8_assessment {
        assessment.validate(request, validated.family)?;
        let body = serde_json::to_vec(&(&validated.plan_sha256, &request.splits, assessment))
            .map_err(|e| e.to_string())?;
        validated.plan_sha256 = hash_domain_bytes(b"bonsai-weight-edit-w8-assessment-v2\0", &body)?;
    }
    Ok(validated)
}

fn run_plan(request: PlanRequest) -> Result<Value> {
    let validated = validate_plan(&request)?;
    let comparison_pairs = match validated.family {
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
        "planSha256": validated.plan_sha256,
        "comparisonFamily": validated.family,
        "pins": request.pins,
        "arms": request.arms,
        "orderingMode": request.ordering_mode,
        "pairOrderings": request.pair_orderings,
        "aggregateDeadlineSeconds": validated.deadline_seconds,
        "defaultDeadlineSeconds": DEFAULT_AGGREGATE_DEADLINE_SECONDS,
        "ceilingDeadlineSeconds": CEILING_AGGREGATE_DEADLINE_SECONDS,
        "deadlineReason": request.deadline_reason,
        "splits": {
            "fitCount": validated.fit_count,
            "developmentCount": validated.development_count,
            "heldoutCount": validated.heldout_count,
            "fitSha256": validated.fit_sha256,
            "developmentSha256": validated.development_sha256,
            "heldoutSha256": validated.heldout_sha256,
            "pairwiseDisjoint": true,
        },
        "graphIdentities": request.graph_identities,
        "w1Assessment": request.w1_assessment,
          "w8Assessment": request.w8_assessment,
        "numericalTolerances": request.numerical_tolerances,
        "commandPlan": {
            "comparisonPairs": comparison_pairs,
            "coldStartupSeparate": true,
            "powerRequirement": "matched-ac-before-after-and-across-arms",
            "frozenThresholds": if validated.family == ComparisonFamily::W8OmittedFfn {
                json!({
                    "usefulAnswerLatencyReductionMin": 0.10,
                    "servingPrivateCommitSavingsMinBytes": 512_u64 * 1024 * 1024,
                    "independentHeldoutCapabilityImprovementRequired": true,
                    "separateEqualResourceAssessmentRequired": true,
                })
            } else { json!({
                "latencyPathMinReduction": 0.10,
                "latencyPathMaxPrivateByteIncrease": 0,
                "capacityPathMinPrivateByteSavings": CAPACITY_SAVINGS_MIN_BYTES,
                "capacityPathMaxLatencyIncrease": 0.05,
                "categoryMaxLatencyRegression": 0.05,
                "rubricFloor": RUBRIC_FLOOR,
                "maxPairedLoss": MAX_PAIRED_LOSS_CAP,
                "categoryMeanPairedLossCap": MAX_CATEGORY_MEAN_PAIRED_LOSS,
            }) },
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
        if let Some(middle) = &pair.middle_control {
            validate_power_snapshot(&middle.power_before, "middleControl.powerBefore")?;
            validate_power_snapshot(&middle.power_after, "middleControl.powerAfter")?;
            if !middle.latency_ms.is_finite()
                || middle.latency_ms <= 0.0
                || middle.peak_private_bytes == 0
                || middle.ratings.values().any(|&r| r > RUBRIC_CEILING)
            {
                return Err(
                    "Invalid middleControl latency, private-byte peak or rubric rating.".into(),
                );
            }
        }
        let mut dimensions = BTreeSet::new();
        for rating in &pair.rubric_ratings {
            require_nonempty_token(&rating.dimension, "rubric.dimension")?;
            if !dimensions.insert(&rating.dimension) {
                return Err(format!(
                    "Duplicate rubric dimension for pair '{}'.",
                    pair.pair_id
                ));
            }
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
        if let Some(middle) = &pair.middle_control {
            snapshots.push(("pair.middleBefore", middle.power_before));
            snapshots.push(("pair.middleAfter", middle.power_after));
        }
        for (label, snap) in [
            ("pair.baselineBefore", pair.baseline_power_before),
            ("pair.baselineAfter", pair.baseline_power_after),
            ("pair.candidateBefore", pair.candidate_power_before),
            ("pair.candidateAfter", pair.candidate_power_after),
        ] {
            if let Some(s) = snap {
                snapshots.push((label, s));
            } else {
                reasons.push(format!(
                    "Pair '{}' has no power observation at {label}.",
                    pair.pair_id
                ));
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
    creative_expansion: Option<Value>,
}

#[derive(Clone, Copy)]
enum QualityComparison {
    EndToEnd,
    WeightOnly,
    ExecutionOnly,
}

fn evaluate_quality(
    request: &ScoreRequest,
    comparison: QualityComparison,
) -> Result<QualityReport> {
    let mut reasons = Vec::new();
    let mut objective_regressions = 0_usize;
    let mut incomplete_candidates = 0_usize;
    let mut min_candidate_rating: Option<u8> = None;
    let mut max_paired_loss: Option<i32> = None;

    // Map (category, dimension) -> groupId -> Vec<paired_loss>
    let mut grouped_losses: BTreeMap<(&str, &str), BTreeMap<&str, Vec<i32>>> = BTreeMap::new();

    for pair in &request.pairs {
        let mut baseline_objective = pair.objective_baseline_passed;
        let mut candidate_objective = pair.objective_candidate_passed;
        let mut candidate_complete = pair.candidate_complete;
        let mut mandatory = pair.mandatory_checks_passed;
        let middle = match comparison {
            QualityComparison::EndToEnd => None,
            QualityComparison::WeightOnly | QualityComparison::ExecutionOnly => {
                let Some(middle) = pair.middle_control.as_ref() else {
                    reasons.push(format!(
                        "Pair '{}' lacks edited-dense quality controls.",
                        pair.pair_id
                    ));
                    continue;
                };
                match comparison {
                    QualityComparison::WeightOnly => {
                        candidate_complete = middle.complete;
                        candidate_objective = middle.objective_checks_passed;
                        mandatory = middle.mandatory_checks_passed;
                    }
                    QualityComparison::ExecutionOnly => {
                        baseline_objective = middle.objective_checks_passed;
                    }
                    QualityComparison::EndToEnd => {}
                }
                Some(middle)
            }
        };
        if !candidate_complete {
            incomplete_candidates += 1;
            reasons.push(format!(
                "Pair '{}' candidate answer was incomplete/truncated/interrupted.",
                pair.pair_id
            ));
        }
        if mandatory == Some(false) {
            reasons.push(format!(
                "Pair '{}' failed mandatory objective checks.",
                pair.pair_id
            ));
        }
        let (baseline_review, candidate_review) = match comparison {
            QualityComparison::EndToEnd => (
                pair.baseline_review_evidence.as_ref(),
                pair.candidate_review_evidence.as_ref(),
            ),
            QualityComparison::WeightOnly => (
                pair.baseline_review_evidence.as_ref(),
                middle.and_then(|arm| arm.review_evidence.as_ref()),
            ),
            QualityComparison::ExecutionOnly => (
                middle.and_then(|arm| arm.review_evidence.as_ref()),
                pair.candidate_review_evidence.as_ref(),
            ),
        };
        let individual_losses = match (baseline_review, candidate_review) {
            (Some(base), Some(candidate)) => base.objective_losses_against(candidate)?,
            _ => None,
        };
        let losses = individual_losses.unwrap_or_else(|| {
            usize::from(baseline_objective == Some(true) && candidate_objective == Some(false))
        });
        if losses != 0 {
            objective_regressions += losses;
            reasons.push(format!(
                "Pair '{}' regressed on {losses} objective check(s) passed by baseline.",
                pair.pair_id,
            ));
        }
        for rating in &pair.rubric_ratings {
            let (baseline_score, candidate_score) = if let Some(middle) = middle {
                let Some(&middle_score) = middle.ratings.get(&rating.dimension) else {
                    reasons.push(format!(
                        "Pair '{}' lacks edited-dense rating for '{}'.",
                        pair.pair_id, rating.dimension
                    ));
                    continue;
                };
                match comparison {
                    QualityComparison::WeightOnly => (rating.baseline_score, middle_score),
                    QualityComparison::ExecutionOnly => (middle_score, rating.candidate_score),
                    QualityComparison::EndToEnd => (rating.baseline_score, rating.candidate_score),
                }
            } else {
                (rating.baseline_score, rating.candidate_score)
            };
            min_candidate_rating = Some(match min_candidate_rating {
                Some(prev) => prev.min(candidate_score),
                None => candidate_score,
            });
            if candidate_score < RUBRIC_FLOOR {
                reasons.push(format!(
                    "Pair '{}' dimension '{}' candidate rating {} is below 3/4 floor.",
                    pair.pair_id, rating.dimension, candidate_score
                ));
            }
            let loss = i32::from(baseline_score) - i32::from(candidate_score);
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

    let creative_goal = !matches!(comparison, QualityComparison::ExecutionOnly)
        && request
            .frozen_plan
            .as_ref()
            .and_then(|plan| plan.w1_assessment.as_ref())
            .is_some_and(|assessment| assessment.goal.is_some());
    let mut creative_prose_gains = 0;
    let mut creative_dimensions_with_four_groups = 0;
    let mut category_dimension_mean_loss = BTreeMap::new();
    for ((category, dimension), groups) in grouped_losses {
        if category == "creative-output"
            && matches!(dimension, "prose" | "continuity" | "task-completion")
            && groups.len() == 4
        {
            creative_dimensions_with_four_groups += 1;
        }
        let mut group_means = Vec::with_capacity(groups.len());
        for losses in groups.values() {
            let sum: i32 = losses.iter().sum();
            if creative_goal && category == "creative-output" && dimension == "prose" && sum < 0 {
                creative_prose_gains += 1;
            }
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

    let creative_expansion = creative_goal.then(|| {
        let gain = |dimension| category_dimension_mean_loss
            .get(&format!("creative-output:{dimension}"))
            .map(|loss| -loss);
        let prose = gain("prose");
        let continuity = gain("continuity");
        let completion = gain("task-completion");
        let passed = creative_dimensions_with_four_groups == 3
            && prose.is_some_and(|delta| delta >= 0.5)
            && creative_prose_gains >= 2
            && continuity.is_some_and(|delta| delta >= 0.0)
            && completion.is_some_and(|delta| delta >= 0.0);
        if !passed {
            reasons.push("The four-group creative expansion missed its prose improvement or continuity/task-completion preservation thresholds.".into());
        }
        json!({"passed":passed,"meanProseGain":prose,"groupsWithStrictProseGain":creative_prose_gains,
            "meanContinuityGain":continuity,"meanTaskCompletionGain":completion})
    });

    Ok(QualityReport {
        passed: reasons.is_empty(),
        reasons,
        objective_regressions,
        incomplete_candidates,
        min_candidate_rating,
        max_paired_loss,
        category_dimension_mean_loss,
        creative_expansion,
    })
}

impl QualityReport {
    fn as_json(&self) -> Value {
        let mut value = json!({
            "passed": self.passed,
            "objectiveRegressions": self.objective_regressions,
            "incompleteCandidates": self.incomplete_candidates,
            "minCandidateRating": self.min_candidate_rating,
            "maxPairedLoss": self.max_paired_loss,
            "categoryDimensionMeanPairedLoss": self.category_dimension_mean_loss,
            "reasons": self.reasons,
        });
        if let Some(creative) = &self.creative_expansion {
            value["creativeExpansion"] = creative.clone();
        }
        value
    }
}

struct PairedMetrics<'a> {
    latency_ratios: Vec<f64>,
    private_byte_savings: Vec<i128>,
    by_ordering: BTreeMap<&'a str, (Vec<f64>, Vec<i128>, Vec<Value>)>,
    by_category_ratios: BTreeMap<&'a str, Vec<f64>>,
    category_order_ratios: BTreeMap<(&'a str, &'a str), Vec<f64>>,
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
    let mut category_order_ratios: BTreeMap<(&'a str, &'a str), Vec<f64>> = BTreeMap::new();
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
            "taskSha256": pair.task_sha256,
            "baselineCaptureSha256": pair.baseline_capture_sha256,
            "candidateCaptureSha256": pair.candidate_capture_sha256,
            "baselineAnswerSha256": pair.baseline_answer_sha256,
            "candidateAnswerSha256": pair.candidate_answer_sha256,
            "reviewSha256": pair.review_sha256,
            "baselineReviewEvidence": pair.baseline_review_evidence,
            "candidateReviewEvidence": pair.candidate_review_evidence,
            "middleControl": pair.middle_control,
            "baselineComplete": pair.baseline_complete,
            "candidateComplete": pair.candidate_complete,
            "mandatoryChecksPassed": pair.mandatory_checks_passed,
            "objectiveBaselinePassed": pair.objective_baseline_passed,
            "objectiveCandidatePassed": pair.objective_candidate_passed,
            "rubricRatings": pair.rubric_ratings,
            "editedDenseOverOriginalLatencyRatio": pair.middle_control.as_ref()
                .zip(pair.baseline_latency_ms).map(|(middle, base)| middle.latency_ms / base),
            "editedSparseOverEditedDenseLatencyRatio": pair.middle_control.as_ref()
                .zip(pair.candidate_latency_ms).map(|(middle, candidate)| candidate / middle.latency_ms),
            "originalMinusEditedDensePrivateBytes": pair.middle_control.as_ref()
                .zip(pair.baseline_peak_private_bytes).and_then(|(middle, base)|
                    i64::try_from(i128::from(base) - i128::from(middle.peak_private_bytes)).ok()),
            "editedDenseMinusEditedSparsePrivateBytes": pair.middle_control.as_ref()
                .zip(pair.candidate_peak_private_bytes).and_then(|(middle, candidate)|
                    i64::try_from(i128::from(middle.peak_private_bytes) - i128::from(candidate)).ok()),
            "baselinePowerBefore": pair.baseline_power_before,
            "baselinePowerAfter": pair.baseline_power_after,
            "candidatePowerBefore": pair.candidate_power_before,
            "candidatePowerAfter": pair.candidate_power_after,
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
            category_order_ratios
                .entry((&pair.category, &pair.ordering))
                .or_default()
                .push(r);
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
        category_order_ratios,
        pair_details,
    }
}

fn control_benefit(request: &ScoreRequest, comparison: QualityComparison) -> Value {
    let mut ratios = Vec::new();
    let mut savings = Vec::new();
    for pair in &request.pairs {
        let Some(middle) = &pair.middle_control else {
            continue;
        };
        let (baseline_latency, candidate_latency, baseline_bytes, candidate_bytes) =
            match comparison {
                QualityComparison::WeightOnly => (
                    pair.baseline_latency_ms,
                    Some(middle.latency_ms),
                    pair.baseline_peak_private_bytes,
                    Some(middle.peak_private_bytes),
                ),
                QualityComparison::ExecutionOnly => (
                    Some(middle.latency_ms),
                    pair.candidate_latency_ms,
                    Some(middle.peak_private_bytes),
                    pair.candidate_peak_private_bytes,
                ),
                QualityComparison::EndToEnd => (
                    pair.baseline_latency_ms,
                    pair.candidate_latency_ms,
                    pair.baseline_peak_private_bytes,
                    pair.candidate_peak_private_bytes,
                ),
            };
        if let (Some(base), Some(candidate)) = (baseline_latency, candidate_latency) {
            ratios.push(candidate / base);
        }
        if let (Some(base), Some(candidate)) = (baseline_bytes, candidate_bytes) {
            savings.push(i128::from(base) - i128::from(candidate));
        }
    }
    json!({
        "latencyPairCount": ratios.len(),
        "privateBytePairCount": savings.len(),
        "medianLatencyRatio": median_f64(&ratios),
        "medianPrivateByteSavings": median_i128(&savings),
    })
}

fn run_score(request: ScoreRequest, mut eligibility_reasons: Vec<String>) -> Result<Value> {
    let family = validate_score_request(&request)?;
    let evidence = serde_json::to_vec(&(
        &request.plan_sha256,
        family,
        request.infrastructure_valid,
        &request.aggregate_power,
        &request.arms,
        &request.pairs,
        request.numerical_tolerances,
    ))
    .map_err(|err| err.to_string())?;
    let observations_sha256 =
        hash_domain_bytes(b"bonsai-w1-reviewed-observations-v2\0", &evidence)?;
    if let Some(expected) = &request.expected_observations_sha256 {
        require_sha256(expected, "expectedObservationsSha256")?;
        if expected != &observations_sha256 {
            return Err(
                "Score observations differ from their independently retained digest.".into(),
            );
        }
    }
    let arm_map: BTreeMap<ArmKind, &ArmObservation> =
        request.arms.iter().map(|arm| (arm.arm, arm)).collect();

    check_eligibility(&request, family, &arm_map, &mut eligibility_reasons);
    let coverage = assessment::check_score(&request, family, &mut eligibility_reasons)?;
    let source_replay = source_replay::verify(&request, family)?;
    let eligible = eligibility_reasons.is_empty();

    let quality = evaluate_quality(&request, QualityComparison::EndToEnd)?;
    let (weight_quality, execution_quality) = if family == ComparisonFamily::W2WeightEdit {
        (
            Some(evaluate_quality(&request, QualityComparison::WeightOnly)?),
            Some(evaluate_quality(
                &request,
                QualityComparison::ExecutionOnly,
            )?),
        )
    } else {
        (None, None)
    };
    // The fully edited answer cannot hide a measured failure of either
    // independent control. In particular, a sparse implementation is not
    // evidence for the intended weight effect when the dense edit loses it.
    let quality_passed = quality.passed
        && weight_quality.as_ref().is_none_or(|report| report.passed)
        && execution_quality
            .as_ref()
            .is_none_or(|report| report.passed);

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
    for ((category, order), ratios) in &metrics.category_order_ratios {
        if median_f64(ratios).is_some_and(|r| r > CATEGORY_MAX_LATENCY_RATIO) {
            category_cap_passed = false;
            benefit_reasons.push(format!(
                "Category '{category}' exceeds the 1.05 latency cap in order '{order}'."
            ));
        }
    }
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
            if latency_path_raw
                && (median_f64(ratios).is_some_and(|r| r > LATENCY_PATH_MAX_RATIO)
                    || median_i128(savings).is_some_and(|s| s < 0.0))
            {
                latency_order_reversal = true;
                benefit_reasons.push(format!(
                    "Ordering '{ordering}' misses the latency path's speed or memory gate."
                ));
            }
            if capacity_path_raw
                && (median_i128(savings)
                    .is_some_and(|s| s < i128_to_f64(CAPACITY_SAVINGS_MIN_BYTES))
                    || median_f64(ratios).is_some_and(|r| r > CAPACITY_PATH_MAX_RATIO))
            {
                capacity_order_reversal = true;
                benefit_reasons.push(format!(
                    "Ordering '{ordering}' misses the capacity path's memory or latency gate."
                ));
            }
        }
    }

    let latency_path_passed =
        latency_path_raw && power_matched && quality_passed && !latency_order_reversal;
    let capacity_path_passed =
        capacity_path_raw && power_matched && quality_passed && !capacity_order_reversal;

    let decision = if !eligible {
        Decision::Ineligible
    } else if !quality_passed {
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
        "observationsSha256": observations_sha256,
        "observationsPinMatched": request.expected_observations_sha256.is_some(),
        "sourceReplay": source_replay,
        "promotionQualified": false,
        "reviewAuthenticityVerified": false,
        "eligible": eligible,
        "eligibilityReasons": eligibility_reasons,
        "heldoutCoverage": coverage,
        "power": {
            "matched": power_matched,
            "acStatus": observed_ac,
            "aggregateBefore": request.aggregate_power.before,
            "aggregateAfter": request.aggregate_power.after,
            "reasons": power_reasons,
        },
        "quality": {
            "passed": quality_passed,
            "endToEndPassed": quality.passed,
            "objectiveRegressions": quality.objective_regressions,
            "incompleteCandidates": quality.incomplete_candidates,
            "minCandidateRating": quality.min_candidate_rating,
            "maxPairedLoss": quality.max_paired_loss,
            "categoryDimensionMeanPairedLoss": quality.category_dimension_mean_loss,
            "creativeExpansion": quality.creative_expansion,
            "reasons": quality.reasons,
            "weightOnly": weight_quality.as_ref().map(QualityReport::as_json),
            "executionOnly": execution_quality.as_ref().map(QualityReport::as_json),
        },
        "benefit": {
            "medianLatencyRatio": median_latency_ratio,
            "medianPrivateByteSavings": median_private_byte_savings,
            "categoryLatencyCapPassed": category_cap_passed,
            "latencyPathPassed": latency_path_passed,
            "capacityPathPassed": capacity_path_passed,
            "byOrdering": ordering_summaries,
            "byCategory": category_summaries,
            "weightOnly": (family == ComparisonFamily::W2WeightEdit)
                .then(|| control_benefit(&request, QualityComparison::WeightOnly)),
            "executionOnly": (family == ComparisonFamily::W2WeightEdit)
                .then(|| control_benefit(&request, QualityComparison::ExecutionOnly)),
            "reasons": benefit_reasons,
        },
        "arms": arm_summaries,
        "pairs": metrics.pair_details,
        "pathFree": true,
    }))
}

/// Plans, executes, or scores a bounded three-arm W2/W3/W5/W8 weight-edit comparison.
///
/// # Errors
/// Rejects malformed requests, non-SHA256 digests, overlapping prompt splits,
/// invalid deadline bounds, missing prebuilt `swift_model_check` or model/adapter paths,
/// out-of-range rubric scores, and nonfinite metrics.
pub fn run(request: Value) -> Result<Value> {
    let parsed: Request = serde_json::from_value(request).map_err(|err| err.to_string())?;
    match parsed {
        #[cfg(feature = "linalg")]
        Request::PrepareDaisyrose(request) => request.run(),
        #[cfg(feature = "linalg")]
        Request::PrepareW2 {
            adapter_path,
            output_path,
        } => crate::lora_diff_audit::transform::prepare_w2(&adapter_path, &output_path),
        Request::W1Inventory(request) => w1_inventory::prepare(*request),
        Request::ObjectivePolicy(request) => objective_replay::plan(*request),
        Request::ObjectiveReplay(request) => objective_replay::replay(*request),
        Request::Plan(plan) => run_plan(*plan),
        Request::Score(score) => run_score(*score, Vec::new()),
        Request::Execute(exec) => run_execute(*exec),
        Request::W8Screen(screen) => w8::score(*screen),
    }
}

fn validate_existing_file(path: &Path, label: &str) -> Result<()> {
    bonsai_artifacts::validate_external_path(path).map_err(|err| format!("{label}: {err}"))?;
    if !path.is_absolute() || !path.is_file() {
        return Err(format!(
            "{label} must be an existing absolute regular file."
        ));
    }
    Ok(())
}

fn validate_existing_dir(path: &Path, label: &str) -> Result<()> {
    bonsai_artifacts::validate_external_path(path).map_err(|err| format!("{label}: {err}"))?;
    if !path.is_absolute() || !path.is_dir() {
        return Err(format!("{label} must be an existing absolute directory."));
    }
    Ok(())
}

fn representation_prefix_args(repr: Option<&str>) -> Result<[&'static str; 2]> {
    match repr.unwrap_or("pq2") {
        "pq2" | "PQ2_0" | "Bonsai-2.5-PQ2_0" => Ok(["--bonsai-2-5", "pq2"]),
        "ptq1" | "current-repacked-PTQ1_0" | "Bonsai-2.5-PTQ1_0" => Ok(["--bonsai-2-5", "ptq1"]),
        "2.5bpw" => Ok(["--nariq", "2.5bpw"]),
        "3.0bpw" => Ok(["--nariq", "3.0bpw"]),
        "2.0bpw" => Ok(["--nariq", "2.0bpw"]),
        other => Err(format!("Unsupported weightRepresentation '{other}'.")),
    }
}

fn parse_host_power_value(value: &Value) -> PowerSnapshot {
    if value["status"] != "observed" || value["source"] != "GetSystemPowerStatus" {
        return PowerSnapshot {
            ac_status: AcStatus::Unknown,
            battery_saver: None,
            charge_percent: None,
        };
    }
    let ac_status = match value["ac_online"].as_bool() {
        Some(true) => AcStatus::Connected,
        Some(false) => AcStatus::Disconnected,
        None => AcStatus::Unknown,
    };
    let battery_saver = value["battery_saver"].as_bool();
    let charge_percent = value["battery_percent"]
        .as_u64()
        .and_then(|pct| u8::try_from(pct).ok())
        .filter(|&pct| pct <= 100);
    PowerSnapshot {
        ac_status,
        battery_saver,
        charge_percent,
    }
}

#[derive(Clone, Debug)]
struct ArmRunOutput {
    latency_ms: f64,
    evaluation_ms: Option<f64>,
    peak_private_bytes: Option<u64>,
    working_set_bytes: Option<u64>,
    // Producer-reported resident representation, not the GGUF factor payload.
    adapter_storage_bytes: Option<u64>,
    graph_identity: Option<String>,
    logit_digests: Vec<String>,
    forward_complete: bool,
    rollback_state_parity: Option<bool>,
    teardown_confirmed: Option<bool>,
}

struct ArmRunFailure {
    stage: &'static str,
    detail: String,
    exit_code: Option<u32>,
    teardown_confirmed: Option<bool>,
    peak_private_bytes: Option<u64>,
    working_set_bytes: Option<u64>,
}

impl ArmRunFailure {
    fn new(stage: &'static str, detail: impl Into<String>) -> Self {
        Self {
            stage,
            detail: detail.into(),
            exit_code: None,
            teardown_confirmed: None,
            peak_private_bytes: None,
            working_set_bytes: None,
        }
    }
}

type ArmRunResult = std::result::Result<ArmRunOutput, ArmRunFailure>;

struct ForwardExpectation<'a> {
    tokens: &'a [u32],
    backend: SwiftBackend,
    row_workers: usize,
    adapter: Option<ExpectedAdapter<'a>>,
}

struct ExpectedAdapter<'a> {
    sha256: &'a str,
    scale_bits: String,
    mode: &'static str,
}

fn forward_expectation<'a>(
    request: &'a ExecuteRequest,
    arm: ArmKind,
    scale: f32,
    tokens: &'a [u32],
) -> ForwardExpectation<'a> {
    let adapter_sha256 = match arm {
        ArmKind::OriginalDense => Some(request.pins.parent_sha256.as_str()),
        ArmKind::EditedDense | ArmKind::EditedSparse => {
            Some(request.pins.candidate_sha256.as_str())
        }
        ArmKind::Original | ArmKind::Omitted | ArmKind::Compensated => {
            request.pins.common_adapter_sha256.as_deref()
        }
    };
    ForwardExpectation {
        tokens,
        backend: request.backend.clone(),
        row_workers: request.row_workers.unwrap_or(1),
        adapter: adapter_sha256.map(|sha256| ExpectedAdapter {
            sha256,
            scale_bits: format!("{:08x}", scale.to_bits()),
            mode: if arm == ArmKind::EditedSparse {
                "sparse-a"
            } else {
                "dense"
            },
        }),
    }
}

struct ArmInvocation<'a> {
    executable: &'a Path,
    arguments: &'a [String],
    working_directory: &'a Path,
    stdout_path: &'a Path,
    stderr_path: &'a Path,
    #[cfg_attr(
        not(windows),
        expect(
            dead_code,
            reason = "Consumed by the Windows-only supervised process runner."
        )
    )]
    memory_limit_bytes: usize,
    #[cfg_attr(
        all(not(windows), not(test)),
        expect(
            dead_code,
            reason = "The Windows process runner reports the selected arm."
        )
    )]
    arm: ArmKind,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Recorded by unit-test ExecutionRunner stub to verify per-prompt scheduling."
        )
    )]
    prompt_id: &'a str,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "Recorded by unit-test ExecutionRunner stub to verify counterbalanced ordering."
        )
    )]
    ordering: &'a str,
    expected: ForwardExpectation<'a>,
}

trait ExecutionRunner {
    fn power_snapshot(&mut self) -> PowerSnapshot;
    fn run_arm(
        &mut self,
        invocation: &ArmInvocation<'_>,
        remaining_budget: Duration,
    ) -> ArmRunResult;

    fn compare_logits(
        &mut self,
        _left: &ArmRunRecord,
        _right: &ArmRunRecord,
        _deadline: Instant,
    ) -> Result<Option<logit_replay::Comparison>> {
        // Test stubs may have no actual artifact bytes; no numerical result
        // must be inferred from their synthetic digests.
        Ok(None)
    }
}

struct HostExecutionRunner;

impl ExecutionRunner for HostExecutionRunner {
    fn power_snapshot(&mut self) -> PowerSnapshot {
        parse_host_power_value(&crate::host_cpu::power_snapshot())
    }

    fn run_arm(
        &mut self,
        invocation: &ArmInvocation<'_>,
        remaining_budget: Duration,
    ) -> ArmRunResult {
        run_swift_process(invocation, remaining_budget)
    }

    fn compare_logits(
        &mut self,
        left: &ArmRunRecord,
        right: &ArmRunRecord,
        deadline: Instant,
    ) -> Result<Option<logit_replay::Comparison>> {
        logit_replay::compare_runs(
            &left.artifact_dir,
            &left.output.logit_digests,
            &right.artifact_dir,
            &right.output.logit_digests,
            deadline,
        )
        .map(Some)
    }
}

fn read_bounded_utf8(path: &Path, limit: u64, label: &str) -> Result<String> {
    let file = File::open(path).map_err(|err| format!("{label}: {err}"))?;
    let meta = file.metadata().map_err(|err| format!("{label}: {err}"))?;
    if meta.len() > limit {
        return Err(format!("{label} exceeded {limit} bytes."));
    }
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("{label}: {err}"))?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > limit {
        return Err(format!("{label} exceeded {limit} bytes."));
    }
    String::from_utf8(bytes).map_err(|err| format!("{label} is not valid UTF-8: {err}"))
}

fn parse_forward_stdout(
    stdout: &str,
    expected: &ForwardExpectation<'_>,
    wall_ms: f64,
) -> Result<ArmRunOutput> {
    let mut logit_digests = Vec::new();
    let mut graph_identity: Option<String> = None;
    let mut adapter_storage_bytes: Option<u64> = None;
    let mut adapter_execution_identity: Option<String> = None;
    let mut eval_ms_sum = 0.0_f64;
    let mut eval_ms_count = 0_usize;
    let mut rollback_state_parity: Option<bool> = None;
    let mut parity_observation_count = 0_usize;

    for line in stdout.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with('{') {
            continue;
        }
        let record = crate::strict_json::decode(trimmed.as_bytes())
            .map_err(|_| "Forward producer emitted malformed or ambiguous JSON.")?;
        if record["event"] == "forward-step" {
            let position = logit_digests.len();
            let token = expected
                .tokens
                .get(position)
                .ok_or("Surplus forward-step receipt.")?;
            if record["position"] != json!(position) || record["input_token"] != json!(token) {
                return Err(
                    "Forward-step position or input token differs from the scheduled sequence."
                        .into(),
                );
            }
            if record["backend_requested"] != expected.backend.as_str()
                || record["row_workers"] != json!(expected.row_workers)
            {
                return Err(
                    "Forward-step backend or row-worker count differs from the scheduled controls."
                        .into(),
                );
            }
            let id = record["identity"]
                .as_str()
                .ok_or("Missing forward-step graph identity.")?;
            require_nonempty_token(id, "forward-step identity")?;
            if graph_identity
                .as_deref()
                .is_some_and(|previous| previous != id)
            {
                return Err("Forward steps report inconsistent graph identities.".into());
            }
            graph_identity = Some(id.to_owned());
            if let Some(adapter) = &expected.adapter {
                let bytes = record["multiRankAdapterStorageBytes"]
                    .as_u64()
                    .filter(|&bytes| bytes > 0)
                    .ok_or("Missing positive runtime adapter storage byte count.")?;
                let identity = record["multiRankAdapterExecutionIdentity"]
                    .as_str()
                    .ok_or("Missing multi-rank adapter execution identity.")?;
                require_nonempty_token(identity, "forward-step adapter execution identity")?;
                if record["multiRankAdapterSha256"] != adapter.sha256
                    || record["multiRankAdapterScaleBits"] != adapter.scale_bits.as_str()
                    || record["multiRankAdapterExecutionMode"] != adapter.mode
                    || adapter_storage_bytes.is_some_and(|previous| previous != bytes)
                    || adapter_execution_identity
                        .as_deref()
                        .is_some_and(|previous| previous != identity)
                {
                    return Err("Forward-step adapter bytes, scale, mode or execution identity differs from its selected control.".into());
                }
                adapter_storage_bytes = Some(bytes);
                adapter_execution_identity = Some(identity.to_owned());
            } else if [
                "multiRankAdapterSha256",
                "multiRankAdapterScaleBits",
                "multiRankAdapterExecutionMode",
                "multiRankAdapterStorageBytes",
                "multiRankAdapterExecutionIdentity",
            ]
            .iter()
            .any(|field| !record[*field].is_null())
            {
                return Err("Adapter-free forward arm reports a loaded adapter.".into());
            }
            if let Some(ms) = record["evaluation_milliseconds"].as_f64()
                && ms.is_finite()
                && ms >= 0.0
            {
                eval_ms_sum += ms;
                eval_ms_count += 1;
            }
            let logits = &record["logits"];
            if record["logit_count"] != BONSAI_VOCAB_SIZE
                || logits["role"] != "logits-snapshot"
                || logits["name"] != format!("logits-{position}.f32le")
                || logits["bytes"] != BONSAI_LOGIT_BYTES
            {
                return Err("Forward-step logits snapshot geometry or canonical name differs from the active base.".into());
            }
            let digest = logits["sha256"]
                .as_str()
                .ok_or("Missing forward-step logits digest.")?;
            require_sha256(digest, "forward-step logits.sha256")?;
            logit_digests.push(digest.to_owned());
            if let Some(parity) = record["rollback_state_parity"].as_bool() {
                parity_observation_count += 1;
                rollback_state_parity = Some(rollback_state_parity.unwrap_or(true) && parity);
            }
        }
    }

    let forward_complete = logit_digests.len() == expected.tokens.len();
    let evaluation_ms =
        (eval_ms_count == expected.tokens.len() && eval_ms_count > 0).then_some(eval_ms_sum);
    if !forward_complete {
        return Err("Missing scheduled forward-step receipts.".into());
    }
    if rollback_state_parity == Some(true) && parity_observation_count != expected.tokens.len() {
        rollback_state_parity = None;
    }

    Ok(ArmRunOutput {
        latency_ms: wall_ms,
        evaluation_ms,
        peak_private_bytes: None,
        working_set_bytes: None,
        adapter_storage_bytes,
        graph_identity,
        logit_digests,
        forward_complete,
        rollback_state_parity,
        teardown_confirmed: None,
    })
}

fn verify_forward_artifacts(
    directory: &Path,
    output: &ArmRunOutput,
    deadline: Instant,
) -> Result<()> {
    for (position, digest) in output.logit_digests.iter().enumerate() {
        let path = directory.join(format!("logits-{position}.f32le"));
        let mut file = bonsai_artifacts::open_locked_file_sequential(&path)
            .map_err(|error| error.to_string())?;
        crate::identity::hash_reader_checked(
            &mut file,
            Some(BONSAI_LOGIT_BYTES),
            Some(digest),
            &mut || {
                if Instant::now() >= deadline {
                    return Err(
                        "Aggregate deadline expired during forward artifact verification.".into(),
                    );
                }
                crate::startup_cancel::checkpoint()
            },
        )?;
    }
    Ok(())
}

#[cfg(windows)]
fn run_swift_process(invocation: &ArmInvocation<'_>, remaining_budget: Duration) -> ArmRunResult {
    use bonsai_windows_process::{OwnedProcess, ProcessSpec};

    if remaining_budget.is_zero() {
        return Err(ArmRunFailure::new(
            "deadline-before-launch",
            "Aggregate weight-edit evaluation budget exhausted before arm launch.",
        ));
    }
    let spec = ProcessSpec {
        executable: invocation.executable.to_path_buf(),
        arguments: invocation.arguments.iter().map(OsString::from).collect(),
        working_directory: invocation.working_directory.to_path_buf(),
        stdout: invocation.stdout_path.to_path_buf(),
        stderr: invocation.stderr_path.to_path_buf(),
        memory_limit_bytes: invocation.memory_limit_bytes,
        active_process_limit: 1,
    };
    let started = Instant::now();
    let process = OwnedProcess::start(&spec)
        .map_err(|err| ArmRunFailure::new("process-start", err.to_string()))?;
    let mut peak_private_bytes: Option<u64> = None;
    let mut peak_working_set_bytes: Option<u64> = None;

    let wait_result: std::result::Result<u32, (&'static str, String)> = (|| loop {
        crate::startup_cancel::checkpoint().map_err(|err| ("cancelled", err))?;
        let elapsed = started.elapsed();
        if elapsed >= remaining_budget {
            return Err((
                "deadline-during-arm",
                format!(
                    "Arm '{}' exceeded remaining aggregate budget ({:.2}s).",
                    invocation.arm.as_str(),
                    remaining_budget.as_secs_f64()
                ),
            ));
        }
        let step = remaining_budget.saturating_sub(elapsed).min(POLL_INTERVAL);
        if let Some(code) = process.wait_for_exit(step).map_err(|err| {
            (
                "process-wait",
                format!("Waiting for arm '{}': {err}", invocation.arm.as_str()),
            )
        })? {
            if let Ok(mem) = process.memory_usage() {
                let priv_u64 = u64::try_from(mem.private_bytes).unwrap_or(u64::MAX);
                let ws_u64 = u64::try_from(mem.working_set_bytes).unwrap_or(u64::MAX);
                peak_private_bytes = Some(peak_private_bytes.unwrap_or(0).max(priv_u64));
                peak_working_set_bytes = Some(peak_working_set_bytes.unwrap_or(0).max(ws_u64));
            }
            return Ok(code);
        }
        if let Ok(mem) = process.memory_usage() {
            let priv_u64 = u64::try_from(mem.private_bytes).unwrap_or(u64::MAX);
            let ws_u64 = u64::try_from(mem.working_set_bytes).unwrap_or(u64::MAX);
            peak_private_bytes = Some(peak_private_bytes.unwrap_or(0).max(priv_u64));
            peak_working_set_bytes = Some(peak_working_set_bytes.unwrap_or(0).max(ws_u64));
        }
    })();

    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    let stop_result = process
        .stop(STOP_TIMEOUT.min(remaining_budget.saturating_sub(started.elapsed())))
        .map_err(|err| format!("Stopping arm '{}' Job: {err}", invocation.arm.as_str()));

    let failure = |stage, detail, exit_code, teardown_confirmed| ArmRunFailure {
        stage,
        detail,
        exit_code,
        teardown_confirmed: Some(teardown_confirmed),
        peak_private_bytes,
        working_set_bytes: peak_working_set_bytes,
    };
    let exit_code = match (wait_result, stop_result) {
        (Err((_, e)), Err(s)) => {
            return Err(failure(
                "process-teardown",
                format!("{e}; {s}"),
                None,
                false,
            ));
        }
        (Err((stage, e)), Ok(())) => return Err(failure(stage, e, None, true)),
        (Ok(code), Err(e)) => return Err(failure("process-teardown", e, Some(code), false)),
        (Ok(code), Ok(())) => code,
    };

    if exit_code != 0 {
        return Err(failure(
            "process-exit",
            format!("Nonzero exit code {exit_code}."),
            Some(exit_code),
            true,
        ));
    }
    let stdout = read_bounded_utf8(invocation.stdout_path, MAX_STDOUT_BYTES, "arm stdout")
        .map_err(|err| failure("stdout-intake", err, Some(exit_code), true))?;
    let mut parsed = parse_forward_stdout(&stdout, &invocation.expected, wall_ms)
        .map_err(|err| failure("forward-receipt", err, Some(exit_code), true))?;
    verify_forward_artifacts(
        invocation.working_directory,
        &parsed,
        started + remaining_budget,
    )
    .map_err(|err| failure("forward-artifact", err, Some(exit_code), true))?;
    parsed.peak_private_bytes = peak_private_bytes;
    parsed.working_set_bytes = peak_working_set_bytes;
    parsed.teardown_confirmed = Some(true);
    Ok(parsed)
}

#[cfg(not(windows))]
fn run_swift_process(invocation: &ArmInvocation<'_>, remaining_budget: Duration) -> ArmRunResult {
    use std::process::{Command, Stdio};

    if remaining_budget.is_zero() {
        return Err(ArmRunFailure::new(
            "deadline-before-launch",
            "Aggregate weight-edit evaluation budget exhausted before arm launch.",
        ));
    }
    let stdout_file = File::create(invocation.stdout_path)
        .map_err(|err| ArmRunFailure::new("stdout-create", err.to_string()))?;
    let stderr_file = File::create(invocation.stderr_path)
        .map_err(|err| ArmRunFailure::new("stderr-create", err.to_string()))?;

    let started = Instant::now();
    let mut child = Command::new(invocation.executable)
        .args(invocation.arguments)
        .current_dir(invocation.working_directory)
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .spawn()
        .map_err(|err| ArmRunFailure::new("process-start", err.to_string()))?;

    let status = loop {
        if let Err(cancel_err) = crate::startup_cancel::checkpoint() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ArmRunFailure::new("cancelled", cancel_err));
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(ArmRunFailure::new("process-wait", err.to_string()));
            }
        }
        let elapsed = started.elapsed();
        if elapsed >= remaining_budget {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ArmRunFailure::new(
                "deadline-during-arm",
                "Arm exceeded remaining aggregate budget.",
            ));
        }
        std::thread::sleep(remaining_budget.saturating_sub(elapsed).min(POLL_INTERVAL));
    };

    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    if !status.success() {
        let mut failure = ArmRunFailure::new("process-exit", status.to_string());
        failure.exit_code = status.code().and_then(|code| u32::try_from(code).ok());
        return Err(failure);
    }
    let stdout = read_bounded_utf8(invocation.stdout_path, MAX_STDOUT_BYTES, "arm stdout")
        .map_err(|err| ArmRunFailure::new("stdout-intake", err))?;
    let parsed = parse_forward_stdout(&stdout, &invocation.expected, wall_ms)
        .map_err(|err| ArmRunFailure::new("forward-receipt", err))?;
    verify_forward_artifacts(
        invocation.working_directory,
        &parsed,
        started + remaining_budget,
    )
    .map_err(|err| ArmRunFailure::new("forward-artifact", err))?;
    Ok(parsed)
}

fn validate_execute_paths_and_prompts(
    request: &ExecuteRequest,
    family: ComparisonFamily,
) -> Result<([&'static str; 2], f32, usize)> {
    let repr_flags = representation_prefix_args(request.weight_representation.as_deref())?;
    if let Some(workers) = request.row_workers
        && !(1..=18).contains(&workers)
    {
        return Err("rowWorkers must be in 1..=18.".into());
    }
    let scale = request.adapter_scale.unwrap_or(1.0_f32);
    if !scale.is_finite() || !(0.0..=2.0).contains(&scale) {
        return Err("adapterScale must be finite and in 0.0..=2.0.".into());
    }
    let memory_limit = request
        .memory_limit_bytes
        .unwrap_or(DEFAULT_MEMORY_LIMIT_BYTES);
    if memory_limit == 0 {
        return Err("memoryLimitBytes must be positive.".into());
    }

    // Zero compilation inside budget: require prebuilt swift_model_check executable.
    validate_existing_file(&request.swift_model_check_path, "swiftModelCheckPath")?;
    validate_existing_file(&request.model_path, "modelPath")?;
    validate_existing_dir(&request.evidence_directory, "evidenceDirectory")?;

    if let Some(parent) = &request.parent_adapter_path {
        validate_existing_file(parent, "parentAdapterPath")?;
    }
    if let Some(candidate) = &request.candidate_adapter_path {
        validate_existing_file(candidate, "candidateAdapterPath")?;
    }
    if let Some(plan) = &request.compacted_ffn_plan_path {
        validate_existing_file(plan, "compactedFfnPlanPath")?;
    }
    if let Some(comp) = &request.ffn_compensation_path {
        validate_existing_file(comp, "ffnCompensationPath")?;
    }

    match family {
        ComparisonFamily::W2WeightEdit => {
            if request.parent_adapter_path.is_none() {
                return Err("W2 original-dense requires parentAdapterPath.".into());
            }
            if request.candidate_adapter_path.is_none() {
                return Err(
                    "W2 weight-edit execution requires candidateAdapterPath for edited-dense and edited-sparse arms.".into(),
                );
            }
            if request.compacted_ffn_plan_path.is_some() || request.ffn_compensation_path.is_some()
            {
                return Err(
                    "W2 weight-edit execution does not accept compactedFfnPlanPath or ffnCompensationPath.".into(),
                );
            }
        }
        ComparisonFamily::W8OmittedFfn => {
            if request.compacted_ffn_plan_path.is_none() {
                return Err(
                    "W8 omitted-FFN execution requires compactedFfnPlanPath for omitted and compensated arms.".into(),
                );
            }
            if request.ffn_compensation_path.is_none() {
                return Err(
                    "W8 omitted-FFN execution requires ffnCompensationPath for compensated arm."
                        .into(),
                );
            }
            if request.candidate_adapter_path.is_some() {
                return Err(
                    "W8 omitted-FFN execution does not accept candidateAdapterPath.".into(),
                );
            }
        }
    }

    if request.prompts.is_empty() || request.prompts.len() > MAX_PROMPTS {
        return Err(format!("prompts must contain 1..={MAX_PROMPTS} entries."));
    }
    let mut seen_prompt_ids = BTreeSet::new();
    for prompt in &request.prompts {
        require_nonempty_token(&prompt.prompt_id, "prompt.promptId")?;
        if !seen_prompt_ids.insert(prompt.prompt_id.as_str()) {
            return Err(format!("Duplicate promptId '{}'.", prompt.prompt_id));
        }
        require_nonempty_token(&prompt.category, "prompt.category")?;
        require_nonempty_token(&prompt.group_id, "prompt.groupId")?;
        if prompt.token_ids.is_empty() || prompt.token_ids.len() > MAX_FORWARD_TOKENS {
            return Err(format!(
                "Prompt '{}' tokenIds must contain 1..={MAX_FORWARD_TOKENS} token IDs.",
                prompt.prompt_id
            ));
        }
        if prompt.token_ids.iter().any(|&tok| tok >= BONSAI_VOCAB_SIZE) {
            return Err(format!(
                "Prompt '{}' contains out-of-range token ID (>= {BONSAI_VOCAB_SIZE}).",
                prompt.prompt_id
            ));
        }
        for rating in &prompt.rubric_ratings {
            require_nonempty_token(&rating.dimension, "rubric.dimension")?;
            if rating.baseline_score > RUBRIC_CEILING || rating.candidate_score > RUBRIC_CEILING {
                return Err("Rubric scores must be in 0..=4.".into());
            }
        }
    }

    Ok((repr_flags, scale, memory_limit))
}

// The checked paths are reopened by the child. On the target OS, retain
// deny-write/delete handles for every input and its ancestors until teardown.
#[cfg(windows)]
type InputGuard = bonsai_artifacts::VerifiedFile;
#[cfg(not(windows))]
type InputGuard = File;

fn verify_input(path: &Path, digest: &str, deadline: Instant) -> Result<InputGuard> {
    let bytes = path.metadata().map_err(|err| err.to_string())?.len();
    let checkpoint = || {
        if Instant::now() >= deadline {
            return Err("Aggregate deadline expired during weight-edit intake.".into());
        }
        crate::startup_cancel::checkpoint()
    };
    #[cfg(windows)]
    {
        let guard = InputGuard::verify_with(path, bytes, digest, || {
            checkpoint().map_err(|_| bonsai_artifacts::ArtifactError::Cancelled)
        })
        .map_err(|err| err.to_string())?;
        checkpoint()?;
        Ok(guard)
    }
    #[cfg(not(windows))]
    {
        let mut file =
            bonsai_artifacts::open_locked_file_sequential(path).map_err(|err| err.to_string())?;
        let mut checkpoint = checkpoint;
        crate::identity::hash_reader_checked(
            &mut file,
            Some(bytes),
            Some(digest),
            &mut checkpoint,
        )?;
        Ok(file)
    }
}

fn verify_execute_inputs(
    request: &ExecuteRequest,
    family: ComparisonFamily,
    deadline: Instant,
) -> Result<Vec<InputGuard>> {
    let pins = &request.pins;
    let checker = pins
        .checker_sha256
        .as_deref()
        .ok_or("Native execute requires pins.checkerSha256 for the prebuilt checker.")?;
    let mut files = vec![
        (
            "swiftModelCheckPath",
            request.swift_model_check_path.as_path(),
            checker,
        ),
        (
            "modelPath",
            request.model_path.as_path(),
            pins.base_sha256.as_str(),
        ),
    ];
    match family {
        ComparisonFamily::W2WeightEdit => {
            files.push((
                "parentAdapterPath",
                request
                    .parent_adapter_path
                    .as_deref()
                    .ok_or("Missing W2 parent adapter.")?,
                &pins.parent_sha256,
            ));
            files.push((
                "candidateAdapterPath",
                request
                    .candidate_adapter_path
                    .as_deref()
                    .ok_or("Missing W2 candidate adapter.")?,
                &pins.candidate_sha256,
            ));
        }
        ComparisonFamily::W8OmittedFfn => {
            files.push((
                "compactedFfnPlanPath",
                request
                    .compacted_ffn_plan_path
                    .as_deref()
                    .ok_or("Missing W8 compaction plan.")?,
                &pins.parent_sha256,
            ));
            files.push((
                "ffnCompensationPath",
                request
                    .ffn_compensation_path
                    .as_deref()
                    .ok_or("Missing W8 compensation.")?,
                &pins.candidate_sha256,
            ));
            match (
                request.parent_adapter_path.as_deref(),
                pins.common_adapter_sha256.as_deref(),
            ) {
                (Some(path), Some(digest)) => files.push(("parentAdapterPath", path, digest)),
                (None, None) => {}
                _ => {
                    return Err(
                        "W8 requires parentAdapterPath and commonAdapterSha256 together.".into(),
                    );
                }
            }
        }
    }
    files
        .into_iter()
        .map(|(label, path, digest)| {
            verify_input(path, digest, deadline).map_err(|err| format!("{label}: {err}"))
        })
        .collect()
}

fn build_arm_arguments(
    request: &ExecuteRequest,
    arm: ArmKind,
    repr_flags: [&'static str; 2],
    scale: f32,
    arm_evidence_dir: &Path,
    token_ids: &[u32],
) -> Result<(Vec<String>, Vec<&'static str>)> {
    let mut args = vec![repr_flags[0].to_owned(), repr_flags[1].to_owned()];
    let mut flag_names: Vec<&'static str> = Vec::new();
    if let Some(workers) = request.row_workers {
        args.push("--row-workers".into());
        args.push(workers.to_string());
    }

    let push_adapter = |args: &mut Vec<String>, flag_names: &mut Vec<&'static str>, path: &Path| {
        args.push("--multi-rank-adapter".into());
        args.push(format!("{}:{scale}", path.display()));
        flag_names.push("--multi-rank-adapter");
    };

    match arm {
        ArmKind::OriginalDense | ArmKind::Original => {
            if let Some(parent) = &request.parent_adapter_path {
                push_adapter(&mut args, &mut flag_names, parent);
            }
        }
        ArmKind::EditedDense => {
            let candidate = request
                .candidate_adapter_path
                .as_ref()
                .ok_or("Missing candidateAdapterPath for edited-dense.")?;
            push_adapter(&mut args, &mut flag_names, candidate);
        }
        ArmKind::EditedSparse => {
            let candidate = request
                .candidate_adapter_path
                .as_ref()
                .ok_or("Missing candidateAdapterPath for edited-sparse.")?;
            push_adapter(&mut args, &mut flag_names, candidate);
            args.push("--multi-rank-adapter-sparse-a".into());
            flag_names.push("--multi-rank-adapter-sparse-a");
        }
        ArmKind::Omitted => {
            if let Some(parent) = &request.parent_adapter_path {
                push_adapter(&mut args, &mut flag_names, parent);
            }
            let plan = request
                .compacted_ffn_plan_path
                .as_ref()
                .ok_or("Missing compactedFfnPlanPath for omitted arm.")?;
            args.push("--compacted-ffn-plan".into());
            args.push(plan.display().to_string());
            flag_names.push("--compacted-ffn-plan");
        }
        ArmKind::Compensated => {
            if let Some(parent) = &request.parent_adapter_path {
                push_adapter(&mut args, &mut flag_names, parent);
            }
            let plan = request
                .compacted_ffn_plan_path
                .as_ref()
                .ok_or("Missing compactedFfnPlanPath for compensated arm.")?;
            let comp = request
                .ffn_compensation_path
                .as_ref()
                .ok_or("Missing ffnCompensationPath for compensated arm.")?;
            args.push("--compacted-ffn-plan".into());
            args.push(plan.display().to_string());
            flag_names.push("--compacted-ffn-plan");
            args.push("--ffn-compensation".into());
            args.push(comp.display().to_string());
            flag_names.push("--ffn-compensation");
        }
    }

    let tokens_csv = token_ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    args.push("forward".into());
    args.push(request.model_path.display().to_string());
    args.push(arm_evidence_dir.display().to_string());
    args.push(request.backend.as_str().into());
    args.push(tokens_csv);

    Ok((args, flag_names))
}

fn schedule_for_ordering(arms: &[ArmKind], ordering: &str) -> Result<Vec<ArmKind>> {
    match ordering {
        "AB" => Ok(vec![arms[0], arms[1], arms[2]]),
        "BA" => Ok(vec![arms[2], arms[1], arms[0]]),
        other if other.len() == 3 => {
            let mut out = Vec::with_capacity(3);
            for ch in other.bytes() {
                let arm = match ch {
                    b'A' => arms[0],
                    b'B' => arms[1],
                    b'C' => arms[2],
                    _ => return Err(format!("Unsupported ordering symbol in '{ordering}'.")),
                };
                out.push(arm);
            }
            Ok(out)
        }
        _ => Err(format!("Unsupported ordering token '{ordering}'.")),
    }
}

/// Bind the actual teacher-forced inputs and effective controls independently of
/// the held-out quality plan. The latter does not contain token IDs.
fn diagnostic_declaration(
    request: &ExecuteRequest,
    plan_sha256: &str,
    representation: [&str; 2],
    scale: f32,
    memory_limit: usize,
) -> Result<(String, Vec<String>)> {
    let prompt_digests = request
        .prompts
        .iter()
        .map(|prompt| {
            let bytes = serde_json::to_vec(&json!({
                "promptId": prompt.prompt_id,
                "category": prompt.category,
                "groupId": prompt.group_id,
                "tokenIds": prompt.token_ids,
            }))
            .map_err(|err| err.to_string())?;
            hash_domain_bytes(b"bonsai-weight-edit-diagnostic-prompt-v1\0", &bytes)
        })
        .collect::<Result<Vec<_>>>()?;
    let body = serde_json::to_vec(&json!({
        "planSha256": plan_sha256,
        "representationFlags": representation,
        "backend": request.backend,
        "rowWorkers": request.row_workers.unwrap_or(1),
        "adapterScaleBits": scale.to_bits(),
        "memoryLimitBytes": memory_limit,
        "promptSha256s": prompt_digests,
        "cachePolicy": "fresh-process-per-arm",
    }))
    .map_err(|err| err.to_string())?;
    Ok((
        hash_domain_bytes(b"bonsai-weight-edit-diagnostic-execution-v1\0", &body)?,
        prompt_digests,
    ))
}

struct ArmRunRecord {
    prompt_idx: usize,
    ordering_idx: usize,
    arm: ArmKind,
    power_before: PowerSnapshot,
    power_after: PowerSnapshot,
    output: ArmRunOutput,
    cli_flags: Vec<&'static str>,
    combined_logit_digest: String,
    artifact_dir: PathBuf,
}

fn invocation_receipt(
    record: &ArmRunRecord,
    request: &ExecuteRequest,
    prompt_sha256s: &[String],
) -> Value {
    json!({
        "promptSha256": prompt_sha256s[record.prompt_idx],
        "ordering": request.pair_orderings[record.ordering_idx],
        "repeatIndex": record.ordering_idx,
        "arm": record.arm,
        "powerBefore": record.power_before,
        "powerAfter": record.power_after,
        "latencyMs": record.output.latency_ms,
        "evaluationMs": record.output.evaluation_ms,
        "peakPrivateBytes": record.output.peak_private_bytes,
        "workingSetBytes": record.output.working_set_bytes,
        "runtimeAdapterStorageBytes": record.output.adapter_storage_bytes,
        "graphIdentity": record.output.graph_identity,
        "forwardComplete": record.output.forward_complete,
        "rollbackStateParity": record.output.rollback_state_parity,
        "teardownConfirmed": record.output.teardown_confirmed,
        "forwardLogitsSha256": record.combined_logit_digest,
        "stepLogitsSha256s": record.output.logit_digests,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Keep the original declaration, observations and failure identity together."
)]
fn incomplete_execution_receipt(
    request: &ExecuteRequest,
    validated: &ValidatedPlan,
    execution_sha256: &str,
    prompt_sha256s: &[String],
    started: Instant,
    power: AggregatePower,
    records: &[ArmRunRecord],
    failure_stage: &'static str,
    failure: Value,
) -> Value {
    let scheduled_count = request.prompts.len() * request.pair_orderings.len() * request.arms.len();
    json!({
        "schemaVersion": SCHEMA_VERSION,
        "kind": "bonsai-weight-edit-eval-verdict",
        "decision": "ineligible",
        "comparisonFamily": validated.family,
        "planSha256": validated.plan_sha256,
        "eligible": false,
        "promotionQualified": false,
        "eligibilityReasons": ["Teacher-forced diagnostic schedule incomplete; no advancement verdict."],
        "power": {"matched": false, "aggregateBefore": power.before, "aggregateAfter": power.after,
            "reasons": ["Incomplete schedule cannot qualify matched power."]},
        "quality": {"passed": false},
        "benefit": {"latencyPathPassed": false, "capacityPathPassed": false},
        "execution": {
            "status": "incomplete",
            "failureStage": failure_stage,
            "failedInvocation": failure,
            "evidenceKind": "teacher-forced-forward",
            "executionDeclarationSha256": execution_sha256,
            "promptSha256s": prompt_sha256s,
            "cachePolicy": "fresh-process-per-arm",
            "backend": request.backend,
            "rowWorkers": request.row_workers.unwrap_or(1),
            "weightRepresentation": request.weight_representation.as_deref().unwrap_or("pq2"),
            "pairOrderings": request.pair_orderings,
            "aggregateDeadlineSeconds": validated.deadline_seconds,
            "deadlineExpired": started.elapsed() >= Duration::from_secs(validated.deadline_seconds),
            "elapsedMs": started.elapsed().as_secs_f64() * 1000.0,
            "scheduledInvocations": scheduled_count,
            "completedInvocations": records.len(),
            "verifiedInputPins": request.pins,
            "invocations": records.iter().map(|r| invocation_receipt(r, request, prompt_sha256s))
                .collect::<Vec<_>>(),
            "pathFree": true,
        },
        "pathFree": true,
    })
}

fn aggregate_arm_power(runs: &[&ArmRunRecord]) -> (PowerSnapshot, PowerSnapshot) {
    let first = runs[0].power_before;
    let last = runs[runs.len() - 1].power_after;
    for run in runs {
        for snap in [run.power_before, run.power_after] {
            if snap.ac_status == AcStatus::Unknown {
                return (
                    PowerSnapshot {
                        ac_status: AcStatus::Unknown,
                        battery_saver: snap.battery_saver,
                        charge_percent: snap.charge_percent,
                    },
                    last,
                );
            }
            if snap.ac_status != first.ac_status || snap.battery_saver != first.battery_saver {
                return (first, snap);
            }
        }
    }
    (first, last)
}

/// A negative observation is decisive, but an unobserved result is not a pass.
/// Caller declarations can veto a pass; they cannot fill missing producer
/// observations or override a negative producer observation.
fn observed_parity(
    observations: impl IntoIterator<Item = Option<bool>>,
    declaration: Option<bool>,
) -> Option<bool> {
    let mut observed = false;
    let mut complete = true;
    if declaration == Some(false) {
        return Some(false);
    }
    for observation in observations {
        observed = true;
        match observation {
            Some(false) => return Some(false),
            Some(true) => {}
            None => complete = false,
        }
    }
    (observed && complete).then_some(true)
}

fn aggregate_arms(
    request: &ExecuteRequest,
    records: &[ArmRunRecord],
) -> Result<(Vec<ArmObservation>, Vec<Value>)> {
    let mut observations = Vec::with_capacity(request.arms.len());
    let mut exec_summaries = Vec::with_capacity(request.arms.len());

    for &arm in &request.arms {
        let arm_runs: Vec<&ArmRunRecord> = records.iter().filter(|r| r.arm == arm).collect();
        if arm_runs.is_empty() {
            return Err(format!(
                "Scheduled execution produced zero runs for arm '{}'.",
                arm.as_str()
            ));
        }

        let mut graph_identity: Option<String> = None;
        for run in &arm_runs {
            if let Some(id) = &run.output.graph_identity {
                if let Some(prev) = &graph_identity
                    && prev != id
                {
                    return Err(format!(
                        "Arm '{}' reported inconsistent graphIdentity across repeated runs.",
                        arm.as_str()
                    ));
                }
                graph_identity = Some(id.clone());
            }
        }
        let (power_before, power_after) = aggregate_arm_power(&arm_runs);
        let latencies: Vec<f64> = arm_runs.iter().map(|r| r.output.latency_ms).collect();
        let evaluation_latencies: Vec<f64> = arm_runs
            .iter()
            .filter_map(|r| r.output.evaluation_ms)
            .collect();
        let warm_latencies: Vec<f64> = arm_runs
            .iter()
            .map(|r| r.output.evaluation_ms.unwrap_or(r.output.latency_ms))
            .collect();
        let warm_request_ms = median_f64(&warm_latencies);
        let cold_startups: Vec<f64> = arm_runs
            .iter()
            .filter_map(|r| {
                r.output
                    .evaluation_ms
                    .map(|eval_ms| (r.output.latency_ms - eval_ms).max(0.0))
            })
            .collect();
        let cold_startup_ms = median_f64(&cold_startups);
        let peak_private_bytes = arm_runs
            .iter()
            .filter_map(|r| r.output.peak_private_bytes)
            .max();
        let working_set_bytes = arm_runs
            .iter()
            .filter_map(|r| r.output.working_set_bytes)
            .max();
        let adapter_storage_bytes = arm_runs[0].output.adapter_storage_bytes;
        if arm_runs
            .iter()
            .any(|r| r.output.adapter_storage_bytes != adapter_storage_bytes)
        {
            return Err(format!(
                "Arm '{}' reported inconsistent adapter storage across repeated runs.",
                arm.as_str()
            ));
        }

        let rollback_state_parity = observed_parity(
            arm_runs.iter().map(|r| r.output.rollback_state_parity),
            request.arm_rollback_parity.get(&arm).copied(),
        );

        let numerical_check = request.arm_numerical_checks.get(&arm).copied();

        observations.push(ArmObservation {
            arm,
            graph_identity: graph_identity.clone(),
            power_before,
            power_after,
            cold_startup_ms,
            warm_request_ms,
            peak_private_bytes,
            working_set_bytes,
            factor_payload_bytes: None,
            gguf_bytes: None,
            rollback_state_parity,
            numerical_check,
        });

        let step_digests: Vec<&str> = arm_runs
            .iter()
            .flat_map(|r| r.output.logit_digests.iter().map(String::as_str))
            .collect();
        let run_digests: Vec<&str> = arm_runs
            .iter()
            .map(|r| r.combined_logit_digest.as_str())
            .collect();
        exec_summaries.push(json!({
            "arm": arm,
            "runCount": arm_runs.len(),
            "completedForwardRuns": arm_runs.iter().filter(|r| r.output.forward_complete).count(),
            "latenciesMs": latencies,
            "evaluationLatenciesMs": evaluation_latencies,
            "medianLatencyMs": warm_request_ms,
            "peakPrivateBytes": peak_private_bytes,
            "workingSetBytes": working_set_bytes,
            "runtimeAdapterStorageBytes": adapter_storage_bytes,
            "graphIdentity": graph_identity,
            "cliFlags": arm_runs[0].cli_flags,
            "runLogitDigests": run_digests,
            "stepLogitDigestCount": step_digests.len(),
        }));
    }

    Ok((observations, exec_summaries))
}

fn run_execute(request: ExecuteRequest) -> Result<Value> {
    let mut runner = HostExecutionRunner;
    run_execute_with_runner(request, &mut runner)
}

#[expect(
    clippy::too_many_lines,
    reason = "Orchestrates preflight validation, bounded scheduled arm execution, deduplication, and scoring in one auditable flow."
)]
fn run_execute_with_runner(
    request: ExecuteRequest,
    runner: &mut dyn ExecutionRunner,
) -> Result<Value> {
    let started = Instant::now();
    let aggregate_before = runner.power_snapshot();
    let validated = validate_plan_core(
        request.schema_version,
        request.comparison_family,
        &request.pins,
        &request.arms,
        request.ordering_mode,
        &request.pair_orderings,
        request.aggregate_deadline_seconds,
        request.deadline_reason.as_deref(),
        &request.splits,
        &request.graph_identities,
        request.numerical_tolerances.as_ref(),
        "execute",
    )?;
    let (repr_flags, scale, memory_limit) =
        validate_execute_paths_and_prompts(&request, validated.family)?;
    let (execution_sha256, prompt_sha256s) = diagnostic_declaration(
        &request,
        &validated.plan_sha256,
        repr_flags,
        scale,
        memory_limit,
    )?;

    let total_budget = Duration::from_secs(validated.deadline_seconds);
    let deadline = started + total_budget;
    let input_guards = verify_execute_inputs(&request, validated.family, deadline)?;

    let mut records: Vec<ArmRunRecord> = Vec::new();
    let mut execution_failure = None;
    'workload: for (prompt_idx, prompt) in request.prompts.iter().enumerate() {
        for (ordering_idx, ordering) in request.pair_orderings.iter().enumerate() {
            let sequence = schedule_for_ordering(&request.arms, ordering)?;
            for (step_idx, arm) in sequence.into_iter().enumerate() {
                let failure_invocation = |stage: &'static str| {
                    json!({
                        "promptSha256": prompt_sha256s[prompt_idx],
                        "ordering": ordering,
                        "repeatIndex": ordering_idx,
                        "arm": arm,
                        "failureStage": stage,
                    })
                };
                let elapsed = started.elapsed();
                if elapsed >= total_budget {
                    execution_failure = Some((
                        "deadline-before-arm",
                        failure_invocation("deadline-before-arm"),
                    ));
                    break 'workload;
                }
                let arm_dir = request.evidence_directory.join(format!(
                    "p{prompt_idx:02}-o{ordering_idx:02}-s{step_idx}-{}",
                    arm.as_str()
                ));
                if let Err(err) = fs::create_dir(&arm_dir) {
                    let mut failed = failure_invocation("evidence-directory");
                    failed["detailSha256"] =
                        json!(crate::identity::sha256(err.to_string().as_bytes()));
                    execution_failure = Some(("evidence-directory", failed));
                    break 'workload;
                }
                let (args, cli_flags) = match build_arm_arguments(
                    &request,
                    arm,
                    repr_flags,
                    scale,
                    &arm_dir,
                    &prompt.token_ids,
                ) {
                    Ok(value) => value,
                    Err(err) => {
                        let mut failed = failure_invocation("arm-arguments");
                        failed["detailSha256"] = json!(crate::identity::sha256(err.as_bytes()));
                        execution_failure = Some(("arm-arguments", failed));
                        break 'workload;
                    }
                };
                let stdout_path = arm_dir.join("stdout.txt");
                let stderr_path = arm_dir.join("stderr.txt");
                let invocation = ArmInvocation {
                    executable: &request.swift_model_check_path,
                    arguments: &args,
                    working_directory: &arm_dir,
                    stdout_path: &stdout_path,
                    stderr_path: &stderr_path,
                    memory_limit_bytes: memory_limit,
                    arm,
                    prompt_id: &prompt.prompt_id,
                    ordering,
                    expected: forward_expectation(&request, arm, scale, &prompt.token_ids),
                };
                let power_before = runner.power_snapshot();
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    let mut failed = failure_invocation("deadline-before-launch");
                    failed["powerBefore"] = json!(power_before);
                    failed["powerAfter"] = json!(runner.power_snapshot());
                    execution_failure = Some(("deadline-before-launch", failed));
                    break 'workload;
                }
                let arm_started = Instant::now();
                let output = runner.run_arm(&invocation, remaining);
                let power_after = runner.power_snapshot();
                let output = match output {
                    Ok(output) => output,
                    Err(failure) => {
                        let mut failed = failure_invocation(failure.stage);
                        failed["powerBefore"] = json!(power_before);
                        failed["powerAfter"] = json!(power_after);
                        failed["elapsedMs"] = json!(arm_started.elapsed().as_secs_f64() * 1000.0);
                        failed["exitCode"] = json!(failure.exit_code);
                        failed["teardownConfirmed"] = json!(failure.teardown_confirmed);
                        failed["peakPrivateBytes"] = json!(failure.peak_private_bytes);
                        failed["workingSetBytes"] = json!(failure.working_set_bytes);
                        failed["detailSha256"] =
                            json!(crate::identity::sha256(failure.detail.as_bytes()));
                        execution_failure = Some((failure.stage, failed));
                        break 'workload;
                    }
                };
                let joined_digests = output.logit_digests.join("\n");
                let combined_logit_digest = hash_domain_bytes(
                    b"bonsai-weight-edit-forward-logits-v1\0",
                    joined_digests.as_bytes(),
                )?;
                let record = ArmRunRecord {
                    prompt_idx,
                    ordering_idx,
                    arm,
                    power_before,
                    power_after,
                    output,
                    cli_flags,
                    combined_logit_digest,
                    artifact_dir: arm_dir,
                };
                let failure = if Instant::now() >= deadline {
                    Some("deadline-during-arm")
                } else if request
                    .graph_identities
                    .get(arm.as_str())
                    .is_some_and(|expected| record.output.graph_identity.as_ref() != Some(expected))
                {
                    Some("graph-identity")
                } else {
                    None
                };
                if let Some(stage) = failure {
                    let mut failed = invocation_receipt(&record, &request, &prompt_sha256s);
                    failed["failureStage"] = json!(stage);
                    execution_failure = Some((stage, failed));
                    break 'workload;
                }
                records.push(record);
            }
        }
    }

    if let Some((stage, failure)) = execution_failure {
        drop(input_guards);
        let power = AggregatePower {
            before: aggregate_before,
            after: runner.power_snapshot(),
        };
        return Ok(incomplete_execution_receipt(
            &request,
            &validated,
            &execution_sha256,
            &prompt_sha256s,
            started,
            power,
            &records,
            stage,
            failure,
        ));
    }
    let (arm_observations, arm_exec_summaries) = match aggregate_arms(&request, &records) {
        Ok(value) => value,
        Err(err) => {
            drop(input_guards);
            let power = AggregatePower {
                before: aggregate_before,
                after: runner.power_snapshot(),
            };
            return Ok(incomplete_execution_receipt(
                &request,
                &validated,
                &execution_sha256,
                &prompt_sha256s,
                started,
                power,
                &records,
                "aggregate-arms",
                json!({"detailSha256":crate::identity::sha256(err.as_bytes())}),
            ));
        }
    };

    let baseline_arm = request.arms[0];
    let middle_arm = request.arms[1];
    let candidate_arm = request.arms[2];
    let mut pairs = Vec::with_capacity(request.prompts.len() * request.pair_orderings.len());
    let mut intermediate_pair_diagnostics = Vec::new();
    let mut middle_vs_candidate_digest_matches = 0_usize;
    let mut middle_vs_candidate_digest_total = 0_usize;

    let find_run = |p_idx: usize, o_idx: usize, target_arm: ArmKind| -> Result<&ArmRunRecord> {
        records
            .iter()
            .find(|r| r.prompt_idx == p_idx && r.ordering_idx == o_idx && r.arm == target_arm)
            .ok_or_else(|| {
                format!(
                    "Missing recorded run for prompt index {p_idx}, ordering index {o_idx}, arm '{}'.",
                    target_arm.as_str()
                )
            })
    };

    for (prompt_idx, prompt) in request.prompts.iter().enumerate() {
        for (ordering_idx, ordering) in request.pair_orderings.iter().enumerate() {
            let base = find_run(prompt_idx, ordering_idx, baseline_arm)?;
            let mid = find_run(prompt_idx, ordering_idx, middle_arm)?;
            let cand = find_run(prompt_idx, ordering_idx, candidate_arm)?;
            let pair_id = format!(
                "{}-{}-r{}",
                prompt.prompt_id,
                ordering.to_ascii_lowercase(),
                ordering_idx + 1
            );

            if !mid.output.logit_digests.is_empty() && !cand.output.logit_digests.is_empty() {
                middle_vs_candidate_digest_total += 1;
                if mid.combined_logit_digest == cand.combined_logit_digest {
                    middle_vs_candidate_digest_matches += 1;
                }
            }

            let pair_rollback = observed_parity(
                [
                    base.output.rollback_state_parity,
                    mid.output.rollback_state_parity,
                    cand.output.rollback_state_parity,
                ],
                prompt.rollback_parity,
            );
            let comparisons = (|| {
                Ok::<_, String>((
                    runner.compare_logits(base, mid, deadline)?,
                    runner.compare_logits(mid, cand, deadline)?,
                ))
            })();
            let (weight_comparison, execution_comparison) = match comparisons {
                Ok(value) => value,
                Err(error) => {
                    drop(input_guards);
                    let power = AggregatePower {
                        before: aggregate_before,
                        after: runner.power_snapshot(),
                    };
                    return Ok(incomplete_execution_receipt(
                        &request,
                        &validated,
                        &execution_sha256,
                        &prompt_sha256s,
                        started,
                        power,
                        &records,
                        "logit-comparison",
                        json!({
                            "pairId": pair_id,
                            "detailSha256": crate::identity::sha256(error.as_bytes()),
                        }),
                    ));
                }
            };

            pairs.push(PairedObservation {
                pair_id: pair_id.clone(),
                ordering: ordering.clone(),
                category: prompt.category.clone(),
                group_id: prompt.group_id.clone(),
                task_sha256: None,
                baseline_capture_sha256: None,
                candidate_capture_sha256: None,
                baseline_answer_sha256: None,
                candidate_answer_sha256: None,
                review_sha256: None,
                baseline_review_evidence: None,
                candidate_review_evidence: None,
                middle_control: None,
                baseline_arm,
                candidate_arm,
                baseline_power_before: Some(base.power_before),
                baseline_power_after: Some(base.power_after),
                candidate_power_before: Some(cand.power_before),
                candidate_power_after: Some(cand.power_after),
                baseline_latency_ms: Some(
                    base.output.evaluation_ms.unwrap_or(base.output.latency_ms),
                ),
                candidate_latency_ms: Some(
                    cand.output.evaluation_ms.unwrap_or(cand.output.latency_ms),
                ),
                baseline_peak_private_bytes: base.output.peak_private_bytes,
                candidate_peak_private_bytes: cand.output.peak_private_bytes,
                baseline_working_set_bytes: base.output.working_set_bytes,
                candidate_working_set_bytes: cand.output.working_set_bytes,
                baseline_complete: false,
                candidate_complete: false,
                mandatory_checks_passed: prompt.mandatory_checks_passed,
                objective_baseline_passed: prompt.objective_baseline_passed,
                objective_candidate_passed: prompt.objective_candidate_passed,
                rubric_ratings: prompt.rubric_ratings.clone(),
                rollback_parity: pair_rollback,
                numerical_tolerance_passed: prompt.numerical_tolerance_passed,
            });

            intermediate_pair_diagnostics.push(json!({
                "pairId": pair_id,
                "ordering": ordering,
                "baselineVsMiddle": {
                    "baselineArm": baseline_arm,
                    "candidateArm": middle_arm,
                    "latencyRatio": (base.output.latency_ms > 0.0).then_some(mid.output.latency_ms / base.output.latency_ms),
                    "logitDigestMatched": base.combined_logit_digest == mid.combined_logit_digest,
                    "logitComparison": weight_comparison,
                },
                "middleVsCandidate": {
                    "baselineArm": middle_arm,
                    "candidateArm": candidate_arm,
                    "latencyRatio": (mid.output.latency_ms > 0.0).then_some(cand.output.latency_ms / mid.output.latency_ms),
                    "logitDigestMatched": mid.combined_logit_digest == cand.combined_logit_digest,
                    "logitComparison": execution_comparison,
                    "logitToleranceVerdict": execution_comparison.as_ref().and_then(|comparison| comparison.within_tolerances(request.numerical_tolerances)),
                },
            }));
        }
    }

    drop(input_guards);
    let aggregate_after = runner.power_snapshot();
    let score_request = ScoreRequest {
        schema_version: SCHEMA_VERSION,
        plan_sha256: Some(validated.plan_sha256.clone()),
        expected_observations_sha256: None,
        source_replay: None,
        frozen_plan: None,
        comparison_family: Some(validated.family),
        infrastructure_valid: Some(true),
        aggregate_power: AggregatePower {
            before: aggregate_before,
            after: aggregate_after,
        },
        arms: arm_observations,
        pairs,
        numerical_tolerances: request.numerical_tolerances,
    };

    let mut receipt = run_score(
        score_request,
        vec!["Teacher-forced forward diagnostics cannot supply complete answers or useful-answer latency.".into()],
    )?;
    receipt["execution"] = json!({
        "status": "completed",
        "evidenceKind": "teacher-forced-forward",
        "executionDeclarationSha256": execution_sha256,
        "promptSha256s": prompt_sha256s,
        "cachePolicy": "fresh-process-per-arm",
        "backend": request.backend,
        "rowWorkers": request.row_workers.unwrap_or(1),
        "weightRepresentation": request.weight_representation.as_deref().unwrap_or("pq2"),
        "orderingMode": request.ordering_mode,
        "pairOrderings": request.pair_orderings,
        "aggregateDeadlineSeconds": validated.deadline_seconds,
        "elapsedMs": started.elapsed().as_secs_f64() * 1000.0,
        "verifiedInputPins": {
            "checkerSha256": request.pins.checker_sha256,
            "baseSha256": request.pins.base_sha256,
            "parentSha256": request.pins.parent_sha256,
            "candidateSha256": request.pins.candidate_sha256,
            "commonAdapterSha256": request.pins.common_adapter_sha256,
        },
        "scheduledInvocations": records.len(),
        "completedInvocations": records.len(),
        // Preserve the individual observations for the middle control as well
        // as the end-to-end pair. Arm summary endpoints alone can hide a
        // power change between individual invocations.
        "invocations": records.iter().map(|r| invocation_receipt(r, &request, &prompt_sha256s))
            .collect::<Vec<_>>(),
        "promptCount": request.prompts.len(),
        "arms": arm_exec_summaries,
        "intermediatePairDiagnostics": intermediate_pair_diagnostics,
        "middleVsCandidateLogitDigestMatches": middle_vs_candidate_digest_matches,
        "middleVsCandidateLogitDigestTotal": middle_vs_candidate_digest_total,
        "pathFree": true,
    });
    if Instant::now() >= deadline {
        return Ok(incomplete_execution_receipt(
            &request,
            &validated,
            &execution_sha256,
            &prompt_sha256s,
            started,
            AggregatePower {
                before: aggregate_before,
                after: aggregate_after,
            },
            &records,
            "deadline-final-scoring",
            Value::Null,
        ));
    }
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "linalg")]
    #[test]
    #[ignore = "Requires a locked external DaisyRose parent and a new external candidate path"]
    fn prepare_w2_cached_parent() -> Result<()> {
        let receipt = run(json!({
            "operation":"prepare-w2",
            "adapterPath":std::env::var("BONSAI_W2_PARENT").map_err(|e| e.to_string())?,
            "outputPath":std::env::var("BONSAI_W2_OUTPUT").map_err(|e| e.to_string())?
        }))?;
        assert_eq!(receipt["status"], "published-and-replayed");
        assert_eq!(receipt["targetCount"], 128);
        let a = &receipt["storedFactors"]["a"];
        let retained = a["nonzero"].as_u64().ok_or("Missing retained A support.")?;
        let total = a["elements"].as_u64().ok_or("Missing A element count.")?;
        assert!(retained > 0 && retained <= total / 4);
        Ok(())
    }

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

        let mut extra_graph = base_plan_request();
        extra_graph["graphIdentities"]["unplanned"] = json!("graph-orig-dense");
        assert!(run(extra_graph).is_err());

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

    fn fixture_answer_review(
        answer: &Value,
        policy: &str,
        ratings: BTreeMap<&str, Value>,
        objective: &Value,
        mandatory: &Value,
    ) -> Value {
        let ratings = ratings
            .into_iter()
            .map(|(dimension, score)| {
                (
                    dimension,
                    json!({"score":score,"reason":"Independent fixture rating",
                "supportingPassage":"Fixture answer"}),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let reviews = ["reviewer-a", "reviewer-b"].map(|reviewer| {
            json!({
                "reviewMethod":"independent-agent", "reviewerId":reviewer,
                "answerSha256":answer, "rubricSha256":hex_fill('9'),
                "decisionSha256":crate::identity::sha256(format!("{answer}-{reviewer}").as_bytes()),
                "ratings":ratings
            })
        });
        json!({"objectiveEvidence":{"policySha256":policy,"answerSha256":answer,
            "receiptSha256":crate::identity::sha256(format!("{answer}-objective").as_bytes()),
            "mandatoryChecksPassed":mandatory,"objectiveChecksPassed":objective},
            "dimensionReviews":reviews})
    }

    fn with_frozen_w1_assessment(mut request: Value) -> Result<Value> {
        let mut plan = base_plan_request();
        plan["pins"]["checkerSha256"] = json!(hex_fill('d'));
        plan["numericalTolerances"] =
            json!({"maxCorrectionAbsError":0.001,"maxLogitAbsError":0.001});
        let mut tasks = serde_json::Map::new();
        let seeds = request["pairs"].as_array().ok_or("Expected seed pairs")?;
        let mut rows = Vec::new();
        for split in ["fit", "development", "heldout"] {
            let mut split_tasks = Vec::new();
            for category in [
                "facts",
                "reasoning",
                "instructions",
                "creative-output",
                "intended-adapter-behavior",
            ] {
                for group in 0..4 {
                    let task_id =
                        crate::identity::sha256(format!("{split}-{category}-{group}").as_bytes());
                    let group_id = crate::identity::sha256(format!("group-{task_id}").as_bytes());
                    let dimensions = if category == "creative-output" {
                        vec!["prose", "continuity", "task-completion"]
                    } else {
                        vec!["adherence"]
                    };
                    let policy =
                        crate::identity::sha256(format!("{task_id}-objective-policy").as_bytes());
                    tasks.insert(
                        task_id.clone(),
                        json!({"groupId":group_id,"category":category,"dimensions":dimensions,
                            "objectivePolicySha256":policy}),
                    );
                    if split == "heldout" {
                        for (index, order) in ["AB", "BA"].into_iter().enumerate() {
                            let mut row = seeds[index % seeds.len()].clone();
                            row["pairId"] = json!(format!("{task_id}-{order}"));
                            row["taskSha256"] = json!(task_id);
                            row["ordering"] = json!(order);
                            row["groupId"] = json!(group_id);
                            row["category"] = json!(category);
                            let seed_rating = row["rubricRatings"][0].clone();
                            row["rubricRatings"] = json!(
                                dimensions
                                    .iter()
                                    .map(|dimension| {
                                        let mut rating = seed_rating.clone();
                                        rating["dimension"] = json!(dimension);
                                        rating
                                    })
                                    .collect::<Vec<_>>()
                            );
                            for key in [
                                "reviewSha256",
                                "baselineAnswerSha256",
                                "candidateAnswerSha256",
                                "baselineCaptureSha256",
                                "candidateCaptureSha256",
                            ] {
                                row[key] = json!(crate::identity::sha256(
                                    format!("{task_id}-{order}-{key}").as_bytes()
                                ));
                            }
                            for key in [
                                "baselinePowerBefore",
                                "baselinePowerAfter",
                                "candidatePowerBefore",
                                "candidatePowerAfter",
                            ] {
                                row[key] = ac_snap("connected");
                            }
                            row["middleControl"] = json!({
                                "captureSha256":crate::identity::sha256(format!("{task_id}-{order}-middle-capture").as_bytes()),
                                "answerSha256":crate::identity::sha256(format!("{task_id}-{order}-middle-answer").as_bytes()),
                                "reviewSha256":crate::identity::sha256(format!("{task_id}-{order}-middle-review").as_bytes()),
                                "powerBefore":ac_snap("connected"), "powerAfter":ac_snap("connected"),
                                "latencyMs":900.0, "peakPrivateBytes":1200, "complete":true,
                                "mandatoryChecksPassed":true, "objectiveChecksPassed":true,
                                "ratings":dimensions.iter().map(|dimension| (*dimension, 4)).collect::<BTreeMap<_, _>>()
                            });
                            row["baselineReviewEvidence"] = fixture_answer_review(
                                &row["baselineAnswerSha256"],
                                &policy,
                                dimensions
                                    .iter()
                                    .map(|&dimension| {
                                        (dimension, seed_rating["baselineScore"].clone())
                                    })
                                    .collect(),
                                &row["objectiveBaselinePassed"],
                                &json!(true),
                            );
                            row["candidateReviewEvidence"] = fixture_answer_review(
                                &row["candidateAnswerSha256"],
                                &policy,
                                dimensions
                                    .iter()
                                    .map(|&dimension| {
                                        (dimension, seed_rating["candidateScore"].clone())
                                    })
                                    .collect(),
                                &row["objectiveCandidatePassed"],
                                &row["mandatoryChecksPassed"],
                            );
                            row["middleControl"]["reviewEvidence"] = fixture_answer_review(
                                &row["middleControl"]["answerSha256"],
                                &policy,
                                dimensions
                                    .iter()
                                    .map(|&dimension| (dimension, json!(4)))
                                    .collect(),
                                &json!(true),
                                &json!(true),
                            );
                            rows.push(row);
                        }
                    }
                    split_tasks.push(task_id);
                }
            }
            plan["splits"][split] = json!(split_tasks);
        }
        plan["w1Assessment"] = json!({"sealedPacketSha256":hex_fill('7'),"executionSettingsSha256":hex_fill('8'),
            "rubricSha256":hex_fill('9'),"tasks":tasks});
        request["planSha256"] = run(plan.clone())?["planSha256"].clone();
        request["frozenPlan"] = plan;
        request["infrastructureValid"] = json!(true);
        request["pairs"] = json!(rows);
        Ok(request)
    }

    #[test]
    fn creative_expansion_requires_both_dense_and_sparse_prose_gains() -> Result<()> {
        for score in [3, 4] {
            let seed = json!({"operation":"score","schemaVersion":1,
                "aggregatePower":{"before":ac_snap("connected"),"after":ac_snap("connected")},
                "arms":base_arms("connected"),
                "pairs":[pair("p1","AB","facts","g1",1000.0,800.0,1000,800,3,score)]});
            let mut assessed = with_frozen_w1_assessment(seed)?;
            assessed["frozenPlan"]["w1Assessment"]["goal"] = json!("creative-expansion");
            assessed["planSha256"] = run(assessed["frozenPlan"].clone())?["planSha256"].clone();
            let result = run(assessed)?;
            assert_eq!(
                result["quality"]["weightOnly"]["creativeExpansion"]["passed"],
                true
            );
            assert_eq!(result["quality"]["creativeExpansion"]["passed"], score == 4);
            assert_eq!(result["quality"]["passed"], score == 4);
            assert!(result["quality"]["executionOnly"]["creativeExpansion"].is_null());
        }
        Ok(())
    }

    #[test]
    fn score_binds_frozen_cohort_order_and_review_evidence() -> Result<()> {
        let seed = json!({"operation":"score","schemaVersion":1,
            "aggregatePower":{"before":ac_snap("connected"),"after":ac_snap("connected")},
            "arms":base_arms("connected"),
            "pairs":[pair("p1","AB","facts","g1",1000.0,800.0,1000,800,4,4)]});
        assert_eq!(run(seed.clone())?["decision"], "ineligible");
        let complete = with_frozen_w1_assessment(seed)?;
        let mut unpinned = complete["frozenPlan"].clone();
        unpinned["pins"]["runtimeSha256"] = Value::Null;
        assert!(run(unpinned).is_err());
        let mut missing = complete.clone();
        missing["pairs"]
            .as_array_mut()
            .ok_or("Missing pairs")?
            .pop();
        let result = run(missing)?;
        assert_eq!(result["decision"], "ineligible");
        assert_eq!(
            result["heldoutCoverage"]["intended-adapter-behavior"]["missingScores"],
            1
        );
        for field in [
            "reviewSha256",
            "baselineAnswerSha256",
            "candidateAnswerSha256",
            "mandatoryChecksPassed",
            "rubricRatings",
        ] {
            let mut missing = complete.clone();
            missing["pairs"][0]
                .as_object_mut()
                .ok_or("Missing pair")?
                .remove(field);
            assert_eq!(run(missing)?["decision"], "ineligible", "{field}");
        }
        let mut changed = complete.clone();
        changed["pairs"][0]["baselinePowerBefore"] = Value::Null;
        assert_eq!(run(changed)?["decision"], "pending-power");
        let mut changed = complete.clone();
        changed["arms"][2]["numericalCheck"]["maxLogitAbsTolerance"] = json!(100.0);
        changed["arms"][2]["numericalCheck"]["maxLogitAbsError"] = json!(0.7);
        assert_eq!(run(changed)?["decision"], "ineligible");
        let mut changed = complete.clone();
        changed["frozenPlan"]["w1Assessment"]["sealedPacketSha256"] = json!(hex_fill('5'));
        assert!(run(changed).is_err());
        let mut duplicate = complete;
        duplicate["pairs"][0]["ordering"] = json!("BA");
        assert!(run(duplicate).is_err());
        Ok(())
    }

    #[test]
    fn score_requires_three_independently_reviewed_w1_answers() -> Result<()> {
        let seed = json!({"operation":"score","schemaVersion":1,
            "aggregatePower":{"before":ac_snap("connected"),"after":ac_snap("connected")},
            "arms":base_arms("connected"),
            "pairs":[pair("p1","AB","facts","g1",1000.0,800.0,1000,800,4,4)]});
        let complete = with_frozen_w1_assessment(seed)?;
        let scored = run(complete.clone())?;
        assert_eq!(scored["decision"], "advance-latency");
        assert_eq!(scored["reviewAuthenticityVerified"], false);
        assert_eq!(scored["promotionQualified"], false);
        for path in ["baselineReviewEvidence", "candidateReviewEvidence"] {
            let mut legacy = complete.clone();
            legacy["pairs"][0][path] = Value::Null;
            assert_eq!(run(legacy)?["decision"], "ineligible");
        }
        let mut legacy = complete.clone();
        legacy["pairs"][0]["middleControl"]["reviewEvidence"] = Value::Null;
        assert_eq!(run(legacy)?["decision"], "ineligible");
        let mut historical = complete.clone();
        historical["pairs"][0]["candidateReviewEvidence"]["dimensionReviews"][1]["reviewMethod"] =
            json!("independent-human");
        assert_eq!(run(historical)?["decision"], "ineligible");
        let mut disagreement = complete.clone();
        disagreement["pairs"][0]["candidateReviewEvidence"]["dimensionReviews"][1]["ratings"]["adherence"]
            ["score"] = json!(3);
        assert_eq!(run(disagreement)?["decision"], "ineligible");
        for (field, value) in [
            ("answerSha256", json!(hex_fill('a'))),
            ("rubricSha256", json!(hex_fill('a'))),
            ("reviewerId", json!("reviewer-a")),
        ] {
            let mut changed = complete.clone();
            changed["pairs"][0]["candidateReviewEvidence"]["dimensionReviews"][1][field] = value;
            assert!(run(changed).is_err(), "{field}");
        }
        let mut changed = complete.clone();
        changed["pairs"][0]["candidateReviewEvidence"]["objectiveEvidence"]["policySha256"] =
            json!(hex_fill('a'));
        assert!(run(changed).is_err());
        let mut changed = complete.clone();
        changed["pairs"][0]["mandatoryChecksPassed"] = json!(false);
        assert!(run(changed).is_err());
        let mut changed = complete;
        changed["pairs"][0]["rubricRatings"][0]["candidateScore"] = json!(3);
        assert!(run(changed).is_err());
        Ok(())
    }

    #[test]
    fn score_retains_three_arm_captures_ordered_plan_and_independent_observation_pin() -> Result<()>
    {
        let seed = json!({"operation":"score","schemaVersion":1,
            "aggregatePower":{"before":ac_snap("connected"),"after":ac_snap("connected")},
            "arms":base_arms("connected"),
            "pairs":[pair("p1","AB","facts","g1",1000.0,800.0,1000,800,4,4)]});
        let complete = with_frozen_w1_assessment(seed)?;
        let scored = run(complete.clone())?;
        assert_eq!(scored["decision"], "advance-latency");
        assert_eq!(scored["heldoutCoverage"]["facts"]["editedDenseReviewed"], 8);
        assert_eq!(
            scored["pairs"][0]["editedDenseOverOriginalLatencyRatio"],
            0.9
        );
        let mut pinned = complete.clone();
        pinned["expectedObservationsSha256"] = scored["observationsSha256"].clone();
        assert_eq!(run(pinned.clone())?["observationsPinMatched"], true);
        pinned["pairs"][0]["middleControl"]["latencyMs"] = json!(901.0);
        assert!(run(pinned).is_err());
        let mut missing = complete.clone();
        missing["pairs"][0]["middleControl"] = Value::Null;
        assert_eq!(run(missing)?["decision"], "ineligible");
        let mut middle_power = complete.clone();
        middle_power["pairs"][0]["middleControl"]["powerAfter"] = ac_snap("disconnected");
        assert_eq!(run(middle_power)?["decision"], "pending-power");
        let mut reused = complete.clone();
        reused["pairs"][0]["middleControl"]["captureSha256"] =
            reused["pairs"][0]["baselineCaptureSha256"].clone();
        assert!(run(reused).is_err());
        let mut reordered = complete.clone();
        reordered["pairs"]
            .as_array_mut()
            .ok_or("Expected pairs")?
            .swap(0, 1);
        assert!(run(reordered).is_err());
        let mut reordered_plan = complete;
        reordered_plan["frozenPlan"]["splits"]["heldout"]
            .as_array_mut()
            .ok_or("Expected heldout")?
            .swap(0, 1);
        assert!(run(reordered_plan).is_err());
        Ok(())
    }

    #[test]
    fn score_replays_exact_w1_sources_and_rejects_mutated_answer_or_review() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("w1-source-replay")?;
        let write_pin = |bytes: &[u8]| {
            let sha = crate::identity::sha256(bytes);
            let path = scratch.join(&sha);
            if !path.exists() {
                crate::bounded_input::write_new_synced(&path, bytes)?;
            }
            Ok::<_, String>(json!({"path": path, "sha256": sha}))
        };
        let write_json_pin =
            |value: &Value| write_pin(&crate::bounded_input::pretty_json_bytes(value)?);
        let seed = json!({"operation":"score","schemaVersion":1,
            "aggregatePower":{"before":ac_snap("connected"),"after":ac_snap("connected")},
            "arms":base_arms("connected"),
            "pairs":[pair("p1","AB","facts","g1",1000.0,800.0,1000,800,4,4)]});
        let mut complete = with_frozen_w1_assessment(seed)?;
        let rubric = write_pin(b"Independent W1 fixture rubric")?;
        let answer = write_pin(b"Fixture answer")?;
        complete["frozenPlan"]["w1Assessment"]["rubricSha256"] = rubric["sha256"].clone();
        let mut policies = serde_json::Map::new();
        let mut captures = serde_json::Map::new();
        let tasks = complete["frozenPlan"]["splits"]["heldout"]
            .as_array()
            .ok_or("Missing heldout tasks.")?
            .clone();
        for task in tasks {
            let id = task.as_str().ok_or("Missing task digest.")?;
            let policy = json!({"schemaVersion":1,"taskSha256":id,"checks":[
                {"id":"fixture","mandatory":true,"condition":{"kind":"contains","text":"Fixture answer"}}
            ]});
            let digest =
                run(json!({"operation":"objective-policy","policy":policy}))?["policySha256"]
                    .as_str()
                    .ok_or("Missing policy digest.")?
                    .to_owned();
            policies.insert(id.to_owned(), write_json_pin(&policy)?);
            complete["frozenPlan"]["w1Assessment"]["tasks"][id]["objectivePolicySha256"] =
                json!(digest);
            let objective = run(json!({
                "operation":"objective-replay","policy":policy,"expectedPolicySha256":digest,
                "answer":"Fixture answer","expectedAnswerSha256":answer["sha256"]
            }))?["objectiveEvidence"]
                .clone();
            let rows = complete["pairs"].as_array_mut().ok_or("Missing pairs.")?;
            for row in rows.iter_mut().filter(|row| row["taskSha256"] == task) {
                let mut review = row["baselineReviewEvidence"].clone();
                review["objectiveEvidence"] = objective.clone();
                let reviewers = review["dimensionReviews"]
                    .as_array_mut()
                    .ok_or("Missing reviewers.")?;
                for (index, reviewer) in reviewers.iter_mut().enumerate() {
                    reviewer["answerSha256"] = answer["sha256"].clone();
                    reviewer["rubricSha256"] = rubric["sha256"].clone();
                    reviewer["decisionSha256"] = json!(crate::identity::sha256(
                        format!("{id}-reviewer-{index}").as_bytes()
                    ));
                }
                let review_pins = [
                    write_json_pin(&review["dimensionReviews"][0])?,
                    write_json_pin(&review["dimensionReviews"][1])?,
                ];
                let mut add = |capture: &Value| -> Result<()> {
                    captures.insert(
                        capture
                            .as_str()
                            .ok_or("Missing capture digest.")?
                            .to_owned(),
                        json!({"answer": answer, "reviews": review_pins}),
                    );
                    Ok(())
                };
                add(&row["baselineCaptureSha256"])?;
                add(&row["candidateCaptureSha256"])?;
                add(&row["middleControl"]["captureSha256"])?;
                row["baselineAnswerSha256"] = answer["sha256"].clone();
                row["candidateAnswerSha256"] = answer["sha256"].clone();
                row["middleControl"]["answerSha256"] = answer["sha256"].clone();
                row["baselineReviewEvidence"] = review.clone();
                row["candidateReviewEvidence"] = review.clone();
                row["middleControl"]["reviewEvidence"] = review;
            }
        }
        complete["planSha256"] = run(complete["frozenPlan"].clone())?["planSha256"].clone();
        complete["expectedObservationsSha256"] =
            run(complete.clone())?["observationsSha256"].clone();
        let mut manifest = json!({
            "schemaVersion":1, "planSha256":complete["planSha256"],
            "rubric":rubric, "policies":policies, "captures":captures,
        });
        complete["sourceReplay"] = write_json_pin(&manifest)?;
        let result = run(complete.clone())?;
        assert_eq!(result["decision"], "advance-latency");
        assert_eq!(result["sourceReplay"]["verifiedAnswers"], 120);
        assert_eq!(
            result["sourceReplay"]["verifiedDimensionReviewRecords"],
            240
        );
        assert_eq!(result["sourceReplay"]["verifiedTaskPolicies"], 20);
        assert_eq!(result["sourceReplay"]["sourceBindingsVerified"], true);
        assert_eq!(result["promotionQualified"], false);

        let mut missing = complete.clone();
        missing["expectedObservationsSha256"] = Value::Null;
        assert!(run(missing).is_err());
        let answer_path = answer["path"].as_str().ok_or("Missing answer path.")?;
        fs::write(answer_path, b"Mutated answer").map_err(|error| error.to_string())?;
        assert!(run(complete.clone()).is_err());
        fs::write(answer_path, b"Fixture answer").map_err(|error| error.to_string())?;

        // Even a freshly pinned manifest cannot substitute one reviewer
        // decision for the other or drop an expected arm source.
        let capture = complete["pairs"][0]["baselineCaptureSha256"]
            .as_str()
            .ok_or("Missing capture.")?;
        let mut substituted =
            complete["pairs"][0]["baselineReviewEvidence"]["dimensionReviews"][0].clone();
        substituted["ratings"]["adherence"]["reason"] = json!("Different decision");
        manifest["captures"][capture]["reviews"][0] = write_json_pin(&substituted)?;
        let mut changed = complete.clone();
        changed["sourceReplay"] = write_json_pin(&manifest)?;
        assert!(run(changed).is_err());
        manifest["captures"]
            .as_object_mut()
            .ok_or("Missing captures.")?
            .remove(capture);
        complete["sourceReplay"] = write_json_pin(&manifest)?;
        assert!(run(complete).is_err());
        Ok(())
    }

    #[test]
    fn score_cannot_hide_quality_losses_in_edited_dense_or_sparse_control() -> Result<()> {
        let seed = json!({"operation":"score","schemaVersion":1,
            "aggregatePower":{"before":ac_snap("connected"),"after":ac_snap("connected")},
            "arms":base_arms("connected"),
            "pairs":[pair("p1","AB","facts","g1",1000.0,800.0,1400,800,4,4)]});
        let complete = with_frozen_w1_assessment(seed)?;
        let scored = run(complete.clone())?;
        assert_eq!(scored["decision"], "advance-latency");
        assert_eq!(scored["quality"]["weightOnly"]["passed"], true);
        assert_eq!(scored["quality"]["executionOnly"]["passed"], true);
        assert_eq!(
            scored["benefit"]["weightOnly"]["medianPrivateByteSavings"],
            200.0
        );
        assert_eq!(
            scored["benefit"]["executionOnly"]["medianPrivateByteSavings"],
            400.0
        );
        for (field, value) in [
            ("mandatoryChecksPassed", json!(false)),
            ("objectiveChecksPassed", json!(false)),
            ("ratings", json!({"adherence":2})),
        ] {
            let mut losing_dense = complete.clone();
            let middle = &mut losing_dense["pairs"][0]["middleControl"];
            middle[field] = value.clone();
            if field == "ratings" {
                for reviewer in 0..2 {
                    middle["reviewEvidence"]["dimensionReviews"][reviewer]["ratings"]["adherence"]
                        ["score"] = json!(2);
                }
            } else {
                middle["reviewEvidence"]["objectiveEvidence"][field] = value;
            }
            let scored = run(losing_dense)?;
            assert_eq!(scored["decision"], "no-go", "{field}");
            assert_eq!(scored["quality"]["endToEndPassed"], true);
            assert_eq!(scored["quality"]["weightOnly"]["passed"], false, "{field}");
        }
        // Even when the original does not pass an objective check, the
        // sparse execution cannot lose an objective check the edited dense
        // control did pass.
        let mut losing_sparse = complete;
        losing_sparse["pairs"][0]["objectiveBaselinePassed"] = json!(false);
        losing_sparse["pairs"][0]["objectiveCandidatePassed"] = json!(false);
        losing_sparse["pairs"][0]["baselineReviewEvidence"]["objectiveEvidence"]["objectiveChecksPassed"] =
            json!(false);
        losing_sparse["pairs"][0]["candidateReviewEvidence"]["objectiveEvidence"]["objectiveChecksPassed"] =
            json!(false);
        let scored = run(losing_sparse)?;
        assert_eq!(scored["decision"], "no-go");
        assert_eq!(scored["quality"]["endToEndPassed"], true);
        assert_eq!(scored["quality"]["weightOnly"]["passed"], true);
        assert_eq!(
            scored["quality"]["executionOnly"]["objectiveRegressions"],
            1
        );
        Ok(())
    }

    #[test]
    fn score_rejects_individual_objective_loss_hidden_by_equal_aggregate_failure() -> Result<()> {
        let seed = json!({"operation":"score","schemaVersion":1,
            "aggregatePower":{"before":ac_snap("connected"),"after":ac_snap("connected")},
            "arms":base_arms("connected"),
            "pairs":[pair("p1","AB","facts","g1",1000.0,800.0,1400,800,4,4)]});
        let mut complete = with_frozen_w1_assessment(seed)?;
        let task = complete["pairs"][0]["taskSha256"]
            .as_str()
            .ok_or("Missing task digest")?
            .to_owned();
        let policy = json!({"schemaVersion":1,"taskSha256":task,"checks":[
            {"id":"red","mandatory":false,"condition":{"kind":"contains","text":"red"}},
            {"id":"blue","mandatory":false,"condition":{"kind":"contains","text":"blue"}}
        ]});
        let policy_digest =
            run(json!({"operation":"objective-policy","policy":policy}))?["policySha256"]
                .as_str()
                .ok_or("Missing policy digest")?
                .to_owned();
        complete["frozenPlan"]["w1Assessment"]["tasks"][task.as_str()]["objectivePolicySha256"] =
            json!(policy_digest);
        complete["planSha256"] = run(complete["frozenPlan"].clone())?["planSha256"].clone();
        // Every repeat of this task needs the same frozen policy. Original and
        // dense candidate pass the red check; sparse loses it, but passes blue.
        let rows = complete["pairs"].as_array_mut().ok_or("Missing pairs")?;
        for row in rows
            .iter_mut()
            .filter(|row| row["taskSha256"].as_str() == Some(task.as_str()))
        {
            let replay = |answer: &str| {
                run(json!({"operation":"objective-replay","policy":policy,
                    "expectedPolicySha256":policy_digest,"answer":answer,
                    "expectedAnswerSha256":crate::identity::sha256(answer.as_bytes())}))
            };
            for (answer, answer_key, review_key, verdict_key) in [
                (
                    "red",
                    "baselineAnswerSha256",
                    "baselineReviewEvidence",
                    "objectiveBaselinePassed",
                ),
                (
                    "blue",
                    "candidateAnswerSha256",
                    "candidateReviewEvidence",
                    "objectiveCandidatePassed",
                ),
            ] {
                let receipt = replay(answer)?["objectiveEvidence"].clone();
                row[answer_key] = receipt["answerSha256"].clone();
                row[verdict_key] = receipt["objectiveChecksPassed"].clone();
                row[review_key] = fixture_answer_review(
                    &receipt["answerSha256"],
                    &policy_digest,
                    BTreeMap::from([("adherence", json!(4))]),
                    &receipt["objectiveChecksPassed"],
                    &receipt["mandatoryChecksPassed"],
                );
                row[review_key]["objectiveEvidence"] = receipt;
            }
            let receipt = replay("red")?["objectiveEvidence"].clone();
            let middle = &mut row["middleControl"];
            middle["answerSha256"] = receipt["answerSha256"].clone();
            middle["objectiveChecksPassed"] = receipt["objectiveChecksPassed"].clone();
            middle["reviewEvidence"] = fixture_answer_review(
                &receipt["answerSha256"],
                &policy_digest,
                BTreeMap::from([("adherence", json!(4))]),
                &receipt["objectiveChecksPassed"],
                &receipt["mandatoryChecksPassed"],
            );
            middle["reviewEvidence"]["objectiveEvidence"] = receipt;
        }
        let scored = run(complete.clone())?;
        assert_eq!(scored["decision"], "no-go");
        assert_eq!(scored["quality"]["weightOnly"]["passed"], true);
        assert_eq!(scored["quality"]["executionOnly"]["passed"], false);
        assert_eq!(
            scored["quality"]["executionOnly"]["objectiveRegressions"],
            2
        );
        complete["pairs"][0]["candidateReviewEvidence"]["objectiveEvidence"]["checkResults"][0]["passed"] =
            json!(true);
        assert!(run(complete).is_err());
        Ok(())
    }

    #[test]
    fn plan_rejects_missing_creative_quality_dimension() -> Result<()> {
        let seed = json!({"operation":"score","schemaVersion":1,
            "aggregatePower":{"before":ac_snap("connected"),"after":ac_snap("connected")},
            "arms":base_arms("connected"),
            "pairs":[pair("p1","AB","facts","g1",1000.0,800.0,1000,800,4,4)]});
        let complete = with_frozen_w1_assessment(seed)?;
        let mut plan = complete["frozenPlan"].clone();
        let creative_task = plan["w1Assessment"]["tasks"]
            .as_object_mut()
            .ok_or("Expected tasks object")?
            .values_mut()
            .find(|task| task["category"] == "creative-output")
            .ok_or("Missing creative-output task")?;
        creative_task["dimensions"] = json!(["prose", "continuity"]);
        assert!(run(plan).is_err());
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
        let res = run(with_frozen_w1_assessment(latency_req)?)?;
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
        let cap_res = run(with_frozen_w1_assessment(capacity_req)?)?;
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
        assert_eq!(
            run(with_frozen_w1_assessment(unknown_req)?)?["decision"],
            "pending-power"
        );

        let changed_req = json!({
            "operation": "score",
            "schemaVersion": 1,
            "aggregatePower": {"before": ac_snap("connected"), "after": ac_snap("disconnected")},
            "arms": base_arms("connected"),
            "pairs": [
                pair("p1", "AB", "facts", "g1", 1000.0, 800.0, 2_000_000_000, 1_900_000_000, 4, 4),
            ]
        });
        assert_eq!(
            run(with_frozen_w1_assessment(changed_req)?)?["decision"],
            "pending-power"
        );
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
        assert_eq!(
            run(with_frozen_w1_assessment(low_rubric)?)?["decision"],
            "no-go"
        );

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
        assert_eq!(
            run(with_frozen_w1_assessment(high_mean_loss)?)?["decision"],
            "no-go"
        );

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
        assert_eq!(
            run(with_frozen_w1_assessment(ineligible_req)?)?["decision"],
            "ineligible"
        );
        Ok(())
    }

    struct StubRunner {
        power_sequence: Vec<PowerSnapshot>,
        power_cursor: usize,
        recorded_invocations: Vec<(ArmKind, String, String, Vec<String>)>,
        sleep_or_fail_on_call: Option<usize>,
        metrics_by_arm: BTreeMap<ArmKind, (f64, u64, String)>,
    }

    impl StubRunner {
        fn new(
            power_sequence: Vec<PowerSnapshot>,
            metrics_by_arm: BTreeMap<ArmKind, (f64, u64, String)>,
        ) -> Self {
            Self {
                power_sequence,
                power_cursor: 0,
                recorded_invocations: Vec::new(),
                sleep_or_fail_on_call: None,
                metrics_by_arm,
            }
        }
    }

    impl ExecutionRunner for StubRunner {
        fn power_snapshot(&mut self) -> PowerSnapshot {
            let idx = self
                .power_cursor
                .min(self.power_sequence.len().saturating_sub(1));
            self.power_cursor += 1;
            self.power_sequence[idx]
        }

        fn run_arm(
            &mut self,
            invocation: &ArmInvocation<'_>,
            remaining_budget: Duration,
        ) -> ArmRunResult {
            let call_idx = self.recorded_invocations.len();
            self.recorded_invocations.push((
                invocation.arm,
                invocation.prompt_id.to_owned(),
                invocation.ordering.to_owned(),
                invocation.arguments.to_vec(),
            ));
            if self.sleep_or_fail_on_call == Some(call_idx) || remaining_budget.is_zero() {
                return Err(ArmRunFailure::new(
                    "process-wait",
                    format!(
                        "Arm '{}' exceeded remaining aggregate budget.",
                        invocation.arm.as_str()
                    ),
                ));
            }
            let (latency_ms, peak_private_bytes, digest_char) = self
                .metrics_by_arm
                .get(&invocation.arm)
                .cloned()
                .ok_or_else(|| {
                    ArmRunFailure::new(
                        "stub-metrics",
                        format!("Missing stub metrics for {}", invocation.arm.as_str()),
                    )
                })?;
            let step_digest = std::iter::repeat_n(digest_char, 64).collect::<String>();
            let per_step_eval_ms = (latency_ms * 0.9)
                / f64::from(u32::try_from(invocation.expected.tokens.len().max(1)).unwrap_or(1));
            let mut stdout = String::new();
            for (position, token) in invocation.expected.tokens.iter().enumerate() {
                let mut stdout_line =
                    forward_step_fixture(&invocation.expected, position, *token, &step_digest);
                stdout_line["identity"] = json!(format!("stub-graph-{}", invocation.arm.as_str()));
                stdout_line["evaluation_milliseconds"] = json!(per_step_eval_ms);
                stdout.push_str(&stdout_line.to_string());
                stdout.push('\n');
            }
            let mut parsed = parse_forward_stdout(&stdout, &invocation.expected, latency_ms)
                .map_err(|err| ArmRunFailure::new("forward-receipt", err))?;
            parsed.peak_private_bytes = Some(peak_private_bytes);
            parsed.working_set_bytes = Some(peak_private_bytes - 50_000_000);
            parsed.teardown_confirmed = Some(true);
            Ok(parsed)
        }
    }

    fn forward_step_fixture(
        expected: &ForwardExpectation<'_>,
        position: usize,
        token: u32,
        digest: &str,
    ) -> Value {
        let mut record = json!({
            "event": "forward-step",
            "position": position,
            "input_token": token,
            "greedy_token": 200,
            "logit_count": BONSAI_VOCAB_SIZE,
            "logits": {
                "role": "logits-snapshot",
                "name": format!("logits-{position}.f32le"),
                "bytes": BONSAI_LOGIT_BYTES,
                "sha256": digest,
            },
            "identity": "fixture-graph",
            "backend_requested": expected.backend.as_str(),
            "row_workers": expected.row_workers,
        });
        if let Some(adapter) = &expected.adapter {
            record["multiRankAdapterSha256"] = json!(adapter.sha256);
            record["multiRankAdapterScaleBits"] = json!(adapter.scale_bits);
            record["multiRankAdapterExecutionMode"] = json!(adapter.mode);
            record["multiRankAdapterStorageBytes"] = json!(4_096_000_u64);
            record["multiRankAdapterExecutionIdentity"] = json!("fixture-adapter");
        }
        record
    }

    fn connected_power() -> PowerSnapshot {
        PowerSnapshot {
            ac_status: AcStatus::Connected,
            battery_saver: Some(false),
            charge_percent: Some(100),
        }
    }

    fn create_execute_fixture(
        scratch: &crate::bounded_input::ScratchDir,
        w8: bool,
    ) -> Result<Value> {
        let checker = scratch.join("swift_model_check.exe");
        let model = scratch.join("model.gguf");
        let parent_adapter = scratch.join("parent.gguf");
        let cand_adapter = scratch.join("cand.gguf");
        let ffn_plan = scratch.join("ffn_plan.json");
        let ffn_comp = scratch.join("ffn_comp.json");
        let evidence = scratch.join("evidence");
        fs::create_dir(&evidence).map_err(|e| e.to_string())?;
        for (file, contents) in [
            (&checker, "checker"),
            (&model, "base"),
            (&parent_adapter, "parent"),
            (&cand_adapter, "edited"),
            (&ffn_plan, "omission"),
            (&ffn_comp, "compensation"),
        ] {
            fs::write(file, contents).map_err(|e| e.to_string())?;
        }

        let mut req = json!({
            "operation": "execute",
            "schemaVersion": 1,
            "pins": {
                "baseSha256": crate::identity::sha256(b"base"),
                "parentSha256": crate::identity::sha256(if w8 { b"omission" } else { b"parent" }),
                "candidateSha256": crate::identity::sha256(if w8 { b"compensation" } else { b"edited" }),
                "checkerSha256": crate::identity::sha256(b"checker"),
            },
            "arms": if w8 {
                json!(["original", "omitted", "compensated"])
            } else {
                json!(["original-dense", "edited-dense", "edited-sparse"])
            },
            "orderingMode": "counterbalanced",
            "pairOrderings": if w8 { json!(["ABC", "CBA"]) } else { json!(["AB", "BA"]) },
            "aggregateDeadlineSeconds": 300,
            "splits": {
                "fit": [hex_fill('1')],
                "development": [hex_fill('2')],
                "heldout": [hex_fill('3')],
            },
            "swiftModelCheckPath": checker,
            "modelPath": model,
            "weightRepresentation": "Bonsai-2.5-PQ2_0",
            "backend": "scalar",
            "rowWorkers": 4,
            "evidenceDirectory": evidence,
            "parentAdapterPath": parent_adapter,
            "adapterScale": 1.0,
            "prompts": [
                {
                    "promptId": "p1",
                    "category": "facts",
                    "groupId": "g1",
                    "tokenIds": [1, 2, 3],
                    "mandatoryChecksPassed": true,
                    "objectiveBaselinePassed": true,
                    "objectiveCandidatePassed": true,
                    "rubricRatings": [{"dimension": "adherence", "baselineScore": 4, "candidateScore": 4}],
                    "rollbackParity": true,
                    "numericalTolerancePassed": true
                },
                {
                    "promptId": "p2",
                    "category": "reasoning",
                    "groupId": "g2",
                    "tokenIds": [4, 5],
                    "mandatoryChecksPassed": true,
                    "objectiveBaselinePassed": true,
                    "objectiveCandidatePassed": true,
                    "rubricRatings": [{"dimension": "adherence", "baselineScore": 4, "candidateScore": 4}],
                    "rollbackParity": true,
                    "numericalTolerancePassed": true
                }
            ]
        });
        if w8 {
            req["comparisonFamily"] = json!("w8-omitted-ffn");
            req["compactedFfnPlanPath"] = json!(ffn_plan);
            req["ffnCompensationPath"] = json!(ffn_comp);
            req["pins"]["commonAdapterSha256"] = json!(crate::identity::sha256(b"parent"));
            req["armRollbackParity"] = json!({
                "original": true,
                "omitted": true,
                "compensated": true
            });
        } else {
            req["comparisonFamily"] = json!("w2-weight-edit");
            req["candidateAdapterPath"] = json!(cand_adapter);
            req["graphIdentities"] = json!({
                "original-dense": "stub-graph-original-dense",
                "edited-dense": "stub-graph-edited-dense",
                "edited-sparse": "stub-graph-edited-sparse"
            });
            req["armRollbackParity"] = json!({
                "original-dense": true,
                "edited-dense": true,
                "edited-sparse": true
            });
        }
        Ok(req)
    }

    fn parse_execute(raw: Value) -> Result<ExecuteRequest> {
        match serde_json::from_value::<Request>(raw).map_err(|e| e.to_string())? {
            Request::Execute(exec) => Ok(*exec),
            _ => Err("Expected execute request.".into()),
        }
    }

    #[test]
    fn execute_w2_counterbalanced_schedule_aggregates_arms_and_emits_pathfree_verdict() -> Result<()>
    {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditExecW2")?;
        let raw = create_execute_fixture(&scratch, false)?;
        let mut changed = raw.clone();
        changed["prompts"][0]["tokenIds"][0] = json!(42);
        let req = parse_execute(raw)?;
        let altered = parse_execute(changed)?;
        let (repr, scale, memory) =
            validate_execute_paths_and_prompts(&req, ComparisonFamily::W2WeightEdit)?;
        let declared = diagnostic_declaration(&req, "plan", repr, scale, memory)?;
        let altered = diagnostic_declaration(&altered, "plan", repr, scale, memory)?;
        assert_ne!(declared.0, altered.0);
        assert_ne!(declared.1[0], altered.1[0]);

        let metrics = BTreeMap::from([
            (ArmKind::OriginalDense, (1000.0, 2_000_000_000, "1".into())),
            (ArmKind::EditedDense, (980.0, 2_000_000_000, "2".into())),
            (ArmKind::EditedSparse, (850.0, 1_900_000_000, "2".into())),
        ]);
        let mut runner = StubRunner::new(vec![connected_power()], metrics);
        let receipt = run_execute_with_runner(req, &mut runner)?;

        assert_eq!(receipt["decision"], "ineligible");
        assert_eq!(receipt["eligible"], false);
        assert_eq!(receipt["quality"]["passed"], false);
        assert_eq!(receipt["benefit"]["latencyPathPassed"], false);
        assert_eq!(
            receipt["execution"]["evidenceKind"],
            "teacher-forced-forward"
        );
        assert_eq!(receipt["execution"]["arms"][0]["completedForwardRuns"], 4);
        assert_eq!(receipt["pathFree"], true);
        assert_eq!(receipt["execution"]["pathFree"], true);
        assert_eq!(receipt["execution"]["scheduledInvocations"], 12);
        let invocations = receipt["execution"]["invocations"]
            .as_array()
            .ok_or("invocations missing")?;
        assert_eq!(invocations.len(), 12);
        assert_eq!(invocations[1]["arm"], "edited-dense");
        assert_eq!(invocations[1]["powerBefore"]["acStatus"], "connected");
        assert_eq!(invocations[1]["powerAfter"]["acStatus"], "connected");
        assert_eq!(receipt["execution"]["promptSha256s"], json!(declared.1));
        assert_eq!(
            receipt["execution"]["middleVsCandidateLogitDigestMatches"],
            4
        );
        assert_eq!(receipt["execution"]["middleVsCandidateLogitDigestTotal"], 4);
        assert_eq!(receipt["arms"].as_array().map(Vec::len), Some(3));
        assert_eq!(receipt["pairs"].as_array().map(Vec::len), Some(4));
        // Warm request latency uses evaluation_ms (0.9 * wall_ms) and cold startup uses wall_ms - evaluation_ms (0.1 * wall_ms),
        // while diagnostics retain raw wall_ms.
        let arm0_warm = receipt["arms"][0]["warmRequestMs"]
            .as_f64()
            .ok_or("Missing arm0 warmRequestMs")?;
        let arm0_cold = receipt["arms"][0]["coldStartupMs"]
            .as_f64()
            .ok_or("Missing arm0 coldStartupMs")?;
        assert!((arm0_warm - 900.0).abs() < 1e-6, "arm0_warm={arm0_warm}");
        assert!((arm0_cold - 100.0).abs() < 1e-6, "arm0_cold={arm0_cold}");
        assert_eq!(
            receipt["execution"]["arms"][0]["latenciesMs"][0],
            json!(1000.0)
        );
        assert_eq!(receipt["pairs"][0]["baselineLatencyMs"], json!(900.0));
        assert_eq!(receipt["pairs"][0]["candidateLatencyMs"], json!(765.0));
        assert!(receipt["benefit"]["byOrdering"]["AB"].is_object());
        assert!(receipt["benefit"]["byOrdering"]["BA"].is_object());

        // Counterbalanced schedule order: p1 AB then p1 BA, then p2 AB then p2 BA.
        let order: Vec<ArmKind> = runner
            .recorded_invocations
            .iter()
            .take(6)
            .map(|(arm, _, _, _)| *arm)
            .collect();
        assert_eq!(
            order,
            vec![
                ArmKind::OriginalDense,
                ArmKind::EditedDense,
                ArmKind::EditedSparse,
                ArmKind::EditedSparse,
                ArmKind::EditedDense,
                ArmKind::OriginalDense,
            ]
        );

        // Verify exact CLI flags passed for edited-dense vs edited-sparse.
        let edited_dense_args = &runner.recorded_invocations[1].3;
        assert!(edited_dense_args.contains(&"--bonsai-2-5".to_owned()));
        assert!(edited_dense_args.contains(&"pq2".to_owned()));
        assert!(edited_dense_args.contains(&"--row-workers".to_owned()));
        assert!(edited_dense_args.contains(&"--multi-rank-adapter".to_owned()));
        assert!(!edited_dense_args.contains(&"--multi-rank-adapter-sparse-a".to_owned()));

        let edited_sparse_args = &runner.recorded_invocations[2].3;
        assert!(edited_sparse_args.contains(&"--multi-rank-adapter".to_owned()));
        assert!(edited_sparse_args.contains(&"--multi-rank-adapter-sparse-a".to_owned()));

        // Receipt must remain completely path-free.
        let serialized = receipt.to_string();
        assert!(!serialized.contains(&scratch.path().display().to_string()));
        assert!(!serialized.contains("swift_model_check.exe"));
        assert!(!serialized.contains("cand.gguf"));
        Ok(())
    }

    #[test]
    fn execute_w8_counterbalanced_abc_cfa_passes_compacted_plan_and_compensation_flags()
    -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditExecW8")?;
        let raw = create_execute_fixture(&scratch, true)?;
        let req = parse_execute(raw)?;

        let cap_savings = 150_u64 * 1024 * 1024;
        let metrics = BTreeMap::from([
            (ArmKind::Original, (1000.0, 2_000_000_000, "a".into())),
            (
                ArmKind::Omitted,
                (1010.0, 2_000_000_000 - cap_savings, "b".into()),
            ),
            (
                ArmKind::Compensated,
                (1030.0, 2_000_000_000 - cap_savings, "c".into()),
            ),
        ]);
        let mut runner = StubRunner::new(vec![connected_power()], metrics);
        let receipt = run_execute_with_runner(req, &mut runner)?;

        assert_eq!(receipt["decision"], "ineligible");
        assert_eq!(receipt["benefit"]["capacityPathPassed"], false);
        assert_eq!(receipt["comparisonFamily"], "w8-omitted-ffn");
        assert_eq!(receipt["arms"].as_array().map(Vec::len), Some(3));
        assert_eq!(receipt["pairs"].as_array().map(Vec::len), Some(4));
        // Warm request latency uses evaluation_ms (0.9 * wall_ms) and cold startup uses wall_ms - evaluation_ms (0.1 * wall_ms),
        // while diagnostics retain raw wall_ms.
        let arm0_warm = receipt["arms"][0]["warmRequestMs"]
            .as_f64()
            .ok_or("Missing arm0 warmRequestMs")?;
        let arm0_cold = receipt["arms"][0]["coldStartupMs"]
            .as_f64()
            .ok_or("Missing arm0 coldStartupMs")?;
        assert!((arm0_warm - 900.0).abs() < 1e-6, "arm0_warm={arm0_warm}");
        assert!((arm0_cold - 100.0).abs() < 1e-6, "arm0_cold={arm0_cold}");
        assert_eq!(
            receipt["execution"]["arms"][0]["latenciesMs"][0],
            json!(1000.0)
        );
        assert_eq!(receipt["pairs"][0]["baselineLatencyMs"], json!(900.0));
        assert_eq!(receipt["pairs"][0]["candidateLatencyMs"], json!(927.0));

        let omitted_args = &runner.recorded_invocations[1].3;
        assert!(omitted_args.contains(&"--compacted-ffn-plan".to_owned()));
        assert!(!omitted_args.contains(&"--ffn-compensation".to_owned()));

        let compensated_args = &runner.recorded_invocations[2].3;
        assert!(compensated_args.contains(&"--compacted-ffn-plan".to_owned()));
        assert!(compensated_args.contains(&"--ffn-compensation".to_owned()));
        assert!(!receipt.to_string().contains("ffn_plan.json"));
        Ok(())
    }

    #[test]
    fn execute_rejects_a_producer_graph_identity_that_differs_from_the_plan() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditGraph")?;
        let mut raw = create_execute_fixture(&scratch, false)?;
        raw["graphIdentities"]["original-dense"] = json!("wrong-graph");
        let request = parse_execute(raw)?;
        let metrics =
            BTreeMap::from([(ArmKind::OriginalDense, (1000.0, 2_000_000_000, "a".into()))]);
        let mut runner = StubRunner::new(vec![connected_power()], metrics);
        let rejected = run_execute_with_runner(request, &mut runner)?;
        assert_eq!(rejected["decision"], "ineligible");
        assert_eq!(rejected["execution"]["failureStage"], "graph-identity");
        assert_eq!(rejected["execution"]["completedInvocations"], 0);
        assert_eq!(runner.recorded_invocations.len(), 1);
        Ok(())
    }

    #[test]
    fn execute_rollback_cannot_be_upgraded_by_a_declared_pass() {
        assert_eq!(
            observed_parity([Some(true), Some(true), None], Some(true)),
            None
        );
        assert_eq!(
            observed_parity([Some(true), Some(false), None], Some(true)),
            Some(false)
        );
        assert_eq!(
            observed_parity([None, Some(true), Some(false)], None),
            Some(false)
        );
        assert_eq!(observed_parity([Some(true); 3], None), Some(true));
        assert_eq!(observed_parity([Some(true); 3], Some(false)), Some(false));
        assert_eq!(observed_parity([], Some(true)), None);
    }

    #[test]
    fn execute_rejects_mismatched_inputs_before_the_first_arm() -> Result<()> {
        for w8 in [false, true] {
            let scratch = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditPins")?;
            let raw = create_execute_fixture(&scratch, w8)?;
            let mut keys = vec![
                "baseSha256",
                "checkerSha256",
                "parentSha256",
                "candidateSha256",
            ];
            if w8 {
                keys.push("commonAdapterSha256");
            }
            let mut runner = StubRunner::new(vec![connected_power()], BTreeMap::new());
            for key in keys {
                let mut bad = raw.clone();
                bad["pins"][key] = json!(hex_fill('9'));
                assert!(run_execute_with_runner(parse_execute(bad)?, &mut runner).is_err());
            }
            let mut missing = raw;
            missing["parentAdapterPath"] = Value::Null;
            assert!(run_execute_with_runner(parse_execute(missing)?, &mut runner).is_err());
            assert!(runner.recorded_invocations.is_empty());
        }
        Ok(())
    }

    #[test]
    fn execute_enforces_budget_prebuilt_checker_and_power_ineligibility() -> Result<()> {
        let scratch1 = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditGuards1")?;
        // 1. Missing prebuilt swiftModelCheckPath fails closed (zero compilation).
        let mut missing_checker = create_execute_fixture(&scratch1, false)?;
        missing_checker["swiftModelCheckPath"] = json!(scratch1.join("missing.exe"));
        assert!(run(missing_checker).is_err());

        // 2. Budget > 900s rejected; > 300s without reason rejected.
        let scratch_ceil = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditCeil")?;
        let mut over_ceiling = create_execute_fixture(&scratch_ceil, false)?;
        over_ceiling["aggregateDeadlineSeconds"] = json!(901);
        assert!(run(over_ceiling).is_err());

        let scratch_reason = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditReason")?;
        let mut no_reason = create_execute_fixture(&scratch_reason, false)?;
        no_reason["aggregateDeadlineSeconds"] = json!(600);
        assert!(run(no_reason).is_err());

        // 3. Budget exhaustion mid-schedule aborts cleanly.
        let scratch_budget = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditBudget")?;
        let raw_budget = create_execute_fixture(&scratch_budget, false)?;
        let req_budget = parse_execute(raw_budget)?;
        let metrics = BTreeMap::from([
            (ArmKind::OriginalDense, (1000.0, 2_000_000_000, "1".into())),
            (ArmKind::EditedDense, (980.0, 2_000_000_000, "2".into())),
            (ArmKind::EditedSparse, (850.0, 1_900_000_000, "2".into())),
        ]);
        let mut budget_runner = StubRunner::new(vec![connected_power()], metrics.clone());
        budget_runner.sleep_or_fail_on_call = Some(2);
        let failed = run_execute_with_runner(req_budget, &mut budget_runner)?;
        assert_eq!(failed["decision"], "ineligible");
        assert_eq!(failed["execution"]["status"], "incomplete");
        assert_eq!(failed["execution"]["scheduledInvocations"], 12);
        assert_eq!(failed["execution"]["completedInvocations"], 2);
        assert_eq!(
            failed["execution"]["failedInvocation"]["arm"],
            "edited-sparse"
        );
        assert_eq!(
            failed["execution"]["failedInvocation"]["powerBefore"]["acStatus"],
            "connected"
        );
        assert_eq!(
            failed["execution"]["failedInvocation"]["powerAfter"]["acStatus"],
            "connected"
        );
        assert_eq!(failed["power"]["aggregateAfter"]["acStatus"], "connected");
        assert_eq!(budget_runner.recorded_invocations.len(), 3);

        // 4. Preserve the observed power transition on the diagnostic receipt.
        let scratch2 = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditPower")?;
        let raw_power = create_execute_fixture(&scratch2, false)?;
        let req_power = parse_execute(raw_power)?;
        let disconnected = PowerSnapshot {
            ac_status: AcStatus::Disconnected,
            battery_saver: Some(false),
            charge_percent: Some(95),
        };
        let mut seq = vec![connected_power(); 8];
        seq.push(disconnected);
        seq.extend(std::iter::repeat_n(connected_power(), 30));
        let mut power_runner = StubRunner::new(seq, metrics);
        let power_receipt = run_execute_with_runner(req_power, &mut power_runner)?;
        assert_eq!(power_receipt["decision"], "ineligible");
        assert_eq!(power_receipt["power"]["matched"], false);

        // 5. Unknown host power status helper preserves explicit unknown.
        let unknown = parse_host_power_value(&json!({"status":"unknown"}));
        assert_eq!(unknown.ac_status, AcStatus::Unknown);

        // 6. Optional rollback_state_parity parsing and wall_ms fallback when evaluation_milliseconds is omitted.
        let digest = hex_fill('9');
        let expected = ForwardExpectation {
            tokens: &[1],
            backend: SwiftBackend::Scalar,
            row_workers: 1,
            adapter: None,
        };
        let mut line_without_eval = forward_step_fixture(&expected, 0, 1, &digest);
        line_without_eval["rollback_state_parity"] = json!(true);
        let parsed = parse_forward_stdout(&line_without_eval.to_string(), &expected, 123.0)?;
        assert_eq!(parsed.latency_ms, 123.0);
        assert_eq!(parsed.evaluation_ms, None);
        assert_eq!(parsed.rollback_state_parity, Some(true));
        assert!(parse_forward_stdout(
            "{\"event\":\"forward-step\",\"identity\":\"first\"}\n{\"event\":\"forward-step\",\"identity\":\"second\"}",
            &expected,
            123.0
        ).is_err());
        Ok(())
    }

    #[test]
    fn execute_admits_ordered_forward_tokens_controls_and_exact_logit_artifacts() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-WeightEditForwardAdmission")?;
        let digest = hex_fill('a');
        let expected = ForwardExpectation {
            tokens: &[17, 25],
            backend: SwiftBackend::Scalar,
            row_workers: 4,
            adapter: Some(ExpectedAdapter {
                sha256: &digest,
                scale_bits: "3f800000".into(),
                mode: "sparse-a",
            }),
        };
        let bytes = vec![0_u8; usize::try_from(BONSAI_LOGIT_BYTES).map_err(|err| err.to_string())?];
        let logit_sha256 = crate::identity::sha256(&bytes);
        let first = forward_step_fixture(&expected, 0, 17, &logit_sha256);
        let second = forward_step_fixture(&expected, 1, 25, &logit_sha256);
        let stdout = format!("{first}\n{second}\n");
        let output = parse_forward_stdout(&stdout, &expected, 15.0)?;
        assert!(output.forward_complete);
        assert_eq!(output.adapter_storage_bytes, Some(4_096_000));
        let deadline = Instant::now() + Duration::from_secs(20);
        assert!(verify_forward_artifacts(scratch.path(), &output, deadline).is_err());
        for position in 0..2 {
            fs::write(scratch.join(format!("logits-{position}.f32le")), &bytes)
                .map_err(|err| err.to_string())?;
        }
        verify_forward_artifacts(scratch.path(), &output, deadline)?;
        let mut altered = bytes;
        altered[0] = 1;
        fs::write(scratch.join("logits-0.f32le"), altered).map_err(|err| err.to_string())?;
        assert!(verify_forward_artifacts(scratch.path(), &output, deadline).is_err());

        for (key, value) in [
            ("position", json!(0)),
            ("input_token", json!(17)),
            ("identity", json!("another-graph")),
            ("backend_requested", json!("neon")),
            ("row_workers", json!(1)),
            ("logit_count", json!(1)),
            ("multiRankAdapterSha256", json!(hex_fill('b'))),
            ("multiRankAdapterStorageBytes", json!(8)),
            ("multiRankAdapterScaleBits", json!("00000000")),
            (
                "multiRankAdapterExecutionIdentity",
                json!("another-adapter"),
            ),
            ("multiRankAdapterExecutionMode", json!("dense")),
            (
                "logits",
                json!({"role":"logits-snapshot","name":"../outside.f32le","bytes":BONSAI_LOGIT_BYTES,"sha256":logit_sha256}),
            ),
        ] {
            let mut bad = second.clone();
            bad[key] = value;
            assert!(
                parse_forward_stdout(&format!("{first}\n{bad}"), &expected, 15.0).is_err(),
                "{key}"
            );
        }
        assert!(parse_forward_stdout(&format!("{second}\n{first}"), &expected, 15.0).is_err());
        assert!(parse_forward_stdout(&first.to_string(), &expected, 15.0).is_err());
        assert!(parse_forward_stdout(&format!("{stdout}{second}"), &expected, 15.0).is_err());
        let ambiguous = stdout.replacen("\"position\":0", "\"position\":1,\"position\":0", 1);
        assert_ne!(ambiguous, stdout);
        assert!(parse_forward_stdout(&ambiguous, &expected, 15.0).is_err());
        Ok(())
    }
}
