//! W4 direct `A`-factor refitting (`refit-a`) keeping `B`, `alpha`, target
//! inventory, and untouched sites fixed.
//!
//! Supports three deterministic pure-Rust modes:
//! - `activation-weighted-ridge`: EoRA-Wanda activation-weighted support selection
//!   followed by closed-form Cholesky ridge refitting on the retained support.
//! - `aligned-lp-fold`: converts a unit direction `u`, `sign`, `alpha`, and `scale`
//!   along existing `B` and solves the L1 sparse hinge LP directly for final `A_new`.
//! - `cans-neuron-scale`: closed-form capability-constrained per-coordinate scaling
//!   of `A` maximizing target-row alignment under a bounded preserve-row L2 distortion
//!   budget via Lagrangian bisection and KKT projection.

#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::weight_patch::solver::{self, Controls as LpControls, Row as LpRow, SolverMode};

use super::activation_edit::{
    WorkBudget, dot_f64, round_trip_factor_value, usize_to_f64, valid_identifier,
    validate_diagnostic_prompt_digests, validate_parent_digest, validate_target_linear_dims,
};
use super::gguf_adapter::{
    ExportDtype, ExportTensorPair, classify_families, read_lora_gguf_pairs_with_identity,
    sort_pairs_canonically, swift_base_dims_map, write_lora_gguf,
};
use super::transform::verify_published_adapter;
use super::{Operation, Request};

const MAX_REFIT_SITES: usize = 16;
const MIN_REFIT_ROWS: usize = 3;
const MAX_REFIT_ROWS: usize = 256;
const MAX_REFIT_ROWS_FILE_BYTES: u64 = 48 * 1024 * 1024;
const MAX_CAPTURE_RECEIPT_BYTES: u64 = 16 * 1024;
const CAPTURE_EXECUTION_PROFILE: &str = "experimental-ffn-cpu-scalar-unfused-v1";
const MAX_CHOLESKY_DIM: usize = 1_536;
const DEFAULT_RIDGE: f64 = 1e-3;
const DEFAULT_CANS_RIDGE: f64 = 1e-6;
const DEFAULT_TIME_BUDGET_MS: u64 = 10_000;
const MAX_TIME_BUDGET_MS: u64 = 30_000;
const DEFAULT_MIN_ALIGNMENT_COSINE: f64 = 0.5;
const DEFAULT_PRESERVE_DISTORTION_BUDGET: f64 = 0.01;

#[expect(
    clippy::as_conversions,
    reason = "Checked finite f64 LP activations narrow cleanly to f32 before solving."
)]
#[inline]
const fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

/// Strategy for direct `A`-factor refitting in `refit-a`.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(super) enum RefitAMode {
    #[default]
    ActivationWeightedRidge,
    AlignedLpFold,
    CansNeuronScale,
}

impl RefitAMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::ActivationWeightedRidge => "activation-weighted-ridge",
            Self::AlignedLpFold => "aligned-lp-fold",
            Self::CansNeuronScale => "cans-neuron-scale",
        }
    }

    const fn provenance_method(self) -> &'static str {
        match self {
            Self::ActivationWeightedRidge => "w4-refit-a-activation-weighted-ridge-v1",
            Self::AlignedLpFold => "w4-refit-a-aligned-lp-fold-v1",
            Self::CansNeuronScale => "w4-refit-a-cans-neuron-scale-v1",
        }
    }
}

/// Split assignment for one captured row in `refit-a`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(super) enum RefitSplit {
    Fit,
    Development,
}

/// Behavioral role of a row for `aligned-lp-fold` and `cans-neuron-scale`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub(super) enum RefitLabel {
    Target,
    Preserve,
}

/// Single captured activation row for `refit-a`.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct RefitRow {
    pub(super) sample_id: String,
    pub(super) group_id: String,
    pub(super) token_index: u32,
    pub(super) split: RefitSplit,
    #[serde(default)]
    pub(super) label: Option<RefitLabel>,
    pub(super) input: Vec<f32>,
    #[serde(default)]
    pub(super) target_output: Option<Vec<f32>>,
}

/// Per-site input specification for `refit-a`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct RefitSiteInput {
    pub(super) target: String,
    pub(super) rows: Vec<RefitRow>,
    pub(super) rows_path: Option<PathBuf>,
    pub(super) capture_receipt: Option<RefitCaptureReceiptPin>,
    pub(super) direction: Option<Vec<f32>>,
    pub(super) sign: Option<f64>,
    pub(super) scale: Option<f64>,
    pub(super) support_mask: Option<Vec<bool>>,
}

/// Independent pin for the original Prism refit-a-ffn capture receipt. The
/// receipt identifies a scalar research artifact, not a qualified model run.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct RefitCaptureReceiptPin {
    receipt_path: PathBuf,
    expected_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    producer_request: Option<ProducerRequestPin>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProducerRequestPin {
    path: PathBuf,
    expected_sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProducerRequest {
    schema_version: u32,
    capture_kind: String,
    model_path: PathBuf,
    adapter_path: Option<PathBuf>,
    adapter_scale_bits: String,
    weight_representation: String,
    layer: usize,
    runtime_source_commit: String,
    absolute_deadline_unix_ms: u64,
    capture_path: PathBuf,
    patch_path: Option<PathBuf>,
    #[serde(default)]
    omitted_groups: Option<Vec<usize>>,
    sequences: Vec<ProducerSequence>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ProducerSequence {
    sample_id: String,
    group_id: String,
    split: RefitSplit,
    #[serde(default)]
    label: Option<RefitLabel>,
    token_ids: Vec<u32>,
    capture_token_indices: Vec<u32>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CaptureSampleBinding {
    token_sha256: String,
    split: RefitSplit,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ProducerRequestBinding {
    request_sha256: String,
    runtime_source_commit: String,
    weight_representation: String,
    sequence_inventory_sha256: String,
    samples: BTreeMap<String, CaptureSampleBinding>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CaptureArtifact {
    role: String,
    name: String,
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct CaptureReceipt {
    event: String,
    rows: usize,
    capture_artifact: CaptureArtifact,
    execution_profile: String,
    adapter_sha256: String,
    adapter_scale: f32,
    adapter_scale_bits: String,
    adapter_target_count: usize,
    qualification: String,
    capture_kind: String,
    target: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CaptureBinding {
    receipt_sha256: String,
    rows_sha256: String,
    execution_profile: String,
    adapter_scale_bits: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    producer_request: Option<ProducerRequestBinding>,
}

fn bytes_sha256(bytes: &[u8]) -> crate::Result<String> {
    let mut hasher = crate::identity::Hasher::new()?;
    hasher.update(bytes)?;
    hasher.finalize_hex()
}

fn load_producer_request(
    pin: &ProducerRequestPin,
    receipt: &CaptureReceipt,
    rows: &[RefitRow],
) -> crate::Result<ProducerRequestBinding> {
    let bytes = crate::bounded_input::read_regular_file(
        &pin.path,
        256 * 1024,
        "Refit producer request exceeds its 256 KiB limit.",
    )?;
    let request_sha256 = bytes_sha256(&bytes)?;
    if request_sha256 != pin.expected_sha256 {
        return Err("Refit producer request differs from its independent SHA-256 pin.".into());
    }
    let request: ProducerRequest = crate::bounded_input::read_json_bytes(&bytes)?;
    if request.schema_version != 1
        || request.capture_kind != "refit-a-ffn"
        || !request.model_path.is_absolute()
        || !request
            .adapter_path
            .as_ref()
            .is_some_and(|path| path.is_absolute())
        || request.adapter_scale_bits != receipt.adapter_scale_bits
        || !matches!(
            request.weight_representation.as_str(),
            "Bonsai-2.5-PQ2_0" | "Bonsai-2.5-PTQ1_0"
        )
        || request.layer >= 64
        || receipt.target != format!("blk.{}.ffn_down.weight", request.layer)
        || !crate::identity::is_lower_hex(&request.runtime_source_commit, 40)
        || request.absolute_deadline_unix_ms == 0
        || !request.capture_path.is_absolute()
        || request
            .capture_path
            .file_name()
            .and_then(|name| name.to_str())
            != Some(receipt.capture_artifact.name.as_str())
        || request.patch_path.is_some()
        || request.omitted_groups.is_some()
        || !(1..=16).contains(&request.sequences.len())
        || !(MIN_REFIT_ROWS..=64).contains(&rows.len())
    {
        return Err("Refit producer request differs from the captured site, profile, scale or bounded inventory.".into());
    }
    let mut expected_rows = rows.iter();
    let mut samples = BTreeMap::new();
    let mut token_splits = BTreeMap::new();
    let mut tokens = 0_usize;
    let valid_id = |id: &str| {
        !id.is_empty()
            && id.len() <= 128
            && id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
    };
    for sequence in &request.sequences {
        tokens = tokens
            .checked_add(sequence.token_ids.len())
            .ok_or("Refit token count overflow.")?;
        let selected: BTreeSet<_> = sequence.capture_token_indices.iter().copied().collect();
        if !valid_id(&sequence.sample_id)
            || !valid_id(&sequence.group_id)
            || sequence.token_ids.is_empty()
            || tokens > 256
            || selected.is_empty()
            || selected.len() != sequence.capture_token_indices.len()
            || selected.iter().any(|&index| {
                usize::try_from(index).map_or(true, |index| index >= sequence.token_ids.len())
            })
            || sequence.token_ids.iter().any(|&token| token >= 248_320)
        {
            return Err("Invalid or unbounded refit producer sequence inventory.".into());
        }
        let digest = bytes_sha256(
            &serde_json::to_vec(&sequence.token_ids).map_err(|error| error.to_string())?,
        )?;
        if token_splits
            .insert(digest.clone(), sequence.split)
            .is_some_and(|prior| prior != sequence.split)
            || samples
                .insert(
                    sequence.sample_id.clone(),
                    CaptureSampleBinding {
                        token_sha256: digest,
                        split: sequence.split,
                    },
                )
                .is_some()
        {
            return Err("Refit producer repeats a sample or places the exact token sequence in both splits.".into());
        }
        for index in selected {
            let row = expected_rows
                .next()
                .ok_or("Missing selected refit producer row.")?;
            if row.sample_id != sequence.sample_id
                || row.group_id != sequence.group_id
                || row.token_index != index
                || row.split != sequence.split
                || row.label != sequence.label
            {
                return Err("Refit row sample, group, token position, split or label differs from the pinned producer sequence order.".into());
            }
        }
    }
    if expected_rows.next().is_some() {
        return Err("Surplus row outside pinned refit producer sequence inventory.".into());
    }
    let sequence_inventory_sha256 =
        bytes_sha256(&serde_json::to_vec(&request.sequences).map_err(|error| error.to_string())?)?;
    Ok(ProducerRequestBinding {
        request_sha256,
        runtime_source_commit: request.runtime_source_commit,
        weight_representation: request.weight_representation,
        sequence_inventory_sha256,
        samples,
    })
}

fn load_capture_rows(
    site: &RefitSiteInput,
    path: &Path,
    pin: &RefitCaptureReceiptPin,
    parent_sha256: &str,
    parent_target_count: usize,
) -> crate::Result<(Vec<RefitRow>, CaptureBinding)> {
    let receipt_bytes = crate::bounded_input::read_regular_file(
        &pin.receipt_path,
        MAX_CAPTURE_RECEIPT_BYTES,
        "Refit capture receipt JSON exceeds 16 KiB.",
    )?;
    let receipt_sha256 = bytes_sha256(&receipt_bytes)?;
    if receipt_sha256 != pin.expected_sha256 {
        return Err("Refit capture receipt SHA-256 differs from its independent pin.".into());
    }
    let receipt: CaptureReceipt = crate::bounded_input::read_json_bytes(&receipt_bytes)?;
    let artifact = &receipt.capture_artifact;
    if receipt.event != "ffn-probe-captured"
        || receipt.capture_kind != "refit-a-ffn"
        || receipt.qualification != "unqualified research capture"
        || receipt.execution_profile != CAPTURE_EXECUTION_PROFILE
        || receipt.adapter_sha256 != parent_sha256
        || receipt.adapter_target_count != parent_target_count
        || receipt.target != site.target
        || !receipt.target.ends_with(".ffn_down.weight")
        || !receipt.adapter_scale.is_finite()
        || !(0.0..=2.0).contains(&receipt.adapter_scale)
        || receipt.adapter_scale_bits != format!("{:08x}", receipt.adapter_scale.to_bits())
        || artifact.role != "refit-a-ffn-rows"
        || artifact.name.is_empty()
        || artifact.name.contains(['/', '\\', ':'])
        || !crate::identity::is_lower_hex(&artifact.sha256, 64)
        || artifact.bytes == 0
        || artifact.bytes > MAX_REFIT_ROWS_FILE_BYTES
        || !(MIN_REFIT_ROWS..=MAX_REFIT_ROWS).contains(&receipt.rows)
    {
        return Err("Refit capture receipt differs from its required parent, profile, site or artifact contract.".into());
    }
    let bytes = crate::bounded_input::read_regular_file(
        path,
        artifact.bytes,
        "Refit capture rows exceed their pinned byte length.",
    )?;
    if u64::try_from(bytes.len()).map_err(|error| error.to_string())? != artifact.bytes
        || bytes_sha256(&bytes)? != artifact.sha256
    {
        return Err("Refit rows differ from the capture receipt artifact identity.".into());
    }
    let rows: Vec<RefitRow> = crate::bounded_input::read_json_bytes(&bytes)?;
    if rows.len() != receipt.rows || rows.iter().any(|row| row.target_output.is_some()) {
        return Err(
            "Refit rows differ from the producer's activation-only artifact contract.".into(),
        );
    }
    let producer_request = pin
        .producer_request
        .as_ref()
        .map(|pin| load_producer_request(pin, &receipt, &rows))
        .transpose()?;
    Ok((
        rows,
        CaptureBinding {
            receipt_sha256,
            rows_sha256: receipt.capture_artifact.sha256,
            execution_profile: receipt.execution_profile,
            adapter_scale_bits: receipt.adapter_scale_bits,
            producer_request,
        },
    ))
}

/// Configuration payload for `refit-a`.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct RefitAConfig {
    pub(super) mode: RefitAMode,
    pub(super) expected_input_sha256: Option<String>,
    pub(super) allow_development_regression: bool,
    pub(super) export_dtype: Option<ExportDtype>,
    pub(super) time_budget_milliseconds: Option<u64>,
    pub(super) diagnostic_prompt_sha256s: Vec<String>,
    pub(super) ridge: Option<f64>,
    pub(super) keep_numerator: Option<usize>,
    pub(super) keep_denominator: Option<usize>,
    pub(super) max_nonzero_per_rank: Option<usize>,
    pub(super) lp_lambda: Option<f64>,
    pub(super) lp_target_penalty: Option<f64>,
    pub(super) lp_preserve_penalty: Option<f64>,
    pub(super) lp_delta: Option<f64>,
    pub(super) lp_epsilon: Option<f64>,
    pub(super) lp_max_iterations: Option<u32>,
    pub(super) lp_relative_gap_tolerance: Option<f64>,
    pub(super) lp_solver_mode: Option<SolverMode>,
    pub(super) min_alignment_cosine: Option<f64>,
    pub(super) allow_misaligned_direction: bool,
    pub(super) preserve_existing_output: Option<bool>,
    pub(super) preserve_distortion_budget: Option<f64>,
    pub(super) scale_min: Option<f64>,
    pub(super) scale_max: Option<f64>,
    pub(super) sites: Vec<RefitSiteInput>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RefitSiteHashView<'a> {
    target: &'a str,
    rows: &'a [RefitRow],
    direction: &'a Option<Vec<f32>>,
    sign: Option<f64>,
    scale: Option<f64>,
    support_mask: &'a Option<Vec<bool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    capture_binding: Option<&'a CaptureBinding>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct RefitInputHashView<'a> {
    schema_version: u32,
    operation: &'static str,
    source_adapter_sha256: &'a str,
    mode: RefitAMode,
    export_dtype: ExportDtype,
    alpha: f32,
    allow_development_regression: bool,
    diagnostic_prompt_sha256s: &'a [String],
    ridge: Option<f64>,
    keep_numerator: Option<usize>,
    keep_denominator: Option<usize>,
    max_nonzero_per_rank: Option<usize>,
    lp_lambda: Option<f64>,
    lp_target_penalty: Option<f64>,
    lp_preserve_penalty: Option<f64>,
    lp_delta: Option<f64>,
    lp_epsilon: Option<f64>,
    lp_max_iterations: Option<u32>,
    lp_relative_gap_tolerance: Option<f64>,
    lp_solver_mode: Option<SolverMode>,
    min_alignment_cosine: Option<f64>,
    allow_misaligned_direction: bool,
    preserve_existing_output: Option<bool>,
    preserve_distortion_budget: Option<f64>,
    scale_min: Option<f64>,
    scale_max: Option<f64>,
    sites: Vec<RefitSiteHashView<'a>>,
}

fn validate_unit_direction(
    direction: &[f32],
    out_features: usize,
    target: &str,
) -> crate::Result<()> {
    if direction.len() != out_features || direction.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "Site '{target}' direction length {} must match out_features {out_features} with finite values.",
            direction.len()
        ));
    }
    let norm = direction
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>()
        .sqrt();
    if !norm.is_finite() || (norm - 1.0).abs() > 1e-5 {
        return Err(format!(
            "Site '{target}' direction must have unit L2 norm within 1e-5 (got {norm})."
        ));
    }
    Ok(())
}

fn validate_refit_rows(
    rows: &[RefitRow],
    target: &str,
    mode: RefitAMode,
    has_direction: bool,
    expected_dims: Option<(usize, usize)>,
) -> crate::Result<()> {
    if !(MIN_REFIT_ROWS..=MAX_REFIT_ROWS).contains(&rows.len()) {
        return Err(format!(
            "Site '{target}' row count {} must be in {MIN_REFIT_ROWS}..={MAX_REFIT_ROWS}.",
            rows.len()
        ));
    }
    let mut groups = BTreeMap::new();
    let mut samples = BTreeMap::new();
    let mut inputs = BTreeMap::new();
    let mut tokens = BTreeSet::new();
    let mut fit_count = 0_usize;
    let mut dev_count = 0_usize;
    let mut fit_target = 0_usize;
    let mut fit_preserve = 0_usize;
    let first_in = rows[0].input.len();
    if first_in == 0 {
        return Err(format!(
            "Site '{target}' rows must have positive input lengths."
        ));
    }

    for row in rows {
        if !valid_identifier(&row.sample_id) || !valid_identifier(&row.group_id) {
            return Err(format!(
                "Site '{target}' row has empty, oversized, or control-char sampleId/groupId."
            ));
        }
        if let Some((in_f, out_f)) = expected_dims {
            if row.input.len() != in_f {
                return Err(format!(
                    "Site '{target}' row input length {} mismatch target in_features {in_f}.",
                    row.input.len()
                ));
            }
            if let Some(tgt) = &row.target_output
                && tgt.len() != out_f
            {
                return Err(format!(
                    "Site '{target}' row targetOutput length {} mismatch target out_features {out_f}.",
                    tgt.len()
                ));
            }
        } else if row.input.len() != first_in {
            return Err(format!(
                "Site '{target}' rows have inconsistent input dimensions."
            ));
        }
        if row.input.iter().any(|v| !v.is_finite())
            || row
                .target_output
                .as_ref()
                .is_some_and(|tgt| tgt.iter().any(|v| !v.is_finite()))
        {
            return Err(format!(
                "Site '{target}' row contains nonfinite input or targetOutput values."
            ));
        }
        if !tokens.insert((row.sample_id.as_str(), row.token_index)) {
            return Err(format!(
                "Site '{target}' contains duplicate (sampleId, tokenIndex) pair ({}, {}).",
                row.sample_id, row.token_index
            ));
        }
        for (map, key) in [
            (&mut groups, row.group_id.as_str()),
            (&mut samples, row.sample_id.as_str()),
        ] {
            if map
                .insert(key, row.split)
                .is_some_and(|split| split != row.split)
            {
                return Err(format!(
                    "Site '{target}' sampleId or groupId crosses fit/development splits."
                ));
            }
        }
        // Both signed zeros represent the same activation value.
        let input_bits: Vec<u32> = row
            .input
            .iter()
            .map(|v| if *v == 0.0 { 0 } else { v.to_bits() })
            .collect();
        if inputs
            .insert(input_bits, row.split)
            .is_some_and(|split| split != row.split)
        {
            return Err(format!(
                "Site '{target}' has identical F32 input vector crossing fit/development splits."
            ));
        }
        match row.split {
            RefitSplit::Fit => {
                fit_count += 1;
                match row.label {
                    Some(RefitLabel::Target) => fit_target += 1,
                    Some(RefitLabel::Preserve) => fit_preserve += 1,
                    None => {}
                }
            }
            RefitSplit::Development => dev_count += 1,
        }
        if matches!(
            mode,
            RefitAMode::AlignedLpFold | RefitAMode::CansNeuronScale
        ) && row.label.is_none()
        {
            return Err(format!(
                "Site '{target}' requires explicit row label (target/preserve) for {}.",
                mode.as_str()
            ));
        }
        if mode == RefitAMode::CansNeuronScale
            && !has_direction
            && row.label == Some(RefitLabel::Target)
            && row.target_output.is_none()
        {
            return Err(format!(
                "Site '{target}' cans-neuron-scale requires site.direction or row.targetOutput on all target rows (fit and development)."
            ));
        }
    }
    if fit_count < 2 || dev_count == 0 {
        return Err(format!(
            "Site '{target}' requires at least 2 fit rows and 1 development row (got fit={fit_count}, development={dev_count})."
        ));
    }
    if matches!(
        mode,
        RefitAMode::AlignedLpFold | RefitAMode::CansNeuronScale
    ) && (fit_target == 0 || fit_preserve == 0)
    {
        return Err(format!(
            "Site '{target}' requires at least 1 target fit row and 1 preserve fit row for {}.",
            mode.as_str()
        ));
    }
    Ok(())
}

/// Validates `refitAConfig` syntax, bounds, split isolation, and mode parameters.
pub(super) fn validate_refit_a_config(config: &RefitAConfig) -> crate::Result<()> {
    validate_parent_digest(config.expected_input_sha256.as_deref(), "refitAConfig")?;
    let _ = validate_diagnostic_prompt_digests(&config.diagnostic_prompt_sha256s, "refitAConfig")?;
    let budget_ms = config
        .time_budget_milliseconds
        .unwrap_or(DEFAULT_TIME_BUDGET_MS);
    if !(1..=MAX_TIME_BUDGET_MS).contains(&budget_ms) {
        return Err(format!(
            "refitAConfig.timeBudgetMilliseconds must be in 1..={MAX_TIME_BUDGET_MS}, got {budget_ms}."
        ));
    }
    if !(1..=MAX_REFIT_SITES).contains(&config.sites.len()) {
        return Err(format!(
            "refitAConfig.sites must contain 1..={MAX_REFIT_SITES} entries."
        ));
    }
    // Source-bound mode cannot mix independently pinned producer observations
    // with unbound rows and then advertise a partially sourced fit receipt.
    let pinned_count = config
        .sites
        .iter()
        .filter(|site| site.capture_receipt.is_some())
        .count();
    if pinned_count != 0 && pinned_count != config.sites.len() {
        return Err(
            "Choose pinned capture receipts for all refit sites or exploratory rows for all sites."
                .into(),
        );
    }

    match (config.keep_numerator, config.keep_denominator) {
        (Some(num), Some(den)) if num >= 1 && num <= den && den <= 1_024 => {}
        (None, None) => {}
        _ => return Err("refitAConfig keepNumerator/keepDenominator must both be supplied and satisfy 1 <= num <= den <= 1024.".into()),
    }
    if config.max_nonzero_per_rank == Some(0) {
        return Err("refitAConfig.maxNonzeroPerRank must be positive.".into());
    }

    match config.mode {
        RefitAMode::ActivationWeightedRidge => {
            let ridge = config.ridge.unwrap_or(DEFAULT_RIDGE);
            if !ridge.is_finite() || !(1e-10..=1e6).contains(&ridge) {
                return Err(format!(
                    "refitAConfig.ridge must be finite and in [1e-10, 1e6], got {ridge}."
                ));
            }
            if config.keep_numerator.is_none() && config.max_nonzero_per_rank.is_none() {
                return Err("activation-weighted-ridge requires keepNumerator/keepDenominator or maxNonzeroPerRank.".into());
            }
        }
        RefitAMode::AlignedLpFold => {
            let positive = |v: f64| v.is_finite() && (1e-12..=1e6).contains(&v);
            let lambda = config.lp_lambda.unwrap_or(1.0);
            let tp = config.lp_target_penalty.unwrap_or(10.0);
            let pp = config.lp_preserve_penalty.unwrap_or(10.0);
            let delta = config.lp_delta.unwrap_or(1.0);
            let eps = config.lp_epsilon.unwrap_or(0.01);
            let max_iters = config.lp_max_iterations.unwrap_or(10_000);
            let gap_tol = config.lp_relative_gap_tolerance.unwrap_or(0.0001);
            let min_cos = config
                .min_alignment_cosine
                .unwrap_or(DEFAULT_MIN_ALIGNMENT_COSINE);
            if !positive(lambda)
                || !positive(tp)
                || !positive(pp)
                || !positive(delta)
                || !eps.is_finite()
                || !(0.0..=1e6).contains(&eps)
                || !(1..=20_000).contains(&max_iters)
                || !gap_tol.is_finite()
                || !(1e-8..=0.01).contains(&gap_tol)
                || !min_cos.is_finite()
                || !(0.0..=1.0).contains(&min_cos)
            {
                return Err(
                    "refitAConfig LP controls exceed finite numerical or iteration bounds.".into(),
                );
            }
        }
        RefitAMode::CansNeuronScale => {
            let ridge = config.ridge.unwrap_or(DEFAULT_CANS_RIDGE);
            let budget = config
                .preserve_distortion_budget
                .unwrap_or(DEFAULT_PRESERVE_DISTORTION_BUDGET);
            let s_min = config.scale_min.unwrap_or(0.0);
            let s_max = config.scale_max.unwrap_or(2.0);
            if !ridge.is_finite() || !(1e-12..=1e6).contains(&ridge) {
                return Err(format!(
                    "refitAConfig.ridge for cans-neuron-scale must be in [1e-12, 1e6], got {ridge}."
                ));
            }
            if !budget.is_finite() || !(0.0..=1e6).contains(&budget) {
                return Err(format!(
                    "refitAConfig.preserveDistortionBudget must be in [0.0, 1e6], got {budget}."
                ));
            }
            if !s_min.is_finite()
                || !s_max.is_finite()
                || !(0.0..=1.0).contains(&s_min)
                || !(1.0..=100.0).contains(&s_max)
                || s_min > s_max
            {
                return Err(
                    "refitAConfig scaleMin/scaleMax must satisfy 0.0 <= scaleMin <= 1.0 <= scaleMax <= 100.0."
                        .into(),
                );
            }
        }
    }

    let mut seen_targets = BTreeSet::new();
    for site in &config.sites {
        if site.target.trim().is_empty() {
            return Err("refitAConfig.sites contains an empty target name.".into());
        }
        if !seen_targets.insert(site.target.as_str()) {
            return Err(format!(
                "Duplicate target '{}' in refitAConfig.sites.",
                site.target
            ));
        }
        let has_inline = !site.rows.is_empty();
        let has_path = site.rows_path.is_some();
        if has_inline == has_path {
            return Err(format!(
                "Site '{}' must supply exactly one of non-empty rows or rowsPath.",
                site.target
            ));
        }
        if let Some(pin) = &site.capture_receipt {
            if !has_path || config.expected_input_sha256.is_none() {
                return Err("captureReceipt requires rowsPath and expectedInputSha256.".into());
            }
            if !crate::identity::is_lower_hex(&pin.expected_sha256, 64) {
                return Err(
                    "captureReceipt.expectedSha256 must be a lowercase SHA-256 digest.".into(),
                );
            }
            bonsai_artifacts::validate_external_path(&pin.receipt_path)
                .map_err(|e| e.to_string())?;
            if let Some(request) = &pin.producer_request {
                if !crate::identity::is_lower_hex(&request.expected_sha256, 64) {
                    return Err("captureReceipt.producerRequest.expectedSha256 must be a lowercase SHA-256 digest.".into());
                }
                bonsai_artifacts::validate_external_path(&request.path)
                    .map_err(|e| e.to_string())?;
            }
        }
        if let Some(path) = &site.rows_path {
            bonsai_artifacts::validate_external_path(path).map_err(|e| e.to_string())?;
        } else {
            validate_refit_rows(
                &site.rows,
                &site.target,
                config.mode,
                site.direction.is_some(),
                None,
            )?;
        }
        if let Some(sign) = site.sign
            && sign != 1.0
            && sign != -1.0
        {
            return Err(format!(
                "Site '{}' sign must be 1.0 or -1.0, got {sign}.",
                site.target
            ));
        }
        if let Some(scale) = site.scale
            && (!scale.is_finite() || !(1e-12..=1e6).contains(&scale))
        {
            return Err(format!(
                "Site '{}' scale must be finite and in [1e-12, 1e6], got {scale}.",
                site.target
            ));
        }
        match config.mode {
            RefitAMode::ActivationWeightedRidge => {
                if site.direction.is_some()
                    || site.sign.is_some()
                    || site.scale.is_some()
                    || site.support_mask.is_some()
                {
                    return Err(format!(
                        "Site '{}' direction/sign/scale/supportMask are not supported in activation-weighted-ridge mode.",
                        site.target
                    ));
                }
            }
            RefitAMode::AlignedLpFold => {
                if site.direction.is_none() {
                    return Err(format!(
                        "Site '{}' requires direction in aligned-lp-fold mode.",
                        site.target
                    ));
                }
            }
            RefitAMode::CansNeuronScale => {
                if site.support_mask.is_some() {
                    return Err(format!(
                        "Site '{}' supportMask is not supported in cans-neuron-scale mode.",
                        site.target
                    ));
                }
                if let Some(scale) = site.scale
                    && (scale - 1.0).abs() > 1e-12
                {
                    return Err(format!(
                        "Site '{}' scale ({scale}) != 1.0 is not supported in cans-neuron-scale mode.",
                        site.target
                    ));
                }
            }
        }
    }
    Ok(())
}

/// A development group must be unseen by the *whole candidate*, not only by
/// the site whose error is being computed. The same sample may appear at
/// multiple sites, but only with one group, split and role.
fn validate_cross_site_splits(resolved_rows: &[Vec<RefitRow>]) -> crate::Result<()> {
    let mut groups = BTreeMap::new();
    let mut samples = BTreeMap::new();
    for row in resolved_rows.iter().flatten() {
        if groups
            .insert(row.group_id.as_str(), row.split)
            .is_some_and(|previous| previous != row.split)
            || samples
                .insert(
                    row.sample_id.as_str(),
                    (row.group_id.as_str(), row.split, row.label),
                )
                .is_some_and(|previous| previous != (row.group_id.as_str(), row.split, row.label))
        {
            return Err("Refit sample/group identity differs across capture sites or crosses fit/development splits.".into());
        }
    }
    Ok(())
}

/// Different sites of one captured candidate must use a single parent scale
/// and scalar activation profile, not independently valid but incomparable
/// producer observations.
fn validate_capture_bindings(bindings: &[Option<CaptureBinding>]) -> crate::Result<()> {
    if let Some(first) = bindings.iter().flatten().next() {
        let mut receipts = BTreeSet::new();
        let mut samples = BTreeMap::new();
        let mut token_splits = BTreeMap::new();
        for binding in bindings {
            let binding = binding
                .as_ref()
                .ok_or("Mixed pinned and exploratory refit capture bindings.")?;
            if binding.adapter_scale_bits != first.adapter_scale_bits
                || binding.execution_profile != first.execution_profile
                || !receipts.insert(&binding.receipt_sha256)
            {
                return Err("Refit capture receipts must be distinct and use one adapter scale and execution profile across all sites.".into());
            }
            match (&first.producer_request, &binding.producer_request) {
                (Some(expected), Some(request)) if expected.runtime_source_commit == request.runtime_source_commit
                    && expected.weight_representation == request.weight_representation => {
                        for (sample, observation) in &request.samples {
                            if samples.insert(sample, (&observation.token_sha256, observation.split))
                                .is_some_and(|prior| prior != (&observation.token_sha256, observation.split))
                                || token_splits.insert(&observation.token_sha256, observation.split)
                                    .is_some_and(|prior| prior != observation.split)
                            {
                                return Err("Refit capture requests disagree on sample tokens or leak exact token sequences across splits.".into());
                            }
                        }
                    }
                (None, None) => {}
                _ => return Err("Refit capture requests must all be pinned with one declared source revision and representation, or all be legacy receipts.".into()),
            }
        }
    }
    Ok(())
}

fn compute_effective_delta_outputs(
    a_raw: &[f64],
    b_raw: &[f64],
    rank: usize,
    in_features: usize,
    out_features: usize,
    alpha: f32,
    rows: &[RefitRow],
) -> Vec<Vec<f64>> {
    let scale = f64::from(alpha) / usize_to_f64(rank);
    let mut hidden = vec![0.0_f64; rank];
    let mut outputs = Vec::with_capacity(rows.len());
    for row in rows {
        for (r, h_dst) in hidden.iter_mut().enumerate() {
            let off = r * in_features;
            *h_dst = a_raw[off..off + in_features]
                .iter()
                .zip(&row.input)
                .map(|(&a, &x)| a * f64::from(x))
                .sum();
        }
        let mut out = vec![0.0_f64; out_features];
        for (o, out_val) in out.iter_mut().enumerate() {
            let b_off = o * rank;
            let mut acc = 0.0_f64;
            for r in 0..rank {
                acc += b_raw[b_off + r] * hidden[r];
            }
            *out_val = scale * acc;
        }
        outputs.push(out);
    }
    outputs
}

fn split_mse_against(
    preds: &[Vec<f64>],
    refs: &[Vec<f64>],
    rows: &[RefitRow],
) -> crate::Result<(f64, f64)> {
    let mut fit_sq = 0.0_f64;
    let mut fit_cells = 0_usize;
    let mut dev_sq = 0.0_f64;
    let mut dev_cells = 0_usize;
    for ((pred, reference), row) in preds.iter().zip(refs).zip(rows) {
        let mut row_sq = 0.0_f64;
        for (&p, &r) in pred.iter().zip(reference) {
            let d = p - r;
            row_sq += d * d;
        }
        match row.split {
            RefitSplit::Fit => {
                fit_sq += row_sq;
                fit_cells += pred.len();
            }
            RefitSplit::Development => {
                dev_sq += row_sq;
                dev_cells += pred.len();
            }
        }
    }
    if !fit_sq.is_finite() || !dev_sq.is_finite() || fit_cells == 0 || dev_cells == 0 {
        return Err("Nonfinite or empty split MSE in refit-a.".into());
    }
    Ok((
        fit_sq / usize_to_f64(fit_cells),
        dev_sq / usize_to_f64(dev_cells),
    ))
}

fn round_trip_a_factors(
    a_raw_f64: &[f64],
    out_dtype: ExportDtype,
) -> crate::Result<(Vec<f32>, Vec<f64>)> {
    let mut a_f32 = Vec::with_capacity(a_raw_f64.len());
    let mut a_eval = Vec::with_capacity(a_raw_f64.len());
    for &v in a_raw_f64 {
        let (_, veff) = round_trip_factor_value(v, out_dtype, "refitted lora_a")?;
        // A decoded F16 is exactly representable as F32. Count support and
        // publish the same round-trip values that numerical checks evaluate.
        a_f32.push(f64_to_f32(veff));
        a_eval.push(veff);
    }
    Ok((a_f32, a_eval))
}

fn per_rank_nonzero_counts(a_f32: &[f32], rank: usize, in_features: usize) -> Vec<usize> {
    (0..rank)
        .map(|r| {
            let off = r * in_features;
            a_f32[off..off + in_features]
                .iter()
                .filter(|&&v| v != 0.0)
                .count()
        })
        .collect()
}

fn resolve_keep_per_rank(config: &RefitAConfig, in_features: usize) -> crate::Result<usize> {
    let mut keep = in_features;
    if let (Some(num), Some(den)) = (config.keep_numerator, config.keep_denominator) {
        let frac = in_features
            .checked_mul(num)
            .ok_or("Sparsity keep count overflow.")?
            .div_ceil(den)
            .clamp(1, in_features);
        keep = keep.min(frac);
    }
    if let Some(max_nz) = config.max_nonzero_per_rank {
        keep = keep.min(max_nz.clamp(1, in_features));
    }
    Ok(keep)
}

fn solve_activation_weighted_ridge_site(
    pair: &ExportTensorPair,
    alpha: f32,
    out_dtype: ExportDtype,
    rows: &[RefitRow],
    config: &RefitAConfig,
    budget: &mut WorkBudget,
) -> crate::Result<(Vec<f32>, Value, bool)> {
    let rank = pair.rank;
    let in_f = pair.in_features;
    let out_f = pair.out_features;
    let keep_k = resolve_keep_per_rank(config, in_f)?;
    let ridge = config.ridge.unwrap_or(DEFAULT_RIDGE);
    let scale = f64::from(alpha) / usize_to_f64(rank);

    let a_old: Vec<f64> = pair.lora_a_f32.iter().copied().map(f64::from).collect();
    let b_raw: Vec<f64> = pair.lora_b_f32.iter().copied().map(f64::from).collect();
    let fit_rows: Vec<&RefitRow> = rows.iter().filter(|r| r.split == RefitSplit::Fit).collect();
    let n_fit = fit_rows.len();

    // 1. Compute rms(h_j) strictly on fit activations.
    let mut rms = vec![0.0_f64; in_f];
    for row in &fit_rows {
        budget.charge(in_f)?;
        for (dst, &x) in rms.iter_mut().zip(&row.input) {
            let xf = f64::from(x);
            *dst += xf * xf;
        }
    }
    let n_fit_f64 = usize_to_f64(n_fit);
    for dst in &mut rms {
        *dst = (*dst / n_fit_f64).sqrt();
    }

    // 2. Select top-K coordinates per rank by |A_{r,j}| * rms(h_j).
    let mut support_per_rank: Vec<Vec<usize>> = Vec::with_capacity(rank);
    let mut support_mask = vec![false; rank * in_f];
    let mut a_pruned = vec![0.0_f64; rank * in_f];
    for r in 0..rank {
        let off = r * in_f;
        let mut cols: Vec<(f64, f64, usize)> = (0..in_f)
            .map(|j| {
                let a_abs = a_old[off + j].abs();
                (a_abs * rms[j], a_abs, j)
            })
            .collect();
        cols.sort_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then_with(|| right.1.total_cmp(&left.1))
                .then_with(|| left.2.cmp(&right.2))
        });
        let mut kept: Vec<usize> = cols.into_iter().take(keep_k).map(|(_, _, j)| j).collect();
        kept.sort_unstable();
        for &j in &kept {
            support_mask[off + j] = true;
            a_pruned[off + j] = a_old[off + j];
        }
        support_per_rank.push(kept);
    }

    // Baseline outputs: dense A_old reference and pruned-without-refit baseline.
    let ref_outputs =
        compute_effective_delta_outputs(&a_old, &b_raw, rank, in_f, out_f, alpha, rows);
    let pruned_outputs =
        compute_effective_delta_outputs(&a_pruned, &b_raw, rank, in_f, out_f, alpha, rows);
    let (before_fit_mse, before_dev_mse) = split_mse_against(&pruned_outputs, &ref_outputs, rows)?;

    // 3. Factor G_B = s^2 B^T B = M_B^T M_B where M_B is [k_B x rank].
    let mut g_b = vec![0.0_f64; rank * rank];
    for i in 0..rank {
        for j in i..rank {
            let mut dot = 0.0_f64;
            for o in 0..out_f {
                dot += b_raw[o * rank + i] * b_raw[o * rank + j];
            }
            let scaled = (scale * scale) * dot;
            g_b[i * rank + j] = scaled;
            g_b[j * rank + i] = scaled;
        }
    }
    budget.charge(out_f * rank * rank)?;
    let (eig_b, q_b) = crate::dense_linalg::symmetric_eigen_psd_f64(&g_b, rank)?;
    let max_eig_b = eig_b.first().copied().unwrap_or(0.0);
    let mut m_b: Vec<Vec<f64>> = Vec::new();
    for (ev, q) in eig_b.into_iter().zip(q_b) {
        if ev.is_finite() && ev > max_eig_b * 1e-18 && ev > 0.0 {
            let root = ev.sqrt();
            m_b.push(q.into_iter().map(|v| v * root).collect());
        }
    }
    let k_b = m_b.len();

    // 4. Pruning residual r_i = A_{old, S^c} h_i in R^rank.
    let mut r_mat = vec![vec![0.0_f64; rank]; n_fit];
    for (i, row) in fit_rows.iter().enumerate() {
        for r in 0..rank {
            let off = r * in_f;
            let mut acc = 0.0_f64;
            for (j, &x) in row.input.iter().enumerate() {
                if !support_mask[off + j] {
                    acc += a_old[off + j] * f64::from(x);
                }
            }
            r_mat[i][r] = acc;
        }
    }

    let total_support: usize = support_per_rank.iter().map(Vec::len).sum();
    let dual_dim = k_b * n_fit;
    let mut a_new = a_pruned.clone();

    if k_b > 0 && total_support > 0 {
        let mut support_coords: Vec<(usize, usize)> = Vec::with_capacity(total_support);
        for (r, cols) in support_per_rank.iter().enumerate() {
            for &j in cols {
                support_coords.push((r, j));
            }
        }

        if total_support <= dual_dim && total_support <= MAX_CHOLESKY_DIM {
            // Exact primal Cholesky: (A^T A + mu I) delta = A^T b
            budget.charge(total_support * total_support * (k_b + 1))?;
            let mut h_mat = vec![0.0_f64; total_support * total_support];
            let mut rhs = vec![0.0_f64; total_support];

            // Precompute rank-level fit residuals projected by G_B: g_r[i] = G_B r_i
            let mut g_b_full = vec![0.0_f64; rank * rank];
            for a_row in &m_b {
                for r1 in 0..rank {
                    for r2 in 0..rank {
                        g_b_full[r1 * rank + r2] += a_row[r1] * a_row[r2];
                    }
                }
            }

            // Compute X_fit Gram on support: for each pair (c1=(r1,j1), c2=(r2,j2))
            // (A^T A)_{c1,c2} = G_B[r1, r2] * sum_i h_{i,j1} h_{i,j2}
            for (p, &(r1, j1)) in support_coords.iter().enumerate() {
                let mut rhs_acc = 0.0_f64;
                for (i, row) in fit_rows.iter().enumerate() {
                    let h_ij = f64::from(row.input[j1]);
                    if h_ij == 0.0 {
                        continue;
                    }
                    let mut gb_r = 0.0_f64;
                    for r2 in 0..rank {
                        gb_r += g_b_full[r1 * rank + r2] * r_mat[i][r2];
                    }
                    rhs_acc += h_ij * gb_r;
                }
                rhs[p] = rhs_acc;

                for (q, &(r2, j2)) in support_coords.iter().enumerate().skip(p) {
                    let gb_12 = g_b_full[r1 * rank + r2];
                    let mut x_dot = 0.0_f64;
                    for row in &fit_rows {
                        x_dot += f64::from(row.input[j1]) * f64::from(row.input[j2]);
                    }
                    let val = gb_12 * x_dot;
                    h_mat[p * total_support + q] = val;
                    h_mat[q * total_support + p] = val;
                }
                h_mat[p * total_support + p] += ridge;
            }
            let chol = crate::dense_linalg::CholeskyFactor::from_row_major_f64(
                &h_mat,
                total_support,
                "Realignment normal-equation system is not numerically positive definite.",
            )?;
            chol.solve_in_place_f64(&mut rhs)?;
            for (&(r, j), &delta) in support_coords.iter().zip(&rhs) {
                a_new[r * in_f + j] += delta;
            }
        } else if dual_dim <= MAX_CHOLESKY_DIM {
            // Exact Woodbury dual Cholesky: delta = A^T (A A^T + mu I)^{-1} b
            budget.charge(dual_dim * dual_dim * (n_fit + 1) + rank * n_fit * n_fit)?;
            let mut k_ranks = vec![vec![0.0_f64; n_fit * n_fit]; rank];
            for (r, cols) in support_per_rank.iter().enumerate() {
                for i1 in 0..n_fit {
                    for i2 in i1..n_fit {
                        let mut dot = 0.0_f64;
                        for &j in cols {
                            dot +=
                                f64::from(fit_rows[i1].input[j]) * f64::from(fit_rows[i2].input[j]);
                        }
                        k_ranks[r][i1 * n_fit + i2] = dot;
                        k_ranks[r][i2 * n_fit + i1] = dot;
                    }
                }
            }

            let mut gram = vec![0.0_f64; dual_dim * dual_dim];
            let mut rhs = vec![0.0_f64; dual_dim];
            for a1 in 0..k_b {
                for i1 in 0..n_fit {
                    let row_idx = a1 * n_fit + i1;
                    rhs[row_idx] = dot_f64(&m_b[a1], &r_mat[i1]);
                    for a2 in a1..k_b {
                        let i2_start = if a2 == a1 { i1 } else { 0 };
                        for i2 in i2_start..n_fit {
                            let col_idx = a2 * n_fit + i2;
                            let mut val = 0.0_f64;
                            for r in 0..rank {
                                val += m_b[a1][r] * m_b[a2][r] * k_ranks[r][i1 * n_fit + i2];
                            }
                            gram[row_idx * dual_dim + col_idx] = val;
                            gram[col_idx * dual_dim + row_idx] = val;
                        }
                    }
                    gram[row_idx * dual_dim + row_idx] += ridge;
                }
            }
            let chol = crate::dense_linalg::CholeskyFactor::from_row_major_f64(
                &gram,
                dual_dim,
                "Realignment normal-equation system is not numerically positive definite.",
            )?;
            chol.solve_in_place_f64(&mut rhs)?;

            for (r, cols) in support_per_rank.iter().enumerate() {
                for i in 0..n_fit {
                    let mut weight = 0.0_f64;
                    for a in 0..k_b {
                        weight += m_b[a][r] * rhs[a * n_fit + i];
                    }
                    if weight == 0.0 {
                        continue;
                    }
                    for &j in cols {
                        a_new[r * in_f + j] += weight * f64::from(fit_rows[i].input[j]);
                    }
                }
            }
        } else {
            return Err(format!(
                "Site '{}' ridge normal system ({total_support} primal, {dual_dim} dual) exceeds Cholesky cap {MAX_CHOLESKY_DIM}.",
                pair.gguf_base_name
            ));
        }
    }

    // Re-enforce zero outside retained support before rounding to target dtype.
    for (idx, val) in a_new.iter_mut().enumerate() {
        if !support_mask[idx] {
            *val = 0.0;
        }
    }
    let (a_f32, a_eval) = round_trip_a_factors(&a_new, out_dtype)?;
    let nnz_per_rank = per_rank_nonzero_counts(&a_f32, rank, in_f);
    let max_rank_nnz = nnz_per_rank.iter().copied().max().unwrap_or(0);
    if max_rank_nnz > keep_k {
        return Err(format!(
            "Site '{}' final A sparsity {max_rank_nnz} exceeded keep budget {keep_k}.",
            pair.gguf_base_name
        ));
    }

    let after_outputs =
        compute_effective_delta_outputs(&a_eval, &b_raw, rank, in_f, out_f, alpha, rows);
    let (after_fit_mse, after_dev_mse) = split_mse_against(&after_outputs, &ref_outputs, rows)?;
    let regressed = after_dev_mse > before_dev_mse * (1.0 + 1e-12);

    let diag = json!({
        "target": pair.gguf_base_name,
        "mode": config.mode.as_str(),
        "rank": rank,
        "inFeatures": in_f,
        "keepPerRank": keep_k,
        "perRankNonzeroCounts": nnz_per_rank,
        "maxRankNonzero": max_rank_nnz,
        "totalNonzeroA": nnz_per_rank.iter().sum::<usize>(),
        "ridge": ridge,
        "beforePrunedFitMse": before_fit_mse,
        "beforePrunedDevelopmentMse": before_dev_mse,
        "afterFitMse": after_fit_mse,
        "afterDevelopmentMse": after_dev_mse,
        "regressed": regressed,
    });
    Ok((a_f32, diag, regressed))
}

fn solve_aligned_lp_fold_site(
    pair: &ExportTensorPair,
    alpha: f32,
    out_dtype: ExportDtype,
    rows: &[RefitRow],
    site: &RefitSiteInput,
    config: &RefitAConfig,
    remaining_budget: Duration,
    budget: &mut WorkBudget,
) -> crate::Result<Result<(Vec<f32>, Value, bool), Value>> {
    let started = Instant::now();
    let rank = pair.rank;
    let in_f = pair.in_features;
    let out_f = pair.out_features;
    let direction = site
        .direction
        .as_ref()
        .ok_or_else(|| format!("Site '{}' requires direction.", pair.gguf_base_name))?;
    validate_unit_direction(direction, out_f, &pair.gguf_base_name)?;
    let sign = site.sign.unwrap_or(1.0);
    let scale_mul = site.scale.unwrap_or(1.0);
    let min_cos = config
        .min_alignment_cosine
        .unwrap_or(DEFAULT_MIN_ALIGNMENT_COSINE);
    let preserve_existing = config.preserve_existing_output.unwrap_or(true);

    let a_old: Vec<f64> = pair.lora_a_f32.iter().copied().map(f64::from).collect();
    let b_raw: Vec<f64> = pair.lora_b_f32.iter().copied().map(f64::from).collect();
    let u_f64: Vec<f64> = direction.iter().copied().map(f64::from).collect();

    let b_cols: Vec<Vec<f64>> = (0..rank)
        .map(|r| (0..out_f).map(|o| b_raw[o * rank + r]).collect())
        .collect();
    let qr_b = crate::dense_linalg::thin_qr_columns_f64(&b_cols, 1e-12)?;
    let alignment_cosine = if qr_b.q_cols.is_empty() {
        0.0
    } else {
        qr_b.q_cols
            .iter()
            .map(|q| dot_f64(q, &u_f64).powi(2))
            .sum::<f64>()
            .clamp(0.0, 1.0)
            .sqrt()
    };
    if !config.allow_misaligned_direction && alignment_cosine < min_cos {
        return Err(format!(
            "Site '{}' direction alignment cosine {alignment_cosine:.6} against B span is below minAlignmentCosine {min_cos:.6}.",
            pair.gguf_base_name
        ));
    }

    let lora_scale = f64::from(alpha) / usize_to_f64(rank);
    let eff_scale = sign * scale_mul * lora_scale;
    let couplings: Vec<f64> = b_cols
        .iter()
        .map(|col| eff_scale * dot_f64(&u_f64, col))
        .collect();
    let max_c = couplings.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_c <= 1e-12 {
        return Err(format!(
            "Site '{}' direction is orthogonal to B column span (zero coupling).",
            pair.gguf_base_name
        ));
    }
    let coupled_ranks: Vec<usize> = (0..rank)
        .filter(|&r| couplings[r].abs() > 1e-12 * max_c)
        .collect();
    let lp_width = coupled_ranks.len() * in_f;

    let expanded_mask: Option<Vec<bool>> = match &site.support_mask {
        Some(mask) if mask.len() == in_f => {
            let mut out = Vec::with_capacity(lp_width);
            for _ in &coupled_ranks {
                out.extend_from_slice(mask);
            }
            Some(out)
        }
        Some(mask) if mask.len() == rank * in_f => {
            let mut out = Vec::with_capacity(lp_width);
            for &r in &coupled_ranks {
                out.extend_from_slice(&mask[r * in_f..(r + 1) * in_f]);
            }
            Some(out)
        }
        Some(mask) => {
            return Err(format!(
                "Site '{}' supportMask length {} must equal in_features ({in_f}) or rank*in_features ({}).",
                pair.gguf_base_name,
                mask.len(),
                rank * in_f
            ));
        }
        None => None,
    };
    if expanded_mask
        .as_ref()
        .is_some_and(|mask| !mask.iter().any(|&flag| flag))
    {
        return Err(format!(
            "Site '{}' supportMask must allow at least one coordinate.",
            pair.gguf_base_name
        ));
    }

    let delta = config.lp_delta.unwrap_or(1.0);
    let epsilon = config.lp_epsilon.unwrap_or(0.01);
    let target_penalty = config.lp_target_penalty.unwrap_or(10.0);
    let preserve_penalty = config.lp_preserve_penalty.unwrap_or(10.0);

    let fit_rows: Vec<&RefitRow> = rows.iter().filter(|r| r.split == RefitSplit::Fit).collect();
    let mut lp_acts: Vec<Vec<f32>> = Vec::with_capacity(fit_rows.len());
    let mut lp_offsets: Vec<f64> = Vec::with_capacity(fit_rows.len());
    let mut lp_is_target: Vec<bool> = Vec::with_capacity(fit_rows.len());

    let row_scalar = |a_mat: &[f64], input: &[f32]| -> f64 {
        let mut total = 0.0_f64;
        for &r in &coupled_ranks {
            let off = r * in_f;
            let dot_a: f64 = a_mat[off..off + in_f]
                .iter()
                .zip(input)
                .map(|(&a, &x)| a * f64::from(x))
                .sum();
            total += couplings[r] * dot_a;
        }
        total
    };

    for row in &fit_rows {
        budget.charge(lp_width)?;
        let mut act = Vec::with_capacity(lp_width);
        for &r in &coupled_ranks {
            let c = couplings[r];
            for &x in &row.input {
                let scaled = f64_to_f32(c * f64::from(x));
                if !scaled.is_finite() {
                    return Err(format!(
                        "Site '{}' LP activation overflowed f32 during scaling.",
                        pair.gguf_base_name
                    ));
                }
                act.push(scaled);
            }
        }
        let p_old = if preserve_existing {
            row_scalar(&a_old, &row.input)
        } else {
            0.0
        };
        let is_target = row.label == Some(RefitLabel::Target);
        lp_is_target.push(is_target);
        if is_target {
            lp_offsets.push(delta - p_old);
        } else {
            lp_offsets.push(p_old);
        }
        lp_acts.push(act);
    }

    let lp_rows: Vec<LpRow<'_>> = lp_acts
        .iter()
        .zip(&lp_is_target)
        .map(|(act, &target)| LpRow {
            target,
            activation: act.as_slice(),
        })
        .collect();
    let remaining_budget = remaining_budget.saturating_sub(started.elapsed());
    if remaining_budget.is_zero() {
        return Err("Realign time/work budget exhausted; no adapter published.".into());
    }
    let lp_controls = LpControls {
        lambda: config.lp_lambda.unwrap_or(1.0),
        target_penalty,
        preserve_penalty,
        delta,
        epsilon,
        max_iterations: config.lp_max_iterations.unwrap_or(10_000),
        relative_gap_tolerance: config.lp_relative_gap_tolerance.unwrap_or(0.0001),
        budget: remaining_budget,
        solver_mode: config
            .lp_solver_mode
            .unwrap_or(SolverMode::PdlpPreconditioned),
        null_space_preserve_ridge: None,
    };

    let lp_operator_nonzero = lp_acts.iter().any(|act| {
        act.iter()
            .enumerate()
            .any(|(j, &v)| expanded_mask.as_ref().is_none_or(|m| m[j]) && v != 0.0)
    });
    let lp_sol = solver::solve_lp_with_offsets(
        &lp_rows,
        Some(&lp_offsets),
        expanded_mask.as_deref(),
        lp_controls,
    )?;
    let lp_work = usize::try_from(lp_sol.iterations)
        .unwrap_or(usize::MAX)
        .saturating_mul(lp_rows.len())
        .saturating_mul(lp_width);
    budget.charge(lp_work)?;

    let mut a_new = a_old.clone();
    for (idx, &r) in coupled_ranks.iter().enumerate() {
        let src_off = idx * in_f;
        let dst_off = r * in_f;
        for j in 0..in_f {
            a_new[dst_off + j] = f64::from(lp_sol.factors[src_off + j]);
        }
    }
    let (a_f32, a_eval) = round_trip_a_factors(&a_new, out_dtype)?;
    let nnz_per_rank = per_rank_nonzero_counts(&a_f32, rank, in_f);
    let max_rank_nnz = nnz_per_rank.iter().copied().max().unwrap_or(0);
    let max_coupled_rank_nnz = coupled_ranks
        .iter()
        .map(|&r| nnz_per_rank[r])
        .max()
        .unwrap_or(0);
    let keep_per_rank = resolve_keep_per_rank(config, in_f)?;
    let sparsity_ok = max_coupled_rank_nnz <= keep_per_rank;

    // The LP solved its narrowed F32 operator. Re-evaluate the exported
    // coefficients (which may have rounded again to F16) against that same
    // operator and dual; this is not a production-backend parity certificate.
    let stored_factors: Vec<f32> = coupled_ranks
        .iter()
        .flat_map(|&rank_idx| &a_eval[rank_idx * in_f..(rank_idx + 1) * in_f])
        .copied()
        .map(f64_to_f32)
        .collect();
    budget.charge(lp_rows.len().saturating_mul(lp_width))?;
    let stored_certificate = solver::recertify_stored_factors(
        &lp_rows,
        Some(&lp_offsets),
        expanded_mask.as_deref(),
        &stored_factors,
        &lp_sol,
        lp_controls,
    )?;

    let eval_split_loss = |a_mat: &[f64], split: RefitSplit| -> (f64, u32, f64) {
        let mut total_loss = 0.0_f64;
        let mut violations = 0_u32;
        let mut max_viol = 0.0_f64;
        let mut count = 0_u32;
        for row in rows.iter().filter(|r| r.split == split) {
            count += 1;
            let p_old = if preserve_existing {
                row_scalar(&a_old, &row.input)
            } else {
                0.0
            };
            let p_cur = row_scalar(a_mat, &row.input);
            let (viol, weighted) = match row.label {
                Some(RefitLabel::Target) => {
                    let v = (p_cur - p_old + delta).max(0.0);
                    (v, target_penalty * v)
                }
                _ => {
                    let v = ((p_cur - p_old).abs() - epsilon).max(0.0);
                    (v, preserve_penalty * v)
                }
            };
            if viol > 0.0 {
                violations += 1;
            }
            max_viol = max_viol.max(viol);
            total_loss += weighted;
        }
        let mean_loss = if count > 0 {
            total_loss / f64::from(count)
        } else {
            0.0
        };
        (mean_loss, violations, max_viol)
    };

    let (before_fit_loss, before_fit_viols, before_fit_max_v) =
        eval_split_loss(&a_old, RefitSplit::Fit);
    let (before_dev_loss, before_dev_viols, before_dev_max_v) =
        eval_split_loss(&a_old, RefitSplit::Development);
    let (after_fit_loss, after_fit_viols, after_fit_max_v) =
        eval_split_loss(&a_eval, RefitSplit::Fit);
    let (after_dev_loss, after_dev_viols, after_dev_max_v) =
        eval_split_loss(&a_eval, RefitSplit::Development);

    let cert_gap_ok = stored_certificate.relative_gap <= lp_controls.relative_gap_tolerance;
    let certified = lp_operator_nonzero
        && sparsity_ok
        && cert_gap_ok
        && matches!(lp_sol.status, "converged" | "no-op");
    let regressed = after_dev_loss > before_dev_loss * (1.0 + 1e-12);

    let diag = json!({
        "target": pair.gguf_base_name,
        "mode": config.mode.as_str(),
        "rank": rank,
        "coupledRanks": coupled_ranks,
        "alignmentCosine": alignment_cosine,
        "sign": sign,
        "scale": scale_mul,
        "lpStatus": lp_sol.status,
        "lpIterations": lp_sol.iterations,
        "lpSolverMode": lp_sol.solver_mode,
        "lpRestarts": lp_sol.restarts,
        "lpPolished": lp_sol.polished,
        "perRankNonzeroCounts": nnz_per_rank,
        "maxRankNonzero": max_rank_nnz,
        "maxCoupledRankNonzero": max_coupled_rank_nnz,
        "keepPerCoupledRank": keep_per_rank,
        "sparsityBudgetExceeded": !sparsity_ok,
        "lpOperatorNonzero": lp_operator_nonzero,
        "totalNonzeroA": nnz_per_rank.iter().sum::<usize>(),
        "optimizationCertificate": {
            "certified": certified,
            "primalObjective": stored_certificate.primal,
            "dualLowerBound": stored_certificate.dual,
            "relativeGap": stored_certificate.relative_gap,
            "dualGradientMaximum": stored_certificate.dual_gradient_max,
            "solverF32RelativeGap": lp_sol.certificate.relative_gap,
            "evaluatedFactorDtype": out_dtype,
            "operator": "narrowed-f32-coupled-activations-v1",
            "lambda": lp_controls.lambda,
        },
        "before": {
            "fitMeanLoss": before_fit_loss,
            "fitViolatedRows": before_fit_viols,
            "fitMaxViolation": before_fit_max_v,
            "developmentMeanLoss": before_dev_loss,
            "developmentViolatedRows": before_dev_viols,
            "developmentMaxViolation": before_dev_max_v,
        },
        "after": {
            "fitMeanLoss": after_fit_loss,
            "fitViolatedRows": after_fit_viols,
            "fitMaxViolation": after_fit_max_v,
            "developmentMeanLoss": after_dev_loss,
            "developmentViolatedRows": after_dev_viols,
            "developmentMaxViolation": after_dev_max_v,
        },
        "regressed": regressed,
    });

    if !certified {
        return Ok(Err(diag));
    }
    Ok(Ok((a_f32, diag, regressed)))
}

fn solve_cans_neuron_scale_site(
    pair: &ExportTensorPair,
    alpha: f32,
    out_dtype: ExportDtype,
    rows: &[RefitRow],
    site: &RefitSiteInput,
    config: &RefitAConfig,
    budget: &mut WorkBudget,
) -> crate::Result<(Vec<f32>, Value, bool)> {
    let rank = pair.rank;
    let in_f = pair.in_features;
    let out_f = pair.out_features;
    let scale = f64::from(alpha) / usize_to_f64(rank);
    let ridge = config.ridge.unwrap_or(DEFAULT_CANS_RIDGE);
    let dist_budget = config
        .preserve_distortion_budget
        .unwrap_or(DEFAULT_PRESERVE_DISTORTION_BUDGET);
    let s_min = config.scale_min.unwrap_or(0.0);
    let s_max = config.scale_max.unwrap_or(2.0);
    let sign = site.sign.unwrap_or(1.0);

    if let Some(dir) = &site.direction {
        validate_unit_direction(dir, out_f, &pair.gguf_base_name)?;
    }

    let a_old: Vec<f64> = pair.lora_a_f32.iter().copied().map(f64::from).collect();
    let b_raw: Vec<f64> = pair.lora_b_f32.iter().copied().map(f64::from).collect();

    let fit_target_rows: Vec<&RefitRow> = rows
        .iter()
        .filter(|r| r.split == RefitSplit::Fit && r.label == Some(RefitLabel::Target))
        .collect();
    let fit_preserve_rows: Vec<&RefitRow> = rows
        .iter()
        .filter(|r| r.split == RefitSplit::Fit && r.label == Some(RefitLabel::Preserve))
        .collect();

    // Precompute column vectors w_j = s * B * A_{old, :, j} in R^{out_features} and ||w_j||_2^2.
    let mut col_norms_sq = vec![0.0_f64; in_f];
    let mut alpha_grad = vec![0.0_f64; in_f];
    let mut p_sens = vec![0.0_f64; in_f];

    let mut preserve_h_sq = vec![0.0_f64; in_f];
    for row in &fit_preserve_rows {
        budget.charge(in_f)?;
        for (dst, &x) in preserve_h_sq.iter_mut().zip(&row.input) {
            let xf = f64::from(x);
            *dst += xf * xf;
        }
    }
    let n_p_f64 = usize_to_f64(fit_preserve_rows.len());
    for dst in &mut preserve_h_sq {
        *dst /= n_p_f64;
    }

    let n_t_f64 = usize_to_f64(fit_target_rows.len());
    let mut target_avg_dir = vec![0.0_f64; in_f];
    if let Some(dir) = &site.direction {
        let mut h_t_mean = vec![0.0_f64; in_f];
        for row in &fit_target_rows {
            budget.charge(in_f)?;
            for (dst, &x) in h_t_mean.iter_mut().zip(&row.input) {
                *dst += f64::from(x) / n_t_f64;
            }
        }
        let u_f64: Vec<f64> = dir.iter().copied().map(|v| sign * f64::from(v)).collect();
        let mut b_t_u = vec![0.0_f64; rank];
        for r in 0..rank {
            let mut dot = 0.0_f64;
            for o in 0..out_f {
                dot += b_raw[o * rank + r] * u_f64[o];
            }
            b_t_u[r] = scale * dot;
        }
        for j in 0..in_f {
            let mut proj = 0.0_f64;
            for r in 0..rank {
                proj += b_t_u[r] * a_old[r * in_f + j];
            }
            target_avg_dir[j] = h_t_mean[j] * proj;
        }
    } else {
        for row in &fit_target_rows {
            let tgt = row.target_output.as_ref().ok_or_else(|| {
                format!(
                    "Site '{}' cans-neuron-scale requires site.direction or row.targetOutput on target fit rows.",
                    pair.gguf_base_name
                )
            })?;
            budget.charge(out_f * rank + in_f * rank)?;
            let mut b_t_y = vec![0.0_f64; rank];
            for r in 0..rank {
                let mut dot = 0.0_f64;
                for o in 0..out_f {
                    dot += b_raw[o * rank + r] * f64::from(tgt[o]);
                }
                b_t_y[r] = (scale / n_t_f64) * dot;
            }
            for j in 0..in_f {
                let h_ij = f64::from(row.input[j]);
                if h_ij == 0.0 {
                    continue;
                }
                let mut proj = 0.0_f64;
                for r in 0..rank {
                    proj += b_t_y[r] * a_old[r * in_f + j];
                }
                target_avg_dir[j] += h_ij * proj;
            }
        }
    }

    // G_B = s^2 B^T B for computing ||w_j||_2^2 = A_{:,j}^T G_B A_{:,j} in O(R^2) per coord.
    let mut g_b = vec![0.0_f64; rank * rank];
    for r1 in 0..rank {
        for r2 in r1..rank {
            let mut dot = 0.0_f64;
            for o in 0..out_f {
                dot += b_raw[o * rank + r1] * b_raw[o * rank + r2];
            }
            let val = (scale * scale) * dot;
            g_b[r1 * rank + r2] = val;
            g_b[r2 * rank + r1] = val;
        }
    }
    budget.charge(out_f * rank * rank + in_f * rank * rank)?;
    for j in 0..in_f {
        let mut norm_sq = 0.0_f64;
        for r1 in 0..rank {
            let a1 = a_old[r1 * in_f + j];
            if a1 == 0.0 {
                continue;
            }
            for r2 in 0..rank {
                norm_sq += a1 * g_b[r1 * rank + r2] * a_old[r2 * in_f + j];
            }
        }
        col_norms_sq[j] = norm_sq.max(0.0);
        alpha_grad[j] = target_avg_dir[j];
        p_sens[j] = preserve_h_sq[j] * col_norms_sq[j];
    }

    let scales_for_lambda = |lam: f64| -> Vec<f64> {
        (0..in_f)
            .map(|j| {
                let denom = 2.0 * lam * p_sens[j] + ridge;
                (1.0 + alpha_grad[j] / denom).clamp(s_min, s_max)
            })
            .collect()
    };
    let diag_distortion = |g: &[f64]| -> f64 {
        g.iter()
            .zip(&p_sens)
            .map(|(&gj, &pj)| pj * (gj - 1.0).powi(2))
            .sum()
    };

    // Exact Lagrangian bisection on the separable CANS problem.
    let mut g_scales = scales_for_lambda(0.0);
    let mut chosen_lambda = 0.0_f64;
    if diag_distortion(&g_scales) > dist_budget {
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        for _ in 0..60 {
            if diag_distortion(&scales_for_lambda(hi)) <= dist_budget {
                break;
            }
            hi *= 2.0;
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if diag_distortion(&scales_for_lambda(mid)) <= dist_budget {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        chosen_lambda = hi;
        g_scales = scales_for_lambda(chosen_lambda);
    }

    // Exact coupled preserve-row L2 distortion check + KKT radial projection if coupled terms exceed budget.
    let exact_preserve_distortion = |g: &[f64]| -> f64 {
        if fit_preserve_rows.is_empty() {
            return 0.0;
        }
        let mut hidden = vec![0.0_f64; rank];
        let mut total = 0.0_f64;
        for row in &fit_preserve_rows {
            for (r, dst) in hidden.iter_mut().enumerate() {
                let off = r * in_f;
                *dst = (0..in_f)
                    .map(|j| (g[j] - 1.0) * a_old[off + j] * f64::from(row.input[j]))
                    .sum();
            }
            for r1 in 0..rank {
                for r2 in 0..rank {
                    total += hidden[r1] * g_b[r1 * rank + r2] * hidden[r2];
                }
            }
        }
        (total / n_p_f64).max(0.0)
    };

    let d_exact_pre = exact_preserve_distortion(&g_scales);
    let mut radial_kkt_scale = 1.0_f64;
    if d_exact_pre > dist_budget {
        if dist_budget <= 0.0 {
            radial_kkt_scale = 0.0;
            for (gj, &pj) in g_scales.iter_mut().zip(&p_sens) {
                if pj > 0.0 {
                    *gj = 1.0_f64.clamp(s_min, s_max);
                }
            }
        } else {
            radial_kkt_scale = (dist_budget / d_exact_pre).sqrt().clamp(0.0, 1.0) * (1.0 - 1e-6);
            for gj in &mut g_scales {
                *gj = (1.0 + radial_kkt_scale * (*gj - 1.0)).clamp(s_min, s_max);
            }
        }
    }

    let mut a_new = vec![0.0_f64; rank * in_f];
    for r in 0..rank {
        let off = r * in_f;
        for j in 0..in_f {
            a_new[off + j] = g_scales[j] * a_old[off + j];
        }
    }
    let (a_f32, a_eval) = round_trip_a_factors(&a_new, out_dtype)?;

    let nnz_per_rank = per_rank_nonzero_counts(&a_f32, rank, in_f);
    let max_rank_nnz = nnz_per_rank.iter().copied().max().unwrap_or(0);
    let keep_per_rank = resolve_keep_per_rank(config, in_f)?;
    if max_rank_nnz > keep_per_rank {
        return Err(format!(
            "Site '{}' neuron scaling cannot satisfy final A support budget ({max_rank_nnz} > {keep_per_rank}).",
            pair.gguf_base_name
        ));
    }

    let eval_split_cans = |a_mat: &[f64],
                           split: RefitSplit|
     -> crate::Result<(f64, f64, usize, usize)> {
        let mut t_align = 0.0_f64;
        let mut t_count = 0_usize;
        let mut p_dist = 0.0_f64;
        let mut p_count = 0_usize;
        let mut hidden = vec![0.0_f64; rank];
        let mut out_vec = vec![0.0_f64; out_f];
        for row in rows.iter().filter(|r| r.split == split) {
            for (r, dst) in hidden.iter_mut().enumerate() {
                let off = r * in_f;
                *dst = a_mat[off..off + in_f]
                    .iter()
                    .zip(&row.input)
                    .map(|(&a, &x)| a * f64::from(x))
                    .sum();
            }
            for (o, dst) in out_vec.iter_mut().enumerate() {
                let mut acc = 0.0_f64;
                for r in 0..rank {
                    acc += b_raw[o * rank + r] * hidden[r];
                }
                *dst = scale * acc;
            }
            match row.label {
                Some(RefitLabel::Target) => {
                    t_count += 1;
                    if let Some(dir) = &site.direction {
                        t_align += dir
                            .iter()
                            .zip(&out_vec)
                            .map(|(&d, &y)| sign * f64::from(d) * y)
                            .sum::<f64>();
                    } else {
                        let tgt = row.target_output.as_ref().ok_or_else(|| {
                                format!(
                                    "Site '{}' cans-neuron-scale requires site.direction or row.targetOutput on all target rows.",
                                    pair.gguf_base_name
                                )
                            })?;
                        t_align += tgt
                            .iter()
                            .zip(&out_vec)
                            .map(|(&d, &y)| f64::from(d) * y)
                            .sum::<f64>();
                    }
                }
                _ => {
                    p_count += 1;
                    for (r, dst) in hidden.iter_mut().enumerate() {
                        let off = r * in_f;
                        *dst = (0..in_f)
                            .map(|j| (a_mat[off + j] - a_old[off + j]) * f64::from(row.input[j]))
                            .sum();
                    }
                    let mut row_sq = 0.0_f64;
                    for r1 in 0..rank {
                        for r2 in 0..rank {
                            row_sq += hidden[r1] * g_b[r1 * rank + r2] * hidden[r2];
                        }
                    }
                    p_dist += row_sq.max(0.0);
                }
            }
        }
        let mean_t = if t_count > 0 {
            t_align / usize_to_f64(t_count)
        } else {
            0.0
        };
        let mean_p = if p_count > 0 {
            p_dist / usize_to_f64(p_count)
        } else {
            0.0
        };
        Ok((mean_t, mean_p, t_count, p_count))
    };

    let (before_fit_align, _, _, _) = eval_split_cans(&a_old, RefitSplit::Fit)?;
    let (before_dev_align, _, dev_t_count, dev_p_count) =
        eval_split_cans(&a_old, RefitSplit::Development)?;
    let (after_fit_align, after_fit_dist, _, _) = eval_split_cans(&a_eval, RefitSplit::Fit)?;
    let (after_dev_align, after_dev_dist, _, _) =
        eval_split_cans(&a_eval, RefitSplit::Development)?;

    if !after_fit_dist.is_finite()
        || !after_dev_dist.is_finite()
        || !before_fit_align.is_finite()
        || !before_dev_align.is_finite()
        || !after_fit_align.is_finite()
        || !after_dev_align.is_finite()
        || after_fit_dist > dist_budget * (1.0 + 1e-6) + 1e-12
    {
        return Err(format!(
            "Site '{}' exported neuron scaling exceeds its finite fit preserve-distortion contract.",
            pair.gguf_base_name
        ));
    }

    let regressed = (dev_p_count > 0 && after_dev_dist > dist_budget * (1.0 + 1e-6) + 1e-12)
        || (dev_t_count > 0 && after_dev_align + 1e-12 < before_dev_align);

    let diag = json!({
        "target": pair.gguf_base_name,
        "mode": config.mode.as_str(),
        "rank": rank,
        "keepPerRank": keep_per_rank,
        "perRankNonzeroCounts": nnz_per_rank,
        "lagrangianLambda": chosen_lambda,
        "radialKktScale": radial_kkt_scale,
        "preserveDistortionBudget": dist_budget,
        "scaleMin": s_min,
        "scaleMax": s_max,
        "fitTargetAlignmentBefore": before_fit_align,
        "fitTargetAlignmentAfter": after_fit_align,
        "fitPreserveL2Distortion": after_fit_dist,
        "developmentTargetAlignmentBefore": before_dev_align,
        "developmentTargetAlignmentAfter": after_dev_align,
        "developmentPreserveL2Distortion": after_dev_dist,
        "regressed": regressed,
    });
    Ok((a_f32, diag, regressed))
}

/// Runs `refit-a` against the built-in Swift base tensor dimensions.
pub(super) fn run_refit_a(request: &Request) -> crate::Result<Value> {
    run_refit_a_with_dims(request, &swift_base_dims_map())
}

/// Runs `refit-a` with explicit base tensor dimensions (production and test entry point).
pub(super) fn run_refit_a_with_dims(
    request: &Request,
    base_dims: &BTreeMap<String, (usize, usize, &'static str)>,
) -> crate::Result<Value> {
    if request.operation != Operation::RefitA {
        return Err("Invalid operation dispatch for refit-a.".into());
    }
    let adapter_path = request
        .adapter_path
        .as_ref()
        .ok_or("refit-a requires adapterPath.")?;
    let output_path = request
        .output_path
        .as_ref()
        .ok_or("refit-a requires outputPath.")?;
    let config = request
        .refit_a_config
        .as_ref()
        .ok_or("refit-a requires refitAConfig.")?;
    validate_refit_a_config(config)?;
    let training_prompt_sha256s =
        validate_diagnostic_prompt_digests(&config.diagnostic_prompt_sha256s, "refitAConfig")?;

    let budget_ms = config
        .time_budget_milliseconds
        .unwrap_or(DEFAULT_TIME_BUDGET_MS);
    let started = Instant::now();
    let total_budget = Duration::from_millis(budget_ms);
    let mut budget = WorkBudget::new(budget_ms)?;

    let expected_parent = config.expected_input_sha256.as_deref();
    let loaded =
        read_lora_gguf_pairs_with_identity(adapter_path, base_dims, None, expected_parent)?;
    let out_dtype = config.export_dtype.unwrap_or(loaded.dtype);
    if out_dtype != loaded.dtype {
        return Err("A direct refit-a edit must preserve the source factor dtype.".into());
    }
    budget.charge(0)?;
    let alpha = loaded.alpha;
    let parent_target_count = loaded.pairs.len();
    let mut pairs_by_target: BTreeMap<String, ExportTensorPair> = loaded
        .pairs
        .into_iter()
        .map(|p| (p.gguf_base_name.clone(), p))
        .collect();

    let mut resolved_rows_by_site: Vec<Vec<RefitRow>> = Vec::with_capacity(config.sites.len());
    let mut capture_bindings = Vec::with_capacity(config.sites.len());
    for site in &config.sites {
        let pair = pairs_by_target.get(&site.target).ok_or_else(|| {
            format!(
                "refitAConfig.sites target '{}' is missing from source adapter.",
                site.target
            )
        })?;
        let (rows, binding) = if let Some(path) = &site.rows_path {
            bonsai_artifacts::validate_external_path(path).map_err(|e| e.to_string())?;
            if let Some(pin) = &site.capture_receipt {
                let (rows, binding) =
                    load_capture_rows(site, path, pin, &loaded.sha256, parent_target_count)?;
                (rows, Some(binding))
            } else {
                (
                    crate::bounded_input::read_regular_json(
                        path,
                        MAX_REFIT_ROWS_FILE_BYTES,
                        "Refit site rows JSON exceeds 48 MiB.",
                    )?,
                    None,
                )
            }
        } else {
            (site.rows.clone(), None)
        };
        validate_refit_rows(
            &rows,
            &site.target,
            config.mode,
            site.direction.is_some(),
            Some((pair.in_features, pair.out_features)),
        )?;
        resolved_rows_by_site.push(rows);
        capture_bindings.push(binding);
        budget.charge(0)?;
    }
    validate_cross_site_splits(&resolved_rows_by_site)?;
    validate_capture_bindings(&capture_bindings)?;
    let capture_evidence: BTreeMap<_, _> = config
        .sites
        .iter()
        .zip(&capture_bindings)
        .filter_map(|(site, binding)| binding.as_ref().map(|binding| (&site.target, binding)))
        .collect();

    let fit_input_sha256 = {
        let site_views: Vec<RefitSiteHashView<'_>> = config
            .sites
            .iter()
            .zip(&resolved_rows_by_site)
            .zip(&capture_bindings)
            .map(|((site, rows), binding)| RefitSiteHashView {
                target: &site.target,
                rows,
                direction: &site.direction,
                sign: site.sign,
                scale: site.scale,
                support_mask: &site.support_mask,
                capture_binding: binding.as_ref(),
            })
            .collect();
        let hash_view = RefitInputHashView {
            schema_version: request.schema_version,
            operation: "refit-a",
            source_adapter_sha256: &loaded.sha256,
            mode: config.mode,
            export_dtype: out_dtype,
            alpha,
            allow_development_regression: config.allow_development_regression,
            diagnostic_prompt_sha256s: &training_prompt_sha256s,
            ridge: config.ridge,
            keep_numerator: config.keep_numerator,
            keep_denominator: config.keep_denominator,
            max_nonzero_per_rank: config.max_nonzero_per_rank,
            lp_lambda: config.lp_lambda,
            lp_target_penalty: config.lp_target_penalty,
            lp_preserve_penalty: config.lp_preserve_penalty,
            lp_delta: config.lp_delta,
            lp_epsilon: config.lp_epsilon,
            lp_max_iterations: config.lp_max_iterations,
            lp_relative_gap_tolerance: config.lp_relative_gap_tolerance,
            lp_solver_mode: config.lp_solver_mode,
            min_alignment_cosine: config.min_alignment_cosine,
            allow_misaligned_direction: config.allow_misaligned_direction,
            preserve_existing_output: config.preserve_existing_output,
            preserve_distortion_budget: config.preserve_distortion_budget,
            scale_min: config.scale_min,
            scale_max: config.scale_max,
            sites: site_views,
        };
        let mut hasher = crate::identity::Hasher::new()?;
        hasher.update(b"bonsai-refit-a-input-v1\0")?;
        hasher.update(&serde_json::to_vec(&hash_view).map_err(|e| e.to_string())?)?;
        hasher.finalize_hex()?
    };
    budget.charge(0)?;

    let mut per_site_diagnostics = serde_json::Map::new();
    let mut refitted_sites: Vec<String> = Vec::with_capacity(config.sites.len());
    let mut regressed_sites: Vec<String> = Vec::new();
    let mut uncertified_lp_sites: Vec<String> = Vec::new();
    let mut updated_pairs: Vec<ExportTensorPair> = Vec::with_capacity(config.sites.len());

    for (site, rows) in config.sites.iter().zip(&resolved_rows_by_site) {
        budget.charge(0)?;
        let pair = pairs_by_target.remove(&site.target).ok_or_else(|| {
            format!(
                "refitAConfig.sites target '{}' is missing from source adapter.",
                site.target
            )
        })?;
        refitted_sites.push(site.target.clone());

        match config.mode {
            RefitAMode::ActivationWeightedRidge => {
                let (a_f32, diag, regressed) = solve_activation_weighted_ridge_site(
                    &pair,
                    alpha,
                    out_dtype,
                    rows,
                    config,
                    &mut budget,
                )?;
                if regressed {
                    regressed_sites.push(site.target.clone());
                }
                per_site_diagnostics.insert(site.target.clone(), diag);
                updated_pairs.push(ExportTensorPair {
                    gguf_base_name: pair.gguf_base_name,
                    in_features: pair.in_features,
                    out_features: pair.out_features,
                    rank: pair.rank,
                    lora_a_f32: a_f32,
                    lora_b_f32: pair.lora_b_f32,
                });
            }
            RefitAMode::AlignedLpFold => {
                let remaining_budget = total_budget.saturating_sub(started.elapsed());
                match solve_aligned_lp_fold_site(
                    &pair,
                    alpha,
                    out_dtype,
                    rows,
                    site,
                    config,
                    remaining_budget,
                    &mut budget,
                )? {
                    Ok((a_f32, diag, regressed)) => {
                        if regressed {
                            regressed_sites.push(site.target.clone());
                        }
                        per_site_diagnostics.insert(site.target.clone(), diag);
                        updated_pairs.push(ExportTensorPair {
                            gguf_base_name: pair.gguf_base_name,
                            in_features: pair.in_features,
                            out_features: pair.out_features,
                            rank: pair.rank,
                            lora_a_f32: a_f32,
                            lora_b_f32: pair.lora_b_f32,
                        });
                    }
                    Err(diag) => {
                        uncertified_lp_sites.push(site.target.clone());
                        per_site_diagnostics.insert(site.target.clone(), diag);
                    }
                }
            }
            RefitAMode::CansNeuronScale => {
                let (a_f32, diag, regressed) = solve_cans_neuron_scale_site(
                    &pair,
                    alpha,
                    out_dtype,
                    rows,
                    site,
                    config,
                    &mut budget,
                )?;
                if regressed {
                    regressed_sites.push(site.target.clone());
                }
                per_site_diagnostics.insert(site.target.clone(), diag);
                updated_pairs.push(ExportTensorPair {
                    gguf_base_name: pair.gguf_base_name,
                    in_features: pair.in_features,
                    out_features: pair.out_features,
                    rank: pair.rank,
                    lora_a_f32: a_f32,
                    lora_b_f32: pair.lora_b_f32,
                });
            }
        }
        budget.charge(0)?;
    }

    if !uncertified_lp_sites.is_empty() {
        return Ok(json!({
            "schemaVersion": 1,
            "operation": "refit-a",
            "published": false,
            "status": "lp-not-converged",
            "mode": config.mode.as_str(),
            "allowDevelopmentRegression": config.allow_development_regression,
            "sourceAdapterSha256": loaded.sha256,
            "fitInputSha256": fit_input_sha256,
            "captureEvidence": capture_evidence,
            "exportDtype": out_dtype,
            "alpha": alpha,
            "trainingPromptSha256s": training_prompt_sha256s,
            "refittedSites": refitted_sites,
            "uncertifiedLpSites": uncertified_lp_sites,
            "perSiteDiagnostics": per_site_diagnostics,
            "workUnits": budget.work,
        }));
    }

    if !config.allow_development_regression && !regressed_sites.is_empty() {
        return Ok(json!({
            "schemaVersion": 1,
            "operation": "refit-a",
            "published": false,
            "status": "development-regression-rejected",
            "mode": config.mode.as_str(),
            "allowDevelopmentRegression": config.allow_development_regression,
            "sourceAdapterSha256": loaded.sha256,
            "fitInputSha256": fit_input_sha256,
            "captureEvidence": capture_evidence,
            "exportDtype": out_dtype,
            "alpha": alpha,
            "trainingPromptSha256s": training_prompt_sha256s,
            "refittedSites": refitted_sites,
            "regressedSites": regressed_sites,
            "perSiteDiagnostics": per_site_diagnostics,
            "workUnits": budget.work,
        }));
    }

    // Keep untouched sites fixed, including their stored dtype.
    let mut final_pairs = Vec::with_capacity(updated_pairs.len() + pairs_by_target.len());
    final_pairs.extend(updated_pairs);
    final_pairs.extend(pairs_by_target.into_values());
    sort_pairs_canonically(&mut final_pairs);

    let max_rank = final_pairs.iter().map(|p| p.rank).max().unwrap_or(1);
    let mut families_used = BTreeSet::new();
    for pair in &final_pairs {
        let (_, _, family) = validate_target_linear_dims(&pair.gguf_base_name, base_dims)?;
        families_used.insert(family);
    }
    let (expected_env, _, _) = classify_families(&families_used);

    let mut meta: Vec<(String, String)> = loaded
        .provenance_meta
        .into_iter()
        .filter(|(k, _)| {
            k != "bonsai.composition.refit_a_parent_sha256"
                && k != "bonsai.composition.refit_a_method"
                && k != "bonsai.composition.refit_a_fit_input_sha256"
        })
        .collect();
    meta.push((
        "bonsai.composition.refit_a_parent_sha256".to_owned(),
        loaded.sha256.clone(),
    ));
    meta.push((
        "bonsai.composition.refit_a_method".to_owned(),
        config.mode.provenance_method().to_owned(),
    ));
    meta.push((
        "bonsai.composition.refit_a_fit_input_sha256".to_owned(),
        fit_input_sha256.clone(),
    ));
    let meta_refs: Vec<(&str, &str)> = meta.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();

    budget.charge(0)?;
    let written = write_lora_gguf(output_path, out_dtype, alpha, &meta_refs, &final_pairs)?;
    let verification = verify_published_adapter(
        output_path,
        &written.sha256,
        written.bytes,
        max_rank,
        final_pairs.len(),
        base_dims,
    )?;

    Ok(json!({
        "schemaVersion": 1,
        "operation": "refit-a",
        "published": true,
        "status": "published-and-verified",
        "mode": config.mode.as_str(),
        "allowDevelopmentRegression": config.allow_development_regression,
        "sourceAdapterSha256": loaded.sha256,
        "fitInputSha256": fit_input_sha256,
        "captureEvidence": capture_evidence,
        "targetEnvelope": expected_env,
        "exportDtype": out_dtype,
        "alpha": alpha,
        "minRank": verification["minRank"],
        "maxRank": verification["maxRank"],
        "bytes": written.bytes,
        "sha256": written.sha256,
        "tensorCount": written.tensor_count,
        "pairCount": final_pairs.len(),
        "trainingPromptSha256s": training_prompt_sha256s,
        "refittedSites": refitted_sites,
        "regressedSites": regressed_sites,
        "perSiteDiagnostics": per_site_diagnostics,
        "workUnits": budget.work,
        "verification": verification,
    }))
}
