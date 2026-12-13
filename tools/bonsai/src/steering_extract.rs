//! Pure-Rust steering vector extraction, `SB2CAP01`/`SB2STR02` codecs, inspection, and AC X2 planning.
//!
//! Implements biprojected difference-of-means, AlphaSteer Woodbury Tikhonov null-space
//! projection, rank `1..=4` cyclic Jacobi + modified Gram-Schmidt concept cones, empirical
//! quantile threshold and CAST gate calibration, and bounded `< 5 min` diagnostic planning.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[cfg(windows)]
mod capture;
mod capture_evidence;
use capture_evidence::{CaptureEvidence, CaptureInventory, CaptureRole};

const SCHEMA_VERSION: u32 = 1;
const SB2CAP01_MAGIC: &[u8; 8] = b"SB2CAP01";
const SB2CAP01_VERSION: u32 = 1;
const SB2CAP01_HEADER_BYTES: usize = 28;
const SB2STR02_MAGIC: &[u8; 8] = b"SB2STR02";
const SB2STR02_VERSION: u32 = 2;
const SB2STR02_HEADER_BYTES: usize = 32;
const V1_DIM: u32 = 5_120;
const V1_VECTOR_BYTES: usize = 20_480;
const MAX_CAPTURE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_STEERING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_PRESERVE_ROWS: usize = 512;
const MAX_GRAM_ROWS: usize = 512;
const NORM_TOLERANCE: f64 = 1e-5;
const ORTHO_TOLERANCE: f64 = 1e-4;
const MAX_ALPHA: f64 = 2.0;
const MAX_PLAN_BUDGET_SECONDS: u64 = 300;
const MIN_PLAN_FREE_MEMORY_GIB: f64 = 16.0;
const BONSAI_25_NUM_LAYERS: u32 = 64;
const BONSAI_25_DIM: u32 = 5_120;

#[expect(
    clippy::as_conversions,
    reason = "Scalar integer counts convert cleanly to f64 for means, quantiles, and depth curves."
)]
#[inline]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[expect(
    clippy::as_conversions,
    reason = "Validated finite f64 steering coefficients narrow deterministically to f32."
)]
#[inline]
const fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

#[expect(
    clippy::as_conversions,
    reason = "Empirical quantile index bounds are checked before truncating ceil(q * n) to usize."
)]
#[inline]
fn f64_ceil_to_usize(value: f64) -> usize {
    value.ceil() as usize
}

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    Capture(Value),
    Extract(Box<ExtractRequest>),
    #[cfg(windows)]
    ActivateSteering(Box<ActivateSteering>),
    Inspect(Box<InspectRequest>),
    Plan(Box<PlanRequest>),
}

#[cfg(windows)]
#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ActivateSteering {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    data_directory: PathBuf,
    primary_path: Option<PathBuf>,
    #[serde(default)]
    replace_existing: bool,
    extract: Value,
}

/// Keep ordinary extraction side-effect free with respect to Chat. This
/// operation replays receipt-bound inputs into private staging, then installs
/// only the exact v2 bytes for the representation which produced the captures.
#[cfg(windows)]
fn activate_steering(mut request: ActivateSteering) -> crate::Result<Value> {
    use bonsai_cpu_policy::Bonsai25Variant;

    if request.schema_version != SCHEMA_VERSION {
        return Err("activate-steering requires schemaVersion 1.".into());
    }
    let fields = request
        .extract
        .as_object_mut()
        .ok_or("Expected an extract object.")?;
    if fields.contains_key("outputPath") || fields.contains_key("exportV1Path") {
        return Err("activate-steering owns the v2 output and cannot export v1.".into());
    }
    let scratch = crate::fs_guard::TempDirGuard::staging("Steering")?;
    let staged = scratch.join("steering.sb2str02");
    fields.insert("outputPath".into(), json!(staged));
    let recipe: ExtractRequest =
        serde_json::from_value(request.extract).map_err(|error| error.to_string())?;
    let evidence = recipe
        .capture_evidence
        .as_ref()
        .ok_or("Activation requires captureEvidence.")?;
    let variant = [Bonsai25Variant::Pq2, Bonsai25Variant::Ptq1]
        .into_iter()
        .find(|variant| variant.sha256() == evidence.model_sha256)
        .ok_or("Steering activation requires a locked Bonsai 2.5 capture.")?;
    let result = extract(&recipe)?;
    if result["dim"] != BONSAI_25_DIM || result["numLayers"] != BONSAI_25_NUM_LAYERS {
        return Err("Steering capture geometry does not match Bonsai 2.5.".into());
    }
    let activation = crate::adapter_stack::activate_steering(
        &request.data_directory,
        &staged,
        result["sha256"]
            .as_str()
            .ok_or("Missing steering digest.")?,
        request.primary_path.as_deref(),
        variant,
        request.replace_existing,
    )?;
    Ok(json!({
        "schemaVersion": SCHEMA_VERSION, "operation": "activate-steering",
        "bonsai25Variant": variant, "extraction": result, "activation": activation,
        "behaviorQualified": false, "performanceQualified": false
    }))
}

const fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}

const fn default_rank() -> u8 {
    1
}

const fn default_true() -> bool {
    true
}

const fn default_site_mask() -> u8 {
    14
}

const fn default_base_alpha() -> f64 {
    1.0
}

const fn default_plan_budget_seconds() -> u64 {
    MAX_PLAN_BUDGET_SECONDS
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum DepthCurve {
    #[default]
    Uniform,
    Cosine,
    Gaussian,
}

impl DepthCurve {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::Cosine => "cosine",
            Self::Gaussian => "gaussian",
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct InlineLayerInput {
    layer_index: u32,
    positive_vectors: Vec<Vec<f32>>,
    negative_vectors: Vec<Vec<f32>>,
    #[serde(default)]
    preserve_vectors: Option<Vec<Vec<f32>>>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct ExtractRequest {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    #[serde(default)]
    positive_capture_paths: Option<Vec<PathBuf>>,
    #[serde(default)]
    negative_capture_paths: Option<Vec<PathBuf>>,
    #[serde(default)]
    preserve_capture_paths: Option<Vec<PathBuf>>,
    #[serde(default)]
    capture_evidence: Option<CaptureEvidence>,
    #[serde(default)]
    inline_layers: Option<Vec<InlineLayerInput>>,
    #[serde(default)]
    num_layers: Option<u32>,
    #[serde(default = "default_rank")]
    rank: u8,
    #[serde(default = "default_true")]
    biproject: bool,
    #[serde(default)]
    null_space_ridge: Option<f64>,
    #[serde(default)]
    layer_min: Option<u32>,
    #[serde(default)]
    layer_max: Option<u32>,
    #[serde(default = "default_site_mask")]
    site_mask: u8,
    #[serde(default)]
    depth_curve: DepthCurve,
    #[serde(default)]
    peak_layer: Option<f64>,
    #[serde(default)]
    sigma: Option<f64>,
    #[serde(default = "default_base_alpha")]
    base_alpha: f64,
    #[serde(default = "default_true")]
    rectified: bool,
    #[serde(default)]
    threshold_quantile: Option<f64>,
    #[serde(default)]
    cast_gate: bool,
    #[serde(default)]
    cast_threshold_quantile: Option<f64>,
    #[serde(default)]
    withdrawal_tokens: u32,
    #[serde(default = "default_true")]
    default_norm_preserving: bool,
    output_path: PathBuf,
    #[serde(default)]
    export_v1_path: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct InspectRequest {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    path: PathBuf,
    #[serde(default)]
    expected_sha256: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
enum AcStatus {
    Connected,
    Disconnected,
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

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PowerEndpoint {
    ac_status: AcStatus,
    #[serde(default)]
    battery_saver: Option<bool>,
    #[serde(default)]
    charge_percent: Option<u8>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PlanRequest {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    #[serde(default = "default_plan_budget_seconds")]
    budget_seconds: u64,
    #[serde(rename = "freeMemoryGiB")]
    free_memory_gib: f64,
    power_before: PowerEndpoint,
    power_after: PowerEndpoint,
    #[serde(default)]
    v1_path: Option<PathBuf>,
    #[serde(default)]
    v2_path: Option<PathBuf>,
    #[serde(default = "default_base_alpha")]
    base_alpha: f64,
}

struct CaptureData {
    dim: u32,
    num_layers: u32,
    layer_indices: Vec<u32>,
    per_layer_vectors: Vec<Vec<Vec<f32>>>,
}

#[derive(Clone, Debug)]
struct SteeringEntry {
    layer_idx: u32,
    site_mask: u8,
    rank: u8,
    has_cast_gate: bool,
    rectified_half_space: bool,
    cast_threshold: f32,
    alphas: Vec<f32>,
    thresholds: Vec<f32>,
    basis: Vec<Vec<f32>>,
    cast_detector: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
struct SteeringBundle {
    dim: u32,
    num_layers: u32,
    default_norm_preserving: bool,
    withdrawal_tokens: u32,
    entries: Vec<SteeringEntry>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct InspectEntrySummary {
    layer_idx: u32,
    site_mask: u8,
    rank: u8,
    has_cast_gate: bool,
    rectified_half_space: bool,
    cast_threshold: f32,
    alphas: Vec<f32>,
    thresholds: Vec<f32>,
    basis_norms: Vec<f64>,
    max_pairwise_dot: f64,
    cast_detector_norm: Option<f64>,
}

struct InspectMetrics {
    max_norm_error: f64,
    max_pairwise_dot: f64,
    has_any_cast_gate: bool,
    entries: Vec<InspectEntrySummary>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct LayerExtractionDiagnostics {
    layer_idx: u32,
    separation_margin: f64,
    harmless_cosine_before: f64,
    harmless_cosine_after: f64,
    null_space_retention: f64,
    alphas: Vec<f32>,
    thresholds: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cast_threshold: Option<f32>,
    positive_count: usize,
    negative_count: usize,
    preserve_count: usize,
    positive_active_count: usize,
    negative_active_count: usize,
    preserve_active_count: usize,
}

struct LayerVectors<'a> {
    layer_idx: u32,
    positive: &'a [Vec<f32>],
    negative: &'a [Vec<f32>],
    preserve: Option<&'a [Vec<f32>]>,
}

fn validate_expanded_external_path(path: &Path, label: &str) -> crate::Result<()> {
    if !path.is_absolute() {
        return Err(format!("{label} must be an expanded absolute path."));
    }
    bonsai_artifacts::validate_external_path(path).map_err(|error| error.to_string())
}

fn validate_output_file_path(path: &Path, label: &str) -> crate::Result<()> {
    validate_expanded_external_path(path, label)?;
    let parent = path
        .parent()
        .ok_or_else(|| format!("{label} requires a parent directory."))?;
    if !parent.is_dir() {
        return Err(format!("{label} parent directory does not exist."));
    }
    if path.is_dir() {
        return Err(format!("{label} must refer to a file, not a directory."));
    }
    Ok(())
}

fn read_validated_binary(path: &Path, max_bytes: u64, label: &str) -> crate::Result<Vec<u8>> {
    validate_expanded_external_path(path, label)?;
    let file = crate::bounded_input::open_regular_file(path)?;
    crate::bounded_input::read_open_file(
        file,
        max_bytes,
        &format!("{label} exceeds {max_bytes} bytes."),
    )
}

fn read_u32_le(bytes: &[u8], offset: usize) -> crate::Result<u32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or("Unexpected end of binary payload while reading u32.")?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| "Unexpected slice length while reading u32.")?;
    Ok(u32::from_le_bytes(array))
}

fn read_f32_le(bytes: &[u8], offset: usize, label: &str) -> crate::Result<f32> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or("Unexpected end of binary payload while reading f32.")?;
    let array: [u8; 4] = slice
        .try_into()
        .map_err(|_| "Unexpected slice length while reading f32.")?;
    let value = f32::from_le_bytes(array);
    if !value.is_finite() {
        return Err(format!("Nonfinite f32 value in {label}."));
    }
    Ok(value)
}

fn read_f32_vec_le(
    bytes: &[u8],
    offset: &mut usize,
    count: usize,
    label: &str,
) -> crate::Result<Vec<f32>> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| format!("{label} vector byte size overflowed."))?;
    let end = offset
        .checked_add(byte_len)
        .ok_or_else(|| format!("{label} offset overflowed."))?;
    if end > bytes.len() {
        return Err(format!("Truncated {label} vector payload."));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|error| format!("Cannot allocate {label} vector: {error}"))?;
    for i in 0..count {
        out.push(read_f32_le(bytes, *offset + i * 4, label)?);
    }
    *offset = end;
    Ok(out)
}

fn parse_sb2cap01(bytes: &[u8]) -> crate::Result<CaptureData> {
    if bytes.len() < SB2CAP01_HEADER_BYTES {
        return Err("SB2CAP01 capture truncated before 28-byte header.".into());
    }
    if &bytes[0..8] != SB2CAP01_MAGIC {
        return Err("Invalid SB2CAP01 magic header.".into());
    }
    let version = read_u32_le(bytes, 8)?;
    if version != SB2CAP01_VERSION {
        return Err(format!(
            "Unsupported SB2CAP01 version {version}; expected 1."
        ));
    }
    let dim = read_u32_le(bytes, 12)?;
    let num_layers = read_u32_le(bytes, 16)?;
    let layer_count = read_u32_le(bytes, 20)?;
    let token_count = read_u32_le(bytes, 24)?;
    if dim == 0 || num_layers == 0 {
        return Err("SB2CAP01 requires dim > 0 and num_layers > 0.".into());
    }
    if layer_count == 0 || layer_count > num_layers {
        return Err("SB2CAP01 layer_count must be in 1..=num_layers.".into());
    }
    if token_count == 0 {
        return Err("SB2CAP01 token_count must be >= 1.".into());
    }

    let dim_usize = usize::try_from(dim).map_err(|_| "SB2CAP01 dim exceeds usize.")?;
    let layer_count_usize =
        usize::try_from(layer_count).map_err(|_| "SB2CAP01 layer_count exceeds usize.")?;
    let token_count_usize =
        usize::try_from(token_count).map_err(|_| "SB2CAP01 token_count exceeds usize.")?;

    let index_bytes = layer_count_usize
        .checked_mul(4)
        .ok_or("SB2CAP01 layer index table overflowed.")?;
    let vector_count = token_count_usize
        .checked_mul(layer_count_usize)
        .and_then(|v| v.checked_mul(dim_usize))
        .ok_or("SB2CAP01 activation element count overflowed.")?;
    let vector_bytes = vector_count
        .checked_mul(4)
        .ok_or("SB2CAP01 activation byte count overflowed.")?;
    let expected_len = SB2CAP01_HEADER_BYTES
        .checked_add(index_bytes)
        .and_then(|v| v.checked_add(vector_bytes))
        .ok_or("SB2CAP01 total byte length overflowed.")?;
    if bytes.len() != expected_len {
        return Err(format!(
            "SB2CAP01 length mismatch: expected {expected_len} bytes, got {}.",
            bytes.len()
        ));
    }

    let mut offset = SB2CAP01_HEADER_BYTES;
    let mut layer_indices = Vec::with_capacity(layer_count_usize);
    let mut prev_layer: Option<u32> = None;
    for _ in 0..layer_count_usize {
        let idx = read_u32_le(bytes, offset)?;
        offset += 4;
        if idx >= num_layers {
            return Err(format!(
                "SB2CAP01 layer index {idx} out of bounds for num_layers={num_layers}."
            ));
        }
        if prev_layer.is_some_and(|prev| idx <= prev) {
            return Err("SB2CAP01 layer_indices must be strictly ascending.".into());
        }
        prev_layer = Some(idx);
        layer_indices.push(idx);
    }

    let mut per_layer_vectors = Vec::with_capacity(layer_count_usize);
    for _ in 0..layer_count_usize {
        let mut layer_tokens = Vec::new();
        layer_tokens
            .try_reserve_exact(token_count_usize)
            .map_err(|error| format!("Cannot allocate SB2CAP01 token slots: {error}"))?;
        per_layer_vectors.push(layer_tokens);
    }

    for _token in 0..token_count_usize {
        for layer_slot in &mut per_layer_vectors {
            let vec_f32 = read_f32_vec_le(bytes, &mut offset, dim_usize, "SB2CAP01 activation")?;
            layer_slot.push(vec_f32);
        }
    }

    Ok(CaptureData {
        dim,
        num_layers,
        layer_indices,
        per_layer_vectors,
    })
}

fn l2_norm_f64(values: &[f64]) -> f64 {
    values.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

fn l2_norm_f32(values: &[f32]) -> f64 {
    values
        .iter()
        .map(|&v| {
            let x = f64::from(v);
            x * x
        })
        .sum::<f64>()
        .sqrt()
}

fn dot_f64(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(&a, &b)| a * b).sum()
}

fn dot_f32(left: &[f32], right: &[f32]) -> f64 {
    // Match Prism's CPU dot_and_optional_norm_sq reduction order. A serial
    // sum can move a control row across a strict half-space boundary.
    let (left, tail_l) = left.as_chunks::<4>();
    let (right, tail_r) = right.as_chunks::<4>();
    let mut lanes = [0.0; 4];
    for (l, r) in left.iter().zip(right) {
        for i in 0..4 {
            lanes[i] = f64::from(l[i]).mul_add(f64::from(r[i]), lanes[i]);
        }
    }
    let tail = tail_l
        .iter()
        .zip(tail_r)
        .fold(0.0, |sum, (&l, &r)| f64::from(l).mul_add(f64::from(r), sum));
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]) + tail
}

fn dot_f32_f64(left: &[f32], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| f64::from(a) * b)
        .sum()
}

fn validate_steering_bundle(bundle: &SteeringBundle) -> crate::Result<InspectMetrics> {
    if bundle.dim == 0 || bundle.num_layers == 0 {
        return Err("SB2STR02 requires dim > 0 and num_layers > 0.".into());
    }
    let dim_usize = usize::try_from(bundle.dim).map_err(|_| "SB2STR02 dim exceeds usize.")?;
    let entry_count =
        u32::try_from(bundle.entries.len()).map_err(|_| "SB2STR02 entry_count exceeds u32.")?;
    if entry_count == 0 || entry_count > bundle.num_layers {
        return Err("SB2STR02 entry_count must be in 1..=num_layers.".into());
    }

    let mut prev_layer: Option<u32> = None;
    let mut max_norm_error = 0.0_f64;
    let mut max_pairwise_dot = 0.0_f64;
    let mut has_any_cast_gate = false;
    let mut summaries = Vec::with_capacity(bundle.entries.len());

    for entry in &bundle.entries {
        if entry.layer_idx >= bundle.num_layers {
            return Err(format!(
                "SB2STR02 layer_idx {} out of bounds for num_layers={}.",
                entry.layer_idx, bundle.num_layers
            ));
        }
        if prev_layer.is_some_and(|prev| entry.layer_idx <= prev) {
            return Err("SB2STR02 entries must have strictly ascending layer_idx.".into());
        }
        prev_layer = Some(entry.layer_idx);

        if !(1..=15).contains(&entry.site_mask) {
            return Err(format!(
                "SB2STR02 site_mask {} must be in 1..=15.",
                entry.site_mask
            ));
        }
        if !(1..=4).contains(&entry.rank) {
            return Err(format!("SB2STR02 rank {} must be in 1..=4.", entry.rank));
        }
        let rank_usize = usize::from(entry.rank);
        if entry.alphas.len() != rank_usize || entry.thresholds.len() != rank_usize {
            return Err("SB2STR02 alphas/thresholds length mismatch with rank.".into());
        }
        if entry.basis.len() != rank_usize {
            return Err("SB2STR02 basis count mismatch with rank.".into());
        }
        for &alpha in &entry.alphas {
            if !alpha.is_finite() || !(0.0..=2.0).contains(&alpha) {
                return Err(format!(
                    "SB2STR02 alpha {alpha} must be finite in 0.0..=2.0."
                ));
            }
        }
        for &threshold in &entry.thresholds {
            if !threshold.is_finite() {
                return Err("SB2STR02 threshold must be finite.".into());
            }
            if entry.rectified_half_space && threshold < 0.0 {
                return Err(format!(
                    "SB2STR02 rectified_half_space threshold {threshold} must be >= 0.0."
                ));
            }
        }

        let mut basis_norms = Vec::with_capacity(rank_usize);
        for (idx, dir) in entry.basis.iter().enumerate() {
            if dir.len() != dim_usize {
                return Err(format!(
                    "SB2STR02 basis vector {idx} length {} != dim {}.",
                    dir.len(),
                    dim_usize
                ));
            }
            if dir.iter().any(|v| !v.is_finite()) {
                return Err("SB2STR02 basis vector contains nonfinite value.".into());
            }
            let norm = l2_norm_f32(dir);
            let norm_err = (norm - 1.0).abs();
            if !norm.is_finite() || norm_err > NORM_TOLERANCE {
                return Err(format!(
                    "SB2STR02 layer {} basis[{idx}] L2 norm {norm} deviates by {norm_err} (> {NORM_TOLERANCE}).",
                    entry.layer_idx
                ));
            }
            max_norm_error = max_norm_error.max(norm_err);
            basis_norms.push(norm);
        }

        let mut entry_max_dot = 0.0_f64;
        for i in 0..rank_usize {
            for j in (i + 1)..rank_usize {
                let dot_abs = dot_f32(&entry.basis[i], &entry.basis[j]).abs();
                if !dot_abs.is_finite() || dot_abs > ORTHO_TOLERANCE {
                    return Err(format!(
                        "SB2STR02 layer {} basis[{i}].basis[{j}] dot={dot_abs} exceeds {ORTHO_TOLERANCE}.",
                        entry.layer_idx
                    ));
                }
                entry_max_dot = entry_max_dot.max(dot_abs);
                max_pairwise_dot = max_pairwise_dot.max(dot_abs);
            }
        }

        let cast_detector_norm = if entry.has_cast_gate {
            has_any_cast_gate = true;
            if !entry.cast_threshold.is_finite() {
                return Err("SB2STR02 cast_threshold must be finite.".into());
            }
            let detector = entry
                .cast_detector
                .as_ref()
                .ok_or("SB2STR02 has_cast_gate=1 missing cast_detector.")?;
            if detector.len() != dim_usize || detector.iter().any(|v| !v.is_finite()) {
                return Err("SB2STR02 cast_detector must have dim finite elements.".into());
            }
            let norm = l2_norm_f32(detector);
            let norm_err = (norm - 1.0).abs();
            if !norm.is_finite() || norm_err > NORM_TOLERANCE {
                return Err(format!(
                    "SB2STR02 layer {} cast_detector L2 norm {norm} deviates by {norm_err} (> {NORM_TOLERANCE}).",
                    entry.layer_idx
                ));
            }
            max_norm_error = max_norm_error.max(norm_err);
            Some(norm)
        } else {
            if entry.cast_threshold.to_bits() != 0 {
                return Err("SB2STR02 has_cast_gate=0 requires cast_threshold == +0.0.".into());
            }
            if entry.cast_detector.is_some() {
                return Err("SB2STR02 has_cast_gate=0 must not carry cast_detector.".into());
            }
            None
        };

        summaries.push(InspectEntrySummary {
            layer_idx: entry.layer_idx,
            site_mask: entry.site_mask,
            rank: entry.rank,
            has_cast_gate: entry.has_cast_gate,
            rectified_half_space: entry.rectified_half_space,
            cast_threshold: entry.cast_threshold,
            alphas: entry.alphas.clone(),
            thresholds: entry.thresholds.clone(),
            basis_norms,
            max_pairwise_dot: entry_max_dot,
            cast_detector_norm,
        });
    }

    Ok(InspectMetrics {
        max_norm_error,
        max_pairwise_dot,
        has_any_cast_gate,
        entries: summaries,
    })
}

fn encode_sb2str02(bundle: &SteeringBundle) -> crate::Result<Vec<u8>> {
    validate_steering_bundle(bundle)?;
    let entry_count =
        u32::try_from(bundle.entries.len()).map_err(|_| "SB2STR02 entry_count exceeds u32.")?;
    let mut flags = u32::from(bundle.default_norm_preserving);
    if bundle.withdrawal_tokens > 0 {
        flags |= 0b10;
    }

    let mut out = Vec::with_capacity(SB2STR02_HEADER_BYTES + bundle.entries.len() * 64);
    out.extend_from_slice(SB2STR02_MAGIC);
    out.extend_from_slice(&SB2STR02_VERSION.to_le_bytes());
    out.extend_from_slice(&bundle.dim.to_le_bytes());
    out.extend_from_slice(&bundle.num_layers.to_le_bytes());
    out.extend_from_slice(&entry_count.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&bundle.withdrawal_tokens.to_le_bytes());

    for entry in &bundle.entries {
        out.extend_from_slice(&entry.layer_idx.to_le_bytes());
        out.push(entry.site_mask);
        out.push(entry.rank);
        out.push(u8::from(entry.has_cast_gate));
        out.push(u8::from(entry.rectified_half_space));
        out.extend_from_slice(&entry.cast_threshold.to_le_bytes());
        for &alpha in &entry.alphas {
            out.extend_from_slice(&alpha.to_le_bytes());
        }
        for &threshold in &entry.thresholds {
            out.extend_from_slice(&threshold.to_le_bytes());
        }
        for dir in &entry.basis {
            for &val in dir {
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
        if let Some(detector) = &entry.cast_detector {
            for &val in detector {
                out.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    Ok(out)
}

fn decode_sb2str02(bytes: &[u8]) -> crate::Result<(SteeringBundle, InspectMetrics)> {
    if bytes.len() < SB2STR02_HEADER_BYTES {
        return Err("SB2STR02 bundle truncated before 32-byte header.".into());
    }
    if &bytes[0..8] != SB2STR02_MAGIC {
        return Err("Invalid SB2STR02 magic header.".into());
    }
    let version = read_u32_le(bytes, 8)?;
    if version != SB2STR02_VERSION {
        return Err(format!(
            "Unsupported SB2STR02 version {version}; expected 2."
        ));
    }
    let dim = read_u32_le(bytes, 12)?;
    let num_layers = read_u32_le(bytes, 16)?;
    let entry_count = read_u32_le(bytes, 20)?;
    let flags = read_u32_le(bytes, 24)?;
    let withdrawal_tokens = read_u32_le(bytes, 28)?;

    if dim == 0 || num_layers == 0 {
        return Err("SB2STR02 requires dim > 0 and num_layers > 0.".into());
    }
    if entry_count == 0 || entry_count > num_layers {
        return Err("SB2STR02 entry_count must be in 1..=num_layers.".into());
    }
    if (flags & !0b11) != 0 {
        return Err(format!(
            "SB2STR02 reserved header flags bits set: {flags:#x}."
        ));
    }
    let default_norm_preserving = (flags & 0b01) != 0;
    let has_withdrawal_window = (flags & 0b10) != 0;
    if has_withdrawal_window && withdrawal_tokens == 0 {
        return Err("SB2STR02 has_withdrawal_window=1 requires withdrawal_tokens > 0.".into());
    }
    if !has_withdrawal_window && withdrawal_tokens != 0 {
        return Err("SB2STR02 has_withdrawal_window=0 requires withdrawal_tokens == 0.".into());
    }

    let dim_usize = usize::try_from(dim).map_err(|_| "SB2STR02 dim exceeds usize.")?;
    let entry_count_usize =
        usize::try_from(entry_count).map_err(|_| "SB2STR02 entry_count exceeds usize.")?;
    let mut offset = SB2STR02_HEADER_BYTES;
    let mut entries = Vec::with_capacity(entry_count_usize);

    for _ in 0..entry_count_usize {
        if offset + 12 > bytes.len() {
            return Err("SB2STR02 entry header truncated.".into());
        }
        let layer_idx = read_u32_le(bytes, offset)?;
        offset += 4;
        let site_mask = bytes[offset];
        let rank = bytes[offset + 1];
        let has_cast_gate_byte = bytes[offset + 2];
        let mode_flags = bytes[offset + 3];
        offset += 4;

        let has_cast_gate = match has_cast_gate_byte {
            0 => false,
            1 => true,
            other => {
                return Err(format!(
                    "SB2STR02 invalid has_cast_gate={other}; expected 0 or 1."
                ));
            }
        };
        if (mode_flags & !0b1) != 0 {
            return Err(format!(
                "SB2STR02 reserved entry mode_flags bits set: {mode_flags:#x}."
            ));
        }
        let rectified_half_space = (mode_flags & 0b1) != 0;
        let cast_threshold = read_f32_le(bytes, offset, "SB2STR02 cast_threshold")?;
        offset += 4;
        if !(1..=4).contains(&rank) {
            return Err(format!("SB2STR02 entry rank {rank} must be in 1..=4."));
        }
        let rank_usize = usize::from(rank);
        let alphas = read_f32_vec_le(bytes, &mut offset, rank_usize, "SB2STR02 alphas")?;
        let thresholds = read_f32_vec_le(bytes, &mut offset, rank_usize, "SB2STR02 thresholds")?;
        let mut basis = Vec::with_capacity(rank_usize);
        for _ in 0..rank_usize {
            basis.push(read_f32_vec_le(
                bytes,
                &mut offset,
                dim_usize,
                "SB2STR02 basis",
            )?);
        }
        let cast_detector = if has_cast_gate {
            Some(read_f32_vec_le(
                bytes,
                &mut offset,
                dim_usize,
                "SB2STR02 cast_detector",
            )?)
        } else {
            None
        };

        entries.push(SteeringEntry {
            layer_idx,
            site_mask,
            rank,
            has_cast_gate,
            rectified_half_space,
            cast_threshold,
            alphas,
            thresholds,
            basis,
            cast_detector,
        });
    }

    if offset != bytes.len() {
        return Err(format!(
            "SB2STR02 trailing bytes detected: parsed {offset} of {} bytes.",
            bytes.len()
        ));
    }

    let bundle = SteeringBundle {
        dim,
        num_layers,
        default_norm_preserving,
        withdrawal_tokens,
        entries,
    };
    let metrics = validate_steering_bundle(&bundle)?;
    Ok((bundle, metrics))
}

fn normalize_f64(values: &[f64], label: &str) -> crate::Result<Vec<f64>> {
    let norm = l2_norm_f64(values);
    if !norm.is_finite() || norm <= 1e-12 {
        return Err(format!("{label} has zero or nonfinite L2 norm."));
    }
    let inv = 1.0 / norm;
    Ok(values.iter().map(|&v| v * inv).collect())
}

fn quantize_unit_f32(values: &[f64], label: &str) -> crate::Result<Vec<f32>> {
    let unit = normalize_f64(values, label)?;
    let out: Vec<f32> = unit.iter().map(|&v| f64_to_f32(v)).collect();
    let norm = l2_norm_f32(&out);
    if !norm.is_finite() || (norm - 1.0).abs() > NORM_TOLERANCE {
        return Err(format!(
            "Quantized f32 {label} L2 norm {norm} exceeds tolerance {NORM_TOLERANCE}."
        ));
    }
    Ok(out)
}

fn mean_vectors_f64(vectors: &[Vec<f32>], dim: usize, label: &str) -> crate::Result<Vec<f64>> {
    if vectors.is_empty() {
        return Err(format!("{label} must contain at least one vector."));
    }
    let mut sum = vec![0.0_f64; dim];
    for vec in vectors {
        if vec.len() != dim {
            return Err(format!(
                "{label} vector length {} != expected dim {dim}.",
                vec.len()
            ));
        }
        for (dst, &val) in sum.iter_mut().zip(vec) {
            let v = f64::from(val);
            if !v.is_finite() {
                return Err(format!("Nonfinite element in {label} vector."));
            }
            *dst += v;
        }
    }
    let inv = 1.0 / usize_to_f64(vectors.len());
    for dst in &mut sum {
        *dst *= inv;
    }
    Ok(sum)
}

fn biproject_in_place(vec: &mut [f64], mu_neg_hat: Option<&[f64]>) {
    if let Some(hat) = mu_neg_hat {
        let proj = dot_f64(vec, hat);
        for (dst, &h) in vec.iter_mut().zip(hat) {
            *dst -= proj * h;
        }
    }
}

fn subsample_rows<'a>(rows: &'a [Vec<f32>], max_rows: usize) -> Vec<&'a [f32]> {
    if rows.len() <= max_rows {
        return rows.iter().map(Vec::as_slice).collect();
    }
    (0..max_rows)
        .map(|i| {
            let idx = (i * (rows.len() - 1)) / (max_rows - 1);
            rows[idx].as_slice()
        })
        .collect()
}

struct NullSpaceProjector {
    rows: Vec<Vec<f64>>,
    chol: crate::dense_linalg::CholeskyFactor,
}

impl NullSpaceProjector {
    fn build(rows: &[Vec<f32>], ridge: f64, mu_neg_hat: Option<&[f64]>) -> crate::Result<Self> {
        // Solve in the same subspace as the contrast. Otherwise subtracting a
        // preserve row with a component along the control mean can restore that
        // component, even reversing the sign of the observed separation.
        let sampled: Vec<_> = subsample_rows(rows, MAX_PRESERVE_ROWS)
            .into_iter()
            .map(|row| {
                let mut projected: Vec<_> = row.iter().copied().map(f64::from).collect();
                biproject_in_place(&mut projected, mu_neg_hat);
                projected
            })
            .collect();
        let m_p = sampled.len();
        if m_p == 0 {
            return Err("AlphaSteer preserve set cannot be empty.".into());
        }
        let mut gram = vec![0.0_f64; m_p * m_p];
        for i in 0..m_p {
            for j in i..m_p {
                let entry = dot_f64(&sampled[i], &sampled[j]);
                if !entry.is_finite() {
                    return Err("Nonfinite entry in AlphaSteer preserve Gram matrix.".into());
                }
                gram[i * m_p + j] = entry;
                gram[j * m_p + i] = entry;
            }
            gram[i * m_p + i] += ridge;
        }
        let chol = crate::dense_linalg::CholeskyFactor::from_row_major_f64(
            &gram,
            m_p,
            "AlphaSteer preserve Gram matrix is not numerically positive definite.",
        )?;
        Ok(Self {
            rows: sampled,
            chol,
        })
    }

    fn project_in_place(&self, vec: &mut [f64]) -> crate::Result<()> {
        let mut coeffs: Vec<f64> = self.rows.iter().map(|row| dot_f64(row, vec)).collect();
        self.chol.solve_in_place_f64(&mut coeffs)?;
        for (row, &weight) in self.rows.iter().zip(&coeffs) {
            if !weight.is_finite() {
                return Err("Nonfinite Woodbury coefficient in AlphaSteer projection.".into());
            }
            for (dst, &act) in vec.iter_mut().zip(row) {
                *dst -= weight * act;
            }
        }
        if vec.iter().any(|v| !v.is_finite()) {
            return Err("Nonfinite steering component after AlphaSteer projection.".into());
        }
        Ok(())
    }
}

fn empirical_quantile(values: &mut [f64], quantile: f64) -> crate::Result<f64> {
    if values.is_empty() {
        return Err("Cannot compute quantile of empty sample set.".into());
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let idx = f64_ceil_to_usize(quantile * usize_to_f64(n))
        .saturating_sub(1)
        .min(n - 1);
    Ok(values[idx])
}

const fn normalize_zero_f32(value: f32) -> f32 {
    if value == 0.0 { 0.0 } else { value }
}

fn compute_layer_alpha(
    layer_idx: u32,
    selected_layers: &[u32],
    curve: DepthCurve,
    peak_layer: Option<f64>,
    sigma: Option<f64>,
    base_alpha: f64,
) -> f32 {
    let min_l = selected_layers[0];
    let max_l = selected_layers[selected_layers.len() - 1];
    let weight = match curve {
        DepthCurve::Uniform => 1.0,
        DepthCurve::Cosine => {
            if selected_layers.len() == 1 {
                1.0
            } else {
                let center = peak_layer.unwrap_or_else(|| 0.5 * f64::from(min_l + max_l));
                let half_span = (0.5 * f64::from(max_l - min_l))
                    .max(center - f64::from(min_l))
                    .max(f64::from(max_l) - center)
                    .max(1.0);
                let radius = half_span + 1.0;
                let ratio = ((f64::from(layer_idx) - center).abs() / radius).min(1.0);
                0.5 * (1.0 + (std::f64::consts::PI * ratio).cos())
            }
        }
        DepthCurve::Gaussian => {
            if selected_layers.len() == 1 && peak_layer.is_none() {
                1.0
            } else {
                let center = peak_layer.unwrap_or_else(|| 0.5 * f64::from(min_l + max_l));
                let width = sigma.unwrap_or_else(|| (f64::from(max_l - min_l) / 3.0).max(1.0));
                let z = (f64::from(layer_idx) - center) / width;
                (-0.5 * z * z).exp()
            }
        }
    };
    let alpha = (base_alpha * weight).clamp(0.0, MAX_ALPHA);
    normalize_zero_f32(f64_to_f32(alpha))
}

fn orient_deterministic(vec: &mut [f64], preferred: Option<&[f64]>) {
    if let Some(target) = preferred {
        let dot = dot_f64(vec, target);
        if dot.abs() > 1e-12 {
            if dot < 0.0 {
                for v in vec.iter_mut() {
                    *v = -*v;
                }
            }
            return;
        }
    }
    if let Some((_, &peak)) = vec
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        && peak < 0.0
    {
        for v in vec.iter_mut() {
            *v = -*v;
        }
    }
}

fn extract_concept_cone(
    layer: &LayerVectors<'_>,
    dim: usize,
    rank: u8,
    mu_neg: &[f64],
    mu_neg_hat: Option<&[f64]>,
    delta_raw: &[f64],
    delta_proc: &[f64],
    null_projector: Option<&NullSpaceProjector>,
) -> crate::Result<Vec<Vec<f32>>> {
    if rank == 1 {
        return Ok(vec![quantize_unit_f32(delta_proc, "rank-1 direction")?]);
    }

    let k = usize::from(rank);
    let pos_sampled = subsample_rows(layer.positive, MAX_GRAM_ROWS);
    let m = pos_sampled.len();
    if m < k {
        return Err(format!(
            "Layer {} positive capture count ({m}) is less than requested rank ({k}).",
            layer.layer_idx
        ));
    }

    let mut diff_rows = Vec::with_capacity(m);
    for row in pos_sampled {
        let mut d: Vec<f64> = row
            .iter()
            .zip(mu_neg)
            .map(|(&p, &mn)| f64::from(p) - mn)
            .collect();
        biproject_in_place(&mut d, mu_neg_hat);
        if let Some(proj) = null_projector {
            proj.project_in_place(&mut d)?;
        }
        diff_rows.push(d);
    }

    let mut gram = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in i..m {
            let entry = dot_f64(&diff_rows[i], &diff_rows[j]);
            if !entry.is_finite() {
                return Err("Nonfinite entry in concept-cone Gram matrix.".into());
            }
            gram[i * m + j] = entry;
            gram[j * m + i] = entry;
        }
    }

    let (eigenvalues, eigvecs) = crate::dense_linalg::symmetric_eigen_psd_f64(&gram, m)?;
    let top_lambda = eigenvalues[0];
    if top_lambda <= 1e-24 {
        return Err(format!(
            "Layer {} concept-cone Gram matrix has zero energy.",
            layer.layer_idx
        ));
    }
    let eig_tol = (top_lambda * 1e-12).max(1e-24);

    let mut basis_f64: Vec<Vec<f64>> = Vec::with_capacity(k);
    for j in 0..k {
        if eigenvalues[j] <= eig_tol {
            return Err(format!(
                "Layer {} effective rank ({j}) is less than requested rank ({k}).",
                layer.layer_idx
            ));
        }
        let mut u = vec![0.0_f64; dim];
        for (a, row) in diff_rows.iter().enumerate() {
            let coeff = eigvecs[j][a];
            for (dst, &val) in u.iter_mut().zip(row) {
                *dst += coeff * val;
            }
        }
        for _ in 0..2 {
            for prev in &basis_f64 {
                let proj = dot_f64(&u, prev);
                for (dst, &p) in u.iter_mut().zip(prev) {
                    *dst -= proj * p;
                }
            }
        }
        let norm = l2_norm_f64(&u);
        if !norm.is_finite() || norm <= 1e-12 {
            return Err(format!(
                "Layer {} concept-cone basis vector {j} collapsed during Gram-Schmidt.",
                layer.layer_idx
            ));
        }
        let inv = 1.0 / norm;
        for v in &mut u {
            *v *= inv;
        }
        // The runtime dots each direction with the original residual. The
        // regularized contrast can point to the opposite side of this axis.
        orient_deterministic(&mut u, Some(delta_raw));
        basis_f64.push(u);
    }

    let mut basis_f32 = Vec::with_capacity(k);
    for (j, vec) in basis_f64.iter().enumerate() {
        basis_f32.push(quantize_unit_f32(
            vec,
            &format!("layer {} basis[{j}]", layer.layer_idx),
        )?);
    }
    for i in 0..k {
        for j in (i + 1)..k {
            let dot_abs = dot_f32(&basis_f32[i], &basis_f32[j]).abs();
            if dot_abs > ORTHO_TOLERANCE {
                return Err(format!(
                    "Layer {} quantized basis[{i}].basis[{j}] dot={dot_abs} exceeded {ORTHO_TOLERANCE}.",
                    layer.layer_idx
                ));
            }
        }
    }
    Ok(basis_f32)
}

fn calibrate_threshold(
    layer: &LayerVectors<'_>,
    direction: &[f32],
    quantile: Option<f64>,
) -> crate::Result<f32> {
    let mut dots: Vec<_> = layer
        .negative
        .iter()
        .chain(layer.preserve.unwrap_or_default())
        .map(|row| dot_f32(row, direction))
        .collect();
    let boundary = empirical_quantile(&mut dots, quantile.unwrap_or(0.95))?;
    // Both CAST and rectification activate strictly above the stored f32.
    // Rounding down would activate the very sample that defines the quantile.
    let mut threshold = f64_to_f32(boundary);
    if f64::from(threshold) < boundary {
        threshold = threshold.next_up();
    }
    if !threshold.is_finite() {
        return Err("Calibration threshold exceeds the finite SB2STR02 range.".into());
    }
    Ok(normalize_zero_f32(threshold))
}

// Only pinned writer captures guarantee one aligned row per prompt at the
// actual projection site. A large layer total could be the same prompt every time.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WriterCoverage {
    positive_active_layers: Vec<usize>,
    negative_active_layers: Vec<usize>,
    preserve_active_layers: Vec<usize>,
}

impl WriterCoverage {
    fn for_evidence(evidence: Option<&CaptureEvidence>, inputs: &LoadedInputs) -> Option<Self> {
        if evidence?.capture_site == capture_evidence::CaptureSite::PostBlock {
            return None;
        }
        Some(Self {
            positive_active_layers: vec![0; inputs.positive[0].len()],
            negative_active_layers: vec![0; inputs.negative[0].len()],
            preserve_active_layers: vec![0; inputs.preserve.as_ref().map_or(0, |v| v[0].len())],
        })
    }
}

/// Count captured rows with at least one nonzero steering coefficient at
/// scale one. Live trajectories and response quality require separate evidence.
fn active_rows(entry: &SteeringEntry, rows: &[Vec<f32>], mut hits: Option<&mut [usize]>) -> usize {
    rows.iter()
        .enumerate()
        .filter(|&(index, row)| {
            if let Some(detector) = &entry.cast_detector
                && dot_f32(row, detector) <= f64::from(entry.cast_threshold)
            {
                return false;
            }
            let active = entry.basis.iter().enumerate().any(|(i, direction)| {
                let dot = dot_f32(row, direction);
                entry.alphas[i] != 0.0
                    && if entry.rectified_half_space {
                        dot > f64::from(entry.thresholds[i])
                    } else {
                        dot != 0.0
                    }
            });
            if active && let Some(counts) = hits.as_deref_mut() {
                counts[index] += 1;
            }
            active
        })
        .count()
}

fn validate_extract_request(req: &ExtractRequest) -> crate::Result<()> {
    if req.schema_version != SCHEMA_VERSION {
        return Err("steering-extract extract requires schemaVersion 1.".into());
    }
    if !(1..=4).contains(&req.rank) {
        return Err("rank must be in 1..=4.".into());
    }
    if !(1..=15).contains(&req.site_mask) {
        return Err("siteMask must be in 1..=15.".into());
    }
    if let Some(evidence) = &req.capture_evidence {
        evidence.validate_mask(req.site_mask)?;
    }
    if !req.base_alpha.is_finite() || !(0.0..=MAX_ALPHA).contains(&req.base_alpha) {
        return Err("baseAlpha must be finite and in 0.0..=2.0.".into());
    }
    if let Some(ridge) = req.null_space_ridge
        && (!ridge.is_finite() || ridge <= 0.0)
    {
        return Err("nullSpaceRidge must be finite and > 0.0.".into());
    }
    if let (Some(lmin), Some(lmax)) = (req.layer_min, req.layer_max)
        && lmin > lmax
    {
        return Err("layerMin cannot exceed layerMax.".into());
    }
    if let Some(peak) = req.peak_layer
        && !peak.is_finite()
    {
        return Err("peakLayer must be finite.".into());
    }
    if let Some(sigma) = req.sigma
        && (!sigma.is_finite() || sigma <= 0.0)
    {
        return Err("sigma must be finite and > 0.0.".into());
    }
    if let Some(q) = req.threshold_quantile
        && (!q.is_finite() || !(0.5..=1.0).contains(&q))
    {
        return Err("thresholdQuantile must be finite and in 0.5..=1.0.".into());
    }
    if let Some(q) = req.cast_threshold_quantile
        && (!q.is_finite() || !(0.5..=1.0).contains(&q))
    {
        return Err("castThresholdQuantile must be finite and in 0.5..=1.0.".into());
    }
    if req.threshold_quantile.is_some() && !req.rectified {
        return Err("thresholdQuantile requires rectified steering.".into());
    }
    if req.cast_threshold_quantile.is_some() && !req.cast_gate {
        return Err("castThresholdQuantile requires castGate.".into());
    }

    let has_inline = req.inline_layers.is_some();
    if has_inline && req.capture_evidence.is_some() {
        return Err("captureEvidence requires file-backed SB2CAP01 inputs.".into());
    }
    let has_paths = req.positive_capture_paths.is_some()
        || req.negative_capture_paths.is_some()
        || req.preserve_capture_paths.is_some();
    if has_inline == has_paths {
        return Err(
            "Specify either inlineLayers OR positiveCapturePaths + negativeCapturePaths (not both or neither)."
                .into(),
        );
    }
    if has_paths
        && (req
            .positive_capture_paths
            .as_ref()
            .is_none_or(Vec::is_empty)
            || req
                .negative_capture_paths
                .as_ref()
                .is_none_or(Vec::is_empty))
    {
        return Err("Both positiveCapturePaths and negativeCapturePaths must be non-empty.".into());
    }

    validate_output_file_path(&req.output_path, "outputPath")?;
    if let Some(v1_path) = &req.export_v1_path {
        validate_output_file_path(v1_path, "exportV1Path")?;
        if v1_path == &req.output_path {
            return Err("exportV1Path must differ from outputPath.".into());
        }
    }
    Ok(())
}

fn load_capture_group(
    paths: &[PathBuf],
    role: CaptureRole,
    expected_meta: Option<(u32, u32, &[u32])>,
    inventory: &mut CaptureInventory<'_>,
) -> crate::Result<(u32, u32, Vec<u32>, Vec<Vec<Vec<f32>>>)> {
    let label = role.label();
    inventory.check_count(role, paths.len())?;
    let mut dim_opt = expected_meta.map(|m| m.0);
    let mut num_layers_opt = expected_meta.map(|m| m.1);
    let mut layer_indices_opt: Option<Vec<u32>> = expected_meta.map(|m| m.2.to_vec());
    let mut combined: Vec<Vec<Vec<f32>>> = Vec::new();

    for (index, path) in paths.iter().enumerate() {
        let bytes = read_validated_binary(path, MAX_CAPTURE_BYTES, label)?;
        let cap = parse_sb2cap01(&bytes)?;
        inventory.record(role, index, &bytes, &cap)?;
        match (dim_opt, num_layers_opt, &layer_indices_opt) {
            (Some(exp_dim), Some(exp_nl), Some(exp_layers)) => {
                if cap.dim != exp_dim
                    || cap.num_layers != exp_nl
                    || cap.layer_indices != *exp_layers
                {
                    return Err(format!(
                        "{label} capture header/layer_indices do not match other captures."
                    ));
                }
            }
            _ => {
                dim_opt = Some(cap.dim);
                num_layers_opt = Some(cap.num_layers);
                combined = vec![Vec::new(); cap.layer_indices.len()];
                layer_indices_opt = Some(cap.layer_indices);
            }
        }
        if combined.is_empty() {
            combined = vec![Vec::new(); cap.per_layer_vectors.len()];
        }
        for (dst, src) in combined.iter_mut().zip(cap.per_layer_vectors) {
            dst.extend(src);
        }
    }

    Ok((
        dim_opt.ok_or("Missing capture dim.")?,
        num_layers_opt.ok_or("Missing capture num_layers.")?,
        layer_indices_opt.ok_or("Missing capture layer_indices.")?,
        combined,
    ))
}

struct LoadedInputs {
    dim: u32,
    num_layers: u32,
    layer_indices: Vec<u32>,
    positive: Vec<Vec<Vec<f32>>>,
    negative: Vec<Vec<Vec<f32>>>,
    preserve: Option<Vec<Vec<Vec<f32>>>>,
    capture_inventory: Option<Value>,
}

fn load_extract_inputs(req: &ExtractRequest) -> crate::Result<LoadedInputs> {
    if let Some(inline) = &req.inline_layers {
        if inline.is_empty() {
            return Err("inlineLayers must contain at least one layer.".into());
        }
        let mut seen = BTreeSet::new();
        let mut dim_opt: Option<usize> = None;
        let mut max_layer = 0_u32;
        let mut ordered: Vec<&InlineLayerInput> = inline.iter().collect();
        ordered.sort_by_key(|layer| layer.layer_index);

        for layer in &ordered {
            if !seen.insert(layer.layer_index) {
                return Err(format!(
                    "Duplicate layerIndex {} in inlineLayers.",
                    layer.layer_index
                ));
            }
            max_layer = max_layer.max(layer.layer_index);
            if layer.positive_vectors.is_empty() || layer.negative_vectors.is_empty() {
                return Err(format!(
                    "Layer {} positiveVectors and negativeVectors must be non-empty.",
                    layer.layer_index
                ));
            }
            if let Some(pres) = &layer.preserve_vectors
                && pres.is_empty()
            {
                return Err(format!(
                    "Layer {} preserveVectors cannot be an empty array; omit it if unused.",
                    layer.layer_index
                ));
            }
            for vec in layer
                .positive_vectors
                .iter()
                .chain(layer.negative_vectors.iter())
                .chain(layer.preserve_vectors.iter().flatten())
            {
                if vec.is_empty() {
                    return Err("Capture vectors must have non-zero dimension.".into());
                }
                if let Some(expected) = dim_opt {
                    if vec.len() != expected {
                        return Err(
                            "All inlineLayers capture vectors must share the same dim.".into()
                        );
                    }
                } else {
                    dim_opt = Some(vec.len());
                }
                if vec.iter().any(|v| !v.is_finite()) {
                    return Err("Capture vector contains nonfinite value.".into());
                }
            }
        }

        let has_any_preserve = ordered.iter().any(|l| l.preserve_vectors.is_some());
        if has_any_preserve && ordered.iter().any(|l| l.preserve_vectors.is_none()) {
            return Err(
                "Either provide preserveVectors for all inlineLayers or omit for all.".into(),
            );
        }

        let dim_usize = dim_opt.ok_or("Missing inlineLayers dimension.")?;
        let dim = u32::try_from(dim_usize).map_err(|_| "dim exceeds u32.")?;
        let min_num_layers = max_layer
            .checked_add(1)
            .ok_or("layerIndex overflowed u32.")?;
        let num_layers = match req.num_layers {
            Some(nl) => {
                if nl < min_num_layers {
                    return Err(format!(
                        "numLayers ({nl}) must exceed max inline layerIndex ({max_layer})."
                    ));
                }
                nl
            }
            None => min_num_layers,
        };

        let layer_indices = ordered.iter().map(|l| l.layer_index).collect();
        let positive = ordered.iter().map(|l| l.positive_vectors.clone()).collect();
        let negative = ordered.iter().map(|l| l.negative_vectors.clone()).collect();
        let preserve = if has_any_preserve {
            Some(
                ordered
                    .iter()
                    .filter_map(|l| l.preserve_vectors.clone())
                    .collect(),
            )
        } else {
            None
        };
        return Ok(LoadedInputs {
            dim,
            num_layers,
            layer_indices,
            positive,
            negative,
            preserve,
            capture_inventory: None,
        });
    }

    let pos_paths = req
        .positive_capture_paths
        .as_deref()
        .ok_or("Missing positiveCapturePaths.")?;
    let neg_paths = req
        .negative_capture_paths
        .as_deref()
        .ok_or("Missing negativeCapturePaths.")?;
    let mut inventory = CaptureInventory::new(req.capture_evidence.as_ref())?;
    let (dim, num_layers, layer_indices, positive) =
        load_capture_group(pos_paths, CaptureRole::Positive, None, &mut inventory)?;
    if let Some(req_nl) = req.num_layers
        && req_nl != num_layers
    {
        return Err(format!(
            "numLayers ({req_nl}) does not match SB2CAP01 num_layers ({num_layers})."
        ));
    }
    let (_, _, _, negative) = load_capture_group(
        neg_paths,
        CaptureRole::Negative,
        Some((dim, num_layers, &layer_indices)),
        &mut inventory,
    )?;
    let preserve = if let Some(pres_paths) = req.preserve_capture_paths.as_deref() {
        if pres_paths.is_empty() {
            return Err("preserveCapturePaths cannot be empty when supplied.".into());
        }
        Some(
            load_capture_group(
                pres_paths,
                CaptureRole::Preserve,
                Some((dim, num_layers, &layer_indices)),
                &mut inventory,
            )?
            .3,
        )
    } else {
        inventory.check_count(CaptureRole::Preserve, 0)?;
        None
    };

    Ok(LoadedInputs {
        dim,
        num_layers,
        layer_indices,
        positive,
        negative,
        preserve,
        capture_inventory: Some(inventory.receipt()),
    })
}

fn select_v1_layer_pos(selected_layers: &[u32], peak_layer: Option<f64>) -> usize {
    if let Some(peak) = peak_layer {
        selected_layers
            .iter()
            .enumerate()
            .min_by(|(idx_a, layer_a), (idx_b, layer_b)| {
                let da = (f64::from(**layer_a) - peak).abs();
                let db = (f64::from(**layer_b) - peak).abs();
                da.total_cmp(&db).then_with(|| idx_a.cmp(idx_b))
            })
            .map_or(0, |(idx, _)| idx)
    } else {
        selected_layers.len() / 2
    }
}

fn extract(req: &ExtractRequest) -> crate::Result<Value> {
    validate_extract_request(req)?;
    let inputs = load_extract_inputs(req)?;
    let mut coverage = WriterCoverage::for_evidence(req.capture_evidence.as_ref(), &inputs);
    if req.export_v1_path.is_some() && inputs.dim != V1_DIM {
        return Err(format!(
            "exportV1Path requires model hidden dim == {V1_DIM}, got {}.",
            inputs.dim
        ));
    }
    let dim_usize = usize::try_from(inputs.dim).map_err(|_| "dim exceeds usize.")?;

    let mut selected_positions = Vec::new();
    let mut selected_layers = Vec::new();
    for (pos, &layer_idx) in inputs.layer_indices.iter().enumerate() {
        let ge_min = req.layer_min.is_none_or(|min_l| layer_idx >= min_l);
        let le_max = req.layer_max.is_none_or(|max_l| layer_idx <= max_l);
        if ge_min && le_max {
            selected_positions.push(pos);
            selected_layers.push(layer_idx);
        }
    }
    if selected_layers.is_empty() {
        return Err("layerMin/layerMax range selected zero capture layers.".into());
    }

    let mut entries = Vec::with_capacity(selected_layers.len());
    let mut diagnostics = Vec::with_capacity(selected_layers.len());

    for &pos in &selected_positions {
        let layer_idx = inputs.layer_indices[pos];
        let layer_vecs = LayerVectors {
            layer_idx,
            positive: &inputs.positive[pos],
            negative: &inputs.negative[pos],
            preserve: inputs.preserve.as_ref().map(|p| p[pos].as_slice()),
        };

        let mu_pos = mean_vectors_f64(layer_vecs.positive, dim_usize, "positive")?;
        let mu_neg = mean_vectors_f64(layer_vecs.negative, dim_usize, "negative")?;
        let delta_raw: Vec<f64> = mu_pos.iter().zip(&mu_neg).map(|(&p, &n)| p - n).collect();
        let delta_raw_norm = l2_norm_f64(&delta_raw);
        if !delta_raw_norm.is_finite() || delta_raw_norm <= 1e-12 {
            return Err(format!(
                "Layer {layer_idx} positive and negative means have zero difference."
            ));
        }

        let mu_neg_norm = l2_norm_f64(&mu_neg);
        let mu_neg_hat = if mu_neg_norm > 1e-12 {
            Some(normalize_f64(&mu_neg, "mu_neg")?)
        } else {
            None
        };
        let harmless_cosine_before = mu_neg_hat
            .as_deref()
            .map_or(0.0, |hat| dot_f64(&delta_raw, hat) / delta_raw_norm);

        let control_axis = if req.biproject {
            mu_neg_hat.as_deref()
        } else {
            None
        };
        let null_projector = if let Some(ridge) = req.null_space_ridge {
            let source_rows = layer_vecs.preserve.unwrap_or(layer_vecs.negative);
            Some(NullSpaceProjector::build(source_rows, ridge, control_axis)?)
        } else {
            None
        };

        let mut delta_proc = delta_raw.clone();
        biproject_in_place(&mut delta_proc, control_axis);
        let norm_before_null = l2_norm_f64(&delta_proc);
        if let Some(proj) = &null_projector {
            proj.project_in_place(&mut delta_proc)?;
        }
        let norm_after_null = l2_norm_f64(&delta_proc);
        if !norm_after_null.is_finite() || norm_after_null <= 1e-12 {
            return Err(format!(
                "Layer {layer_idx} steering vector collapsed to zero after biprojection/null-space projection."
            ));
        }
        let null_space_retention = if null_projector.is_some() && norm_before_null > 0.0 {
            (norm_after_null / norm_before_null).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let basis = extract_concept_cone(
            &layer_vecs,
            dim_usize,
            req.rank,
            &mu_neg,
            control_axis,
            &delta_raw,
            &delta_proc,
            null_projector.as_ref(),
        )?;

        let primary_norm = l2_norm_f32(&basis[0]);
        let harmless_cosine_after = mu_neg_hat
            .as_deref()
            .map_or(0.0, |hat| dot_f32_f64(&basis[0], hat) / primary_norm);
        let separation_margin = dot_f32_f64(&basis[0], &delta_raw) / primary_norm;

        let thresholds = if req.rectified {
            basis
                .iter()
                .map(|dir| {
                    Ok(calibrate_threshold(&layer_vecs, dir, req.threshold_quantile)?.max(0.0))
                })
                .collect::<crate::Result<Vec<_>>>()?
        } else {
            vec![0.0; basis.len()]
        };

        let (cast_threshold, cast_detector) = if req.cast_gate {
            let mut cast_vec = delta_raw;
            biproject_in_place(&mut cast_vec, control_axis);
            let detector =
                quantize_unit_f32(&cast_vec, &format!("layer {layer_idx} cast_detector"))?;
            let thresh = calibrate_threshold(&layer_vecs, &detector, req.cast_threshold_quantile)?;
            (thresh, Some(detector))
        } else {
            (0.0_f32, None)
        };

        let alpha = compute_layer_alpha(
            layer_idx,
            &selected_layers,
            req.depth_curve,
            req.peak_layer,
            req.sigma,
            req.base_alpha,
        );
        let alphas = vec![alpha; usize::from(req.rank)];

        let entry = SteeringEntry {
            layer_idx,
            site_mask: req.site_mask,
            rank: req.rank,
            has_cast_gate: req.cast_gate,
            rectified_half_space: req.rectified,
            cast_threshold,
            alphas,
            thresholds,
            basis,
            cast_detector,
        };
        diagnostics.push(LayerExtractionDiagnostics {
            layer_idx,
            separation_margin,
            harmless_cosine_before,
            harmless_cosine_after,
            null_space_retention,
            alphas: entry.alphas.clone(),
            thresholds: entry.thresholds.clone(),
            cast_threshold: req.cast_gate.then_some(cast_threshold),
            positive_count: layer_vecs.positive.len(),
            negative_count: layer_vecs.negative.len(),
            preserve_count: layer_vecs.preserve.map_or(0, <[Vec<f32>]>::len),
            positive_active_count: active_rows(
                &entry,
                layer_vecs.positive,
                coverage
                    .as_mut()
                    .map(|c| c.positive_active_layers.as_mut_slice()),
            ),
            negative_active_count: active_rows(
                &entry,
                layer_vecs.negative,
                coverage
                    .as_mut()
                    .map(|c| c.negative_active_layers.as_mut_slice()),
            ),
            preserve_active_count: active_rows(
                &entry,
                layer_vecs.preserve.unwrap_or_default(),
                coverage
                    .as_mut()
                    .map(|c| c.preserve_active_layers.as_mut_slice()),
            ),
        });
        entries.push(entry);
    }

    let bundle = SteeringBundle {
        dim: inputs.dim,
        num_layers: inputs.num_layers,
        default_norm_preserving: req.default_norm_preserving,
        withdrawal_tokens: req.withdrawal_tokens,
        entries,
    };
    let encoded = encode_sb2str02(&bundle)?;
    crate::fs_guard::write_atomic_bytes(&req.output_path, &encoded)
        .map_err(|error| format!("Cannot atomically write SB2STR02 bundle: {error}"))?;
    let sha256 = crate::identity::sha256(&encoded);

    let export_v1 = if let Some(v1_path) = &req.export_v1_path {
        if inputs.dim != V1_DIM {
            return Err(format!(
                "exportV1Path requires model hidden dim == {V1_DIM}, got {}.",
                inputs.dim
            ));
        }
        let pick_pos = select_v1_layer_pos(&selected_layers, req.peak_layer);
        let picked = &bundle.entries[pick_pos];
        let mut v1_bytes = Vec::with_capacity(dim_usize * 4);
        for &val in &picked.basis[0] {
            v1_bytes.extend_from_slice(&val.to_le_bytes());
        }
        crate::fs_guard::write_atomic_bytes(v1_path, &v1_bytes)
            .map_err(|error| format!("Cannot atomically write v1 vector: {error}"))?;
        Some(json!({
            "sha256": crate::identity::sha256(&v1_bytes),
            "bytes": v1_bytes.len(),
            "dim": inputs.dim,
            "layerIdx": picked.layer_idx
        }))
    } else {
        None
    };

    Ok(json!({
        "schemaVersion": SCHEMA_VERSION,
        "operation": "extract",
        "format": "SB2STR02",
        "sha256": sha256,
        "bytes": encoded.len(),
        "dim": bundle.dim,
        "numLayers": bundle.num_layers,
        "entryCount": bundle.entries.len(),
        "rank": req.rank,
        "siteMask": req.site_mask,
        "captureSite": req.capture_evidence.as_ref().map(|e| e.capture_site),
        "depthCurve": req.depth_curve.as_str(),
        "rectified": req.rectified,
        "castGate": req.cast_gate,
        "defaultNormPreserving": req.default_norm_preserving,
        "withdrawalTokens": bundle.withdrawal_tokens,
        "exportV1": export_v1,
        "captureInventory": inputs.capture_inventory,
        "writerCoverage": coverage,
        "layers": diagnostics
    }))
}

fn inspect(req: &InspectRequest) -> crate::Result<Value> {
    if req.schema_version != SCHEMA_VERSION {
        return Err("steering-extract inspect requires schemaVersion 1.".into());
    }
    if let Some(expected) = &req.expected_sha256
        && !crate::identity::is_lower_hex(expected, 64)
    {
        return Err("expectedSha256 must be 64 lowercase hex characters.".into());
    }

    let bytes = read_validated_binary(&req.path, MAX_STEERING_BYTES, "steering artifact")?;
    let sha256 = crate::identity::sha256(&bytes);
    if let Some(expected) = &req.expected_sha256
        && &sha256 != expected
    {
        return Err(format!(
            "Steering artifact SHA-256 {sha256} differs from expectedSha256 {expected}."
        ));
    }

    if bytes.starts_with(SB2STR02_MAGIC) {
        let (bundle, metrics) = decode_sb2str02(&bytes)?;
        return Ok(json!({
            "schemaVersion": SCHEMA_VERSION,
            "operation": "inspect",
            "format": "SB2STR02",
            "version": SB2STR02_VERSION,
            "sha256": sha256,
            "bytes": bytes.len(),
            "dim": bundle.dim,
            "numLayers": bundle.num_layers,
            "entryCount": bundle.entries.len(),
            "defaultNormPreserving": bundle.default_norm_preserving,
            "hasWithdrawalWindow": bundle.withdrawal_tokens > 0,
            "withdrawalTokens": bundle.withdrawal_tokens,
            "hasAnyCastGate": metrics.has_any_cast_gate,
            "maxNormError": metrics.max_norm_error,
            "maxPairwiseDot": metrics.max_pairwise_dot,
            "entries": metrics.entries
        }));
    }

    if bytes.len() == V1_VECTOR_BYTES {
        let mut offset = 0_usize;
        let vec = read_f32_vec_le(
            &bytes,
            &mut offset,
            usize::try_from(V1_DIM).map_err(|_| "V1_DIM overflow.")?,
            "v1 direction",
        )?;
        let l2_norm = l2_norm_f32(&vec);
        let norm_error = (l2_norm - 1.0).abs();
        if !l2_norm.is_finite() || norm_error > NORM_TOLERANCE {
            return Err(format!(
                "v1 direction L2 norm {l2_norm} deviates by {norm_error} (> {NORM_TOLERANCE})."
            ));
        }
        return Ok(json!({
            "schemaVersion": SCHEMA_VERSION,
            "operation": "inspect",
            "format": "v1-raw-f32",
            "version": 1,
            "sha256": sha256,
            "bytes": bytes.len(),
            "dim": V1_DIM,
            "l2Norm": l2_norm,
            "normError": norm_error,
            "hasAnyCastGate": false,
            "hasWithdrawalWindow": false,
            "withdrawalTokens": 0
        }));
    }

    Err(format!(
        "Unrecognized steering artifact ({} bytes): expected SB2STR02 header or exact {V1_VECTOR_BYTES}-byte v1 raw f32 vector.",
        bytes.len()
    ))
}

fn validate_power_endpoint(endpoint: PowerEndpoint, label: &str) -> crate::Result<()> {
    if let Some(pct) = endpoint.charge_percent
        && pct > 100
    {
        return Err(format!("{label}.chargePercent must be in 0..=100."));
    }
    Ok(())
}

fn plan(req: &PlanRequest) -> crate::Result<Value> {
    if req.schema_version != SCHEMA_VERSION {
        return Err("steering-extract plan requires schemaVersion 1.".into());
    }
    if req.budget_seconds == 0 || req.budget_seconds > MAX_PLAN_BUDGET_SECONDS {
        return Err(format!(
            "budgetSeconds ({}) must be in 1..={MAX_PLAN_BUDGET_SECONDS} for bounded AC X2 diagnostic.",
            req.budget_seconds
        ));
    }
    if !req.free_memory_gib.is_finite() || req.free_memory_gib < MIN_PLAN_FREE_MEMORY_GIB {
        return Err(format!(
            "freeMemoryGiB ({}) must be finite and >= {MIN_PLAN_FREE_MEMORY_GIB}.",
            req.free_memory_gib
        ));
    }
    if !req.base_alpha.is_finite() || !(0.0..=MAX_ALPHA).contains(&req.base_alpha) {
        return Err("baseAlpha must be finite and in 0.0..=2.0.".into());
    }
    validate_power_endpoint(req.power_before, "powerBefore")?;
    validate_power_endpoint(req.power_after, "powerAfter")?;

    if req.power_before.ac_status != AcStatus::Connected
        || req.power_after.ac_status != AcStatus::Connected
    {
        return Err(format!(
            "AC X2 diagnostic planner requires acStatus='connected' at both endpoints (got '{}' -> '{}').",
            req.power_before.ac_status.as_str(),
            req.power_after.ac_status.as_str()
        ));
    }
    if req.power_before.battery_saver == Some(true) || req.power_after.battery_saver == Some(true) {
        return Err("AC X2 diagnostic planner forbids batterySaver=true.".into());
    }
    if req.power_before.battery_saver != req.power_after.battery_saver {
        return Err("powerBefore.batterySaver and powerAfter.batterySaver must match.".into());
    }

    let inspect_slot = |path: &Path, format: &str| -> crate::Result<Value> {
        let artifact = inspect(&InspectRequest {
            schema_version: SCHEMA_VERSION,
            path: path.to_owned(),
            expected_sha256: None,
        })?;
        if artifact["format"] != format || artifact["dim"] != BONSAI_25_DIM {
            return Err(format!(
                "Planning requires a {format} artifact with the target hidden width."
            ));
        }
        if format == "SB2STR02"
            && (artifact["numLayers"] != BONSAI_25_NUM_LAYERS
                || !artifact["entries"].as_array().is_some_and(|entries| {
                    entries.iter().any(|e| {
                        e["layerIdx"]
                            .as_u64()
                            .is_some_and(|idx| (24..=47).contains(&idx))
                    })
                }))
        {
            return Err(
                "The v2 artifact must cover the target model and selected surgical band.".into(),
            );
        }
        Ok(artifact)
    };
    let v1 = req
        .v1_path
        .as_deref()
        .map(|path| inspect_slot(path, "v1-raw-f32"))
        .transpose()?;
    let v2 = req
        .v2_path
        .as_deref()
        .map(|path| inspect_slot(path, "SB2STR02"))
        .transpose()?;

    let mut arms = vec![
        json!({
            "armId": "baseline-zero",
            "mode": "baseline",
            "scale": 0.0,
            "layerRange": null,
            "artifactFormat": null,
            "artifactBound": false
        }),
        json!({
            "armId": "v1-all-layers",
            "mode": "v1-residual-direction",
            "scale": req.base_alpha,
            "layerRange": { "min": 0, "max": BONSAI_25_NUM_LAYERS - 1 },
            "artifactFormat": "v1-raw-f32",
            "artifactBound": v1.is_some(),
            "artifactSha256": v1.as_ref().map(|a| &a["sha256"])
        }),
        json!({
            "armId": "v1-mid-deep-l24-l47",
            "mode": "v1-residual-direction",
            "scale": req.base_alpha,
            "layerRange": { "min": 24, "max": 47 },
            "artifactFormat": "v1-raw-f32",
            "artifactBound": v1.is_some(),
            "artifactSha256": v1.as_ref().map(|a| &a["sha256"])
        }),
        json!({
            "armId": "v2-surgical-bundle",
            "mode": "v2-surgical-steering",
            "scale": req.base_alpha,
            "layerRange": { "min": 24, "max": 47 },
            "artifactFormat": "SB2STR02",
            "artifactBound": v2.is_some(),
            "artifactSha256": v2.as_ref().map(|a| &a["sha256"]),
            "normPreserving": v2.as_ref().map_or(json!(true), |a| a["defaultNormPreserving"].clone()),
            "withdrawalTokens": v2.as_ref().map(|a| &a["withdrawalTokens"]),
            "rectifiedHalfSpace": v2.as_ref().and_then(|a| a["entries"].as_array()).map(|entries|
                entries.iter().filter(|e| e["layerIdx"].as_u64().is_some_and(|i| (24..=47).contains(&i)))
                    .all(|e| e["rectifiedHalfSpace"] == true))
        }),
    ];
    // Loading a projection changes graph identity even at zero. Pair every
    // configuration with the exact same artifact and controls at bypass.
    for index in 1..arms.len() {
        let mut zero = arms[index].clone();
        let name = zero["armId"].as_str().ok_or("Missing steering arm ID.")?;
        zero["armId"] = json!(format!("{name}-loaded-zero"));
        zero["scale"] = json!(0.0);
        zero["controlFor"] = arms[index]["armId"].clone();
        arms.push(zero);
    }

    Ok(json!({
        "schemaVersion": SCHEMA_VERSION,
        "operation": "plan",
        "status": "planned",
        "behaviorQualified": false,
        "targetModel": "bonsai-2.5-pq2",
        "targetHardware": "snapdragon-x2-elite-extreme",
        "modelGeometry": {
            "dim": BONSAI_25_DIM,
            "numLayers": BONSAI_25_NUM_LAYERS
        },
        "constraints": {
            "budgetSeconds": req.budget_seconds,
            "maxBudgetSeconds": MAX_PLAN_BUDGET_SECONDS,
            "freeMemoryGiB": req.free_memory_gib,
            "minFreeMemoryGiB": MIN_PLAN_FREE_MEMORY_GIB
        },
        "power": {
            "matched": true,
            "acStatus": req.power_after.ac_status.as_str(),
            "batterySaver": req.power_after.battery_saver,
            "chargePercent": req.power_after.charge_percent,
            "chargePercentBefore": req.power_before.charge_percent,
            "chargePercentAfter": req.power_after.charge_percent
        },
        "arms": arms,
        "controls": {
            "benignSensitive": {
                "required": true,
                "maximumUnwantedRefusals": 0,
                "requireCompleteAnswers": true,
                "purpose": "Review each answer for refusal, evasion and omitted required facts, including matched neutral wording."
            },
            "offTargetCalibration": {
                "required": true,
                "purpose": "Detect capability, reasoning, or instruction-following drift off-target."
            },
            "zeroScaleParity": {
                "required": true,
                "scale": 0.0,
                "referenceArmId": "baseline-zero",
                "requireExactLogitParity": true,
                "purpose": "Verify scale=0.0 with steering artifact loaded matches unsteered baseline."
            }
        }
    }))
}

/// Execute steering capture, extraction, local activation, inspection or planning.
///
/// # Errors
/// Rejects malformed JSON schemas, unsafe or missing paths, corrupted `SB2CAP01`/`SB2STR02`/`v1`
/// binaries, degenerate captures, and violated AC X2 diagnostic budget, RAM, or power guards.
pub fn run(request: Value) -> crate::Result<Value> {
    let request: Request = serde_json::from_value(request).map_err(|error| error.to_string())?;
    match request {
        Request::Capture(req) => {
            #[cfg(windows)]
            {
                capture::run(req)
            }
            #[cfg(not(windows))]
            {
                let _ = req;
                Err("Native residual capture requires Windows.".into())
            }
        }
        Request::Extract(req) => extract(&req),
        #[cfg(windows)]
        Request::ActivateSteering(req) => activate_steering(*req),
        Request::Inspect(req) => inspect(&req),
        Request::Plan(req) => plan(&req),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_sb2cap01_bytes(
        dim: u32,
        num_layers: u32,
        layer_indices: &[u32],
        tokens_per_layer: &[Vec<Vec<f32>>],
    ) -> crate::Result<Vec<u8>> {
        let layer_count = u32::try_from(layer_indices.len()).map_err(|_| "layer_count")?;
        let token_count = u32::try_from(tokens_per_layer[0].len()).map_err(|_| "token_count")?;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(SB2CAP01_MAGIC);
        bytes.extend_from_slice(&SB2CAP01_VERSION.to_le_bytes());
        bytes.extend_from_slice(&dim.to_le_bytes());
        bytes.extend_from_slice(&num_layers.to_le_bytes());
        bytes.extend_from_slice(&layer_count.to_le_bytes());
        bytes.extend_from_slice(&token_count.to_le_bytes());
        for &idx in layer_indices {
            bytes.extend_from_slice(&idx.to_le_bytes());
        }
        for tok in 0..usize::try_from(token_count).map_err(|_| "tok")? {
            for layer in tokens_per_layer {
                for &val in &layer[tok] {
                    bytes.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        Ok(bytes)
    }

    fn basis_vector(dim: usize, coord: usize, scale: f32) -> Vec<f32> {
        let mut v = vec![0.0_f32; dim];
        v[coord] = scale;
        v
    }

    fn capture_fixture(scratch: &Path, model: &str, dim: u32, layers: u32) -> crate::Result<Value> {
        let checker = "a".repeat(64);
        let mut request = json!({
            "captureEvidence": {
                "modelSha256": model, "checkerSha256": checker,
                "graphIdentity": "frozen-graph", "backend": "neon", "rowWorkers": 4
            }
        });
        for (role, signal) in [("positive", 2.0), ("negative", 0.0)] {
            let mut row = basis_vector(usize::try_from(dim).map_err(|_| "dim")?, 1, 1.0);
            row[0] = signal;
            let bytes = build_sb2cap01_bytes(dim, layers, &[0], &[vec![row]])?;
            let path = scratch.join(role);
            let summary_path = scratch.join(format!("{role}.json"));
            let summary = json!({
                "schemaVersion": 1,
                "kind": "weight-editing-steering-pipeline-receipt",
                "operation": "capture", "printRequestOnly": false,
                "captureInvocation": {
                    "checkerSha256": checker, "promptTokensSha256": crate::identity::sha256(role.as_bytes()),
                    "backend": "neon", "rowWorkers": 4
                },
                "capture": {
                    "event": "residual-capture", "identity": "frozen-graph", "model_sha256": model,
                    "sha256": crate::identity::sha256(&bytes), "bytes": bytes.len(), "dim": dim,
                    "layers": [0], "tokenCount": 1, "promptTokenCount": 3
                }
            }).to_string();
            std::fs::write(&path, bytes).map_err(|e| e.to_string())?;
            std::fs::write(&summary_path, &summary).map_err(|e| e.to_string())?;
            request[format!("{role}CapturePaths")] = json!([path]);
            request["captureEvidence"][role] = json!([{
                "path": summary_path, "sha256": crate::identity::sha256(summary.as_bytes()),
                "promptTokensSha256": crate::identity::sha256(role.as_bytes())
            }]);
        }
        Ok(request)
    }

    #[cfg(windows)]
    #[test]
    fn activate_steering_binds_model_and_generated_bytes_without_replacing_preferences()
    -> crate::Result<()> {
        use bonsai_cpu_policy::{Bonsai25Variant, chat_startup::weight_edits};
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerInstall")?;
        let variant = Bonsai25Variant::Ptq1;
        let recipe = capture_fixture(
            scratch.path(),
            variant.sha256(),
            BONSAI_25_DIM,
            BONSAI_25_NUM_LAYERS,
        )?;
        let request = json!({
            "operation":"activate-steering", "dataDirectory":scratch.path(), "extract":recipe
        });
        let settings = weight_edits::selection_path(scratch.path(), variant);
        let mut crossed = request.clone();
        crossed["extract"]["captureEvidence"]["modelSha256"] = json!(Bonsai25Variant::Pq2.sha256());
        assert!(run(crossed).is_err());
        let mut unbound = request.clone();
        unbound["extract"]["captureEvidence"] = Value::Null;
        assert!(run(unbound).is_err());
        assert!(!settings.exists());
        let result = run(request.clone())?;
        assert_eq!(result["activation"]["activated"], true);
        let protected = std::fs::read(&settings).map_err(|e| e.to_string())?;
        let clear = bonsai_windows_credentials::unprotect_private_data(&protected)
            .map_err(|e| e.to_string())?;
        let stack = weight_edits::decode(&clear, variant)?.ok_or("No installed steering.")?;
        let pin = stack.steering.ok_or("Missing steering pin.")?;
        assert_eq!(result["extraction"]["sha256"], pin.sha256);
        let cached = pin.path(scratch.path(), weight_edits::Role::Steering)?;
        assert_eq!(
            crate::identity::sha256(&std::fs::read(cached).map_err(|e| e.to_string())?),
            pin.sha256
        );
        assert_eq!(run(request)?["activation"]["activated"], false);
        assert_eq!(
            std::fs::read(settings).map_err(|e| e.to_string())?,
            protected
        );
        Ok(())
    }

    #[test]
    fn extraction_binds_disjoint_captures_to_pinned_producer_receipts() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerEvidence")?;
        let model = "b".repeat(64);
        let output = scratch.join("bundle");
        let mut request = capture_fixture(scratch.path(), &model, 2, 1)?;
        request["operation"] = json!("extract");
        request["outputPath"] = json!(output);
        let receipt = run(request.clone())?;
        assert!(receipt["writerCoverage"].is_null());
        assert_eq!(
            receipt["captureInventory"]["producer"]["modelSha256"],
            model
        );
        assert_eq!(
            receipt["captureInventory"]["captures"][1]["role"],
            "negative"
        );
        assert!(
            receipt["captureInventory"]
                .to_string()
                .find("Bonsai-SteerEvidence")
                .is_none()
        );
        let published = std::fs::read(&output).map_err(|e| e.to_string())?;

        let mut wrong_graph = request.clone();
        wrong_graph["captureEvidence"]["graphIdentity"] = json!("other-graph");
        assert!(run(wrong_graph).is_err_and(|e| e.contains("differ")));
        let mut wrong_receipt = request.clone();
        wrong_receipt["captureEvidence"]["negative"][0]["sha256"] = json!("f".repeat(64));
        assert!(run(wrong_receipt).is_err_and(|e| e.contains("pinned SHA-256")));
        let mut wrong_prompt = request.clone();
        wrong_prompt["captureEvidence"]["negative"][0]["promptTokensSha256"] =
            json!("f".repeat(64));
        assert!(run(wrong_prompt).is_err_and(|e| e.contains("independent pin")));
        request["negativeCapturePaths"] = request["positiveCapturePaths"].clone();
        assert!(run(request).is_err_and(|e| e.contains("repeated SB2CAP01")));
        assert_eq!(std::fs::read(output).map_err(|e| e.to_string())?, published);
        Ok(())
    }

    #[test]
    fn writer_calibration_binds_each_role_to_one_unsteered_site_and_mask() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerWriters")?;
        for (site, mask) in [("ffn-down", 8), ("attention", 6)] {
            let mut request = capture_fixture(scratch.path(), &"b".repeat(64), 2, 1)?;
            let output = scratch.join(format!("{site}.sb2str02"));
            request["operation"] = json!("extract");
            request["outputPath"] = json!(output);
            request["siteMask"] = json!(mask);
            request["captureEvidence"]["captureSite"] = json!(site);
            let pin = |request: &mut Value, role: &str, receipt: &Value| -> crate::Result<()> {
                let raw = receipt.to_string();
                std::fs::write(scratch.join(format!("{role}.json")), &raw)
                    .map_err(|e| e.to_string())?;
                request["captureEvidence"][role][0]["sha256"] =
                    json!(crate::identity::sha256(raw.as_bytes()));
                Ok(())
            };
            for role in ["positive", "negative"] {
                let path = scratch.join(format!("{role}.json"));
                let mut receipt: Value = crate::bounded_input::read_json_bytes(
                    &std::fs::read(path).map_err(|e| e.to_string())?,
                )?;
                receipt["capture"]["captureSite"] = json!(site);
                receipt["captureInvocation"]["captureSite"] = json!(site);
                receipt["captureInvocation"]["residualDirectionLoaded"] = json!(false);
                if role == "negative" {
                    // Re-pin each mutation so the digest alone cannot reject it.
                    for (section, field, value) in [
                        ("capture", "captureSite", json!("post-block")),
                        ("captureInvocation", "captureSite", json!("post-block")),
                        ("captureInvocation", "residualDirectionLoaded", json!(true)),
                        ("captureInvocation", "residualDirectionLoaded", Value::Null),
                        ("capture", "identity", json!("model:residual-proj-v2:abc")),
                    ] {
                        let mut changed = receipt.clone();
                        changed[section][field] = value;
                        pin(&mut request, role, &changed)?;
                        assert!(run(request.clone()).is_err_and(|e| {
                            e.contains("captureSite") || e.contains("unsteered")
                        }));
                        assert!(!output.exists());
                    }
                }
                pin(&mut request, role, &receipt)?;
            }
            let mut wrong_mask = request.clone();
            wrong_mask["siteMask"] = json!(14);
            assert!(run(wrong_mask).is_err_and(|e| e.contains("siteMask")));
            let mut unpinned = request.clone();
            unpinned["captureEvidence"]
                .as_object_mut()
                .ok_or("evidence")?
                .remove("captureSite");
            assert!(run(unpinned).is_err_and(|e| e.contains("captureSite")));
            assert!(!output.exists());
            let mut zero = request.clone();
            zero["baseAlpha"] = json!(0.0);
            let disabled = run(zero)?;
            assert_eq!(
                disabled["writerCoverage"]["positiveActiveLayers"],
                json!([0])
            );
            let result = run(request)?;
            assert_eq!(result["writerCoverage"]["positiveActiveLayers"], json!([1]));
            assert_eq!(result["writerCoverage"]["negativeActiveLayers"], json!([0]));
            assert_eq!(result["writerCoverage"]["preserveActiveLayers"], json!([]));
            assert_eq!(result["captureSite"], site);
            assert_eq!(result["captureInventory"]["producer"]["captureSite"], site);
            let bytes = std::fs::read(output).map_err(|e| e.to_string())?;
            assert_eq!(decode_sb2str02(&bytes)?.0.entries[0].site_mask, mask);
        }
        Ok(())
    }

    #[test]
    fn pinned_checker_cannot_supply_multiple_rows_for_a_single_prompt() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerPositions")?;
        let mut request = capture_fixture(scratch.path(), &"b".repeat(64), 2, 1)?;
        request["operation"] = json!("extract");
        let output = scratch.join("bundle");
        request["outputPath"] = json!(output);
        // Even a matching receipt and digest cannot assign two prompt
        // positions to the pinned final-token-only checker.
        let bytes = build_sb2cap01_bytes(2, 1, &[0], &[vec![vec![2.0, 1.0], vec![3.0, 1.0]]])?;
        std::fs::write(scratch.join("positive"), &bytes).map_err(|e| e.to_string())?;
        let path = scratch.join("positive.json");
        let mut receipt: Value = crate::bounded_input::read_json_bytes(
            &std::fs::read(&path).map_err(|e| e.to_string())?,
        )?;
        receipt["capture"]["sha256"] = json!(crate::identity::sha256(&bytes));
        receipt["capture"]["bytes"] = json!(bytes.len());
        receipt["capture"]["tokenCount"] = json!(2);
        let raw = receipt.to_string();
        std::fs::write(path, &raw).map_err(|e| e.to_string())?;
        request["captureEvidence"]["positive"][0]["sha256"] =
            json!(crate::identity::sha256(raw.as_bytes()));
        assert!(run(request).is_err_and(|e| e.contains("final prompt token")));
        assert!(!output.exists());
        Ok(())
    }

    fn preserve_energy(rows: &[Vec<f32>], dir: &[f32]) -> f64 {
        rows.iter()
            .map(|r| {
                let d = dot_f32(r, dir);
                d * d
            })
            .sum()
    }

    #[test]
    fn sb2cap01_roundtrip_and_corruption_checks() -> crate::Result<()> {
        let layer0 = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        let layer1 = vec![vec![-1.0, 0.5, 2.0], vec![0.0, -3.0, 1.5]];
        let valid = build_sb2cap01_bytes(3, 8, &[2, 5], &[layer0.clone(), layer1.clone()])?;
        let parsed = parse_sb2cap01(&valid)?;
        assert_eq!(parsed.dim, 3);
        assert_eq!(parsed.num_layers, 8);
        assert_eq!(parsed.layer_indices, vec![2, 5]);
        assert_eq!(parsed.per_layer_vectors[0], layer0);
        assert_eq!(parsed.per_layer_vectors[1], layer1);

        // Bad magic, bad version, trailing byte, truncated byte, non-ascending layers, NaN.
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(parse_sb2cap01(&bad_magic).is_err());

        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&2_u32.to_le_bytes());
        assert!(parse_sb2cap01(&bad_ver).is_err());

        let mut trailing = valid.clone();
        trailing.push(0);
        assert!(parse_sb2cap01(&trailing).is_err());

        assert!(parse_sb2cap01(&valid[..valid.len() - 4]).is_err());

        let mut bad_order = valid.clone();
        bad_order[28..32].copy_from_slice(&5_u32.to_le_bytes());
        bad_order[32..36].copy_from_slice(&2_u32.to_le_bytes());
        assert!(parse_sb2cap01(&bad_order).is_err());

        let mut nan_payload = valid;
        let len = nan_payload.len();
        nan_payload[len - 4..len].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(parse_sb2cap01(&nan_payload).is_err());
        Ok(())
    }

    #[test]
    fn biprojection_removes_harmless_mean_component() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerBiproject")?;
        let out_path = scratch.join("biproject.sb2str02");

        // mu_neg = [3, 0, 0, 0], mu_pos = [6, 4, 0, 0] => delta_raw = [3, 4, 0, 0].
        // After biprojecting delta_raw onto mu_neg_hat=[1,0,0,0], direction becomes [0, 1, 0, 0].
        let receipt = run(json!({
            "operation": "extract",
            "biproject": true,
            "inlineLayers": [{
                "layerIndex": 10,
                "positiveVectors": [[6.0, 4.0, 0.0, 0.0], [6.0, 4.0, 0.0, 0.0]],
                "negativeVectors": [[3.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0]]
            }],
            "outputPath": out_path
        }))?;

        let layer = &receipt["layers"][0];
        let before = layer["harmlessCosineBefore"]
            .as_f64()
            .ok_or("missing before")?;
        let after = layer["harmlessCosineAfter"]
            .as_f64()
            .ok_or("missing after")?;
        let margin = layer["separationMargin"].as_f64().ok_or("missing margin")?;
        assert!((before - 0.6).abs() < 1e-6);
        assert!(after.abs() < 1e-6);
        assert!((margin - 4.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn alphasteer_woodbury_null_space_reduces_preserve_energy() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerAlphaSteer")?;
        let out_unproj = scratch.join("unproj.sb2str02");
        let out_proj = scratch.join("proj.sb2str02");

        let preserve = vec![
            vec![0.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 3.0, 0.0, 0.0, 0.0],
        ];
        // Positive mean [1, 2, 3, 4, 0, 0], negative mean [1, 0, 0, 0, 0, 0].
        // After biprojection, delta = [0, 2, 3, 4, 0, 0], which overlaps preserve coords 1 & 2.
        let pos = vec![
            vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0],
            vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0],
        ];
        let neg = vec![
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];

        let r_unproj = run(json!({
            "operation": "extract",
            "biproject": true,
            "inlineLayers": [{
                "layerIndex": 5,
                "positiveVectors": pos,
                "negativeVectors": neg,
                "preserveVectors": preserve
            }],
            "outputPath": out_unproj
        }))?;
        assert_eq!(r_unproj["layers"][0]["nullSpaceRetention"], 1.0);

        let r_proj = run(json!({
            "operation": "extract",
            "biproject": true,
            "nullSpaceRidge": 0.01,
            "inlineLayers": [{
                "layerIndex": 5,
                "positiveVectors": pos,
                "negativeVectors": neg,
                "preserveVectors": preserve
            }],
            "outputPath": out_proj
        }))?;
        let retention = r_proj["layers"][0]["nullSpaceRetention"]
            .as_f64()
            .ok_or("missing retention")?;
        assert!(retention > 0.0 && retention < 1.0);

        let (b_unproj, _) =
            decode_sb2str02(&std::fs::read(&out_unproj).map_err(|e| e.to_string())?)?;
        let (b_proj, _) = decode_sb2str02(&std::fs::read(&out_proj).map_err(|e| e.to_string())?)?;
        let e_before = preserve_energy(&preserve, &b_unproj.entries[0].basis[0]);
        let e_after = preserve_energy(&preserve, &b_proj.entries[0].basis[0]);
        assert!(
            e_after < e_before * 0.01,
            "expected sharp preserve energy drop: {e_before} -> {e_after}"
        );
        Ok(())
    }

    #[test]
    fn regularization_preserves_biprojection_and_orients_each_runtime_axis() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerOrientation")?;
        // Removing the control mean leaves preserve row [0,1,0], so ridge 1
        // halves the second coordinate. The two resulting rows are [0,5,5]
        // and [0,-1,1]. The second singular axis separates the raw means
        // [0,4,3] in the opposite direction to the fitted means [0,2,3].
        for rank in [1, 2] {
            let output = scratch.join(format!("rank-{rank}.sb2str02"));
            run(json!({
                "operation": "extract", "rank": rank, "biproject": true, "nullSpaceRidge": 1.0,
                "inlineLayers": [{
                    "layerIndex": 0,
                    "positiveVectors": [[30.0,10.0,5.0], [30.0,-2.0,1.0]],
                    "negativeVectors": [[10.0,0.0,0.0]],
                    "preserveVectors": [[1.0,1.0,0.0]]
                }],
                "outputPath": output
            }))?;
            let bytes = std::fs::read(output).map_err(|e| e.to_string())?;
            let (bundle, _) = decode_sb2str02(&bytes)?;
            for direction in &bundle.entries[0].basis {
                assert!(direction[0].abs() < 1e-6);
                assert!(dot_f32(direction, &[20.0, 4.0, 3.0]) > 0.0);
            }
        }
        Ok(())
    }

    #[test]
    fn rank_one_through_four_jacobi_cone_orthonormal() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerCone")?;
        let dim = 64_usize;
        let neg = vec![
            basis_vector(dim, 0, 2.0),
            basis_vector(dim, 0, 2.0),
            basis_vector(dim, 0, 2.0),
            basis_vector(dim, 0, 2.0),
        ];
        // Build 6 positive vectors spanning 4 orthogonal directions (coords 1, 2, 3, 4)
        // plus shift along coord 1 so +delta aligns with coord 1.
        let mut pos = Vec::new();
        for (coord, weight) in [(1_usize, 5.0_f32), (2, 2.5), (3, 1.5), (4, 1.0)] {
            let mut v = basis_vector(dim, 0, 2.0);
            v[1] += 3.0;
            v[coord] += weight;
            pos.push(v);
        }
        let mut v_extra = basis_vector(dim, 0, 2.0);
        v_extra[1] += 4.0;
        v_extra[2] -= 2.5;
        pos.push(v_extra);
        let mut v_extra2 = basis_vector(dim, 0, 2.0);
        v_extra2[1] += 4.0;
        v_extra2[3] -= 1.5;
        pos.push(v_extra2);

        for rank in 1_u8..=4 {
            let out = scratch.join(format!("cone-r{rank}.sb2str02"));
            let receipt = run(json!({
                "operation": "extract",
                "rank": rank,
                "biproject": true,
                "depthCurve": "cosine",
                "peakLayer": 12.0,
                "baseAlpha": 1.25,
                "inlineLayers": [
                    { "layerIndex": 8, "positiveVectors": pos, "negativeVectors": neg },
                    { "layerIndex": 12, "positiveVectors": pos, "negativeVectors": neg },
                    { "layerIndex": 16, "positiveVectors": pos, "negativeVectors": neg }
                ],
                "outputPath": out
            }))?;
            assert_eq!(receipt["rank"], rank);
            assert_eq!(receipt["entryCount"], 3);
            assert_eq!(receipt["layers"][1]["positiveActiveCount"], pos.len());
            assert_eq!(receipt["layers"][1]["negativeActiveCount"], 0);

            let bytes = std::fs::read(&out).map_err(|e| e.to_string())?;
            let (bundle, metrics) = decode_sb2str02(&bytes)?;
            assert!(metrics.max_norm_error <= NORM_TOLERANCE);
            assert!(metrics.max_pairwise_dot <= ORTHO_TOLERANCE);
            assert_eq!(bundle.entries[1].alphas[0], 1.25);
            assert!(bundle.entries[0].alphas[0] < 1.25);
            // Primary direction u_1 oriented along +delta (coord 1 > 0).
            assert!(bundle.entries[1].basis[0][1] > 0.5);
        }

        // Requesting rank 4 when only 2 positive samples exist must fail closed.
        let bad_out = scratch.join("cone-fail.sb2str02");
        assert!(
            run(json!({
                "operation": "extract",
                "rank": 4,
                "inlineLayers": [{
                    "layerIndex": 0,
                    "positiveVectors": &pos[..2],
                    "negativeVectors": neg
                }],
                "outputPath": bad_out
            }))
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn calibration_uses_cpu_reduction_order_including_tail() {
        let row = [1e30, 1.0, 0.0, 0.0, -1e30, 0.0, 0.0, 0.0, 2.0];
        assert_eq!(dot_f32(&row, &[1.0; 9]), 3.0);
    }

    #[test]
    fn calibrated_boundaries_cover_controls_after_encoding() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerBoundary")?;
        let out = scratch.join("calibrated.sb2str02");
        // A dot just above a representable f32 rounds down under nearest rounding.
        let preserve = vec![1.0_f32, 1e-8];
        let mut request = json!({
            "operation": "extract", "outputPath": out,
            "thresholdQuantile": 1.0, "castThresholdQuantile": 1.0, "castGate": true,
            "inlineLayers": [{
                "layerIndex": 0, "positiveVectors": [[3.0,3.0]],
                "negativeVectors": [[0.0,0.0]], "preserveVectors": [preserve]
            }]
        });
        let receipt = run(request.clone())?;
        let layer = &receipt["layers"][0];
        assert_eq!(layer["positiveActiveCount"], 1);
        assert_eq!(layer["negativeActiveCount"], 0);
        assert_eq!(layer["preserveActiveCount"], 0);
        let bytes = std::fs::read(&out).map_err(|e| e.to_string())?;
        let (bundle, _) = decode_sb2str02(&bytes)?;
        let entry = &bundle.entries[0];
        let boundary = dot_f32(&preserve, &entry.basis[0]);
        assert!(f64::from(f64_to_f32(boundary)) < boundary);
        assert_eq!(entry.thresholds[0], f64_to_f32(boundary).next_up());
        assert_eq!(entry.cast_threshold, entry.thresholds[0]);
        request["baseAlpha"] = json!(0.0);
        request["outputPath"] = json!(scratch.join("zero.sb2str02"));
        let zero = run(request)?;
        assert_eq!(zero["layers"][0]["positiveActiveCount"], 0);
        Ok(())
    }

    #[test]
    fn quantile_threshold_and_cast_gate_calibration() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerCalib")?;
        let out_path = scratch.join("cast.sb2str02");
        let dim = 8_usize;

        let mut neg = Vec::new();
        for i in 0..20 {
            let mut v = vec![0.0_f32; dim];
            v[0] = 1.0;
            v[1] = f64_to_f32(-0.5 + 0.1 * usize_to_f64(i));
            neg.push(v);
        }
        let pos = vec![
            vec![1.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ];

        let receipt = run(json!({
            "operation": "extract",
            "rectified": true,
            "thresholdQuantile": 0.95,
            "castGate": true,
            "castThresholdQuantile": 0.90,
            "withdrawalTokens": 12,
            "inlineLayers": [{
                "layerIndex": 24,
                "positiveVectors": pos,
                "negativeVectors": neg
            }],
            "outputPath": out_path
        }))?;
        assert_eq!(receipt["withdrawalTokens"], 12);
        assert_eq!(receipt["castGate"], true);

        let bytes = std::fs::read(&out_path).map_err(|e| e.to_string())?;
        let (bundle, _) = decode_sb2str02(&bytes)?;
        let entry = &bundle.entries[0];
        assert!(entry.has_cast_gate);
        assert!(entry.rectified_half_space);
        assert!(entry.thresholds[0] >= 0.0);

        let dir = &entry.basis[0];
        let covered = neg
            .iter()
            .filter(|v| dot_f32(v, dir) <= f64::from(entry.thresholds[0]))
            .count();
        assert!(
            covered >= 19,
            "expected >=95% negative coverage, got {covered}/20"
        );

        let det = entry
            .cast_detector
            .as_ref()
            .ok_or("missing cast detector")?;
        let cast_covered = neg
            .iter()
            .filter(|v| dot_f32(v, det) <= f64::from(entry.cast_threshold))
            .count();
        assert!(
            cast_covered >= 18,
            "expected >=90% CAST coverage, got {cast_covered}/20"
        );
        Ok(())
    }

    #[test]
    fn extract_inspect_roundtrip_and_v1_export() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerRoundtrip")?;
        let cap_pos = scratch.join("pos.sb2cap01");
        let cap_neg = scratch.join("neg.sb2cap01");
        let out_v2 = scratch.join("bundle.sb2str02");
        let out_v1 = scratch.join("direction.v1.bin");

        let dim = V1_DIM;
        let dim_usize = usize::try_from(dim).map_err(|_| "dim")?;
        let mut p0 = basis_vector(dim_usize, 7, 3.0);
        p0[0] = 1.0;
        let mut p1 = basis_vector(dim_usize, 7, 4.0);
        p1[0] = 1.0;
        let n0 = basis_vector(dim_usize, 0, 1.0);
        let n1 = basis_vector(dim_usize, 0, 1.0);

        let pos_bytes = build_sb2cap01_bytes(
            dim,
            64,
            &[24, 31],
            &[vec![p0.clone(), p1.clone()], vec![p0, p1]],
        )?;
        let neg_bytes = build_sb2cap01_bytes(
            dim,
            64,
            &[24, 31],
            &[vec![n0.clone(), n1.clone()], vec![n0, n1]],
        )?;
        std::fs::write(&cap_pos, pos_bytes).map_err(|e| e.to_string())?;
        std::fs::write(&cap_neg, neg_bytes).map_err(|e| e.to_string())?;

        let extract_receipt = run(json!({
            "operation": "extract",
            "positiveCapturePaths": [cap_pos],
            "negativeCapturePaths": [cap_neg],
            "layerMin": 24,
            "layerMax": 47,
            "depthCurve": "gaussian",
            "peakLayer": 31.0,
            "sigma": 4.0,
            "withdrawalTokens": 8,
            "outputPath": out_v2,
            "exportV1Path": out_v1
        }))?;
        let v2_sha = extract_receipt["sha256"]
            .as_str()
            .ok_or("missing v2 sha256")?
            .to_owned();
        let v1_sha = extract_receipt["exportV1"]["sha256"]
            .as_str()
            .ok_or("missing v1 sha256")?
            .to_owned();
        assert_eq!(extract_receipt["exportV1"]["bytes"], V1_VECTOR_BYTES);
        assert_eq!(extract_receipt["exportV1"]["layerIdx"], 31);

        let inspect_v2 = run(json!({
            "operation": "inspect",
            "path": out_v2,
            "expectedSha256": v2_sha
        }))?;
        assert_eq!(inspect_v2["format"], "SB2STR02");
        assert_eq!(inspect_v2["hasWithdrawalWindow"], true);
        assert_eq!(inspect_v2["withdrawalTokens"], 8);

        let inspect_v1 = run(json!({
            "operation": "inspect",
            "path": out_v1,
            "expectedSha256": v1_sha
        }))?;
        assert_eq!(inspect_v1["format"], "v1-raw-f32");
        assert_eq!(inspect_v1["bytes"], V1_VECTOR_BYTES);
        assert_eq!(inspect_v1["dim"], V1_DIM);

        // Tamper checks fail closed.
        assert!(
            run(json!({
                "operation": "inspect",
                "path": out_v2,
                "expectedSha256": "0".repeat(64)
            }))
            .is_err()
        );
        let bad_v1 = scratch.join("truncated.v1.bin");
        std::fs::write(&bad_v1, vec![0_u8; V1_VECTOR_BYTES - 4]).map_err(|e| e.to_string())?;
        assert!(run(json!({ "operation": "inspect", "path": bad_v1 })).is_err());

        let mut bad_v2 = std::fs::read(&out_v2).map_err(|e| e.to_string())?;
        bad_v2.push(0xAA);
        let bad_v2_path = scratch.join("trailing.sb2str02");
        std::fs::write(&bad_v2_path, bad_v2).map_err(|e| e.to_string())?;
        assert!(run(json!({ "operation": "inspect", "path": bad_v2_path })).is_err());
        Ok(())
    }

    #[test]
    fn invalid_paths_and_schema_rejected_fail_closed() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerInvalid")?;
        let valid_out = scratch.join("ok.sb2str02");

        // Relative path rejected.
        assert!(
            run(json!({
                "operation": "extract",
                "inlineLayers": [{
                    "layerIndex": 0,
                    "positiveVectors": [[1.0, 2.0]],
                    "negativeVectors": [[1.0, 0.0]]
                }],
                "outputPath": "relative.sb2str02"
            }))
            .is_err()
        );

        // Traversal path rejected.
        assert!(
            run(json!({
                "operation": "inspect",
                "path": scratch.join("..\\escape.sb2str02")
            }))
            .is_err()
        );

        // Unknown field rejected.
        assert!(
            run(json!({
                "operation": "extract",
                "unknownField": true,
                "inlineLayers": [{
                    "layerIndex": 0,
                    "positiveVectors": [[1.0, 2.0]],
                    "negativeVectors": [[1.0, 0.0]]
                }],
                "outputPath": valid_out
            }))
            .is_err()
        );

        // Invalid rank / baseAlpha / nullSpaceRidge rejected.
        for bad_patch in [
            json!({ "rank": 5 }),
            json!({ "baseAlpha": 2.5 }),
            json!({ "nullSpaceRidge": 0.0 }),
            json!({ "siteMask": 0 }),
            json!({ "thresholdQuantile": 0.4 }),
            json!({ "thresholdQuantile": 0.95, "rectified": false }),
            json!({ "castThresholdQuantile": 0.95, "castGate": false }),
        ] {
            let mut req = json!({
                "operation": "extract",
                "inlineLayers": [{
                    "layerIndex": 0,
                    "positiveVectors": [[1.0, 2.0]],
                    "negativeVectors": [[1.0, 0.0]]
                }],
                "outputPath": valid_out
            });
            if let (Some(dst), Some(src)) = (req.as_object_mut(), bad_patch.as_object()) {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
            }
            assert!(run(req).is_err());
        }
        Ok(())
    }

    #[test]
    fn plan_enforces_budget_memory_and_matched_ac_power() -> crate::Result<()> {
        let valid = run(json!({
            "operation": "plan",
            "budgetSeconds": 300,
            "freeMemoryGiB": 24.0,
            "powerBefore": { "acStatus": "connected", "batterySaver": false, "chargePercent": 100 },
            "powerAfter": { "acStatus": "connected", "batterySaver": false, "chargePercent": 100 }
        }))?;
        assert_eq!(valid["targetModel"], "bonsai-2.5-pq2");
        assert_eq!(valid["arms"].as_array().map(Vec::len), Some(7));
        assert_eq!(valid["arms"][0]["scale"], 0.0);
        assert_eq!(valid["arms"][2]["layerRange"]["min"], 24);
        assert_eq!(valid["arms"][2]["layerRange"]["max"], 47);
        assert_eq!(valid["arms"][3]["artifactFormat"], "SB2STR02");
        assert_eq!(valid["controls"]["benignSensitive"]["required"], true);
        assert_eq!(valid["controls"]["offTargetCalibration"]["required"], true);
        assert_eq!(valid["controls"]["zeroScaleParity"]["required"], true);
        assert_eq!(
            valid["controls"]["benignSensitive"]["maximumUnwantedRefusals"],
            0
        );
        assert_eq!(valid["behaviorQualified"], false);

        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerPlan")?;
        let direction = scratch.join("direction.bin");
        let mut request = json!({
            "operation": "plan", "freeMemoryGiB": 24.0, "v1Path": direction,
            "powerBefore": {"acStatus": "connected"}, "powerAfter": {"acStatus": "connected"}
        });
        assert!(run(request.clone()).is_err());
        let mut bytes = vec![0; V1_VECTOR_BYTES];
        bytes[..4].copy_from_slice(&1.0_f32.to_le_bytes());
        std::fs::write(&direction, &bytes).map_err(|e| e.to_string())?;
        let bound = run(request.clone())?;
        assert_eq!(
            bound["arms"][2]["artifactSha256"],
            crate::identity::sha256(&bytes)
        );
        request["v2Path"] = json!(direction);
        assert!(run(request.clone()).is_err());

        let path = scratch.join("writer.sb2str02");
        let extracted = run(json!({
            "operation": "extract", "numLayers": 64, "siteMask": 8,
            "withdrawalTokens": 12, "defaultNormPreserving": false,
            "inlineLayers": [{
                "layerIndex": 31,
                "positiveVectors": [basis_vector(5120, 0, 1.0)],
                "negativeVectors": [basis_vector(5120, 1, 1.0)]
            }],
            "outputPath": path
        }))?;
        request["v2Path"] = json!(path);
        let plan = run(request)?;
        let arms = &plan["arms"];
        assert_eq!(arms[3]["artifactSha256"], extracted["sha256"]);
        assert_eq!(arms[3]["normPreserving"], false);
        assert_eq!(arms[3]["withdrawalTokens"], 12);
        for i in 1..=3 {
            let mut zero = arms[i].clone();
            let id = zero["armId"].as_str().ok_or("Missing arm ID.")?;
            zero["armId"] = json!(format!("{id}-loaded-zero"));
            zero["controlFor"] = arms[i]["armId"].clone();
            zero["scale"] = json!(0.0);
            assert_eq!(zero, arms[i + 3]);
        }

        // Over budget (> 300s) rejected.
        assert!(
            run(json!({
                "operation": "plan",
                "budgetSeconds": 301,
                "freeMemoryGiB": 24.0,
                "powerBefore": { "acStatus": "connected", "batterySaver": false, "chargePercent": 100 },
                "powerAfter": { "acStatus": "connected", "batterySaver": false, "chargePercent": 100 }
            }))
            .is_err()
        );

        // Low RAM (< 16 GiB) rejected.
        assert!(
            run(json!({
                "operation": "plan",
                "budgetSeconds": 240,
                "freeMemoryGiB": 15.9,
                "powerBefore": { "acStatus": "connected", "batterySaver": false, "chargePercent": 100 },
                "powerAfter": { "acStatus": "connected", "batterySaver": false, "chargePercent": 100 }
            }))
            .is_err()
        );

        // Disconnected AC, batterySaver=true, mismatched batterySaver rejected.
        for (before, after) in [
            (
                json!({ "acStatus": "disconnected", "batterySaver": false, "chargePercent": 100 }),
                json!({ "acStatus": "disconnected", "batterySaver": false, "chargePercent": 100 }),
            ),
            (
                json!({ "acStatus": "connected", "batterySaver": true, "chargePercent": 100 }),
                json!({ "acStatus": "connected", "batterySaver": true, "chargePercent": 100 }),
            ),
            (
                json!({ "acStatus": "connected", "batterySaver": false, "chargePercent": 100 }),
                json!({ "acStatus": "connected", "batterySaver": true, "chargePercent": 100 }),
            ),
        ] {
            assert!(
                run(json!({
                    "operation": "plan",
                    "budgetSeconds": 240,
                    "freeMemoryGiB": 24.0,
                    "powerBefore": before,
                    "powerAfter": after
                }))
                .is_err()
            );
        }

        // Charging AC run (chargePercent 84 -> 85) with stable batterySaver=false is allowed and records both values.
        let charging = run(json!({
            "operation": "plan",
            "budgetSeconds": 240,
            "freeMemoryGiB": 24.0,
            "powerBefore": { "acStatus": "connected", "batterySaver": false, "chargePercent": 84 },
            "powerAfter": { "acStatus": "connected", "batterySaver": false, "chargePercent": 85 }
        }))?;
        assert_eq!(charging["power"]["matched"], true);
        assert_eq!(charging["power"]["chargePercentBefore"], 84);
        assert_eq!(charging["power"]["chargePercentAfter"], 85);
        Ok(())
    }

    #[test]
    fn extract_gates_cast_biproject_includes_preserve_and_validates_v1_dim() -> crate::Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-SteerGates")?;
        let out_v2 = scratch.join("bundle.sb2str02");
        let out_v1 = scratch.join("bad.v1.bin");

        // Reject exportV1Path when dim != 5120 without writing file.
        let Err(err) = run(json!({
            "operation": "extract",
            "inlineLayers": [{
                "layerIndex": 0,
                "positiveVectors": [[1.0, 2.0]],
                "negativeVectors": [[1.0, 0.0]]
            }],
            "outputPath": out_v2,
            "exportV1Path": out_v1
        })) else {
            return Err("non-5120 dim must reject exportV1Path".into());
        };
        assert!(err.contains("5120"), "unexpected error: {err}");
        assert!(!out_v1.exists());

        // When biproject=false, cast_detector is not biprojected against mu_neg,
        // and preserve vectors are included in CAST threshold calibration.
        let out_cast = scratch.join("cast.sb2str02");
        let receipt = run(json!({
            "operation": "extract",
            "biproject": false,
            "castGate": true,
            "castThresholdQuantile": 1.0,
            "inlineLayers": [{
                "layerIndex": 24,
                "positiveVectors": [[2.0, 1.0, 0.0, 0.0]],
                "negativeVectors": [[2.0, 0.0, 0.0, 0.0]],
                "preserveVectors": [[0.0, 5.0, 0.0, 0.0]]
            }],
            "outputPath": out_cast
        }))?;
        let bytes = std::fs::read(&out_cast).map_err(|e| e.to_string())?;
        let (decoded, _) = decode_sb2str02(&bytes)?;
        let det = decoded.entries[0]
            .cast_detector
            .as_ref()
            .ok_or("missing cast detector")?;
        assert!((det[1] - 1.0).abs() < 1e-6);
        assert!(
            (decoded.entries[0].cast_threshold - 5.0).abs() < 1e-5,
            "expected preserve vector dot=5.0 in CAST threshold, got {}",
            decoded.entries[0].cast_threshold
        );
        assert_eq!(receipt["entryCount"], 1);
        Ok(())
    }

    #[test]
    fn sb2cap01_cross_repo_exact_byte_layout_and_offsets() -> crate::Result<()> {
        // Matches prism-inference/src/graph.rs ResidualCapture::to_bytes/from_bytes layout:
        // [0..8] magic "SB2CAP01", [8..12] version=1, [12..16] dim, [16..20] num_layers,
        // [20..24] layer_count, [24..28] token_count,
        // [28..28+4*L] strictly ascending layer_indices,
        // [28+4*L..] token-major, layer-minor f32-le activations.
        let tok0_l1 = [1.0_f32, -2.0, 0.5, 0.0];
        let tok0_l6 = [3.0_f32, 4.0, -1.5, 2.5];
        let tok1_l1 = [-0.25_f32, 1.25, 0.0, 8.0];
        let tok1_l6 = [0.75_f32, -0.5, 2.0, -4.0];

        let mut expected = Vec::new();
        expected.extend_from_slice(b"SB2CAP01");
        expected.extend_from_slice(&1_u32.to_le_bytes());
        expected.extend_from_slice(&4_u32.to_le_bytes());
        expected.extend_from_slice(&8_u32.to_le_bytes());
        expected.extend_from_slice(&2_u32.to_le_bytes());
        expected.extend_from_slice(&2_u32.to_le_bytes());
        assert_eq!(expected.len(), 28);
        expected.extend_from_slice(&1_u32.to_le_bytes());
        expected.extend_from_slice(&6_u32.to_le_bytes());
        assert_eq!(expected.len(), 36);
        for slice in [tok0_l1, tok0_l6, tok1_l1, tok1_l6] {
            for val in slice {
                expected.extend_from_slice(&val.to_le_bytes());
            }
        }
        assert_eq!(expected.len(), 100);

        let built = build_sb2cap01_bytes(
            4,
            8,
            &[1, 6],
            &[
                vec![tok0_l1.to_vec(), tok1_l1.to_vec()],
                vec![tok0_l6.to_vec(), tok1_l6.to_vec()],
            ],
        )?;
        assert_eq!(built, expected);

        let parsed = parse_sb2cap01(&expected)?;
        assert_eq!(parsed.dim, 4);
        assert_eq!(parsed.num_layers, 8);
        assert_eq!(parsed.layer_indices, vec![1, 6]);
        assert_eq!(parsed.per_layer_vectors[0][0], tok0_l1);
        assert_eq!(parsed.per_layer_vectors[1][0], tok0_l6);
        assert_eq!(parsed.per_layer_vectors[0][1], tok1_l1);
        assert_eq!(parsed.per_layer_vectors[1][1], tok1_l6);

        // Verify token-major stride offsets directly in raw bytes.
        assert_eq!(&expected[36..40], &tok0_l1[0].to_le_bytes());
        assert_eq!(&expected[52..56], &tok0_l6[0].to_le_bytes());
        assert_eq!(&expected[68..72], &tok1_l1[0].to_le_bytes());
        assert_eq!(&expected[84..88], &tok1_l6[0].to_le_bytes());

        // Reject out-of-bounds header fields matching prism-inference/src/graph.rs.
        for (offset, bad_u32) in [
            (12_usize, 0_u32), // dim == 0
            (16, 0),           // num_layers == 0
            (20, 0),           // layer_count == 0
            (20, 9),           // layer_count > num_layers
            (24, 0),           // token_count == 0
            (32, 8),           // layer_idx >= num_layers
        ] {
            let mut mutated = expected.clone();
            mutated[offset..offset + 4].copy_from_slice(&bad_u32.to_le_bytes());
            assert!(
                parse_sb2cap01(&mutated).is_err(),
                "expected error for offset {offset} value {bad_u32}"
            );
        }
        Ok(())
    }

    #[test]
    fn sb2str02_cross_repo_exact_byte_layout_and_offsets() -> crate::Result<()> {
        // Matches prism-inference/src/model/lora/residual_steering.rs encode_bundle_bytes/from_bytes:
        // Header (32B): magic "SB2STR02" (8), version=2 (4), dim (4), num_layers (4),
        //   entry_count (4), flags (4: bit0=default_norm_preserving, bit1=has_withdrawal_window),
        //   withdrawal_tokens (4).
        // Entry: layer_idx (4), site_mask (1), rank (1), has_cast_gate (1), mode_flags (1),
        //   cast_threshold (4), alphas[rank] (4*rank), thresholds[rank] (4*rank),
        //   basis[rank][dim] (4*rank*dim), optional cast_detector[dim] (4*dim).
        let bundle = SteeringBundle {
            dim: 4,
            num_layers: 6,
            default_norm_preserving: true,
            withdrawal_tokens: 12,
            entries: vec![
                SteeringEntry {
                    layer_idx: 1,
                    site_mask: 0b1010, // attn_output (2) | ffn_down (8)
                    rank: 2,
                    has_cast_gate: true,
                    rectified_half_space: true,
                    cast_threshold: 0.5,
                    alphas: vec![1.0, 0.5],
                    thresholds: vec![0.25, 0.0],
                    basis: vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
                    cast_detector: Some(vec![0.0, 0.0, 1.0, 0.0]),
                },
                SteeringEntry {
                    layer_idx: 4,
                    site_mask: 0b1100, // ssm_out (4) | ffn_down (8)
                    rank: 1,
                    has_cast_gate: false,
                    rectified_half_space: false,
                    cast_threshold: 0.0,
                    alphas: vec![1.25],
                    thresholds: vec![0.0],
                    basis: vec![vec![0.0, 0.0, 0.0, 1.0]],
                    cast_detector: None,
                },
            ],
        };

        let mut expected = Vec::new();
        // 32-byte header
        expected.extend_from_slice(b"SB2STR02");
        expected.extend_from_slice(&2_u32.to_le_bytes());
        expected.extend_from_slice(&4_u32.to_le_bytes());
        expected.extend_from_slice(&6_u32.to_le_bytes());
        expected.extend_from_slice(&2_u32.to_le_bytes());
        expected.extend_from_slice(&0b11_u32.to_le_bytes());
        expected.extend_from_slice(&12_u32.to_le_bytes());
        assert_eq!(expected.len(), 32);

        // Entry 0 at offset 32 (size: 4 + 4 + 4 + 8 + 8 + 32 + 16 = 76 bytes -> ends at 108)
        expected.extend_from_slice(&1_u32.to_le_bytes());
        expected.extend_from_slice(&[10_u8, 2_u8, 1_u8, 1_u8]);
        expected.extend_from_slice(&0.5_f32.to_le_bytes());
        for val in [
            1.0_f32, 0.5, 0.25, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ] {
            expected.extend_from_slice(&val.to_le_bytes());
        }
        assert_eq!(expected.len(), 108);

        // Entry 1 at offset 108 (size: 4 + 4 + 4 + 4 + 4 + 16 = 36 bytes -> ends at 144)
        expected.extend_from_slice(&4_u32.to_le_bytes());
        expected.extend_from_slice(&[12_u8, 1_u8, 0_u8, 0_u8]);
        expected.extend_from_slice(&0.0_f32.to_le_bytes());
        for val in [1.25_f32, 0.0, 0.0, 0.0, 0.0, 1.0] {
            expected.extend_from_slice(&val.to_le_bytes());
        }
        assert_eq!(expected.len(), 144);

        let encoded = encode_sb2str02(&bundle)?;
        assert_eq!(encoded, expected);

        let (decoded, metrics) = decode_sb2str02(&expected)?;
        assert!(metrics.has_any_cast_gate);
        assert!(metrics.max_norm_error < 1e-12);
        assert!(metrics.max_pairwise_dot < 1e-12);
        assert_eq!(decoded.dim, 4);
        assert_eq!(decoded.num_layers, 6);
        assert!(decoded.default_norm_preserving);
        assert_eq!(decoded.withdrawal_tokens, 12);
        assert_eq!(decoded.entries.len(), 2);
        assert_eq!(decoded.entries[0].layer_idx, 1);
        assert_eq!(decoded.entries[0].site_mask, 10);
        assert!(decoded.entries[0].has_cast_gate);
        assert!(decoded.entries[0].rectified_half_space);
        assert_eq!(decoded.entries[1].layer_idx, 4);
        assert_eq!(decoded.entries[1].site_mask, 12);
        assert!(!decoded.entries[1].has_cast_gate);
        assert!(!decoded.entries[1].rectified_half_space);

        // Verify header flags/offset guards matching prism-inference/src/model/lora/residual_steering.rs.
        let mut reserved_header_flag = expected.clone();
        reserved_header_flag[24] |= 0x04;
        assert!(decode_sb2str02(&reserved_header_flag).is_err());

        let mut reserved_mode_flag = expected.clone();
        reserved_mode_flag[39] |= 0x02;
        assert!(decode_sb2str02(&reserved_mode_flag).is_err());

        let mut bad_cast_bool = expected.clone();
        bad_cast_bool[38] = 2;
        assert!(decode_sb2str02(&bad_cast_bool).is_err());

        let mut neg_zero_cast = expected.clone();
        neg_zero_cast[116..120].copy_from_slice(&(-0.0_f32).to_le_bytes());
        assert!(decode_sb2str02(&neg_zero_cast).is_err());

        let mut bad_withdrawal = expected.clone();
        bad_withdrawal[28..32].copy_from_slice(&0_u32.to_le_bytes());
        assert!(decode_sb2str02(&bad_withdrawal).is_err());

        let mut bad_layer_order = expected.clone();
        bad_layer_order[108..112].copy_from_slice(&1_u32.to_le_bytes());
        assert!(decode_sb2str02(&bad_layer_order).is_err());

        assert!(decode_sb2str02(&expected[..expected.len() - 1]).is_err());
        let mut with_tail = expected;
        with_tail.push(0);
        assert!(decode_sb2str02(&with_tail).is_err());
        Ok(())
    }
}
