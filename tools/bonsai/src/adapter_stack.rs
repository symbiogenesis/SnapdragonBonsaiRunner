//! Pure-Rust multi-rank `LoRA` adapter stack auditing, orthogonalization, and calibrated
//! stack planning (`bonsai-tools adapter-stack`).
#![forbid(unsafe_code)]

#[cfg(windows)]
mod installed;
#[cfg(windows)]
pub(crate) use installed::{activate_primary, activate_recovery, activate_steering};

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::{Path, PathBuf};

use bonsai_cpu_policy::DAISYROSE_SCRATCH_HEADROOM_BYTES;
use bonsai_gguf::{IndexPolicy, IndexValue, MetadataValue, ParsedIndex};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::Result;
use crate::lora_diff_audit::gguf_adapter::{
    ExportDtype, ExportTensorPair, encode_f16_le, sort_pairs_canonically, swift_base_dims_map,
    write_lora_gguf,
};
use crate::lora_diff_audit::safetensors::{FloatDtype, decode_scalar_f32};
use crate::lora_diff_audit::transform::check_factor_value;

const SCHEMA_VERSION: u32 = 1;
const MAX_AUDIT_ADAPTERS: usize = 4;
const MAX_EXTRA_ADAPTERS: usize = bonsai_cpu_policy::chat_startup::MAX_EXTRA_LORAS;
const MAX_ADAPTER_FILE_BYTES: u64 = 1_073_741_824;
const MAX_LORA_RANK: usize = 64;
const SPARSE_A_MAX_IN_FEATURES: usize = 65_536;
const SPARSE_A_ENTRY_BYTES: u64 = 6; // u16 index (2) + f32 value (4)
const HIGH_INTERFERENCE_THRESHOLD: f64 = 0.25;
const ORTHOGONALIZE_EXACT_TOL: f64 = 1e-12;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "kebab-case", deny_unknown_fields)]
enum Request {
    Audit(AuditRequest),
    Orthogonalize(OrthogonalizeRequest),
    Plan(PlanRequest),
    #[cfg(windows)]
    Activate(PlanRequest),
    #[cfg(windows)]
    Deactivate(installed::DeactivateRequest),
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AuditRequest {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    adapters: Vec<PathBuf>,
    #[serde(default)]
    json: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct OrthogonalizeRequest {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    primary_path: PathBuf,
    secondary_path: PathBuf,
    output_path: PathBuf,
    #[serde(default = "default_strength")]
    strength: f64,
    #[serde(default)]
    json: bool,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PlanRequest {
    #[serde(default = "default_schema_version")]
    schema_version: u32,
    data_directory: PathBuf,
    #[serde(default)]
    bonsai25_variant: Option<bonsai_cpu_policy::Bonsai25Variant>,
    #[serde(default)]
    primary_path: Option<PathBuf>,
    /// Exact F32 scale used by the calibrated primary adapter, not a slider
    /// default or a human-readable rounded value.
    #[serde(default)]
    primary_scale_bits: Option<String>,
    #[serde(default)]
    extra_paths: Vec<PathBuf>,
    #[serde(default)]
    compacted_ffn_path: Option<PathBuf>,
    #[serde(default)]
    ffn_compensation_path: Option<PathBuf>,
    #[serde(default)]
    steering_path: Option<PathBuf>,
    #[serde(default)]
    json: bool,
}

const fn default_schema_version() -> u32 {
    SCHEMA_VERSION
}

const fn default_strength() -> f64 {
    1.0
}

fn u64_to_f64(value: u64) -> f64 {
    let bytes = value.to_le_bytes();
    let lo = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let hi = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

fn bytes_to_mib(bytes: u64) -> f64 {
    u64_to_f64(bytes) / (1024.0 * 1024.0)
}

fn validate_existing_external_path(path: &Path, label: &str) -> Result<()> {
    if !path.is_absolute() {
        return Err(format!("{label} must be expanded and absolute."));
    }
    bonsai_artifacts::validate_external_path(path).map_err(|err| err.to_string())
}

fn lora_gguf_index_policy() -> IndexPolicy<'static> {
    const ALLOWED_TYPES: &[u32] = &[0, 1]; // GGML_TYPE_F32, GGML_TYPE_F16
    IndexPolicy {
        allow_v2: false,
        allow_zero_tensors: false,
        allow_zero_metadata: false,
        max_file_bytes: MAX_ADAPTER_FILE_BYTES,
        max_tensors: 4_096,
        max_metadata: 4_096,
        metadata_budget: 16 * 1024 * 1024,
        max_key_bytes: 4_096,
        max_string_bytes: 16_384,
        max_array_string_bytes: 16_384,
        max_retained_string_array_bytes: Some(1024 * 1024),
        max_array_items: 65_536,
        max_alignment: 4_096,
        allow_positive_i32_alignment: false,
        reject_nonfinite_floats: true,
        reject_interior_nul_keys: true,
        reject_interior_nul_strings: true,
        kv_overhead_bytes: 0,
        string_overhead_bytes: 0,
        tensor_overhead_bytes: 0,
        charge_string_array_slots: false,
        charge_skipped_scalar_arrays: false,
        prism_dialect: false,
        allowed_tensor_types: Some(ALLOWED_TYPES),
        retain_string_array: |_| false,
        retain_scalar_array: |_, _| false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetCategory {
    NpuFriendlyLinear,
    FfnGatingLinear,
    GroupedSsmOut,
    VocabOrOutput,
    NonLinear,
}

fn classify_target_family(base_name: &str) -> Result<(Option<u32>, &'static str, TargetCategory)> {
    match base_name {
        "token_embd.weight" => return Ok((None, "token_embd", TargetCategory::VocabOrOutput)),
        "output.weight" => return Ok((None, "output", TargetCategory::VocabOrOutput)),
        "output_norm.weight" => return Ok((None, "norm", TargetCategory::NonLinear)),
        _ => {}
    }
    let rest = base_name
        .strip_prefix("blk.")
        .ok_or_else(|| format!("Unsupported LoRA adapter target '{base_name}'."))?;
    let (layer_text, suffix) = rest
        .split_once('.')
        .ok_or_else(|| format!("Malformed LoRA adapter target '{base_name}'."))?;
    let layer = layer_text
        .parse::<u32>()
        .map_err(|_| format!("Invalid layer index in LoRA target '{base_name}'."))?;
    if layer >= 64 {
        return Err(format!(
            "LoRA target layer {layer} exceeds 63 on '{base_name}'."
        ));
    }
    let (family, category) = match suffix {
        "ffn_down.weight" => ("ffn_down", TargetCategory::NpuFriendlyLinear),
        "attn_output.weight" => ("attn_output", TargetCategory::NpuFriendlyLinear),
        "attn_q.weight" => ("attn_q", TargetCategory::NpuFriendlyLinear),
        "attn_k.weight" => ("attn_k", TargetCategory::NpuFriendlyLinear),
        "attn_v.weight" => ("attn_v", TargetCategory::NpuFriendlyLinear),
        "attn_qkv.weight" => ("attn_qkv", TargetCategory::NpuFriendlyLinear),
        "attn_gate.weight" => ("attn_gate", TargetCategory::NpuFriendlyLinear),
        "ssm_alpha.weight" => ("ssm_alpha", TargetCategory::NpuFriendlyLinear),
        "ssm_beta.weight" => ("ssm_beta", TargetCategory::NpuFriendlyLinear),
        "ffn_gate.weight" => ("ffn_gate", TargetCategory::FfnGatingLinear),
        "ffn_up.weight" => ("ffn_up", TargetCategory::FfnGatingLinear),
        "ssm_out.weight" => ("ssm_out", TargetCategory::GroupedSsmOut),
        "attn_norm.weight"
        | "post_attention_norm.weight"
        | "attn_q_norm.weight"
        | "attn_k_norm.weight"
        | "ssm_norm.weight"
        | "ssm_conv1d.weight"
        | "ssm_a.weight"
        | "ssm_dt.bias" => ("non_linear", TargetCategory::NonLinear),
        _ => {
            return Err(format!(
                "Unsupported LoRA target suffix '{suffix}' on '{base_name}'."
            ));
        }
    };
    Ok((Some(layer), family, category))
}

#[derive(Clone)]
struct ParsedAdapterTarget {
    base_name: String,
    layer: Option<u32>,
    family: &'static str,
    category: TargetCategory,
    in_features: usize,
    out_features: usize,
    rank: usize,
    dtype: ExportDtype,
    a_dense_bytes: u64,
    b_dense_bytes: u64,
    sparse_a_eligible: bool,
    sparse_a_nnz: usize,
    sparse_a_bytes: u64,
    uses_sparse_a: bool,
    effective_a_bytes: u64,
    sparse_a_savings_bytes: u64,
    swift_dims_match: Option<bool>,
    lora_a_f32: Vec<f32>,
    lora_b_f32: Vec<f32>,
}

struct ParsedAdapter {
    path: PathBuf,
    file_bytes: u64,
    sha256: String,
    alpha: f32,
    uniform_dtype: Option<ExportDtype>,
    provenance_meta: BTreeMap<String, String>,
    targets: Vec<ParsedAdapterTarget>,
}

fn meta_string<'a>(index: &'a ParsedIndex, key: &str) -> Option<&'a str> {
    match index.metadata.get(key) {
        Some(IndexValue::Metadata(MetadataValue::String(text))) => Some(text.as_str()),
        _ => None,
    }
}

fn meta_f32(index: &ParsedIndex, key: &str) -> Result<Option<f32>> {
    match index.metadata.get(key) {
        None => Ok(None),
        Some(IndexValue::Metadata(MetadataValue::F32(value))) => Ok(Some(*value)),
        Some(_) => Err(format!(
            "GGUF metadata '{key}' must be an F32 scalar value."
        )),
    }
}

fn decode_gguf_tensor_f32(
    file: &mut File,
    offset: u64,
    byte_len: u64,
    elements: u64,
    type_id: u32,
) -> Result<(ExportDtype, Vec<f32>)> {
    let (export_dtype, float_dtype) = match type_id {
        0 => (ExportDtype::F32, FloatDtype::F32),
        1 => (ExportDtype::F16, FloatDtype::F16),
        other => {
            return Err(format!(
                "Unsupported LoRA tensor GGML type {other}; expected F16 or F32."
            ));
        }
    };
    let elem_count =
        usize::try_from(elements).map_err(|_| "Tensor element count exceeds usize.")?;
    let expected_bytes = u64::try_from(elem_count)
        .map_err(|_| "Tensor element count overflow.")?
        .checked_mul(
            u64::try_from(float_dtype.byte_width()).map_err(|_| "Width conversion error.")?,
        )
        .ok_or("Tensor byte length overflow.")?;
    if expected_bytes != byte_len {
        return Err("GGUF tensor byte extent mismatches element count.".into());
    }
    let byte_usize = usize::try_from(byte_len).map_err(|_| "Tensor byte length exceeds usize.")?;
    let mut raw = Vec::new();
    raw.try_reserve_exact(byte_usize)
        .map_err(|err| format!("Cannot allocate GGUF tensor buffer: {err}"))?;
    raw.resize(byte_usize, 0);
    file.seek(SeekFrom::Start(offset))
        .map_err(|err| err.to_string())?;
    file.read_exact(&mut raw).map_err(|err| err.to_string())?;

    let width = float_dtype.byte_width();
    let mut values = Vec::new();
    values
        .try_reserve_exact(elem_count)
        .map_err(|err| format!("Cannot allocate decoded F32 LoRA buffer: {err}"))?;
    for chunk in raw.chunks_exact(width) {
        crate::startup_cancel::checkpoint()?;
        values.push(decode_scalar_f32(float_dtype, chunk)?);
    }
    Ok((export_dtype, values))
}

fn parse_lora_adapter_gguf(path: &Path, label: &str) -> Result<ParsedAdapter> {
    validate_existing_external_path(path, label)?;
    let mut file = bonsai_artifacts::open_locked_file(path).map_err(|err| err.to_string())?;
    let file_bytes = file.metadata().map_err(|err| err.to_string())?.len();
    if file_bytes == 0 || file_bytes > MAX_ADAPTER_FILE_BYTES {
        return Err(format!(
            "{label} length {file_bytes} outside 1..={MAX_ADAPTER_FILE_BYTES} bytes."
        ));
    }
    let (_, sha256) = crate::identity::hash_reader_checked(
        &mut file,
        Some(file_bytes),
        None,
        &mut crate::startup_cancel::checkpoint,
    )?;
    file.seek(SeekFrom::Start(0))
        .map_err(|err| err.to_string())?;

    let policy = lora_gguf_index_policy();
    let index = bonsai_gguf::read_index(&mut file, file_bytes, &policy)
        .map_err(|err| format!("Invalid GGUF adapter for {label}: {err}"))?;

    if meta_string(&index, "general.type") != Some("adapter")
        || meta_string(&index, "adapter.type") != Some("lora")
    {
        return Err(format!(
            "{label} metadata must declare general.type=adapter and adapter.type=lora."
        ));
    }
    if let Some(arch) = meta_string(&index, "general.architecture")
        && arch != "qwen35"
    {
        return Err(format!(
            "{label} declares unsupported architecture '{arch}'; expected 'qwen35'."
        ));
    }

    let alpha_dot = meta_f32(&index, "adapter.lora.alpha")?;
    let alpha_under = meta_f32(&index, "adapter.lora_alpha")?;
    let alpha = match (alpha_dot, alpha_under) {
        (Some(a), Some(b)) => {
            if !a.is_finite() || a <= 0.0 || a.to_bits() != b.to_bits() {
                return Err(format!(
                    "{label} has conflicting or invalid adapter.lora.alpha and adapter.lora_alpha."
                ));
            }
            a
        }
        (Some(a), None) | (None, Some(a)) => {
            if !a.is_finite() || a <= 0.0 {
                return Err(format!("{label} alpha must be finite and positive."));
            }
            a
        }
        (None, None) => return Err(format!("{label} GGUF is missing LoRA alpha metadata.")),
    };

    let mut provenance_meta = BTreeMap::new();
    for (key, value) in &index.metadata {
        if key.starts_with("bonsai.")
            && let IndexValue::Metadata(MetadataValue::String(text)) = value
        {
            provenance_meta.insert(key.clone(), text.clone());
        }
    }

    let mut pairs_by_base: BTreeMap<String, (Option<&str>, Option<&str>)> = BTreeMap::new();
    for tensor_name in index.tensors.keys() {
        let Some((base, factor @ ("lora_a" | "lora_b"))) = tensor_name.rsplit_once('.') else {
            return Err(format!(
                "Unsupported tensor suffix '{tensor_name}' in {label}; expected .lora_a or .lora_b."
            ));
        };
        let entry = pairs_by_base.entry(base.to_owned()).or_default();
        if factor == "lora_a" {
            entry.0 = Some(tensor_name.as_str());
        } else {
            entry.1 = Some(tensor_name.as_str());
        }
    }
    if pairs_by_base.is_empty() {
        return Err(format!("{label} contains no LoRA tensor pairs."));
    }

    let swift_dims = swift_base_dims_map();
    let mut uniform_dtype: Option<ExportDtype> = None;
    let mut mixed_dtype = false;
    let mut targets = Vec::with_capacity(pairs_by_base.len());

    for (base_name, (maybe_a, maybe_b)) in pairs_by_base {
        let (Some(a_name), Some(b_name)) = (maybe_a, maybe_b) else {
            return Err(format!(
                "Incomplete LoRA A/B pair for '{base_name}' in {label}."
            ));
        };
        let a_desc = index
            .tensors
            .get(a_name)
            .ok_or_else(|| format!("Missing tensor descriptor '{a_name}'."))?;
        let b_desc = index
            .tensors
            .get(b_name)
            .ok_or_else(|| format!("Missing tensor descriptor '{b_name}'."))?;
        if a_desc.dimensions.len() != 2 || b_desc.dimensions.len() != 2 {
            return Err(format!(
                "LoRA tensors for '{base_name}' must be 2D in {label}."
            ));
        }
        if a_desc.type_id != b_desc.type_id {
            return Err(format!(
                "Mismatched A/B factor dtypes on '{base_name}' in {label}."
            ));
        }

        let (layer, family, category) = classify_target_family(&base_name)?;
        let (in_features, out_features, rank) = if base_name == "token_embd.weight" {
            let r_a =
                usize::try_from(a_desc.dimensions[0]).map_err(|_| "Dimension exceeds usize.")?;
            let r_b =
                usize::try_from(b_desc.dimensions[0]).map_err(|_| "Dimension exceeds usize.")?;
            let out_dim =
                usize::try_from(a_desc.dimensions[1]).map_err(|_| "Dimension exceeds usize.")?;
            let in_dim =
                usize::try_from(b_desc.dimensions[1]).map_err(|_| "Dimension exceeds usize.")?;
            if r_a != r_b {
                return Err(format!(
                    "Rank mismatch on '{base_name}' in {label}: A={:?}, B={:?}.",
                    a_desc.dimensions, b_desc.dimensions
                ));
            }
            (in_dim, out_dim, r_a)
        } else {
            let in_dim =
                usize::try_from(a_desc.dimensions[0]).map_err(|_| "Dimension exceeds usize.")?;
            let r_a =
                usize::try_from(a_desc.dimensions[1]).map_err(|_| "Dimension exceeds usize.")?;
            let r_b =
                usize::try_from(b_desc.dimensions[0]).map_err(|_| "Dimension exceeds usize.")?;
            let out_dim =
                usize::try_from(b_desc.dimensions[1]).map_err(|_| "Dimension exceeds usize.")?;
            if r_a != r_b {
                return Err(format!(
                    "Rank mismatch on '{base_name}' in {label}: A={:?}, B={:?}.",
                    a_desc.dimensions, b_desc.dimensions
                ));
            }
            (in_dim, out_dim, r_a)
        };
        if !(1..=MAX_LORA_RANK).contains(&rank) || in_features == 0 || out_features == 0 {
            return Err(format!(
                "Invalid LoRA dimensions or rank ({rank}) on '{base_name}' in {label}."
            ));
        }

        let (pair_dtype, lora_a_f32) = decode_gguf_tensor_f32(
            &mut file,
            a_desc.offset,
            a_desc.bytes,
            a_desc.elements,
            a_desc.type_id,
        )?;
        let (_, lora_b_f32) = decode_gguf_tensor_f32(
            &mut file,
            b_desc.offset,
            b_desc.bytes,
            b_desc.elements,
            b_desc.type_id,
        )?;

        match uniform_dtype {
            None => uniform_dtype = Some(pair_dtype),
            Some(prev) if prev == pair_dtype => {}
            Some(_) => mixed_dtype = true,
        }

        let width_u64 =
            u64::try_from(pair_dtype.byte_width()).map_err(|_| "Byte width conversion failed.")?;
        let a_dense_bytes = u64::try_from(lora_a_f32.len())
            .map_err(|_| "A count overflow.")?
            .checked_mul(width_u64)
            .ok_or("Dense A byte count overflow.")?;
        let b_dense_bytes = u64::try_from(lora_b_f32.len())
            .map_err(|_| "B count overflow.")?
            .checked_mul(width_u64)
            .ok_or("Dense B byte count overflow.")?;

        let sparse_dim = if base_name == "token_embd.weight" {
            out_features
        } else {
            in_features
        };
        let sparse_a_eligible = sparse_dim <= SPARSE_A_MAX_IN_FEATURES;
        let sparse_a_nnz = lora_a_f32.iter().filter(|&&v| v != 0.0_f32).count();
        let sparse_a_bytes = u64::try_from(sparse_a_nnz)
            .map_err(|_| "SparseA nnz overflow.")?
            .checked_mul(SPARSE_A_ENTRY_BYTES)
            .ok_or("SparseA byte count overflow.")?;
        let uses_sparse_a = sparse_a_eligible && sparse_a_bytes < a_dense_bytes;
        let effective_a_bytes = if uses_sparse_a {
            sparse_a_bytes
        } else {
            a_dense_bytes
        };
        let sparse_a_savings_bytes = a_dense_bytes.saturating_sub(effective_a_bytes);
        let swift_dims_match = swift_dims
            .get(&base_name)
            .map(|&(exp_in, exp_out, _)| exp_in == in_features && exp_out == out_features);

        targets.push(ParsedAdapterTarget {
            base_name,
            layer,
            family,
            category,
            in_features,
            out_features,
            rank,
            dtype: pair_dtype,
            a_dense_bytes,
            b_dense_bytes,
            sparse_a_eligible,
            sparse_a_nnz,
            sparse_a_bytes,
            uses_sparse_a,
            effective_a_bytes,
            sparse_a_savings_bytes,
            swift_dims_match,
            lora_a_f32,
            lora_b_f32,
        });
    }

    if mixed_dtype {
        uniform_dtype = None;
    }

    Ok(ParsedAdapter {
        path: path.to_path_buf(),
        file_bytes,
        sha256,
        alpha,
        uniform_dtype,
        provenance_meta,
        targets,
    })
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct EnvelopeReport {
    npu_friendly: bool,
    any_linear: bool,
    envelope: &'static str,
    has_ffn_gate_or_up: bool,
    has_ssm_out: bool,
    has_token_embd: bool,
    has_output: bool,
    has_non_linear: bool,
    flagged_targets: Vec<Value>,
}

fn evaluate_envelope(adapter: &ParsedAdapter) -> EnvelopeReport {
    let mut has_ffn_gate_or_up = false;
    let mut has_ssm_out = false;
    let mut has_token_embd = false;
    let mut has_output = false;
    let mut has_non_linear = false;
    let mut flagged_targets = Vec::new();

    for target in &adapter.targets {
        let reason = match target.category {
            TargetCategory::NpuFriendlyLinear => None,
            TargetCategory::FfnGatingLinear => {
                has_ffn_gate_or_up = true;
                Some("breaks Hexagon NPU fused FFN chains (excluded from NpuFriendly)")
            }
            TargetCategory::GroupedSsmOut => {
                has_ssm_out = true;
                Some("targets grouped ssm_out projection (excluded from NpuFriendly and AnyLinear)")
            }
            TargetCategory::VocabOrOutput => {
                if target.family == "token_embd" {
                    has_token_embd = true;
                } else {
                    has_output = true;
                }
                Some("targets vocabulary/output matrix (excluded from NpuFriendly and AnyLinear)")
            }
            TargetCategory::NonLinear => {
                has_non_linear = true;
                Some("targets non-linear norm/conv parameter")
            }
        };
        if let Some(reason_text) = reason {
            flagged_targets.push(json!({
                "target": target.base_name,
                "family": target.family,
                "reason": reason_text,
            }));
        }
    }

    let npu_friendly =
        !has_ffn_gate_or_up && !has_ssm_out && !has_token_embd && !has_output && !has_non_linear;
    let any_linear = !has_ssm_out && !has_token_embd && !has_output && !has_non_linear;
    let envelope = if npu_friendly {
        "NpuFriendly"
    } else if any_linear {
        "AnyLinear"
    } else {
        "NonStandard"
    };

    EnvelopeReport {
        npu_friendly,
        any_linear,
        envelope,
        has_ffn_gate_or_up,
        has_ssm_out,
        has_token_embd,
        has_output,
        has_non_linear,
        flagged_targets,
    }
}

struct AdapterByteSummary {
    min_rank: usize,
    max_rank: usize,
    dense_factor_bytes: u64,
    dense_a_bytes: u64,
    dense_b_bytes: u64,
    compacted_factor_bytes: u64,
    effective_a_bytes: u64,
    sparse_a_savings_bytes: u64,
    sparse_a_eligible_targets: usize,
    sparse_a_compacted_targets: usize,
}

fn summarize_adapter_bytes(adapter: &ParsedAdapter) -> AdapterByteSummary {
    let mut min_rank = usize::MAX;
    let mut max_rank = 0_usize;
    let mut dense_a_bytes = 0_u64;
    let mut dense_b_bytes = 0_u64;
    let mut effective_a_bytes = 0_u64;
    let mut sparse_a_savings_bytes = 0_u64;
    let mut sparse_a_eligible_targets = 0_usize;
    let mut sparse_a_compacted_targets = 0_usize;

    for t in &adapter.targets {
        min_rank = min_rank.min(t.rank);
        max_rank = max_rank.max(t.rank);
        dense_a_bytes = dense_a_bytes.saturating_add(t.a_dense_bytes);
        dense_b_bytes = dense_b_bytes.saturating_add(t.b_dense_bytes);
        effective_a_bytes = effective_a_bytes.saturating_add(t.effective_a_bytes);
        sparse_a_savings_bytes = sparse_a_savings_bytes.saturating_add(t.sparse_a_savings_bytes);
        if t.sparse_a_eligible {
            sparse_a_eligible_targets += 1;
        }
        if t.uses_sparse_a {
            sparse_a_compacted_targets += 1;
        }
    }

    AdapterByteSummary {
        min_rank: if adapter.targets.is_empty() {
            0
        } else {
            min_rank
        },
        max_rank,
        dense_factor_bytes: dense_a_bytes.saturating_add(dense_b_bytes),
        dense_a_bytes,
        dense_b_bytes,
        compacted_factor_bytes: effective_a_bytes.saturating_add(dense_b_bytes),
        effective_a_bytes,
        sparse_a_savings_bytes,
        sparse_a_eligible_targets,
        sparse_a_compacted_targets,
    }
}

fn frobenius_norm_f64_from_f32(values: &[f32]) -> Result<f64> {
    let mut max_abs = 0.0_f64;
    for &v in values {
        let vf = f64::from(v);
        if !vf.is_finite() {
            return Err("Nonfinite tensor coefficient encountered in Frobenius norm.".into());
        }
        max_abs = max_abs.max(vf.abs());
    }
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let mut sum_sq = 0.0_f64;
    for &v in values {
        let ratio = f64::from(v) / max_abs;
        sum_sq += ratio * ratio;
    }
    let norm = max_abs * sum_sq.sqrt();
    if !norm.is_finite() {
        return Err("Frobenius norm overflowed finite f64 bounds.".into());
    }
    Ok(norm)
}

fn frobenius_norm_f64_slice(values: &[f64]) -> Result<f64> {
    let mut max_abs = 0.0_f64;
    for &v in values {
        if !v.is_finite() {
            return Err("Nonfinite f64 coefficient encountered in Frobenius norm.".into());
        }
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let mut sum_sq = 0.0_f64;
    for &v in values {
        let ratio = v / max_abs;
        sum_sq += ratio * ratio;
    }
    let norm = max_abs * sum_sq.sqrt();
    if !norm.is_finite() {
        return Err("Frobenius norm overflowed finite f64 bounds.".into());
    }
    Ok(norm)
}

fn normalized_b_frobenius_overlap(
    b_left: &[f32],
    r_left: usize,
    b_right: &[f32],
    r_right: usize,
    out_features: usize,
) -> Result<f64> {
    let norm_left = frobenius_norm_f64_from_f32(b_left)?;
    let norm_right = frobenius_norm_f64_from_f32(b_right)?;
    if norm_left == 0.0 || norm_right == 0.0 {
        return Ok(0.0);
    }
    let mut cross = vec![0.0_f64; r_left * r_right];
    for row in 0..out_features {
        let left_row = &b_left[row * r_left..(row + 1) * r_left];
        let right_row = &b_right[row * r_right..(row + 1) * r_right];
        for i in 0..r_left {
            let li = f64::from(left_row[i]);
            if li == 0.0 {
                continue;
            }
            for j in 0..r_right {
                cross[i * r_right + j] += li * f64::from(right_row[j]);
            }
        }
    }
    let cross_norm = frobenius_norm_f64_slice(&cross)?;
    let overlap = cross_norm / (norm_left * norm_right);
    if !overlap.is_finite() {
        return Err("Normalized B Frobenius overlap overflowed finite f64.".into());
    }
    Ok(overlap.clamp(0.0, 1.0))
}

fn normalized_a_frobenius_overlap(
    a_left: &[f32],
    r_left: usize,
    a_right: &[f32],
    r_right: usize,
    in_features: usize,
) -> Result<f64> {
    let norm_left = frobenius_norm_f64_from_f32(a_left)?;
    let norm_right = frobenius_norm_f64_from_f32(a_right)?;
    if norm_left == 0.0 || norm_right == 0.0 {
        return Ok(0.0);
    }
    let mut cross = vec![0.0_f64; r_left * r_right];
    for i in 0..r_left {
        let left_row = &a_left[i * in_features..(i + 1) * in_features];
        for j in 0..r_right {
            let right_row = &a_right[j * in_features..(j + 1) * in_features];
            let dot: f64 = left_row
                .iter()
                .zip(right_row)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum();
            cross[i * r_right + j] = dot;
        }
    }
    let cross_norm = frobenius_norm_f64_slice(&cross)?;
    let overlap = cross_norm / (norm_left * norm_right);
    if !overlap.is_finite() {
        return Err("Normalized A Frobenius overlap overflowed finite f64.".into());
    }
    Ok(overlap.clamp(0.0, 1.0))
}

fn compute_target_interference(
    left: &ParsedAdapterTarget,
    right: &ParsedAdapterTarget,
) -> Result<(f64, f64)> {
    if left.in_features != right.in_features || left.out_features != right.out_features {
        return Err(format!(
            "Target '{}' dimension mismatch across adapters: [{}, {}] vs [{}, {}].",
            left.base_name,
            left.in_features,
            left.out_features,
            right.in_features,
            right.out_features
        ));
    }
    let b_overlap = if left.base_name == "token_embd.weight" {
        normalized_a_frobenius_overlap(
            &left.lora_b_f32,
            left.rank,
            &right.lora_b_f32,
            right.rank,
            left.in_features,
        )?
    } else {
        normalized_b_frobenius_overlap(
            &left.lora_b_f32,
            left.rank,
            &right.lora_b_f32,
            right.rank,
            left.out_features,
        )?
    };
    let a_len_cols = if left.base_name == "token_embd.weight" {
        left.out_features
    } else {
        left.in_features
    };
    let a_overlap = normalized_a_frobenius_overlap(
        &left.lora_a_f32,
        left.rank,
        &right.lora_a_f32,
        right.rank,
        a_len_cols,
    )?;
    Ok((b_overlap, a_overlap))
}

struct OverlapSummary {
    overlapping_targets: Vec<Value>,
    pairwise_interference: Vec<Value>,
    high_interference_sites: Vec<Value>,
    max_observed_overlap: f64,
}

fn compute_stack_interference(adapters: &[ParsedAdapter]) -> Result<OverlapSummary> {
    let mut target_maps: Vec<BTreeMap<&str, &ParsedAdapterTarget>> =
        Vec::with_capacity(adapters.len());
    let mut target_holders: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (idx, adapter) in adapters.iter().enumerate() {
        let mut map = BTreeMap::new();
        for target in &adapter.targets {
            map.insert(target.base_name.as_str(), target);
            target_holders
                .entry(target.base_name.clone())
                .or_default()
                .push(idx);
        }
        target_maps.push(map);
    }

    let mut overlapping_targets = Vec::new();
    for (target_name, holders) in &target_holders {
        if holders.len() > 1 {
            overlapping_targets.push(json!({
                "target": target_name,
                "adapterIndices": holders,
            }));
        }
    }

    let mut pairwise_interference = Vec::new();
    let mut high_interference_sites = Vec::new();
    let mut max_observed_overlap = 0.0_f64;

    for i in 0..adapters.len() {
        for j in (i + 1)..adapters.len() {
            for (target_name, left_target) in &target_maps[i] {
                let Some(right_target) = target_maps[j].get(target_name) else {
                    continue;
                };
                let (b_overlap, a_overlap) =
                    compute_target_interference(left_target, right_target)?;
                let max_overlap = b_overlap.max(a_overlap);
                max_observed_overlap = max_observed_overlap.max(max_overlap);
                let high = b_overlap > HIGH_INTERFERENCE_THRESHOLD
                    || a_overlap > HIGH_INTERFERENCE_THRESHOLD;
                let entry = json!({
                    "adapterAIndex": i,
                    "adapterBIndex": j,
                    "target": target_name,
                    "family": left_target.family,
                    "layer": left_target.layer,
                    "rankA": left_target.rank,
                    "rankB": right_target.rank,
                    "bFrobeniusOverlap": b_overlap,
                    "aFrobeniusOverlap": a_overlap,
                    "maxFrobeniusOverlap": max_overlap,
                    "highInterference": high,
                });
                if high {
                    high_interference_sites.push(entry.clone());
                }
                pairwise_interference.push(entry);
            }
        }
    }

    Ok(OverlapSummary {
        overlapping_targets,
        pairwise_interference,
        high_interference_sites,
        max_observed_overlap,
    })
}

fn format_dtype(dtype: Option<ExportDtype>) -> &'static str {
    match dtype {
        Some(ExportDtype::F16) => "f16",
        Some(ExportDtype::F32) => "f32",
        None => "mixed",
    }
}

fn adapter_audit_json(index: usize, adapter: &ParsedAdapter) -> Value {
    let envelope = evaluate_envelope(adapter);
    let summary = summarize_adapter_bytes(adapter);
    let swift_dims_all_match = adapter
        .targets
        .iter()
        .all(|t| t.swift_dims_match == Some(true));
    let target_details: Vec<Value> = adapter
        .targets
        .iter()
        .map(|t| {
            json!({
                "target": t.base_name,
                "family": t.family,
                "layer": t.layer,
                "inFeatures": t.in_features,
                "outFeatures": t.out_features,
                "rank": t.rank,
                "dtype": format_dtype(Some(t.dtype)),
                "denseFactorBytes": t.a_dense_bytes.saturating_add(t.b_dense_bytes),
                "sparseAEligible": t.sparse_a_eligible,
                "sparseANnz": t.sparse_a_nnz,
                "sparseACandidateBytes": t.sparse_a_bytes,
                "usesSparseA": t.uses_sparse_a,
                "sparseASavingsBytes": t.sparse_a_savings_bytes,
                "swiftDimensionsMatch": t.swift_dims_match,
            })
        })
        .collect();
    json!({
        "index": index,
        "path": adapter.path,
        "fileBytes": adapter.file_bytes,
        "sha256": adapter.sha256,
        "alpha": adapter.alpha,
        "dtype": format_dtype(adapter.uniform_dtype),
        "targetCount": adapter.targets.len(),
        "minRank": summary.min_rank,
        "maxRank": summary.max_rank,
        "swiftDimensionsAllMatch": swift_dims_all_match,
        "envelope": envelope,
        "denseFactorBytes": summary.dense_factor_bytes,
        "denseABytes": summary.dense_a_bytes,
        "denseBBytes": summary.dense_b_bytes,
        "compactedFactorBytes": summary.compacted_factor_bytes,
        "effectiveABytes": summary.effective_a_bytes,
        "sparseASavingsBytes": summary.sparse_a_savings_bytes,
        "sparseAEligibleTargets": summary.sparse_a_eligible_targets,
        "sparseACompactedTargets": summary.sparse_a_compacted_targets,
        "targets": target_details,
    })
}

fn run_audit(req: &AuditRequest) -> Result<Value> {
    if req.schema_version != SCHEMA_VERSION {
        return Err("adapter-stack audit requires schemaVersion 1.".into());
    }
    if req.adapters.is_empty() || req.adapters.len() > MAX_AUDIT_ADAPTERS {
        return Err(format!(
            "adapter-stack audit requires 1..={MAX_AUDIT_ADAPTERS} --adapter paths, got {}.",
            req.adapters.len()
        ));
    }

    let mut parsed_adapters = Vec::with_capacity(req.adapters.len());
    for (idx, path) in req.adapters.iter().enumerate() {
        parsed_adapters.push(parse_lora_adapter_gguf(path, &format!("--adapter[{idx}]"))?);
    }

    let overlap = compute_stack_interference(&parsed_adapters)?;
    let mut adapter_reports = Vec::with_capacity(parsed_adapters.len());
    let mut total_dense_bytes = 0_u64;
    let mut total_compacted_bytes = 0_u64;
    let mut total_sparse_a_savings_bytes = 0_u64;
    let mut all_npu_friendly = true;
    let mut all_any_linear = true;

    for (idx, adapter) in parsed_adapters.iter().enumerate() {
        let report = adapter_audit_json(idx, adapter);
        all_npu_friendly &= report["envelope"]["npuFriendly"] == true;
        all_any_linear &= report["envelope"]["anyLinear"] == true;
        total_dense_bytes =
            total_dense_bytes.saturating_add(report["denseFactorBytes"].as_u64().unwrap_or(0));
        total_compacted_bytes = total_compacted_bytes
            .saturating_add(report["compactedFactorBytes"].as_u64().unwrap_or(0));
        total_sparse_a_savings_bytes = total_sparse_a_savings_bytes
            .saturating_add(report["sparseASavingsBytes"].as_u64().unwrap_or(0));
        adapter_reports.push(report);
    }

    Ok(json!({
        "schemaVersion": SCHEMA_VERSION,
        "operation": "audit",
        "json": req.json,
        "adapterCount": adapter_reports.len(),
        "allNpuFriendly": all_npu_friendly,
        "allAnyLinear": all_any_linear,
        "totalDenseFactorBytes": total_dense_bytes,
        "totalCompactedFactorBytes": total_compacted_bytes,
        "totalSparseASavingsBytes": total_sparse_a_savings_bytes,
        "overlappingTargetCount": overlap.overlapping_targets.len(),
        "overlappingTargets": overlap.overlapping_targets,
        "pairwiseComparisonCount": overlap.pairwise_interference.len(),
        "highInterferenceThreshold": HIGH_INTERFERENCE_THRESHOLD,
        "highInterferenceCount": overlap.high_interference_sites.len(),
        "maxObservedOverlap": overlap.max_observed_overlap,
        "highInterferenceSites": overlap.high_interference_sites,
        "pairwiseInterference": overlap.pairwise_interference,
        "adapters": adapter_reports,
    }))
}

fn project_b_onto_orthogonal_complement(
    primary: &ParsedAdapterTarget,
    secondary: &ParsedAdapterTarget,
    strength: f64,
    out_dtype: ExportDtype,
) -> Result<(Vec<f32>, f64, f64, f64)> {
    if primary.out_features != secondary.out_features
        || primary.in_features != secondary.in_features
    {
        return Err(format!(
            "Overlapping target '{}' has mismatched dimensions: primary=[{}, {}], secondary=[{}, {}].",
            secondary.base_name,
            primary.in_features,
            primary.out_features,
            secondary.in_features,
            secondary.out_features
        ));
    }

    let out_dim = secondary.out_features;
    let r_1 = primary.rank;
    let r_2 = secondary.rank;
    let pre_overlap_b = normalized_b_frobenius_overlap(
        &primary.lora_b_f32,
        r_1,
        &secondary.lora_b_f32,
        r_2,
        out_dim,
    )?;

    let mut b1_cols = Vec::with_capacity(r_1);
    for col_idx in 0..r_1 {
        let mut col = Vec::with_capacity(out_dim);
        for row in 0..out_dim {
            col.push(f64::from(primary.lora_b_f32[row * r_1 + col_idx]));
        }
        b1_cols.push(col);
    }
    let q1_basis = crate::dense_linalg::orthonormalize_columns_f64(&b1_cols, 1e-12)?;

    let mut b2_f64: Vec<f64> = secondary
        .lora_b_f32
        .iter()
        .copied()
        .map(f64::from)
        .collect();
    let pre_energy = {
        let norm = frobenius_norm_f64_slice(&b2_f64)?;
        norm * norm
    };

    if !q1_basis.is_empty() && strength > 0.0 {
        let passes = if (1.0 - strength).abs() <= ORTHOGONALIZE_EXACT_TOL {
            2
        } else {
            1
        };
        let mut col_buf = vec![0.0_f64; out_dim];
        let mut dots = Vec::with_capacity(q1_basis.len());
        for col_idx in 0..r_2 {
            for row in 0..out_dim {
                col_buf[row] = b2_f64[row * r_2 + col_idx];
            }
            for _ in 0..passes {
                dots.clear();
                for q in &q1_basis {
                    let dot: f64 = col_buf.iter().zip(q).map(|(&x, &qv)| x * qv).sum();
                    dots.push(dot);
                }
                for (q, dot) in q1_basis.iter().zip(&dots) {
                    let coeff = strength * (*dot);
                    for (dst, &qv) in col_buf.iter_mut().zip(q) {
                        *dst -= coeff * qv;
                    }
                }
            }
            for row in 0..out_dim {
                b2_f64[row * r_2 + col_idx] = col_buf[row];
            }
        }
    }

    let mut projected_b_f32 = Vec::with_capacity(b2_f64.len());
    for &val in &b2_f64 {
        let checked = check_factor_value(val, out_dtype, "lora_b")?;
        let quantized = match out_dtype {
            ExportDtype::F32 => checked,
            ExportDtype::F16 => {
                let encoded = encode_f16_le(checked)?;
                decode_scalar_f32(FloatDtype::F16, &encoded)?
            }
        };
        projected_b_f32.push(quantized);
    }

    let post_overlap_b =
        normalized_b_frobenius_overlap(&primary.lora_b_f32, r_1, &projected_b_f32, r_2, out_dim)?;
    let post_norm = frobenius_norm_f64_from_f32(&projected_b_f32)?;
    let post_energy = post_norm * post_norm;
    let retained_energy_ratio = if pre_energy == 0.0 {
        1.0
    } else {
        (post_energy / pre_energy).max(0.0)
    };

    Ok((
        projected_b_f32,
        pre_overlap_b,
        post_overlap_b,
        retained_energy_ratio,
    ))
}

fn run_orthogonalize(req: &OrthogonalizeRequest) -> Result<Value> {
    if req.schema_version != SCHEMA_VERSION {
        return Err("adapter-stack orthogonalize requires schemaVersion 1.".into());
    }
    if !req.strength.is_finite() || !(0.0..=1.0).contains(&req.strength) {
        return Err(format!(
            "orthogonalize --strength must be finite and in 0.0..=1.0, got {}.",
            req.strength
        ));
    }
    if req.output_path == req.primary_path || req.output_path == req.secondary_path {
        return Err("orthogonalize --output must differ from --primary and --secondary.".into());
    }

    let primary = parse_lora_adapter_gguf(&req.primary_path, "--primary")?;
    let secondary = parse_lora_adapter_gguf(&req.secondary_path, "--secondary")?;
    let out_dtype = secondary
        .uniform_dtype
        .ok_or("orthogonalize requires --secondary to use a uniform F16 or F32 tensor dtype.")?;

    if primary
        .targets
        .iter()
        .chain(&secondary.targets)
        .any(|t| t.base_name == "token_embd.weight")
    {
        return Err(
            "orthogonalize supports linear matrix LoRA pairs only; token_embd.weight is unsupported."
                .into(),
        );
    }

    let primary_by_name: BTreeMap<&str, &ParsedAdapterTarget> = primary
        .targets
        .iter()
        .map(|t| (t.base_name.as_str(), t))
        .collect();

    let mut out_pairs = Vec::with_capacity(secondary.targets.len());
    let mut target_reports = Vec::new();
    let mut overlapping_count = 0_usize;
    let mut untouched_count = 0_usize;
    let mut pre_overlap_sum = 0.0_f64;
    let mut post_overlap_sum = 0.0_f64;
    let mut max_pre_overlap = 0.0_f64;
    let mut max_post_overlap = 0.0_f64;
    let mut total_pre_energy = 0.0_f64;
    let mut total_post_energy = 0.0_f64;
    let mut overlap_pre_energy = 0.0_f64;
    let mut overlap_post_energy = 0.0_f64;

    for sec in &secondary.targets {
        let sec_pre_norm = frobenius_norm_f64_from_f32(&sec.lora_b_f32)?;
        let sec_pre_energy = sec_pre_norm * sec_pre_norm;
        total_pre_energy += sec_pre_energy;

        if let Some(pri) = primary_by_name.get(sec.base_name.as_str()) {
            let (projected_b, pre_ov, post_ov, retained_ratio) =
                project_b_onto_orthogonal_complement(pri, sec, req.strength, out_dtype)?;
            let post_norm = frobenius_norm_f64_from_f32(&projected_b)?;
            let post_energy = post_norm * post_norm;

            overlapping_count += 1;
            pre_overlap_sum += pre_ov;
            post_overlap_sum += post_ov;
            max_pre_overlap = max_pre_overlap.max(pre_ov);
            max_post_overlap = max_post_overlap.max(post_ov);
            overlap_pre_energy += sec_pre_energy;
            overlap_post_energy += post_energy;
            total_post_energy += post_energy;

            target_reports.push(json!({
                "target": sec.base_name,
                "family": sec.family,
                "layer": sec.layer,
                "primaryRank": pri.rank,
                "secondaryRank": sec.rank,
                "preFrobeniusOverlap": pre_ov,
                "postFrobeniusOverlap": post_ov,
                "retainedEnergyRatio": retained_ratio,
            }));

            out_pairs.push(ExportTensorPair {
                gguf_base_name: sec.base_name.clone(),
                in_features: sec.in_features,
                out_features: sec.out_features,
                rank: sec.rank,
                lora_a_f32: sec.lora_a_f32.clone(),
                lora_b_f32: projected_b,
            });
        } else {
            untouched_count += 1;
            total_post_energy += sec_pre_energy;
            out_pairs.push(ExportTensorPair {
                gguf_base_name: sec.base_name.clone(),
                in_features: sec.in_features,
                out_features: sec.out_features,
                rank: sec.rank,
                lora_a_f32: sec.lora_a_f32.clone(),
                lora_b_f32: sec.lora_b_f32.clone(),
            });
        }
    }

    sort_pairs_canonically(&mut out_pairs);

    let mut meta_owned: BTreeMap<String, String> = secondary.provenance_meta.clone();
    meta_owned.insert(
        "bonsai.stack.orthogonalized_against".to_owned(),
        primary.sha256.clone(),
    );
    meta_owned.insert(
        "bonsai.stack.orthogonalize_strength".to_owned(),
        format!("{:.6}", req.strength),
    );
    let meta_refs: Vec<(&str, &str)> = meta_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();

    let written = write_lora_gguf(
        &req.output_path,
        out_dtype,
        secondary.alpha,
        &meta_refs,
        &out_pairs,
    )?;

    let mean_pre_overlap = if overlapping_count == 0 {
        0.0
    } else {
        pre_overlap_sum
            / f64::from(u32::try_from(overlapping_count).map_err(|_| "Target count overflow.")?)
    };
    let mean_post_overlap = if overlapping_count == 0 {
        0.0
    } else {
        post_overlap_sum
            / f64::from(u32::try_from(overlapping_count).map_err(|_| "Target count overflow.")?)
    };
    let overall_retained_energy_ratio = if total_pre_energy == 0.0 {
        1.0
    } else {
        (total_post_energy / total_pre_energy).max(0.0)
    };
    let overlapping_retained_energy_ratio = if overlap_pre_energy == 0.0 {
        1.0
    } else {
        (overlap_post_energy / overlap_pre_energy).max(0.0)
    };

    Ok(json!({
        "schemaVersion": SCHEMA_VERSION,
        "operation": "orthogonalize",
        "json": req.json,
        "published": true,
        "primarySha256": primary.sha256,
        "secondarySha256": secondary.sha256,
        "outputPath": req.output_path,
        "outputSha256": written.sha256,
        "bytes": written.bytes,
        "tensorCount": written.tensor_count,
        "pairCount": out_pairs.len(),
        "dtype": format_dtype(Some(out_dtype)),
        "alpha": secondary.alpha,
        "strength": req.strength,
        "overlappingTargetCount": overlapping_count,
        "untouchedTargetCount": untouched_count,
        "meanPreFrobeniusOverlap": mean_pre_overlap,
        "meanPostFrobeniusOverlap": mean_post_overlap,
        "maxPreFrobeniusOverlap": max_pre_overlap,
        "maxPostFrobeniusOverlap": max_post_overlap,
        "retainedEnergyRatio": overall_retained_energy_ratio,
        "overlappingRetainedEnergyRatio": overlapping_retained_energy_ratio,
        "targets": target_reports,
    }))
}

fn read_json_file_checked(path: &Path, label: &str, limit: u64) -> Result<(u64, String, Value)> {
    validate_existing_external_path(path, label)?;
    let mut file = crate::bounded_input::open_regular_file(path)?;
    let file_len = file.metadata().map_err(|err| err.to_string())?.len();
    if file_len == 0 || file_len > limit {
        return Err(format!(
            "{label} length {file_len} outside 1..={limit} bytes."
        ));
    }
    let bytes = crate::bounded_input::read(&mut file, limit)
        .map_err(|err| err.into_message(&format!("{label} exceeds {limit} bytes.")))?;
    let sha256 = crate::identity::sha256(&bytes);
    let parsed = crate::strict_json::decode(&bytes)
        .map_err(|err| format!("{label}: {}", crate::cli::bounded_json_error(&err)))?;
    Ok((file_len, sha256, parsed))
}

struct CompactedFfnSummary {
    file_bytes: u64,
    sha256: String,
    site_count: usize,
    omitted_group_count: usize,
    gross_omitted_packed_payload_bytes: u64,
    planned_recovery_factor_bytes: u64,
    planned_net_savings_bytes: u64,
    representation: crate::ffn_plan::Representation,
    sites: BTreeMap<u32, (Vec<usize>, usize)>,
    explicit_ordered_plan: bool,
}

fn summarize_compacted_ffn(path: &Path) -> Result<CompactedFfnSummary> {
    let (file_bytes, sha256, val) = read_json_file_checked(
        path,
        "--compacted-ffn",
        bonsai_artifacts::MAX_COMPACTED_FFN_PLAN_BYTES,
    )?;

    // One canonical geometry implementation, including zero-recovery and mixed
    // plans. For a planner *receipt*, do not trust the supplied accounting:
    // reconstruct the explicit plan and compare its recomputed aggregate.
    let explicit_ordered_plan = val.get("aggregate").is_none()
        && val["schemaVersion"] == 1
        && val["sites"].as_array().is_some_and(|sites| {
            sites
                .windows(2)
                .all(|pair| pair[0]["layer"].as_u64() < pair[1]["layer"].as_u64())
        });
    let evaluated = if let Some(claimed) = val.get("aggregate") {
        if val.get("layers").is_some() {
            return Err("Compacted FFN receipt has an ambiguous layer inventory.".into());
        }
        let selection_receipt = val["schemaVersion"] == 2;
        let sites = match (
            val["schemaVersion"].as_u64(),
            val.get("sites"),
            val.get("selectedFfnSites"),
        ) {
            (Some(1), Some(sites), None) => sites,
            (Some(2), None, Some(sites)) => sites,
            _ => {
                return Err(
                    "Compacted FFN receipt has an ambiguous or unsupported site inventory.".into(),
                );
            }
        }
        .as_array()
        .ok_or("Compacted FFN receipt missing site array.")?;
        let mut explicit_sites = Vec::new();
        let mut seen_layers = BTreeSet::new();
        for site in sites {
            if site.get("omitted_groups").is_some() {
                return Err("Compacted FFN receipt has ambiguous omitted groups.".into());
            }
            let layer = site["layer"].as_u64().ok_or("Missing FFN layer.")?;
            if layer >= 64 || !seen_layers.insert(layer) {
                return Err("Compacted FFN receipt requires distinct layers in 0..64.".into());
            }
            let groups = site["omittedGroups"]
                .as_array()
                .ok_or("Missing FFN omittedGroups array.")?;
            let rank = site["recoveryRank"]
                .as_u64()
                .ok_or("Missing FFN recoveryRank.")?;
            if selection_receipt && groups.is_empty() && rank == 0 {
                continue;
            }
            explicit_sites.push(json!({
                "layer": layer,
                "omittedGroups": groups,
                "recoveryRank": rank,
            }));
        }
        let evaluated = crate::ffn_plan::run(json!({
            "schemaVersion": 1,
            "weightRepresentation": val["weightRepresentation"],
            "sites": explicit_sites,
        }))?;
        if &evaluated["aggregate"] != claimed {
            return Err("Compacted FFN receipt accounting differs from canonical geometry.".into());
        }
        evaluated
    } else {
        if val["schemaVersion"] != 1 {
            return Err("Compacted FFN planning requires an explicit schema-1 plan or an evaluated planner receipt.".into());
        }
        crate::ffn_plan::run(val)?
    };
    let agg = &evaluated["aggregate"];
    let gross = agg["grossOmittedPackedPayloadBytes"]
        .as_u64()
        .ok_or("Missing grossOmittedPackedPayloadBytes.")?;
    let planned_factor = agg["newFactorPayloadBytes"]
        .as_u64()
        .ok_or("Missing newFactorPayloadBytes.")?;
    let planned_net = agg["netPackedMinusFactorPayloadBytes"]
        .as_u64()
        .ok_or("Missing netPackedMinusFactorPayloadBytes.")?;
    let sites = evaluated["sites"]
        .as_array()
        .ok_or("Missing sites array.")?;
    let site_count = sites.len();
    let mut site_geometry = BTreeMap::new();
    let mut omitted_group_count = 0_usize;
    for site in sites {
        let layer: u32 = serde_json::from_value(site["layer"].clone())
            .map_err(|_| "Invalid canonical FFN layer.")?;
        let groups: Vec<usize> = serde_json::from_value(site["omittedGroups"].clone())
            .map_err(|_| "Invalid canonical FFN omitted groups.")?;
        let rank: usize = serde_json::from_value(site["recoveryRank"].clone())
            .map_err(|_| "Invalid canonical FFN recovery rank.")?;
        omitted_group_count += groups.len();
        site_geometry.insert(layer, (groups, rank));
    }

    Ok(CompactedFfnSummary {
        file_bytes,
        sha256,
        site_count,
        omitted_group_count,
        gross_omitted_packed_payload_bytes: gross,
        planned_recovery_factor_bytes: planned_factor,
        planned_net_savings_bytes: planned_net,
        representation: serde_json::from_value(evaluated["weightRepresentation"].clone())
            .map_err(|_| "Invalid canonical FFN representation.")?,
        sites: site_geometry,
        explicit_ordered_plan,
    })
}

struct FfnCompensationSummary {
    file_bytes: u64,
    sha256: String,
    factor_payload_bytes: u64,
    geometry: crate::ffn_surrogate::RecoveryGeometry,
    additional: Vec<crate::ffn_surrogate::RecoveryGeometry>,
    plan_sha256: Option<String>,
}

fn summarize_ffn_compensation(path: &Path) -> Result<FfnCompensationSummary> {
    validate_existing_external_path(path, "--ffn-compensation")?;
    let bytes = crate::bounded_input::read_regular_file(
        path,
        bonsai_artifacts::MAX_FFN_RECOVERY_SET_BYTES,
        "FFN recovery exceeds its byte bound.",
    )?;
    summarize_recovery_bytes(&bytes)
}

fn summarize_recovery_bytes(bytes: &[u8]) -> Result<FfnCompensationSummary> {
    let set = bonsai_artifacts::ffn_recovery::classify(bytes)
        .map_err(|_| "Invalid FFN recovery artifact or set.")?;
    let plan_sha256 = set.as_ref().map(|s| s.compacted_plan_sha256.to_owned());
    let payloads = match &set {
        Some(s) => s
            .sites
            .iter()
            .map(|site| site.artifact.get().as_bytes())
            .collect(),
        None => vec![bytes],
    };
    let mut sites = Vec::with_capacity(payloads.len());
    let mut profile = None;
    let mut factor_payload_bytes = 0;
    for payload in payloads {
        let mut value =
            crate::strict_json::decode(payload).map_err(|_| "Invalid FFN site JSON.")?;
        let source = (
            value["source"].clone(),
            value["omission"]["signIdentity"].clone(),
        );
        if profile.as_ref().is_some_and(|expected| expected != &source) {
            return Err("Inconsistent FFN site source, standard adapter or sign identity.".into());
        }
        profile = Some(source);
        let geometry = crate::ffn_surrogate::recovery_geometry(&mut value)?;
        factor_payload_bytes +=
            u64::try_from(geometry.rank).map_err(|_| "Recovery rank overflow.")? * 2 * 5_120 * 4;
        sites.push(geometry);
    }
    let mut sites = sites.into_iter();

    Ok(FfnCompensationSummary {
        file_bytes: u64::try_from(bytes.len()).map_err(|_| "FFN recovery file too large.")?,
        sha256: crate::identity::sha256(bytes),
        factor_payload_bytes,
        geometry: sites.next().ok_or("Empty FFN recovery inventory.")?,
        additional: sites.collect(),
        plan_sha256,
    })
}

// Reuse the same physical inventory and source checks before exporting the
// composed recovery and when planning the stack from published files.
pub(crate) fn verify_composed_ffn(plan_path: &Path, expected: &str, bytes: &[u8]) -> Result<()> {
    let plan = summarize_compacted_ffn(plan_path)?;
    let recovery = summarize_recovery_bytes(bytes)?;
    if plan.sha256 != expected || recovery.plan_sha256.as_deref() != Some(expected) {
        return Err("FFN composition requires the exact predeclared plan.".into());
    }
    match_recovery(Some(&plan), Some(&recovery))?;
    Ok(())
}

fn match_recovery(
    plan: Option<&CompactedFfnSummary>,
    compensation: Option<&FfnCompensationSummary>,
) -> Result<bool> {
    match (plan, compensation) {
        (None, None) => Ok(false),
        (None, Some(_)) => Err("FFN compensation requires a compacted FFN plan.".into()),
        (Some(plan), None) => Ok(plan.planned_recovery_factor_bytes == 0),
        (Some(plan), Some(recovery)) => {
            if recovery
                .plan_sha256
                .as_ref()
                .is_some_and(|digest| digest != &plan.sha256 || !plan.explicit_ordered_plan)
            {
                return Err("FFN recovery set requires the exact ordered schema-1 plan.".into());
            }
            let mut ranked = plan.sites.iter().filter(|(_, (_, rank))| *rank != 0);
            for site in std::iter::once(&recovery.geometry).chain(&recovery.additional) {
                if plan.representation != site.representation
                    || ranked.next().is_none_or(|(layer, (groups, rank))| {
                        *layer != site.layer || groups != &site.omitted_groups || *rank != site.rank
                    })
                {
                    return Err("Frozen compensation must match each ranked FFN layer, groups, representation and rank.".into());
                }
            }
            if ranked.next().is_some()
                || plan.planned_recovery_factor_bytes != recovery.factor_payload_bytes
            {
                return Err("Missing frozen FFN site or incorrect recovery payload cost.".into());
            }
            Ok(true)
        }
    }
}

fn recovery_composition_matches(
    plan: &CompactedFfnSummary,
    recovery: &FfnCompensationSummary,
    primary_sha256: Option<&str>,
    primary_scale_bits: Option<&str>,
    extra_count: usize,
) -> bool {
    // Only an explicitly composed set binds a larger physical inventory.
    // Neither intake path establishes changed-prefix quality.
    let geometry = &recovery.geometry;
    (plan.site_count == 1 || recovery.plan_sha256.is_some())
        && extra_count == 0
        && geometry.adapter_sha256.as_deref() == primary_sha256
        && primary_scale_bits == Some(geometry.adapter_scale_bits.as_str())
}

fn verify_stack_for_launcher(
    adapters: &[ParsedAdapter],
) -> (Vec<bonsai_artifacts::VerifiedMultiRankAdapter>, Vec<String>) {
    let mut guards = Vec::new();
    let mut reasons = Vec::new();
    let mut identities = BTreeSet::new();
    for (index, adapter) in adapters.iter().enumerate() {
        if !identities.insert(&adapter.sha256) {
            reasons.push(format!("Adapter {index} repeats an earlier slot's digest."));
            continue;
        }
        if adapter
            .targets
            .iter()
            .any(|target| target.swift_dims_match != Some(true))
            || !evaluate_envelope(adapter).npu_friendly
        {
            reasons.push(format!(
                "Adapter {index} does not match the active base geometry and NPU-friendly target envelope."
            ));
            continue;
        }
        match bonsai_artifacts::verify_explicit_chat_lora_gguf(&adapter.path) {
            Ok(guard)
                if guard.sha256() == adapter.sha256 && guard.bytes() == adapter.file_bytes =>
            {
                guards.push(guard);
            }
            Ok(_) => reasons.push(format!(
                "Adapter {index} changed between audit and launcher verification."
            )),
            Err(_) => reasons.push(format!(
                "Adapter {index} failed the explicit chat adapter verifier."
            )),
        }
    }
    (guards, reasons)
}

fn run_plan(req: &PlanRequest) -> Result<Value> {
    if req.schema_version != SCHEMA_VERSION {
        return Err("adapter-stack plan requires schemaVersion 1.".into());
    }
    validate_existing_external_path(&req.data_directory, "--data")?;
    if !req.data_directory.is_dir() {
        return Err("--data must name an existing directory.".into());
    }
    if req.extra_paths.len() > MAX_EXTRA_ADAPTERS {
        return Err(format!(
            "adapter-stack plan supports at most {MAX_EXTRA_ADAPTERS} --extra adapters."
        ));
    }
    let primary_scale_bits = match (req.primary_path.is_some(), req.primary_scale_bits.as_deref()) {
        (false, None | Some("00000000")) => Some("00000000"),
        (true, None) => None,
        (true, Some(bits)) if crate::identity::is_lower_hex(bits, 8) => Some(bits),
        _ => return Err("primaryScaleBits must be a canonical finite F32 scale in 0..=2, or zero without a primary adapter.".into()),
    };
    let primary_scale = primary_scale_bits
        .map(|bits| u32::from_str_radix(bits, 16).map(f32::from_bits))
        .transpose()
        .map_err(|_| "Invalid primaryScaleBits.")?;
    if primary_scale.is_some_and(|scale| !(0.0..=2.0).contains(&scale)) {
        return Err("primaryScaleBits must encode a finite F32 scale in 0..=2.".into());
    }

    let mut all_adapters = Vec::new();
    let mut primary_report: Option<Value> = None;
    let mut primary_file_bytes = 0_u64;
    let mut primary_dense_bytes = 0_u64;
    let mut primary_compacted_bytes = 0_u64;
    let mut primary_sparse_savings = 0_u64;

    if let Some(primary_path) = &req.primary_path {
        let parsed = parse_lora_adapter_gguf(primary_path, "--primary")?;
        let summary = summarize_adapter_bytes(&parsed);
        primary_file_bytes = parsed.file_bytes;
        primary_dense_bytes = summary.dense_factor_bytes;
        primary_compacted_bytes = summary.compacted_factor_bytes;
        primary_sparse_savings = summary.sparse_a_savings_bytes;
        primary_report = Some(adapter_audit_json(0, &parsed));
        all_adapters.push(parsed);
    }

    let mut extra_reports = Vec::with_capacity(req.extra_paths.len());
    let mut extra_file_bytes = 0_u64;
    let mut extra_dense_bytes = 0_u64;
    let mut extra_compacted_bytes = 0_u64;
    let mut extra_sparse_savings = 0_u64;

    for (idx, extra_path) in req.extra_paths.iter().enumerate() {
        let parsed = parse_lora_adapter_gguf(extra_path, &format!("--extra[{idx}]"))?;
        let summary = summarize_adapter_bytes(&parsed);
        let report_index = all_adapters.len();
        extra_file_bytes = extra_file_bytes.saturating_add(parsed.file_bytes);
        extra_dense_bytes = extra_dense_bytes.saturating_add(summary.dense_factor_bytes);
        extra_compacted_bytes =
            extra_compacted_bytes.saturating_add(summary.compacted_factor_bytes);
        extra_sparse_savings = extra_sparse_savings.saturating_add(summary.sparse_a_savings_bytes);
        extra_reports.push(adapter_audit_json(report_index, &parsed));
        all_adapters.push(parsed);
    }

    // Preserve the offline audit and geometry report for exploratory inputs,
    // but only recommend a launch stack whose exact bytes pass runtime intake.
    // Hold these read locks through receipt construction.
    let (_stack_guards, stack_admission_reasons) = verify_stack_for_launcher(&all_adapters);
    let stack_flags_eligible = stack_admission_reasons.is_empty();
    let overlap = compute_stack_interference(&all_adapters)?;
    let total_lora_file_bytes = primary_file_bytes.saturating_add(extra_file_bytes);
    let total_lora_dense_bytes = primary_dense_bytes.saturating_add(extra_dense_bytes);
    let total_lora_compacted_bytes = primary_compacted_bytes.saturating_add(extra_compacted_bytes);
    let total_sparse_a_savings_bytes = primary_sparse_savings.saturating_add(extra_sparse_savings);
    let scratch_headroom_bytes = if all_adapters.is_empty() {
        0_u64
    } else {
        DAISYROSE_SCRATCH_HEADROOM_BYTES
    };

    let compacted_ffn = req
        .compacted_ffn_path
        .as_deref()
        .map(summarize_compacted_ffn)
        .transpose()?;
    let variant = compacted_ffn
        .as_ref()
        .map(|plan| plan.representation.variant());
    if req
        .bonsai25_variant
        .zip(variant)
        .is_some_and(|(a, b)| a != b)
    {
        return Err("Compacted FFN plan targets a different model.".into());
    }
    let ffn_compensation = req
        .ffn_compensation_path
        .as_deref()
        .map(summarize_ffn_compensation)
        .transpose()?;
    // A positive-rank plan without a factor artifact is geometry only. Do not
    // recommend runtime options for a profile the current consumer cannot form.
    let ffn_inventory_matched = match_recovery(compacted_ffn.as_ref(), ffn_compensation.as_ref())?;
    let ffn_composition_matched =
        compacted_ffn
            .as_ref()
            .zip(ffn_compensation.as_ref())
            .map(|(plan, recovery)| {
                recovery_composition_matches(
                    plan,
                    recovery,
                    req.primary_path
                        .as_ref()
                        .and_then(|_| all_adapters.first())
                        .map(|a| a.sha256.as_str()),
                    primary_scale_bits,
                    req.extra_paths.len(),
                )
            });
    let recovery_supported = ffn_compensation.as_ref().is_none_or(|recovery| {
        recovery.plan_sha256.is_none()
            || bonsai_cpu_policy::chat_startup::pinned_prism_version_supports_v0_1_55()
    });
    let ffn_flags_eligible = stack_flags_eligible
        && recovery_supported
        && ffn_inventory_matched
        && ffn_composition_matched != Some(false);
    let steering_inspection = req
        .steering_path
        .as_deref()
        .map(|path| {
            validate_existing_external_path(path, "--steering")?;
            crate::steering_extract::run(json!({
                "operation": "inspect",
                "path": path,
            }))
        })
        .transpose()?;

    let gross_omitted_ffn_bytes = compacted_ffn
        .as_ref()
        .map_or(0, |f| f.gross_omitted_packed_payload_bytes);
    let planned_ffn_factor_bytes = compacted_ffn
        .as_ref()
        .map_or(0, |f| f.planned_recovery_factor_bytes);
    let compensation_artifact_factor_bytes = ffn_compensation
        .as_ref()
        .map_or(0, |c| c.factor_payload_bytes);

    let effective_comp_factor_bytes = if ffn_compensation.is_some() {
        compensation_artifact_factor_bytes
    } else {
        planned_ffn_factor_bytes
    };

    let dense_lora_plus_scratch_bytes =
        total_lora_file_bytes.saturating_add(scratch_headroom_bytes);
    let compacted_lora_plus_scratch_bytes = total_lora_file_bytes
        .saturating_sub(total_sparse_a_savings_bytes)
        .saturating_add(scratch_headroom_bytes);

    let dense_delta_i128 = i128::from(dense_lora_plus_scratch_bytes)
        + i128::from(effective_comp_factor_bytes)
        - i128::from(gross_omitted_ffn_bytes);
    let compacted_delta_i128 = i128::from(compacted_lora_plus_scratch_bytes)
        + i128::from(effective_comp_factor_bytes)
        - i128::from(gross_omitted_ffn_bytes);
    let ffn_net_savings_i128 =
        i128::from(gross_omitted_ffn_bytes) - i128::from(effective_comp_factor_bytes);

    let dense_memory_delta_bytes =
        i64::try_from(dense_delta_i128).map_err(|_| "Dense memory delta overflows i64.")?;
    let calibrated_memory_delta_bytes = i64::try_from(compacted_delta_i128)
        .map_err(|_| "Calibrated memory delta overflows i64.")?;
    let compacted_ffn_net_ram_savings_bytes =
        i64::try_from(ffn_net_savings_i128).map_err(|_| "FFN net RAM savings overflows i64.")?;

    let mut recommended_flags = Vec::new();
    if stack_flags_eligible {
        if let Some(primary) = &req.primary_path {
            recommended_flags.push("--daisyrose-lora".to_owned());
            recommended_flags.push(primary.display().to_string());
        } else {
            // The ledger has no primary adapter. An extra-only, omission-only
            // or adapter-free plan must not acquire an automatic primary.
            recommended_flags.push("--no-daisyrose-lora".to_owned());
        }
        for extra in &req.extra_paths {
            recommended_flags.push("--extra-lora".to_owned());
            recommended_flags.push(extra.display().to_string());
        }
    }
    if let Some(model) = variant
        .filter(|_| ffn_flags_eligible)
        .or(req.bonsai25_variant)
    {
        recommended_flags.push("--bonsai-2-5".to_owned());
        recommended_flags.push(model.as_str().to_owned());
    }
    if let Some(path) = &req.compacted_ffn_path
        && ffn_flags_eligible
    {
        recommended_flags.push("--compacted-ffn-plan".to_owned());
        recommended_flags.push(path.display().to_string());
    }
    if let Some(comp) = &req.ffn_compensation_path
        && ffn_flags_eligible
    {
        recommended_flags.push("--ffn-compensation".to_owned());
        recommended_flags.push(comp.display().to_string());
    }
    if let Some(steering) = &req.steering_path {
        recommended_flags.push("--residual-direction".to_owned());
        recommended_flags.push(steering.display().to_string());
    }

    let mut optional_flags = Vec::new();
    if stack_flags_eligible && total_sparse_a_savings_bytes > 0 {
        optional_flags.push("--multi-rank-adapter-sparse-a".to_owned());
    }

    let steering_bytes = steering_inspection
        .as_ref()
        .and_then(|s| s.get("bytes"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    Ok(json!({
        "schemaVersion": SCHEMA_VERSION,
        "operation": "plan",
        "bonsai25Variant": variant.or(req.bonsai25_variant),
        "json": req.json,
        "dataDirectory": req.data_directory,
        "primaryAdapter": primary_report,
        "extraAdapters": extra_reports,
        "launcherAdapterStackEligible": stack_flags_eligible,
        "launcherAdapterStackReasons": stack_admission_reasons,
        "compactedFfn": compacted_ffn.as_ref().map(|f| json!({
            "path": req.compacted_ffn_path,
            "fileBytes": f.file_bytes,
            "sha256": f.sha256,
            "siteCount": f.site_count,
            "omittedGroupCount": f.omitted_group_count,
            "grossOmittedPackedPayloadBytes": f.gross_omitted_packed_payload_bytes,
            "plannedRecoveryFactorBytes": f.planned_recovery_factor_bytes,
            "plannedNetSavingsBytes": f.planned_net_savings_bytes,
            "runtimeFactorInventoryMatched": ffn_inventory_matched,
            "recoveryCompositionMatched": ffn_composition_matched,
            "researchLauncherFlagsEligible": ffn_flags_eligible,
        })),
        "ffnCompensation": ffn_compensation.as_ref().map(|c| json!({
            "path": req.ffn_compensation_path,
            "fileBytes": c.file_bytes,
            "sha256": c.sha256,
            "siteCount": 1 + c.additional.len(),
            "compactedPlanSha256": c.plan_sha256,
            "pinnedRuntimeSupportsFormat": recovery_supported,
            "changedPrefixDriftRecoveryQualified": false,
            "factorPayloadBytes": c.factor_payload_bytes,
            "sourceAdapterSha256": c.geometry.adapter_sha256,
            "sourceAdapterScaleBits": c.geometry.adapter_scale_bits,
            "plannedPrimaryScaleBits": primary_scale_bits,
            "requiredRequestScaleBits": c.geometry.adapter_scale_bits,
            "behaviorQualified": false,
            "performanceQualified": false,
        })),
        "steering": steering_inspection,
        "interference": {
            "overlappingTargetCount": overlap.overlapping_targets.len(),
            "pairwiseComparisonCount": overlap.pairwise_interference.len(),
            "highInterferenceCount": overlap.high_interference_sites.len(),
            "maxObservedOverlap": overlap.max_observed_overlap,
            "highInterferenceSites": overlap.high_interference_sites,
        },
        "memoryLedger": {
            "primaryLoraFileBytes": primary_file_bytes,
            "primaryLoraDenseFactorBytes": primary_dense_bytes,
            "primaryLoraCompactedFactorBytes": primary_compacted_bytes,
            "extraLoraFileBytes": extra_file_bytes,
            "extraLoraDenseFactorBytes": extra_dense_bytes,
            "extraLoraCompactedFactorBytes": extra_compacted_bytes,
            "totalLoraFileBytes": total_lora_file_bytes,
            "totalLoraDenseFactorBytes": total_lora_dense_bytes,
            "totalLoraCompactedFactorBytes": total_lora_compacted_bytes,
            "sparseACompactedSavingsBytes": total_sparse_a_savings_bytes,
            "scratchHeadroomBytes": scratch_headroom_bytes,
            "grossOmittedFfnBytes": gross_omitted_ffn_bytes,
            "plannedFfnRecoveryFactorBytes": planned_ffn_factor_bytes,
            "compensationFactorBytes": effective_comp_factor_bytes,
            "compensationArtifactFactorBytes": compensation_artifact_factor_bytes,
            "compactedFfnNetRamSavingsBytes": compacted_ffn_net_ram_savings_bytes,
            "steeringArtifactBytes": steering_bytes,
            "steeringReserveDeltaBytes": 0,
            "denseMemoryDeltaBytes": dense_memory_delta_bytes,
            "calibratedMemoryDeltaBytes": calibrated_memory_delta_bytes,
            "calibratedMemoryDeltaMiB": bytes_to_mib(calibrated_memory_delta_bytes.unsigned_abs()),
        },
        "recommendedLauncherFlags": recommended_flags,
        "requiredChatRequestOverrides": if stack_flags_eligible {
            primary_scale.filter(|_| req.primary_path.is_some())
                .map_or_else(|| json!({}), |scale| json!({"daisyrose_scale": f64::from(scale)}))
        } else { Value::Null },
        "optionalOptimizationFlags": optional_flags,
    }))
}

/// Audits, orthogonalizes or plans adapters, or changes the local Windows selection.
///
/// # Errors
/// Rejects malformed requests, invalid GGUF adapters, out-of-range parameters, path violations,
/// and I/O failures.
pub fn run(value: Value) -> Result<Value> {
    let request: Request = serde_json::from_value(value)
        .map_err(|err| format!("Invalid adapter-stack request: {err}"))?;
    match request {
        Request::Audit(req) => run_audit(&req),
        Request::Orthogonalize(req) => run_orthogonalize(&req),
        Request::Plan(req) => run_plan(&req),
        #[cfg(windows)]
        Request::Activate(req) => installed::activate(req),
        #[cfg(windows)]
        Request::Deactivate(req) => installed::deactivate(req),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_test_adapter(
        path: &Path,
        dtype: ExportDtype,
        alpha: f32,
        pairs: &[ExportTensorPair],
    ) -> Result<String> {
        let written = write_lora_gguf(path, dtype, alpha, &[], pairs)?;
        Ok(written.sha256)
    }

    #[test]
    fn audit_detects_envelopes_sparse_a_savings_and_high_interference() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-AdapterStack-Audit")?;
        let p0 = scratch.join("primary.gguf");
        let p1 = scratch.join("secondary.gguf");
        let p2 = scratch.join("gate.gguf");
        let p3 = scratch.join("ssm.gguf");

        // Primary: NpuFriendly, sparse A (only 2 of 64 entries nonzero -> 12 bytes < 128 dense F16 bytes).
        let mut sparse_a = vec![0.0_f32; 64];
        sparse_a[0] = 1.0;
        sparse_a[33] = 0.5;
        write_test_adapter(
            &p0,
            ExportDtype::F16,
            2.0,
            &[ExportTensorPair {
                gguf_base_name: "blk.0.ffn_down.weight".to_owned(),
                in_features: 32,
                out_features: 8,
                rank: 2,
                lora_a_f32: sparse_a,
                lora_b_f32: vec![
                    1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
            }],
        )?;

        // Secondary: high B overlap with primary on blk.0.ffn_down.weight, dense A (all nonzero -> not sparse-compacted).
        let dense_a = vec![0.25_f32; 32];
        write_test_adapter(
            &p1,
            ExportDtype::F16,
            1.0,
            &[
                ExportTensorPair {
                    gguf_base_name: "blk.0.ffn_down.weight".to_owned(),
                    in_features: 32,
                    out_features: 8,
                    rank: 1,
                    lora_a_f32: dense_a,
                    lora_b_f32: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                },
                ExportTensorPair {
                    gguf_base_name: "blk.3.attn_output.weight".to_owned(),
                    in_features: 16,
                    out_features: 8,
                    rank: 1,
                    lora_a_f32: vec![0.5; 16],
                    lora_b_f32: vec![0.5; 8],
                },
            ],
        )?;

        // Adapter 2: AnyLinear (has ffn_gate -> not NpuFriendly).
        write_test_adapter(
            &p2,
            ExportDtype::F32,
            1.0,
            &[ExportTensorPair {
                gguf_base_name: "blk.0.ffn_gate.weight".to_owned(),
                in_features: 16,
                out_features: 32,
                rank: 1,
                lora_a_f32: vec![0.1; 16],
                lora_b_f32: vec![0.1; 32],
            }],
        )?;

        // Adapter 3: NonStandard (has ssm_out and output).
        write_test_adapter(
            &p3,
            ExportDtype::F16,
            1.0,
            &[
                ExportTensorPair {
                    gguf_base_name: "blk.0.ssm_out.weight".to_owned(),
                    in_features: 16,
                    out_features: 8,
                    rank: 1,
                    lora_a_f32: vec![0.1; 16],
                    lora_b_f32: vec![0.1; 8],
                },
                ExportTensorPair {
                    gguf_base_name: "output.weight".to_owned(),
                    in_features: 8,
                    out_features: 16,
                    rank: 1,
                    lora_a_f32: vec![0.1; 8],
                    lora_b_f32: vec![0.1; 16],
                },
            ],
        )?;

        let out = run(json!({
            "operation": "audit",
            "adapters": [&p0, &p1, &p2, &p3],
            "json": true,
        }))?;
        assert_eq!(out["adapterCount"], 4);
        assert_eq!(out["allNpuFriendly"], false);
        assert_eq!(out["allAnyLinear"], false);
        assert_eq!(out["adapters"][0]["envelope"]["npuFriendly"], true);
        assert_eq!(out["adapters"][0]["sparseACompactedTargets"], 1);
        assert_eq!(out["adapters"][0]["sparseASavingsBytes"], 128 - 12);
        assert_eq!(out["adapters"][1]["sparseACompactedTargets"], 0);
        assert_eq!(out["adapters"][2]["envelope"]["npuFriendly"], false);
        assert_eq!(out["adapters"][2]["envelope"]["anyLinear"], true);
        assert_eq!(out["adapters"][2]["envelope"]["hasFfnGateOrUp"], true);
        assert_eq!(out["adapters"][3]["envelope"]["anyLinear"], false);
        assert_eq!(out["adapters"][3]["envelope"]["hasSsmOut"], true);
        assert_eq!(out["adapters"][3]["envelope"]["hasOutput"], true);
        assert_eq!(out["overlappingTargetCount"], 1);
        assert_eq!(out["highInterferenceCount"], 1);
        let b_ov = out["highInterferenceSites"][0]["bFrobeniusOverlap"]
            .as_f64()
            .ok_or("Missing bFrobeniusOverlap")?;
        assert!(b_ov > 0.25);

        // Single-adapter audit works; 0 or 5 adapters are rejected.
        let single = run(json!({
            "operation": "audit",
            "adapters": [&p0],
        }))?;
        assert_eq!(single["adapterCount"], 1);
        assert_eq!(single["overlappingTargetCount"], 0);
        assert!(run(json!({"operation": "audit", "adapters": []})).is_err());
        assert!(run(json!({"operation": "audit", "adapters": [&p0, &p1, &p2, &p3, &p0]})).is_err());
        Ok(())
    }

    #[test]
    fn orthogonalize_projects_b_onto_complement_and_preserves_untouched_targets() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-AdapterStack-Ortho")?;
        let primary_path = scratch.join("primary.gguf");
        let secondary_path = scratch.join("secondary.gguf");
        let out_f32_path = scratch.join("ortho-f32.gguf");
        let out_half_path = scratch.join("ortho-half.gguf");
        let out_f16_path = scratch.join("ortho-f16.gguf");

        // Primary rank-2 with a collinear second column to exercise MGS rank-deficiency filtering.
        // B_1 col0 = [1, 0, 0, 0, 0, 0], col1 = [2, 0, 0, 0, 0, 0] (collinear!)
        // A_1 uses even input indices so A-subspace overlap with secondary's odd indices is 0.
        write_test_adapter(
            &primary_path,
            ExportDtype::F32,
            2.0,
            &[ExportTensorPair {
                gguf_base_name: "blk.0.ffn_down.weight".to_owned(),
                in_features: 8,
                out_features: 6,
                rank: 2,
                lora_a_f32: vec![
                    1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0,
                ],
                lora_b_f32: vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }],
        )?;

        // Secondary has one overlapping target (blk.0.ffn_down) and one untouched target (blk.3.attn_k).
        // Overlapping B_2 col0 = [3, 4, 0, 0, 0, 0] -> component along e_0 is 3, orthogonal is [0, 4, 0, ...].
        // Retained energy ratio = 16 / 25 = 0.64.
        let untouched_a = vec![0.125_f32; 8];
        let untouched_b = vec![0.25_f32, -0.5, 0.75, -1.0];
        write_test_adapter(
            &secondary_path,
            ExportDtype::F32,
            4.0,
            &[
                ExportTensorPair {
                    gguf_base_name: "blk.0.ffn_down.weight".to_owned(),
                    in_features: 8,
                    out_features: 6,
                    rank: 1,
                    lora_a_f32: vec![0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5],
                    lora_b_f32: vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
                },
                ExportTensorPair {
                    gguf_base_name: "blk.3.attn_k.weight".to_owned(),
                    in_features: 8,
                    out_features: 4,
                    rank: 1,
                    lora_a_f32: untouched_a.clone(),
                    lora_b_f32: untouched_b.clone(),
                },
            ],
        )?;

        let res = run(json!({
            "operation": "orthogonalize",
            "primaryPath": &primary_path,
            "secondaryPath": &secondary_path,
            "outputPath": &out_f32_path,
        }))?;
        assert_eq!(res["published"], true);
        assert_eq!(res["dtype"], "f32");
        assert_eq!(res["alpha"], 4.0);
        assert_eq!(res["strength"], 1.0);
        assert_eq!(res["overlappingTargetCount"], 1);
        assert_eq!(res["untouchedTargetCount"], 1);
        let pre_ov = res["meanPreFrobeniusOverlap"]
            .as_f64()
            .ok_or("Missing pre overlap")?;
        let post_ov = res["meanPostFrobeniusOverlap"]
            .as_f64()
            .ok_or("Missing post overlap")?;
        let ret_ov = res["overlappingRetainedEnergyRatio"]
            .as_f64()
            .ok_or("Missing retained energy")?;
        assert!((pre_ov - 0.6).abs() < 1e-6);
        assert!(post_ov < 1e-6);
        assert!((ret_ov - 0.64).abs() < 1e-6);

        // Verify untouched target preserved verbatim and audit agrees on post-overlap.
        let parsed_out = parse_lora_adapter_gguf(&out_f32_path, "out")?;
        let untouched_out = parsed_out
            .targets
            .iter()
            .find(|t| t.base_name == "blk.3.attn_k.weight")
            .ok_or("Missing untouched target")?;
        assert_eq!(untouched_out.lora_a_f32, untouched_a);
        assert_eq!(untouched_out.lora_b_f32, untouched_b);

        let reaudit = run(json!({
            "operation": "audit",
            "adapters": [&primary_path, &out_f32_path],
        }))?;
        assert_eq!(reaudit["highInterferenceCount"], 0);
        assert!(
            reaudit["pairwiseInterference"][0]["bFrobeniusOverlap"]
                .as_f64()
                .ok_or("Missing reaudit bFrobeniusOverlap")?
                < 1e-6
        );

        // Partial strength = 0.5 reduces e_0 component from 3.0 to 1.5 -> [1.5, 4.0, 0, ...].
        let res_half = run(json!({
            "operation": "orthogonalize",
            "primaryPath": &primary_path,
            "secondaryPath": &secondary_path,
            "outputPath": &out_half_path,
            "strength": 0.5,
        }))?;
        let half_ret = res_half["overlappingRetainedEnergyRatio"]
            .as_f64()
            .ok_or("Missing half retained")?;
        assert!((half_ret - (18.25 / 25.0)).abs() < 1e-6);

        // F16 secondary writes F16 output matching secondary dtype.
        let sec_f16 = scratch.join("secondary-f16.gguf");
        write_test_adapter(
            &sec_f16,
            ExportDtype::F16,
            2.0,
            &[ExportTensorPair {
                gguf_base_name: "blk.0.ffn_down.weight".to_owned(),
                in_features: 8,
                out_features: 6,
                rank: 1,
                lora_a_f32: vec![0.5; 8],
                lora_b_f32: vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
            }],
        )?;
        let res_f16 = run(json!({
            "operation": "orthogonalize",
            "primaryPath": &primary_path,
            "secondaryPath": &sec_f16,
            "outputPath": &out_f16_path,
        }))?;
        assert_eq!(res_f16["dtype"], "f16");
        assert!(res_f16["meanPostFrobeniusOverlap"].as_f64().unwrap_or(1.0) < 1e-3);
        Ok(())
    }

    #[test]
    fn plan_computes_calibrated_memory_ledger_and_recommended_flags() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-AdapterStack-Plan")?;
        let data_dir = scratch.join("data");
        fs::create_dir(&data_dir).map_err(|err| err.to_string())?;
        let primary = scratch.join("primary.gguf");
        let extra = scratch.join("extra.gguf");
        let ffn_plan = scratch.join("compacted-ffn.json");
        let steering = scratch.join("steering.bin");

        // Primary: sparse A (1 nonzero out of 128 F16 elements = 256 dense A bytes -> 6 sparse bytes -> 250 savings).
        let mut a0 = vec![0.0_f32; 128];
        a0[5] = 1.0;
        write_test_adapter(
            &primary,
            ExportDtype::F16,
            1.0,
            &[ExportTensorPair {
                gguf_base_name: "blk.0.ffn_down.weight".to_owned(),
                in_features: 128,
                out_features: 8,
                rank: 1,
                lora_a_f32: a0,
                lora_b_f32: vec![0.5; 8],
            }],
        )?;
        write_test_adapter(
            &extra,
            ExportDtype::F16,
            1.0,
            &[ExportTensorPair {
                gguf_base_name: "blk.3.attn_output.weight".to_owned(),
                in_features: 16,
                out_features: 8,
                rank: 1,
                lora_a_f32: vec![0.5; 16],
                lora_b_f32: vec![0.5; 8],
            }],
        )?;

        // Compacted FFN plan: 1 layer, 3 omitted groups, PQ2_0 -> gross = 3 * 5120 * 1024 * 3 / 128 * 34 = 12_533_760 bytes.
        fs::write(
            &ffn_plan,
            serde_json::to_vec(&json!({
                "schemaVersion": 1,
                "weightRepresentation": "PQ2_0",
                "sites": [{"layer": 15, "omittedGroups": [0, 8, 16], "recoveryRank": 16}]
            }))
            .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;

        // Valid v1 unit-norm steering binary (5120 * 4 = 20_480 bytes).
        let mut steer_bytes = Vec::with_capacity(20_480);
        steer_bytes.extend_from_slice(&1.0_f32.to_le_bytes());
        for _ in 1..5_120 {
            steer_bytes.extend_from_slice(&0.0_f32.to_le_bytes());
        }
        fs::write(&steering, &steer_bytes).map_err(|e| e.to_string())?;

        let plan = run(json!({
            "operation": "plan",
            "dataDirectory": &data_dir,
            "primaryPath": &primary,
            "extraPaths": [&extra],
            "compactedFfnPath": &ffn_plan,
            "steeringPath": &steering,
            "json": true,
        }))?;

        let ledger = &plan["memoryLedger"];
        assert_eq!(ledger["sparseACompactedSavingsBytes"], 250);
        assert_eq!(
            ledger["scratchHeadroomBytes"],
            DAISYROSE_SCRATCH_HEADROOM_BYTES
        );
        assert_eq!(ledger["grossOmittedFfnBytes"], 12_533_760);
        assert_eq!(ledger["compensationFactorBytes"], 655_360);
        assert_eq!(
            ledger["compactedFfnNetRamSavingsBytes"],
            12_533_760 - 655_360
        );
        assert_eq!(ledger["compensationArtifactFactorBytes"], 0);
        assert_eq!(plan["compactedFfn"]["runtimeFactorInventoryMatched"], false);
        assert_eq!(ledger["steeringArtifactBytes"], 20_480);

        let expected_compacted_delta = i64::try_from(
            ledger["totalLoraFileBytes"].as_u64().ok_or("missing")? - 250
                + DAISYROSE_SCRATCH_HEADROOM_BYTES,
        )
        .map_err(|e| e.to_string())?
            + 655_360
            - 12_533_760;
        assert_eq!(
            ledger["calibratedMemoryDeltaBytes"],
            expected_compacted_delta
        );

        let flags = plan["recommendedLauncherFlags"]
            .as_array()
            .ok_or("Missing recommendedLauncherFlags")?;
        // Synthetic adapter dimensions are intentionally not valid for the
        // active base. Retain their ledger but don't recommend launching.
        assert_eq!(plan["launcherAdapterStackEligible"], false);
        assert!(!flags.iter().any(|f| f == "--daisyrose-lora"));
        assert!(!flags.iter().any(|f| f == "--extra-lora"));
        assert!(!flags.iter().any(|f| f == "--compacted-ffn-plan"));
        assert!(!flags.iter().any(|f| f == "--ffn-compensation"));
        assert!(flags.iter().any(|f| f == "--residual-direction"));
        Ok(())
    }

    #[test]
    fn plan_without_primary_explicitly_disables_automatic_attachment() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-Stack-NoPrimary")?;
        let data = scratch.join("data");
        fs::create_dir(&data).map_err(|err| err.to_string())?;
        let result = run(json!({"operation":"plan","dataDirectory":data}))?;
        assert_eq!(result["launcherAdapterStackEligible"], true);
        assert_eq!(
            result["recommendedLauncherFlags"],
            json!(["--no-daisyrose-lora"])
        );
        assert_eq!(result["memoryLedger"]["primaryLoraFileBytes"], 0);
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn plan_reuses_explicit_adapter_verifier_for_extra_only_stack() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-Stack-ExtraOnly")?;
        let data = scratch.join("data");
        fs::create_dir(&data).map_err(|err| err.to_string())?;
        let extra_path = scratch.join("extra.gguf");
        write_test_adapter(
            &extra_path,
            ExportDtype::F16,
            1.0,
            &[ExportTensorPair {
                gguf_base_name: "blk.0.ffn_down.weight".into(),
                in_features: 17_408,
                out_features: 5_120,
                rank: 1,
                lora_a_f32: vec![0.5; 17_408],
                lora_b_f32: vec![0.5; 5_120],
            }],
        )?;
        let result =
            run(json!({"operation":"plan","dataDirectory":data,"extraPaths":[extra_path]}))?;
        assert_eq!(result["launcherAdapterStackEligible"], true);
        assert_eq!(
            result["recommendedLauncherFlags"],
            json!([
                "--no-daisyrose-lora",
                "--extra-lora",
                extra_path.display().to_string()
            ])
        );
        assert_eq!(result["memoryLedger"]["primaryLoraFileBytes"], 0);
        assert_eq!(result["requiredChatRequestOverrides"], json!({}));
        let primary = run(json!({"operation":"plan","dataDirectory":data,
            "primaryPath":extra_path,"primaryScaleBits":"3f000000"}))?;
        let repeated = run(json!({"operation":"plan","dataDirectory":data,
            "primaryPath":extra_path,"extraPaths":[extra_path]}))?;
        assert_eq!(repeated["launcherAdapterStackEligible"], false);
        assert_eq!(repeated["recommendedLauncherFlags"], json!([]));
        assert_eq!(
            primary["requiredChatRequestOverrides"],
            json!({"daisyrose_scale":0.5})
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn generated_primary_pins_output_and_preserves_prior_selection_or_opt_out() -> Result<()> {
        use bonsai_cpu_policy::{Bonsai25Variant, chat_startup::weight_edits};
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-GeneratedPrimary")?;
        let data = scratch.path();
        let primary = data.join("primary.gguf");
        let digest = write_test_adapter(
            &primary,
            ExportDtype::F16,
            1.0,
            &[ExportTensorPair {
                gguf_base_name: "blk.0.ffn_down.weight".into(),
                in_features: 17_408,
                out_features: 5_120,
                rank: 1,
                lora_a_f32: vec![0.5; 17_408],
                lora_b_f32: vec![0.5; 5_120],
            }],
        )?;
        let path = weight_edits::selection_path(data, Bonsai25Variant::Pq2);
        let read = || fs::read(&path).map_err(|err| err.to_string());
        assert!(activate_primary(data, &primary, &"0".repeat(64), false).is_err());
        assert!(!path.exists());
        let installed = activate_primary(data, &primary, &digest, false)?;
        assert_eq!(installed["activated"], true);
        assert_eq!(installed["stack"]["primary"]["sha256"], digest);
        let saved = read()?;
        let repeated = activate_primary(data, &primary, &digest, false)?;
        assert_eq!(repeated["activated"], false);
        assert_eq!(repeated["reason"], "selection-exists");
        assert_eq!(read()?, saved);
        run(json!({"operation":"deactivate","dataDirectory":data}))?;
        let cleared = read()?;
        assert_eq!(
            activate_primary(data, &primary, &digest, false)?["activated"],
            false
        );
        assert!(activate_primary(data, &primary, &"0".repeat(64), true).is_err());
        assert_eq!(read()?, cleared);
        assert_eq!(
            activate_primary(data, &primary, &digest, true)?["activated"],
            true
        );
        assert_ne!(read()?, cleared);
        Ok(())
    }

    #[test]
    fn compacted_plan_recomputes_zero_rank_mixed_and_receipt_geometry() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-Stack-Compaction")?;
        let path = scratch.join("compacted.json");
        let write = |value: &Value| -> Result<()> {
            let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
            fs::write(&path, bytes).map_err(|error| error.to_string())
        };
        let mixed = json!({
            "schemaVersion": 1,
            "weightRepresentation": "PQ2_0",
            "sites": [
                {"layer": 0, "omittedGroups": [0], "recoveryRank": 0},
                {"layer": 1, "omittedGroups": [1, 2], "recoveryRank": 4}
            ]
        });
        write(&mixed)?;
        let expected = summarize_compacted_ffn(&path)?;
        assert_eq!(expected.site_count, 2);
        assert_eq!(expected.omitted_group_count, 3);
        assert_eq!(expected.planned_recovery_factor_bytes, 4 * 2 * 5_120 * 4);
        assert_eq!(expected.gross_omitted_packed_payload_bytes, 12_533_760);

        let mut invalid = mixed.clone();
        invalid["sites"][0]["omittedGroups"] = json!([17]);
        write(&invalid)?;
        assert!(summarize_compacted_ffn(&path).is_err());
        invalid["sites"][0]["omittedGroups"] = json!([1, 1]);
        write(&invalid)?;
        assert!(summarize_compacted_ffn(&path).is_err());

        let receipt = crate::ffn_plan::run(mixed)?;
        write(&receipt)?;
        let recomputed = summarize_compacted_ffn(&path)?;
        assert_eq!(
            recomputed.planned_net_savings_bytes,
            expected.planned_net_savings_bytes
        );
        let mut forged = receipt.clone();
        forged["layers"] = json!([]);
        write(&forged)?;
        assert!(summarize_compacted_ffn(&path).is_err());
        let mut forged = receipt.clone();
        forged["sites"][0]["omitted_groups"] = json!([1]);
        write(&forged)?;
        assert!(summarize_compacted_ffn(&path).is_err());
        let mut forged = receipt.clone();
        forged["aggregate"]["grossOmittedPackedPayloadBytes"] = json!(u64::MAX);
        write(&forged)?;
        assert!(summarize_compacted_ffn(&path).is_err());

        let mut selected = receipt["sites"].as_array().ok_or("Missing sites")?.clone();
        selected.push(json!({"layer": 2, "omittedGroups": [], "recoveryRank": 0}));
        let mut selection_receipt = json!({
            "schemaVersion": 2,
            "weightRepresentation": "PQ2_0",
            "selectedFfnSites": selected,
            "aggregate": receipt["aggregate"],
        });
        write(&selection_receipt)?;
        let recomputed = summarize_compacted_ffn(&path)?;
        assert_eq!(recomputed.site_count, expected.site_count);
        selection_receipt["selectedFfnSites"][2]["layer"] = json!(1);
        write(&selection_receipt)?;
        assert!(summarize_compacted_ffn(&path).is_err());
        Ok(())
    }

    #[test]
    fn omission_launch_pins_the_planned_representation() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-Stack-Omission")?;
        let path = scratch.join("omission.json");
        for (representation, variant) in [("PQ2_0", "pq2"), ("Bonsai-2.5-PTQ1_0", "ptq1")] {
            let plan = json!({"schemaVersion":1,"weightRepresentation":representation,
                "sites":[{"layer":15,"omittedGroups":[0],"recoveryRank":0}]});
            fs::write(&path, plan.to_string()).map_err(|err| err.to_string())?;
            let result = run(json!({"operation":"plan","dataDirectory":scratch.path(),
                "compactedFfnPath":path}))?;
            assert_eq!(
                result["recommendedLauncherFlags"],
                json!([
                    "--no-daisyrose-lora",
                    "--bonsai-2-5",
                    variant,
                    "--compacted-ffn-plan",
                    path
                ])
            );
            assert_eq!(result["requiredChatRequestOverrides"], json!({}));
        }
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_len(bonsai_artifacts::MAX_COMPACTED_FFN_PLAN_BYTES + 1))
            .map_err(|err| err.to_string())?;
        assert!(summarize_compacted_ffn(&path).is_err_and(|err| err.contains("length")));
        Ok(())
    }

    #[test]
    fn recovery_composition_requires_exact_primary_scale_and_one_site() -> Result<()> {
        let scratch = crate::bounded_input::ScratchDir::new("Bonsai-Stack-Recovery")?;
        let path = scratch.join("compacted.json");
        fs::write(
            &path,
            serde_json::to_vec(&json!({
                "schemaVersion":1,"weightRepresentation":"PQ2_0",
                "sites":[{"layer":15,"omittedGroups":[0,8,16],"recoveryRank":4}]
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        let mut plan = summarize_compacted_ffn(&path)?;
        let digest = "a".repeat(64);
        let mut recovery = FfnCompensationSummary {
            file_bytes: 1,
            sha256: "b".repeat(64),
            plan_sha256: None,
            additional: vec![],
            factor_payload_bytes: 4 * 2 * 5_120 * 4,
            geometry: crate::ffn_surrogate::RecoveryGeometry {
                representation: crate::ffn_plan::Representation::Pq2,
                layer: 15,
                omitted_groups: vec![0, 8, 16],
                rank: 4,
                adapter_sha256: Some(digest.clone()),
                adapter_scale_bits: "3f800000".into(),
            },
        };
        let matches = |p: &CompactedFfnSummary, r: &FfnCompensationSummary, sha, bits, count| {
            recovery_composition_matches(p, r, sha, bits, count)
        };
        assert!(match_recovery(Some(&plan), Some(&recovery))?);
        assert!(matches(
            &plan,
            &recovery,
            Some(digest.as_str()),
            Some("3f800000"),
            0
        ));
        assert!(!matches(&plan, &recovery, Some(digest.as_str()), None, 0));
        assert!(!matches(
            &plan,
            &recovery,
            Some(digest.as_str()),
            Some("00000000"),
            0
        ));
        assert!(!matches(&plan, &recovery, None, Some("3f800000"), 0));
        assert!(!matches(
            &plan,
            &recovery,
            Some(digest.as_str()),
            Some("3f800000"),
            1
        ));
        plan.site_count = 2;
        assert!(!matches(
            &plan,
            &recovery,
            Some(digest.as_str()),
            Some("3f800000"),
            0
        ));
        plan.site_count = 1;
        recovery.geometry.adapter_sha256 = None;
        recovery.geometry.adapter_scale_bits = "00000000".into();
        assert!(matches(&plan, &recovery, None, Some("00000000"), 0));
        Ok(())
    }
}
