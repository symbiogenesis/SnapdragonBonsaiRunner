//! GGUF admission shared by speech adapter authoring and mixed ASR provisioning.

use std::{fs::File, path::Path};

use bonsai_gguf::{IndexPolicy, IndexValue, MetadataValue, ParsedIndex};

use crate::Result;

const MAX_GGUF_BYTES: u64 = 32 * 1024 * 1024 * 1024;
pub(super) const MAX_GGUF_METADATA_BUDGET: usize = 128 * 1024 * 1024;

pub(super) fn asr_semantic_metadata(key: &str) -> bool {
    key == "general.architecture" || key.starts_with("stt.") || key.starts_with("tokenizer.")
}

pub(super) fn check_asr_recovery_geometry(
    base: &ParsedIndex,
    base_len: u64,
    tuned: &ParsedIndex,
    tuned_len: u64,
) -> Result<()> {
    // Same tensor and runtime-metadata inventory, not just the selected
    // projection. Different token IDs or encoder topology cannot be recovered
    // by a decoder LoRA. Retain arrays instead of comparing skipped lengths.
    if base.version != 3
        || tuned.version != 3
        || base_len >= tuned_len
        || base.tensors.is_empty()
        || base.tensors.len() != tuned.tensors.len()
        || base.tensors.iter().any(|(name, tensor)| {
            tuned.tensors.get(name).is_none_or(|expected| {
                tensor.dimensions != expected.dimensions
                    || tensor.bytes > expected.bytes
                    || (tensor.type_id != expected.type_id
                        && !(is_asr_lora_eligible(name)
                            && tensor.dimensions.len() == 2
                            && tensor.dimensions[0].is_multiple_of(256)
                            && matches!(tensor.type_id, 12 | 14)
                            && expected.type_id == 8))
            })
        })
        || !base.tensors.iter().any(|(name, tensor)| {
            is_asr_lora_eligible(name)
                && matches!(tensor.type_id, 12 | 14)
                && tuned
                    .tensors
                    .get(name)
                    .is_some_and(|expected| expected.type_id == 8 && tensor.bytes < expected.bytes)
        })
        || base
            .metadata
            .iter()
            .filter(|(key, _)| asr_semantic_metadata(key))
            .any(|(key, value)| {
                matches!(value, IndexValue::SkippedArray { .. })
                    || tuned.metadata.get(key) != Some(value)
            })
        || tuned
            .metadata
            .keys()
            .filter(|key| asr_semantic_metadata(key))
            .any(|key| !base.metadata.contains_key(key))
    {
        return Err("ASR recovery requires a smaller Q4_K/Q6_K decoder representation of the same reference tensor geometry and runtime metadata.".into());
    }
    Ok(())
}

pub(super) fn is_asr_lora_eligible(name: &str) -> bool {
    if name == "dec.token_embd.weight" {
        return true;
    }
    let Some(rest) = name.strip_prefix("dec.blocks.") else {
        return false;
    };
    let Some((layer_str, suffix)) = rest.split_once('.') else {
        return false;
    };
    if !canonical_layer_index(layer_str) {
        return false;
    }
    matches!(
        suffix,
        "attn.q.weight"
            | "attn.k.weight"
            | "attn.v.weight"
            | "attn.o.weight"
            | "ffn.gate.weight"
            | "ffn.up.weight"
            | "ffn.down.weight"
    )
}

pub(super) fn canonical_layer_index(layer: &str) -> bool {
    !layer.is_empty()
        && (layer == "0" || !layer.starts_with('0'))
        && layer.bytes().all(|byte| byte.is_ascii_digit())
        && layer.parse::<usize>().is_ok()
}

pub(super) const fn stock_gguf_policy() -> IndexPolicy<'static> {
    IndexPolicy {
        allow_v2: true,
        allow_zero_tensors: true,
        allow_zero_metadata: true,
        max_file_bytes: MAX_GGUF_BYTES,
        max_tensors: 131_072,
        max_metadata: 131_072,
        metadata_budget: MAX_GGUF_METADATA_BUDGET,
        max_key_bytes: 65_536,
        max_string_bytes: 16 * 1024 * 1024,
        max_array_string_bytes: 16 * 1024 * 1024,
        max_retained_string_array_bytes: Some(64 * 1024 * 1024),
        max_array_items: 1_000_000,
        max_alignment: 1_048_576,
        allow_positive_i32_alignment: true,
        reject_nonfinite_floats: false,
        reject_interior_nul_keys: true,
        reject_interior_nul_strings: false,
        kv_overhead_bytes: 0,
        string_overhead_bytes: 0,
        tensor_overhead_bytes: 0,
        charge_string_array_slots: false,
        charge_skipped_scalar_arrays: false,
        prism_dialect: false,
        allowed_tensor_types: None,
        retain_string_array: |_| false,
        retain_scalar_array: |_, _| false,
    }
}

pub(super) fn open_gguf_and_index(
    path: &Path,
    label: &str,
    retain_asr_metadata: bool,
) -> Result<(File, u64, ParsedIndex)> {
    if !path.is_absolute() {
        return Err(format!("{label} must be expanded and absolute."));
    }
    bonsai_artifacts::validate_external_path(path).map_err(|err| err.to_string())?;
    let mut file = crate::bounded_input::open_sequential_file(path)?;
    let len = file.metadata().map_err(|err| err.to_string())?.len();
    if len > MAX_GGUF_BYTES {
        return Err(format!("{label} exceeds {MAX_GGUF_BYTES} bytes."));
    }
    let mut policy = stock_gguf_policy();
    if retain_asr_metadata {
        policy.retain_string_array = asr_semantic_metadata;
        policy.retain_scalar_array = |key, _| asr_semantic_metadata(key);
    }
    let index = bonsai_gguf::read_index(&mut file, len, &policy).map_err(|err| err.to_string())?;
    Ok((file, len, index))
}

pub(super) fn metadata_architecture(index: &ParsedIndex) -> Option<String> {
    match index.metadata.get("general.architecture") {
        Some(IndexValue::Metadata(MetadataValue::String(arch))) => Some(arch.clone()),
        _ => None,
    }
}
