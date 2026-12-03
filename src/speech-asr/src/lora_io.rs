//! Pure-Rust loader and validator for `bonsai-speech-lora-v1` ASR `LoRA` JSON artifacts.
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::{self, Read as _},
    path::Path,
};

use serde_json::Value;

use crate::lora::{AsrLoraAdapter, AsrLoraDownStorage, AsrLoraProjectionPatch, SparseLoraRow};

const SCHEMA_VERSION: u64 = 1;
const ARTIFACT_KIND: &str = "bonsai-speech-lora-v1";
const EXPECTED_TARGET: &str = "asr";
const MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_RANK: usize = 256;

fn invalid_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn invalid_data(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[expect(
    clippy::as_conversions,
    reason = "Checked finite f64 JSON number narrows cleanly to finite f32."
)]
fn f64_to_f32_checked(value: f64, label: &str) -> io::Result<f32> {
    if !value.is_finite() {
        return Err(invalid_data(&format!("{label} must be finite.")));
    }
    let narrowed = value as f32;
    if !narrowed.is_finite() {
        return Err(invalid_data(&format!("{label} overflows f32.")));
    }
    Ok(narrowed)
}

fn value_f32(value: &Value, label: &str) -> io::Result<f32> {
    let num = value
        .as_f64()
        .ok_or_else(|| invalid_data(&format!("{label} must be a finite JSON number.")))?;
    f64_to_f32_checked(num, label)
}

fn value_usize(value: &Value, label: &str) -> io::Result<usize> {
    let raw = value
        .as_u64()
        .ok_or_else(|| invalid_data(&format!("{label} must be a non-negative integer.")))?;
    usize::try_from(raw).map_err(|_| invalid_data(&format!("{label} exceeds usize bounds.")))
}

fn value_u16(value: &Value, label: &str) -> io::Result<u16> {
    let raw = value
        .as_u64()
        .ok_or_else(|| invalid_data(&format!("{label} must be a u16 integer.")))?;
    u16::try_from(raw).map_err(|_| invalid_data(&format!("{label} exceeds u16 bounds.")))
}

fn parse_f32_vec(value: &Value, label: &str) -> io::Result<Vec<f32>> {
    let arr = value
        .as_array()
        .ok_or_else(|| invalid_data(&format!("{label} must be a JSON array.")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(value_f32(item, label)?);
    }
    Ok(out)
}

fn validate_object_keys(
    obj: &serde_json::Map<String, Value>,
    allowed: &[&str],
    context: &str,
) -> io::Result<()> {
    for key in obj.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid_data(&format!(
                "Unexpected field '{key}' in {context}."
            )));
        }
    }
    Ok(())
}

fn require_field<'a>(
    obj: &'a serde_json::Map<String, Value>,
    key: &str,
    context: &str,
) -> io::Result<&'a Value> {
    obj.get(key)
        .ok_or_else(|| invalid_data(&format!("Missing '{key}' in {context}.")))
}

fn validate_site_name(site: &str) -> io::Result<()> {
    if site.trim().is_empty()
        || site.len() > 256
        || site.chars().any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return Err(invalid_input("Invalid speech LoRA site name."));
    }
    Ok(())
}

fn parse_lora_a(value: &Value, in_dim: usize, rank: usize) -> io::Result<AsrLoraDownStorage> {
    let obj = value
        .as_object()
        .ok_or_else(|| invalid_data("loraA must be a JSON object."))?;
    let format = require_field(obj, "format", "loraA")?
        .as_str()
        .ok_or_else(|| invalid_data("loraA.format must be a string."))?;
    match format {
        "dense" => {
            validate_object_keys(obj, &["format", "values"], "dense loraA")?;
            let values =
                parse_f32_vec(require_field(obj, "values", "dense loraA")?, "loraA.values")?;
            let expected = rank
                .checked_mul(in_dim)
                .ok_or_else(|| invalid_input("Dense loraA dimensions overflowed."))?;
            if values.len() != expected {
                return Err(invalid_input(
                    "Dense loraA length does not match rank * inDim.",
                ));
            }
            Ok(AsrLoraDownStorage::Dense(values))
        }
        "sparse" => {
            validate_object_keys(obj, &["format", "rows"], "sparse loraA")?;
            let rows_val = require_field(obj, "rows", "sparse loraA")?
                .as_array()
                .ok_or_else(|| invalid_data("loraA.rows must be a JSON array."))?;
            if rows_val.len() != rank {
                return Err(invalid_input("Sparse loraA row count must equal rank."));
            }
            let mut rows = Vec::with_capacity(rank);
            for row_val in rows_val {
                let row_obj = row_val
                    .as_object()
                    .ok_or_else(|| invalid_data("Sparse loraA row must be a JSON object."))?;
                validate_object_keys(row_obj, &["indices", "values"], "sparse loraA row")?;
                let idx_arr = require_field(row_obj, "indices", "sparse loraA row")?
                    .as_array()
                    .ok_or_else(|| invalid_data("Sparse row indices must be a JSON array."))?;
                let mut indices = Vec::with_capacity(idx_arr.len());
                for item in idx_arr {
                    indices.push(value_u16(item, "sparse loraA index")?);
                }
                let values = parse_f32_vec(
                    require_field(row_obj, "values", "sparse loraA row")?,
                    "sparse loraA values",
                )?;
                let row = SparseLoraRow { indices, values };
                row.validate(in_dim)?;
                rows.push(row);
            }
            Ok(AsrLoraDownStorage::Sparse(rows))
        }
        _ => Err(invalid_data("Unsupported loraA format.")),
    }
}

fn parse_patch(site: &str, value: &Value) -> io::Result<AsrLoraProjectionPatch> {
    validate_site_name(site)?;
    let obj = value
        .as_object()
        .ok_or_else(|| invalid_data("LoRA patch must be a JSON object."))?;
    validate_object_keys(
        obj,
        &[
            "inDim",
            "outDim",
            "rank",
            "alphaOverRank",
            "scale",
            "loraA",
            "loraB",
        ],
        "LoRA patch",
    )?;
    let in_dim = value_usize(require_field(obj, "inDim", "LoRA patch")?, "inDim")?;
    let out_dim = value_usize(require_field(obj, "outDim", "LoRA patch")?, "outDim")?;
    let rank = value_usize(require_field(obj, "rank", "LoRA patch")?, "rank")?;
    if in_dim == 0 || out_dim == 0 || !(1..=MAX_RANK).contains(&rank) {
        return Err(invalid_input(
            "LoRA patch dimensions must be positive and rank in 1..=256.",
        ));
    }
    let alpha_over_rank = value_f32(
        require_field(obj, "alphaOverRank", "LoRA patch")?,
        "alphaOverRank",
    )?;
    let scale = value_f32(require_field(obj, "scale", "LoRA patch")?, "scale")?;
    if !(0.0_f32..=2.0_f32).contains(&scale) {
        return Err(invalid_input(
            "ASR LoRA scale must be finite and in 0.0..=2.0.",
        ));
    }
    let lora_a = parse_lora_a(require_field(obj, "loraA", "LoRA patch")?, in_dim, rank)?;
    let lora_b = parse_f32_vec(require_field(obj, "loraB", "LoRA patch")?, "loraB")?;
    let patch = AsrLoraProjectionPatch {
        in_dim,
        out_dim,
        rank,
        alpha_over_rank,
        scale,
        lora_a,
        lora_b,
    };
    patch.validate()?;
    Ok(patch)
}

fn parse_artifact_value(root: &Value) -> io::Result<AsrLoraAdapter> {
    let obj = root
        .as_object()
        .ok_or_else(|| invalid_data("Speech LoRA artifact must be a JSON object."))?;
    validate_object_keys(
        obj,
        &["schemaVersion", "kind", "target", "name", "patches"],
        "speech LoRA artifact",
    )?;
    let schema_version = require_field(obj, "schemaVersion", "speech LoRA artifact")?
        .as_u64()
        .ok_or_else(|| invalid_data("schemaVersion must be an integer."))?;
    if schema_version != SCHEMA_VERSION {
        return Err(invalid_data("Unsupported speech LoRA schemaVersion."));
    }
    let kind = require_field(obj, "kind", "speech LoRA artifact")?
        .as_str()
        .ok_or_else(|| invalid_data("kind must be a string."))?;
    if kind != ARTIFACT_KIND {
        return Err(invalid_data(
            "Speech LoRA artifact kind must be 'bonsai-speech-lora-v1'.",
        ));
    }
    let target = require_field(obj, "target", "speech LoRA artifact")?
        .as_str()
        .ok_or_else(|| invalid_data("target must be a string."))?;
    if target != EXPECTED_TARGET {
        return Err(invalid_data("ASR LoRA loader requires target 'asr'."));
    }
    let name = require_field(obj, "name", "speech LoRA artifact")?
        .as_str()
        .ok_or_else(|| invalid_data("name must be a string."))?;
    if name.trim().is_empty() || name.len() > 128 || name.chars().any(char::is_control) {
        return Err(invalid_input(
            "Speech LoRA artifact name must be a concise non-empty string.",
        ));
    }
    let patches_obj = require_field(obj, "patches", "speech LoRA artifact")?
        .as_object()
        .ok_or_else(|| invalid_data("patches must be a JSON object."))?;
    if patches_obj.is_empty() {
        return Err(invalid_input(
            "Speech LoRA artifact must contain at least one patch.",
        ));
    }
    let mut patches = HashMap::with_capacity(patches_obj.len());
    for (site, patch_val) in patches_obj {
        let patch = parse_patch(site, patch_val)?;
        patches.insert(site.clone(), patch);
    }
    AsrLoraAdapter::new(name, patches)
}

fn is_lower_sha256_hex(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn sha256_lower_hex(bytes: &[u8]) -> io::Result<String> {
    let digest = bonsai_native_hash::hash_bytes(bytes)?;
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    Ok(out)
}

/// Parse and validate a `bonsai-speech-lora-v1` ASR `LoRA` JSON string.
///
/// # Errors
/// Rejects malformed JSON, wrong schema/kind/target, invalid dimensions or rank,
/// nonfinite coefficients, and unsorted or out-of-bounds sparse indices.
pub fn from_json_str(json: &str) -> io::Result<AsrLoraAdapter> {
    if u64::try_from(json.len()).is_ok_and(|n| n > MAX_ARTIFACT_BYTES) {
        return Err(invalid_input("Speech LoRA JSON exceeds 64 MiB limit."));
    }
    let root: Value = serde_json::from_str(json).map_err(|err| invalid_data(&err.to_string()))?;
    parse_artifact_value(&root)
}

/// Load and validate a `bonsai-speech-lora-v1` ASR `LoRA` JSON file from an
/// existing absolute regular non-reparse path, optionally verifying its SHA-256 digest.
///
/// # Errors
/// Rejects non-absolute or reparse/symlink paths, oversized files (`> 64 MiB`),
/// SHA-256 mismatches, and any validation failure from [`from_json_str`].
pub fn load_asr_lora_from_file(
    path: &Path,
    expected_sha256: Option<&str>,
) -> io::Result<AsrLoraAdapter> {
    if !path.is_absolute() {
        return Err(invalid_input("LoRA artifact path must be absolute."));
    }
    if let Some(expected) = expected_sha256
        && !is_lower_sha256_hex(expected)
    {
        return Err(invalid_input(
            "Expected SHA-256 must be 64 lowercase hexadecimal characters.",
        ));
    }
    let leaf = fs::symlink_metadata(path)?;
    if !leaf.is_file() || leaf.file_type().is_symlink() {
        return Err(invalid_input(
            "LoRA artifact path must refer to a regular non-symlink file.",
        ));
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        if leaf.file_attributes() & 0x400 != 0 {
            return Err(invalid_input(
                "LoRA artifact path must not use Windows reparse points.",
            ));
        }
    }
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        options
            .share_mode(1)
            .custom_flags(0x0020_0000 | 0x0800_0000);
    }
    let file = options.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.len() > MAX_ARTIFACT_BYTES {
        return Err(invalid_input(
            "LoRA artifact must be a regular file within 64 MiB.",
        ));
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        if meta.file_attributes() & 0x400 != 0 {
            return Err(invalid_input(
                "LoRA artifact path must not use Windows reparse points.",
            ));
        }
    }
    let capacity = usize::try_from(meta.len())
        .map_err(|_| invalid_input("LoRA artifact length exceeds usize bounds."))?;
    let mut bytes = Vec::with_capacity(capacity);
    file.take(MAX_ARTIFACT_BYTES + 1).read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).is_ok_and(|n| n > MAX_ARTIFACT_BYTES) {
        return Err(invalid_input("LoRA artifact exceeds 64 MiB limit."));
    }
    if let Some(expected) = expected_sha256 {
        let actual = sha256_lower_hex(&bytes)?;
        if actual != expected {
            return Err(invalid_data("LoRA artifact SHA-256 mismatch."));
        }
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| invalid_data("LoRA artifact must be valid UTF-8 JSON."))?;
    from_json_str(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{Block, CachePrecision, Config, Model, Projection};
    use crate::protocol::PromptTokens;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn dense_json(scale: f32) -> String {
        serde_json::json!({
            "schemaVersion": 1,
            "kind": "bonsai-speech-lora-v1",
            "target": "asr",
            "name": "asr-accent-r1",
            "patches": {
                "dec.blocks.0.attn.o.weight": {
                    "inDim": 2,
                    "outDim": 2,
                    "rank": 1,
                    "alphaOverRank": 1.0,
                    "scale": scale,
                    "loraA": {
                        "format": "dense",
                        "values": [0.5, -1.0]
                    },
                    "loraB": [0.25, 1.5]
                },
                "dec.token_embd.weight": {
                    "inDim": 2,
                    "outDim": 2,
                    "rank": 1,
                    "alphaOverRank": 1.0,
                    "scale": scale,
                    "loraA": {
                        "format": "dense",
                        "values": [1.0, 0.5]
                    },
                    "loraB": [-10.0, 10.0]
                }
            }
        })
        .to_string()
    }

    fn sparse_json(scale: f32) -> String {
        serde_json::json!({
            "schemaVersion": 1,
            "kind": "bonsai-speech-lora-v1",
            "target": "asr",
            "name": "asr-accent-r1",
            "patches": {
                "dec.blocks.0.attn.o.weight": {
                    "inDim": 2,
                    "outDim": 2,
                    "rank": 1,
                    "alphaOverRank": 1.0,
                    "scale": scale,
                    "loraA": {
                        "format": "sparse",
                        "rows": [
                            { "indices": [0, 1], "values": [0.5, -1.0] }
                        ]
                    },
                    "loraB": [0.25, 1.5]
                },
                "dec.token_embd.weight": {
                    "inDim": 2,
                    "outDim": 2,
                    "rank": 1,
                    "alphaOverRank": 1.0,
                    "scale": scale,
                    "loraA": {
                        "format": "sparse",
                        "rows": [
                            { "indices": [0, 1], "values": [1.0, 0.5] }
                        ]
                    },
                    "loraB": [-10.0, 10.0]
                }
            }
        })
        .to_string()
    }

    fn tiny_model() -> io::Result<Arc<Model>> {
        let proj = |vals: &[f32]| Projection::f32(2, 2, vals.to_vec());
        let identity = [1.0, 0.0, 0.0, 1.0];
        let zero = [0.0; 4];
        Ok(Arc::new(Model::new(
            Config {
                hidden: 2,
                heads: 1,
                kv_heads: 1,
                head_dim: 2,
                intermediate: 2,
                context: 512,
                epsilon: 1.0,
                rope_theta: 1_000_000.0,
                cache_precision: CachePrecision::F16,
            },
            proj(&identity)?,
            vec![Block {
                attention_norm: vec![1.0; 2],
                ffn_norm: vec![1.0; 2],
                query: proj(&zero)?,
                key: proj(&zero)?,
                value: proj(&identity)?,
                attention_out: proj(&identity)?,
                query_norm: vec![1.0; 2],
                key_norm: vec![1.0; 2],
                gate: proj(&zero)?,
                up: proj(&identity)?,
                down: proj(&identity)?,
            }],
            vec![1.0; 2],
        )?))
    }

    #[test]
    fn json_load_wires_step_and_prefill_argmax_with_token_embd_and_zero_bypass() -> io::Result<()> {
        let dense = from_json_str(&dense_json(1.0))?;
        let sparse = from_json_str(&sparse_json(1.0))?;
        let zero = from_json_str(&sparse_json(0.0))?;

        let model = tiny_model()?;
        let prompt = PromptTokens::new([0; 6], [0; 3], 2)?.automatic_prompt(1, 512)?;
        let audio = [1.0_f32, 0.25];

        // Zero scale matches base argmax exactly.
        let mut base_s = model.session();
        let mut zero_s = model.session();
        let base_pre = base_s.prefill_argmax(&prompt, &audio, None, &mut || false)?;
        let zero_pre = zero_s.prefill_argmax(&prompt, &audio, Some(&zero), &mut || false)?;
        assert_eq!(base_pre, zero_pre);
        let base_step = base_s.step_argmax(0, None, &mut || false)?;
        let zero_step = zero_s.step_argmax(0, Some(&zero), &mut || false)?;
        assert_eq!(base_step, zero_step);

        // Active dense vs sparse parity and exact agreement with full logits argmax.
        let mut dense_s = model.session();
        let mut sparse_s = model.session();
        let mut ref_s = model.session();

        let dense_pre = dense_s.prefill_argmax(&prompt, &audio, Some(&dense), &mut || false)?;
        let sparse_pre = sparse_s.prefill_argmax(&prompt, &audio, Some(&sparse), &mut || false)?;
        let ref_pre_logits =
            ref_s.prefill_with_lora(&prompt, &audio, Some(&sparse), &mut || false)?;
        let ref_pre = crate::packed::argmax_finite_f32(&ref_pre_logits)
            .and_then(|idx| u32::try_from(idx).ok())
            .ok_or_else(|| io::Error::other("argmax"))?;
        assert_eq!(dense_pre, sparse_pre);
        assert_eq!(sparse_pre, ref_pre);
        // dec.token_embd.weight LoRA flips argmax from 0 to 1.
        assert_ne!(sparse_pre, base_pre);

        let dense_step = dense_s.step_argmax(0, Some(&dense), &mut || false)?;
        let sparse_step = sparse_s.step_argmax(0, Some(&sparse), &mut || false)?;
        let ref_step_logits = ref_s.step_with_lora(0, Some(&sparse), &mut || false)?;
        let ref_step = crate::packed::argmax_finite_f32(&ref_step_logits)
            .and_then(|idx| u32::try_from(idx).ok())
            .ok_or_else(|| io::Error::other("argmax"))?;
        assert_eq!(dense_step, sparse_step);
        assert_eq!(sparse_step, ref_step);
        assert_ne!(sparse_step, base_step);
        Ok(())
    }

    #[test]
    fn file_load_verifies_sha256_and_rejects_invalid_artifacts() -> io::Result<()> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("bonsai-asr-lora-io-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let path = dir.join("asr-lora.json");
        let payload = sparse_json(1.0);
        fs::write(&path, payload.as_bytes())?;
        let digest = sha256_lower_hex(payload.as_bytes())?;

        let loaded = load_asr_lora_from_file(&path, Some(&digest))?;
        assert_eq!(loaded.name, "asr-accent-r1");
        assert!(load_asr_lora_from_file(&path, Some(&"f".repeat(64))).is_err());
        assert!(load_asr_lora_from_file(Path::new("relative.json"), None).is_err());

        assert!(from_json_str(&dense_json(1.0).replace("\"asr\"", "\"tts\"")).is_err());
        assert!(
            from_json_str(&dense_json(1.0).replace("bonsai-speech-lora-v1", "bad-kind")).is_err()
        );
        assert!(from_json_str(&dense_json(1.0).replace("0.5", "1e40")).is_err());
        assert!(from_json_str(&dense_json(-0.1)).is_err());
        assert!(from_json_str(&dense_json(2.01)).is_err());
        assert!(from_json_str(&sparse_json(-0.5)).is_err());
        assert!(from_json_str(&sparse_json(2.5)).is_err());
        assert!(from_json_str(&dense_json(2.0)).is_ok());
        let unsorted = sparse_json(1.0).replace("[0,1]", "[1,0]");
        assert_ne!(unsorted, sparse_json(1.0));
        assert!(from_json_str(&unsorted).is_err());

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
