//! Pure-Rust loader and validator for `bonsai-speech-lora-v1` `Talker` `LoRA` JSON artifacts.
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    fs::{self, OpenOptions},
    io::{self, Read as _},
    path::Path,
};

use serde_json::Value;

use crate::engine::{LoraDownStorage, LoraProjectionPatch, SparseLoraRow, TalkerLoraAdapter};

const SCHEMA_VERSION: u64 = 1;
const ARTIFACT_KIND: &str = "bonsai-speech-lora-v1";
const EXPECTED_TARGET: &str = "tts";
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

fn parse_lora_a(value: &Value, in_dim: usize, rank: usize) -> io::Result<LoraDownStorage> {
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
            Ok(LoraDownStorage::Dense(values))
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
            Ok(LoraDownStorage::Sparse(rows))
        }
        _ => Err(invalid_data("Unsupported loraA format.")),
    }
}

fn parse_patch(site: &str, value: &Value) -> io::Result<LoraProjectionPatch> {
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
            "Talker LoRA scale must be finite and in 0.0..=2.0.",
        ));
    }
    let lora_a = parse_lora_a(require_field(obj, "loraA", "LoRA patch")?, in_dim, rank)?;
    let lora_b = parse_f32_vec(require_field(obj, "loraB", "LoRA patch")?, "loraB")?;
    let patch = LoraProjectionPatch {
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

fn parse_artifact_value(root: &Value) -> io::Result<TalkerLoraAdapter> {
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
        return Err(invalid_data("Talker LoRA loader requires target 'tts'."));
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
    TalkerLoraAdapter::new(name, patches)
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

/// Parse and validate a `bonsai-speech-lora-v1` `Talker` `LoRA` JSON string.
///
/// # Errors
/// Rejects malformed JSON, wrong schema/kind/target, invalid dimensions or rank,
/// nonfinite coefficients, and unsorted or out-of-bounds sparse indices.
pub fn from_json_str(json: &str) -> io::Result<TalkerLoraAdapter> {
    if u64::try_from(json.len()).is_ok_and(|n| n > MAX_ARTIFACT_BYTES) {
        return Err(invalid_input("Speech LoRA JSON exceeds 64 MiB limit."));
    }
    let root: Value = serde_json::from_str(json).map_err(|err| invalid_data(&err.to_string()))?;
    parse_artifact_value(&root)
}

/// Load and validate a `bonsai-speech-lora-v1` `Talker` `LoRA` JSON file from an
/// existing absolute regular non-reparse path, optionally verifying its SHA-256 digest.
///
/// # Errors
/// Rejects non-absolute or reparse/symlink paths, oversized files (`> 64 MiB`),
/// SHA-256 mismatches, and any validation failure from [`from_json_str`].
pub fn load_talker_lora_from_file(
    path: &Path,
    expected_sha256: Option<&str>,
) -> io::Result<TalkerLoraAdapter> {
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
    use crate::engine::{LinearProjection, LoraScratch, WeightQuantization};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn dense_json(scale: f32) -> String {
        serde_json::json!({
            "schemaVersion": 1,
            "kind": "bonsai-speech-lora-v1",
            "target": "tts",
            "name": "tts-indic-r2",
            "patches": {
                "talker.blk.0.attn_q.weight": {
                    "inDim": 4,
                    "outDim": 2,
                    "rank": 2,
                    "alphaOverRank": 1.5,
                    "scale": scale,
                    "loraA": {
                        "format": "dense",
                        "values": [0.5, 0.0, -0.25, 1.0, 0.0, 0.75, -0.5, 0.0]
                    },
                    "loraB": [0.2, -0.4, 0.3, 0.1]
                }
            }
        })
        .to_string()
    }

    fn sparse_json(scale: f32) -> String {
        serde_json::json!({
            "schemaVersion": 1,
            "kind": "bonsai-speech-lora-v1",
            "target": "tts",
            "name": "tts-indic-r2",
            "patches": {
                "talker.blk.0.attn_q.weight": {
                    "inDim": 4,
                    "outDim": 2,
                    "rank": 2,
                    "alphaOverRank": 1.5,
                    "scale": scale,
                    "loraA": {
                        "format": "sparse",
                        "rows": [
                            { "indices": [0, 2, 3], "values": [0.5, -0.25, 1.0] },
                            { "indices": [1, 2], "values": [0.75, -0.5] }
                        ]
                    },
                    "loraB": [0.2, -0.4, 0.3, 0.1]
                }
            }
        })
        .to_string()
    }

    #[test]
    fn json_load_dense_sparse_parity_and_zero_scale_bypass() -> io::Result<()> {
        let dense = from_json_str(&dense_json(1.0))?;
        let sparse = from_json_str(&sparse_json(1.0))?;
        let zero = from_json_str(&sparse_json(0.0))?;

        let proj = LinearProjection::new(
            "talker.blk.0.attn_q.weight",
            4,
            2,
            WeightQuantization::F32(vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.25, 0.15, -0.35]),
            Some(vec![0.05, -0.05]),
        )?;
        let input = [1.0_f32, -0.5, 0.25, 2.0];
        let base_out = proj.forward_vec(&input, None)?;
        let zero_out = proj.forward_vec(&input, zero.patches.get("talker.blk.0.attn_q.weight"))?;
        assert_eq!(
            base_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            zero_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );

        let dense_out =
            proj.forward_vec(&input, dense.patches.get("talker.blk.0.attn_q.weight"))?;
        let sparse_out =
            proj.forward_vec(&input, sparse.patches.get("talker.blk.0.attn_q.weight"))?;
        for (d, s) in dense_out.iter().zip(&sparse_out) {
            assert!((d - s).abs() < 1e-6, "dense={d} sparse={s}");
        }
        assert_ne!(dense_out, base_out);
        Ok(())
    }

    #[test]
    fn file_load_verifies_sha256_and_error_safety() -> io::Result<()> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir =
            std::env::temp_dir().join(format!("bonsai-tts-lora-io-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let path = dir.join("tts-lora.json");
        let payload = sparse_json(1.0);
        fs::write(&path, payload.as_bytes())?;
        let digest = sha256_lower_hex(payload.as_bytes())?;

        let loaded = load_talker_lora_from_file(&path, Some(&digest))?;
        assert_eq!(loaded.name, "tts-indic-r2");
        assert!(load_talker_lora_from_file(&path, Some(&"0".repeat(64))).is_err());
        assert!(load_talker_lora_from_file(Path::new("relative.json"), None).is_err());

        // Reject wrong target, wrong kind, nonfinite, and unsorted sparse indices.
        assert!(from_json_str(&dense_json(1.0).replace("\"tts\"", "\"asr\"")).is_err());
        assert!(
            from_json_str(&dense_json(1.0).replace("bonsai-speech-lora-v1", "wrong-kind")).is_err()
        );
        assert!(from_json_str(&dense_json(1.0).replace("0.5", "1e40")).is_err());
        assert!(from_json_str(&dense_json(-0.1)).is_err());
        assert!(from_json_str(&dense_json(2.01)).is_err());
        assert!(from_json_str(&sparse_json(-0.5)).is_err());
        assert!(from_json_str(&sparse_json(2.5)).is_err());
        assert!(from_json_str(&dense_json(2.0)).is_ok());
        let unsorted = sparse_json(1.0).replace("[0,2,3]", "[2,0,3]");
        assert_ne!(unsorted, sparse_json(1.0));
        assert!(from_json_str(&unsorted).is_err());

        // Zero-partial-mutation error safety on overflow output.
        let mut overflow = loaded.patches["talker.blk.0.attn_q.weight"].clone();
        overflow.lora_b = vec![0.1, f32::MAX];
        let mut output = [-0.0_f32, f32::MAX];
        let before = [output[0].to_bits(), output[1].to_bits()];
        let mut scratch = LoraScratch::default();
        assert!(
            overflow
                .apply_with_scratch(&[1.0, 1.0, 1.0, 1.0], &mut output, &mut scratch)
                .is_err()
        );
        assert_eq!([output[0].to_bits(), output[1].to_bits()], before);

        let _ = fs::remove_dir_all(&dir);
        Ok(())
    }
}
