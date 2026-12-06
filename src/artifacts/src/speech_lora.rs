//! Shared bounded JSON artifact format for ASR and TTS projection adapters.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read as _},
    path::Path,
};

/// Schema version for the speech LoRA artifact.
pub const SCHEMA_VERSION: u32 = 1;
/// Identifies the speech LoRA artifact format.
pub const ARTIFACT_KIND: &str = "bonsai-speech-lora-v1";
/// Maximum size of an encoded speech LoRA artifact.
pub const MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum rank of a projection patch in the artifact.
pub const MAX_RANK: usize = 256;

/// Target speech runtime family for a `LoRA` artifact.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum SpeechTarget {
    /// Qwen3-TTS Talker `LoRA` adapter (`talker.blk.*`).
    Tts,
    /// Qwen3-ASR decoder `LoRA` adapter (`dec.blocks.*`).
    Asr,
}

/// Source-bound recovery receipt emitted by the ASR extractor. This is a
/// structural admission check, not independent authentication of its producer.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AsrRecoveryReceipt {
    schema_version: u32,
    kind: String,
    target: SpeechTarget,
    source_pins_verified: bool,
    asr_recovery_geometry_compared: bool,
    asr_recovery_retained_tensor_bytes: u64,
    published: bool,
    base_gguf_sha256: String,
    base_gguf_bytes: u64,
    tuned_gguf_sha256: String,
    tuned_gguf_bytes: u64,
    artifact_sha256: String,
    artifact_bytes: u64,
}

impl AsrRecoveryReceipt {
    /// Admit a pinned extraction receipt against the compiled Q8_0 reference.
    /// Unrelated extraction diagnostics are permitted; duplicate keys are not.
    ///
    /// # Errors
    /// Rejects incomplete, ambiguous, unrelated or non-smaller derivations.
    pub fn decode(bytes: &[u8], reference_sha256: &str, reference_bytes: u64) -> io::Result<Self> {
        let invalid_receipt = || invalid_data("Invalid source-bound ASR recovery derivation.");
        let value = crate::strict_json::decode(bytes).map_err(|_| invalid_receipt())?;
        if !value.is_object() {
            return Err(invalid_receipt());
        }
        let receipt: Self = serde_json::from_value(value).map_err(|_| invalid_receipt())?;
        if receipt.schema_version != 2
            || receipt.kind != "bonsai-speech-lora-diff-extract"
            || receipt.target != SpeechTarget::Asr
            || !receipt.source_pins_verified
            || !receipt.asr_recovery_geometry_compared
            || !receipt.published
            || receipt.base_gguf_bytes == 0
            || receipt.base_gguf_bytes >= reference_bytes
            || receipt.asr_recovery_retained_tensor_bytes == 0
            || receipt.asr_recovery_retained_tensor_bytes >= receipt.base_gguf_bytes
            || receipt.tuned_gguf_bytes != reference_bytes
            || receipt.tuned_gguf_sha256 != reference_sha256
            || receipt.base_gguf_sha256 == receipt.tuned_gguf_sha256
            || !(1..=MAX_ARTIFACT_BYTES).contains(&receipt.artifact_bytes)
            || [
                &receipt.base_gguf_sha256,
                &receipt.tuned_gguf_sha256,
                &receipt.artifact_sha256,
            ]
            .iter()
            .any(|hash| crate::parse_sha256_hex(hash).is_err())
        {
            return Err(invalid_receipt());
        }
        Ok(receipt)
    }

    /// Exact smaller model byte length and digest from the admitted receipt.
    #[must_use]
    pub fn base_pin(&self) -> (u64, &str) {
        (self.base_gguf_bytes, &self.base_gguf_sha256)
    }

    /// Exact published adapter byte length and digest from the admitted receipt.
    #[must_use]
    pub fn adapter_pin(&self) -> (u64, &str) {
        (self.artifact_bytes, &self.artifact_sha256)
    }
}

impl SpeechTarget {
    const fn wire_name(self) -> &'static str {
        match self {
            Self::Tts => "tts",
            Self::Asr => "asr",
        }
    }
}

/// One row of a coefficient-sparse down-projection `A` (`[in_dim]`).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SparseRow {
    /// Strictly ascending `u16` column indices (`< in_dim`).
    pub indices: Vec<u16>,
    /// Finite `f32` coefficient values matching `indices`.
    pub values: Vec<f32>,
}

/// Down-projection storage layout for a speech `LoRA` patch.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "format", rename_all = "kebab-case")]
pub enum SpeechLoraA {
    /// Dense row-major `F32` matrix `[rank * in_dim]`.
    Dense {
        /// Row-major `F32` coefficients `[rank * in_dim]`.
        values: Vec<f32>,
    },
    /// Coefficient-sparse rows (`rank` rows of ascending `u16` indices and `f32` values).
    Sparse {
        /// `rank` sparse rows.
        rows: Vec<SparseRow>,
    },
}

/// Validated speech `LoRA` patch for a single linear projection site.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpeechLoraPatch {
    /// Input feature width.
    pub in_dim: usize,
    /// Output feature width.
    pub out_dim: usize,
    /// Adapter rank (`1..=256`).
    pub rank: usize,
    /// Scaling factor `alpha / rank`.
    pub alpha_over_rank: f32,
    /// Runtime adapter strength (`0.0` guarantees bit-exact base identity).
    pub scale: f32,
    /// Down-projection `A` (`[rank, in_dim]`).
    pub lora_a: SpeechLoraA,
    /// Dense row-major `F32` up-projection `B` (`[out_dim * rank]`).
    pub lora_b: Vec<f32>,
}

/// Canonical serialized speech `LoRA` JSON artifact.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SpeechLoraArtifact {
    /// Artifact schema version (`1`).
    pub schema_version: u32,
    /// Artifact kind (`"bonsai-speech-lora-v1"`).
    pub kind: String,
    /// Target speech family (`"tts"` or `"asr"`).
    pub target: SpeechTarget,
    /// Profile identifier.
    pub name: String,
    /// Sorted map from tensor site name to validated patch.
    pub patches: BTreeMap<String, SpeechLoraPatch>,
}

impl SpeechLoraArtifact {
    /// Checks the artifact header and every projection patch against the wire contract.
    ///
    /// # Errors
    /// Rejects unsupported versions or kinds, invalid names and invalid patches.
    pub fn validate(&self) -> io::Result<()> {
        validate_header(
            self.schema_version,
            &self.kind,
            &self.name,
            self.patches.is_empty(),
        )?;
        for (site, patch) in &self.patches {
            patch.validate(site)?;
        }
        Ok(())
    }
}

impl SpeechLoraPatch {
    /// Checks the site, dimensions, coefficient storage and scale.
    ///
    /// # Errors
    /// Rejects invalid dimensions, out-of-range scales or indices, and nonfinite coefficients.
    pub fn validate(&self, site: &str) -> io::Result<()> {
        validate_site_name(site)?;
        validate_dimensions(self.in_dim, self.out_dim, self.rank)?;
        if !self.alpha_over_rank.is_finite() {
            return Err(invalid_data("LoRA alphaOverRank must be finite."));
        }
        validate_scale(self.scale)?;
        validate_matrix(&self.lora_b, self.out_dim, self.rank, "loraB")?;
        match &self.lora_a {
            SpeechLoraA::Dense { values } => {
                validate_matrix(values, self.rank, self.in_dim, "dense loraA")?;
            }
            SpeechLoraA::Sparse { rows } => {
                validate_sparse_row_count(rows.len(), self.rank)?;
                for row in rows {
                    validate_sparse_row(row, self.in_dim)?;
                }
            }
        }
        Ok(())
    }
}

fn invalid_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn invalid_data(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn validate_header(version: u32, kind: &str, name: &str, patches_empty: bool) -> io::Result<()> {
    if version != SCHEMA_VERSION {
        return Err(invalid_data("Unsupported speech LoRA schemaVersion."));
    }
    if kind != ARTIFACT_KIND {
        return Err(invalid_data(
            "Speech LoRA artifact kind must be 'bonsai-speech-lora-v1'.",
        ));
    }
    if name.trim().is_empty() || name.len() > 128 || name.chars().any(char::is_control) {
        return Err(invalid_input(
            "Speech LoRA artifact name must be a concise non-empty string.",
        ));
    }
    if patches_empty {
        return Err(invalid_input(
            "Speech LoRA artifact must contain at least one patch.",
        ));
    }
    Ok(())
}

fn validate_dimensions(in_dim: usize, out_dim: usize, rank: usize) -> io::Result<()> {
    if in_dim == 0 || out_dim == 0 || !(1..=MAX_RANK).contains(&rank) {
        return Err(invalid_input(
            "LoRA patch dimensions must be positive and rank in 1..=256.",
        ));
    }
    Ok(())
}

/// Checks the runtime scale stored in a speech LoRA patch.
///
/// # Errors
/// Rejects nonfinite scales and values outside `0.0..=2.0`.
pub fn validate_scale(scale: f32) -> io::Result<()> {
    if !(0.0..=2.0).contains(&scale) {
        return Err(invalid_input(
            "Speech LoRA scale must be finite and in 0.0..=2.0.",
        ));
    }
    Ok(())
}

fn validate_matrix(values: &[f32], rows: usize, columns: usize, label: &str) -> io::Result<()> {
    let expected = rows
        .checked_mul(columns)
        .ok_or_else(|| invalid_input(&format!("{label} dimensions overflowed.")))?;
    if values.len() != expected {
        return Err(invalid_input(&format!(
            "{label} length does not match its dimensions."
        )));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid_data(&format!(
            "{label} contains nonfinite coefficients."
        )));
    }
    Ok(())
}

fn validate_sparse_row_count(count: usize, rank: usize) -> io::Result<()> {
    if count != rank {
        return Err(invalid_input("Sparse loraA row count must equal rank."));
    }
    Ok(())
}

fn validate_sparse_row(row: &SparseRow, in_dim: usize) -> io::Result<()> {
    if in_dim > usize::from(u16::MAX) + 1 {
        return Err(invalid_input(
            "Sparse LoRA row in_dim exceeds u16 index capacity (65536).",
        ));
    }
    if row.indices.len() != row.values.len() {
        return Err(invalid_input(
            "Sparse LoRA row indices and values lengths must match.",
        ));
    }
    let mut previous = None;
    for (&index, &value) in row.indices.iter().zip(&row.values) {
        if usize::from(index) >= in_dim {
            return Err(invalid_input("Sparse LoRA column index exceeds in_dim."));
        }
        if previous.is_some_and(|last| index <= last) {
            return Err(invalid_input(
                "Sparse LoRA column indices must be strictly ascending.",
            ));
        }
        previous = Some(index);
        if !value.is_finite() {
            return Err(invalid_data("Sparse LoRA row contains nonfinite value."));
        }
    }
    Ok(())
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

/// Checks a tensor site identifier before using it in a speech LoRA artifact.
///
/// # Errors
/// Rejects empty or oversized identifiers and whitespace or control characters.
pub fn validate_site_name(site: &str) -> io::Result<()> {
    if site.trim().is_empty()
        || site.len() > 256
        || site.chars().any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return Err(invalid_input("Invalid speech LoRA site name."));
    }
    Ok(())
}

fn parse_lora_a(value: &Value, rank: usize) -> io::Result<SpeechLoraA> {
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
            Ok(SpeechLoraA::Dense { values })
        }
        "sparse" => {
            validate_object_keys(obj, &["format", "rows"], "sparse loraA")?;
            let rows_val = require_field(obj, "rows", "sparse loraA")?
                .as_array()
                .ok_or_else(|| invalid_data("loraA.rows must be a JSON array."))?;
            validate_sparse_row_count(rows_val.len(), rank)?;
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
                rows.push(SparseRow { indices, values });
            }
            Ok(SpeechLoraA::Sparse { rows })
        }
        _ => Err(invalid_data("Unsupported loraA format.")),
    }
}

fn parse_patch(value: &Value) -> io::Result<SpeechLoraPatch> {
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
    validate_dimensions(in_dim, out_dim, rank)?;
    let alpha_over_rank = value_f32(
        require_field(obj, "alphaOverRank", "LoRA patch")?,
        "alphaOverRank",
    )?;
    let scale = value_f32(require_field(obj, "scale", "LoRA patch")?, "scale")?;
    validate_scale(scale)?;
    let lora_a = parse_lora_a(require_field(obj, "loraA", "LoRA patch")?, rank)?;
    let lora_b = parse_f32_vec(require_field(obj, "loraB", "LoRA patch")?, "loraB")?;
    Ok(SpeechLoraPatch {
        in_dim,
        out_dim,
        rank,
        alpha_over_rank,
        scale,
        lora_a,
        lora_b,
    })
}

fn parse_artifact_value(
    root: &Value,
    expected_target: SpeechTarget,
) -> io::Result<SpeechLoraArtifact> {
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
        .and_then(|version| u32::try_from(version).ok())
        .ok_or_else(|| invalid_data("schemaVersion must be an integer."))?;
    let kind = require_field(obj, "kind", "speech LoRA artifact")?
        .as_str()
        .ok_or_else(|| invalid_data("kind must be a string."))?;
    let target = require_field(obj, "target", "speech LoRA artifact")?
        .as_str()
        .ok_or_else(|| invalid_data("target must be a string."))?;
    if target != expected_target.wire_name() {
        return Err(invalid_data(&format!(
            "Speech LoRA loader requires target '{}'.",
            expected_target.wire_name()
        )));
    }
    let name = require_field(obj, "name", "speech LoRA artifact")?
        .as_str()
        .ok_or_else(|| invalid_data("name must be a string."))?;
    let patches_obj = require_field(obj, "patches", "speech LoRA artifact")?
        .as_object()
        .ok_or_else(|| invalid_data("patches must be a JSON object."))?;
    validate_header(schema_version, kind, name, patches_obj.is_empty())?;
    let mut patches = BTreeMap::new();
    for (site, patch_val) in patches_obj {
        let patch = parse_patch(patch_val)?;
        patch.validate(site)?;
        patches.insert(site.clone(), patch);
    }
    Ok(SpeechLoraArtifact {
        schema_version,
        kind: kind.to_owned(),
        target: expected_target,
        name: name.to_owned(),
        patches,
    })
}

/// Parses a bounded speech LoRA JSON object for the selected runtime.
///
/// # Errors
/// Rejects invalid JSON, artifacts for another target, and artifacts that violate the wire contract.
pub fn from_json_str(json: &str, target: SpeechTarget) -> io::Result<SpeechLoraArtifact> {
    if u64::try_from(json.len()).is_ok_and(|size| size > MAX_ARTIFACT_BYTES) {
        return Err(invalid_input("Speech LoRA JSON exceeds 64 MiB limit."));
    }
    let root: Value = crate::strict_json::decode(json.as_bytes())
        .map_err(|_| invalid_data("Ambiguous or invalid speech LoRA JSON."))?;
    parse_artifact_value(&root, target)
}

/// Reads a speech LoRA artifact from an absolute file, with an optional SHA-256 pin.
///
/// # Errors
/// Rejects invalid paths, leaf redirects, unreadable or oversized files, and bad pins or artifacts.
pub fn load_from_file(
    path: &Path,
    expected_sha256: Option<&str>,
    target: SpeechTarget,
) -> io::Result<SpeechLoraArtifact> {
    if !path.is_absolute() {
        return Err(invalid_input("LoRA artifact path must be absolute."));
    }
    let expected_digest = expected_sha256
        .map(crate::parse_sha256_hex)
        .transpose()
        .map_err(|_| {
            invalid_input("Expected SHA-256 must be 64 lowercase hexadecimal characters.")
        })?;
    let leaf = fs::symlink_metadata(path)?;
    if !leaf.is_file() || crate::is_redirect(&leaf) {
        return Err(invalid_input(
            "LoRA artifact path must refer to a regular non-reparse file.",
        ));
    }
    let file = crate::open_locked_read_handle(path, true)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || crate::is_redirect(&metadata) || metadata.len() > MAX_ARTIFACT_BYTES {
        return Err(invalid_input(
            "LoRA artifact must be a regular non-reparse file within 64 MiB.",
        ));
    }
    let capacity = usize::try_from(metadata.len())
        .map_err(|_| invalid_input("LoRA artifact length exceeds usize bounds."))?;
    let mut bytes = Vec::with_capacity(capacity);
    file.take(MAX_ARTIFACT_BYTES + 1).read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).is_ok_and(|size| size > MAX_ARTIFACT_BYTES) {
        return Err(invalid_input("LoRA artifact exceeds 64 MiB limit."));
    }
    if let Some(expected) = expected_digest
        && !crate::constant_time_eq_32(&bonsai_native_hash::hash_bytes(&bytes)?, &expected)
    {
        return Err(invalid_data("LoRA artifact SHA-256 mismatch."));
    }
    let text = std::str::from_utf8(&bytes)
        .map_err(|_| invalid_data("LoRA artifact must be valid UTF-8 JSON."))?;
    from_json_str(text, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_recovery_receipt_requires_locked_reference_and_published_retained_payload()
    -> io::Result<()> {
        let reference = "a".repeat(64);
        let base = "b".repeat(64);
        let adapter = "c".repeat(64);
        let receipt = serde_json::json!({
            "schemaVersion": 2, "kind": "bonsai-speech-lora-diff-extract", "target": "asr",
            "sourcePinsVerified": true, "asrRecoveryGeometryCompared": true,
            "asrRecoveryRetainedTensorBytes": 40, "published": true,
            "baseGgufSha256": base, "baseGgufBytes": 80,
            "tunedGgufSha256": reference, "tunedGgufBytes": 100,
            "artifactSha256": adapter, "artifactBytes": 20,
        });
        let decode = |receipt: &Value| {
            AsrRecoveryReceipt::decode(receipt.to_string().as_bytes(), &reference, 100)
        };
        let admitted = decode(&receipt)?;
        assert_eq!(admitted.base_pin(), (80, base.as_str()));
        assert_eq!(admitted.adapter_pin(), (20, adapter.as_str()));
        for (key, value) in [
            ("published", Value::Bool(false)),
            ("asrRecoveryRetainedTensorBytes", 0.into()),
            ("asrRecoveryRetainedTensorBytes", 80.into()),
            ("baseGgufBytes", 100.into()),
            ("artifactBytes", 0.into()),
            ("tunedGgufSha256", base.as_str().into()),
        ] {
            let mut tampered = receipt.clone();
            tampered[key] = value;
            assert!(decode(&tampered).is_err());
        }
        Ok(())
    }

    #[test]
    fn speech_lora_rejects_duplicate_json_fields_at_every_depth() -> io::Result<()> {
        let patch = r#"{"inDim":1,"outDim":1,"rank":1,"alphaOverRank":1.0,"scale":1.0,"loraA":{"format":"dense","values":[1.0]},"loraB":[1.0]}"#;
        let envelope = |patches: &str| {
            format!(
                r#"{{"schemaVersion":1,"kind":"bonsai-speech-lora-v1","target":"asr","name":"edit","patches":{{{patches}}}}}"#
            )
        };
        let site = "dec.token_embd.weight";
        let valid = envelope(&format!(r#""{site}":{patch}"#));
        from_json_str(&valid, SpeechTarget::Asr)?;
        assert!(
            from_json_str(
                &valid.replace(r#""name":"edit""#, r#""name":"edit","name":"other""#),
                SpeechTarget::Asr
            )
            .is_err()
        );
        assert!(
            from_json_str(
                &envelope(&format!(r#""{site}":{patch},"{site}":{patch}"#)),
                SpeechTarget::Asr
            )
            .is_err()
        );
        assert!(
            from_json_str(
                &valid.replace(r#""values":[1.0]"#, r#""values":[0.0],"values":[1.0]"#),
                SpeechTarget::Asr
            )
            .is_err()
        );
        Ok(())
    }
}
