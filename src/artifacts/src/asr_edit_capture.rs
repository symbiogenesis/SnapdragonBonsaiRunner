//! Frozen ASR comparison profiles and one-arm native capture handoffs.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::BTreeSet, io, path::PathBuf};

/// The compiled production reference (unchanged by recovery experiments).
pub const MODEL_LOCK: &[u8] = include_bytes!("../../speech-asr/model.lock.json");
/// Compiled identity of the derived 169-projection decoder and its recovery factors.
pub const MIXED_MODEL_LOCK: &str = include_str!("../../speech-asr/model-decoder-mixed.lock.json");
/// Minimum PCM extent accepted by the native ASR frontend.
pub const MIN_CLIP_SAMPLES: usize = 201;
/// Maximum extent of one normalized 16 kHz mono clip.
pub const MAX_CLIP_SAMPLES: usize = 480_000;
/// Exact cap for a retained complete recognition corpus.
pub const CORPUS_LIMIT: usize = 2 * 1024 * 1024;

/// Fixed arm identities, independent of their reviewed execution order.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ArmKind {
    /// Locked Q8_0 reference without an adapter.
    Original,
    /// Admitted smaller model without an adapter.
    Smaller,
    /// The same smaller model with the frozen recovery adapter.
    Edited,
}

/// Exact filesystem bytes pinned by a reviewed plan.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Artifact {
    /// Ordinary absolute local file path.
    pub path: PathBuf,
    /// Exact byte count.
    pub bytes: u64,
    /// Lowercase SHA-256 of the entire file.
    pub sha256: String,
}

/// One predeclared fresh-process arm within the original aggregate clock.
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Arm {
    /// Exactly one.
    pub schema_version: u32,
    /// Original, smaller, or edited.
    pub arm: ArmKind,
    /// Digest of the independently pinned parent plan.
    pub plan_sha256: String,
    /// Digest of the independently pinned PCM workload.
    pub workload_sha256: String,
    /// Digest of the actual capture executable.
    pub executable_sha256: String,
    /// Canonical common settings identity.
    pub settings_sha256: String,
    /// Explicit common worker count.
    pub workers: usize,
    /// Model bytes for this arm.
    pub model: Artifact,
    /// Admitted smaller-model derivation receipt, required for all three arms.
    pub derivation: Artifact,
    /// Frozen recovery adapter, present only for the edited arm.
    pub adapter: Option<Artifact>,
    /// Frozen scale, present only for the edited arm.
    pub adapter_scale: Option<f32>,
    /// Exact ordered PCM bytes for each fresh recognition request.
    pub clips: Vec<Artifact>,
    /// Fresh corpus output path.
    pub output: PathBuf,
    /// Original aggregate workload start, before preparation.
    pub owner_started_tick: u64,
    /// Work deadline preceding the hard teardown/retention deadline.
    pub work_deadline_tick: u64,
    /// Original monotonic counter frequency.
    pub clock_frequency: u64,
}

/// Common native ASR settings independent of model and overlay.
///
/// # Errors
/// Rejects invalid worker geometry or encoding/hash failures.
pub fn settings(workers: usize) -> io::Result<Value> {
    if !(1..=18).contains(&workers) {
        return Err(invalid());
    }
    Ok(json!({
        "schemaVersion": 1,
        "backend": "native-rust-asr",
        "workers": workers,
        "sampleRate": 16_000,
        "input": "normalized-mono-f32le",
        "arithmetic": "rust-asr-sdot-i8mm-v5-f16-kv-minimax-gelu-exp-fma",
        "processPolicy": "fresh-per-arm",
        "requestPolicy": "complete-transcription-reset-per-clip",
        "decode": "compiled-defaults",
    }))
}

/// Digest of common settings in canonical sorted-field serialization.
///
/// # Errors
/// Rejects invalid workers or hashing/encoding failures.
pub fn settings_sha256(workers: usize) -> io::Result<String> {
    let sorted: std::collections::BTreeMap<String, Value> =
        serde_json::from_value(settings(workers)?).map_err(io::Error::other)?;
    super::tts_edit_capture::sha256(&serde_json::to_vec(&sorted).map_err(io::Error::other)?)
}

/// Validate normalized original PCM without converting or altering its bytes.
///
/// # Errors
/// Rejects partial, unsupported-length or non-normalized PCM samples.
pub fn pcm(bytes: &[u8]) -> io::Result<Vec<f32>> {
    let (samples, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() || !(MIN_CLIP_SAMPLES..=MAX_CLIP_SAMPLES).contains(&samples.len()) {
        return Err(invalid());
    }
    let mut result = Vec::new();
    result
        .try_reserve_exact(samples.len())
        .map_err(io::Error::other)?;
    for sample in samples {
        let value = f32::from_le_bytes(*sample);
        if !value.is_finite() || !(-1.0..=1.0).contains(&value) {
            return Err(invalid());
        }
        result.push(value);
    }
    Ok(result)
}

/// Admit the shape, settings, distinct ordered clips and inherited clock of a handoff.
///
/// # Errors
/// Rejects incomplete or mismatched arm identities, extents, or clock fields.
pub fn validate_arm(arm: &Arm) -> io::Result<()> {
    let edited = arm.arm == ArmKind::Edited;
    if arm.schema_version != 1
        || arm.settings_sha256 != settings_sha256(arm.workers)?
        || !arm.output.is_absolute()
        || arm.owner_started_tick == 0
        || arm.clock_frequency == 0
        || arm.work_deadline_tick <= arm.owner_started_tick
        || arm
            .clock_frequency
            .checked_mul(870)
            .is_none_or(|max| arm.work_deadline_tick - arm.owner_started_tick > max)
        || arm.adapter.is_some() != edited
        || arm.adapter_scale.is_some() != edited
        || arm
            .adapter_scale
            .is_some_and(|scale| !(0.0 < scale && scale <= 2.0))
        || !(1..=64).contains(&arm.clips.len())
        || [
            &arm.executable_sha256,
            &arm.plan_sha256,
            &arm.workload_sha256,
        ]
        .into_iter()
        .any(|hash| super::parse_sha256_hex(hash).is_err())
    {
        return Err(invalid());
    }
    let mut seen = BTreeSet::new();
    for clip in &arm.clips {
        let samples = usize::try_from(clip.bytes / 4).map_err(|_| invalid())?;
        if !seen.insert(&clip.sha256)
            || clip.bytes % 4 != 0
            || !(MIN_CLIP_SAMPLES..=MAX_CLIP_SAMPLES).contains(&samples)
        {
            return Err(invalid());
        }
    }
    for artifact in [&arm.model, &arm.derivation]
        .into_iter()
        .chain(arm.adapter.iter())
        .chain(&arm.clips)
    {
        if artifact.bytes == 0
            || !artifact.path.is_absolute()
            || super::parse_sha256_hex(&artifact.sha256).is_err()
        {
            return Err(invalid());
        }
    }
    if arm.derivation.bytes > 16 * 1024 * 1024 {
        return Err(invalid());
    }
    Ok(())
}

/// Match the arm's files against the locked reference and exact reviewed derivation.
///
/// # Errors
/// Rejects unrelated model, adapter or extraction identities.
pub fn verify_derivation(arm: &Arm, bytes: &[u8]) -> io::Result<()> {
    let lock: Value = serde_json::from_slice(MODEL_LOCK).map_err(io::Error::other)?;
    let reference_bytes = lock["bytes"].as_u64().ok_or_else(invalid)?;
    let reference_sha256 = lock["sha256"].as_str().ok_or_else(invalid)?;
    let receipt =
        super::speech_lora::AsrRecoveryReceipt::decode(bytes, reference_sha256, reference_bytes)?;
    let expected = match arm.arm {
        ArmKind::Original => (reference_bytes, reference_sha256),
        ArmKind::Smaller | ArmKind::Edited => receipt.base_pin(),
    };
    if (arm.model.bytes, arm.model.sha256.as_str()) != expected
        || arm
            .adapter
            .as_ref()
            .is_some_and(|pin| (pin.bytes, pin.sha256.as_str()) != receipt.adapter_pin())
        || u64::try_from(bytes.len()).map_err(|_| invalid())? != arm.derivation.bytes
        || super::tts_edit_capture::sha256(bytes)? != arm.derivation.sha256
    {
        return Err(invalid());
    }
    Ok(())
}

/// Value-free capture admission error.
#[must_use]
pub fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "Invalid frozen ASR edit capture.",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asr_edit_pcm_requires_native_extent_and_normalization() -> io::Result<()> {
        let original = (-0.0_f32).to_le_bytes().repeat(MIN_CLIP_SAMPLES);
        assert!(pcm(&original[..original.len() - 4]).is_err());
        assert_eq!(pcm(&original)?[0].to_bits(), (-0.0_f32).to_bits());
        assert!(pcm(&1.1_f32.to_le_bytes().repeat(MIN_CLIP_SAMPLES)).is_err());
        assert!(pcm(&f32::NAN.to_le_bytes().repeat(MIN_CLIP_SAMPLES)).is_err());
        assert_ne!(settings_sha256(4)?, settings_sha256(8)?);
        assert!(settings_sha256(19).is_err());
        Ok(())
    }
}
