//! Offline, bounded verification for stackable multi-rank `LoRA` GGUF adapters.

use crate::ArtifactError;
use std::{
    fs::File,
    path::{Path, PathBuf},
};

#[cfg(any(windows, test))]
mod format;
#[cfg(test)]
mod tests;
#[cfg(windows)]
mod windows;

/// Target admission policy for multi-rank `LoRA` GGUF verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MultiRankEnvelope {
    /// Excludes FFN gating (`ffn_gate`, `ffn_up`) and quantized recurrent outputs (`ssm_out`).
    NpuFriendly,
    /// Permits all valid linear projections except token/output embeddings and `ssm_out`/norms.
    FullMatrix,
}

/// Verified multi-rank `LoRA` GGUF adapter holding deny-write/deny-delete Windows read locks.
pub struct VerifiedMultiRankAdapter {
    path: PathBuf,
    bytes: u64,
    sha256: String,
    max_rank: u16,
    target_count: usize,
    payload_bytes: u64,
    uniform_factor_dtype: Option<&'static str>,
    envelope: MultiRankEnvelope,
    _handles: Vec<File>,
}

impl VerifiedMultiRankAdapter {
    /// Canonical filesystem path of the verified multi-rank adapter.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Exact byte length of the verified GGUF file.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Lowercase 64-character hexadecimal SHA-256 digest of the complete file.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Maximum `LoRA` rank observed across all target `(lora_a, lora_b)` pairs.
    #[must_use]
    pub const fn max_rank(&self) -> u16 {
        self.max_rank
    }

    /// Number of verified target matrix pairs.
    #[must_use]
    pub const fn target_count(&self) -> usize {
        self.target_count
    }

    /// Total unpadded factor tensor payload bytes across all verified tensors.
    #[must_use]
    pub const fn payload_bytes(&self) -> u64 {
        self.payload_bytes
    }

    /// Lowercase storage type shared by all tensors, when every factor uses one type.
    #[must_use]
    pub const fn uniform_factor_dtype(&self) -> Option<&'static str> {
        self.uniform_factor_dtype
    }

    /// Policy envelope enforced during verification.
    #[must_use]
    pub const fn envelope(&self) -> MultiRankEnvelope {
        self.envelope
    }

    /// Read-only locked leaf file handle held until this guard drops.
    #[must_use]
    pub fn file(&self) -> Option<&File> {
        self._handles.last()
    }
}

/// Offline verify a stackable multi-rank `LoRA` GGUF adapter while retaining Windows
/// ancestor and leaf file locks until the returned guard is dropped.
///
/// # Errors
/// Rejects unsafe/non-Windows paths, files larger than `max_bytes`, invalid GGUF v3
/// headers or alignments, disallowed targets, unpaired/mismatched factor tensors,
/// ranks above `max_rank_limit`, or nonfinite/overflowed `F16`/`F32` weights.
pub fn verify_multi_rank_lora_gguf(
    path: &Path,
    max_rank_limit: u16,
    max_bytes: u64,
    envelope: MultiRankEnvelope,
) -> Result<VerifiedMultiRankAdapter, ArtifactError> {
    verify(path, max_rank_limit, max_bytes, envelope)
}

/// Verify an explicit primary or extra chat LoRA against the launcher's shared
/// 32-rank, 512 MiB, NPU-friendly envelope. Pinned release locks have their
/// own independently reviewed limits.
///
/// # Errors
/// Rejects the same file and format violations as
/// [`verify_multi_rank_lora_gguf`].
pub fn verify_explicit_chat_lora_gguf(
    path: &Path,
) -> Result<VerifiedMultiRankAdapter, ArtifactError> {
    verify_multi_rank_lora_gguf(path, 32, 512 * 1024 * 1024, MultiRankEnvelope::NpuFriendly)
}

/// Validate the contents and compare the factor inventory of a digest-verified adapter.
///
/// The caller must hold the same file open with write and replacement excluded
/// from digest verification through this check and any subsequent publication.
///
/// # Errors
/// Rejects a length mismatch, invalid GGUF layout, disallowed targets, ranks
/// above the supplied maximum, or nonfinite factors.
#[cfg(windows)]
pub fn matches_multi_rank_lora_metadata(
    file: &mut File,
    bytes: u64,
    max_rank: u16,
    target_count: usize,
    dtype: &str,
    envelope: MultiRankEnvelope,
) -> Result<bool, ArtifactError> {
    if bytes == 0 || file.metadata().map_err(|_| ArtifactError::Path)?.len() != bytes {
        return Err(ArtifactError::Identity);
    }
    let plan = format::validate_locked_file_stream(file, bytes, max_rank, envelope)?;
    Ok(plan.max_rank == max_rank
        && plan.target_count == target_count
        && plan.uniform_factor_dtype == Some(dtype))
}

#[cfg(windows)]
use windows::verify;

#[cfg(not(windows))]
fn verify(
    _path: &Path,
    _max_rank_limit: u16,
    _max_bytes: u64,
    _envelope: MultiRankEnvelope,
) -> Result<VerifiedMultiRankAdapter, ArtifactError> {
    Err(ArtifactError::Configuration)
}

#[cfg(all(test, not(windows)))]
#[test]
fn locked_verification_is_unavailable_without_windows() {
    assert_eq!(
        verify_multi_rank_lora_gguf(
            Path::new("unused.gguf"),
            16,
            4096,
            MultiRankEnvelope::NpuFriendly,
        )
        .err(),
        Some(ArtifactError::Configuration)
    );
}
