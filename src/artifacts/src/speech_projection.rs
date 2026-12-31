//! Storage and validation shared by ASR and Talker projection patches.
//! Artifact intake additionally checks the serialized format and rank limit.

use std::io;

/// Target speech runtime family for a `LoRA` artifact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "speech-lora", derive(serde::Deserialize, serde::Serialize))]
#[cfg_attr(feature = "speech-lora", serde(rename_all = "kebab-case"))]
pub enum SpeechTarget {
    /// Qwen3-TTS Talker `LoRA` adapter (`talker.blk.*`).
    Tts,
    /// Qwen3-ASR decoder `LoRA` adapter (`dec.blocks.*`).
    Asr,
}

fn invalid_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn invalid_data(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn ensure_finite(values: &[f32], message: &str) -> io::Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(invalid_data(message));
    }
    Ok(())
}

/// One row of a coefficient-sparse down-projection matrix `A` (`[in_dim]`).
///
/// Column `indices` must be strictly ascending and strictly less than `in_dim`,
/// matching `values` element-for-element with finite `f32` coefficients.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "speech-lora", derive(serde::Deserialize, serde::Serialize))]
#[cfg_attr(
    feature = "speech-lora",
    serde(rename_all = "camelCase", deny_unknown_fields)
)]
pub struct SparseLoraRow {
    /// Strictly ascending `u16` input-feature column indices.
    pub indices: Vec<u16>,
    /// Finite `f32` coefficients corresponding 1-to-1 with `indices`.
    pub values: Vec<f32>,
}

impl SparseLoraRow {
    /// Validate row indices, value finiteness, and column bounds against `in_dim`.
    ///
    /// # Errors
    /// Rejects length mismatches, out-of-range or unsorted/duplicate indices,
    /// `in_dim > 65_536`, and nonfinite values.
    pub fn validate(&self, in_dim: usize) -> io::Result<()> {
        if in_dim > usize::from(u16::MAX) + 1 {
            return Err(invalid_input(
                "Sparse LoRA row in_dim exceeds u16 index capacity (65536).",
            ));
        }
        if self.indices.len() != self.values.len() {
            return Err(invalid_input(
                "Sparse LoRA row indices and values lengths must match.",
            ));
        }
        let mut prev: Option<u16> = None;
        for (&index, &value) in self.indices.iter().zip(&self.values) {
            if usize::from(index) >= in_dim {
                return Err(invalid_input("Sparse LoRA column index exceeds in_dim."));
            }
            if let Some(last) = prev
                && index <= last
            {
                return Err(invalid_input(
                    "Sparse LoRA column indices must be strictly ascending.",
                ));
            }
            prev = Some(index);
            if !value.is_finite() {
                return Err(invalid_data("Sparse LoRA row contains nonfinite value."));
            }
        }
        Ok(())
    }

    /// Raw sparse payload byte size (`indices` `u16` + `values` `f32`, 6 bytes per entry).
    #[must_use]
    pub const fn storage_bytes(&self) -> usize {
        self.indices.len().saturating_mul(6)
    }

    /// Accumulate one prevalidated row in ascending input order.
    ///
    /// # Panics
    /// Panics if any index is outside the input. Call [`Self::validate`] first.
    #[must_use]
    pub fn dot(&self, input: &[f32]) -> f32 {
        let mut sum = 0.0_f32;
        for (&index, &value) in self.indices.iter().zip(&self.values) {
            sum += value * input[usize::from(index)];
        }
        sum
    }
}

/// Storage layout for the down-projection matrix `A` (`[rank, in_dim]`).
#[derive(Clone, Debug, PartialEq)]
pub enum LoraDownStorage {
    /// Dense row-major `F32` coefficients `[rank * in_dim]`.
    Dense(Vec<f32>),
    /// Coefficient-sparse rows (`rank` rows of ascending `u16` indices and `f32` values).
    Sparse(Vec<SparseLoraRow>),
}

impl LoraDownStorage {
    /// Check both factors, rank, dimensions, scales, and coefficient finiteness.
    /// The target selects the existing engine-specific diagnostics.
    pub fn validate_projection(
        &self,
        target: SpeechTarget,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha_over_rank: f32,
        scale: f32,
        lora_b: &[f32],
    ) -> io::Result<()> {
        if in_dim == 0 || out_dim == 0 || rank == 0 {
            return Err(invalid_input(
                "LoRA patch dimensions and rank must be positive.",
            ));
        }
        if !alpha_over_rank.is_finite() || !scale.is_finite() {
            return Err(invalid_data(
                "LoRA patch scale and alpha_over_rank must be finite.",
            ));
        }
        if !(0.0_f32..=2.0_f32).contains(&scale) {
            return Err(invalid_input(match target {
                SpeechTarget::Asr => "ASR LoRA scale must be finite and in 0.0..=2.0.",
                SpeechTarget::Tts => "Talker LoRA scale must be finite and in 0.0..=2.0.",
            }));
        }
        let expected_b = out_dim.checked_mul(rank).ok_or_else(|| {
            invalid_input(match target {
                SpeechTarget::Asr => "LoRA B dimension product overflowed.",
                SpeechTarget::Tts => "LoRA B dimensions overflowed.",
            })
        })?;
        if lora_b.len() != expected_b {
            return Err(invalid_input("Invalid LoRA B projection dimensions."));
        }
        ensure_finite(lora_b, "LoRA B weights contain nonfinite value.")?;

        match self {
            Self::Dense(values) => {
                let expected_a = rank.checked_mul(in_dim).ok_or_else(|| {
                    invalid_input(match target {
                        SpeechTarget::Asr => "LoRA A dimension product overflowed.",
                        SpeechTarget::Tts => "LoRA A dimensions overflowed.",
                    })
                })?;
                if values.len() != expected_a {
                    return Err(invalid_input("Invalid dense LoRA A dimensions."));
                }
                ensure_finite(values, "Dense LoRA A weights contain nonfinite value.")?;
            }
            Self::Sparse(rows) => {
                if rows.len() != rank {
                    return Err(invalid_input(
                        "Sparse LoRA A row count must equal patch rank.",
                    ));
                }
                for row in rows {
                    row.validate(in_dim)?;
                }
            }
        }
        Ok(())
    }

    /// Bytes of dense or sparse down-projection coefficients.
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        match self {
            Self::Dense(values) => values.len().saturating_mul(4),
            Self::Sparse(rows) => rows.iter().map(SparseLoraRow::storage_bytes).sum(),
        }
    }
}
