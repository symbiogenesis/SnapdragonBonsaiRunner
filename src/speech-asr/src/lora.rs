//! Optional low-rank and coefficient-sparse `LoRA` projection overlays for Qwen3-ASR.
//!
//! Provides memory-budgeted dense and `u16`-indexed sparse `A` adapters with bit-exact
//! `scale == 0.0` bypass, finite/shape validation, and zero-partial-mutation error safety.
#![forbid(unsafe_code)]

use std::{collections::HashMap, io};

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

    fn dot(&self, input: &[f32]) -> f32 {
        let mut sum = 0.0_f32;
        for (&index, &value) in self.indices.iter().zip(&self.values) {
            sum += value * input[usize::from(index)];
        }
        sum
    }
}

/// Storage layout for the down-projection matrix `A` (`[rank, in_dim]`).
#[derive(Clone, Debug, PartialEq)]
pub enum AsrLoraDownStorage {
    /// Dense row-major `F32` coefficients `[rank * in_dim]`.
    Dense(Vec<f32>),
    /// Coefficient-sparse rows (`rank` rows of ascending `u16` indices and `f32` values).
    Sparse(Vec<SparseLoraRow>),
}

/// Reusable workspace avoiding per-call heap allocations in hot `LoRA` projection paths.
#[derive(Clone, Debug, Default)]
pub struct AsrLoraScratch {
    mid: Vec<f32>,
    staged_row: Vec<f32>,
    staged_batch: Vec<f32>,
}

/// Optional rank-one or low-rank `LoRA` adapter patch for a single ASR linear projection.
#[derive(Clone, Debug, PartialEq)]
pub struct AsrLoraProjectionPatch {
    /// Input feature dimension.
    pub in_dim: usize,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Adapter rank (`>= 1`).
    pub rank: usize,
    /// `LoRA` scaling `alpha / rank`.
    pub alpha_over_rank: f32,
    /// Runtime adapter strength (`0.0` guarantees bit-exact base identity).
    pub scale: f32,
    /// Down-projection `A` (`[rank, in_dim]`), either dense `F32` or coefficient-sparse.
    pub lora_a: AsrLoraDownStorage,
    /// Up-projection `B` (`[out_dim, rank]`) in row-major `F32` order.
    pub lora_b: Vec<f32>,
}

impl AsrLoraProjectionPatch {
    /// Construct and validate a dense `F32` ASR `LoRA` projection patch.
    ///
    /// # Errors
    /// Rejects invalid geometry, mismatched buffer lengths, and nonfinite parameters/weights.
    pub fn dense(
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha_over_rank: f32,
        scale: f32,
        lora_a: Vec<f32>,
        lora_b: Vec<f32>,
    ) -> io::Result<Self> {
        let patch = Self {
            in_dim,
            out_dim,
            rank,
            alpha_over_rank,
            scale,
            lora_a: AsrLoraDownStorage::Dense(lora_a),
            lora_b,
        };
        patch.validate()?;
        Ok(patch)
    }

    /// Construct and validate a coefficient-sparse ASR `LoRA` projection patch.
    ///
    /// # Errors
    /// Rejects invalid geometry, unsorted/out-of-range sparse indices, and nonfinite weights.
    pub fn sparse(
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha_over_rank: f32,
        scale: f32,
        rows: Vec<SparseLoraRow>,
        lora_b: Vec<f32>,
    ) -> io::Result<Self> {
        let patch = Self {
            in_dim,
            out_dim,
            rank,
            alpha_over_rank,
            scale,
            lora_a: AsrLoraDownStorage::Sparse(rows),
            lora_b,
        };
        patch.validate()?;
        Ok(patch)
    }

    /// Construct and validate a rank-one coefficient-sparse ASR `LoRA` patch.
    ///
    /// # Errors
    /// Rejects invalid geometry, unsorted/out-of-range sparse indices, and nonfinite weights.
    pub fn sparse_rank1(
        in_dim: usize,
        out_dim: usize,
        alpha_over_rank: f32,
        scale: f32,
        indices: Vec<u16>,
        values: Vec<f32>,
        lora_b: Vec<f32>,
    ) -> io::Result<Self> {
        Self::sparse(
            in_dim,
            out_dim,
            1,
            alpha_over_rank,
            scale,
            vec![SparseLoraRow { indices, values }],
            lora_b,
        )
    }

    /// Validate internal patch dimensions, finiteness, and sparse-index invariants.
    ///
    /// # Errors
    /// Rejects zero dimensions/rank, mismatched lengths, unsorted/out-of-bounds sparse
    /// indices, or nonfinite scales/coefficients.
    pub fn validate(&self) -> io::Result<()> {
        if self.in_dim == 0 || self.out_dim == 0 || self.rank == 0 {
            return Err(invalid_input(
                "LoRA patch dimensions and rank must be positive.",
            ));
        }
        if !self.alpha_over_rank.is_finite() || !self.scale.is_finite() {
            return Err(invalid_data(
                "LoRA patch scale and alpha_over_rank must be finite.",
            ));
        }
        if !(0.0_f32..=2.0_f32).contains(&self.scale) {
            return Err(invalid_input(
                "ASR LoRA scale must be finite and in 0.0..=2.0.",
            ));
        }
        let expected_b = self
            .out_dim
            .checked_mul(self.rank)
            .ok_or_else(|| invalid_input("LoRA B dimension product overflowed."))?;
        if self.lora_b.len() != expected_b {
            return Err(invalid_input("Invalid LoRA B projection dimensions."));
        }
        ensure_finite(&self.lora_b, "LoRA B weights contain nonfinite value.")?;

        match &self.lora_a {
            AsrLoraDownStorage::Dense(values) => {
                let expected_a = self
                    .rank
                    .checked_mul(self.in_dim)
                    .ok_or_else(|| invalid_input("LoRA A dimension product overflowed."))?;
                if values.len() != expected_a {
                    return Err(invalid_input("Invalid dense LoRA A dimensions."));
                }
                ensure_finite(values, "Dense LoRA A weights contain nonfinite value.")?;
            }
            AsrLoraDownStorage::Sparse(rows) => {
                if rows.len() != self.rank {
                    return Err(invalid_input(
                        "Sparse LoRA A row count must equal patch rank.",
                    ));
                }
                for row in rows {
                    row.validate(self.in_dim)?;
                }
            }
        }
        Ok(())
    }

    /// Validate patch invariants against an expected `(in_dim, out_dim)` projection site.
    ///
    /// # Errors
    /// Rejects mismatched site dimensions or invalid internal patch state.
    pub fn validate_shape(&self, in_dim: usize, out_dim: usize) -> io::Result<()> {
        self.validate()?;
        if in_dim != self.in_dim || out_dim != self.out_dim {
            return Err(invalid_input(
                "LoRA patch dimensions do not match projection site.",
            ));
        }
        Ok(())
    }

    /// Total factor payload bytes (`lora_a` dense `F32` or `u16+f32` sparse + dense `lora_b`).
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        let a_bytes = match &self.lora_a {
            AsrLoraDownStorage::Dense(values) => values.len().saturating_mul(4),
            AsrLoraDownStorage::Sparse(rows) => rows.iter().map(SparseLoraRow::storage_bytes).sum(),
        };
        let b_bytes = self.lora_b.len().saturating_mul(4);
        a_bytes.saturating_add(b_bytes)
    }

    /// Equivalent dense `F32` storage bytes for `lora_a` + `lora_b`.
    #[must_use]
    pub const fn dense_storage_bytes(&self) -> usize {
        self.rank
            .saturating_mul(self.in_dim)
            .saturating_add(self.out_dim.saturating_mul(self.rank))
            .saturating_mul(4)
    }

    /// Count of nonzero coefficients stored in `lora_a`.
    #[must_use]
    pub fn nonzero_a_count(&self) -> usize {
        match &self.lora_a {
            AsrLoraDownStorage::Dense(values) => values.iter().filter(|&&v| v != 0.0_f32).count(),
            AsrLoraDownStorage::Sparse(rows) => rows.iter().map(|r| r.values.len()).sum(),
        }
    }

    /// Add `scale * alpha_over_rank * (lora_b @ (lora_a @ input))` onto `output`.
    ///
    /// When `scale == 0.0`, validates dimensions/patch and returns immediately without
    /// modifying `output` (bit-exact `0-ULP` base identity). Rejects nonfinite inputs,
    /// intermediate activations, or accumulated outputs without partially mutating `output`.
    ///
    /// # Errors
    /// Rejects shape mismatches, invalid patches, or nonfinite inputs/outputs.
    pub fn apply(&self, input: &[f32], output: &mut [f32]) -> io::Result<()> {
        let mut scratch = AsrLoraScratch::default();
        self.apply_with_scratch(input, output, &mut scratch)
    }

    /// Add `scale * alpha_over_rank * (lora_b @ (lora_a @ input))` onto `output`,
    /// reusing `scratch` to avoid per-call heap allocations.
    ///
    /// # Errors
    /// Rejects shape mismatches, invalid patches, or nonfinite inputs/outputs without
    /// partially mutating `output`.
    pub fn apply_with_scratch(
        &self,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut AsrLoraScratch,
    ) -> io::Result<()> {
        self.apply_with_buffers(input, output, &mut scratch.mid, &mut scratch.staged_row)
    }

    pub(crate) fn apply_prevalidated_with_scratch(
        &self,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut AsrLoraScratch,
    ) -> io::Result<()> {
        self.apply_prevalidated_with_buffers(
            input,
            output,
            &mut scratch.mid,
            &mut scratch.staged_row,
        )
    }

    fn apply_with_buffers(
        &self,
        input: &[f32],
        output: &mut [f32],
        mid_buf: &mut Vec<f32>,
        staged_row_buf: &mut Vec<f32>,
    ) -> io::Result<()> {
        self.validate()?;
        self.apply_prevalidated_with_buffers(input, output, mid_buf, staged_row_buf)
    }

    pub(crate) fn apply_prevalidated_with_buffers(
        &self,
        input: &[f32],
        output: &mut [f32],
        mid_buf: &mut Vec<f32>,
        staged_row_buf: &mut Vec<f32>,
    ) -> io::Result<()> {
        if input.len() != self.in_dim || output.len() != self.out_dim {
            return Err(invalid_input(
                "LoRA patch dimensions do not match projection site.",
            ));
        }
        if self.scale == 0.0_f32 {
            return Ok(());
        }
        ensure_finite(input, "LoRA input activation contains nonfinite value.")?;
        ensure_finite(output, "LoRA base output contains nonfinite value.")?;

        let eff_scale = self.scale * self.alpha_over_rank;
        if !eff_scale.is_finite() {
            return Err(invalid_data("Effective LoRA scale overflowed f32."));
        }

        mid_buf.resize(self.rank, 0.0_f32);
        let mid = &mut mid_buf[..self.rank];
        match &self.lora_a {
            AsrLoraDownStorage::Dense(values) => {
                for (r, mid_slot) in mid.iter_mut().enumerate() {
                    let row = &values[r * self.in_dim..(r + 1) * self.in_dim];
                    let mut sum = 0.0_f32;
                    for (&w, &x) in row.iter().zip(input) {
                        sum += w * x;
                    }
                    *mid_slot = sum * eff_scale;
                }
            }
            AsrLoraDownStorage::Sparse(rows) => {
                for (r, mid_slot) in mid.iter_mut().enumerate() {
                    *mid_slot = rows[r].dot(input) * eff_scale;
                }
            }
        }
        ensure_finite(
            mid,
            "LoRA intermediate projection produced nonfinite value.",
        )?;

        staged_row_buf.resize(self.out_dim, 0.0_f32);
        let staged = &mut staged_row_buf[..self.out_dim];
        for (o, (&base, dst)) in output.iter().zip(staged.iter_mut()).enumerate() {
            let b_row = &self.lora_b[o * self.rank..(o + 1) * self.rank];
            let mut delta = 0.0_f32;
            for (&b, &m) in b_row.iter().zip(mid.iter()) {
                delta += b * m;
            }
            let combined = base + delta;
            if !combined.is_finite() {
                return Err(invalid_data("LoRA patch output produced nonfinite value."));
            }
            *dst = combined;
        }
        output.copy_from_slice(staged);
        Ok(())
    }
}

/// Named collection of `LoRA` projection overlays attached to a shared ASR decoder.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AsrLoraAdapter {
    /// Adapter profile identifier.
    pub name: String,
    /// Map from ASR GGUF tensor name (e.g. `"dec.blocks.0.attn.q.weight"`) to its `LoRA` patch.
    pub patches: HashMap<String, AsrLoraProjectionPatch>,
}

impl AsrLoraAdapter {
    /// Construct and validate a named ASR `LoRA` adapter.
    ///
    /// # Errors
    /// Rejects empty adapter names, empty tensor site names, or invalid patches.
    pub fn new(
        name: impl Into<String>,
        patches: HashMap<String, AsrLoraProjectionPatch>,
    ) -> io::Result<Self> {
        let adapter = Self {
            name: name.into(),
            patches,
        };
        adapter.validate()?;
        Ok(adapter)
    }

    /// Validate the adapter name, site keys, and every contained projection patch.
    ///
    /// # Errors
    /// Rejects empty names/keys or invalid projection patches.
    pub fn validate(&self) -> io::Result<()> {
        if self.name.trim().is_empty() {
            return Err(invalid_input("ASR LoRA adapter name must not be empty."));
        }
        for (site, patch) in &self.patches {
            if site.trim().is_empty() {
                return Err(invalid_input("ASR LoRA patch site key must not be empty."));
            }
            patch.validate()?;
        }
        Ok(())
    }

    /// Total factor payload bytes across all patches in this adapter.
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.patches
            .values()
            .map(AsrLoraProjectionPatch::storage_bytes)
            .sum()
    }

    /// Override runtime `scale` across all contained patches (`0.0..=2.0`).
    ///
    /// # Errors
    /// Rejects nonfinite or out-of-range scales outside `0.0..=2.0`.
    pub fn apply_scale(&mut self, scale: f32) -> io::Result<()> {
        if !scale.is_finite() || !(0.0_f32..=2.0_f32).contains(&scale) {
            return Err(invalid_input(
                "ASR LoRA scale must be finite and in 0.0..=2.0.",
            ));
        }
        for patch in self.patches.values_mut() {
            patch.scale = scale;
        }
        Ok(())
    }

    /// Apply the patch registered for `site` onto `output` (no-op if `site` has no patch).
    ///
    /// # Errors
    /// Rejects shape mismatches, invalid patches, or nonfinite activations/outputs without
    /// partially mutating `output`.
    pub fn apply(&self, site: &str, input: &[f32], output: &mut [f32]) -> io::Result<()> {
        let mut scratch = AsrLoraScratch::default();
        self.apply_with_scratch(site, input, output, &mut scratch)
    }

    /// Apply the patch registered for `site` onto `output` reusing `scratch`.
    ///
    /// # Errors
    /// Rejects shape mismatches, invalid patches, or nonfinite activations/outputs without
    /// partially mutating `output`.
    pub fn apply_with_scratch(
        &self,
        site: &str,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut AsrLoraScratch,
    ) -> io::Result<()> {
        let Some(patch) = self.patches.get(site) else {
            return Ok(());
        };
        patch.apply_with_scratch(input, output, scratch)
    }

    /// Apply the patch registered for `site` across `rows` contiguous activations without
    /// partial mutation if any row fails or becomes nonfinite.
    ///
    /// # Errors
    /// Rejects mismatched batch slice sizes, invalid patches, or nonfinite outputs.
    pub fn apply_batch(
        &self,
        site: &str,
        inputs: &[f32],
        outputs: &mut [f32],
        rows: usize,
    ) -> io::Result<()> {
        let mut scratch = AsrLoraScratch::default();
        self.apply_batch_with_scratch(site, inputs, outputs, rows, &mut scratch)
    }

    /// Apply the patch registered for `site` across `rows` contiguous activations reusing
    /// `scratch` without partial mutation if any row fails or becomes nonfinite.
    ///
    /// # Errors
    /// Rejects mismatched batch slice sizes, invalid patches, or nonfinite outputs.
    pub fn apply_batch_with_scratch(
        &self,
        site: &str,
        inputs: &[f32],
        outputs: &mut [f32],
        rows: usize,
        scratch: &mut AsrLoraScratch,
    ) -> io::Result<()> {
        let Some(patch) = self.patches.get(site) else {
            return Ok(());
        };
        patch.validate()?;
        let expected_in = rows
            .checked_mul(patch.in_dim)
            .ok_or_else(|| invalid_input("LoRA batch input extent overflowed."))?;
        let expected_out = rows
            .checked_mul(patch.out_dim)
            .ok_or_else(|| invalid_input("LoRA batch output extent overflowed."))?;
        if inputs.len() != expected_in || outputs.len() != expected_out {
            return Err(invalid_input(
                "LoRA batch activation lengths do not match site dimensions.",
            ));
        }
        if rows == 0 || patch.scale == 0.0_f32 {
            return Ok(());
        }
        scratch.staged_batch.clear();
        scratch.staged_batch.extend_from_slice(outputs);
        let staged_rows = &mut scratch.staged_batch[..expected_out];
        for (in_row, out_row) in inputs
            .chunks_exact(patch.in_dim)
            .zip(staged_rows.chunks_exact_mut(patch.out_dim))
        {
            patch.apply_prevalidated_with_buffers(
                in_row,
                out_row,
                &mut scratch.mid,
                &mut scratch.staged_row,
            )?;
        }
        outputs.copy_from_slice(&scratch.staged_batch[..expected_out]);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_and_sparse_patches_match_math_and_bypass_zero_scale() -> io::Result<()> {
        let dense = AsrLoraProjectionPatch::dense(
            4,
            2,
            1,
            2.0,
            0.5,
            vec![1.0, 0.0, -2.0, 3.0],
            vec![0.5, -1.5],
        )?;
        let sparse = AsrLoraProjectionPatch::sparse_rank1(
            4,
            2,
            2.0,
            0.5,
            vec![0, 2, 3],
            vec![1.0, -2.0, 3.0],
            vec![0.5, -1.5],
        )?;
        assert_eq!(dense.storage_bytes(), 24);
        assert_eq!(sparse.storage_bytes(), 26);

        let sparse_pruned = AsrLoraProjectionPatch::sparse_rank1(
            4,
            2,
            2.0,
            0.5,
            vec![0, 3],
            vec![1.0, 3.0],
            vec![0.5, -1.5],
        )?;
        assert_eq!(sparse_pruned.storage_bytes(), 20);

        let input = [2.0_f32, 5.0, -1.0, 4.0];
        let mut out_dense = [1.0_f32, -2.0];
        let mut out_sparse = [1.0_f32, -2.0];
        dense.apply(&input, &mut out_dense)?;
        sparse.apply(&input, &mut out_sparse)?;
        assert_eq!(out_dense, out_sparse);
        // dot(a, input) = 2 + 2 + 12 = 16; eff_scale = 1.0; b * 16 = [8.0, -24.0]
        assert_eq!(out_dense, [9.0, -26.0]);

        // Zero scale is bit-exact identity (even preserving -0.0).
        let zero = AsrLoraProjectionPatch::sparse_rank1(
            4,
            2,
            2.0,
            0.0,
            vec![0, 3],
            vec![1.0, 3.0],
            vec![0.5, -1.5],
        )?;
        let mut unchanged = [-0.0_f32, 3.25];
        let before = [unchanged[0].to_bits(), unchanged[1].to_bits()];
        zero.apply(&input, &mut unchanged)?;
        assert_eq!([unchanged[0].to_bits(), unchanged[1].to_bits()], before);
        Ok(())
    }

    #[test]
    fn nonfinite_output_is_rejected_without_partial_mutation() -> io::Result<()> {
        let patch = AsrLoraProjectionPatch::dense(
            2,
            2,
            1,
            1.0,
            1.0,
            vec![1.0, 1.0],
            // First row stays finite, second row overflows f32::MAX.
            vec![1.0, f32::MAX],
        )?;
        let mut output = [2.0_f32, f32::MAX];
        let snapshot = output;
        let err = patch.apply(&[2.0, 2.0], &mut output);
        assert!(err.is_err());
        assert_eq!(output, snapshot);

        let mut adapter_patches = HashMap::new();
        adapter_patches.insert("dec.blocks.0.attn.q.weight".into(), patch);
        let adapter = AsrLoraAdapter::new("overflow-test", adapter_patches)?;
        let mut batch_out = [1.0_f32, 1.0, 2.0, f32::MAX];
        let batch_snap = batch_out;
        assert!(
            adapter
                .apply_batch(
                    "dec.blocks.0.attn.q.weight",
                    &[1.0, 1.0, 2.0, 2.0],
                    &mut batch_out,
                    2,
                )
                .is_err()
        );
        assert_eq!(batch_out, batch_snap);
        Ok(())
    }

    #[test]
    fn validates_sparse_index_ordering_and_bounds() {
        assert!(
            AsrLoraProjectionPatch::sparse_rank1(
                4,
                2,
                1.0,
                1.0,
                vec![2, 1],
                vec![1.0, 2.0],
                vec![1.0, 1.0]
            )
            .is_err()
        );
        assert!(
            AsrLoraProjectionPatch::sparse_rank1(
                4,
                2,
                1.0,
                1.0,
                vec![1, 1],
                vec![1.0, 2.0],
                vec![1.0, 1.0]
            )
            .is_err()
        );
        assert!(
            AsrLoraProjectionPatch::sparse_rank1(
                4,
                2,
                1.0,
                1.0,
                vec![4],
                vec![1.0],
                vec![1.0, 1.0]
            )
            .is_err()
        );
        assert!(
            AsrLoraProjectionPatch::sparse_rank1(
                4,
                2,
                1.0,
                1.0,
                vec![0],
                vec![f32::NAN],
                vec![1.0, 1.0]
            )
            .is_err()
        );
    }

    #[test]
    fn scratch_reuses_buffers_without_reallocating_across_calls() -> io::Result<()> {
        let patch = AsrLoraProjectionPatch::sparse_rank1(
            4,
            2,
            1.0,
            1.0,
            vec![0, 2],
            vec![1.0, -2.0],
            vec![0.5, 1.5],
        )?;
        let mut patches = HashMap::new();
        patches.insert("dec.blocks.0.attn.q.weight".into(), patch);
        let adapter = AsrLoraAdapter::new("scratch-reuse", patches)?;

        let mut scratch = AsrLoraScratch::default();
        let inputs = [1.0_f32, 0.0, 2.0, 0.0, -1.0, 0.0, 1.0, 0.0];
        let mut outputs = [0.0_f32; 4];
        adapter.apply_batch_with_scratch(
            "dec.blocks.0.attn.q.weight",
            &inputs,
            &mut outputs,
            2,
            &mut scratch,
        )?;
        let caps = (
            scratch.mid.as_ptr(),
            scratch.mid.capacity(),
            scratch.staged_row.as_ptr(),
            scratch.staged_row.capacity(),
            scratch.staged_batch.as_ptr(),
            scratch.staged_batch.capacity(),
        );

        let mut out_again = [0.0_f32; 4];
        adapter.apply_batch_with_scratch(
            "dec.blocks.0.attn.q.weight",
            &inputs,
            &mut out_again,
            2,
            &mut scratch,
        )?;
        assert_eq!(outputs, out_again);
        assert_eq!(
            (
                scratch.mid.as_ptr(),
                scratch.mid.capacity(),
                scratch.staged_row.as_ptr(),
                scratch.staged_row.capacity(),
                scratch.staged_batch.as_ptr(),
                scratch.staged_batch.capacity(),
            ),
            caps
        );
        Ok(())
    }
}
