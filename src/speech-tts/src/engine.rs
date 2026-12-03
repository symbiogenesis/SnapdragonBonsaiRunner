//! Pure-Rust Qwen3-TTS engine (`Talker`, `CodePredictor`, `LoRA` overlays,
//! and Bonsai-style ternary `PQ2_0`/`PTQ1_0` with Hadamard folding).
//!
//! Implements the pure-Rust execution stack for `Qwen3-TTS-12Hz-1.7B-VoiceDesign` and `Base`:
//! - 28-layer `Talker` transformer (`RMSNorm`, GQA with QK-norm, 3D `MRoPE` / 1D NEOX `RoPE`, `SwiGLU`, KV cache).
//! - Weight formats: `F32`, `Q8_0`, and Bonsai-style group-128 ternary `PQ2_0` / lossless `PTQ1_0`
//!   dual-bitplane repack with block-1024 Sylvester Walsh–Hadamard + sign folding (`prism.hadamard.*`).
//! - Optional low-rank / rank-one `LoRA` adapter overlays (`TalkerLoraAdapter`) with bit-exact
//!   loaded-at-zero (`scale == 0.0`) identity.
//! - 5-layer `CodePredictor` (`mtp_proj`, 15 residual codebooks `1..=15`) with decoupled
//!   `subtalker_*` sampling parameters.
//!
//! Execution is CPU-only. Signed Hexagon dispatch, placement and shared-cache
//! ownership require a separately qualified implementation; no queue protocol
//! or device execution is supplied by this module.
#![forbid(unsafe_code)]
#![expect(
    clippy::missing_errors_doc,
    reason = "Internal tensor, quantization, and layer shape checks return io::ErrorKind::InvalidInput or InvalidData."
)]

use std::{
    collections::HashMap,
    io,
    sync::atomic::{AtomicBool, Ordering},
};

use fearless_simd::{Level, dispatch, f32x4, i32x4, prelude::*};

use crate::{
    numerics::{axpy_pair_simd, axpy_simd, f32_dot_pair_simd, f32_dot_simd, usize_to_f32},
    sampling,
};

pub(crate) mod decoder_workspace;
mod kv_append;
mod packed;
pub(crate) mod predictor_workspace;
mod projection_layout;
pub(crate) mod row_workers;

/// Number of residual acoustic codebooks predicted by `CodePredictor` (`15`).
pub const NUM_ACOUSTIC_CODEBOOKS: usize = 15;
pub(super) const STEADY_STREAM_CHUNK_FRAMES: usize = 8;

// Emit the first 12.5 Hz codec frame promptly, then reach the steady chunk size.
pub(super) const fn stream_chunk_frames(chunk_index: usize) -> usize {
    match chunk_index {
        0 => 1,
        1 => 2,
        2 => 4,
        _ => STEADY_STREAM_CHUNK_FRAMES,
    }
}

/// Total RVQ codebooks per 12.5 Hz frame (`1` semantic + `15` acoustic = `16`).
pub const TOTAL_CODE_GROUPS: usize = 16;

/// Decoupled sampling parameters for `Talker` (codebook 0) vs. `CodePredictor` (codebooks `1..=15`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecoupledSamplingParams {
    /// `Talker` semantic temperature (`0.9` for `VoiceDesign`, `0.85` for `Base` synthesis).
    pub temperature: f32,
    /// `Talker` semantic top-k (`50`).
    pub top_k: i32,
    /// `Talker` semantic top-p (`1.0` for `VoiceDesign`, `0.9` for `Base` synthesis).
    pub top_p: f32,
    /// Windowed (`72`-token) repetition penalty (`1.05`).
    pub repetition_penalty: f32,
    /// `CodePredictor` acoustic temperature (`0.9` for `VoiceDesign`, `0.6` for `Base` synthesis).
    pub subtalker_temperature: f32,
    /// `CodePredictor` acoustic top-k (`50`).
    pub subtalker_top_k: i32,
    /// `CodePredictor` acoustic top-p (`1.0` for `VoiceDesign`, `0.9` for `Base` synthesis).
    pub subtalker_top_p: f32,
}

impl DecoupledSamplingParams {
    /// Expressive `VoiceDesign` reference bootstrap sampling profile.
    #[must_use]
    pub const fn voice_design() -> Self {
        Self {
            temperature: 0.9,
            top_k: 50,
            top_p: 1.0,
            repetition_penalty: 1.05,
            subtalker_temperature: 0.9,
            subtalker_top_k: 50,
            subtalker_top_p: 1.0,
        }
    }

    /// High-stability `Base` voice-clone synthesis sampling profile with cooled `CodePredictor`.
    #[must_use]
    pub const fn base_clone() -> Self {
        Self {
            temperature: 0.85,
            top_k: 50,
            top_p: 0.9,
            repetition_penalty: 1.05,
            subtalker_temperature: 0.6,
            subtalker_top_k: 50,
            subtalker_top_p: 0.9,
        }
    }
}

/// One 32-element `Q8_0` quantization block.
#[derive(Clone, Debug, PartialEq)]
pub struct Q8Block {
    /// Per-block floating-point scale.
    pub scale: f32,
    /// 32 signed 8-bit quantized values.
    pub quants: [i8; 32],
}

/// Supported weight representations for `Talker` and `CodePredictor` linear projections.
/// Shared zero-copy byte slice inside a read-only OS-mapped GGUF section.
#[derive(Clone)]
pub struct MappedSlice {
    mapped: std::sync::Arc<bonsai_windows_process::MappedFile>,
    start: usize,
    end: usize,
}

impl MappedSlice {
    /// Construct a bounds-checked slice within an OS-mapped GGUF file.
    pub fn new(
        mapped: std::sync::Arc<bonsai_windows_process::MappedFile>,
        start: usize,
        end: usize,
    ) -> io::Result<Self> {
        if start > end || end > mapped.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Mapped tensor slice exceeds mapped file bounds.",
            ));
        }
        Ok(Self { mapped, start, end })
    }

    /// Borrow the immutable bytes covering this tensor.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.mapped.as_slice()[self.start..self.end]
    }
}

impl std::fmt::Debug for MappedSlice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedSlice")
            .field("len", &(self.end.saturating_sub(self.start)))
            .finish()
    }
}

impl PartialEq for MappedSlice {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

/// Matrix weight representation for pure-Rust projections.
#[derive(Clone, Debug, PartialEq)]
pub enum WeightQuantization {
    /// Unquantized row-major `F32` weights `[out_dim * in_dim]`.
    F32(Vec<f32>),
    /// Original GGML `F32/F16/Q8_0/Q4_K/Q6_K` blocks, decoded one row at a time.
    Packed {
        /// GGML tensor type (0, 1, 8, 12 or 14).
        ggml_type: u32,
        /// Original little-endian tensor bytes without whole-model expansion.
        bytes: Vec<u8>,
    },
    /// Zero-copy OS-mapped GGML `F32/F16/Q8_0/Q4_K/Q6_K` blocks.
    MappedPacked {
        /// GGML tensor type (`0`, `1`, `8`, `12`, or `14`).
        ggml_type: u32,
        /// Zero-copy slice inside a read-only memory-mapped GGUF file.
        bytes: MappedSlice,
    },
    /// 8-row repacked `Q4_K` matrix tuned for `SDOT` / `I8MM` kernels (`out_dim % 8 == 0`).
    RepackedQ4K8 {
        /// Repacked 8-row `Q4_K` superblock strips (`1184` bytes per 8x256 tile).
        bytes: Vec<u8>,
    },
    /// 8-row repacked finite-scale `Q6_K` matrix tuned for `SDOT` / `I8MM` kernels (`out_dim % 8 == 0`).
    RepackedQ6K8 {
        /// Repacked 8-row `Q6_K` superblock strips (`1680` bytes per 8x256 tile).
        bytes: Vec<u8>,
    },
    /// 8-row repacked finite-scale `Q8_0` matrix tuned for `SDOT` / `I8MM` kernels (`out_dim % 8 == 0`).
    RepackedQ8_0_8 {
        /// Repacked 8-row `Q8_0` block strips (`272` bytes per 8x32 tile).
        bytes: Vec<u8>,
    },
    /// 32-element block-quantized `Q8_0` weights.
    Q8_0 {
        /// Quantized 32-weight blocks.
        blocks: Vec<Q8Block>,
    },
    /// Bonsai-style 2-bit packed ternary (`PQ2_0`, 4 trits per byte: `0 -> -1, 1 -> 0, 2 -> +1`)
    /// with group-128 scales and input-side block Walsh–Hadamard + sign folding.
    PQ2_0 {
        /// Quantization group size (`128`).
        group_size: usize,
        /// Per-group scales `[out_dim * (in_dim / group_size)]`.
        scales: Vec<f32>,
        /// Packed 2-bit trits `[out_dim * (in_dim / 4)]`.
        packed_trits: Vec<u8>,
        /// Walsh–Hadamard transform block size (`1024`, or power-of-two dividing `in_dim`).
        hadamard_block: usize,
        /// Input-side Rademacher signs (`+1` or `-1`) `[in_dim]`.
        signs: Vec<i8>,
    },
    /// Lossless dual-bitplane (`nz_mask`, `sign_mask`) ternary repack (`PTQ1_0`).
    /// This CPU layout is not the signed DSP's tiled `HTP_TYPE_Q2_0` format.
    PTQ1_0 {
        /// Quantization group size (`128`).
        group_size: usize,
        /// Per-group scales `[out_dim * (in_dim / group_size)]`.
        scales: Vec<f32>,
        /// Non-zero bitplane (8 weights per byte; bit `b` is `1` when weight is `!= 0`).
        nz_mask: Vec<u8>,
        /// Sign bitplane (8 weights per byte; bit `b` is `1` when weight is `+1`, `0` when `-1`).
        sign_mask: Vec<u8>,
        /// Walsh–Hadamard transform block size (`1024`, or power-of-two dividing `in_dim`).
        hadamard_block: usize,
        /// Input-side Rademacher signs (`+1` or `-1`) `[in_dim]`.
        signs: Vec<i8>,
    },
}

impl WeightQuantization {
    pub(crate) fn packed_slice(&self) -> Option<(u32, &[u8])> {
        match self {
            Self::Packed { ggml_type, bytes } => Some((*ggml_type, bytes.as_slice())),
            Self::MappedPacked { ggml_type, bytes } => Some((*ggml_type, bytes.as_slice())),
            _ => None,
        }
    }
}

/// Returns `true` if `tensor_name` is an eligible 28-layer `Talker` projection for
/// `PQ2_0` / `PTQ1_0` ternary compression (`talker.blk.{l}.attn_{q,k,v,output}.weight`
/// or `talker.blk.{l}.ffn_{gate,up,down}.weight`).
#[must_use]
pub fn is_talker_ternary_eligible(tensor_name: &str) -> bool {
    let Some(rest) = tensor_name.strip_prefix("talker.blk.") else {
        return false;
    };
    let Some((layer_str, suffix)) = rest.split_once('.') else {
        return false;
    };
    if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    matches!(
        suffix,
        "attn_q.weight"
            | "attn_k.weight"
            | "attn_v.weight"
            | "attn_output.weight"
            | "ffn_gate.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
    )
}

/// Enforce the Qwen3-TTS mixed-precision ternary policy: never ternarize `CodePredictor`,
/// `codec_head`, `text_embd`, `codec_embd`, `text_proj`, norms, codec, or speaker encoder.
pub fn validate_talker_ternary_policy(
    tensor_name: &str,
    quant: &WeightQuantization,
) -> io::Result<()> {
    if matches!(
        quant,
        WeightQuantization::PQ2_0 { .. } | WeightQuantization::PTQ1_0 { .. }
    ) && !is_talker_ternary_eligible(tensor_name)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Tensor is excluded from PQ2_0/PTQ1_0 ternary quantization by speech policy.",
        ));
    }
    Ok(())
}

/// Losslessly repack `PQ2_0` 2-bit trits into `PTQ1_0` dual bitplanes (`nz_mask`, `sign_mask`).
pub fn repack_pq2_to_ptq1(quant: &WeightQuantization) -> io::Result<WeightQuantization> {
    let WeightQuantization::PQ2_0 {
        group_size,
        scales,
        packed_trits,
        hadamard_block,
        signs,
    } = quant
    else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Expected PQ2_0 weight tensor for PTQ1_0 repack.",
        ));
    };
    if !packed_trits.len().is_multiple_of(2) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "PQ2_0 packed_trits length must be even (8 trits per bitplane byte).",
        ));
    }
    let out_bytes = packed_trits.len() / 2;
    let mut nz_mask = Vec::with_capacity(out_bytes);
    let mut sign_mask = Vec::with_capacity(out_bytes);

    let (pairs, _) = packed_trits.as_chunks::<2>();
    for pair in pairs {
        let mut nz = 0_u8;
        let mut sg = 0_u8;
        for (byte_idx, &b) in pair.iter().enumerate() {
            for sub in 0..4 {
                let code = (b >> (sub * 2)) & 0b11;
                let bit_pos = byte_idx * 4 + sub;
                match code {
                    0 => {
                        // -1
                        nz |= 1_u8 << bit_pos;
                    }
                    1 => {
                        // 0
                    }
                    2 => {
                        // +1
                        nz |= 1_u8 << bit_pos;
                        sg |= 1_u8 << bit_pos;
                    }
                    _ => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Invalid trit code 3 in PQ2_0 tensor.",
                        ));
                    }
                }
            }
        }
        nz_mask.push(nz);
        sign_mask.push(sg);
    }

    Ok(WeightQuantization::PTQ1_0 {
        group_size: *group_size,
        scales: scales.clone(),
        nz_mask,
        sign_mask,
        hadamard_block: *hadamard_block,
        signs: signs.clone(),
    })
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn fwht_simd_in_place<S: Simd>(simd: S, data: &mut [f32], norm: f32) {
    let n = data.len();
    let mut len = 1_usize;
    while len < n {
        let step = len * 2;
        if len >= 4 {
            for base in (0..n).step_by(step) {
                let mut i = 0_usize;
                while i + 4 <= len {
                    let a = f32x4::from_slice(simd, &data[base + i..base + i + 4]);
                    let b = f32x4::from_slice(simd, &data[base + i + len..base + i + len + 4]);
                    (a + b).store_slice(&mut data[base + i..base + i + 4]);
                    (a - b).store_slice(&mut data[base + i + len..base + i + len + 4]);
                    i += 4;
                }
            }
        } else {
            for base in (0..n).step_by(step) {
                for i in 0..len {
                    let a = data[base + i];
                    let b = data[base + i + len];
                    data[base + i] = a + b;
                    data[base + i + len] = a - b;
                }
            }
        }
        len = step;
    }
    let norm_v = f32x4::splat(simd, norm);
    let (chunks, tail) = data.as_chunks_mut::<4>();
    for chunk in chunks {
        let v = f32x4::from_slice(simd, chunk);
        (v * norm_v).store_slice(chunk);
    }
    for val in tail {
        *val *= norm;
    }
}

/// In-place normalized Sylvester Walsh–Hadamard transform over a power-of-two slice.
pub fn sylvester_walsh_hadamard_in_place(data: &mut [f32]) -> io::Result<()> {
    let n = data.len();
    if n == 0 || !n.is_power_of_two() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Hadamard block size must be a positive power of two.",
        ));
    }
    let norm = 1.0_f32 / usize_to_f32(n).sqrt();
    let level = Level::new();
    dispatch!(level, simd => fwht_simd_in_place(simd, data, norm));
    Ok(())
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn sign_flip_simd<S: Simd>(simd: S, input: &[f32], signs: &[i8], out: &mut [f32]) {
    let (in_chunks, in_tail) = input.as_chunks::<4>();
    let (s_chunks, s_tail) = signs.as_chunks::<4>();
    let (out_chunks, out_tail) = out.as_chunks_mut::<4>();
    for ((x_c, s_c), dst_c) in in_chunks
        .iter()
        .zip(s_chunks.iter())
        .zip(out_chunks.iter_mut())
    {
        let xv = f32x4::from_slice(simd, x_c);
        let sv = f32x4::from_slice(
            simd,
            &[
                if s_c[0] < 0 { -1.0_f32 } else { 1.0_f32 },
                if s_c[1] < 0 { -1.0_f32 } else { 1.0_f32 },
                if s_c[2] < 0 { -1.0_f32 } else { 1.0_f32 },
                if s_c[3] < 0 { -1.0_f32 } else { 1.0_f32 },
            ],
        );
        (xv * sv).store_slice(dst_c);
    }
    for ((&x, &s), dst) in in_tail.iter().zip(s_tail.iter()).zip(out_tail.iter_mut()) {
        *dst = if s < 0 { -x } else { x };
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn q8_block_dot_simd<S: Simd>(simd: S, quants: &[i8; 32], x: &[f32]) -> f32 {
    let (q_chunks, _) = quants.as_chunks::<4>();
    let (x_chunks, _) = x.as_chunks::<4>();
    let mut acc0 = f32x4::splat(simd, 0.0_f32);
    let mut acc1 = f32x4::splat(simd, 0.0_f32);
    for pair in 0..4 {
        let q0 = &q_chunks[pair * 2];
        let q1 = &q_chunks[pair * 2 + 1];
        let x0 = f32x4::from_slice(simd, &x_chunks[pair * 2]);
        let x1 = f32x4::from_slice(simd, &x_chunks[pair * 2 + 1]);
        let qv0 = f32x4::from_slice(
            simd,
            &[
                f32::from(q0[0]),
                f32::from(q0[1]),
                f32::from(q0[2]),
                f32::from(q0[3]),
            ],
        );
        let qv1 = f32x4::from_slice(
            simd,
            &[
                f32::from(q1[0]),
                f32::from(q1[1]),
                f32::from(q1[2]),
                f32::from(q1[3]),
            ],
        );
        acc0 = qv0.mul_add(x0, acc0);
        acc1 = qv1.mul_add(x1, acc1);
    }
    let sum_v = acc0 + acc1;
    let mut lanes = [0.0_f32; 4];
    sum_v.store_slice(&mut lanes);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

const PQ2_BYTE_TRITS_F32: [[f32; 4]; 256] = {
    let mut table = [[0.0_f32; 4]; 256];
    let mut b = 0_usize;
    while b < 256 {
        let mut sub = 0_usize;
        while sub < 4 {
            let code = (b >> (sub * 2)) & 0b11;
            table[b][sub] = match code {
                0 => -1.0_f32,
                2 => 1.0_f32,
                _ => 0.0_f32,
            };
            sub += 1;
        }
        b += 1;
    }
    table
};

const PTQ1_NIBBLE_TRITS_F32: [[f32; 4]; 256] = {
    let mut table = [[0.0_f32; 4]; 256];
    let mut idx = 0_usize;
    while idx < 256 {
        let nz = idx & 0x0F;
        let sg = (idx >> 4) & 0x0F;
        let mut bit_i = 0_usize;
        while bit_i < 4 {
            if (nz >> bit_i) & 1 != 0 {
                table[idx][bit_i] = if (sg >> bit_i) & 1 != 0 {
                    1.0_f32
                } else {
                    -1.0_f32
                };
            }
            bit_i += 1;
        }
        idx += 1;
    }
    table
};

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn pq2_group_dot_simd<S: Simd>(simd: S, byte_slice: &[u8], x_group: &[f32]) -> f32 {
    let (x_quads, _) = x_group.as_chunks::<4>();
    let (b_pairs, b_rem) = byte_slice.as_chunks::<2>();
    let (x_pairs, x_rem) = x_quads.as_chunks::<2>();
    let mut acc0 = f32x4::splat(simd, 0.0_f32);
    let mut acc1 = f32x4::splat(simd, 0.0_f32);
    for (bp, xp) in b_pairs.iter().zip(x_pairs.iter()) {
        let w0 = f32x4::from_slice(simd, &PQ2_BYTE_TRITS_F32[usize::from(bp[0])]);
        let w1 = f32x4::from_slice(simd, &PQ2_BYTE_TRITS_F32[usize::from(bp[1])]);
        let x0 = f32x4::from_slice(simd, &xp[0]);
        let x1 = f32x4::from_slice(simd, &xp[1]);
        acc0 = w0.mul_add(x0, acc0);
        acc1 = w1.mul_add(x1, acc1);
    }
    for (&b, xq) in b_rem.iter().zip(x_rem.iter()) {
        let w = f32x4::from_slice(simd, &PQ2_BYTE_TRITS_F32[usize::from(b)]);
        let x = f32x4::from_slice(simd, xq);
        acc0 = w.mul_add(x, acc0);
    }
    let sum_v = acc0 + acc1;
    let mut lanes = [0.0_f32; 4];
    sum_v.store_slice(&mut lanes);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn ptq1_group_dot_simd<S: Simd>(simd: S, nz_slice: &[u8], sg_slice: &[u8], x_group: &[f32]) -> f32 {
    let (x_octs, _) = x_group.as_chunks::<8>();
    let mut acc0 = f32x4::splat(simd, 0.0_f32);
    let mut acc1 = f32x4::splat(simd, 0.0_f32);
    for ((&nz_b, &sg_b), xo) in nz_slice.iter().zip(sg_slice.iter()).zip(x_octs.iter()) {
        if nz_b == 0 {
            continue;
        }
        let lo_idx = usize::from((nz_b & 0x0F) | ((sg_b & 0x0F) << 4));
        let hi_idx = usize::from((nz_b >> 4) | (sg_b & 0xF0));
        let w0 = f32x4::from_slice(simd, &PTQ1_NIBBLE_TRITS_F32[lo_idx]);
        let w1 = f32x4::from_slice(simd, &PTQ1_NIBBLE_TRITS_F32[hi_idx]);
        let x0 = f32x4::from_slice(simd, &xo[0..4]);
        let x1 = f32x4::from_slice(simd, &xo[4..8]);
        acc0 = w0.mul_add(x0, acc0);
        acc1 = w1.mul_add(x1, acc1);
    }
    let sum_v = acc0 + acc1;
    let mut lanes = [0.0_f32; 4];
    sum_v.store_slice(&mut lanes);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

/// Apply input-side Rademacher sign folding (`x[i] *= signs[i]`) followed by block-wise
/// normalized Sylvester Walsh–Hadamard transform (`prism.hadamard.*`).
pub fn apply_hadamard_sign_fold(
    input: &[f32],
    signs: &[i8],
    block_size: usize,
) -> io::Result<Vec<f32>> {
    projection_layout::fold_dimensions(input.len(), signs.len(), block_size)?;
    let mut folded = vec![0.0_f32; input.len()];
    let norm = 1.0_f32 / usize_to_f32(block_size).sqrt();
    let level = Level::new();
    dispatch!(level, simd => {
        sign_flip_simd(simd, input, signs, &mut folded);
        for block in folded.chunks_exact_mut(block_size) {
            fwht_simd_in_place(simd, block, norm);
        }
    });
    Ok(folded)
}

fn ensure_f32_finite(values: &[f32], message: &str) -> io::Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, message));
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
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Sparse LoRA row in_dim exceeds u16 index capacity (65536).",
            ));
        }
        if self.indices.len() != self.values.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Sparse LoRA row indices and values lengths must match.",
            ));
        }
        let mut prev: Option<u16> = None;
        for (&index, &value) in self.indices.iter().zip(&self.values) {
            if usize::from(index) >= in_dim {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Sparse LoRA column index exceeds in_dim.",
                ));
            }
            if let Some(last) = prev
                && index <= last
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Sparse LoRA column indices must be strictly ascending.",
                ));
            }
            prev = Some(index);
            if !value.is_finite() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Sparse LoRA row contains nonfinite value.",
                ));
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
pub enum LoraDownStorage {
    /// Dense row-major `F32` coefficients `[rank * in_dim]`.
    Dense(Vec<f32>),
    /// Coefficient-sparse rows (`rank` rows of ascending `u16` indices and `f32` values).
    Sparse(Vec<SparseLoraRow>),
}

/// Reusable workspace avoiding per-call heap allocations when applying `LoraProjectionPatch`.
#[derive(Clone, Debug, Default)]
pub struct LoraScratch {
    mid: Vec<f32>,
    staged_out: Vec<f32>,
}

const MAX_TLS_LORA_SCRATCH_CAP: usize = 65_536;

thread_local! {
    static TTS_LORA_SCRATCH: std::cell::RefCell<LoraScratch> = const {
        std::cell::RefCell::new(LoraScratch {
            mid: Vec::new(),
            staged_out: Vec::new(),
        })
    };
}

fn with_tts_lora_scratch<R>(
    action: impl FnOnce(&mut LoraScratch) -> io::Result<R>,
) -> io::Result<R> {
    TTS_LORA_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            let res = action(&mut scratch);
            if scratch.mid.capacity() > MAX_TLS_LORA_SCRATCH_CAP {
                scratch.mid.clear();
                scratch.mid.shrink_to(MAX_TLS_LORA_SCRATCH_CAP);
            }
            if scratch.staged_out.capacity() > MAX_TLS_LORA_SCRATCH_CAP {
                scratch.staged_out.clear();
                scratch.staged_out.shrink_to(MAX_TLS_LORA_SCRATCH_CAP);
            }
            res
        } else {
            let mut local = LoraScratch::default();
            action(&mut local)
        }
    })
}

/// Optional rank-one or low-rank `LoRA` adapter patch for a single linear projection.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraProjectionPatch {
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
    pub lora_a: LoraDownStorage,
    /// Up-projection `[out_dim * rank]`.
    pub lora_b: Vec<f32>,
}

impl LoraProjectionPatch {
    /// Construct and validate a dense `F32` `LoRA` projection patch.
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
            lora_a: LoraDownStorage::Dense(lora_a),
            lora_b,
        };
        patch.validate()?;
        Ok(patch)
    }

    /// Construct and validate a coefficient-sparse `LoRA` projection patch.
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
            lora_a: LoraDownStorage::Sparse(rows),
            lora_b,
        };
        patch.validate()?;
        Ok(patch)
    }

    /// Construct and validate a rank-one coefficient-sparse `LoRA` patch.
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
    pub fn validate(&self) -> io::Result<()> {
        if self.in_dim == 0 || self.out_dim == 0 || self.rank == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "LoRA patch dimensions and rank must be positive.",
            ));
        }
        if !self.alpha_over_rank.is_finite() || !self.scale.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "LoRA patch scale and alpha_over_rank must be finite.",
            ));
        }
        if !(0.0_f32..=2.0_f32).contains(&self.scale) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Talker LoRA scale must be finite and in 0.0..=2.0.",
            ));
        }
        let expected_b = self.out_dim.checked_mul(self.rank).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "LoRA B dimensions overflowed.")
        })?;
        if self.lora_b.len() != expected_b {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid LoRA B projection dimensions.",
            ));
        }
        ensure_f32_finite(&self.lora_b, "LoRA B weights contain nonfinite value.")?;

        match &self.lora_a {
            LoraDownStorage::Dense(values) => {
                let expected_a = self.rank.checked_mul(self.in_dim).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "LoRA A dimensions overflowed.")
                })?;
                if values.len() != expected_a {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "Invalid dense LoRA A dimensions.",
                    ));
                }
                ensure_f32_finite(values, "Dense LoRA A weights contain nonfinite value.")?;
            }
            LoraDownStorage::Sparse(rows) => {
                if rows.len() != self.rank {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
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
    pub fn validate_shape(&self, in_dim: usize, out_dim: usize) -> io::Result<()> {
        self.validate()?;
        if in_dim != self.in_dim || out_dim != self.out_dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid LoRA projection patch dimensions.",
            ));
        }
        Ok(())
    }

    /// Total factor payload bytes (`lora_a` dense `F32` or `u16+f32` sparse + dense `lora_b`).
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        let a_bytes = match &self.lora_a {
            LoraDownStorage::Dense(values) => values.len().saturating_mul(4),
            LoraDownStorage::Sparse(rows) => rows.iter().map(SparseLoraRow::storage_bytes).sum(),
        };
        let b_bytes = self.lora_b.len().saturating_mul(4);
        a_bytes.saturating_add(b_bytes)
    }

    /// Add `scale * alpha_over_rank * (lora_b @ (lora_a @ x))` onto `output` (`[out_dim]`).
    /// When `scale == 0.0`, validates and returns immediately without touching `output` (0-ULP identity).
    /// Rejects nonfinite inputs, intermediate values, or outputs without partially mutating `output`.
    pub fn apply(&self, input: &[f32], output: &mut [f32]) -> io::Result<()> {
        with_tts_lora_scratch(|scratch| self.apply_with_scratch(input, output, scratch))
    }

    /// Add `scale * alpha_over_rank * (lora_b @ (lora_a @ x))` onto `output` reusing `scratch`.
    /// When `scale == 0.0`, validates and returns immediately without touching `output` (0-ULP identity).
    /// Rejects nonfinite inputs, intermediate values, or outputs without partially mutating `output`.
    pub fn apply_with_scratch(
        &self,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut LoraScratch,
    ) -> io::Result<()> {
        self.validate()?;
        self.apply_prevalidated_with_scratch(input, output, scratch)
    }

    pub(crate) fn apply_prevalidated_with_scratch(
        &self,
        input: &[f32],
        output: &mut [f32],
        scratch: &mut LoraScratch,
    ) -> io::Result<()> {
        if input.len() != self.in_dim || output.len() != self.out_dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid LoRA projection patch dimensions.",
            ));
        }
        if self.scale == 0.0_f32 {
            return Ok(());
        }
        ensure_f32_finite(input, "LoRA input activation contains nonfinite value.")?;
        ensure_f32_finite(output, "LoRA base output contains nonfinite value.")?;

        let eff_scale = self.scale * self.alpha_over_rank;
        if !eff_scale.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Effective LoRA scale overflowed f32.",
            ));
        }

        scratch.mid.resize(self.rank, 0.0_f32);
        let mid = &mut scratch.mid[..self.rank];
        let level = Level::new();
        match &self.lora_a {
            LoraDownStorage::Dense(values) => {
                dispatch!(level, simd => {
                    for (r, mid_slot) in mid.iter_mut().enumerate() {
                        let a_row = &values[r * self.in_dim..(r + 1) * self.in_dim];
                        *mid_slot = f32_dot_simd(simd, a_row, input) * eff_scale;
                    }
                });
            }
            LoraDownStorage::Sparse(rows) => {
                for (r, mid_slot) in mid.iter_mut().enumerate() {
                    *mid_slot = rows[r].dot(input) * eff_scale;
                }
            }
        }
        ensure_f32_finite(
            mid,
            "LoRA intermediate projection produced nonfinite value.",
        )?;

        scratch.staged_out.resize(self.out_dim, 0.0_f32);
        let staged = &mut scratch.staged_out[..self.out_dim];
        let mut overflow = false;
        dispatch!(level, simd => {
            for (o, (&base, dst)) in output.iter().zip(staged.iter_mut()).enumerate() {
                let b_row = &self.lora_b[o * self.rank..(o + 1) * self.rank];
                let combined = base + f32_dot_simd(simd, b_row, mid);
                if !combined.is_finite() {
                    overflow = true;
                    break;
                }
                *dst = combined;
            }
        });
        if overflow {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "LoRA patch output produced nonfinite value.",
            ));
        }
        output.copy_from_slice(staged);
        Ok(())
    }
}

/// Named collection of `LoRA` projection overlays attached to a shared `Base` `Talker`
/// (e.g., regional-accent or language adapters such as `aguken-ai/qwen3-tts-indic-finetuned`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TalkerLoraAdapter {
    /// Adapter profile identifier.
    pub name: String,
    /// Map from GGUF tensor name (e.g. `"talker.blk.0.attn_q.weight"`) to its `LoRA` patch.
    pub patches: HashMap<String, LoraProjectionPatch>,
}

impl TalkerLoraAdapter {
    /// Construct and validate a named `Talker` `LoRA` adapter.
    pub fn new(
        name: impl Into<String>,
        patches: HashMap<String, LoraProjectionPatch>,
    ) -> io::Result<Self> {
        let adapter = Self {
            name: name.into(),
            patches,
        };
        adapter.validate()?;
        Ok(adapter)
    }

    /// Validate the adapter name, site keys, and every contained projection patch.
    pub fn validate(&self) -> io::Result<()> {
        if self.name.trim().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Talker LoRA adapter name must not be empty.",
            ));
        }
        for (site, patch) in &self.patches {
            if site.trim().is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Talker LoRA patch site key must not be empty.",
                ));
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
            .map(LoraProjectionPatch::storage_bytes)
            .sum()
    }

    /// Override runtime `scale` across all contained patches (`0.0..=2.0`).
    pub fn apply_scale(&mut self, scale: f32) -> io::Result<()> {
        if !scale.is_finite() || !(0.0_f32..=2.0_f32).contains(&scale) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Talker LoRA scale must be finite and in 0.0..=2.0.",
            ));
        }
        for patch in self.patches.values_mut() {
            patch.scale = scale;
        }
        Ok(())
    }
}

/// Matrix-vector / matrix-matrix linear projection supporting `F32`, `Q8_0`, `PQ2_0`, `PTQ1_0`,
/// and optional `LoraProjectionPatch` overlays.
#[derive(Clone, Debug)]
pub struct LinearProjection {
    /// Tensor name in the GGUF artifact.
    pub name: String,
    /// Input feature dimension.
    pub in_dim: usize,
    /// Output feature dimension.
    pub out_dim: usize,
    /// Quantized or full-precision weight storage.
    pub weight: WeightQuantization,
    /// Optional bias `[out_dim]`.
    pub bias: Option<Vec<f32>>,
}

impl LinearProjection {
    /// Construct a validated linear projection, checking the speech ternary policy.
    pub fn new(
        name: impl Into<String>,
        in_dim: usize,
        out_dim: usize,
        weight: WeightQuantization,
        bias: Option<Vec<f32>>,
    ) -> io::Result<Self> {
        Self::new_with_threads(name, in_dim, out_dim, weight, bias, 1)
    }

    /// Construct a validated linear projection using `validate_threads` for packed validation.
    pub(crate) fn new_with_threads(
        name: impl Into<String>,
        in_dim: usize,
        out_dim: usize,
        weight: WeightQuantization,
        bias: Option<Vec<f32>>,
        validate_threads: usize,
    ) -> io::Result<Self> {
        let name = name.into();
        validate_talker_ternary_policy(&name, &weight)?;
        if bias.as_ref().is_some_and(|b| b.len() != out_dim) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid LinearProjection dimensions.",
            ));
        }
        projection_layout::validate(in_dim, out_dim, &weight)?;
        if let Some((ggml_type, bytes)) = weight.packed_slice() {
            crate::weights::validate_packed_parallel(ggml_type, bytes, validate_threads)?;
        }
        Ok(Self {
            name,
            in_dim,
            out_dim,
            weight,
            bias,
        })
    }

    /// Decode one embedding row without expanding the complete matrix.
    ///
    /// # Errors
    /// Rejects an out-of-range row, malformed weights or a transformed ternary
    /// projection, which cannot represent an ordinary embedding lookup.
    pub fn row(&self, index: usize) -> io::Result<Vec<f32>> {
        let mut output = vec![0.0_f32; self.in_dim];
        self.row_into(index, &mut output)?;
        Ok(output)
    }

    fn decode_row_into<const ADD: bool>(&self, index: usize, dst: &mut [f32]) -> io::Result<()> {
        if index >= self.out_dim || dst.len() != self.in_dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                if ADD {
                    "Embedding row or accumulator extent is out of range."
                } else {
                    "Embedding row or destination extent is out of range."
                },
            ));
        }
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "Invalid embedding weights.");
        let offset = index.checked_mul(self.in_dim).ok_or_else(invalid)?;
        let end = offset.checked_add(self.in_dim).ok_or_else(invalid)?;
        if let Some((ggml_type, bytes)) = self.weight.packed_slice() {
            let (block, size) = crate::weights::packed_layout(ggml_type)?;
            if !self.in_dim.is_multiple_of(block) || (ADD && block > 256) {
                return Err(invalid());
            }
            let start = (offset / block).checked_mul(size).ok_or_else(invalid)?;
            let stop = (end / block).checked_mul(size).ok_or_else(invalid)?;
            let row = bytes.get(start..stop).ok_or_else(invalid)?;
            let mut decoded = [0.0_f32; 256];
            for (source, destination) in row.chunks_exact(size).zip(dst.chunks_exact_mut(block)) {
                if ADD {
                    crate::weights::decode_block(ggml_type, source, &mut decoded[..block]);
                    for (acc, &add) in destination.iter_mut().zip(&decoded[..block]) {
                        *acc += add;
                    }
                } else {
                    crate::weights::decode_block(ggml_type, source, destination);
                }
            }
            return Ok(());
        }
        match &self.weight {
            WeightQuantization::F32(values) => {
                let slice = values.get(offset..end).ok_or_else(invalid)?;
                if ADD {
                    for (acc, &add) in dst.iter_mut().zip(slice) {
                        *acc += add;
                    }
                } else {
                    dst.copy_from_slice(slice);
                }
                Ok(())
            }
            WeightQuantization::Q8_0 { blocks } => {
                if !self.in_dim.is_multiple_of(32) {
                    return Err(invalid());
                }
                let row = blocks.get(offset / 32..end / 32).ok_or_else(invalid)?;
                for (block, chunk) in row.iter().zip(dst.chunks_exact_mut(32)) {
                    for (value, slot) in block.quants.iter().zip(chunk.iter_mut()) {
                        let weighted = block.scale * f32::from(*value);
                        if ADD {
                            *slot += weighted;
                        } else {
                            *slot = weighted;
                        }
                    }
                }
                Ok(())
            }
            _ => Err(invalid()),
        }
    }

    /// Decode embedding row `index` directly into pre-allocated `out` (`[in_dim]`).
    ///
    /// # Errors
    /// Returns `InvalidInput` when `index >= out_dim` or `out.len() != in_dim`, and
    /// `InvalidData` when the weight payload cannot supply that row cleanly.
    pub fn row_into(&self, index: usize, out: &mut [f32]) -> io::Result<()> {
        self.decode_row_into::<false>(index, out)
    }

    /// Decode embedding row `index` and add it elementwise into `accum` (`[in_dim]`).
    ///
    /// # Errors
    /// Returns `InvalidInput` when `index >= out_dim` or `accum.len() != in_dim`, and
    /// `InvalidData` when the weight payload cannot supply that row cleanly.
    pub fn add_row_into(&self, index: usize, accum: &mut [f32]) -> io::Result<()> {
        self.decode_row_into::<true>(index, accum)
    }

    /// Return the input-side `(signs, hadamard_block)` signature when this projection uses
    /// `PQ2_0` or `PTQ1_0` block Walsh–Hadamard folding.
    #[must_use]
    pub const fn hadamard_signature(&self) -> Option<(&[i8], usize)> {
        match &self.weight {
            WeightQuantization::PQ2_0 {
                hadamard_block,
                signs,
                ..
            }
            | WeightQuantization::PTQ1_0 {
                hadamard_block,
                signs,
                ..
            } => Some((signs.as_slice(), *hadamard_block)),
            WeightQuantization::F32(_)
            | WeightQuantization::Q8_0 { .. }
            | WeightQuantization::Packed { .. } => None,
            WeightQuantization::MappedPacked { .. }
            | WeightQuantization::RepackedQ4K8 { .. }
            | WeightQuantization::RepackedQ6K8 { .. }
            | WeightQuantization::RepackedQ8_0_8 { .. } => None,
        }
    }

    /// Project one vector `input` (`[in_dim]`) into `[out_dim]`, optionally applying `lora`.
    pub fn forward_vec(
        &self,
        input: &[f32],
        lora: Option<&LoraProjectionPatch>,
    ) -> io::Result<Vec<f32>> {
        self.forward_vec_parallel(input, lora, 1)
    }

    /// Project one vector `input` (`[in_dim]`) into `[out_dim]` using `fearless_simd` NEON
    /// and up to `threads` reusable row workers.
    pub fn forward_vec_parallel(
        &self,
        input: &[f32],
        lora: Option<&LoraProjectionPatch>,
        threads: usize,
    ) -> io::Result<Vec<f32>> {
        self.forward_vec_with_pre_folded(input, None, lora, threads)
    }

    /// Project one vector `input` (`[in_dim]`) into `[out_dim]`, optionally reusing a pre-folded
    /// Hadamard activation slice (`pre_folded`) shared across sibling projections (`q/k/v` or `gate/up`).
    pub fn forward_vec_with_pre_folded(
        &self,
        input: &[f32],
        pre_folded: Option<&[f32]>,
        lora: Option<&LoraProjectionPatch>,
        threads: usize,
    ) -> io::Result<Vec<f32>> {
        let mut out = Vec::new();
        self.forward_vec_into(input, pre_folded, lora, threads, &mut out)?;
        Ok(out)
    }

    /// Overwrite request-owned projection storage without retaining a logical output.
    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches across F32, Q8_0, PQ2_0, and PTQ1_0 weight representations with optional reusable row parallelism."
    )]
    pub(crate) fn forward_vec_into(
        &self,
        input: &[f32],
        pre_folded: Option<&[f32]>,
        lora: Option<&LoraProjectionPatch>,
        threads: usize,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        if input.len() != self.in_dim
            || self
                .bias
                .as_ref()
                .is_some_and(|bias| bias.len() != self.out_dim)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "LinearProjection input or bias length mismatch.",
            ));
        }
        let layout = projection_layout::validate(self.in_dim, self.out_dim, &self.weight)?;
        decoder_workspace::resize(out, self.out_dim)?;
        let init_out = |dst: &mut [f32]| {
            if let Some(bias) = &self.bias {
                dst.copy_from_slice(bias);
            } else {
                dst.fill(0.0);
            }
        };
        let worker_count =
            decode_worker_budget(threads, self.out_dim, projection_weight_bytes(&self.weight));
        let level = Level::new();

        if let Some((ggml_type, bytes)) = self.weight.packed_slice() {
            if dispatch_packed_quant_kernels(
                ggml_type,
                bytes,
                self.in_dim,
                input,
                self.bias.as_deref(),
                worker_count,
                out,
            ) {
                if let Some(patch) = lora {
                    patch.apply(input, out)?;
                }
                return Ok(());
            }
            init_out(out);
            let row_bytes = layout.bytes_per_row;
            let compute_slice = |row_offset: usize, destination: &mut [f32]| {
                dispatch!(level, simd => {
                    let offset = row_offset * row_bytes;
                    packed::rows(simd, ggml_type, &bytes[offset..], input, destination);
                });
            };
            run_row_chunks(out, worker_count, compute_slice);
        } else {
            match &self.weight {
                WeightQuantization::Packed { .. } => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Unreachable packed weight branch.",
                    ));
                }
                WeightQuantization::MappedPacked { .. } => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Unreachable mapped packed weight branch.",
                    ));
                }
                WeightQuantization::RepackedQ4K8 { bytes } => {
                    if !dispatch_repacked_q4_k(
                        bytes,
                        self.in_dim,
                        input,
                        self.bias.as_deref(),
                        worker_count,
                        out,
                    ) {
                        return Err(io::Error::new(
                            io::ErrorKind::Unsupported,
                            "Repacked Q4_K weights require ARM64 dotprod support.",
                        ));
                    }
                }
                WeightQuantization::RepackedQ6K8 { bytes } => {
                    if !dispatch_repacked_q6_k(
                        bytes,
                        self.in_dim,
                        input,
                        self.bias.as_deref(),
                        worker_count,
                        out,
                    ) {
                        return Err(io::Error::new(
                            io::ErrorKind::Unsupported,
                            "Repacked Q6_K weights require ARM64 dotprod support.",
                        ));
                    }
                }
                WeightQuantization::RepackedQ8_0_8 { bytes } => {
                    if !dispatch_repacked_q8_0_8(
                        bytes,
                        self.in_dim,
                        input,
                        self.bias.as_deref(),
                        worker_count,
                        out,
                    ) {
                        return Err(io::Error::new(
                            io::ErrorKind::Unsupported,
                            "Repacked Q8_0 weights require ARM64 dotprod support.",
                        ));
                    }
                }
                WeightQuantization::F32(w) => {
                    init_out(out);
                    let in_dim = self.in_dim;
                    let compute_slice = |row_offset: usize, dst_slice: &mut [f32]| {
                        dispatch!(level, simd => {
                            for (local_o, dst) in dst_slice.iter_mut().enumerate() {
                                let o = row_offset + local_o;
                                let row = &w[o * in_dim..(o + 1) * in_dim];
                                *dst += f32_dot_simd(simd, row, input);
                            }
                        });
                    };
                    run_row_chunks(out, worker_count, compute_slice);
                }
                WeightQuantization::Q8_0 { blocks } => {
                    init_out(out);
                    let blocks_per_row = layout.groups_per_row;
                    let compute_slice = |row_offset: usize, dst_slice: &mut [f32]| {
                        dispatch!(level, simd => {
                            for (local_o, dst) in dst_slice.iter_mut().enumerate() {
                                let o = row_offset + local_o;
                                let row_blocks = &blocks[o * blocks_per_row..(o + 1) * blocks_per_row];
                                let mut acc = *dst;
                                for (bi, blk) in row_blocks.iter().enumerate() {
                                    let x_slice = &input[bi * 32..(bi + 1) * 32];
                                    let b_sum = q8_block_dot_simd(simd, &blk.quants, x_slice);
                                    acc = blk.scale.mul_add(b_sum, acc);
                                }
                                *dst = acc;
                            }
                        });
                    };
                    run_row_chunks(out, worker_count, compute_slice);
                }
                WeightQuantization::PQ2_0 {
                    group_size,
                    scales,
                    packed_trits,
                    hadamard_block,
                    signs,
                } => {
                    init_out(out);
                    let x_folded =
                        projection_layout::folded(input, pre_folded, signs, *hadamard_block)?;
                    let groups_per_row = layout.groups_per_row;
                    let bytes_per_row = layout.bytes_per_row;
                    let gsize = *group_size;
                    let gbytes = gsize / 4;
                    let compute_slice = |row_offset: usize, dst_slice: &mut [f32]| {
                        dispatch!(level, simd => {
                            for (local_o, dst) in dst_slice.iter_mut().enumerate() {
                                let o = row_offset + local_o;
                                let row_scales = &scales[o * groups_per_row..(o + 1) * groups_per_row];
                                let row_bytes = &packed_trits[o * bytes_per_row..(o + 1) * bytes_per_row];
                                let mut acc = *dst;
                                for (gi, &scale) in row_scales.iter().enumerate() {
                                    let start_col = gi * gsize;
                                    let byte_slice = &row_bytes[gi * gbytes..(gi + 1) * gbytes];
                                    let x_group = &x_folded[start_col..start_col + gsize];
                                    let g_sum = pq2_group_dot_simd(simd, byte_slice, x_group);
                                    acc = scale.mul_add(g_sum, acc);
                                }
                                *dst = acc;
                            }
                        });
                    };
                    run_row_chunks(out, worker_count, compute_slice);
                }
                WeightQuantization::PTQ1_0 {
                    group_size,
                    scales,
                    nz_mask,
                    sign_mask,
                    hadamard_block,
                    signs,
                } => {
                    init_out(out);
                    let x_folded =
                        projection_layout::folded(input, pre_folded, signs, *hadamard_block)?;
                    let groups_per_row = layout.groups_per_row;
                    let bytes_per_row = layout.bytes_per_row;
                    let gsize = *group_size;
                    let gbytes = gsize / 8;
                    let compute_slice = |row_offset: usize, dst_slice: &mut [f32]| {
                        dispatch!(level, simd => {
                            for (local_o, dst) in dst_slice.iter_mut().enumerate() {
                                let o = row_offset + local_o;
                                let row_scales = &scales[o * groups_per_row..(o + 1) * groups_per_row];
                                let row_nz = &nz_mask[o * bytes_per_row..(o + 1) * bytes_per_row];
                                let row_sg = &sign_mask[o * bytes_per_row..(o + 1) * bytes_per_row];
                                let mut acc = *dst;
                                for (gi, &scale) in row_scales.iter().enumerate() {
                                    let start_col = gi * gsize;
                                    let nz_slice = &row_nz[gi * gbytes..(gi + 1) * gbytes];
                                    let sg_slice = &row_sg[gi * gbytes..(gi + 1) * gbytes];
                                    let x_group = &x_folded[start_col..start_col + gsize];
                                    let g_sum = ptq1_group_dot_simd(simd, nz_slice, sg_slice, x_group);
                                    acc = scale.mul_add(g_sum, acc);
                                }
                                *dst = acc;
                            }
                        });
                    };
                    run_row_chunks(out, worker_count, compute_slice);
                }
            }
        }

        if let Some(patch) = lora {
            patch.apply(input, out)?;
        }
        Ok(())
    }

    /// Convert eligible `Q4_K` projections (`out_dim % 8 == 0`, `in_dim % 256 == 0`) to
    /// interleaved 8-row layout tuned for ARM64 `SDOT` / `I8MM` kernels.
    pub fn repack_q4_k_if_aligned(&mut self) {
        if !bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect().dotprod
            || !self.out_dim.is_multiple_of(8)
            || !self.in_dim.is_multiple_of(256)
        {
            return;
        }
        let Some((12, bytes)) = self.weight.packed_slice() else {
            return;
        };
        if let Some(repacked) = bonsai_windows_process::quant_kernels::repack_q4_k_8rows(
            bytes,
            self.in_dim,
            self.out_dim,
        ) {
            self.weight = WeightQuantization::RepackedQ4K8 { bytes: repacked };
        }
    }

    /// Convert eligible finite-scale `Q6_K` projections (`out_dim % 8 == 0`, `in_dim % 256 == 0`)
    /// to interleaved 8-row layout tuned for ARM64 `SDOT` / `I8MM` kernels.
    ///
    /// Leaves the projection untouched if any `binary16` `d` scale is non-finite.
    pub fn repack_q6_k_if_aligned(&mut self) {
        if !bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect().dotprod
            || !self.out_dim.is_multiple_of(8)
            || !self.in_dim.is_multiple_of(256)
        {
            return;
        }
        let Some((14, bytes)) = self.weight.packed_slice() else {
            return;
        };
        if let Some(repacked) = bonsai_windows_process::quant_kernels::repack_q6_k_8rows(
            bytes,
            self.in_dim,
            self.out_dim,
        ) {
            self.weight = WeightQuantization::RepackedQ6K8 { bytes: repacked };
        }
    }

    /// Convert eligible finite-scale `Q8_0` projections (`out_dim % 8 == 0`, `in_dim % 32 == 0`)
    /// to interleaved 8-row layout tuned for ARM64 `SDOT` / `I8MM` kernels.
    ///
    /// Leaves the projection untouched if any `binary16` scale is non-finite.
    pub fn repack_q8_0_if_aligned(&mut self) {
        if !bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect().dotprod
            || !self.out_dim.is_multiple_of(8)
            || !self.in_dim.is_multiple_of(32)
        {
            return;
        }
        let Some((8, bytes)) = self.weight.packed_slice() else {
            return;
        };
        if let Some(repacked) = bonsai_windows_process::quant_kernels::repack_q8_0_8rows(
            bytes,
            self.in_dim,
            self.out_dim,
        ) {
            self.weight = WeightQuantization::RepackedQ8_0_8 { bytes: repacked };
        }
    }

    /// Fuse two sibling projections sharing `input` (e.g. `gate + up`) so activation
    /// quantization and worker barrier orchestration execute once.
    #[expect(
        clippy::too_many_arguments,
        reason = "Preserves per-projection optional LoRA patches and distinct pre-allocated output buffers."
    )]
    pub fn forward_pair_into(
        proj_a: &Self,
        proj_b: &Self,
        input: &[f32],
        lora_a: Option<&LoraProjectionPatch>,
        lora_b: Option<&LoraProjectionPatch>,
        threads: usize,
        out_a: &mut Vec<f32>,
        out_b: &mut Vec<f32>,
    ) -> io::Result<()> {
        let mut targets = [(proj_a, lora_a, out_a), (proj_b, lora_b, out_b)];
        forward_group_into(&mut targets, input, threads)
    }

    /// Fuse three sibling projections sharing `input` (`attn_q + attn_k + attn_v`) so activation
    /// quantization and worker barrier orchestration execute once.
    #[expect(
        clippy::too_many_arguments,
        reason = "Preserves per-projection optional LoRA patches and distinct pre-allocated output buffers."
    )]
    pub fn forward_triple_into(
        proj_a: &Self,
        proj_b: &Self,
        proj_c: &Self,
        input: &[f32],
        lora_a: Option<&LoraProjectionPatch>,
        lora_b: Option<&LoraProjectionPatch>,
        lora_c: Option<&LoraProjectionPatch>,
        threads: usize,
        out_a: &mut Vec<f32>,
        out_b: &mut Vec<f32>,
        out_c: &mut Vec<f32>,
    ) -> io::Result<()> {
        let mut targets = [
            (proj_a, lora_a, out_a),
            (proj_b, lora_b, out_b),
            (proj_c, lora_c, out_c),
        ];
        forward_group_into(&mut targets, input, threads)
    }

    /// Fuse multiple sibling batched projections sharing `inputs` (`[seq_len * in_dim]`) into
    /// `[seq_len * out_dim]` per target so activation quantization and worker orchestration run once.
    pub fn forward_batch_group_into(
        targets: &mut [(&Self, Option<&LoraProjectionPatch>, &mut Vec<f32>)],
        inputs: &[f32],
        seq_len: usize,
        threads: usize,
    ) -> io::Result<()> {
        if !(1..=256).contains(&threads) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CPU worker count.",
            ));
        }
        if targets.is_empty() {
            return Ok(());
        }
        for (proj, lora, _) in targets.iter() {
            let _layout = projection_layout::validate(proj.in_dim, proj.out_dim, &proj.weight)?;
            let expected_in = seq_len.checked_mul(proj.in_dim).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "Batch input length overflow.")
            })?;
            if inputs.len() != expected_in {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Batch projection input length mismatch.",
                ));
            }
            if seq_len.checked_mul(proj.out_dim).is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Batch output length overflow.",
                ));
            }
            if let Some(bias) = &proj.bias
                && bias.len() != proj.out_dim
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Projection bias length mismatch.",
                ));
            }
            if let Some(patch) = *lora {
                patch.validate_shape(proj.in_dim, proj.out_dim)?;
            }
        }
        if seq_len == 0 {
            for (_, _, out) in targets.iter_mut() {
                out.clear();
            }
            return Ok(());
        }
        if seq_len == 1 {
            return forward_group_into(targets, inputs, threads);
        }
        for (proj, _, out) in targets.iter_mut() {
            out.resize(seq_len * proj.out_dim, 0.0);
        }
        if quant_dispatch::dispatch_batch_group_quant_kernels(targets, inputs, seq_len, threads) {
            let mut scratch = LoraScratch::default();
            for (proj, lora, out) in targets.iter_mut() {
                if let Some(patch) = *lora {
                    for t in 0..seq_len {
                        patch.apply_prevalidated_with_scratch(
                            &inputs[t * proj.in_dim..(t + 1) * proj.in_dim],
                            &mut out[t * proj.out_dim..(t + 1) * proj.out_dim],
                            &mut scratch,
                        )?;
                    }
                }
            }
            return Ok(());
        }
        for (proj, lora, out) in targets.iter_mut() {
            proj.forward_batch_into(inputs, seq_len, *lora, threads, out)?;
        }
        Ok(())
    }

    /// Project a sequence of `seq_len` vectors (`[seq_len * in_dim]`) into `out`
    /// (`[seq_len * out_dim]`), using `I8MM` (`SMMLA`) `4x2`/`8x2` tiles on ARM64 Windows.
    pub fn forward_batch_into(
        &self,
        inputs: &[f32],
        seq_len: usize,
        lora: Option<&LoraProjectionPatch>,
        threads: usize,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        if !(1..=256).contains(&threads) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CPU worker count.",
            ));
        }
        let expected_in = seq_len.checked_mul(self.in_dim).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "Batch input length overflow.")
        })?;
        if inputs.len() != expected_in {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Batch projection input length mismatch.",
            ));
        }
        if seq_len == 0 {
            out.clear();
            return Ok(());
        }
        if seq_len == 1 {
            return self.forward_vec_into(inputs, None, lora, threads, out);
        }
        let _layout = projection_layout::validate(self.in_dim, self.out_dim, &self.weight)?;
        let expected_out = seq_len.checked_mul(self.out_dim).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "Batch output length overflow.")
        })?;
        if let Some(bias) = &self.bias
            && bias.len() != self.out_dim
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Projection bias length mismatch.",
            ));
        }
        if let Some(patch) = lora {
            patch.validate_shape(self.in_dim, self.out_dim)?;
        }
        out.resize(expected_out, 0.0);

        if dispatch_batch_quant_kernels(self, inputs, seq_len, threads, out)? {
            if let Some(patch) = lora {
                let mut scratch = LoraScratch::default();
                for t in 0..seq_len {
                    patch.apply_prevalidated_with_scratch(
                        &inputs[t * self.in_dim..(t + 1) * self.in_dim],
                        &mut out[t * self.out_dim..(t + 1) * self.out_dim],
                        &mut scratch,
                    )?;
                }
            }
            return Ok(());
        }

        let mut row_scratch = Vec::with_capacity(self.out_dim);
        for t in 0..seq_len {
            self.forward_vec_into(
                &inputs[t * self.in_dim..(t + 1) * self.in_dim],
                None,
                lora,
                threads,
                &mut row_scratch,
            )?;
            out[t * self.out_dim..(t + 1) * self.out_dim].copy_from_slice(&row_scratch);
        }
        Ok(())
    }
}

mod quant_dispatch {
    use std::cell::RefCell;

    use bonsai_windows_process::quant_kernels::{
        Arm64QuantCaps, Q4_K_BLOCK_BYTES, Q4_K_REPACK8_BLOCK_BYTES, Q6_K_BLOCK_BYTES,
        Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMENTS, Q8_0ActBlock, Q8_0ActPanel8, Q8_KActBlock,
        Q8_KActPanel8, QK_K, REPACKED_Q6_K_8_BLOCK_BYTES, REPACKED_Q8_0_8_BLOCK_BYTES,
        RowMajorBand, dot_q4_k_4rows, dot_q4_k_repacked8_finite_scales,
        dot_q4_k_repacked16_finite_scales_strips, dot_q4_k_row, dot_q6_k_4rows,
        dot_q6_k_8rows_finite_scales, dot_q6_k_8rows_finite_scales_strips, dot_q6_k_row,
        dot_q8_0_4rows, dot_q8_0_8rows_finite_scales, dot_q8_0_16rows_finite_scales_strips,
        dot_q8_0_row, dot_repacked_q6_k_8_finite_scales, dot_repacked_q6_k_16_finite_scales_strips,
        dot_repacked_q8_0_8_finite_scales, dot_repacked_q8_0_16_finite_scales_strips,
        gemm_q4_k_4x2, gemm_q4_k_repacked8_8x_panels_strips_into_band,
        gemm_q4_k_repacked8_8x2_finite_scales, gemm_q4_k_repacked8_8x4_finite_scales,
        gemm_q4_k_repacked8_8x8_finite_scales, gemm_q6_k_4x2, gemm_q6_k_8x_panels_strips_into_band,
        gemm_q6_k_8x2, gemm_q6_k_8x4, gemm_q6_k_8x8, gemm_q8_0_4x2,
        gemm_q8_0_8x_panels_strips_into_band, gemm_q8_0_8x2_finite_scales,
        gemm_q8_0_8x4_finite_scales, gemm_q8_0_8x8_finite_scales,
        gemm_repacked_q6_k_8_8x_panels_finite_scales_strips_into_band,
        gemm_repacked_q6_k_8_8x2_finite_scales, gemm_repacked_q6_k_8_8x4_finite_scales,
        gemm_repacked_q6_k_8_8x8_finite_scales,
        gemm_repacked_q8_0_8_8x_panels_finite_scales_strips_into_band, gemm_repacked_q8_0_8_8x2,
        gemm_repacked_q8_0_8_8x4, gemm_repacked_q8_0_8_8x8, pack_q8_0_act_panels8,
        pack_q8_k_act_panels8, quantize_row_q8_0, quantize_row_q8_k, split_row_major_bands,
    };

    use super::{
        LinearProjection, WeightQuantization, batch_worker_budget, row_workers,
        run_row_chunks_aligned,
    };

    thread_local! {
        static ACT_Q8_0: RefCell<Vec<Q8_0ActBlock>> = const { RefCell::new(Vec::new()) };
        static ACT_Q8_0_PANELS8: RefCell<Vec<Q8_0ActPanel8>> = const { RefCell::new(Vec::new()) };
        static ACT_Q8_K: RefCell<Vec<Q8_KActBlock>> = const { RefCell::new(Vec::new()) };
        static ACT_Q8_K_PANELS8: RefCell<Vec<Q8_KActPanel8>> = const { RefCell::new(Vec::new()) };
        static GROUP_COMBINED: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }

    fn with_tls_vec<T: Default, R>(
        cell: &'static std::thread::LocalKey<RefCell<Vec<T>>>,
        len: usize,
        f: impl FnOnce(&mut [T]) -> R,
    ) -> R {
        if len == 0 {
            return f(&mut []);
        }
        cell.with(|c| {
            let mut fallback = Vec::new();
            let mut guard = c.try_borrow_mut().ok();
            let slice = match guard.as_deref_mut() {
                Some(buf) => {
                    buf.resize_with(len, T::default);
                    &mut buf[..len]
                }
                None => {
                    fallback.resize_with(len, T::default);
                    &mut fallback[..len]
                }
            };
            f(slice)
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Packs 8-token Q8_0 or Q8_K activation panels across workers when batch work is large."
    )]
    fn pack_panels8_parallel<B: Sync, P: Send>(
        acts: &[B],
        blocks_per_tok: usize,
        panel_count: usize,
        seq_len: usize,
        in_dim: usize,
        panels: &mut [P],
        workers: usize,
        pack_fn: impl Fn(&[B], usize, usize, &mut [P]) + Sync,
    ) {
        if panel_count == 0 || blocks_per_tok == 0 {
            return;
        }
        let active = workers.clamp(1, 18).min(panel_count);
        if active <= 1 || seq_len.saturating_mul(in_dim) < 4096 {
            pack_fn(acts, blocks_per_tok, panel_count, panels);
            return;
        }
        row_workers::run_slice_aligned(
            &mut panels[..panel_count * blocks_per_tok],
            active,
            blocks_per_tok,
            &|panel_off, panel_slice| {
                let first_p = panel_off / blocks_per_tok;
                let p_here = panel_slice.len() / blocks_per_tok;
                pack_fn(
                    &acts[first_p * 8 * blocks_per_tok..],
                    blocks_per_tok,
                    p_here,
                    panel_slice,
                );
            },
        );
    }

    fn quantize_batch_parallel<Act: Send>(
        inputs: &[f32],
        in_dim: usize,
        seq_len: usize,
        blocks_per_tok: usize,
        acts: &mut [Act],
        workers: usize,
        quantize_row: impl Fn(&[f32], &mut [Act]) + Sync,
    ) {
        let active = workers.clamp(1, 18).min(seq_len);
        if active <= 1
            || seq_len < 2
            || seq_len.saturating_mul(in_dim) < 4096
            || blocks_per_tok == 0
        {
            for t in 0..seq_len {
                quantize_row(
                    &inputs[t * in_dim..(t + 1) * in_dim],
                    &mut acts[t * blocks_per_tok..(t + 1) * blocks_per_tok],
                );
            }
            return;
        }
        row_workers::run_slice_aligned(
            &mut acts[..seq_len * blocks_per_tok],
            active,
            blocks_per_tok,
            &|act_offset, act_slice| {
                let t_start = act_offset / blocks_per_tok;
                let t_count = act_slice.len() / blocks_per_tok;
                for local_t in 0..t_count {
                    let t = t_start + local_t;
                    quantize_row(
                        &inputs[t * in_dim..(t + 1) * in_dim],
                        &mut act_slice[local_t * blocks_per_tok..(local_t + 1) * blocks_per_tok],
                    );
                }
            },
        );
    }

    fn with_batch_act_workspace<R>(
        q8_blocks: usize,
        q8_panel_elems: usize,
        qk_blocks: usize,
        qk_panel_elems: usize,
        action: impl FnOnce(
            &mut [Q8_0ActBlock],
            &mut [Q8_0ActPanel8],
            &mut [Q8_KActBlock],
            &mut [Q8_KActPanel8],
        ) -> R,
    ) -> R {
        with_tls_vec(&ACT_Q8_0, q8_blocks, |q8_slice| {
            with_tls_vec(&ACT_Q8_0_PANELS8, q8_panel_elems, |q8_panels| {
                with_tls_vec(&ACT_Q8_K, qk_blocks, |qk_slice| {
                    with_tls_vec(&ACT_Q8_K_PANELS8, qk_panel_elems, |qk_panels| {
                        action(q8_slice, q8_panels, qk_slice, qk_panels)
                    })
                })
            })
        })
    }

    pub(super) fn with_q8_0_act<R>(input: &[f32], action: impl FnOnce(&[Q8_0ActBlock]) -> R) -> R {
        let blocks = input.len() / Q8_0_BLOCK_ELEMENTS;
        ACT_Q8_0.with(|cell| {
            if let Ok(mut buf) = cell.try_borrow_mut() {
                buf.resize(blocks, Q8_0ActBlock::default());
                quantize_row_q8_0(input, &mut buf[..blocks]);
                action(&buf[..blocks])
            } else {
                let mut fallback = vec![Q8_0ActBlock::default(); blocks];
                quantize_row_q8_0(input, &mut fallback);
                action(&fallback)
            }
        })
    }

    pub(super) fn with_q8_k_act<R>(input: &[f32], action: impl FnOnce(&[Q8_KActBlock]) -> R) -> R {
        let blocks = input.len() / QK_K;
        ACT_Q8_K.with(|cell| {
            if let Ok(mut buf) = cell.try_borrow_mut() {
                buf.resize(blocks, Q8_KActBlock::default());
                quantize_row_q8_k(input, &mut buf[..blocks]);
                action(&buf[..blocks])
            } else {
                let mut fallback = vec![Q8_KActBlock::default(); blocks];
                quantize_row_q8_k(input, &mut fallback);
                action(&fallback)
            }
        })
    }

    pub(super) fn with_group_workspace<R>(
        total_out: usize,
        need_q8: bool,
        need_qk: bool,
        input: &[f32],
        action: impl FnOnce(&mut [f32], &[Q8_0ActBlock], &[Q8_KActBlock]) -> R,
    ) -> R {
        let q8_blocks = if need_q8 {
            input.len() / Q8_0_BLOCK_ELEMENTS
        } else {
            0
        };
        let qk_blocks = if need_qk { input.len() / QK_K } else { 0 };
        GROUP_COMBINED.with(|comb_cell| {
            let mut comb_fallback = Vec::new();
            let mut comb_guard = comb_cell.try_borrow_mut().ok();
            let combined = match comb_guard.as_deref_mut() {
                Some(buf) => {
                    buf.resize(total_out, 0.0);
                    &mut buf[..total_out]
                }
                None => {
                    comb_fallback.resize(total_out, 0.0);
                    &mut comb_fallback[..total_out]
                }
            };
            ACT_Q8_0.with(|q8_cell| {
                ACT_Q8_K.with(|qk_cell| {
                    let mut q8_fallback = Vec::new();
                    let mut q8_guard = need_q8.then(|| q8_cell.try_borrow_mut().ok()).flatten();
                    let q8_slice: &[Q8_0ActBlock] = if need_q8 {
                        match q8_guard.as_deref_mut() {
                            Some(buf) => {
                                buf.resize(q8_blocks, Q8_0ActBlock::default());
                                quantize_row_q8_0(input, &mut buf[..q8_blocks]);
                                &buf[..q8_blocks]
                            }
                            None => {
                                q8_fallback.resize(q8_blocks, Q8_0ActBlock::default());
                                quantize_row_q8_0(input, &mut q8_fallback);
                                &q8_fallback[..q8_blocks]
                            }
                        }
                    } else {
                        &[]
                    };
                    let mut qk_fallback = Vec::new();
                    let mut qk_guard = need_qk.then(|| qk_cell.try_borrow_mut().ok()).flatten();
                    let qk_slice: &[Q8_KActBlock] = if need_qk {
                        match qk_guard.as_deref_mut() {
                            Some(buf) => {
                                buf.resize(qk_blocks, Q8_KActBlock::default());
                                quantize_row_q8_k(input, &mut buf[..qk_blocks]);
                                &buf[..qk_blocks]
                            }
                            None => {
                                qk_fallback.resize(qk_blocks, Q8_KActBlock::default());
                                quantize_row_q8_k(input, &mut qk_fallback);
                                &qk_fallback[..qk_blocks]
                            }
                        }
                    } else {
                        &[]
                    };
                    action(combined, q8_slice, qk_slice)
                })
            })
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Directly writes quantized GEMM dot products (plus optional bias) across row slices."
    )]
    pub(super) fn add_packed_rows(
        ggml_type: u32,
        bytes: &[u8],
        in_dim: usize,
        caps: Arm64QuantCaps,
        q8_act: &[Q8_0ActBlock],
        qk_act: &[Q8_KActBlock],
        bias: Option<&[f32]>,
        start_row: usize,
        dst: &mut [f32],
    ) {
        let (block, elem_bytes) = match ggml_type {
            8 => (Q8_0_BLOCK_ELEMENTS, Q8_0_BLOCK_BYTES),
            12 => (QK_K, Q4_K_BLOCK_BYTES),
            14 => (QK_K, Q6_K_BLOCK_BYTES),
            _ => return,
        };
        let row_bytes = (in_dim / block) * elem_bytes;
        let mut processed = 0_usize;
        if ggml_type == 8 {
            let strip_count = dst.len() / 8;
            if strip_count > 0 {
                let strip_rows = strip_count * 8;
                // Q8_0 scales are validated finite at load time via weights::validate_packed_parallel.
                dot_q8_0_16rows_finite_scales_strips(
                    caps,
                    bytes,
                    start_row,
                    strip_count,
                    q8_act,
                    &mut dst[..strip_rows],
                );
                if let Some(b_slice) = bias {
                    for (slot, &b) in dst[..strip_rows].iter_mut().zip(&b_slice[..strip_rows]) {
                        *slot = b + *slot;
                    }
                }
                processed = strip_rows;
            }
        } else if ggml_type == 14 {
            let strip_count = dst.len() / 8;
            if strip_count > 0 {
                let strip_rows = strip_count * 8;
                // Q6_K scales are validated finite at load time via weights::validate_packed_parallel.
                dot_q6_k_8rows_finite_scales_strips(
                    caps,
                    bytes,
                    start_row,
                    strip_count,
                    qk_act,
                    &mut dst[..strip_rows],
                );
                if let Some(b_slice) = bias {
                    for (slot, &b) in dst[..strip_rows].iter_mut().zip(&b_slice[..strip_rows]) {
                        *slot = b + *slot;
                    }
                }
                processed = strip_rows;
            }
        }
        for quad in dst[processed..].chunks_exact_mut(4) {
            let r0 = (start_row + processed) * row_bytes;
            let row_refs = [
                &bytes[r0..r0 + row_bytes],
                &bytes[r0 + row_bytes..r0 + 2 * row_bytes],
                &bytes[r0 + 2 * row_bytes..r0 + 3 * row_bytes],
                &bytes[r0 + 3 * row_bytes..r0 + 4 * row_bytes],
            ];
            let sums = match ggml_type {
                8 => dot_q8_0_4rows(caps, row_refs, q8_act),
                12 => dot_q4_k_4rows(caps, row_refs, qk_act),
                _ => dot_q6_k_4rows(caps, row_refs, qk_act),
            };
            if let Some(b_slice) = bias {
                for ((slot, &b), add) in quad
                    .iter_mut()
                    .zip(&b_slice[processed..processed + 4])
                    .zip(sums)
                {
                    *slot = b + add;
                }
            } else {
                for (slot, add) in quad.iter_mut().zip(sums) {
                    *slot = add;
                }
            }
            processed += 4;
        }
        for (local, slot) in dst[processed..].iter_mut().enumerate() {
            let off = (start_row + processed + local) * row_bytes;
            let row = &bytes[off..off + row_bytes];
            let val = match ggml_type {
                8 => dot_q8_0_row(caps, row, q8_act),
                12 => dot_q4_k_row(caps, row, qk_act),
                _ => dot_q6_k_row(caps, row, qk_act),
            };
            *slot = if let Some(b_slice) = bias {
                b_slice[processed + local] + val
            } else {
                val
            };
        }
    }

    const fn strip_row_align(out_dim: usize) -> usize {
        if out_dim.is_multiple_of(16) { 16 } else { 8 }
    }

    pub(super) fn dispatch_packed_quant_kernels(
        ggml_type: u32,
        bytes: &[u8],
        in_dim: usize,
        input: &[f32],
        bias: Option<&[f32]>,
        worker_count: usize,
        out: &mut [f32],
    ) -> bool {
        if !matches!(ggml_type, 8 | 12 | 14) {
            return false;
        }
        let caps = Arm64QuantCaps::detect();
        if !caps.dotprod {
            return false;
        }
        if ggml_type == 8 {
            let align = strip_row_align(out.len());
            with_q8_0_act(input, |act| {
                run_row_chunks_aligned(out, worker_count, align, |start_row, dst| {
                    let b_slice = bias.map(|b| &b[start_row..start_row + dst.len()]);
                    add_packed_rows(8, bytes, in_dim, caps, act, &[], b_slice, start_row, dst);
                });
            });
        } else {
            let align = if ggml_type == 14 {
                strip_row_align(out.len())
            } else {
                4
            };
            with_q8_k_act(input, |act| {
                run_row_chunks_aligned(out, worker_count, align, |start_row, dst| {
                    let b_slice = bias.map(|b| &b[start_row..start_row + dst.len()]);
                    add_packed_rows(
                        ggml_type,
                        bytes,
                        in_dim,
                        caps,
                        &[],
                        act,
                        b_slice,
                        start_row,
                        dst,
                    );
                });
            });
        }
        true
    }

    fn add_repacked_strip_rows<Act>(
        bytes: &[u8],
        in_dim: usize,
        block_elems: usize,
        strip_block_bytes: usize,
        act: &[Act],
        bias: Option<&[f32]>,
        start_row: usize,
        dst: &mut [f32],
        dot_strips: impl Fn(&[u8], usize, usize, &[Act], &mut [f32]),
        dot_strip: impl Fn(&[u8], &[Act]) -> [f32; 8],
    ) {
        let strip_bytes = (in_dim / block_elems) * strip_block_bytes;
        let mut idx = 0_usize;
        while idx < dst.len() {
            let abs_row = start_row + idx;
            let strip_idx = abs_row / 8;
            let lane = abs_row % 8;
            if lane == 0 && dst.len() - idx >= 8 {
                let strip_count = (dst.len() - idx) / 8;
                let take = strip_count * 8;
                dot_strips(
                    bytes,
                    strip_idx,
                    strip_count,
                    act,
                    &mut dst[idx..idx + take],
                );
                if let Some(b_slice) = bias {
                    for (slot, &b) in dst[idx..idx + take]
                        .iter_mut()
                        .zip(&b_slice[idx..idx + take])
                    {
                        *slot = b + *slot;
                    }
                }
                idx += take;
                continue;
            }
            let strip = &bytes[strip_idx * strip_bytes..(strip_idx + 1) * strip_bytes];
            let vals = dot_strip(strip, act);
            let take = (8 - lane).min(dst.len() - idx);
            if let Some(b_slice) = bias {
                for k in 0..take {
                    dst[idx + k] = b_slice[idx + k] + vals[lane + k];
                }
            } else {
                dst[idx..idx + take].copy_from_slice(&vals[lane..lane + take]);
            }
            idx += take;
        }
    }

    pub(super) fn add_repacked_rows(
        bytes: &[u8],
        in_dim: usize,
        caps: Arm64QuantCaps,
        qk_act: &[Q8_KActBlock],
        bias: Option<&[f32]>,
        start_row: usize,
        dst: &mut [f32],
    ) {
        // RepackedQ4K8 scales are validated finite at load time via repack_q4_k_8rows.
        add_repacked_strip_rows(
            bytes,
            in_dim,
            QK_K,
            Q4_K_REPACK8_BLOCK_BYTES,
            qk_act,
            bias,
            start_row,
            dst,
            |data, strip_idx, strip_count, act, out| {
                dot_q4_k_repacked16_finite_scales_strips(
                    caps,
                    data,
                    strip_idx,
                    strip_count,
                    act,
                    out,
                );
            },
            |strip, act| dot_q4_k_repacked8_finite_scales(caps, strip, act),
        );
    }

    pub(super) fn add_repacked_q6_k_rows(
        bytes: &[u8],
        in_dim: usize,
        caps: Arm64QuantCaps,
        qk_act: &[Q8_KActBlock],
        bias: Option<&[f32]>,
        start_row: usize,
        dst: &mut [f32],
    ) {
        // RepackedQ6K8 scales are validated finite at load time via repack_q6_k_8rows.
        add_repacked_strip_rows(
            bytes,
            in_dim,
            QK_K,
            REPACKED_Q6_K_8_BLOCK_BYTES,
            qk_act,
            bias,
            start_row,
            dst,
            |data, strip_idx, strip_count, act, out| {
                dot_repacked_q6_k_16_finite_scales_strips(
                    caps,
                    data,
                    strip_idx,
                    strip_count,
                    act,
                    out,
                );
            },
            |strip, act| dot_repacked_q6_k_8_finite_scales(caps, strip, act),
        );
    }

    pub(super) fn add_repacked_q8_0_8_rows(
        bytes: &[u8],
        in_dim: usize,
        caps: Arm64QuantCaps,
        q8_act: &[Q8_0ActBlock],
        bias: Option<&[f32]>,
        start_row: usize,
        dst: &mut [f32],
    ) {
        // RepackedQ8_0_8 scales are validated finite at repack time via repack_q8_0_8rows.
        add_repacked_strip_rows(
            bytes,
            in_dim,
            Q8_0_BLOCK_ELEMENTS,
            REPACKED_Q8_0_8_BLOCK_BYTES,
            q8_act,
            bias,
            start_row,
            dst,
            |data, strip_idx, strip_count, act, out| {
                dot_repacked_q8_0_16_finite_scales_strips(
                    caps,
                    data,
                    strip_idx,
                    strip_count,
                    act,
                    out,
                );
            },
            |strip, act| dot_repacked_q8_0_8_finite_scales(caps, strip, act),
        );
    }

    pub(super) fn dispatch_repacked_q4_k(
        bytes: &[u8],
        in_dim: usize,
        input: &[f32],
        bias: Option<&[f32]>,
        worker_count: usize,
        out: &mut [f32],
    ) -> bool {
        let caps = Arm64QuantCaps::detect();
        if !caps.dotprod {
            return false;
        }
        let align = strip_row_align(out.len());
        with_q8_k_act(input, |act| {
            run_row_chunks_aligned(out, worker_count, align, |start_row, dst| {
                let b_slice = bias.map(|b| &b[start_row..start_row + dst.len()]);
                add_repacked_rows(bytes, in_dim, caps, act, b_slice, start_row, dst);
            });
        });
        true
    }

    pub(super) fn dispatch_repacked_q6_k(
        bytes: &[u8],
        in_dim: usize,
        input: &[f32],
        bias: Option<&[f32]>,
        worker_count: usize,
        out: &mut [f32],
    ) -> bool {
        let caps = Arm64QuantCaps::detect();
        if !caps.dotprod {
            return false;
        }
        let align = strip_row_align(out.len());
        with_q8_k_act(input, |act| {
            run_row_chunks_aligned(out, worker_count, align, |start_row, dst| {
                let b_slice = bias.map(|b| &b[start_row..start_row + dst.len()]);
                add_repacked_q6_k_rows(bytes, in_dim, caps, act, b_slice, start_row, dst);
            });
        });
        true
    }

    pub(super) fn dispatch_repacked_q8_0_8(
        bytes: &[u8],
        in_dim: usize,
        input: &[f32],
        bias: Option<&[f32]>,
        worker_count: usize,
        out: &mut [f32],
    ) -> bool {
        let caps = Arm64QuantCaps::detect();
        if !caps.dotprod {
            return false;
        }
        let align = strip_row_align(out.len());
        with_q8_0_act(input, |act| {
            run_row_chunks_aligned(out, worker_count, align, |start_row, dst| {
                let b_slice = bias.map(|b| &b[start_row..start_row + dst.len()]);
                add_repacked_q8_0_8_rows(bytes, in_dim, caps, act, b_slice, start_row, dst);
            });
        });
        true
    }

    #[derive(Clone, Copy)]
    pub(super) enum GroupKind<'a> {
        Packed { ggml_type: u32, bytes: &'a [u8] },
        RepackedQ4K8(&'a [u8]),
        RepackedQ6K8(&'a [u8]),
        RepackedQ8_0_8(&'a [u8]),
    }

    pub(super) fn classify_group_proj(proj: &LinearProjection) -> Option<GroupKind<'_>> {
        if let Some((ggml_type, bytes)) = proj.weight.packed_slice()
            && matches!(ggml_type, 8 | 12 | 14)
        {
            return Some(GroupKind::Packed { ggml_type, bytes });
        }
        match &proj.weight {
            WeightQuantization::RepackedQ4K8 { bytes } => Some(GroupKind::RepackedQ4K8(bytes)),
            WeightQuantization::RepackedQ6K8 { bytes } => Some(GroupKind::RepackedQ6K8(bytes)),
            WeightQuantization::RepackedQ8_0_8 { bytes } => Some(GroupKind::RepackedQ8_0_8(bytes)),
            _ => None,
        }
    }

    fn aligned_band_cols(output: usize, band_count: usize, align: usize) -> Vec<usize> {
        if output == 0 {
            return Vec::new();
        }
        let eff_align = align.max(1);
        let groups = output.div_ceil(eff_align);
        let active = band_count.clamp(1, 256).min(groups.max(1));
        let base_groups = groups / active;
        let rem_groups = groups % active;
        let mut cols = Vec::with_capacity(active);
        let mut assigned = 0_usize;
        for idx in 0..active {
            let count = base_groups + usize::from(idx < rem_groups);
            let take = count.saturating_mul(eff_align).min(output - assigned);
            if take > 0 {
                cols.push(take);
                assigned += take;
            }
        }
        cols
    }

    #[inline]
    fn four_rows(bytes: &[u8], abs_row: usize, row_bytes: usize) -> [&[u8]; 4] {
        std::array::from_fn(|r| {
            let start = (abs_row + r) * row_bytes;
            &bytes[start..start + row_bytes]
        })
    }

    #[inline]
    fn eight_rows(bytes: &[u8], abs_row: usize, row_bytes: usize) -> [&[u8]; 8] {
        std::array::from_fn(|r| {
            let start = (abs_row + r) * row_bytes;
            &bytes[start..start + row_bytes]
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Quantizes F32 batch inputs into Q8_0/Q8_K blocks and optional I8MM 8-token panels."
    )]
    fn prepare_batch_acts(
        inputs: &[f32],
        in_dim: usize,
        seq_len: usize,
        effective_workers: usize,
        need_q8: bool,
        q8_blocks_per_tok: usize,
        q8_panel_count: usize,
        q8_buf: &mut [Q8_0ActBlock],
        q8_panels_buf: &mut [Q8_0ActPanel8],
        need_qk: bool,
        qk_blocks_per_tok: usize,
        qk_panel_count: usize,
        qk_buf: &mut [Q8_KActBlock],
        qk_panels_buf: &mut [Q8_KActPanel8],
    ) {
        if need_q8 {
            quantize_batch_parallel(
                inputs,
                in_dim,
                seq_len,
                q8_blocks_per_tok,
                q8_buf,
                effective_workers,
                quantize_row_q8_0,
            );
            if q8_panel_count > 0 {
                pack_panels8_parallel(
                    q8_buf,
                    q8_blocks_per_tok,
                    q8_panel_count,
                    seq_len,
                    in_dim,
                    q8_panels_buf,
                    effective_workers,
                    pack_q8_0_act_panels8,
                );
            }
        }
        if need_qk {
            quantize_batch_parallel(
                inputs,
                in_dim,
                seq_len,
                qk_blocks_per_tok,
                qk_buf,
                effective_workers,
                quantize_row_q8_k,
            );
            if qk_panel_count > 0 {
                pack_panels8_parallel(
                    qk_buf,
                    qk_blocks_per_tok,
                    qk_panel_count,
                    seq_len,
                    in_dim,
                    qk_panels_buf,
                    effective_workers,
                    pack_q8_k_act_panels8,
                );
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Generic 4-row GEMM kernel writes directly into a disjoint RowMajorBand with optional fused bias."
    )]
    fn run_band_4row_quant<Act>(
        bytes: &[u8],
        row_bytes: usize,
        blocks: usize,
        seq_len: usize,
        bias: Option<&[f32]>,
        acts: &[Act],
        band: &mut RowMajorBand<'_>,
        mut local_col: usize,
        gemm_4x2: impl Fn([&[u8]; 4], &[Act], &[Act]) -> [[f32; 2]; 4],
        dot_4rows: impl Fn([&[u8]; 4], &[Act]) -> [f32; 4],
        dot_row: impl Fn(&[u8], &[Act]) -> f32,
    ) -> bool {
        let start_row = band.col_start();
        let rows_here = band.col_len();
        let mut all_finite = true;
        while local_col + 4 <= rows_here {
            let abs_row = start_row + local_col;
            let row_refs = four_rows(bytes, abs_row, row_bytes);
            let b4: Option<[f32; 4]> = bias.map(|b| std::array::from_fn(|r| b[abs_row + r]));
            let b_slice = b4.as_ref().map(|a| a.as_slice());
            let mut t = 0_usize;
            while t + 1 < seq_len {
                let a0 = &acts[t * blocks..(t + 1) * blocks];
                let a1 = &acts[(t + 1) * blocks..(t + 2) * blocks];
                let tile = gemm_4x2(row_refs, a0, a1);
                let c0: [f32; 4] = std::array::from_fn(|r| tile[r][0]);
                let c1: [f32; 4] = std::array::from_fn(|r| tile[r][1]);
                if !band.write_token_slice_biased(t, local_col, &c0, b_slice) {
                    all_finite = false;
                }
                if !band.write_token_slice_biased(t + 1, local_col, &c1, b_slice) {
                    all_finite = false;
                }
                t += 2;
            }
            if t < seq_len {
                let a0 = &acts[t * blocks..(t + 1) * blocks];
                let col = dot_4rows(row_refs, a0);
                if !band.write_token_slice_biased(t, local_col, &col, b_slice) {
                    all_finite = false;
                }
            }
            local_col += 4;
        }
        while local_col < rows_here {
            let abs_row = start_row + local_col;
            let w_row = &bytes[abs_row * row_bytes..(abs_row + 1) * row_bytes];
            let b1 = bias.map(|b| [b[abs_row]]);
            let b_slice = b1.as_ref().map(|a| a.as_slice());
            for t in 0..seq_len {
                let val = dot_row(w_row, &acts[t * blocks..(t + 1) * blocks]);
                if !band.write_token_slice_biased(t, local_col, &[val], b_slice) {
                    all_finite = false;
                }
            }
            local_col += 1;
        }
        all_finite
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Writes the remaining 0..7 tail tokens for an 8-row unaligned/row-major strip into a RowMajorBand."
    )]
    fn write_8row_tail_tokens<Act>(
        row_refs: [&[u8]; 8],
        blocks: usize,
        seq_len: usize,
        mut t: usize,
        acts: &[Act],
        band: &mut RowMajorBand<'_>,
        local_col: usize,
        b_slice: Option<&[f32]>,
        gemm_8x4: &(impl Fn([&[u8]; 8], [&[Act]; 4]) -> [[f32; 4]; 8] + ?Sized),
        gemm_8x2: &(impl Fn([&[u8]; 8], [&[Act]; 2]) -> [[f32; 2]; 8] + ?Sized),
        dot_8rows: &(impl Fn([&[u8]; 8], &[Act]) -> [f32; 8] + ?Sized),
    ) -> bool {
        let mut all_finite = true;
        if t + 4 <= seq_len {
            let tile_acts: [&[Act]; 4] =
                std::array::from_fn(|k| &acts[(t + k) * blocks..(t + k + 1) * blocks]);
            let tile = gemm_8x4(row_refs, tile_acts);
            for k in 0..4 {
                let col: [f32; 8] = std::array::from_fn(|r| tile[r][k]);
                if !band.write_token_slice_biased(t + k, local_col, &col, b_slice) {
                    all_finite = false;
                }
            }
            t += 4;
        }
        if t + 2 <= seq_len {
            let tile_acts: [&[Act]; 2] =
                std::array::from_fn(|k| &acts[(t + k) * blocks..(t + k + 1) * blocks]);
            let tile = gemm_8x2(row_refs, tile_acts);
            for k in 0..2 {
                let col: [f32; 8] = std::array::from_fn(|r| tile[r][k]);
                if !band.write_token_slice_biased(t + k, local_col, &col, b_slice) {
                    all_finite = false;
                }
            }
            t += 2;
        }
        if t < seq_len {
            let col = dot_8rows(row_refs, &acts[t * blocks..(t + 1) * blocks]);
            if !band.write_token_slice_biased(t, local_col, &col, b_slice) {
                all_finite = false;
            }
        }
        all_finite
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Generic 8-row I8MM GEMM kernel writes directly into a disjoint RowMajorBand with optional fused bias."
    )]
    fn run_band_8row_quant<Act>(
        bytes: &[u8],
        in_dim: usize,
        seq_len: usize,
        block_elems: usize,
        elem_bytes: usize,
        bias: Option<&[f32]>,
        acts: &[Act],
        panel_count: usize,
        band: &mut RowMajorBand<'_>,
        gemm_strips_into_band: impl Fn(
            usize,
            usize,
            &mut RowMajorBand<'_>,
            usize,
            Option<&[f32]>,
        ) -> bool,
        gemm_8x8: impl Fn([&[u8]; 8], [&[Act]; 8]) -> [[f32; 8]; 8],
        gemm_8x4: impl Fn([&[u8]; 8], [&[Act]; 4]) -> [[f32; 4]; 8],
        gemm_8x2: impl Fn([&[u8]; 8], [&[Act]; 2]) -> [[f32; 2]; 8],
        dot_8rows: impl Fn([&[u8]; 8], &[Act]) -> [f32; 8],
        gemm_4x2: impl Fn([&[u8]; 4], &[Act], &[Act]) -> [[f32; 2]; 4],
        dot_4rows: impl Fn([&[u8]; 4], &[Act]) -> [f32; 4],
        dot_row: impl Fn(&[u8], &[Act]) -> f32,
    ) -> bool {
        let blocks = in_dim / block_elems;
        let row_bytes = blocks * elem_bytes;
        let start_row = band.col_start();
        let rows_here = band.col_len();
        let mut local_col = 0_usize;
        let mut all_finite = true;
        if panel_count > 0 && rows_here >= 8 {
            let strip_count = rows_here / 8;
            let strip_rows = strip_count * 8;
            let strip_bias = bias.map(|b| &b[start_row..start_row + strip_rows]);
            if !gemm_strips_into_band(start_row, strip_count, band, 0, strip_bias) {
                all_finite = false;
            }
            let t_panel_end = panel_count * 8;
            if t_panel_end < seq_len {
                for s in 0..strip_count {
                    let s_local_col = s * 8;
                    let abs_row = start_row + s_local_col;
                    let row_refs = eight_rows(bytes, abs_row, row_bytes);
                    let b_slice = bias.map(|b| &b[abs_row..abs_row + 8]);
                    if !write_8row_tail_tokens(
                        row_refs,
                        blocks,
                        seq_len,
                        t_panel_end,
                        acts,
                        band,
                        s_local_col,
                        b_slice,
                        &gemm_8x4,
                        &gemm_8x2,
                        &dot_8rows,
                    ) {
                        all_finite = false;
                    }
                }
            }
            local_col = strip_rows;
        } else {
            while local_col + 8 <= rows_here {
                let abs_row = start_row + local_col;
                let row_refs = eight_rows(bytes, abs_row, row_bytes);
                let b_slice = bias.map(|b| &b[abs_row..abs_row + 8]);
                let mut t = 0_usize;
                while t + 8 <= seq_len {
                    let tile_acts: [&[Act]; 8] =
                        std::array::from_fn(|k| &acts[(t + k) * blocks..(t + k + 1) * blocks]);
                    let tile = gemm_8x8(row_refs, tile_acts);
                    for k in 0..8 {
                        let col: [f32; 8] = std::array::from_fn(|r| tile[r][k]);
                        if !band.write_token_slice_biased(t + k, local_col, &col, b_slice) {
                            all_finite = false;
                        }
                    }
                    t += 8;
                }
                if !write_8row_tail_tokens(
                    row_refs, blocks, seq_len, t, acts, band, local_col, b_slice, &gemm_8x4,
                    &gemm_8x2, &dot_8rows,
                ) {
                    all_finite = false;
                }
                local_col += 8;
            }
        }
        if local_col < rows_here
            && !run_band_4row_quant(
                bytes, row_bytes, blocks, seq_len, bias, acts, band, local_col, gemm_4x2,
                dot_4rows, dot_row,
            )
        {
            all_finite = false;
        }
        all_finite
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Writes the remaining 0..7 tail tokens for a repacked 8-row strip into a RowMajorBand."
    )]
    fn write_repacked_tail_tokens<Act>(
        strip: &[u8],
        blocks: usize,
        seq_len: usize,
        mut t: usize,
        acts: &[Act],
        band: &mut RowMajorBand<'_>,
        local_col: usize,
        lane: usize,
        take: usize,
        b_slice: Option<&[f32]>,
        gemm_8x4: &(impl Fn(&[u8], [&[Act]; 4]) -> [[f32; 4]; 8] + ?Sized),
        gemm_8x2: &(impl Fn(&[u8], [&[Act]; 2]) -> [[f32; 2]; 8] + ?Sized),
        dot_8rows: &(impl Fn(&[u8], &[Act]) -> [f32; 8] + ?Sized),
    ) -> bool {
        let mut all_finite = true;
        if t + 4 <= seq_len {
            let tile_acts: [&[Act]; 4] =
                std::array::from_fn(|k| &acts[(t + k) * blocks..(t + k + 1) * blocks]);
            let tile = gemm_8x4(strip, tile_acts);
            for k in 0..4 {
                let mut col = [0.0_f32; 8];
                for r in 0..take {
                    col[r] = tile[lane + r][k];
                }
                if !band.write_token_slice_biased(t + k, local_col, &col[..take], b_slice) {
                    all_finite = false;
                }
            }
            t += 4;
        }
        if t + 2 <= seq_len {
            let a0 = &acts[t * blocks..(t + 1) * blocks];
            let a1 = &acts[(t + 1) * blocks..(t + 2) * blocks];
            let tile = gemm_8x2(strip, [a0, a1]);
            for k in 0..2 {
                let mut col = [0.0_f32; 8];
                for r in 0..take {
                    col[r] = tile[lane + r][k];
                }
                if !band.write_token_slice_biased(t + k, local_col, &col[..take], b_slice) {
                    all_finite = false;
                }
            }
            t += 2;
        }
        if t < seq_len {
            let a0 = &acts[t * blocks..(t + 1) * blocks];
            let col = dot_8rows(strip, a0);
            if !band.write_token_slice_biased(t, local_col, &col[lane..lane + take], b_slice) {
                all_finite = false;
            }
        }
        all_finite
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Executes repacked 8-row strip batched GEMM directly into a disjoint RowMajorBand with optional fused bias."
    )]
    fn run_band_repacked_strip_quant<Act>(
        bytes: &[u8],
        in_dim: usize,
        seq_len: usize,
        block_elems: usize,
        strip_block_bytes: usize,
        bias: Option<&[f32]>,
        acts: &[Act],
        panel_count: usize,
        band: &mut RowMajorBand<'_>,
        gemm_strips_into_band: impl Fn(
            usize,
            usize,
            &mut RowMajorBand<'_>,
            usize,
            Option<&[f32]>,
        ) -> bool,
        gemm_8x8: impl Fn(&[u8], [&[Act]; 8]) -> [[f32; 8]; 8],
        gemm_8x4: impl Fn(&[u8], [&[Act]; 4]) -> [[f32; 4]; 8],
        gemm_8x2: impl Fn(&[u8], [&[Act]; 2]) -> [[f32; 2]; 8],
        dot_8rows: impl Fn(&[u8], &[Act]) -> [f32; 8],
    ) -> bool {
        let blocks = in_dim / block_elems;
        let strip_bytes = blocks * strip_block_bytes;
        let start_row = band.col_start();
        let rows_here = band.col_len();
        let mut local_col = 0_usize;
        let mut all_finite = true;
        while local_col < rows_here {
            let abs_row = start_row + local_col;
            let strip_idx = abs_row / 8;
            let lane = abs_row % 8;
            if panel_count > 0 && lane == 0 && rows_here - local_col >= 8 {
                let strip_count = (rows_here - local_col) / 8;
                let strip_rows = strip_count * 8;
                let strip_bias = bias.map(|b| &b[abs_row..abs_row + strip_rows]);
                if !gemm_strips_into_band(strip_idx, strip_count, band, local_col, strip_bias) {
                    all_finite = false;
                }
                let t_panel_end = panel_count * 8;
                if t_panel_end < seq_len {
                    for s in 0..strip_count {
                        let s_local_col = local_col + s * 8;
                        let s_abs_row = abs_row + s * 8;
                        let strip = &bytes
                            [(strip_idx + s) * strip_bytes..(strip_idx + s + 1) * strip_bytes];
                        let b_slice = bias.map(|b| &b[s_abs_row..s_abs_row + 8]);
                        if !write_repacked_tail_tokens(
                            strip,
                            blocks,
                            seq_len,
                            t_panel_end,
                            acts,
                            band,
                            s_local_col,
                            0,
                            8,
                            b_slice,
                            &gemm_8x4,
                            &gemm_8x2,
                            &dot_8rows,
                        ) {
                            all_finite = false;
                        }
                    }
                }
                local_col += strip_rows;
                continue;
            }
            let take = (8 - lane).min(rows_here - local_col);
            let strip = &bytes[strip_idx * strip_bytes..(strip_idx + 1) * strip_bytes];
            let b_slice = bias.map(|b| &b[abs_row..abs_row + take]);
            let mut t = 0_usize;
            while t + 8 <= seq_len {
                let tile_acts: [&[Act]; 8] =
                    std::array::from_fn(|k| &acts[(t + k) * blocks..(t + k + 1) * blocks]);
                let tile = gemm_8x8(strip, tile_acts);
                for k in 0..8 {
                    let mut col = [0.0_f32; 8];
                    for r in 0..take {
                        col[r] = tile[lane + r][k];
                    }
                    if !band.write_token_slice_biased(t + k, local_col, &col[..take], b_slice) {
                        all_finite = false;
                    }
                }
                t += 8;
            }
            if !write_repacked_tail_tokens(
                strip, blocks, seq_len, t, acts, band, local_col, lane, take, b_slice, &gemm_8x4,
                &gemm_8x2, &dot_8rows,
            ) {
                all_finite = false;
            }
            local_col += take;
        }
        all_finite
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatches batched quantized GEMM directly into a disjoint RowMajorBand over shared pre-quantized batch activations."
    )]
    fn run_band_quant(
        kind: GroupKind<'_>,
        bias: Option<&[f32]>,
        in_dim: usize,
        seq_len: usize,
        caps: Arm64QuantCaps,
        q8_act: &[Q8_0ActBlock],
        q8_panels: &[Q8_0ActPanel8],
        q8_panel_count: usize,
        qk_act: &[Q8_KActBlock],
        qk_panels: &[Q8_KActPanel8],
        qk_panel_count: usize,
        band: &mut RowMajorBand<'_>,
    ) -> bool {
        match kind {
            GroupKind::Packed {
                ggml_type: 8,
                bytes,
            } => {
                let blocks = in_dim / Q8_0_BLOCK_ELEMENTS;
                let panels = if q8_panel_count > 0 {
                    &q8_panels[..q8_panel_count * blocks]
                } else {
                    &[]
                };
                run_band_8row_quant(
                    bytes,
                    in_dim,
                    seq_len,
                    Q8_0_BLOCK_ELEMENTS,
                    Q8_0_BLOCK_BYTES,
                    bias,
                    q8_act,
                    q8_panel_count,
                    band,
                    |start_row, strip_count, b, local_col, bias_slice| {
                        // Q8_0 scales are validated finite at load time via weights::validate_packed_parallel.
                        gemm_q8_0_8x_panels_strips_into_band::<true>(
                            caps,
                            bytes,
                            start_row,
                            strip_count,
                            panels,
                            q8_panel_count,
                            blocks,
                            b,
                            local_col,
                            bias_slice,
                        )
                    },
                    |r, a| gemm_q8_0_8x8_finite_scales(caps, r, a),
                    |r, a| gemm_q8_0_8x4_finite_scales(caps, r, a),
                    |r, a| gemm_q8_0_8x2_finite_scales(caps, r, a),
                    |r, a| dot_q8_0_8rows_finite_scales(caps, r, a),
                    |r, a0, a1| gemm_q8_0_4x2(caps, r, a0, a1),
                    |r, a0| dot_q8_0_4rows(caps, r, a0),
                    |r, a0| dot_q8_0_row(caps, r, a0),
                )
            }
            GroupKind::Packed {
                ggml_type: 12,
                bytes,
            } => {
                let blocks = in_dim / QK_K;
                run_band_4row_quant(
                    bytes,
                    blocks * Q4_K_BLOCK_BYTES,
                    blocks,
                    seq_len,
                    bias,
                    qk_act,
                    band,
                    0,
                    |r, a0, a1| gemm_q4_k_4x2(caps, r, a0, a1),
                    |r, a0| dot_q4_k_4rows(caps, r, a0),
                    |r, a0| dot_q4_k_row(caps, r, a0),
                )
            }
            GroupKind::Packed { bytes, .. } => {
                let blocks = in_dim / QK_K;
                let panels = if qk_panel_count > 0 {
                    &qk_panels[..qk_panel_count * blocks]
                } else {
                    &[]
                };
                run_band_8row_quant(
                    bytes,
                    in_dim,
                    seq_len,
                    QK_K,
                    Q6_K_BLOCK_BYTES,
                    bias,
                    qk_act,
                    qk_panel_count,
                    band,
                    |start_row, strip_count, b, local_col, bias_slice| {
                        // Q6_K scales are validated finite at load time via weights::validate_packed_parallel.
                        gemm_q6_k_8x_panels_strips_into_band::<true>(
                            caps,
                            bytes,
                            start_row,
                            strip_count,
                            panels,
                            qk_panel_count,
                            blocks,
                            b,
                            local_col,
                            bias_slice,
                        )
                    },
                    |r, a| gemm_q6_k_8x8(caps, r, a),
                    |r, a| gemm_q6_k_8x4(caps, r, a),
                    |r, a| gemm_q6_k_8x2(caps, r, a),
                    |r, a| dot_q6_k_8rows_finite_scales(caps, r, a),
                    |r, a0, a1| gemm_q6_k_4x2(caps, r, a0, a1),
                    |r, a0| dot_q6_k_4rows(caps, r, a0),
                    |r, a0| dot_q6_k_row(caps, r, a0),
                )
            }
            GroupKind::RepackedQ4K8(bytes) => {
                let blocks = in_dim / QK_K;
                let panels = if qk_panel_count > 0 {
                    &qk_panels[..qk_panel_count * blocks]
                } else {
                    &[]
                };
                run_band_repacked_strip_quant(
                    bytes,
                    in_dim,
                    seq_len,
                    QK_K,
                    Q4_K_REPACK8_BLOCK_BYTES,
                    bias,
                    qk_act,
                    qk_panel_count,
                    band,
                    |start_strip, strip_count, b, local_col, bias_slice| {
                        // RepackedQ4K8 scales are validated finite at load time via repack_q4_k_8rows.
                        gemm_q4_k_repacked8_8x_panels_strips_into_band::<true>(
                            caps,
                            bytes,
                            start_strip,
                            strip_count,
                            panels,
                            qk_panel_count,
                            blocks,
                            b,
                            local_col,
                            bias_slice,
                        )
                    },
                    |strip, a| gemm_q4_k_repacked8_8x8_finite_scales(caps, strip, a),
                    |strip, a| gemm_q4_k_repacked8_8x4_finite_scales(caps, strip, a),
                    |strip, a| gemm_q4_k_repacked8_8x2_finite_scales(caps, strip, a),
                    |strip, a| dot_q4_k_repacked8_finite_scales(caps, strip, a),
                )
            }
            GroupKind::RepackedQ6K8(bytes) => {
                let blocks = in_dim / QK_K;
                let panels = if qk_panel_count > 0 {
                    &qk_panels[..qk_panel_count * blocks]
                } else {
                    &[]
                };
                run_band_repacked_strip_quant(
                    bytes,
                    in_dim,
                    seq_len,
                    QK_K,
                    REPACKED_Q6_K_8_BLOCK_BYTES,
                    bias,
                    qk_act,
                    qk_panel_count,
                    band,
                    |start_strip, strip_count, b, local_col, bias_slice| {
                        // RepackedQ6K8 scales are validated finite at load time via repack_q6_k_8rows.
                        gemm_repacked_q6_k_8_8x_panels_finite_scales_strips_into_band(
                            caps,
                            bytes,
                            start_strip,
                            strip_count,
                            panels,
                            qk_panel_count,
                            blocks,
                            b,
                            local_col,
                            bias_slice,
                        )
                    },
                    |strip, a| gemm_repacked_q6_k_8_8x8_finite_scales(caps, strip, a),
                    |strip, a| gemm_repacked_q6_k_8_8x4_finite_scales(caps, strip, a),
                    |strip, a| gemm_repacked_q6_k_8_8x2_finite_scales(caps, strip, a),
                    |strip, a| dot_repacked_q6_k_8_finite_scales(caps, strip, a),
                )
            }
            GroupKind::RepackedQ8_0_8(bytes) => {
                let blocks = in_dim / Q8_0_BLOCK_ELEMENTS;
                let panels = if q8_panel_count > 0 {
                    &q8_panels[..q8_panel_count * blocks]
                } else {
                    &[]
                };
                run_band_repacked_strip_quant(
                    bytes,
                    in_dim,
                    seq_len,
                    Q8_0_BLOCK_ELEMENTS,
                    REPACKED_Q8_0_8_BLOCK_BYTES,
                    bias,
                    q8_act,
                    q8_panel_count,
                    band,
                    |start_strip, strip_count, b, local_col, bias_slice| {
                        // RepackedQ8_0_8 scales are validated finite at repack time via repack_q8_0_8rows.
                        gemm_repacked_q8_0_8_8x_panels_finite_scales_strips_into_band(
                            caps,
                            bytes,
                            start_strip,
                            strip_count,
                            panels,
                            q8_panel_count,
                            blocks,
                            b,
                            local_col,
                            bias_slice,
                        )
                    },
                    |strip, a| gemm_repacked_q8_0_8_8x8(caps, strip, a),
                    |strip, a| gemm_repacked_q8_0_8_8x4(caps, strip, a),
                    |strip, a| gemm_repacked_q8_0_8_8x2(caps, strip, a),
                    |strip, a| dot_repacked_q8_0_8_finite_scales(caps, strip, a),
                )
            }
        }
    }

    const fn kind_row_align(kind: GroupKind<'_>) -> usize {
        match kind {
            GroupKind::RepackedQ4K8(_)
            | GroupKind::RepackedQ6K8(_)
            | GroupKind::RepackedQ8_0_8(_)
            | GroupKind::Packed {
                ggml_type: 8 | 14, ..
            } => 8,
            GroupKind::Packed { .. } => 4,
        }
    }

    pub(super) fn dispatch_batch_group_quant_kernels(
        targets: &mut [(
            &LinearProjection,
            Option<&super::LoraProjectionPatch>,
            &mut Vec<f32>,
        )],
        inputs: &[f32],
        seq_len: usize,
        worker_count: usize,
    ) -> bool {
        let caps = Arm64QuantCaps::detect();
        if !caps.dotprod || targets.is_empty() {
            return false;
        }
        struct Segment<'a> {
            len: usize,
            in_dim: usize,
            kind: GroupKind<'a>,
            bias: Option<&'a [f32]>,
        }
        let mut segments = Vec::with_capacity(targets.len());
        let mut need_q8 = false;
        let mut need_qk = false;
        let mut need_q8_panels = false;
        let mut need_qk_panels = false;
        let mut total_out = 0_usize;
        let mut max_target_out = 0_usize;
        let panel_count = seq_len / 8;
        for (proj, _, _) in targets.iter() {
            let Some(kind) = classify_group_proj(proj) else {
                return false;
            };
            match kind {
                GroupKind::Packed { ggml_type: 8, .. } | GroupKind::RepackedQ8_0_8(_) => {
                    need_q8 = true;
                    if caps.i8mm && panel_count > 0 && proj.out_dim >= 8 {
                        need_q8_panels = true;
                    }
                }
                GroupKind::RepackedQ4K8(_)
                | GroupKind::RepackedQ6K8(_)
                | GroupKind::Packed { ggml_type: 14, .. } => {
                    need_qk = true;
                    if caps.i8mm && panel_count > 0 && proj.out_dim >= 8 {
                        need_qk_panels = true;
                    }
                }
                _ => need_qk = true,
            }
            max_target_out = max_target_out.max(proj.out_dim);
            segments.push(Segment {
                len: proj.out_dim,
                in_dim: proj.in_dim,
                kind,
                bias: proj.bias.as_deref(),
            });
            total_out += proj.out_dim;
        }
        let in_dim = segments[0].in_dim;
        let q8_blocks_per_tok = in_dim / Q8_0_BLOCK_ELEMENTS;
        let qk_blocks_per_tok = in_dim / QK_K;
        let q8_blocks = if need_q8 {
            seq_len * q8_blocks_per_tok
        } else {
            0
        };
        let qk_blocks = if need_qk {
            seq_len * qk_blocks_per_tok
        } else {
            0
        };
        let q8_panel_count = if need_q8_panels && q8_blocks_per_tok > 0 {
            panel_count
        } else {
            0
        };
        let qk_panel_count = if need_qk_panels && qk_blocks_per_tok > 0 {
            panel_count
        } else {
            0
        };
        let q8_panel_elems = q8_panel_count * q8_blocks_per_tok;
        let qk_panel_elems = qk_panel_count * qk_blocks_per_tok;
        let effective_workers = batch_worker_budget(worker_count, max_target_out);
        let target_total_bands = if effective_workers <= 1 {
            1
        } else if total_out >= effective_workers * 64 {
            effective_workers * 4
        } else {
            effective_workers
        };
        let mut tasks: Vec<(usize, RowMajorBand<'_>)> = Vec::with_capacity(target_total_bands);
        for (seg_idx, (seg, (_, _, out))) in segments.iter().zip(targets.iter_mut()).enumerate() {
            let band_count = if effective_workers <= 1 {
                1
            } else {
                (seg.len * target_total_bands)
                    .div_ceil(total_out.max(1))
                    .max(1)
            };
            let cols = aligned_band_cols(seg.len, band_count, kind_row_align(seg.kind));
            let Some(bands) = split_row_major_bands(out, seq_len, seg.len, &cols) else {
                return false;
            };
            for band in bands {
                tasks.push((seg_idx, band));
            }
        }
        let active_workers = effective_workers.min(tasks.len().max(1));
        with_batch_act_workspace(
            q8_blocks,
            q8_panel_elems,
            qk_blocks,
            qk_panel_elems,
            |q8_buf, q8_panels_buf, qk_buf, qk_panels_buf| {
                prepare_batch_acts(
                    inputs,
                    in_dim,
                    seq_len,
                    effective_workers,
                    need_q8,
                    q8_blocks_per_tok,
                    q8_panel_count,
                    q8_buf,
                    q8_panels_buf,
                    need_qk,
                    qk_blocks_per_tok,
                    qk_panel_count,
                    qk_buf,
                    qk_panels_buf,
                );
                let q8_slice: &[Q8_0ActBlock] = q8_buf;
                let q8_panels_slice: &[Q8_0ActPanel8] = q8_panels_buf;
                let qk_slice: &[Q8_KActBlock] = qk_buf;
                let qk_panels_slice: &[Q8_KActPanel8] = qk_panels_buf;
                row_workers::run_slice_aligned(
                    &mut tasks,
                    active_workers,
                    1,
                    &|_, worker_tasks| {
                        for (seg_idx, band) in worker_tasks {
                            let seg = &segments[*seg_idx];
                            let _ = run_band_quant(
                                seg.kind,
                                seg.bias,
                                seg.in_dim,
                                seq_len,
                                caps,
                                q8_slice,
                                q8_panels_slice,
                                q8_panel_count,
                                qk_slice,
                                qk_panels_slice,
                                qk_panel_count,
                                band,
                            );
                        }
                    },
                );
            },
        );
        true
    }

    pub(super) fn dispatch_batch_quant_kernels(
        proj: &LinearProjection,
        inputs: &[f32],
        seq_len: usize,
        worker_count: usize,
        out: &mut [f32],
    ) -> std::io::Result<bool> {
        let caps = Arm64QuantCaps::detect();
        if !caps.dotprod {
            return Ok(false);
        }
        let Some(kind) = classify_group_proj(proj) else {
            return Ok(false);
        };
        let in_dim = proj.in_dim;
        let out_dim = proj.out_dim;
        let bias = proj.bias.as_deref();
        let is_q8 = matches!(
            kind,
            GroupKind::Packed { ggml_type: 8, .. } | GroupKind::RepackedQ8_0_8(_)
        );
        let q8_blocks_per_tok = in_dim / Q8_0_BLOCK_ELEMENTS;
        let qk_blocks_per_tok = in_dim / QK_K;
        let panel_count = seq_len / 8;
        let q8_blocks = if is_q8 {
            seq_len * q8_blocks_per_tok
        } else {
            0
        };
        let qk_blocks = if is_q8 {
            0
        } else {
            seq_len * qk_blocks_per_tok
        };
        let q8_panel_count =
            if is_q8 && caps.i8mm && panel_count > 0 && out_dim >= 8 && q8_blocks_per_tok > 0 {
                panel_count
            } else {
                0
            };
        let qk_panel_count = if matches!(
            kind,
            GroupKind::RepackedQ4K8(_)
                | GroupKind::RepackedQ6K8(_)
                | GroupKind::Packed { ggml_type: 14, .. }
        ) && caps.i8mm
            && panel_count > 0
            && out_dim >= 8
            && qk_blocks_per_tok > 0
        {
            panel_count
        } else {
            0
        };
        let q8_panel_elems = q8_panel_count * q8_blocks_per_tok;
        let qk_panel_elems = qk_panel_count * qk_blocks_per_tok;
        let effective_workers = batch_worker_budget(worker_count, out_dim);
        let row_workers_active = effective_workers.min(out_dim.max(1));
        let band_cols = aligned_band_cols(out_dim, row_workers_active, kind_row_align(kind));
        let Some(mut bands) = split_row_major_bands(out, seq_len, out_dim, &band_cols) else {
            return Ok(false);
        };
        let active_workers = row_workers_active.min(bands.len().max(1));
        with_batch_act_workspace(
            q8_blocks,
            q8_panel_elems,
            qk_blocks,
            qk_panel_elems,
            |q8_buf, q8_panels_buf, qk_buf, qk_panels_buf| {
                prepare_batch_acts(
                    inputs,
                    in_dim,
                    seq_len,
                    effective_workers,
                    is_q8,
                    q8_blocks_per_tok,
                    q8_panel_count,
                    q8_buf,
                    q8_panels_buf,
                    !is_q8,
                    qk_blocks_per_tok,
                    qk_panel_count,
                    qk_buf,
                    qk_panels_buf,
                );
                let q8_slice: &[Q8_0ActBlock] = q8_buf;
                let q8_panels_slice: &[Q8_0ActPanel8] = q8_panels_buf;
                let qk_slice: &[Q8_KActBlock] = qk_buf;
                let qk_panels_slice: &[Q8_KActPanel8] = qk_panels_buf;
                row_workers::run_slice_aligned(
                    &mut bands,
                    active_workers,
                    1,
                    &|_, worker_bands| {
                        for band in worker_bands {
                            let _ = run_band_quant(
                                kind,
                                bias,
                                in_dim,
                                seq_len,
                                caps,
                                q8_slice,
                                q8_panels_slice,
                                q8_panel_count,
                                qk_slice,
                                qk_panels_slice,
                                qk_panel_count,
                                band,
                            );
                        }
                    },
                );
            },
        );
        Ok(true)
    }

    #[cfg(test)]
    pub(super) fn run_band_quant_with_band_cols_for_test(
        proj: &LinearProjection,
        inputs: &[f32],
        seq_len: usize,
        band_cols: &[usize],
        out: &mut [f32],
    ) -> bool {
        let caps = Arm64QuantCaps::detect();
        let Some(kind) = classify_group_proj(proj) else {
            return false;
        };
        let in_dim = proj.in_dim;
        let out_dim = proj.out_dim;
        let bias = proj.bias.as_deref();
        let is_q8 = matches!(
            kind,
            GroupKind::Packed { ggml_type: 8, .. } | GroupKind::RepackedQ8_0_8(_)
        );
        let q8_blocks_per_tok = in_dim / Q8_0_BLOCK_ELEMENTS;
        let qk_blocks_per_tok = in_dim / QK_K;
        let panel_count = seq_len / 8;
        let q8_blocks = if is_q8 {
            seq_len * q8_blocks_per_tok
        } else {
            0
        };
        let qk_blocks = if is_q8 {
            0
        } else {
            seq_len * qk_blocks_per_tok
        };
        let q8_panel_count =
            if is_q8 && caps.i8mm && panel_count > 0 && out_dim >= 8 && q8_blocks_per_tok > 0 {
                panel_count
            } else {
                0
            };
        let qk_panel_count = if matches!(
            kind,
            GroupKind::RepackedQ4K8(_)
                | GroupKind::RepackedQ6K8(_)
                | GroupKind::Packed { ggml_type: 14, .. }
        ) && caps.i8mm
            && panel_count > 0
            && out_dim >= 8
            && qk_blocks_per_tok > 0
        {
            panel_count
        } else {
            0
        };
        let Some(mut bands) = split_row_major_bands(out, seq_len, out_dim, band_cols) else {
            return false;
        };
        let mut all_finite = true;
        with_batch_act_workspace(
            q8_blocks,
            q8_panel_count * q8_blocks_per_tok,
            qk_blocks,
            qk_panel_count * qk_blocks_per_tok,
            |q8_buf, q8_panels_buf, qk_buf, qk_panels_buf| {
                prepare_batch_acts(
                    inputs,
                    in_dim,
                    seq_len,
                    1,
                    is_q8,
                    q8_blocks_per_tok,
                    q8_panel_count,
                    q8_buf,
                    q8_panels_buf,
                    !is_q8,
                    qk_blocks_per_tok,
                    qk_panel_count,
                    qk_buf,
                    qk_panels_buf,
                );
                for band in &mut bands {
                    if !run_band_quant(
                        kind,
                        bias,
                        in_dim,
                        seq_len,
                        caps,
                        q8_buf,
                        q8_panels_buf,
                        q8_panel_count,
                        qk_buf,
                        qk_panels_buf,
                        qk_panel_count,
                        band,
                    ) {
                        all_finite = false;
                    }
                }
            },
        );
        all_finite
    }
}

use quant_dispatch::{
    dispatch_batch_quant_kernels, dispatch_packed_quant_kernels, dispatch_repacked_q4_k,
    dispatch_repacked_q6_k, dispatch_repacked_q8_0_8,
};

const TALKER_DECODE_AUTO_CAP: usize = 8;
const CODE_PREDICTOR_SMALL_AUTO_CAP: usize = 6;
const CODE_PREDICTOR_SMALL_ROW_LIMIT: usize = 2048;
const MIN_DECODE_BYTES_PER_WORKER: usize = 256 * 1024;

#[derive(Clone, Copy, Debug)]
struct DecodeThreadPolicy {
    explicit: bool,
    in_code_predictor: bool,
}

impl DecodeThreadPolicy {
    const fn default_const() -> Self {
        Self {
            explicit: false,
            in_code_predictor: false,
        }
    }
}

std::thread_local! {
    static DECODE_THREAD_POLICY: std::cell::Cell<DecodeThreadPolicy> =
        const { std::cell::Cell::new(DecodeThreadPolicy::default_const()) };
}

struct ThreadPolicyGuard(DecodeThreadPolicy);

impl Drop for ThreadPolicyGuard {
    fn drop(&mut self) {
        DECODE_THREAD_POLICY.with(|cell| cell.set(self.0));
    }
}

pub(crate) fn with_explicit_threads<R>(explicit: bool, body: impl FnOnce() -> R) -> R {
    let prev = DECODE_THREAD_POLICY.with(|cell| {
        let old = cell.get();
        cell.set(DecodeThreadPolicy {
            explicit,
            in_code_predictor: old.in_code_predictor,
        });
        old
    });
    let _guard = ThreadPolicyGuard(prev);
    body()
}

fn with_code_predictor_scope<R>(body: impl FnOnce() -> R) -> R {
    let prev = DECODE_THREAD_POLICY.with(|cell| {
        let old = cell.get();
        cell.set(DecodeThreadPolicy {
            explicit: old.explicit,
            in_code_predictor: true,
        });
        old
    });
    let _guard = ThreadPolicyGuard(prev);
    body()
}

fn projection_weight_bytes(weight: &WeightQuantization) -> usize {
    match weight {
        WeightQuantization::F32(w) => w.len().saturating_mul(size_of::<f32>()),
        WeightQuantization::Packed { bytes, .. }
        | WeightQuantization::RepackedQ4K8 { bytes }
        | WeightQuantization::RepackedQ6K8 { bytes }
        | WeightQuantization::RepackedQ8_0_8 { bytes } => bytes.len(),
        WeightQuantization::MappedPacked { bytes, .. } => bytes.as_slice().len(),
        WeightQuantization::Q8_0 { blocks } => blocks.len().saturating_mul(size_of::<Q8Block>()),
        WeightQuantization::PQ2_0 {
            packed_trits,
            scales,
            ..
        } => packed_trits
            .len()
            .saturating_add(scales.len().saturating_mul(size_of::<f32>())),
        WeightQuantization::PTQ1_0 {
            nz_mask,
            sign_mask,
            scales,
            ..
        } => nz_mask
            .len()
            .saturating_add(sign_mask.len())
            .saturating_add(scales.len().saturating_mul(size_of::<f32>())),
    }
}

fn compute_decode_worker_budget(
    policy: DecodeThreadPolicy,
    threads: usize,
    total_out: usize,
    max_target_out: usize,
    total_weight_bytes: usize,
) -> usize {
    if policy.explicit {
        return threads.clamp(1, 18).min(total_out.max(1));
    }
    let cluster_cap =
        if policy.in_code_predictor && max_target_out <= CODE_PREDICTOR_SMALL_ROW_LIMIT {
            CODE_PREDICTOR_SMALL_AUTO_CAP
        } else {
            TALKER_DECODE_AUTO_CAP
        };
    let byte_cap = (total_weight_bytes / MIN_DECODE_BYTES_PER_WORKER).max(1);
    threads
        .clamp(1, cluster_cap)
        .min(total_out.max(1))
        .min(byte_cap)
}

fn decode_worker_budget(threads: usize, out_dim: usize, weight_bytes: usize) -> usize {
    let policy = DECODE_THREAD_POLICY.with(std::cell::Cell::get);
    compute_decode_worker_budget(policy, threads, out_dim, out_dim, weight_bytes)
}

fn batch_worker_budget(threads: usize, max_target_out: usize) -> usize {
    let policy = DECODE_THREAD_POLICY.with(std::cell::Cell::get);
    if policy.explicit || !policy.in_code_predictor {
        return threads.clamp(1, 18);
    }
    let cap = if max_target_out <= CODE_PREDICTOR_SMALL_ROW_LIMIT {
        CODE_PREDICTOR_SMALL_AUTO_CAP
    } else {
        TALKER_DECODE_AUTO_CAP
    };
    threads.clamp(1, cap)
}

fn step_attention_worker_budget(threads: usize) -> usize {
    let policy = DECODE_THREAD_POLICY.with(std::cell::Cell::get);
    if policy.explicit {
        threads.clamp(1, 18)
    } else {
        threads.clamp(1, TALKER_DECODE_AUTO_CAP)
    }
}

fn run_row_chunks_aligned<F>(out: &mut [f32], worker_count: usize, alignment: usize, compute: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    row_workers::run_aligned(out, worker_count, alignment, &compute);
}

fn forward_group_into(
    targets: &mut [(
        &LinearProjection,
        Option<&LoraProjectionPatch>,
        &mut Vec<f32>,
    )],
    input: &[f32],
    threads: usize,
) -> io::Result<()> {
    if !(1..=256).contains(&threads) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid CPU worker count.",
        ));
    }
    let mut total_out = 0_usize;
    let mut max_target_out = 0_usize;
    let mut total_bytes = 0_usize;
    for (proj, lora, out) in targets.iter_mut() {
        let _layout = projection_layout::validate(proj.in_dim, proj.out_dim, &proj.weight)?;
        if input.len() != proj.in_dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Projection input dimension mismatch.",
            ));
        }
        if let Some(bias) = &proj.bias
            && bias.len() != proj.out_dim
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Projection bias length mismatch.",
            ));
        }
        if let Some(patch) = *lora {
            patch.validate_shape(proj.in_dim, proj.out_dim)?;
        }
        out.resize(proj.out_dim, 0.0);
        total_out = total_out.saturating_add(proj.out_dim);
        max_target_out = max_target_out.max(proj.out_dim);
        total_bytes = total_bytes.saturating_add(projection_weight_bytes(&proj.weight));
    }

    let policy = DECODE_THREAD_POLICY.with(std::cell::Cell::get);
    let workers =
        compute_decode_worker_budget(policy, threads, total_out, max_target_out, total_bytes);
    if workers > 1 && total_out >= 8 && targets.len() <= 4 {
        let caps = bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect();
        if caps.dotprod {
            #[derive(Clone, Copy)]
            struct Segment<'a> {
                start: usize,
                len: usize,
                in_dim: usize,
                kind: quant_dispatch::GroupKind<'a>,
                bias: Option<&'a [f32]>,
            }
            let mut segments: [Option<Segment<'_>>; 4] = [None; 4];
            let mut seg_count = 0_usize;
            let mut need_q8 = false;
            let mut need_qk = false;
            let mut cursor = 0_usize;
            let mut all_packed = true;
            for (proj, _, _) in targets.iter() {
                let Some(kind) = quant_dispatch::classify_group_proj(proj) else {
                    all_packed = false;
                    break;
                };
                match kind {
                    quant_dispatch::GroupKind::Packed { ggml_type: 8, .. }
                    | quant_dispatch::GroupKind::RepackedQ8_0_8(_) => need_q8 = true,
                    _ => need_qk = true,
                }
                segments[seg_count] = Some(Segment {
                    start: cursor,
                    len: proj.out_dim,
                    in_dim: proj.in_dim,
                    kind,
                    bias: proj.bias.as_deref(),
                });
                seg_count += 1;
                cursor += proj.out_dim;
            }
            if all_packed && seg_count == targets.len() {
                let alignment = if segments[..seg_count]
                    .iter()
                    .flatten()
                    .all(|s| s.len.is_multiple_of(16))
                {
                    16
                } else if segments[..seg_count]
                    .iter()
                    .flatten()
                    .all(|s| s.len.is_multiple_of(8))
                {
                    8
                } else if segments[..seg_count]
                    .iter()
                    .flatten()
                    .all(|s| s.len.is_multiple_of(4))
                {
                    4
                } else {
                    1
                };
                let group_workers = workers;
                quant_dispatch::with_group_workspace(
                    total_out,
                    need_q8,
                    need_qk,
                    input,
                    |combined, q8_slice, qk_slice| -> io::Result<()> {
                        run_row_chunks_aligned(
                            combined,
                            group_workers,
                            alignment,
                            |global_row, dst| {
                                let chunk_end = global_row + dst.len();
                                for seg in segments[..seg_count].iter().flatten() {
                                    let seg_end = seg.start + seg.len;
                                    let ov_start = global_row.max(seg.start);
                                    let ov_end = chunk_end.min(seg_end);
                                    if ov_start >= ov_end {
                                        continue;
                                    }
                                    let dst_slice =
                                        &mut dst[ov_start - global_row..ov_end - global_row];
                                    let local_row = ov_start - seg.start;
                                    let bias_slice = seg
                                        .bias
                                        .map(|b| &b[local_row..local_row + dst_slice.len()]);
                                    match seg.kind {
                                        quant_dispatch::GroupKind::Packed { ggml_type, bytes } => {
                                            quant_dispatch::add_packed_rows(
                                                ggml_type, bytes, seg.in_dim, caps, q8_slice,
                                                qk_slice, bias_slice, local_row, dst_slice,
                                            );
                                        }
                                        quant_dispatch::GroupKind::RepackedQ4K8(bytes) => {
                                            quant_dispatch::add_repacked_rows(
                                                bytes, seg.in_dim, caps, qk_slice, bias_slice,
                                                local_row, dst_slice,
                                            );
                                        }
                                        quant_dispatch::GroupKind::RepackedQ6K8(bytes) => {
                                            quant_dispatch::add_repacked_q6_k_rows(
                                                bytes, seg.in_dim, caps, qk_slice, bias_slice,
                                                local_row, dst_slice,
                                            );
                                        }
                                        quant_dispatch::GroupKind::RepackedQ8_0_8(bytes) => {
                                            quant_dispatch::add_repacked_q8_0_8_rows(
                                                bytes, seg.in_dim, caps, q8_slice, bias_slice,
                                                local_row, dst_slice,
                                            );
                                        }
                                    }
                                }
                            },
                        );
                        let mut offset = 0_usize;
                        for (proj, lora, out) in targets.iter_mut() {
                            let len = proj.out_dim;
                            out.copy_from_slice(&combined[offset..offset + len]);
                            if let Some(patch) = *lora {
                                patch.apply(input, out)?;
                            }
                            offset += len;
                        }
                        Ok(())
                    },
                )?;
                return Ok(());
            }
        }
    }

    for (proj, lora, out) in targets.iter_mut() {
        proj.forward_vec_into(input, None, *lora, threads, out)?;
    }
    Ok(())
}

fn run_row_chunks<F>(out: &mut [f32], worker_count: usize, compute_slice: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    row_workers::run(out, worker_count, &compute_slice);
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn rms_norm_scale_simd<S: Simd>(
    simd: S,
    input: &[f32],
    weight: &[f32],
    scale: f32,
    out: &mut [f32],
) {
    let scale_v = f32x4::splat(simd, scale);
    let (in_chunks, in_tail) = input.as_chunks::<4>();
    let (w_chunks, w_tail) = weight.as_chunks::<4>();
    let (out_chunks, out_tail) = out.as_chunks_mut::<4>();
    for ((x_c, w_c), dst_c) in in_chunks
        .iter()
        .zip(w_chunks.iter())
        .zip(out_chunks.iter_mut())
    {
        let xv = f32x4::from_slice(simd, x_c);
        let wv = f32x4::from_slice(simd, w_c);
        ((xv * scale_v) * wv).store_slice(dst_c);
    }
    for ((&x, &w), dst) in in_tail.iter().zip(w_tail.iter()).zip(out_tail.iter_mut()) {
        *dst = (x * scale) * w;
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn rms_norm_in_place_simd<S: Simd>(simd: S, data: &mut [f32], weight: &[f32], scale: f32) {
    let scale_v = f32x4::splat(simd, scale);
    let (d_chunks, d_tail) = data.as_chunks_mut::<4>();
    let (w_chunks, w_tail) = weight.as_chunks::<4>();
    for (d_c, w_c) in d_chunks.iter_mut().zip(w_chunks.iter()) {
        let xv = f32x4::from_slice(simd, d_c);
        let wv = f32x4::from_slice(simd, w_c);
        ((xv * scale_v) * wv).store_slice(d_c);
    }
    for (x, &w) in d_tail.iter_mut().zip(w_tail.iter()) {
        *x = (*x * scale) * w;
    }
}

/// RMS normalization (`x * weight / sqrt(mean(x^2) + eps)`).
pub fn rms_norm(input: &[f32], weight: &[f32], eps: f32) -> io::Result<Vec<f32>> {
    let mut out = Vec::new();
    rms_norm_into(input, weight, eps, &mut out)?;
    Ok(out)
}

fn rms_norm_to_slice_with_level(
    level: Level,
    input: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut [f32],
) -> io::Result<()> {
    let inv_n = 1.0_f32 / usize_to_f32(input.len());
    let mean_sq = input.iter().map(|&v| v * v).sum::<f32>() * inv_n;
    let scale = 1.0_f32 / (mean_sq + eps).sqrt();
    if !mean_sq.is_finite() || !scale.is_finite() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "RMSNorm overflow or non-finite state.",
        ));
    }
    dispatch!(level, simd => rms_norm_scale_simd(simd, input, weight, scale, out));
    Ok(())
}

pub(crate) fn rms_norm_into(
    input: &[f32],
    weight: &[f32],
    eps: f32,
    out: &mut Vec<f32>,
) -> io::Result<()> {
    if input.is_empty() || input.len() != weight.len() || !eps.is_finite() || eps <= 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "RMSNorm dimension or epsilon mismatch.",
        ));
    }
    decoder_workspace::resize(out, input.len())?;
    rms_norm_to_slice_with_level(Level::new(), input, weight, eps, out)
}

fn rms_norm_batch_into(
    inputs: &[f32],
    seq_len: usize,
    weight: &[f32],
    eps: f32,
    workers: usize,
    out: &mut Vec<f32>,
) -> io::Result<()> {
    let hidden = weight.len();
    if hidden == 0 || inputs.len() != seq_len * hidden || !eps.is_finite() || eps <= 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "RMSNorm batch dimension or epsilon mismatch.",
        ));
    }
    if seq_len == 0 {
        out.clear();
        return Ok(());
    }
    decoder_workspace::resize(out, inputs.len())?;
    let level = Level::new();
    if seq_len > 1 && workers > 1 && seq_len.saturating_mul(hidden) >= 16_384 {
        let failed = AtomicBool::new(false);
        row_workers::run_aligned(out, workers, hidden, &|elem_off, dst_chunk| {
            for (row_in, row_out) in inputs[elem_off..elem_off + dst_chunk.len()]
                .chunks_exact(hidden)
                .zip(dst_chunk.chunks_exact_mut(hidden))
            {
                if rms_norm_to_slice_with_level(level, row_in, weight, eps, row_out).is_err() {
                    failed.store(true, Ordering::Release);
                    return;
                }
            }
        });
        if failed.load(Ordering::Acquire) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "RMSNorm overflow or non-finite state.",
            ));
        }
    } else {
        for (row_in, row_out) in inputs
            .chunks_exact(hidden)
            .zip(out.chunks_exact_mut(hidden))
        {
            rms_norm_to_slice_with_level(level, row_in, weight, eps, row_out)?;
        }
    }
    Ok(())
}

/// In-place RMS normalization (`data[i] = (data[i] * scale) * weight[i]`), avoiding per-head heap allocations.
pub fn rms_norm_in_place(data: &mut [f32], weight: &[f32], eps: f32) -> io::Result<()> {
    if data.is_empty() || data.len() != weight.len() || !eps.is_finite() || eps <= 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "RMSNorm dimension or epsilon mismatch.",
        ));
    }
    let inv_n = 1.0_f32 / usize_to_f32(data.len());
    let mean_sq = data.iter().map(|&v| v * v).sum::<f32>() * inv_n;
    let scale = 1.0_f32 / (mean_sq + eps).sqrt();
    if !mean_sq.is_finite() || !scale.is_finite() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "RMSNorm overflow or non-finite state.",
        ));
    }
    let level = Level::new();
    dispatch!(level, simd => rms_norm_in_place_simd(simd, data, weight, scale));
    Ok(())
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn rope_head_simd<S: Simd>(simd: S, lo: &mut [f32], hi: &mut [f32], cos: &[f32], sin: &[f32]) {
    let (lo_chunks, lo_tail) = lo.as_chunks_mut::<4>();
    let (hi_chunks, hi_tail) = hi.as_chunks_mut::<4>();
    let (cos_chunks, cos_tail) = cos.as_chunks::<4>();
    let (sin_chunks, sin_tail) = sin.as_chunks::<4>();
    for (((lo_c, hi_c), cos_c), sin_c) in lo_chunks
        .iter_mut()
        .zip(hi_chunks.iter_mut())
        .zip(cos_chunks.iter())
        .zip(sin_chunks.iter())
    {
        let x0 = f32x4::from_slice(simd, lo_c);
        let x1 = f32x4::from_slice(simd, hi_c);
        let cv = f32x4::from_slice(simd, cos_c);
        let sv = f32x4::from_slice(simd, sin_c);
        x0.mul_add(cv, -(x1 * sv)).store_slice(lo_c);
        x0.mul_add(sv, x1 * cv).store_slice(hi_c);
    }
    for (((x0_ref, x1_ref), &cos_v), &sin_v) in lo_tail
        .iter_mut()
        .zip(hi_tail.iter_mut())
        .zip(cos_tail.iter())
        .zip(sin_tail.iter())
    {
        let x0 = *x0_ref;
        let x1 = *x1_ref;
        *x0_ref = x0.mul_add(cos_v, -x1 * sin_v);
        *x1_ref = x0.mul_add(sin_v, x1 * cos_v);
    }
}

struct RopeDivisors {
    head_dim: usize,
    theta_bits: u32,
    values: Vec<f32>,
}

#[derive(Default)]
struct RopeDivisorCache {
    slots: [Option<RopeDivisors>; 4],
    next_slot: usize,
}

#[derive(Default)]
struct RopeCache {
    divisors: RopeDivisorCache,
    step_key: Option<(usize, u32, usize)>,
    step_cos: Vec<f32>,
    step_sin: Vec<f32>,
    batch_key: Option<(usize, u32, usize, usize)>,
    batch_cos: Vec<f32>,
    batch_sin: Vec<f32>,
}

impl RopeDivisorCache {
    fn get_or_build(&mut self, head_dim: usize, theta: f32) -> &[f32] {
        let half = head_dim / 2;
        let theta_bits = theta.to_bits();
        let build = || {
            let hd_f = usize_to_f32(head_dim);
            RopeDivisors {
                head_dim,
                theta_bits,
                values: (0..half)
                    .map(|i| theta.powf(usize_to_f32(2 * i) / hd_f))
                    .collect(),
            }
        };
        // Slots are filled in order and never cleared, so the first vacancy
        // ends the search. Polonius lets this loop lend a slot on either return
        // and leaves the array available for replacement after a full miss.
        for slot in &mut self.slots {
            match slot {
                Some(cached)
                    if cached.head_dim == head_dim
                        && cached.theta_bits == theta_bits
                        && cached.values.len() == half =>
                {
                    return &cached.values;
                }
                Some(_) => {}
                None => return &slot.insert(build()).values,
            }
        }
        let slot_idx = self.next_slot;
        self.next_slot = (slot_idx + 1) % self.slots.len();
        &self.slots[slot_idx].insert(build()).values
    }
}

impl RopeCache {
    fn ensure_step(&mut self, head_dim: usize, pos: usize, theta: f32) -> (&[f32], &[f32]) {
        let half = head_dim / 2;
        let key = (head_dim, theta.to_bits(), pos);
        if self.step_key == Some(key) && self.step_cos.len() >= half && self.step_sin.len() >= half
        {
            return (&self.step_cos[..half], &self.step_sin[..half]);
        }
        let divisors = self.divisors.get_or_build(head_dim, theta);
        let pos_f = usize_to_f32(pos);
        self.step_cos.resize(half, 0.0);
        self.step_sin.resize(half, 0.0);
        for ((dst_cos, dst_sin), &div) in self
            .step_cos
            .iter_mut()
            .zip(&mut self.step_sin)
            .zip(divisors)
        {
            let (sin_v, cos_v) = (pos_f / div).sin_cos();
            *dst_cos = cos_v;
            *dst_sin = sin_v;
        }
        self.step_key = Some(key);
        (&self.step_cos[..half], &self.step_sin[..half])
    }

    fn ensure_batch(
        &mut self,
        head_dim: usize,
        initial_seq: usize,
        seq_len: usize,
        theta: f32,
    ) -> (&[f32], &[f32]) {
        let half = head_dim / 2;
        let needed = seq_len * half;
        let key = (head_dim, theta.to_bits(), initial_seq, seq_len);
        if self.batch_key == Some(key)
            && self.batch_cos.len() >= needed
            && self.batch_sin.len() >= needed
        {
            return (&self.batch_cos[..needed], &self.batch_sin[..needed]);
        }
        let divisors = self.divisors.get_or_build(head_dim, theta);
        self.batch_cos.resize(needed, 0.0);
        self.batch_sin.resize(needed, 0.0);
        for t in 0..seq_len {
            let pos_f = usize_to_f32(initial_seq + t);
            let row_cos = &mut self.batch_cos[t * half..(t + 1) * half];
            let row_sin = &mut self.batch_sin[t * half..(t + 1) * half];
            for ((dst_cos, dst_sin), &div) in row_cos.iter_mut().zip(row_sin).zip(divisors) {
                let (sin_v, cos_v) = (pos_f / div).sin_cos();
                *dst_cos = cos_v;
                *dst_sin = sin_v;
            }
        }
        self.batch_key = Some(key);
        (&self.batch_cos[..needed], &self.batch_sin[..needed])
    }
}

thread_local! {
    static ROPE_CACHE: std::cell::RefCell<RopeCache> =
        const { std::cell::RefCell::new(RopeCache {
            divisors: RopeDivisorCache {
                slots: [const { None }; 4],
                next_slot: 0,
            },
            step_key: None,
            step_cos: Vec::new(),
            step_sin: Vec::new(),
            batch_key: None,
            batch_cos: Vec::new(),
            batch_sin: Vec::new(),
        }) };
}

fn compute_rope_tables_uncached(
    head_dim: usize,
    pos: usize,
    theta: f32,
    cos: &mut [f32],
    sin: &mut [f32],
) {
    let half = head_dim / 2;
    let hd_f = usize_to_f32(head_dim);
    let pos_f = usize_to_f32(pos);
    for i in 0..half {
        let exponent = usize_to_f32(2 * i) / hd_f;
        let freq = pos_f / theta.powf(exponent);
        let (sin_v, cos_v) = freq.sin_cos();
        cos[i] = cos_v;
        sin[i] = sin_v;
    }
}

fn with_rope_step_tables<R>(
    head_dim: usize,
    pos: usize,
    theta: f32,
    action: impl FnOnce(&[f32], &[f32]) -> R,
) -> R {
    let half = head_dim / 2;
    if half == 0 {
        return action(&[], &[]);
    }
    ROPE_CACHE.with(|cell| {
        if let Ok(mut cache) = cell.try_borrow_mut() {
            let (cos, sin) = cache.ensure_step(head_dim, pos, theta);
            action(cos, sin)
        } else if half <= 128 {
            let mut cos_stack = [0.0_f32; 128];
            let mut sin_stack = [0.0_f32; 128];
            compute_rope_tables_uncached(
                head_dim,
                pos,
                theta,
                &mut cos_stack[..half],
                &mut sin_stack[..half],
            );
            action(&cos_stack[..half], &sin_stack[..half])
        } else {
            let mut cos_heap = vec![0.0_f32; half];
            let mut sin_heap = vec![0.0_f32; half];
            compute_rope_tables_uncached(head_dim, pos, theta, &mut cos_heap, &mut sin_heap);
            action(&cos_heap, &sin_heap)
        }
    })
}

fn with_rope_batch_tables(
    head_dim: usize,
    initial_seq: usize,
    seq_len: usize,
    theta: f32,
    mut action: impl FnMut(usize, &[f32], &[f32]) -> io::Result<()>,
) -> io::Result<()> {
    const MAX_CACHED_BATCH_ELEMS: usize = 1_048_576;
    let half = head_dim / 2;
    if half == 0 || seq_len == 0 {
        return Ok(());
    }
    let within_cache = seq_len
        .checked_mul(half)
        .is_some_and(|n| n <= MAX_CACHED_BATCH_ELEMS);
    if within_cache {
        let handled = ROPE_CACHE.with(|cell| {
            let Ok(mut cache) = cell.try_borrow_mut() else {
                return None;
            };
            let (cos_all, sin_all) = cache.ensure_batch(head_dim, initial_seq, seq_len, theta);
            Some((0..seq_len).try_for_each(|t| {
                action(
                    t,
                    &cos_all[t * half..(t + 1) * half],
                    &sin_all[t * half..(t + 1) * half],
                )
            }))
        });
        if let Some(res) = handled {
            return res;
        }
    }
    let mut cos_stack = [0.0_f32; 128];
    let mut sin_stack = [0.0_f32; 128];
    let mut cos_heap = Vec::new();
    let mut sin_heap = Vec::new();
    let (cos_buf, sin_buf): (&mut [f32], &mut [f32]) = if half <= cos_stack.len() {
        (&mut cos_stack[..half], &mut sin_stack[..half])
    } else {
        cos_heap.resize(half, 0.0);
        sin_heap.resize(half, 0.0);
        (&mut cos_heap[..half], &mut sin_heap[..half])
    };
    for t in 0..seq_len {
        compute_rope_tables(head_dim, initial_seq + t, theta, cos_buf, sin_buf);
        action(t, cos_buf, sin_buf)?;
    }
    Ok(())
}

fn with_rope_batch_slices(
    head_dim: usize,
    initial_seq: usize,
    seq_len: usize,
    theta: f32,
    action: impl FnOnce(&[f32], &[f32]) -> io::Result<()>,
) -> Option<io::Result<()>> {
    const MAX_CACHED_BATCH_ELEMS: usize = 1_048_576;
    let half = head_dim / 2;
    if half == 0 || seq_len == 0 {
        return Some(Ok(()));
    }
    let within_cache = seq_len
        .checked_mul(half)
        .is_some_and(|n| n <= MAX_CACHED_BATCH_ELEMS);
    if !within_cache {
        return None;
    }
    ROPE_CACHE.with(|cell| {
        let Ok(mut cache) = cell.try_borrow_mut() else {
            return None;
        };
        let (cos_all, sin_all) = cache.ensure_batch(head_dim, initial_seq, seq_len, theta);
        Some(action(cos_all, sin_all))
    })
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn add_slices_into_simd<S: Simd>(simd: S, a: &[f32], b: &[f32], dst: &mut [f32]) {
    let (a_chunks, a_tail) = a.as_chunks::<4>();
    let (b_chunks, b_tail) = b.as_chunks::<4>();
    let (d_chunks, d_tail) = dst.as_chunks_mut::<4>();
    for ((ac, bc), dc) in a_chunks.iter().zip(b_chunks).zip(d_chunks) {
        (f32x4::from_slice(simd, ac) + f32x4::from_slice(simd, bc)).store_slice(dc);
    }
    for ((&av, &bv), dv) in a_tail.iter().zip(b_tail).zip(d_tail) {
        *dv = av + bv;
    }
}

fn normalize_heads_in_place_level(
    level: Level,
    buf: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> io::Result<()> {
    if !eps.is_finite() || eps <= 0.0 || head_dim == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Head RMSNorm dimension or epsilon mismatch.",
        ));
    }
    let inv_n = 1.0_f32 / usize_to_f32(head_dim);
    let mut nonfinite = false;
    dispatch!(level, simd => {
        for head in buf.chunks_exact_mut(head_dim).take(num_heads) {
            let mean_sq = head.iter().map(|&v| v * v).sum::<f32>() * inv_n;
            let scale = 1.0_f32 / (mean_sq + eps).sqrt();
            if !mean_sq.is_finite() || !scale.is_finite() {
                nonfinite = true;
                break;
            }
            rms_norm_in_place_simd(simd, head, weight, scale);
        }
    });
    if nonfinite {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Head RMSNorm overflow or non-finite state.",
        ));
    }
    Ok(())
}

fn apply_rope_neox_with_tables_level(
    level: Level,
    heads: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) {
    let half = head_dim / 2;
    dispatch!(level, simd => {
        for slice in heads.chunks_exact_mut(head_dim).take(num_heads) {
            let (lo, hi) = slice.split_at_mut(half);
            rope_head_simd(simd, lo, hi, cos, sin);
        }
    });
}

#[expect(
    clippy::too_many_arguments,
    reason = "Normalizes and RoPE-rotates batched Q and K tensors using shared precomputed trig tables."
)]
fn normalize_and_rope_qk_batch(
    q_all: &mut [f32],
    k_all: &mut [f32],
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    q_norm_w: &[f32],
    k_norm_w: &[f32],
    initial_seq: usize,
    rope_theta: f32,
    rms_eps: f32,
    workers: usize,
) -> io::Result<()> {
    let query_width = num_q_heads * head_dim;
    let kv_width = num_kv_heads * head_dim;
    let half = head_dim / 2;
    let level = Level::new();
    if workers > 1
        && seq_len >= 2
        && seq_len.saturating_mul(query_width) >= 16_384
        && head_dim > 0
        && head_dim.is_multiple_of(2)
        && q_norm_w.len() == head_dim
        && k_norm_w.len() == head_dim
        && q_all.len() == seq_len * query_width
        && k_all.len() == seq_len * kv_width
        && let Some(res) = with_rope_batch_slices(
            head_dim,
            initial_seq,
            seq_len,
            rope_theta,
            |cos_all, sin_all| {
                let mut pairs: Vec<(&mut [f32], &mut [f32])> = Vec::with_capacity(seq_len);
                pairs.extend(
                    q_all
                        .chunks_exact_mut(query_width)
                        .zip(k_all.chunks_exact_mut(kv_width)),
                );
                let norm_failed = AtomicBool::new(false);
                row_workers::run_slice_aligned(&mut pairs, workers, 1, &|t_start, pair_chunk| {
                    for (local_t, (q_tok, k_tok)) in pair_chunk.iter_mut().enumerate() {
                        let t = t_start + local_t;
                        let cos = &cos_all[t * half..(t + 1) * half];
                        let sin = &sin_all[t * half..(t + 1) * half];
                        if normalize_heads_in_place_level(
                            level,
                            q_tok,
                            num_q_heads,
                            head_dim,
                            q_norm_w,
                            rms_eps,
                        )
                        .is_err()
                            || normalize_heads_in_place_level(
                                level,
                                k_tok,
                                num_kv_heads,
                                head_dim,
                                k_norm_w,
                                rms_eps,
                            )
                            .is_err()
                        {
                            norm_failed.store(true, Ordering::Release);
                            return;
                        }
                        apply_rope_neox_with_tables_level(
                            level,
                            q_tok,
                            num_q_heads,
                            head_dim,
                            cos,
                            sin,
                        );
                        apply_rope_neox_with_tables_level(
                            level,
                            k_tok,
                            num_kv_heads,
                            head_dim,
                            cos,
                            sin,
                        );
                    }
                });
                if norm_failed.load(Ordering::Acquire) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Head RMSNorm overflow or non-finite state.",
                    ));
                }
                Ok(())
            },
        )
    {
        return res;
    }

    with_rope_batch_tables(
        head_dim,
        initial_seq,
        seq_len,
        rope_theta,
        |t, cos_buf, sin_buf| {
            let q_tok = &mut q_all[t * query_width..(t + 1) * query_width];
            normalize_heads_in_place(q_tok, num_q_heads, head_dim, q_norm_w, rms_eps)?;
            let k_tok = &mut k_all[t * kv_width..(t + 1) * kv_width];
            normalize_heads_in_place(k_tok, num_kv_heads, head_dim, k_norm_w, rms_eps)?;
            apply_rope_neox_with_tables(q_tok, num_q_heads, head_dim, cos_buf, sin_buf)?;
            apply_rope_neox_with_tables(k_tok, num_kv_heads, head_dim, cos_buf, sin_buf)?;
            Ok(())
        },
    )
}

fn prefetch_rope_step(head_dim: usize, pos: usize, theta: f32) {
    with_rope_step_tables(head_dim, pos, theta, |_, _| {});
}

fn compute_rope_tables(head_dim: usize, pos: usize, theta: f32, cos: &mut [f32], sin: &mut [f32]) {
    let half = head_dim / 2;
    with_rope_step_tables(head_dim, pos, theta, |cached_cos, cached_sin| {
        cos[..half].copy_from_slice(cached_cos);
        sin[..half].copy_from_slice(cached_sin);
    });
}

pub(crate) fn apply_rope_neox_with_tables(
    heads: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
) -> io::Result<()> {
    let half = head_dim / 2;
    if head_dim == 0
        || !head_dim.is_multiple_of(2)
        || cos.len() != half
        || sin.len() != half
        || heads.len() != num_heads * head_dim
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid RoPE head dimensions.",
        ));
    }
    let level = Level::new();
    dispatch!(level, simd => {
        for h in 0..num_heads {
            let slice = &mut heads[h * head_dim..(h + 1) * head_dim];
            let (lo, hi) = slice.split_at_mut(half);
            rope_head_simd(simd, lo, hi, cos, sin);
        }
    });
    Ok(())
}

/// Apply 1D NEOX-style half-split `RoPE` (or collapsed 3D `MRoPE` when all 3 axes share `pos`)
/// in place over `[num_heads, head_dim]`, precomputing `(sin, cos)` once across all heads.
pub fn apply_rope_neox_in_place(
    heads: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
) -> io::Result<()> {
    if head_dim == 0 || !head_dim.is_multiple_of(2) || heads.len() != num_heads * head_dim {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Invalid RoPE head dimensions.",
        ));
    }
    with_rope_step_tables(head_dim, pos, theta, |cos_table, sin_table| {
        apply_rope_neox_with_tables(heads, num_heads, head_dim, cos_table, sin_table)
    })
}

fn normalize_heads_in_place(
    buf: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> io::Result<()> {
    for h in 0..num_heads {
        rms_norm_in_place(&mut buf[h * head_dim..(h + 1) * head_dim], weight, eps)?;
    }
    Ok(())
}

#[inline(always)]
fn swiglu_slice_simd<S: Simd>(simd: S, gate: &mut [f32], up: &[f32]) {
    let zero = f32x4::splat(simd, 0.0_f32);
    let one = f32x4::splat(simd, 1.0_f32);
    let n = gate.len().min(up.len());
    let (g_chunks, g_tail) = gate[..n].as_chunks_mut::<4>();
    let (u_chunks, u_tail) = up[..n].as_chunks::<4>();
    for (gc, uc) in g_chunks.iter_mut().zip(u_chunks) {
        let gv = f32x4::from_slice(simd, gc);
        let uv = f32x4::from_slice(simd, uc);
        // Evaluate exp(-|g|) <= 0 so exp_f32x4 never overflows its k <= 127 exponent range.
        let e = exp_f32x4(simd, -gv.abs());
        let num = gv.simd_lt(zero).select(gv * e, gv);
        let silu = num / (one + e);
        (silu * uv).store_slice(gc);
    }
    for (g, &u) in g_tail.iter_mut().zip(u_tail) {
        let silu = *g / (1.0_f32 + (-*g).exp());
        *g = silu * u;
    }
}

pub(crate) fn swiglu_in_place(gate: &mut [f32], up: &[f32]) {
    let level = Level::new();
    dispatch!(level, simd => swiglu_slice_simd(simd, gate, up));
}

pub(crate) fn swiglu_in_place_parallel(gate: &mut [f32], up: &[f32], workers: usize) {
    const PARALLEL_SWIGLU_THRESHOLD: usize = 4096;
    let n = gate.len().min(up.len());
    if workers > 1 && n >= PARALLEL_SWIGLU_THRESHOLD {
        let level = Level::new();
        row_workers::run_aligned(&mut gate[..n], workers, 4, &|offset, g_chunk| {
            let u_chunk = &up[offset..offset + g_chunk.len()];
            dispatch!(level, simd => swiglu_slice_simd(simd, g_chunk, u_chunk));
        });
    } else {
        swiglu_in_place(&mut gate[..n], &up[..n]);
    }
}

/// One decoder layer shared by `Talker` (28 layers) and `CodePredictor` (5 layers).
#[derive(Clone, Debug)]
pub struct QwenDecoderLayer {
    /// Pre-attention `RMSNorm` scale `[hidden_size]`.
    pub attn_norm_w: Vec<f32>,
    /// Query projection `[num_q_heads * head_dim, hidden_size]`.
    pub q_proj: LinearProjection,
    /// Key projection `[num_kv_heads * head_dim, hidden_size]`.
    pub k_proj: LinearProjection,
    /// Value projection `[num_kv_heads * head_dim, hidden_size]`.
    pub v_proj: LinearProjection,
    /// Output projection `[hidden_size, num_q_heads * head_dim]`.
    pub o_proj: LinearProjection,
    /// Per-head query `RMSNorm` `[head_dim]`.
    pub q_norm_w: Vec<f32>,
    /// Per-head key `RMSNorm` `[head_dim]`.
    pub k_norm_w: Vec<f32>,
    /// Post-attention `RMSNorm` scale `[hidden_size]`.
    pub ffn_norm_w: Vec<f32>,
    /// `SwiGLU` gate projection `[intermediate_size, hidden_size]`.
    pub gate_proj: LinearProjection,
    /// `SwiGLU` up projection `[intermediate_size, hidden_size]`.
    pub up_proj: LinearProjection,
    /// `SwiGLU` down projection `[hidden_size, intermediate_size]`.
    pub down_proj: LinearProjection,
}

/// Per-layer KV cache storing past key/value vectors (`[seq_len, num_kv_heads * head_dim]`).
#[derive(Clone, Debug, Default)]
pub struct LayerKvCache {
    /// Cached `F16` keys (`[seq_len * num_kv_heads * head_dim]`).
    pub k: Vec<u16>,
    /// Cached `F16` values (`[seq_len * num_kv_heads * head_dim]`).
    pub v: Vec<u16>,
    /// Number of cached token positions.
    pub seq_len: usize,
}

/// Widen `IEEE binary16` `u16` elements into `f32` (`dst.len() == src.len()`), using ARM64 `FCVTL`
/// on Windows when available.
pub(crate) fn widen_f16_slice(src: &[u16], dst: &mut [f32]) {
    bonsai_neon_dot::widen_f16_slice(src, dst);
}

/// Narrow `f32` values into `IEEE binary16` `u16` bits (`dst.len() == src.len()`), returning
/// `false` if any input is non-finite or overflows binary16 range (`|x| >= 65520`).
pub(crate) fn narrow_f32_slice(src: &[f32], dst: &mut [u16]) -> bool {
    bonsai_neon_dot::narrow_f32_slice_checked(src, dst)
}

impl QwenDecoderLayer {
    /// Repack eligible `Q4_K` layer projections into the aligned ARM64 kernel layout.
    #[cfg(test)]
    pub(crate) fn repack_q4_k_if_aligned(&mut self) {
        for proj in [
            &mut self.q_proj,
            &mut self.k_proj,
            &mut self.v_proj,
            &mut self.o_proj,
            &mut self.gate_proj,
            &mut self.up_proj,
            &mut self.down_proj,
        ] {
            proj.repack_q4_k_if_aligned();
        }
    }

    /// Run a single-token step (`pos = kv.seq_len`), appending K/V into `kv` and applying optional `LoRA` patches.
    #[expect(
        clippy::too_many_arguments,
        reason = "Passes explicit GQA geometry, RoPE/RMSNorm scalars, KV cache, and optional LoRA adapter."
    )]
    pub fn forward_step(
        &self,
        input: &[f32],
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rms_eps: f32,
        kv: &mut LayerKvCache,
        adapter: Option<&TalkerLoraAdapter>,
    ) -> io::Result<Vec<f32>> {
        self.forward_step_parallel(
            input,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            rms_eps,
            kv,
            adapter,
            1,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Validates the fixed GQA layer geometry before single-step or batched execution."
    )]
    fn validate_geometry(
        &self,
        hidden: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rms_eps: f32,
        kv: &LayerKvCache,
        workers: usize,
    ) -> io::Result<(usize, usize)> {
        if !(1..=256).contains(&workers) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CPU worker count.",
            ));
        }
        let invalid_geometry = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid speech decoder geometry or state.",
            )
        };
        let query_width = num_q_heads
            .checked_mul(head_dim)
            .ok_or_else(invalid_geometry)?;
        let kv_width = num_kv_heads
            .checked_mul(head_dim)
            .ok_or_else(invalid_geometry)?;
        if hidden == 0
            || num_q_heads == 0
            || num_kv_heads == 0
            || !num_q_heads.is_multiple_of(num_kv_heads)
            || head_dim == 0
            || !head_dim.is_multiple_of(2)
            || !rope_theta.is_finite()
            || rope_theta <= 0.0
            || !rms_eps.is_finite()
            || rms_eps <= 0.0
            || self.attn_norm_w.len() != hidden
            || self.ffn_norm_w.len() != hidden
            || self.q_norm_w.len() != head_dim
            || self.k_norm_w.len() != head_dim
            || self.q_proj.in_dim != hidden
            || self.q_proj.out_dim != query_width
            || self.k_proj.in_dim != hidden
            || self.k_proj.out_dim != kv_width
            || self.v_proj.in_dim != hidden
            || self.v_proj.out_dim != kv_width
            || self.o_proj.in_dim != query_width
            || self.o_proj.out_dim != hidden
            || self.gate_proj.in_dim != hidden
            || self.up_proj.in_dim != hidden
            || self.gate_proj.out_dim == 0
            || self.gate_proj.out_dim != self.up_proj.out_dim
            || self.down_proj.in_dim != self.gate_proj.out_dim
            || self.down_proj.out_dim != hidden
            || kv.seq_len.checked_mul(kv_width) != Some(kv.k.len())
            || kv.k.len() != kv.v.len()
        {
            return Err(invalid_geometry());
        }
        Ok((query_width, kv_width))
    }

    /// Run one decoder step with an explicit bounded CPU worker count.
    /// Failed steps, including unwinding, preserve the prior KV contents and position.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep GQA geometry, cache ownership and compute budget explicit."
    )]
    pub fn forward_step_parallel(
        &self,
        input: &[f32],
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rms_eps: f32,
        kv: &mut LayerKvCache,
        adapter: Option<&TalkerLoraAdapter>,
        workers: usize,
    ) -> io::Result<Vec<f32>> {
        self.forward_step_reusing(
            input,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            rms_eps,
            kv,
            adapter,
            workers,
            &mut decoder_workspace::DecoderWorkspace::default(),
        )
    }

    /// Evaluate with utterance-owned temporaries and the same transactional KV append.
    #[expect(
        clippy::too_many_arguments,
        reason = "Keep GQA geometry, transactional cache and request-owned temporary storage explicit."
    )]
    pub(crate) fn forward_step_reusing(
        &self,
        input: &[f32],
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rms_eps: f32,
        kv: &mut LayerKvCache,
        adapter: Option<&TalkerLoraAdapter>,
        workers: usize,
        workspace: &mut decoder_workspace::DecoderWorkspace,
    ) -> io::Result<Vec<f32>> {
        let mut output = vec![0.0_f32; input.len()];
        self.forward_step_into(
            input,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            rms_eps,
            kv,
            adapter,
            workers,
            workspace,
            &mut output,
        )?;
        Ok(output)
    }

    /// Evaluate into a caller-owned output slice with zero per-layer heap allocations.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Keep GQA geometry, transactional cache and request-owned temporary storage explicit."
    )]
    pub(crate) fn forward_step_into(
        &self,
        input: &[f32],
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rms_eps: f32,
        kv: &mut LayerKvCache,
        adapter: Option<&TalkerLoraAdapter>,
        workers: usize,
        workspace: &mut decoder_workspace::DecoderWorkspace,
        output: &mut [f32],
    ) -> io::Result<()> {
        if input.len() != output.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid speech decoder geometry or state.",
            ));
        }
        let (query_width, _kv_width) = self.validate_geometry(
            input.len(),
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            rms_eps,
            kv,
            workers,
        )?;
        let decoder_workspace::DecoderWorkspace {
            norm: h_norm,
            q,
            k,
            v,
            attention: attn_out,
            scores,
            projected,
            gate,
            up,
            residual: x_res,
        } = workspace;
        rms_norm_into(input, &self.attn_norm_w, rms_eps, h_norm)?;
        let patch = |proj: &LinearProjection| adapter.and_then(|a| a.patches.get(&proj.name));

        let q_sig = self.q_proj.hadamard_signature();
        let k_sig = self.k_proj.hadamard_signature();
        let v_sig = self.v_proj.hadamard_signature();
        let shared_qkv_folded = if let Some((signs, block)) = q_sig
            && (k_sig == q_sig || v_sig == q_sig)
        {
            Some((
                signs,
                block,
                apply_hadamard_sign_fold(h_norm, signs, block)?,
            ))
        } else {
            None
        };
        let qkv_fold_for = |sig: Option<(&[i8], usize)>| -> Option<&[f32]> {
            shared_qkv_folded.as_ref().and_then(|(s, b, buf)| {
                if sig == Some((*s, *b)) {
                    Some(buf.as_slice())
                } else {
                    None
                }
            })
        };

        if shared_qkv_folded.is_none()
            && !matches!(
                self.q_proj.weight,
                WeightQuantization::PQ2_0 { .. } | WeightQuantization::PTQ1_0 { .. }
            )
            && !matches!(
                self.k_proj.weight,
                WeightQuantization::PQ2_0 { .. } | WeightQuantization::PTQ1_0 { .. }
            )
            && !matches!(
                self.v_proj.weight,
                WeightQuantization::PQ2_0 { .. } | WeightQuantization::PTQ1_0 { .. }
            )
        {
            LinearProjection::forward_triple_into(
                &self.q_proj,
                &self.k_proj,
                &self.v_proj,
                h_norm,
                patch(&self.q_proj),
                patch(&self.k_proj),
                patch(&self.v_proj),
                workers,
                q,
                k,
                v,
            )?;
        } else {
            self.q_proj.forward_vec_into(
                h_norm,
                qkv_fold_for(q_sig),
                patch(&self.q_proj),
                workers,
                q,
            )?;
            self.k_proj.forward_vec_into(
                h_norm,
                qkv_fold_for(k_sig),
                patch(&self.k_proj),
                workers,
                k,
            )?;
            self.v_proj.forward_vec_into(
                h_norm,
                qkv_fold_for(v_sig),
                patch(&self.v_proj),
                workers,
                v,
            )?;
        }

        let level = Level::new();
        normalize_heads_in_place_level(level, q, num_q_heads, head_dim, &self.q_norm_w, rms_eps)?;
        normalize_heads_in_place_level(level, k, num_kv_heads, head_dim, &self.k_norm_w, rms_eps)?;

        let pos = kv.seq_len;
        with_rope_step_tables(head_dim, pos, rope_theta, |cos_table, sin_table| {
            apply_rope_neox_with_tables(q, num_q_heads, head_dim, cos_table, sin_table)?;
            apply_rope_neox_with_tables(k, num_kv_heads, head_dim, cos_table, sin_table)
        })?;

        // Attention may read this provisional position, but later projection,
        // adapter or numerical failure must not publish it for the next call.
        let append = kv_append::KvAppend::new(kv, k, v)?;
        let kv = append.cache();

        let total_seq = kv.seq_len;
        let kv_stride = num_kv_heads * head_dim;
        let gqa_ratio = num_q_heads / num_kv_heads;
        let scale = 1.0_f32 / usize_to_f32(head_dim).sqrt();

        decoder_workspace::resize(attn_out, query_width)?;
        attn_out.fill(0.0);

        attend_query_f16(
            level,
            q,
            kv,
            total_seq,
            kv_stride,
            num_q_heads,
            num_kv_heads,
            head_dim,
            gqa_ratio,
            scale,
            scores,
            attn_out,
            step_attention_worker_budget(workers),
        )?;

        self.o_proj
            .forward_vec_into(attn_out, None, patch(&self.o_proj), workers, projected)?;
        decoder_workspace::resize(x_res, input.len())?;
        dispatch!(level, simd => add_slices_into_simd(simd, input, projected, x_res));

        rms_norm_into(x_res, &self.ffn_norm_w, rms_eps, h_norm)?;
        let gate_sig = self.gate_proj.hadamard_signature();
        let up_sig = self.up_proj.hadamard_signature();
        let shared_ffn_folded = if let Some((signs, block)) = gate_sig
            && up_sig == gate_sig
        {
            Some(apply_hadamard_sign_fold(h_norm, signs, block)?)
        } else {
            None
        };
        if shared_ffn_folded.is_none()
            && !matches!(
                self.gate_proj.weight,
                WeightQuantization::PQ2_0 { .. } | WeightQuantization::PTQ1_0 { .. }
            )
            && !matches!(
                self.up_proj.weight,
                WeightQuantization::PQ2_0 { .. } | WeightQuantization::PTQ1_0 { .. }
            )
        {
            LinearProjection::forward_pair_into(
                &self.gate_proj,
                &self.up_proj,
                h_norm,
                patch(&self.gate_proj),
                patch(&self.up_proj),
                workers,
                gate,
                up,
            )?;
        } else {
            self.gate_proj.forward_vec_into(
                h_norm,
                shared_ffn_folded.as_deref(),
                patch(&self.gate_proj),
                workers,
                gate,
            )?;
            self.up_proj.forward_vec_into(
                h_norm,
                shared_ffn_folded.as_deref(),
                patch(&self.up_proj),
                workers,
                up,
            )?;
        }
        swiglu_in_place(gate, up);
        self.down_proj
            .forward_vec_into(gate, None, patch(&self.down_proj), workers, projected)?;
        dispatch!(level, simd => axpy_simd(simd, 1.0_f32, projected, x_res));
        if x_res.iter().any(|value| !value.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Nonfinite speech decoder output.",
            ));
        }
        append.commit();
        output.copy_from_slice(x_res);
        Ok(())
    }

    /// Evaluate `seq_len` causal prompt tokens in batched GEMM mode (`seq_len >= 1`).
    ///
    /// When `final_ffn_last_only` is `true`, only the last token (`seq_len - 1`) executes the
    /// MLP/SwiGLU block because downstream logits read only that final hidden vector.
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "Batched prefill executes GEMM QKV/O/FFN, causal RoPE/attention, and atomic KV commits."
    )]
    pub(crate) fn forward_batch_into(
        &self,
        inputs: &[f32],
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rms_eps: f32,
        kv: &mut LayerKvCache,
        adapter: Option<&TalkerLoraAdapter>,
        workers: usize,
        final_ffn_last_only: bool,
        output: &mut Vec<f32>,
    ) -> io::Result<()> {
        let mut ws = decoder_workspace::DecoderWorkspace::default();
        self.forward_batch_reusing(
            inputs,
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            rms_eps,
            kv,
            adapter,
            workers,
            final_ffn_last_only,
            &mut ws,
            output,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Batched prefill reuses caller workspace across layers while keeping atomic KV commits."
    )]
    pub(crate) fn forward_batch_reusing(
        &self,
        inputs: &[f32],
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        rms_eps: f32,
        kv: &mut LayerKvCache,
        adapter: Option<&TalkerLoraAdapter>,
        workers: usize,
        final_ffn_last_only: bool,
        workspace: &mut decoder_workspace::DecoderWorkspace,
        output: &mut Vec<f32>,
    ) -> io::Result<()> {
        let invalid_geometry =
            || io::Error::new(io::ErrorKind::InvalidInput, "Invalid GQA geometry.");
        let hidden = self.attn_norm_w.len();
        if seq_len == 0
            || hidden == 0
            || inputs.len() != seq_len.checked_mul(hidden).ok_or_else(invalid_geometry)?
        {
            return Err(invalid_geometry());
        }
        if seq_len == 1 {
            output.resize(hidden, 0.0);
            return self.forward_step_into(
                inputs,
                num_q_heads,
                num_kv_heads,
                head_dim,
                rope_theta,
                rms_eps,
                kv,
                adapter,
                workers,
                workspace,
                output,
            );
        }
        let (query_width, kv_width) = self.validate_geometry(
            hidden,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            rms_eps,
            kv,
            workers,
        )?;
        let initial_seq = kv.seq_len;
        if initial_seq.checked_add(seq_len).is_none() || seq_len.checked_mul(kv_width).is_none() {
            return Err(invalid_geometry());
        }

        let decoder_workspace::DecoderWorkspace {
            norm: h_norm,
            q: q_all,
            k: k_all,
            v: v_all,
            attention: attn_seq,
            scores: _,
            projected,
            gate: gate_all,
            up: up_all,
            residual: row_norm,
        } = workspace;

        rms_norm_batch_into(inputs, seq_len, &self.attn_norm_w, rms_eps, workers, h_norm)?;

        let patch = |proj: &LinearProjection| adapter.and_then(|a| a.patches.get(&proj.name));
        LinearProjection::forward_batch_group_into(
            &mut [
                (&self.q_proj, patch(&self.q_proj), q_all),
                (&self.k_proj, patch(&self.k_proj), k_all),
                (&self.v_proj, patch(&self.v_proj), v_all),
            ],
            h_norm,
            seq_len,
            workers,
        )?;

        normalize_and_rope_qk_batch(
            q_all,
            k_all,
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            &self.q_norm_w,
            &self.k_norm_w,
            initial_seq,
            rope_theta,
            rms_eps,
            workers,
        )?;

        let append = kv_append::KvAppend::new_batch(kv, seq_len, k_all, v_all)?;
        let kv = append.cache();

        let level = Level::new();
        let gqa_ratio = num_q_heads / num_kv_heads;
        let scale = 1.0_f32 / usize_to_f32(head_dim).sqrt();
        decoder_workspace::resize(attn_seq, seq_len * query_width)?;
        attn_seq.fill(0.0);
        attend_batch_f16(
            level,
            q_all,
            kv,
            initial_seq,
            seq_len,
            kv_width,
            num_q_heads,
            num_kv_heads,
            head_dim,
            gqa_ratio,
            scale,
            attn_seq,
            workers,
        )?;

        self.o_proj.forward_batch_into(
            attn_seq,
            seq_len,
            patch(&self.o_proj),
            workers,
            projected,
        )?;
        output.resize(inputs.len(), 0.0);
        dispatch!(level, simd => add_slices_into_simd(simd, inputs, projected, output));

        if final_ffn_last_only {
            let last_start = (seq_len - 1) * hidden;
            rms_norm_into(&output[last_start..], &self.ffn_norm_w, rms_eps, row_norm)?;
            LinearProjection::forward_pair_into(
                &self.gate_proj,
                &self.up_proj,
                row_norm,
                patch(&self.gate_proj),
                patch(&self.up_proj),
                workers,
                gate_all,
                up_all,
            )?;
            swiglu_in_place(gate_all, up_all);
            self.down_proj.forward_vec_into(
                gate_all,
                None,
                patch(&self.down_proj),
                workers,
                projected,
            )?;
            dispatch!(level, simd => axpy_simd(simd, 1.0_f32, projected, &mut output[last_start..]));
        } else {
            rms_norm_batch_into(output, seq_len, &self.ffn_norm_w, rms_eps, workers, h_norm)?;
            LinearProjection::forward_batch_group_into(
                &mut [
                    (&self.gate_proj, patch(&self.gate_proj), gate_all),
                    (&self.up_proj, patch(&self.up_proj), up_all),
                ],
                h_norm,
                seq_len,
                workers,
            )?;
            swiglu_in_place_parallel(gate_all, up_all, workers);
            self.down_proj.forward_batch_into(
                gate_all,
                seq_len,
                patch(&self.down_proj),
                workers,
                projected,
            )?;
            dispatch!(level, simd => axpy_simd(simd, 1.0_f32, projected, output));
        }

        if output.iter().any(|v| !v.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Nonfinite speech batched decoder output.",
            ));
        }
        append.commit();
        Ok(())
    }
}

#[inline(always)]
pub(crate) fn exp_f32x4<S: Simd>(simd: S, x: f32x4<S>) -> f32x4<S> {
    // Cody-Waite range reduction by ln(2) = LN2_HI + LN2_LO (15-bit HI so k * LN2_HI is exact
    // for |k| <= 512) paired with a degree-6 minimax polynomial on [-ln(2)/2, ln(2)/2] with
    // exact c0 = 1.0 and c1 = 1.0 so exp(0.0) == 1.0 exactly.
    const INV_LN2: f32 = std::f32::consts::LOG2_E;
    const LN2_HI: f32 = f32::from_bits(0x3f31_7200);
    const LN2_LO: f32 = f32::from_bits(0x35bf_be8e);
    const MIN_NORMAL_EXP_INPUT: f32 = -87.336_54_f32;
    const C2: f32 = 0.5_f32;
    const C3: f32 = 0.166_664_17_f32;
    const C4: f32 = 0.041_666_668_f32;
    const C5: f32 = 0.008_375_039_f32;
    const C6: f32 = 0.001_388_888_9_f32;

    let zero = f32x4::splat(simd, 0.0_f32);
    let one = f32x4::splat(simd, 1.0_f32);
    let min_x = f32x4::splat(simd, MIN_NORMAL_EXP_INPUT);
    let is_underflow = x.simd_lt(min_x);
    let x_safe = is_underflow.select(zero, x);

    let kf = (x_safe * f32x4::splat(simd, INV_LN2)).round_ties_even();
    let r = f32x4::splat(simd, -LN2_HI).mul_add(kf, x_safe);
    let r = f32x4::splat(simd, -LN2_LO).mul_add(kf, r);

    let p = f32x4::splat(simd, C6).mul_add(r, f32x4::splat(simd, C5));
    let p = p.mul_add(r, f32x4::splat(simd, C4));
    let p = p.mul_add(r, f32x4::splat(simd, C3));
    let p = p.mul_add(r, f32x4::splat(simd, C2));
    let poly = p.mul_add(r * r, r) + one;

    let k_i32 = i32x4::truncate_from(kf);
    let pow2 = ((k_i32 + 127) << 23_u32).bitcast::<f32x4<S>>();
    is_underflow.select(zero, poly * pow2)
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn softmax_row_simd<S: Simd>(simd: S, scores: &mut [f32], max_score: f32) -> f32 {
    let max_v = f32x4::splat(simd, max_score);
    let mut sum_v = f32x4::splat(simd, 0.0_f32);
    let (chunks, tail) = scores.as_chunks_mut::<4>();
    for chunk in chunks {
        let sv = f32x4::from_slice(simd, chunk);
        let ev = exp_f32x4(simd, sv - max_v);
        ev.store_slice(chunk);
        sum_v += ev;
    }
    let mut lanes = [0.0_f32; 4];
    sum_v.store_slice(&mut lanes);
    let mut sum_exp = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for s in tail {
        *s = (*s - max_score).exp();
        sum_exp += *s;
    }
    if sum_exp.is_finite() {
        1.0_f32 / sum_exp.max(1e-12_f32)
    } else {
        f32::NAN
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Executes a contiguous range of KV head groups using caller-local scratch."
)]
fn attend_kv_group_range_f16(
    level: Level,
    q: &[f32],
    kv: &LayerKvCache,
    total_seq: usize,
    kv_stride: usize,
    kvh_start: usize,
    kvh_count: usize,
    head_dim: usize,
    gqa_ratio: usize,
    scale: f32,
    scores: &mut [f32],
    out_chunk: &mut [f32],
) {
    out_chunk.fill(0.0);
    if gqa_ratio == 2 {
        for local_kvh in 0..kvh_count {
            let kvh = kvh_start + local_kvh;
            let kv_head_off = kvh * head_dim;
            let qh_base = kvh * 2;
            let q0 = &q[qh_base * head_dim..(qh_base + 1) * head_dim];
            let q1 = &q[(qh_base + 1) * head_dim..(qh_base + 2) * head_dim];
            let (scores0, scores1) = scores[..2 * total_seq].split_at_mut(total_seq);
            let [max_0, max_1] =
                bonsai_windows_process::quant_kernels::score_f16_pair_f32_rows_finite(
                    [q0, q1],
                    &kv.k[kv_head_off..],
                    kv_stride,
                    scale,
                    [scores0, scores1],
                );
            let (inv_0, inv_1) = dispatch!(level, simd => (
                softmax_row_simd(simd, scores0, max_0),
                softmax_row_simd(simd, scores1, max_1),
            ));
            let local_qh0 = local_kvh * 2;
            let (out_0, out_1) =
                out_chunk[local_qh0 * head_dim..(local_qh0 + 2) * head_dim].split_at_mut(head_dim);
            bonsai_windows_process::quant_kernels::axpy_f16_pair_f32_rows_finite(
                &kv.v[kv_head_off..],
                kv_stride,
                [scores0, scores1],
                [inv_0, inv_1],
                out_0,
                out_1,
            );
        }
        return;
    }

    let mut stack_buf = [0.0_f32; 256];
    let mut heap_buf = if head_dim > stack_buf.len() {
        vec![0.0_f32; head_dim]
    } else {
        Vec::new()
    };
    let head_buf: &mut [f32] = if head_dim <= stack_buf.len() {
        &mut stack_buf[..head_dim]
    } else {
        &mut heap_buf[..head_dim]
    };

    if gqa_ratio <= 8 {
        dispatch!(level, simd => {
            for local_kvh in 0..kvh_count {
                let kvh = kvh_start + local_kvh;
                let kv_head_off = kvh * head_dim;
                let qh_base = kvh * gqa_ratio;
                let mut max_scores = [f32::NEG_INFINITY; 8];
                for t in 0..total_seq {
                    let k_bits = &kv.k[t * kv_stride + kv_head_off..t * kv_stride + kv_head_off + head_dim];
                    widen_f16_slice(k_bits, head_buf);
                    for (g, max_slot) in max_scores[..gqa_ratio].iter_mut().enumerate() {
                        let qh = qh_base + g;
                        let q_vec = &q[qh * head_dim..(qh + 1) * head_dim];
                        let s = f32_dot_simd(simd, q_vec, head_buf) * scale;
                        scores[g * total_seq + t] = s;
                        if s > *max_slot {
                            *max_slot = s;
                        }
                    }
                }
                let mut inv_sums = [0.0_f32; 8];
                for g in 0..gqa_ratio {
                    inv_sums[g] = softmax_row_simd(
                        simd,
                        &mut scores[g * total_seq..(g + 1) * total_seq],
                        max_scores[g],
                    );
                }
                for t in 0..total_seq {
                    let v_bits = &kv.v[t * kv_stride + kv_head_off..t * kv_stride + kv_head_off + head_dim];
                    widen_f16_slice(v_bits, head_buf);
                    for (g, &inv_sum) in inv_sums[..gqa_ratio].iter().enumerate() {
                        let local_qh = local_kvh * gqa_ratio + g;
                        let w = scores[g * total_seq + t] * inv_sum;
                        let out_head = &mut out_chunk[local_qh * head_dim..(local_qh + 1) * head_dim];
                        axpy_simd(simd, w, head_buf, out_head);
                    }
                }
            }
        });
    } else {
        let scores = &mut scores[..total_seq];
        dispatch!(level, simd => {
            for local_kvh in 0..kvh_count {
                let kvh = kvh_start + local_kvh;
                let kv_head_off = kvh * head_dim;
                let qh_base = kvh * gqa_ratio;
                for g in 0..gqa_ratio {
                    let qh = qh_base + g;
                    let local_qh = local_kvh * gqa_ratio + g;
                    let q_vec = &q[qh * head_dim..(qh + 1) * head_dim];
                    let mut max_score = f32::NEG_INFINITY;
                    for (t, score_slot) in scores.iter_mut().enumerate() {
                        let k_bits = &kv.k[t * kv_stride + kv_head_off..t * kv_stride + kv_head_off + head_dim];
                        widen_f16_slice(k_bits, head_buf);
                        let s = f32_dot_simd(simd, q_vec, head_buf) * scale;
                        *score_slot = s;
                        if s > max_score {
                            max_score = s;
                        }
                    }
                    let inv_sum = softmax_row_simd(simd, scores, max_score);
                    let out_head = &mut out_chunk[local_qh * head_dim..(local_qh + 1) * head_dim];
                    for (t, &prob_unnorm) in scores.iter().enumerate() {
                        let w = prob_unnorm * inv_sum;
                        let v_bits = &kv.v[t * kv_stride + kv_head_off..t * kv_stride + kv_head_off + head_dim];
                        widen_f16_slice(v_bits, head_buf);
                        axpy_simd(simd, w, head_buf, out_head);
                    }
                }
            }
        });
    }
}

thread_local! {
    static ATTN_SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    // The worker pool also runs a stripe on the caller. Its widened K/V must
    // remain available while the caller lends out the head-major output.
    static ATTN_HEAD_OUTPUT: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    static ATTN_HEAD_F32: std::cell::RefCell<(Vec<f32>, Vec<f32>)> =
        const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

fn with_attn_buffer<R>(
    scratch: &'static std::thread::LocalKey<std::cell::RefCell<Vec<f32>>>,
    needed: usize,
    action: impl FnOnce(&mut [f32]) -> R,
) -> R {
    scratch.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            if buf.len() < needed {
                buf.resize(needed, 0.0_f32);
            }
            action(&mut buf[..needed])
        } else {
            let mut fallback = vec![0.0_f32; needed];
            action(&mut fallback)
        }
    })
}

fn with_attn_head_f32<R>(kv_len: usize, action: impl FnOnce(&mut [f32], &mut [f32]) -> R) -> R {
    ATTN_HEAD_F32.with(|cell| {
        if let Ok(mut bufs) = cell.try_borrow_mut() {
            let (k_buf, v_buf) = &mut *bufs;
            if k_buf.len() < kv_len {
                k_buf.resize(kv_len, 0.0_f32);
            }
            if v_buf.len() < kv_len {
                v_buf.resize(kv_len, 0.0_f32);
            }
            action(&mut k_buf[..kv_len], &mut v_buf[..kv_len])
        } else {
            let mut k_buf = vec![0.0_f32; kv_len];
            let mut v_buf = vec![0.0_f32; kv_len];
            action(&mut k_buf, &mut v_buf)
        }
    })
}

fn widen_kv_head_f16(
    kv: &LayerKvCache,
    kv_stride: usize,
    kvh: usize,
    head_dim: usize,
    max_seq: usize,
    k_head: &mut [f32],
    v_head: &mut [f32],
) {
    let kv_head_off = kvh * head_dim;
    for s in 0..max_seq {
        let src_off = s * kv_stride + kv_head_off;
        let dst_off = s * head_dim;
        widen_f16_slice(
            &kv.k[src_off..src_off + head_dim],
            &mut k_head[dst_off..dst_off + head_dim],
        );
        widen_f16_slice(
            &kv.v[src_off..src_off + head_dim],
            &mut v_head[dst_off..dst_off + head_dim],
        );
    }
}

enum AttnOutputTarget<'a, 'b> {
    Slice {
        dst: &'a mut [f32],
        dst_stride: usize,
    },
    Band(&'a mut bonsai_windows_process::quant_kernels::RowMajorBand<'b>),
}

#[inline]
fn reduce_dot_4lanes<S: Simd>(sum: f32x4<S>) -> f32 {
    let mut lanes = [0.0_f32; 4];
    sum.store_slice(&mut lanes);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

#[expect(
    clippy::inline_always,
    reason = "The attention dispatch supplies the SIMD target features."
)]
#[inline(always)]
fn f32_dot_4_simd<S: Simd>(simd: S, q: [&[f32]; 4], k: &[f32]) -> [f32; 4] {
    let (q0_c, q0_t) = q[0].as_chunks::<8>();
    let (q1_c, q1_t) = q[1].as_chunks::<8>();
    let (q2_c, q2_t) = q[2].as_chunks::<8>();
    let (q3_c, q3_t) = q[3].as_chunks::<8>();
    let (k_c, k_t) = k.as_chunks::<8>();
    let zero = f32x4::splat(simd, 0.0);
    let mut first = [zero; 4];
    let mut second = [zero; 4];
    for (idx, key) in k_c.iter().enumerate() {
        let k0 = f32x4::from_slice(simd, &key[..4]);
        let k1 = f32x4::from_slice(simd, &key[4..]);
        let qs = [&q0_c[idx], &q1_c[idx], &q2_c[idx], &q3_c[idx]];
        for i in 0..4 {
            first[i] = f32x4::from_slice(simd, &qs[i][..4]).mul_add(k0, first[i]);
            second[i] = f32x4::from_slice(simd, &qs[i][4..]).mul_add(k1, second[i]);
        }
    }
    let (q0_v, q0_tail) = q0_t.as_chunks::<4>();
    let (q1_v, q1_tail) = q1_t.as_chunks::<4>();
    let (q2_v, q2_tail) = q2_t.as_chunks::<4>();
    let (q3_v, q3_tail) = q3_t.as_chunks::<4>();
    let (k_v, k_tail) = k_t.as_chunks::<4>();
    if let (Some(q0), Some(q1), Some(q2), Some(q3), Some(key)) = (
        q0_v.first(),
        q1_v.first(),
        q2_v.first(),
        q3_v.first(),
        k_v.first(),
    ) {
        let key = f32x4::from_slice(simd, key);
        for (i, q_arr) in [q0, q1, q2, q3].into_iter().enumerate() {
            first[i] = f32x4::from_slice(simd, q_arr).mul_add(key, first[i]);
        }
    }
    let mut totals = [
        reduce_dot_4lanes(first[0] + second[0]),
        reduce_dot_4lanes(first[1] + second[1]),
        reduce_dot_4lanes(first[2] + second[2]),
        reduce_dot_4lanes(first[3] + second[3]),
    ];
    for (idx, &key) in k_tail.iter().enumerate() {
        totals[0] = q0_tail[idx].mul_add(key, totals[0]);
        totals[1] = q1_tail[idx].mul_add(key, totals[1]);
        totals[2] = q2_tail[idx].mul_add(key, totals[2]);
        totals[3] = q3_tail[idx].mul_add(key, totals[3]);
    }
    totals
}

// Consume the same causal prefix for both query heads while their scores,
// softmax and output reductions remain independent.
fn attend_f32_pair<S: Simd>(
    simd: S,
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    scale: f32,
    scores: &mut [f32],
    output: &mut [f32],
) {
    let head_dim = queries.len() / 2;
    let (q0, q1) = queries.split_at(head_dim);
    let (scores0, scores1) = scores.split_at_mut(scores.len() / 2);
    let mut maxima = [f32::NEG_INFINITY; 2];
    for ((score0, score1), key) in scores0
        .iter_mut()
        .zip(scores1.iter_mut())
        .zip(keys.chunks_exact(head_dim))
    {
        let dots = f32_dot_pair_simd(simd, [q0, q1], key);
        *score0 = dots[0] * scale;
        *score1 = dots[1] * scale;
        for (max, score) in maxima.iter_mut().zip([*score0, *score1]) {
            if score > *max {
                *max = score;
            }
        }
    }
    let inv0 = softmax_row_simd(simd, scores0, maxima[0]);
    let inv1 = softmax_row_simd(simd, scores1, maxima[1]);
    for s in scores0.iter_mut() {
        *s *= inv0;
    }
    for s in scores1.iter_mut() {
        *s *= inv1;
    }
    let (out0, out1) = output.split_at_mut(head_dim);
    let (o0_8, o0_tail) = out0.as_chunks_mut::<8>();
    let (o1_8, o1_tail) = out1.as_chunks_mut::<8>();
    for (strip, (dst0, dst1)) in o0_8.iter_mut().zip(o1_8.iter_mut()).enumerate() {
        let d_off = strip * 8;
        let (d0_lo, d0_hi) = dst0.split_at_mut(4);
        let (d1_lo, d1_hi) = dst1.split_at_mut(4);
        let mut a0_lo = f32x4::from_slice(simd, d0_lo);
        let mut a0_hi = f32x4::from_slice(simd, d0_hi);
        let mut a1_lo = f32x4::from_slice(simd, d1_lo);
        let mut a1_hi = f32x4::from_slice(simd, d1_hi);
        for ((&w0, &w1), value) in scores0
            .iter()
            .zip(scores1.iter())
            .zip(values.chunks_exact(head_dim))
        {
            let v_lo = f32x4::from_slice(simd, &value[d_off..d_off + 4]);
            let v_hi = f32x4::from_slice(simd, &value[d_off + 4..d_off + 8]);
            let w0v = f32x4::splat(simd, w0);
            let w1v = f32x4::splat(simd, w1);
            a0_lo = w0v.mul_add(v_lo, a0_lo);
            a0_hi = w0v.mul_add(v_hi, a0_hi);
            a1_lo = w1v.mul_add(v_lo, a1_lo);
            a1_hi = w1v.mul_add(v_hi, a1_hi);
        }
        a0_lo.store_slice(d0_lo);
        a0_hi.store_slice(d0_hi);
        a1_lo.store_slice(d1_lo);
        a1_hi.store_slice(d1_hi);
    }
    if !o0_tail.is_empty() {
        let tail_off = o0_8.len() * 8;
        for ((&w0, &w1), value) in scores0
            .iter()
            .zip(scores1.iter())
            .zip(values.chunks_exact(head_dim))
        {
            axpy_pair_simd(simd, [w0, w1], &value[tail_off..], [o0_tail, o1_tail]);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "2-pos query-tiled GQA=2 F32 attention shares K/V loads and keeps V accumulators register-resident."
)]
#[inline(always)]
fn attend_f32_pair_2pos<S: Simd>(
    simd: S,
    q_a: &[f32],
    q_b: &[f32],
    keys: &[f32],
    values: &[f32],
    len_a: usize,
    scale: f32,
    scores: &mut [f32],
    out_a: &mut [f32],
    out_b: &mut [f32],
) {
    let head_dim = q_a.len() / 2;
    let len_b = len_a + 1;
    let (qa0, qa1) = q_a.split_at(head_dim);
    let (qb0, qb1) = q_b.split_at(head_dim);
    let (sa_slice, sb_rest) = scores[..2 * (len_a + len_b)].split_at_mut(2 * len_a);
    let (sa0, sa1) = sa_slice.split_at_mut(len_a);
    let (sb0, sb1) = sb_rest.split_at_mut(len_b);

    let mut max_a0 = f32::NEG_INFINITY;
    let mut max_a1 = f32::NEG_INFINITY;
    let mut max_b0 = f32::NEG_INFINITY;
    let mut max_b1 = f32::NEG_INFINITY;
    for s_pos in 0..len_a {
        let k_vec = &keys[s_pos * head_dim..(s_pos + 1) * head_dim];
        let dots = f32_dot_4_simd(simd, [qa0, qa1, qb0, qb1], k_vec);
        let s0 = dots[0] * scale;
        let s1 = dots[1] * scale;
        let s2 = dots[2] * scale;
        let s3 = dots[3] * scale;
        sa0[s_pos] = s0;
        sa1[s_pos] = s1;
        sb0[s_pos] = s2;
        sb1[s_pos] = s3;
        if s0 > max_a0 {
            max_a0 = s0;
        }
        if s1 > max_a1 {
            max_a1 = s1;
        }
        if s2 > max_b0 {
            max_b0 = s2;
        }
        if s3 > max_b1 {
            max_b1 = s3;
        }
    }
    let k_last = &keys[len_a * head_dim..(len_a + 1) * head_dim];
    let dots_last = f32_dot_pair_simd(simd, [qb0, qb1], k_last);
    let s2_last = dots_last[0] * scale;
    let s3_last = dots_last[1] * scale;
    sb0[len_a] = s2_last;
    sb1[len_a] = s3_last;
    if s2_last > max_b0 {
        max_b0 = s2_last;
    }
    if s3_last > max_b1 {
        max_b1 = s3_last;
    }

    let inv_a0 = softmax_row_simd(simd, sa0, max_a0);
    let inv_a1 = softmax_row_simd(simd, sa1, max_a1);
    let inv_b0 = softmax_row_simd(simd, sb0, max_b0);
    let inv_b1 = softmax_row_simd(simd, sb1, max_b1);
    for s in sa0.iter_mut() {
        *s *= inv_a0;
    }
    for s in sa1.iter_mut() {
        *s *= inv_a1;
    }
    for s in sb0.iter_mut() {
        *s *= inv_b0;
    }
    for s in sb1.iter_mut() {
        *s *= inv_b1;
    }

    let (oa0, oa1) = out_a.split_at_mut(head_dim);
    let (ob0, ob1) = out_b.split_at_mut(head_dim);
    bonsai_windows_process::quant_kernels::axpy_4x_rows_f32_fma(
        &mut [oa0, oa1, ob0, ob1],
        values,
        head_dim,
        [sa0, sa1, &sb0[..len_a], &sb1[..len_a]],
    );
    let v_last = &values[len_a * head_dim..(len_a + 1) * head_dim];
    axpy_pair_simd(simd, [sb0[len_a], sb1[len_a]], v_last, [ob0, ob1]);
}

#[expect(
    clippy::too_many_arguments,
    reason = "Attends a contiguous range of query tokens for one pre-widened F32 KV head."
)]
fn attend_kv_head_range_f32(
    level: Level,
    q_all: &[f32],
    k_head: &[f32],
    v_head: &[f32],
    initial_seq: usize,
    t_start: usize,
    t_end: usize,
    query_width: usize,
    kvh: usize,
    head_dim: usize,
    gqa_ratio: usize,
    scale: f32,
    scores: &mut [f32],
    target: AttnOutputTarget<'_, '_>,
) {
    let group_width = gqa_ratio * head_dim;
    let qh_base = kvh * gqa_ratio;
    let (mut dst_slice, dst_stride, mut band_opt) = match target {
        AttnOutputTarget::Slice { dst, dst_stride } => (Some(dst), dst_stride, None),
        AttnOutputTarget::Band(band) => (None, 0, Some(band)),
    };
    let mut stack_group = [0.0_f32; 512];
    let mut stack_group_b = [0.0_f32; 512];
    let need_band_pair = band_opt.is_some() && gqa_ratio == 2 && (t_end - t_start) >= 2;
    let mut heap_group = if band_opt.is_some() && group_width > stack_group.len() {
        vec![0.0_f32; group_width]
    } else {
        Vec::new()
    };
    let mut heap_group_b = if need_band_pair && group_width > stack_group_b.len() {
        vec![0.0_f32; group_width]
    } else {
        Vec::new()
    };
    let group_buf: &mut [f32] = if group_width <= stack_group.len() {
        &mut stack_group[..group_width]
    } else if !heap_group.is_empty() {
        &mut heap_group[..group_width]
    } else {
        &mut []
    };
    let group_buf_b: &mut [f32] = if group_width <= stack_group_b.len() {
        &mut stack_group_b[..group_width]
    } else if !heap_group_b.is_empty() {
        &mut heap_group_b[..group_width]
    } else {
        &mut []
    };
    if gqa_ratio <= 8 {
        dispatch!(level, simd => {
            if gqa_ratio == 2 {
                let q_start = qh_base * head_dim;
                let mut t = t_start;
                while t + 1 < t_end {
                    let len_a = initial_seq + t + 1;
                    let len_b = len_a + 1;
                    if scores.len() < 2 * (len_a + len_b) {
                        break;
                    }
                    let q_a = &q_all[t * query_width + q_start..][..group_width];
                    let q_b = &q_all[(t + 1) * query_width + q_start..][..group_width];
                    match dst_slice.as_deref_mut() {
                        Some(dst) => {
                            let off_a = (t - t_start) * dst_stride;
                            let off_b = (t + 1 - t_start) * dst_stride;
                            let (head_a, tail_b) = dst[off_a..].split_at_mut(off_b - off_a);
                            let out_a = &mut head_a[..group_width];
                            let out_b = &mut tail_b[..group_width];
                            out_a.fill(0.0);
                            out_b.fill(0.0);
                            attend_f32_pair_2pos(
                                simd, q_a, q_b, k_head, v_head, len_a, scale, scores, out_a, out_b,
                            );
                        }
                        None => {
                            let out_a = &mut group_buf[..group_width];
                            let out_b = &mut group_buf_b[..group_width];
                            out_a.fill(0.0);
                            out_b.fill(0.0);
                            attend_f32_pair_2pos(
                                simd, q_a, q_b, k_head, v_head, len_a, scale, scores, out_a, out_b,
                            );
                            if let Some(band) = band_opt.as_deref_mut() {
                                let _ = band.write_token_slice_biased(t, 0, out_a, None);
                                let _ = band.write_token_slice_biased(t + 1, 0, out_b, None);
                            }
                        }
                    }
                    t += 2;
                }
                while t < t_end {
                    let total_seq_t = initial_seq + t + 1;
                    let q_tok = &q_all[t * query_width..(t + 1) * query_width];
                    let out_group: &mut [f32] = match dst_slice.as_deref_mut() {
                        Some(dst) => {
                            let out_off = (t - t_start) * dst_stride;
                            &mut dst[out_off..out_off + group_width]
                        }
                        None => group_buf,
                    };
                    out_group.fill(0.0);
                    let kv_end = total_seq_t * head_dim;
                    attend_f32_pair(
                        simd,
                        &q_tok[q_start..q_start + group_width],
                        &k_head[..kv_end],
                        &v_head[..kv_end],
                        scale,
                        &mut scores[..2 * total_seq_t],
                        out_group,
                    );
                    if let Some(band) = band_opt.as_deref_mut() {
                        let _ = band.write_token_slice_biased(t, 0, out_group, None);
                    }
                    t += 1;
                }
                return;
            }
            for t in t_start..t_end {
                let total_seq_t = initial_seq + t + 1;
                let q_tok = &q_all[t * query_width..(t + 1) * query_width];
                let out_group: &mut [f32] = match dst_slice.as_deref_mut() {
                    Some(dst) => {
                        let out_off = (t - t_start) * dst_stride;
                        &mut dst[out_off..out_off + group_width]
                    }
                    None => group_buf,
                };
                out_group.fill(0.0);
                let mut max_scores = [f32::NEG_INFINITY; 8];
                for s_pos in 0..total_seq_t {
                    let k_vec = &k_head[s_pos * head_dim..(s_pos + 1) * head_dim];
                    for (g, max_slot) in max_scores[..gqa_ratio].iter_mut().enumerate() {
                        let qh = qh_base + g;
                        let q_vec = &q_tok[qh * head_dim..(qh + 1) * head_dim];
                        let s = f32_dot_simd(simd, q_vec, k_vec) * scale;
                        scores[g * total_seq_t + s_pos] = s;
                        if s > *max_slot {
                            *max_slot = s;
                        }
                    }
                }
                for g in 0..gqa_ratio {
                    let head_scores = &mut scores[g * total_seq_t..(g + 1) * total_seq_t];
                    let inv_sum = softmax_row_simd(simd, head_scores, max_scores[g]);
                    for s in head_scores.iter_mut() {
                        *s *= inv_sum;
                    }
                }
                let quads = head_dim / 4;
                for q4 in 0..quads {
                    let d_off = q4 * 4;
                    let mut acc = [f32x4::splat(simd, 0.0); 8];
                    for (g, slot) in acc[..gqa_ratio].iter_mut().enumerate() {
                        *slot = f32x4::from_slice(
                            simd,
                            &out_group[g * head_dim + d_off..g * head_dim + d_off + 4],
                        );
                    }
                    for s_pos in 0..total_seq_t {
                        let vv = f32x4::from_slice(
                            simd,
                            &v_head[s_pos * head_dim + d_off..s_pos * head_dim + d_off + 4],
                        );
                        for (g, slot) in acc[..gqa_ratio].iter_mut().enumerate() {
                            let wv = f32x4::splat(simd, scores[g * total_seq_t + s_pos]);
                            *slot = wv.mul_add(vv, *slot);
                        }
                    }
                    for (g, &slot) in acc[..gqa_ratio].iter().enumerate() {
                        slot.store_slice(
                            &mut out_group[g * head_dim + d_off..g * head_dim + d_off + 4],
                        );
                    }
                }
                let tail_start = quads * 4;
                if tail_start < head_dim {
                    for s_pos in 0..total_seq_t {
                        let v_vec =
                            &v_head[s_pos * head_dim + tail_start..(s_pos + 1) * head_dim];
                        for g in 0..gqa_ratio {
                            let w = scores[g * total_seq_t + s_pos];
                            let out_head =
                                &mut out_group[g * head_dim + tail_start..(g + 1) * head_dim];
                            for (dst, &vv) in out_head.iter_mut().zip(v_vec) {
                                *dst = w.mul_add(vv, *dst);
                            }
                        }
                    }
                }
                if let Some(band) = band_opt.as_deref_mut() {
                    let _ = band.write_token_slice_biased(t, 0, out_group, None);
                }
            }
        });
    } else {
        dispatch!(level, simd => {
            for t in t_start..t_end {
                let total_seq_t = initial_seq + t + 1;
                let q_tok = &q_all[t * query_width..(t + 1) * query_width];
                let out_group: &mut [f32] = match dst_slice.as_deref_mut() {
                    Some(dst) => {
                        let out_off = (t - t_start) * dst_stride;
                        &mut dst[out_off..out_off + group_width]
                    }
                    None => group_buf,
                };
                out_group.fill(0.0);
                let token_scores = &mut scores[..total_seq_t];
                for g in 0..gqa_ratio {
                    let qh = qh_base + g;
                    let q_vec = &q_tok[qh * head_dim..(qh + 1) * head_dim];
                    let mut max_score = f32::NEG_INFINITY;
                    for (s_pos, score_slot) in token_scores.iter_mut().enumerate() {
                        let k_vec = &k_head[s_pos * head_dim..(s_pos + 1) * head_dim];
                        let s = f32_dot_simd(simd, q_vec, k_vec) * scale;
                        *score_slot = s;
                        if s > max_score {
                            max_score = s;
                        }
                    }
                    let inv_sum = softmax_row_simd(simd, token_scores, max_score);
                    let out_head = &mut out_group[g * head_dim..(g + 1) * head_dim];
                    for (s_pos, &prob_unnorm) in token_scores.iter().enumerate() {
                        let w = prob_unnorm * inv_sum;
                        let v_vec = &v_head[s_pos * head_dim..(s_pos + 1) * head_dim];
                        axpy_simd(simd, w, v_vec, out_head);
                    }
                }
                if let Some(band) = band_opt.as_deref_mut() {
                    let _ = band.write_token_slice_biased(t, 0, out_group, None);
                }
            }
        });
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared F16 KV attention kernel used by both single-step decode and batched prefill."
)]
fn attend_query_f16(
    level: Level,
    q: &[f32],
    kv: &LayerKvCache,
    total_seq: usize,
    kv_stride: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gqa_ratio: usize,
    scale: f32,
    scores: &mut Vec<f32>,
    attn_out: &mut [f32],
    workers: usize,
) -> io::Result<()> {
    let needed_scores = if gqa_ratio <= 8 {
        gqa_ratio * total_seq
    } else {
        total_seq
    };
    if workers > 1
        && num_kv_heads > 1
        && total_seq >= 64
        && attn_out.len() == num_q_heads * head_dim
    {
        let group_width = gqa_ratio * head_dim;
        row_workers::run_aligned(attn_out, workers, group_width, &|elem_off, out_chunk| {
            let kvh_start = elem_off / group_width;
            let kvh_count = out_chunk.len() / group_width;
            with_attn_buffer(&ATTN_SCORES, needed_scores, |local_scores| {
                attend_kv_group_range_f16(
                    level,
                    q,
                    kv,
                    total_seq,
                    kv_stride,
                    kvh_start,
                    kvh_count,
                    head_dim,
                    gqa_ratio,
                    scale,
                    local_scores,
                    out_chunk,
                );
            });
        });
    } else {
        decoder_workspace::resize(scores, needed_scores)?;
        attend_kv_group_range_f16(
            level,
            q,
            kv,
            total_seq,
            kv_stride,
            0,
            num_kv_heads,
            head_dim,
            gqa_ratio,
            scale,
            scores,
            attn_out,
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Executes causal F16 KV attention across prefill tokens, widening each KV head once into contiguous F32."
)]
fn attend_batch_f16(
    level: Level,
    q_all: &[f32],
    kv: &LayerKvCache,
    initial_seq: usize,
    seq_len: usize,
    kv_stride: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gqa_ratio: usize,
    scale: f32,
    attn_seq: &mut [f32],
    workers: usize,
) -> io::Result<()> {
    let query_width = num_q_heads * head_dim;
    let group_width = gqa_ratio * head_dim;
    let max_seq = initial_seq + seq_len;
    let max_needed = if gqa_ratio == 2 && seq_len >= 2 {
        4 * max_seq
    } else if gqa_ratio <= 8 {
        gqa_ratio * max_seq
    } else {
        max_seq
    };
    if seq_len == 0 || num_kv_heads == 0 {
        return Ok(());
    }
    if workers > 1
        && seq_len * num_kv_heads >= 2
        && seq_len.saturating_mul(max_seq).saturating_mul(num_q_heads) >= 512
        && attn_seq.len() == seq_len * query_width
    {
        if workers <= num_kv_heads || seq_len < 4 {
            let band_cols = vec![group_width; num_kv_heads];
            if let Some(mut bands) = bonsai_windows_process::quant_kernels::split_row_major_bands(
                attn_seq,
                seq_len,
                query_width,
                &band_cols,
            ) {
                let active_workers = workers.clamp(1, 18).min(bands.len().max(1));
                let kv_len = max_seq * head_dim;
                row_workers::run_slice_aligned(
                    &mut bands,
                    active_workers,
                    1,
                    &|_, worker_bands| {
                        with_attn_buffer(&ATTN_SCORES, max_needed, |scores| {
                            with_attn_head_f32(kv_len, |k_head, v_head| {
                                for band in worker_bands {
                                    let kvh = band.col_start() / group_width;
                                    widen_kv_head_f16(
                                        kv, kv_stride, kvh, head_dim, max_seq, k_head, v_head,
                                    );
                                    attend_kv_head_range_f32(
                                        level,
                                        q_all,
                                        k_head,
                                        v_head,
                                        initial_seq,
                                        0,
                                        seq_len,
                                        query_width,
                                        kvh,
                                        head_dim,
                                        gqa_ratio,
                                        scale,
                                        scores,
                                        AttnOutputTarget::Band(band),
                                    );
                                }
                            });
                        });
                    },
                );
                return Ok(());
            }
        }
        let kvh_total_len = num_kv_heads * seq_len * group_width;
        with_attn_buffer(&ATTN_HEAD_OUTPUT, kvh_total_len, |kvh_out| {
            row_workers::run_aligned(kvh_out, workers, group_width, &|elem_off, out_chunk| {
                let first_group = elem_off / group_width;
                let groups_here = out_chunk.len() / group_width;
                let end_group = first_group + groups_here;
                with_attn_buffer(&ATTN_SCORES, max_needed, |scores| {
                    let mut cur = first_group;
                    while cur < end_group {
                        let kvh = cur / seq_len;
                        let t_start = cur % seq_len;
                        let kvh_end = (kvh + 1) * seq_len;
                        let next = end_group.min(kvh_end);
                        let t_end = t_start + (next - cur);
                        let max_seq_kvh = initial_seq + t_end;
                        let kv_len = max_seq_kvh * head_dim;
                        let out_off = (cur - first_group) * group_width;
                        let dst_slice =
                            &mut out_chunk[out_off..out_off + (t_end - t_start) * group_width];
                        with_attn_head_f32(kv_len, |k_head, v_head| {
                            widen_kv_head_f16(
                                kv,
                                kv_stride,
                                kvh,
                                head_dim,
                                max_seq_kvh,
                                k_head,
                                v_head,
                            );
                            attend_kv_head_range_f32(
                                level,
                                q_all,
                                k_head,
                                v_head,
                                initial_seq,
                                t_start,
                                t_end,
                                query_width,
                                kvh,
                                head_dim,
                                gqa_ratio,
                                scale,
                                scores,
                                AttnOutputTarget::Slice {
                                    dst: dst_slice,
                                    dst_stride: group_width,
                                },
                            );
                        });
                        cur = next;
                    }
                });
            });
            let kvh_stride = seq_len * group_width;
            if seq_len >= 2 && attn_seq.len() >= 16_384 {
                row_workers::run_aligned(attn_seq, workers, query_width, &|elem_off, tok_chunk| {
                    let t_start = elem_off / query_width;
                    for (local_t, tok_out) in tok_chunk.chunks_exact_mut(query_width).enumerate() {
                        let t = t_start + local_t;
                        for kvh in 0..num_kv_heads {
                            let src_off = kvh * kvh_stride + t * group_width;
                            let dst_off = kvh * group_width;
                            tok_out[dst_off..dst_off + group_width]
                                .copy_from_slice(&kvh_out[src_off..src_off + group_width]);
                        }
                    }
                });
            } else {
                for (t, tok_out) in attn_seq.chunks_exact_mut(query_width).enumerate() {
                    for kvh in 0..num_kv_heads {
                        let src_off = kvh * kvh_stride + t * group_width;
                        let dst_off = kvh * group_width;
                        tok_out[dst_off..dst_off + group_width]
                            .copy_from_slice(&kvh_out[src_off..src_off + group_width]);
                    }
                }
            }
        });
    } else {
        let kv_len = max_seq * head_dim;
        with_attn_buffer(&ATTN_SCORES, max_needed, |scores| {
            with_attn_head_f32(kv_len, |k_head, v_head| {
                for kvh in 0..num_kv_heads {
                    widen_kv_head_f16(kv, kv_stride, kvh, head_dim, max_seq, k_head, v_head);
                    let dst_off = kvh * group_width;
                    attend_kv_head_range_f32(
                        level,
                        q_all,
                        k_head,
                        v_head,
                        initial_seq,
                        0,
                        seq_len,
                        query_width,
                        kvh,
                        head_dim,
                        gqa_ratio,
                        scale,
                        scores,
                        AttnOutputTarget::Slice {
                            dst: &mut attn_seq[dst_off..],
                            dst_stride: query_width,
                        },
                    );
                }
            });
        });
    }
    Ok(())
}

/// Pure-Rust 5-layer `CodePredictor` predicting acoustic codebooks `1..=15` per frame.
#[derive(Clone, Debug)]
pub struct CodePredictorModel {
    /// Predictor hidden size (`1024`).
    pub hidden_size: usize,
    /// Attention query heads (`16`).
    pub num_q_heads: usize,
    /// Attention KV heads (`8`).
    pub num_kv_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Codebook vocabulary size (`2048`).
    pub vocab_size: usize,
    /// Number of acoustic codebooks (`15`).
    pub num_acoustic_codebooks: usize,
    /// `RoPE` base frequency (`1_000_000.0`).
    pub rope_theta: f32,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Optional `mtp_proj` (`talker_hidden -> predictor_hidden` when `2048 != 1024`).
    pub mtp_proj: Option<LinearProjection>,
    /// 5 decoder layers.
    pub layers: Vec<QwenDecoderLayer>,
    /// Final `RMSNorm` weight `[hidden_size]`.
    pub norm_w: Vec<f32>,
    /// 15 private acoustic embedding tables (`[vocab_size, talker_hidden]`).
    pub codec_embeddings: Vec<LinearProjection>,
    /// 15 private acoustic LM heads (`[vocab_size, hidden_size]`).
    pub lm_heads: Vec<LinearProjection>,
}

impl CodePredictorModel {
    fn project_in_parallel_into(
        &self,
        raw: &[f32],
        workers: usize,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        if let Some(proj) = &self.mtp_proj {
            proj.forward_vec_into(raw, None, None, workers, out)
        } else {
            decoder_workspace::resize(out, raw.len())?;
            out.copy_from_slice(raw);
            Ok(())
        }
    }
    /// Predict all 15 acoustic codes (`c1..=c15`) for one frame given `talker_hidden`,
    /// semantic `c0`, `talker_codec_embd`, and decoupled `subtalker_*` sampling parameters.
    /// Returns `[c0, c1, ..., c15]`.
    pub fn predict_frame(
        &self,
        talker_hidden: &[f32],
        c0: i32,
        talker_codec_embd: &LinearProjection,
        params: DecoupledSamplingParams,
        seed: i64,
        subseq_base: i64,
    ) -> io::Result<[i32; TOTAL_CODE_GROUPS]> {
        self.predict_frame_with_control(
            talker_hidden,
            c0,
            talker_codec_embd,
            params,
            seed,
            subseq_base,
            1,
            &mut || Ok(()),
        )
    }

    /// Predict one frame with explicit CPU workers and cancellation between layers/codebooks.
    #[expect(
        clippy::too_many_arguments,
        reason = "Retain the independently selected sampler, seed, worker and cancellation controls."
    )]
    pub fn predict_frame_with_control(
        &self,
        talker_hidden: &[f32],
        c0: i32,
        talker_codec_embd: &LinearProjection,
        params: DecoupledSamplingParams,
        seed: i64,
        subseq_base: i64,
        workers: usize,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
    ) -> io::Result<[i32; TOTAL_CODE_GROUPS]> {
        self.predict_frame_reusing(
            talker_hidden,
            c0,
            talker_codec_embd,
            params,
            seed,
            subseq_base,
            workers,
            cancel,
            &mut predictor_workspace::PredictorWorkspace::default(),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Share request-owned capacity with Talker while retaining the explicit independent sampling and cancellation inputs."
    )]
    pub(crate) fn predict_frame_reusing(
        &self,
        talker_hidden: &[f32],
        c0: i32,
        talker_codec_embd: &LinearProjection,
        params: DecoupledSamplingParams,
        seed: i64,
        subseq_base: i64,
        workers: usize,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        workspace: &mut predictor_workspace::PredictorWorkspace,
    ) -> io::Result<[i32; TOTAL_CODE_GROUPS]> {
        self.predict_frame_inner(
            talker_hidden,
            c0,
            talker_codec_embd,
            params,
            seed,
            subseq_base,
            workers,
            cancel,
            workspace,
            None::<&mut fn(crate::observation::PredictorObservation<'_>) -> io::Result<()>>,
        )
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "Preserve serving inputs while borrowing complete state for independent qualification."
    )]
    pub(crate) fn predict_frame_observed_reusing(
        &self,
        talker_hidden: &[f32],
        c0: i32,
        talker_codec_embd: &LinearProjection,
        params: DecoupledSamplingParams,
        seed: i64,
        subseq_base: i64,
        workers: usize,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        workspace: &mut predictor_workspace::PredictorWorkspace,
        observe: &mut (
                 impl FnMut(crate::observation::PredictorObservation<'_>) -> io::Result<()> + ?Sized
             ),
    ) -> io::Result<[i32; TOTAL_CODE_GROUPS]> {
        self.predict_frame_inner(
            talker_hidden,
            c0,
            talker_codec_embd,
            params,
            seed,
            subseq_base,
            workers,
            cancel,
            workspace,
            Some(observe),
        )
    }

    pub(crate) fn predict_frame_inner(
        &self,
        talker_hidden: &[f32],
        c0: i32,
        talker_codec_embd: &LinearProjection,
        params: DecoupledSamplingParams,
        seed: i64,
        subseq_base: i64,
        workers: usize,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        workspace: &mut predictor_workspace::PredictorWorkspace,
        mut observe: Option<
            &mut (impl FnMut(crate::observation::PredictorObservation<'_>) -> io::Result<()> + ?Sized),
        >,
    ) -> io::Result<[i32; TOTAL_CODE_GROUPS]> {
        with_code_predictor_scope(|| {
            self.predict_frame_inner_scoped(
                talker_hidden,
                c0,
                talker_codec_embd,
                params,
                seed,
                subseq_base,
                workers,
                cancel,
                workspace,
                observe.as_deref_mut(),
            )
        })
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Batch step-0 + g=0 prefill while preserving exact 1-position Prefill observation when observed."
    )]
    fn predict_frame_inner_scoped(
        &self,
        talker_hidden: &[f32],
        c0: i32,
        talker_codec_embd: &LinearProjection,
        params: DecoupledSamplingParams,
        seed: i64,
        subseq_base: i64,
        workers: usize,
        cancel: &mut (impl FnMut() -> io::Result<()> + ?Sized),
        workspace: &mut predictor_workspace::PredictorWorkspace,
        mut observe: Option<
            &mut (impl FnMut(crate::observation::PredictorObservation<'_>) -> io::Result<()> + ?Sized),
        >,
    ) -> io::Result<[i32; TOTAL_CODE_GROUPS]> {
        use crate::observation::PredictorObservation;

        // Clear logical state even when admission below rejects. The guard also
        // clears partial frames on cancellation, numerical errors and unwind.
        let mut frame = workspace.frame(self.layers.len())?;
        let (
            kv_caches,
            sampler_scratch,
            decoder_workspace,
            next_raw,
            prefill_in,
            prefill_cache,
            h_a,
            h_b,
            normed,
            logits,
        ) = frame.all_buffers();
        if !(1..=256).contains(&workers) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CPU worker count.",
            ));
        }
        if self.num_acoustic_codebooks != NUM_ACOUSTIC_CODEBOOKS
            || self.codec_embeddings.len() != NUM_ACOUSTIC_CODEBOOKS
            || self.lm_heads.len() != NUM_ACOUSTIC_CODEBOOKS
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CodePredictor codebook table count.",
            ));
        }
        let talker_dim = talker_hidden.len();
        if talker_codec_embd.in_dim != talker_dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "talker.codec_embd hidden size mismatch.",
            ));
        }
        let c0_usize = usize::try_from(c0).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "Negative semantic code c0.")
        })?;
        decoder_workspace::resize(next_raw, talker_dim)?;
        talker_codec_embd
            .row_into(c0_usize, next_raw)
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Semantic code c0 out of range for talker.codec_embd.",
                )
            })?;

        let mut codes = [0_i32; TOTAL_CODE_GROUPS];
        codes[0] = c0;
        let pred_dim = self.hidden_size;

        for g in 0..NUM_ACOUSTIC_CODEBOOKS {
            cancel()?;
            let hidden_row: &[f32] = if g == 0 {
                // Batch the Talker hidden row and the semantic embedding. Earlier layers
                // need both FFN outputs to build the next layer's key and value rows.
                decoder_workspace::resize(prefill_in, 2 * talker_dim)?;
                prefill_in[..talker_dim].copy_from_slice(talker_hidden);
                prefill_in[talker_dim..].copy_from_slice(next_raw);
                if let Some(proj) = &self.mtp_proj {
                    proj.forward_batch_into(prefill_in, 2, None, workers, h_a)?;
                } else {
                    decoder_workspace::resize(h_a, prefill_in.len())?;
                    h_a.copy_from_slice(prefill_in);
                }
                decoder_workspace::resize(h_b, h_a.len())?;
                for (index, (layer, kv)) in self.layers.iter().zip(kv_caches.iter_mut()).enumerate()
                {
                    cancel()?;
                    layer.forward_batch_reusing(
                        h_a,
                        2,
                        self.num_q_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        self.rope_theta,
                        self.rms_norm_eps,
                        kv,
                        None,
                        workers,
                        index + 1 == self.layers.len(),
                        decoder_workspace,
                        h_b,
                    )?;
                    std::mem::swap(h_a, h_b);
                }
                if let Some(observe_fn) = observe.as_deref_mut() {
                    let kv_width = self.num_kv_heads * self.head_dim;
                    if prefill_cache.len() != kv_caches.len() {
                        prefill_cache.clear();
                        prefill_cache.resize_with(kv_caches.len(), LayerKvCache::default);
                    }
                    for (dst, src) in prefill_cache.iter_mut().zip(kv_caches.iter()) {
                        dst.k.clear();
                        dst.k.extend_from_slice(&src.k[..kv_width]);
                        dst.v.clear();
                        dst.v.extend_from_slice(&src.v[..kv_width]);
                        dst.seq_len = 1;
                    }
                    observe_fn(PredictorObservation::Prefill {
                        cache: prefill_cache,
                    })?;
                }
                &h_a[pred_dim..2 * pred_dim]
            } else {
                self.project_in_parallel_into(next_raw, workers, h_a)?;
                decoder_workspace::resize(h_b, h_a.len())?;
                if let Some(first_kv) = kv_caches.first() {
                    prefetch_rope_step(self.head_dim, first_kv.seq_len, self.rope_theta);
                }
                for (layer, kv) in self.layers.iter().zip(kv_caches.iter_mut()) {
                    cancel()?;
                    layer.forward_step_into(
                        h_a,
                        self.num_q_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        self.rope_theta,
                        self.rms_norm_eps,
                        kv,
                        None,
                        workers,
                        decoder_workspace,
                        h_b,
                    )?;
                    std::mem::swap(h_a, h_b);
                }
                h_a.as_slice()
            };
            rms_norm_into(hidden_row, &self.norm_w, self.rms_norm_eps, normed)?;
            self.lm_heads[g].forward_vec_into(normed, None, None, workers, logits)?;
            if let Some(observe_fn) = observe.as_deref_mut() {
                observe_fn(PredictorObservation::Logits {
                    codebook: g,
                    hidden: normed,
                    logits,
                    cache: kv_caches,
                })?;
            }
            cancel()?;
            let sampled_idx = sampling::sample_top_k_p_with_scratch(
                logits,
                sampling::SampleTopKPParams {
                    temperature: params.subtalker_temperature,
                    top_k: params.subtalker_top_k,
                    top_p: params.subtalker_top_p,
                    repetition_penalty: 1.0,
                    seed,
                    philox_subseq: subseq_base
                        .wrapping_add(1)
                        .wrapping_add(i64::try_from(g).unwrap_or(0)),
                },
                &[],
                sampler_scratch,
                None,
            )
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "Acoustic code sampling failed.")
            })?;
            codes[g + 1] = i32::try_from(sampled_idx).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "Invalid sampled acoustic code.")
            })?;
            if let Some(observe_fn) = observe.as_deref_mut() {
                observe_fn(PredictorObservation::Decision {
                    codebook: g,
                    token: codes[g + 1],
                })?;
            }

            if g + 1 < NUM_ACOUSTIC_CODEBOOKS {
                self.codec_embeddings[g]
                    .row_into(sampled_idx, next_raw)
                    .map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Acoustic code index exceeds embedding table.",
                        )
                    })?;
            }
        }
        Ok(codes)
    }
}

#[cfg(test)]
mod tests {
    use fearless_simd::SimdBase;

    use super::{
        CodePredictorModel, DecoupledSamplingParams, LayerKvCache, LinearProjection,
        LoraProjectionPatch, NUM_ACOUSTIC_CODEBOOKS, QwenDecoderLayer, WeightQuantization,
        is_talker_ternary_eligible, repack_pq2_to_ptq1, sylvester_walsh_hadamard_in_place,
        validate_talker_ternary_policy,
    };

    #[test]
    fn walsh_hadamard_is_involutory_and_pq2_ptq1_repack_is_bit_exact() -> std::io::Result<()> {
        let original = vec![0.5_f32, -1.25, 2.0, 0.75, -0.5, 1.5, -2.25, 0.125];
        let mut buf = original.clone();
        sylvester_walsh_hadamard_in_place(&mut buf)?;
        sylvester_walsh_hadamard_in_place(&mut buf)?;
        for (a, b) in original.iter().zip(buf.iter()) {
            assert!((a - b).abs() < 1e-6, "a={a} b={b}");
        }

        // 8 weights, group_size = 8, 2 output rows
        // Row 0 trits: [-1, 0, +1, +1, 0, -1, +1, 0] -> codes [0, 1, 2, 2], [1, 0, 2, 1]
        let b0 = (1_u8 << 2) | (2_u8 << 4) | (2_u8 << 6);
        let b1 = 1_u8 | (2_u8 << 4) | (1_u8 << 6);
        let pq2 = WeightQuantization::PQ2_0 {
            group_size: 8,
            scales: vec![0.5, 0.25],
            packed_trits: vec![b0, b1, b1, b0],
            hadamard_block: 8,
            signs: vec![1, -1, 1, 1, -1, 1, -1, 1],
        };
        let ptq1 = repack_pq2_to_ptq1(&pq2)?;

        let proj_pq2 = LinearProjection::new(
            "talker.blk.0.attn_q.weight",
            8,
            2,
            pq2,
            Some(vec![0.1, -0.1]),
        )?;
        let proj_ptq1 = LinearProjection::new(
            "talker.blk.0.attn_q.weight",
            8,
            2,
            ptq1,
            Some(vec![0.1, -0.1]),
        )?;
        let out_pq2 = proj_pq2.forward_vec(&original, None)?;
        let out_ptq1 = proj_ptq1.forward_vec(&original, None)?;
        assert_eq!(
            out_pq2, out_ptq1,
            "PTQ1_0 repack must be bit-exact with PQ2_0"
        );

        // Exercise 16-element SIMD group loops (group_size = 32, in_dim = 64, 2 output rows).
        let input64: Vec<f32> = (0_u8..64).map(|i| (f32::from(i) - 31.5) * 0.0625).collect();
        let packed64: Vec<u8> = (0_u8..32)
            .map(|i| {
                let c0 = i % 3;
                let c1 = (i + 1) % 3;
                let c2 = (i + 2) % 3;
                let c3 = (i * 2) % 3;
                c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)
            })
            .collect();
        let signs64: Vec<i8> = (0_u8..64)
            .map(|i| if i.is_multiple_of(2) { 1 } else { -1 })
            .collect();
        let pq2_64 = WeightQuantization::PQ2_0 {
            group_size: 32,
            scales: vec![0.375, -0.625, 0.5, 0.25],
            packed_trits: packed64,
            hadamard_block: 16,
            signs: signs64,
        };
        let ptq1_64 = repack_pq2_to_ptq1(&pq2_64)?;
        let proj_pq2_64 = LinearProjection::new(
            "talker.blk.0.attn_k.weight",
            64,
            2,
            pq2_64,
            Some(vec![0.125, -0.25]),
        )?;
        let proj_ptq1_64 = LinearProjection::new(
            "talker.blk.0.attn_k.weight",
            64,
            2,
            ptq1_64,
            Some(vec![0.125, -0.25]),
        )?;
        assert_eq!(
            proj_pq2_64.forward_vec(&input64, None)?,
            proj_ptq1_64.forward_vec(&input64, None)?,
            "16-wide SIMD PTQ1_0 and PQ2_0 kernels must be bit-identical"
        );
        Ok(())
    }

    #[test]
    fn ternary_policy_admits_only_talker_block_projections() {
        let dummy_pq2 = WeightQuantization::PQ2_0 {
            group_size: 8,
            scales: vec![1.0],
            packed_trits: vec![0, 0],
            hadamard_block: 8,
            signs: vec![1; 8],
        };
        assert!(is_talker_ternary_eligible("talker.blk.0.attn_q.weight"));
        assert!(is_talker_ternary_eligible("talker.blk.27.ffn_down.weight"));
        assert!(
            validate_talker_ternary_policy("talker.blk.12.attn_output.weight", &dummy_pq2).is_ok()
        );

        for forbidden in [
            "talker.text_embd.weight",
            "talker.codec_embd.weight",
            "talker.text_proj.fc1.weight",
            "talker.codec_head.weight",
            "code_pred.blk.0.attn_q.weight",
            "code_pred.lm_head.0.weight",
            "tok_dec.pre_conv.weight",
            "spk_enc.conv0.weight",
        ] {
            assert!(!is_talker_ternary_eligible(forbidden));
            assert!(validate_talker_ternary_policy(forbidden, &dummy_pq2).is_err());
        }
    }

    #[test]
    fn lora_overlay_preserves_zero_scale_bit_identity_and_applies_nonzero_delta()
    -> std::io::Result<()> {
        let proj = LinearProjection::new(
            "talker.blk.0.attn_q.weight",
            4,
            2,
            WeightQuantization::F32(vec![
                0.5, -0.25, 0.1, 0.2, // row 0
                -0.1, 0.4, 0.3, -0.5, // row 1
            ]),
            Some(vec![0.05, -0.05]),
        )?;
        let x = [1.0_f32, -0.5, 0.25, 0.75];
        let base_out = proj.forward_vec(&x, None)?;

        let mut patch = LoraProjectionPatch::dense(
            4,
            2,
            2,
            2.0,
            0.0,
            vec![0.3, -0.2, 0.4, 0.1, -0.5, 0.2, 0.1, 0.3],
            vec![0.2, -0.4, 0.5, 0.1],
        )?;
        let zero_out = proj.forward_vec(&x, Some(&patch))?;
        assert_eq!(
            base_out, zero_out,
            "Loaded-at-zero LoRA must be 0-ULP identical"
        );

        patch.scale = 1.0;
        let active_out = proj.forward_vec(&x, Some(&patch))?;
        assert_ne!(base_out, active_out);

        let sparse = LoraProjectionPatch::sparse(
            4,
            2,
            2,
            2.0,
            1.0,
            vec![
                super::SparseLoraRow {
                    indices: vec![0, 1, 2, 3],
                    values: vec![0.3, -0.2, 0.4, 0.1],
                },
                super::SparseLoraRow {
                    indices: vec![0, 1, 2, 3],
                    values: vec![-0.5, 0.2, 0.1, 0.3],
                },
            ],
            vec![0.2, -0.4, 0.5, 0.1],
        )?;
        let sparse_out = proj.forward_vec(&x, Some(&sparse))?;
        for (d, s) in active_out.iter().zip(&sparse_out) {
            assert!((d - s).abs() < 1e-6, "dense={d} sparse={s}");
        }

        // Nonfinite overflow rejects without partial mutation of output.
        let overflow = LoraProjectionPatch::dense(
            4,
            2,
            1,
            1.0,
            1.0,
            vec![1.0, 1.0, 1.0, 1.0],
            vec![1.0, f32::MAX],
        )?;
        let mut staged_out = [1.0_f32, f32::MAX];
        let snapshot = staged_out;
        let mut scratch = super::LoraScratch::default();
        assert!(
            overflow
                .apply_with_scratch(&x, &mut staged_out, &mut scratch)
                .is_err()
        );
        assert_eq!(staged_out, snapshot);
        Ok(())
    }

    fn code_predictor_fixture() -> std::io::Result<CodePredictorModel> {
        let hidden = 4_usize;
        let vocab = 8_usize;
        let make_proj =
            |name: &str, in_d: usize, out_d: usize| -> std::io::Result<LinearProjection> {
                LinearProjection::new(
                    name,
                    in_d,
                    out_d,
                    WeightQuantization::F32(vec![0.05; out_d * in_d]),
                    None,
                )
            };
        let layer = QwenDecoderLayer {
            attn_norm_w: vec![1.0; hidden],
            q_proj: make_proj("code_pred.blk.0.attn_q.weight", hidden, hidden)?,
            k_proj: make_proj("code_pred.blk.0.attn_k.weight", hidden, hidden)?,
            v_proj: make_proj("code_pred.blk.0.attn_v.weight", hidden, hidden)?,
            o_proj: make_proj("code_pred.blk.0.attn_output.weight", hidden, hidden)?,
            q_norm_w: vec![1.0; 2],
            k_norm_w: vec![1.0; 2],
            ffn_norm_w: vec![1.0; hidden],
            gate_proj: make_proj("code_pred.blk.0.ffn_gate.weight", hidden, hidden * 2)?,
            up_proj: make_proj("code_pred.blk.0.ffn_up.weight", hidden, hidden * 2)?,
            down_proj: make_proj("code_pred.blk.0.ffn_down.weight", hidden * 2, hidden)?,
        };
        let mut lm_heads = Vec::with_capacity(NUM_ACOUSTIC_CODEBOOKS);
        for g in 0..NUM_ACOUSTIC_CODEBOOKS {
            lm_heads.push(make_proj(
                &format!("code_pred.lm_head.{g}.weight"),
                hidden,
                vocab,
            )?);
        }
        let mut codec_embeddings = Vec::with_capacity(NUM_ACOUSTIC_CODEBOOKS);
        for g in 0..NUM_ACOUSTIC_CODEBOOKS {
            codec_embeddings.push(LinearProjection::new(
                &format!("code_pred.codec_embd.{g}.weight"),
                hidden,
                vocab,
                WeightQuantization::F32(vec![0.1; vocab * hidden]),
                None,
            )?);
        }
        Ok(CodePredictorModel {
            hidden_size: hidden,
            num_q_heads: 2,
            num_kv_heads: 2,
            head_dim: 2,
            vocab_size: vocab,
            num_acoustic_codebooks: NUM_ACOUSTIC_CODEBOOKS,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            mtp_proj: None,
            layers: vec![layer],
            norm_w: vec![1.0; hidden],
            codec_embeddings,
            lm_heads,
        })
    }

    #[test]
    fn predictor_batched_prefill_matches_two_sequential_positions_across_layers()
    -> std::io::Result<()> {
        use crate::observation::PredictorObservation;

        let mut model = code_predictor_fixture()?;
        model.layers.push(model.layers[0].clone());
        // Make the first layer's FFN change the input to the second layer's KV projections.
        model.layers[0].down_proj.bias = Some(vec![-0.75, 0.5, 0.25, -0.375]);
        let talker_hidden = [0.1, -0.2, 0.3, 0.4];
        let semantic_row = [0.125, 0.25, -0.125, 0.375];
        let embeddings = LinearProjection::new(
            "talker.codec_embd.weight",
            model.hidden_size,
            model.vocab_size,
            WeightQuantization::F32(semantic_row.repeat(model.vocab_size)),
            None,
        )?;

        let mut expected_cache = vec![LayerKvCache::default(); model.layers.len()];
        let mut expected_prefill = Vec::new();
        let mut expected_hidden = Vec::new();
        for (position, input) in [talker_hidden, semantic_row].into_iter().enumerate() {
            expected_hidden = input.to_vec();
            for (layer, cache) in model.layers.iter().zip(&mut expected_cache) {
                expected_hidden = layer.forward_step_parallel(
                    &expected_hidden,
                    model.num_q_heads,
                    model.num_kv_heads,
                    model.head_dim,
                    model.rope_theta,
                    model.rms_norm_eps,
                    cache,
                    None,
                    1,
                )?;
            }
            if position == 0 {
                expected_prefill.clone_from(&expected_cache);
            }
        }
        let mut expected_normed = Vec::new();
        super::rms_norm_into(
            &expected_hidden,
            &model.norm_w,
            model.rms_norm_eps,
            &mut expected_normed,
        )?;
        let expected_logits = model.lm_heads[0].forward_vec(&expected_normed, None)?;
        let assert_cache = |actual: &[LayerKvCache], expected: &[LayerKvCache]| {
            assert_eq!(actual.len(), expected.len());
            for (layer, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert_eq!(actual.seq_len, expected.seq_len, "layer {layer}");
                assert_eq!(actual.k, expected.k, "key rows for layer {layer}");
                assert_eq!(actual.v, expected.v, "value rows for layer {layer}");
            }
        };
        let assert_close = |actual: &[f32], expected: &[f32]| {
            assert_eq!(actual.len(), expected.len());
            for (&actual, &expected) in actual.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
            }
        };

        let mut observations = 0;
        let _ = model.predict_frame_observed_reusing(
            &talker_hidden,
            3,
            &embeddings,
            DecoupledSamplingParams::base_clone(),
            42,
            100,
            1,
            &mut || Ok(()),
            &mut super::predictor_workspace::PredictorWorkspace::default(),
            &mut |event| {
                match event {
                    PredictorObservation::Prefill { cache } => {
                        assert_cache(cache, &expected_prefill);
                        observations += 1;
                    }
                    PredictorObservation::Logits {
                        codebook: 0,
                        hidden,
                        logits,
                        cache,
                    } => {
                        assert_cache(cache, &expected_cache);
                        assert_close(hidden, &expected_normed);
                        assert_close(logits, &expected_logits);
                        observations += 1;
                    }
                    _ => {}
                }
                Ok(())
            },
        )?;
        assert_eq!(observations, 2);
        Ok(())
    }

    #[test]
    fn decoder_kv_failed_step_restores_complete_state_and_fresh_replay() -> std::io::Result<()> {
        let model = code_predictor_fixture()?;
        let layer = &model.layers[0];
        let step = |layer: &QwenDecoderLayer, cache: &mut LayerKvCache, workers| {
            layer.forward_step_parallel(&[0.2; 4], 2, 2, 2, 1_000_000.0, 1e-6, cache, None, workers)
        };
        let bits = |cache: &LayerKvCache| (cache.seq_len, cache.k.clone(), cache.v.clone());
        let mut before = LayerKvCache::default();
        let _ = step(layer, &mut before, 1)?;
        let mut expected = before.clone();
        let expected_output = step(layer, &mut expected, 1)?;
        for workers in [1, 3] {
            for fault in 0..7 {
                let mut failed = layer.clone();
                let projection = match fault {
                    0 => &mut failed.o_proj,
                    1 => &mut failed.gate_proj,
                    2 => &mut failed.up_proj,
                    _ => &mut failed.down_proj,
                };
                if fault >= 5 {
                    projection.bias = Some(vec![0.0; if fault == 5 { 1 } else { 5 }]);
                } else if let WeightQuantization::F32(weights) = &mut projection.weight {
                    if fault == 4 {
                        weights.fill(f32::NAN);
                    } else {
                        let _ = weights.pop();
                    }
                }
                let mut cache = before.clone();
                assert!(step(&failed, &mut cache, workers).is_err(), "fault {fault}");
                assert_eq!(bits(&cache), bits(&before), "fault {fault}");
                let output = step(layer, &mut cache, workers)?;
                assert_eq!(bits(&cache), bits(&expected));
                assert_eq!(
                    output.iter().map(|n| n.to_bits()).collect::<Vec<_>>(),
                    expected_output
                        .iter()
                        .map(|n| n.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn decoder_kv_invalid_geometry_and_cache_reject_before_mutation() -> std::io::Result<()> {
        let model = code_predictor_fixture()?;
        let layer = &model.layers[0];
        for (heads, kv_heads, dimension) in [
            (0, 2, 2),
            (2, 0, 2),
            (2, 2, 0),
            (2, 2, 3),
            (usize::MAX, 2, 2),
            (4, 2, 2),
        ] {
            let mut cache = LayerKvCache::default();
            assert!(
                layer
                    .forward_step(
                        &[0.2; 4],
                        heads,
                        kv_heads,
                        dimension,
                        1_000_000.0,
                        1e-6,
                        &mut cache,
                        None
                    )
                    .is_err()
            );
            assert!(cache.k.is_empty() && cache.v.is_empty());
            assert_eq!(cache.seq_len, 0);
        }
        let mut cache = LayerKvCache {
            k: vec![0x8000],
            v: vec![0x3800],
            seq_len: 1,
        };
        assert!(
            layer
                .forward_step(&[0.2; 4], 2, 2, 2, 1_000_000.0, 1e-6, &mut cache, None)
                .is_err()
        );
        assert_eq!(cache.k, [0x8000_u16]);
        assert_eq!(cache.v, [0x3800_u16]);
        assert_eq!(cache.seq_len, 1);
        Ok(())
    }

    #[test]
    fn batched_prefill_matches_sequential_steps_and_final_ffn_last_row() -> std::io::Result<()> {
        let model = code_predictor_fixture()?;
        let layer = &model.layers[0];
        let inputs = [
            0.1_f32, -0.2, 0.3, 0.4, -0.5, 0.25, 0.15, -0.35, 0.2, 0.6, -0.1, 0.05,
        ];
        let seq_len = 3_usize;
        let mut seq_kv = LayerKvCache::default();
        let mut seq_out = Vec::with_capacity(inputs.len());
        for t in 0..seq_len {
            let step = layer.forward_step_parallel(
                &inputs[t * 4..(t + 1) * 4],
                2,
                2,
                2,
                1_000_000.0,
                1e-6,
                &mut seq_kv,
                None,
                3,
            )?;
            seq_out.extend_from_slice(&step);
        }

        let mut batch_kv = LayerKvCache::default();
        let mut batch_out = Vec::new();
        layer.forward_batch_into(
            &inputs,
            seq_len,
            2,
            2,
            2,
            1_000_000.0,
            1e-6,
            &mut batch_kv,
            None,
            3,
            false,
            &mut batch_out,
        )?;
        assert_eq!(batch_kv.seq_len, seq_kv.seq_len);
        assert_eq!(batch_kv.k, seq_kv.k);
        assert_eq!(batch_kv.v, seq_kv.v);
        for (a, b) in batch_out.iter().zip(&seq_out) {
            assert!((a - b).abs() < 1e-5, "batch={a} vs seq={b}");
        }

        let mut sliced_kv = LayerKvCache::default();
        let mut sliced_out = Vec::new();
        layer.forward_batch_into(
            &inputs,
            seq_len,
            2,
            2,
            2,
            1_000_000.0,
            1e-6,
            &mut sliced_kv,
            None,
            3,
            true,
            &mut sliced_out,
        )?;
        let last_start = (seq_len - 1) * 4;
        for (a, b) in sliced_out[last_start..].iter().zip(&seq_out[last_start..]) {
            assert!((a - b).abs() < 1e-5, "last-row batch={a} vs seq={b}");
        }
        Ok(())
    }

    #[test]
    fn code_predictor_preserves_semantic_code_and_emits_valid_acoustic_codes() -> std::io::Result<()>
    {
        let hidden = 4;
        let vocab = 8;
        let cp = code_predictor_fixture()?;
        let talker_embd = LinearProjection::new(
            "talker.codec_embd.weight",
            hidden,
            vocab,
            WeightQuantization::F32(vec![0.2_f32; vocab * hidden]),
            None,
        )?;
        let codes = cp.predict_frame(
            &[0.1, -0.2, 0.3, 0.4],
            3,
            &talker_embd,
            DecoupledSamplingParams::base_clone(),
            42,
            100,
        )?;
        assert_eq!(codes[0], 3);
        assert!(codes.iter().all(|&c| (0..8).contains(&c)));
        Ok(())
    }

    #[test]
    fn predictor_workers_preserve_codes_and_cancellation_reaches_inner_layers()
    -> std::io::Result<()> {
        let cp = code_predictor_fixture()?;
        let talker_embd = LinearProjection::new(
            "talker.codec_embd.weight",
            4,
            8,
            WeightQuantization::F32(vec![0.2_f32; 8 * 4]),
            None,
        )?;
        let codes = cp.predict_frame(
            &[0.1, -0.2, 0.3, 0.4],
            3,
            &talker_embd,
            DecoupledSamplingParams::base_clone(),
            42,
            100,
        )?;
        let parallel = cp.predict_frame_with_control(
            &[0.1, -0.2, 0.3, 0.4],
            3,
            &talker_embd,
            DecoupledSamplingParams::base_clone(),
            42,
            100,
            4,
            &mut || Ok(()),
        )?;
        assert_eq!(codes, parallel);
        let mut polls = 0;
        let cancelled = cp.predict_frame_with_control(
            &[0.1, -0.2, 0.3, 0.4],
            3,
            &talker_embd,
            DecoupledSamplingParams::base_clone(),
            42,
            100,
            1,
            &mut || {
                polls += 1;
                if polls == 4 {
                    Err(std::io::Error::new(
                        std::io::ErrorKind::Interrupted,
                        "cancelled",
                    ))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(polls, 4);
        assert!(cancelled.is_err_and(|error| error.kind() == std::io::ErrorKind::Interrupted));

        Ok(())
    }

    #[test]
    fn predictor_workspace_matches_fresh_frames_after_edits_cancellation_errors_and_unwind()
    -> std::io::Result<()> {
        let mut model = code_predictor_fixture()?;
        let embeddings = LinearProjection::new(
            "talker.codec_embd.weight",
            4,
            8,
            WeightQuantization::F32(vec![0.2; 8 * 4]),
            None,
        )?;
        let mut workspace = super::predictor_workspace::PredictorWorkspace::default();
        let input = [0.1, -0.2, 0.3, 0.4];
        fn run(
            model: &CodePredictorModel,
            hidden: &[f32],
            code: i32,
            sequence: i64,
            embeddings: &LinearProjection,
            workspace: &mut super::predictor_workspace::PredictorWorkspace,
            cancel: &mut (impl FnMut() -> std::io::Result<()> + ?Sized),
        ) -> std::io::Result<[i32; super::TOTAL_CODE_GROUPS]> {
            model.predict_frame_reusing(
                hidden,
                code,
                embeddings,
                DecoupledSamplingParams::base_clone(),
                42,
                sequence,
                3,
                cancel,
                workspace,
            )
        }
        let expected = model.predict_frame(
            &input,
            3,
            &embeddings,
            DecoupledSamplingParams::base_clone(),
            42,
            100,
        )?;
        for (hidden, code, sequence) in [
            (input, 3, 100),
            ([0.4, 0.3, -0.2, 0.1], 7, 132),
            (input, 3, 100),
        ] {
            let fresh = model.predict_frame(
                &hidden,
                code,
                &embeddings,
                DecoupledSamplingParams::base_clone(),
                42,
                sequence,
            )?;
            assert_eq!(
                run(
                    &model,
                    &hidden,
                    code,
                    sequence,
                    &embeddings,
                    &mut workspace,
                    &mut || Ok(()),
                )?,
                fresh
            );
        }
        let mut polls = 0;
        let interrupted = run(
            &model,
            &input,
            3,
            100,
            &embeddings,
            &mut workspace,
            &mut || {
                polls += 1;
                if polls == 8 {
                    Err(std::io::Error::from(std::io::ErrorKind::Interrupted))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(polls, 8);
        assert!(interrupted.is_err_and(|error| error.kind() == std::io::ErrorKind::Interrupted));
        assert_eq!(
            run(
                &model,
                &input,
                3,
                100,
                &embeddings,
                &mut workspace,
                &mut || Ok(()),
            )?,
            expected
        );
        model.lm_heads[4].bias = Some(Vec::new());
        assert!(
            run(
                &model,
                &input,
                3,
                100,
                &embeddings,
                &mut workspace,
                &mut || Ok(()),
            )
            .is_err()
        );
        model.lm_heads[4].bias = None;
        assert_eq!(
            run(
                &model,
                &input,
                3,
                100,
                &embeddings,
                &mut workspace,
                &mut || Ok(()),
            )?,
            expected
        );
        polls = 0;
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(
                &model,
                &input,
                3,
                100,
                &embeddings,
                &mut workspace,
                &mut || {
                    polls += 1;
                    if polls == 8 {
                        std::panic::resume_unwind(Box::new("injected acoustic frame fault"));
                    }
                    Ok(())
                },
            )
        }));
        assert!(unwound.is_err());
        assert_eq!(polls, 8);
        assert_eq!(
            run(
                &model,
                &input,
                3,
                100,
                &embeddings,
                &mut workspace,
                &mut || Ok(()),
            )?,
            expected
        );
        Ok(())
    }

    #[test]
    fn stream_chunk_config_and_parallel_projection_match_sequential() -> std::io::Result<()> {
        assert_eq!(
            [0, 1, 2, 3, 4].map(super::stream_chunk_frames),
            [1, 2, 4, 8, 8]
        );

        let proj_par = LinearProjection::new(
            "talker.blk.0.attn_q.weight",
            4,
            8,
            WeightQuantization::F32(
                (0..32)
                    .map(|i| f32::from(u8::try_from(i).unwrap_or(0)) * 0.1)
                    .collect(),
            ),
            Some(vec![0.05; 8]),
        )?;
        let x4 = [0.25_f32, -0.5, 0.75, 1.0];
        assert_eq!(
            proj_par.forward_vec(&x4, None)?,
            proj_par.forward_vec_parallel(&x4, None, 4)?
        );

        let q8_proj = LinearProjection::new(
            "code_pred.blk.0.attn_q.weight",
            32,
            2,
            WeightQuantization::Q8_0 {
                blocks: vec![
                    super::Q8Block {
                        scale: 0.25,
                        quants: [2_i8; 32],
                    },
                    super::Q8Block {
                        scale: -0.5,
                        quants: [-1_i8; 32],
                    },
                ],
            },
            None,
        )?;
        let q8_out = q8_proj.forward_vec(&[0.5_f32; 32], None)?;
        assert!((q8_out[0] - 8.0_f32).abs() < 1e-6);
        assert!((q8_out[1] - 8.0_f32).abs() < 1e-6);

        let mut in_place = x4;
        let out_of_place = super::rms_norm(&x4, &[1.0, 0.5, 1.5, 2.0], 1e-6)?;
        super::rms_norm_in_place(&mut in_place, &[1.0, 0.5, 1.5, 2.0], 1e-6)?;
        assert_eq!(out_of_place.as_slice(), in_place.as_slice());
        Ok(())
    }

    #[test]
    fn exp_f32x4_matches_scalar_exp_within_two_ulp_and_exact_zero() {
        let level = super::Level::new();
        let mut max_ulp = 0_u32;
        let mut samples = Vec::with_capacity(4096);
        samples.extend_from_slice(&[
            0.0_f32,
            -0.0,
            -1e-7,
            -0.346_573_6,
            -1.0,
            -20.0,
            -87.3,
            -88.0,
            -120.0,
        ]);
        for i in 0..4000_u32 {
            let x = -87.3_f32 * (f32::from(u16::try_from(i).unwrap_or(0)) / 4000.0_f32);
            samples.push(x);
        }
        for chunk in samples.chunks_exact(4) {
            let got: [f32; 4] = super::dispatch!(level, simd => {
                let v = super::f32x4::from_slice(simd, chunk);
                super::exp_f32x4(simd, v).into()
            });
            for (&x, &g) in chunk.iter().zip(&got) {
                if x == 0.0 {
                    assert_eq!(g.to_bits(), 1.0_f32.to_bits());
                } else if x < -87.336_54 {
                    assert_eq!(g.to_bits(), 0.0_f32.to_bits());
                } else {
                    let want = x.exp();
                    let ulp = g.to_bits().abs_diff(want.to_bits());
                    max_ulp = max_ulp.max(ulp);
                    assert!(ulp <= 2, "x={x} got={g} want={want} ulp={ulp}");
                }
            }
        }
        assert!(max_ulp <= 2);
    }

    #[test]
    fn attend_query_f16_parallel_matches_sequential_across_gqa_ratios() -> std::io::Result<()> {
        let level = super::Level::new();
        let head_dim = 64_usize;
        let total_seq = 97_usize;
        let num_kv_heads = 4_usize;
        for gqa_ratio in [1_usize, 2, 4, 8] {
            let num_q_heads = num_kv_heads * gqa_ratio;
            let kv_stride = num_kv_heads * head_dim;
            let scale = 1.0_f32 / super::usize_to_f32(head_dim).sqrt();
            let q: Vec<f32> = (0..num_q_heads * head_dim)
                .map(|i| {
                    let v = i32::try_from((i * 17 + 5) % 29).unwrap_or(0) - 14;
                    f32::from(i8::try_from(v).unwrap_or(0)) * 0.05
                })
                .collect();
            let mut k_f16 = vec![0_u16; total_seq * kv_stride];
            let mut v_f16 = vec![0_u16; total_seq * kv_stride];
            let k_f32: Vec<f32> = (0..total_seq * kv_stride)
                .map(|i| {
                    let v = i32::try_from((i * 13 + 3) % 23).unwrap_or(0) - 11;
                    f32::from(i8::try_from(v).unwrap_or(0)) * 0.0625
                })
                .collect();
            let v_f32: Vec<f32> = (0..total_seq * kv_stride)
                .map(|i| {
                    let v = i32::try_from((i * 19 + 7) % 31).unwrap_or(0) - 15;
                    f32::from(i8::try_from(v).unwrap_or(0)) * 0.03125
                })
                .collect();
            assert!(super::narrow_f32_slice(&k_f32, &mut k_f16));
            assert!(super::narrow_f32_slice(&v_f32, &mut v_f16));
            let kv = LayerKvCache {
                k: k_f16,
                v: v_f16,
                seq_len: total_seq,
            };

            let mut scores = Vec::new();
            let mut seq_out = vec![0.0_f32; num_q_heads * head_dim];
            super::attend_query_f16(
                level,
                &q,
                &kv,
                total_seq,
                kv_stride,
                num_q_heads,
                num_kv_heads,
                head_dim,
                gqa_ratio,
                scale,
                &mut scores,
                &mut seq_out,
                1,
            )?;

            let mut par_out = vec![f32::NAN; num_q_heads * head_dim];
            super::attend_query_f16(
                level,
                &q,
                &kv,
                total_seq,
                kv_stride,
                num_q_heads,
                num_kv_heads,
                head_dim,
                gqa_ratio,
                scale,
                &mut scores,
                &mut par_out,
                4,
            )?;

            assert_eq!(
                par_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                seq_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "parallel vs sequential mismatch for gqa_ratio={gqa_ratio}"
            );

            // Check numerical accuracy against exact scalar f32::exp reference.
            for qh in 0..num_q_heads {
                let kvh = qh / gqa_ratio;
                let q_vec = &q[qh * head_dim..(qh + 1) * head_dim];
                let mut ref_scores = Vec::with_capacity(total_seq);
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..total_seq {
                    let mut kw = vec![0.0_f32; head_dim];
                    super::widen_f16_slice(
                        &kv.k[t * kv_stride + kvh * head_dim..t * kv_stride + (kvh + 1) * head_dim],
                        &mut kw,
                    );
                    let s = q_vec.iter().zip(&kw).map(|(a, b)| a * b).sum::<f32>() * scale;
                    max_s = max_s.max(s);
                    ref_scores.push(s);
                }
                let mut sum = 0.0_f32;
                for s in &mut ref_scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                let inv = 1.0_f32 / sum.max(1e-12_f32);
                let mut ref_out = vec![0.0_f32; head_dim];
                for (t, &p) in ref_scores.iter().enumerate() {
                    let mut vw = vec![0.0_f32; head_dim];
                    super::widen_f16_slice(
                        &kv.v[t * kv_stride + kvh * head_dim..t * kv_stride + (kvh + 1) * head_dim],
                        &mut vw,
                    );
                    for (dst, &val) in ref_out.iter_mut().zip(&vw) {
                        *dst += (p * inv) * val;
                    }
                }
                for (got, want) in par_out[qh * head_dim..(qh + 1) * head_dim]
                    .iter()
                    .zip(&ref_out)
                {
                    assert!(
                        (got - want).abs() < 1e-5,
                        "gqa={gqa_ratio} qh={qh} got={got} want={want}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn predictor_workspace_reuses_buffers_across_multiple_frames_without_reallocating()
    -> std::io::Result<()> {
        let model = code_predictor_fixture()?;
        let embeddings = LinearProjection::new(
            "talker.codec_embd.weight",
            4,
            8,
            WeightQuantization::F32(vec![0.2; 8 * 4]),
            None,
        )?;
        let mut workspace = super::predictor_workspace::PredictorWorkspace::default();
        let input = [0.1, -0.2, 0.3, 0.4];

        let first = model.predict_frame_reusing(
            &input,
            3,
            &embeddings,
            DecoupledSamplingParams::base_clone(),
            42,
            100,
            2,
            &mut || Ok(()),
            &mut workspace,
        )?;
        let mut frame_ptrs = {
            let mut f = workspace.frame(model.layers.len())?;
            let (layers, _, decoder, next_raw, h_a, h_b, normed, logits) = f.buffers();
            let layer0 = (layers[0].k.as_ptr(), layers[0].k.capacity());
            let dec = (decoder.q.as_ptr(), decoder.q.capacity());
            let mut ptrs = [
                (next_raw.as_ptr(), next_raw.capacity()),
                (h_a.as_ptr(), h_a.capacity()),
                (h_b.as_ptr(), h_b.capacity()),
                (normed.as_ptr(), normed.capacity()),
                (logits.as_ptr(), logits.capacity()),
            ];
            if ptrs[1] > ptrs[2] {
                ptrs.swap(1, 2);
            }
            assert!(ptrs.iter().all(|&(_, cap)| cap > 0));
            (layer0, dec, ptrs)
        };

        for frame_idx in 1..4_i64 {
            let out = model.predict_frame_reusing(
                &input,
                3,
                &embeddings,
                DecoupledSamplingParams::base_clone(),
                42,
                100 + frame_idx,
                2,
                &mut || Ok(()),
                &mut workspace,
            )?;
            let fresh = model.predict_frame_with_control(
                &input,
                3,
                &embeddings,
                DecoupledSamplingParams::base_clone(),
                42,
                100 + frame_idx,
                2,
                &mut || Ok(()),
            )?;
            assert_eq!(out, fresh);
            let mut f = workspace.frame(model.layers.len())?;
            let (layers, _, decoder, next_raw, h_a, h_b, normed, logits) = f.buffers();
            assert_eq!((layers[0].k.as_ptr(), layers[0].k.capacity()), frame_ptrs.0);
            assert_eq!((decoder.q.as_ptr(), decoder.q.capacity()), frame_ptrs.1);
            let mut current_ptrs = [
                (next_raw.as_ptr(), next_raw.capacity()),
                (h_a.as_ptr(), h_a.capacity()),
                (h_b.as_ptr(), h_b.capacity()),
                (normed.as_ptr(), normed.capacity()),
                (logits.as_ptr(), logits.capacity()),
            ];
            if current_ptrs[1] > current_ptrs[2] {
                current_ptrs.swap(1, 2);
            }
            assert_eq!(current_ptrs, frame_ptrs.2);
            frame_ptrs.2 = current_ptrs;
        }
        assert_eq!(first[0], 3);

        // Verify observed vs unobserved 2-token batched prefill emits exact 1-pos Prefill and identical codes.
        let mut obs_prefill_lens = Vec::new();
        let observed_codes = model.predict_frame_observed_reusing(
            &input,
            3,
            &embeddings,
            DecoupledSamplingParams::base_clone(),
            42,
            100,
            2,
            &mut || Ok(()),
            &mut workspace,
            &mut |event| {
                if let crate::observation::PredictorObservation::Prefill { cache } = event {
                    obs_prefill_lens
                        .extend(cache.iter().map(|c| (c.seq_len, c.k.len(), c.v.len())));
                }
                Ok(())
            },
        )?;
        assert_eq!(observed_codes, first);
        assert_eq!(
            obs_prefill_lens,
            vec![
                (
                    1,
                    model.num_kv_heads * model.head_dim,
                    model.num_kv_heads * model.head_dim
                );
                model.layers.len()
            ]
        );
        Ok(())
    }

    #[test]
    fn swiglu_in_place_and_parallel_match_scalar_and_preserve_nonfinite_edge_cases() {
        let scalar_swiglu = |gate: &mut [f32], up: &[f32]| {
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                let silu = *g / (1.0_f32 + (-*g).exp());
                *g = silu * u;
            }
        };

        for len in [0_usize, 1, 3, 4, 5, 7, 15, 64, 4095, 4096, 4097, 8195] {
            let gate_init: Vec<f32> = (0..len)
                .map(|i| {
                    let centered = i32::try_from(i % 241).unwrap_or(0) - 120;
                    f32::from(i16::try_from(centered).unwrap_or(0)) * 0.125
                })
                .collect();
            let up: Vec<f32> = (0..len)
                .map(|i| {
                    let centered = i32::try_from((i * 7 + 3) % 101).unwrap_or(0) - 50;
                    f32::from(i16::try_from(centered).unwrap_or(0)) * 0.05
                })
                .collect();

            let mut expected = gate_init.clone();
            scalar_swiglu(&mut expected, &up);

            let mut actual = gate_init.clone();
            super::swiglu_in_place(&mut actual, &up);

            let mut parallel = gate_init;
            super::swiglu_in_place_parallel(&mut parallel, &up, 4);

            for (idx, ((&want, &got), &par)) in
                expected.iter().zip(&actual).zip(&parallel).enumerate()
            {
                assert!(
                    (got - want).abs() <= 1e-6,
                    "len={len} idx={idx} got={got} want={want}"
                );
                assert_eq!(
                    par.to_bits(),
                    got.to_bits(),
                    "len={len} idx={idx} parallel mismatch"
                );
            }
        }

        // Verify exact behavior on 0.0, -0.0, extreme finite magnitudes, +-inf, and NaN.
        let edge_gate = [
            0.0_f32,
            -0.0,
            88.0,
            100.0,
            -87.0,
            -88.0,
            -100.0,
            -1000.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1.5,
        ];
        let edge_up = [
            1.0_f32,
            2.0,
            -0.5,
            0.25,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            f32::NAN,
        ];
        let mut edge_expected = edge_gate;
        scalar_swiglu(&mut edge_expected, &edge_up);
        let mut edge_actual = edge_gate;
        super::swiglu_in_place(&mut edge_actual, &edge_up);

        for (idx, (&want, &got)) in edge_expected.iter().zip(&edge_actual).enumerate() {
            if want.is_nan() {
                assert!(got.is_nan(), "idx={idx} expected NaN got={got}");
            } else if want.is_infinite() {
                assert_eq!(got.to_bits(), want.to_bits(), "idx={idx}");
            } else {
                assert!(
                    (got - want).abs() <= 1e-6,
                    "idx={idx} got={got} want={want}"
                );
            }
        }
    }

    fn make_packed_test_proj(
        name: &str,
        ggml_type: u32,
        in_dim: usize,
        out_dim: usize,
        seed: usize,
        bias: Option<Vec<f32>>,
    ) -> std::io::Result<LinearProjection> {
        let (block, elem_bytes) = crate::weights::packed_layout(ggml_type)?;
        let blocks = in_dim / block;
        let mut bytes = Vec::with_capacity(out_dim * blocks * elem_bytes);
        for row in 0..out_dim {
            for b in 0..blocks {
                match ggml_type {
                    8 => {
                        let scale = 0.015_f32
                            * f32::from(u8::try_from((seed + row + b) % 11 + 1).unwrap_or(1));
                        bytes
                            .extend_from_slice(&bonsai_ternary::float_to_half(scale).to_le_bytes());
                        for k in 0..32 {
                            let q = i8::try_from(
                                isize::try_from((seed * 17 + row * 7 + b * 5 + k * 3) % 199)
                                    .unwrap_or(0)
                                    - 99,
                            )
                            .unwrap_or(0);
                            bytes.push(q.cast_unsigned());
                        }
                    }
                    12 => {
                        let d = 0.01_f32
                            * f32::from(u8::try_from((seed + row + b) % 9 + 1).unwrap_or(1));
                        let dmin = 0.003_f32
                            * f32::from(u8::try_from((seed + row * 3 + b) % 7 + 1).unwrap_or(1));
                        bytes.extend_from_slice(&bonsai_ternary::float_to_half(d).to_le_bytes());
                        bytes.extend_from_slice(&bonsai_ternary::float_to_half(dmin).to_le_bytes());
                        for i in 0..12 {
                            bytes.push(
                                u8::try_from((seed * 13 + row * 29 + b * 11 + i * 41) % 251)
                                    .unwrap_or(0),
                            );
                        }
                        for i in 0..128 {
                            bytes.push(
                                u8::try_from((seed * 31 + row * 19 + b * 23 + i * 37) % 256)
                                    .unwrap_or(0),
                            );
                        }
                    }
                    _ => {
                        for i in 0..128 {
                            bytes.push(
                                u8::try_from((seed * 23 + row * 11 + b * 19 + i * 43) % 256)
                                    .unwrap_or(0),
                            );
                        }
                        for i in 0..64 {
                            bytes.push(
                                u8::try_from((seed * 19 + row * 7 + b * 17 + i * 53) % 256)
                                    .unwrap_or(0),
                            );
                        }
                        for i in 0..16 {
                            let s = i8::try_from(
                                isize::try_from((seed * 5 + row * 3 + b * 7 + i * 11) % 63)
                                    .unwrap_or(0)
                                    - 31,
                            )
                            .unwrap_or(1);
                            bytes.push(s.cast_unsigned());
                        }
                        let d = 0.008_f32
                            * f32::from(u8::try_from((seed + row + b) % 11 + 1).unwrap_or(1));
                        bytes.extend_from_slice(&bonsai_ternary::float_to_half(d).to_le_bytes());
                    }
                }
            }
        }
        LinearProjection::new(
            name,
            in_dim,
            out_dim,
            WeightQuantization::Packed { ggml_type, bytes },
            bias,
        )
    }

    #[test]
    fn forward_batch_group_into_matches_sequential_across_quantizations_and_alignments()
    -> std::io::Result<()> {
        let in_dim = 256_usize;
        let mut p_repack = make_packed_test_proj(
            "talker.blk.0.attn_q.weight",
            12,
            in_dim,
            16,
            1,
            Some(vec![0.05; 16]),
        )?;
        p_repack.repack_q4_k_if_aligned();
        let p_q4 = make_packed_test_proj(
            "talker.blk.0.attn_k.weight",
            12,
            in_dim,
            8,
            2,
            Some(vec![-0.02; 8]),
        )?;
        let p_q8_odd = make_packed_test_proj("talker.blk.0.attn_v.weight", 8, in_dim, 5, 3, None)?;
        let p_q6 = make_packed_test_proj(
            "talker.blk.0.ffn_gate.weight",
            14,
            in_dim,
            12,
            4,
            Some(vec![0.01; 12]),
        )?;
        let p_f32 = LinearProjection::new(
            "f32.proj",
            in_dim,
            6,
            WeightQuantization::F32(
                (0..6 * in_dim)
                    .map(|i| f32::from(i16::try_from(i % 29).unwrap_or(0) - 14) * 0.02)
                    .collect(),
            ),
            Some(vec![0.1; 6]),
        )?;

        let lora_zero = LoraProjectionPatch::dense(
            in_dim,
            16,
            2,
            1.5,
            0.0,
            vec![0.1; 2 * in_dim],
            vec![0.2; 16 * 2],
        )?;
        let lora_active = LoraProjectionPatch::dense(
            in_dim,
            8,
            2,
            1.5,
            0.5,
            (0..2 * in_dim)
                .map(|i| f32::from(i16::try_from(i % 19).unwrap_or(0) - 9) * 0.01)
                .collect(),
            (0..8 * 2)
                .map(|i| f32::from(i16::try_from(i % 17).unwrap_or(0) - 8) * 0.02)
                .collect(),
        )?;

        for seq_len in [0_usize, 1, 2, 3, 5, 9] {
            let inputs: Vec<f32> = (0..seq_len * in_dim)
                .map(|i| f32::from(i16::try_from((i * 11 + 3) % 53).unwrap_or(0) - 26) * 0.05)
                .collect();
            for threads in [1_usize, 4] {
                let mut ref_q = Vec::new();
                let mut ref_k = Vec::new();
                let mut ref_v = Vec::new();
                let mut ref_g = Vec::new();
                p_repack.forward_batch_into(
                    &inputs,
                    seq_len,
                    Some(&lora_zero),
                    threads,
                    &mut ref_q,
                )?;
                p_q4.forward_batch_into(&inputs, seq_len, Some(&lora_active), threads, &mut ref_k)?;
                p_q8_odd.forward_batch_into(&inputs, seq_len, None, threads, &mut ref_v)?;
                p_q6.forward_batch_into(&inputs, seq_len, None, threads, &mut ref_g)?;

                let mut grp_q = Vec::new();
                let mut grp_k = Vec::new();
                let mut grp_v = Vec::new();
                let mut grp_g = Vec::new();
                LinearProjection::forward_batch_group_into(
                    &mut [
                        (&p_repack, Some(&lora_zero), &mut grp_q),
                        (&p_q4, Some(&lora_active), &mut grp_k),
                        (&p_q8_odd, None, &mut grp_v),
                        (&p_q6, None, &mut grp_g),
                    ],
                    &inputs,
                    seq_len,
                    threads,
                )?;
                assert_eq!(
                    grp_q.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_q.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "q seq_len={seq_len} threads={threads}"
                );
                assert_eq!(
                    grp_k.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_k.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "k seq_len={seq_len} threads={threads}"
                );
                assert_eq!(
                    grp_v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_v.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "v seq_len={seq_len} threads={threads}"
                );
                assert_eq!(
                    grp_g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "g seq_len={seq_len} threads={threads}"
                );

                // Also verify fallback path when mixing F32 into the group.
                let mut ref_f = Vec::new();
                p_f32.forward_batch_into(&inputs, seq_len, None, threads, &mut ref_f)?;
                let mut grp_f = Vec::new();
                let mut grp_k2 = Vec::new();
                LinearProjection::forward_batch_group_into(
                    &mut [(&p_q4, None, &mut grp_k2), (&p_f32, None, &mut grp_f)],
                    &inputs,
                    seq_len,
                    threads,
                )?;
                assert_eq!(
                    grp_f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn attention_prefill_reuses_widened_head_scratch_while_staging_output() {
        let (keys, values) = super::with_attn_head_f32(16, |keys, values| {
            keys.fill(1.0);
            values.fill(-1.0);
            (keys.as_ptr(), values.as_ptr())
        });

        super::with_attn_buffer(&super::ATTN_HEAD_OUTPUT, 32, |output| {
            output.fill(2.0);
            super::with_attn_head_f32(8, |widened_keys, widened_values| {
                assert_eq!(widened_keys.as_ptr(), keys);
                assert_eq!(widened_values.as_ptr(), values);
                assert_eq!(widened_keys, &[1.0; 8]);
                assert_eq!(widened_values, &[-1.0; 8]);
                output[..8].copy_from_slice(widened_values);
            });
            assert_eq!(output[..8], [-1.0; 8]);
            assert_eq!(output[8..], [2.0; 24]);
        });
    }

    #[test]
    fn rms_norm_batch_into_and_attend_batch_f16_match_sequential_bits() -> std::io::Result<()> {
        for (hidden, seq_len) in [(4_usize, 3_usize), (64, 7), (256, 5)] {
            let weight: Vec<f32> = (0..hidden)
                .map(|i| 0.5 + f32::from(u8::try_from(i % 13).unwrap_or(0)) * 0.1)
                .collect();
            let inputs: Vec<f32> = (0..seq_len * hidden)
                .map(|i| f32::from(i16::try_from((i * 17) % 41).unwrap_or(0) - 20) * 0.05)
                .collect();
            let mut expected = Vec::with_capacity(inputs.len());
            let mut row = Vec::new();
            for t in 0..seq_len {
                super::rms_norm_into(
                    &inputs[t * hidden..(t + 1) * hidden],
                    &weight,
                    1e-6,
                    &mut row,
                )?;
                expected.extend_from_slice(&row);
            }
            for workers in [8_usize, 4, 1] {
                let mut actual = Vec::new();
                super::rms_norm_batch_into(&inputs, seq_len, &weight, 1e-6, workers, &mut actual)?;
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "rms_norm_batch_into hidden={hidden} seq_len={seq_len} workers={workers}"
                );
            }
        }

        let level = super::Level::new();
        let head_dim = 64_usize;
        for (initial_seq, seq_len, num_kv_heads, gqa_ratio) in [
            (0_usize, 2_usize, 4_usize, 2_usize),
            (0, 5, 4, 2),
            (31, 9, 2, 4),
            (64, 6, 1, 2),
            (15, 11, 2, 12),
        ] {
            let num_q_heads = num_kv_heads * gqa_ratio;
            let query_width = num_q_heads * head_dim;
            let kv_width = num_kv_heads * head_dim;
            let total_kv_seq = initial_seq + seq_len;
            let scale = 1.0_f32 / super::usize_to_f32(head_dim).sqrt();

            let q_all: Vec<f32> = (0..seq_len * query_width)
                .map(|i| f32::from(i16::try_from((i * 13 + 7) % 31).unwrap_or(0) - 15) * 0.05)
                .collect();
            let k_f32: Vec<f32> = (0..total_kv_seq * kv_width)
                .map(|i| f32::from(i16::try_from((i * 19 + 3) % 29).unwrap_or(0) - 14) * 0.0625)
                .collect();
            let v_f32: Vec<f32> = (0..total_kv_seq * kv_width)
                .map(|i| f32::from(i16::try_from((i * 23 + 5) % 37).unwrap_or(0) - 18) * 0.03125)
                .collect();
            let mut k_f16 = vec![0_u16; k_f32.len()];
            let mut v_f16 = vec![0_u16; v_f32.len()];
            assert!(super::narrow_f32_slice(&k_f32, &mut k_f16));
            assert!(super::narrow_f32_slice(&v_f32, &mut v_f16));
            let kv = LayerKvCache {
                k: k_f16,
                v: v_f16,
                seq_len: total_kv_seq,
            };

            let mut expected = vec![0.0_f32; seq_len * query_width];
            let mut scores = Vec::new();
            for t in 0..seq_len {
                super::attend_query_f16(
                    level,
                    &q_all[t * query_width..(t + 1) * query_width],
                    &kv,
                    initial_seq + t + 1,
                    kv_width,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    gqa_ratio,
                    scale,
                    &mut scores,
                    &mut expected[t * query_width..(t + 1) * query_width],
                    1,
                )?;
            }
            for workers in [8_usize, 4, 1] {
                let mut actual = vec![f32::NAN; seq_len * query_width];
                super::attend_batch_f16(
                    level,
                    &q_all,
                    &kv,
                    initial_seq,
                    seq_len,
                    kv_width,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    gqa_ratio,
                    scale,
                    &mut actual,
                    workers,
                )?;
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "attend_batch_f16 initial={initial_seq} seq_len={seq_len} workers={workers}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn forward_batch_into_repacked_layer_matches_sequential_steps() -> std::io::Result<()> {
        let hidden = 256_usize;
        let num_q_heads = 4_usize;
        let num_kv_heads = 2_usize;
        let head_dim = 64_usize;
        let intermediate = 256_usize;
        let mut layer = QwenDecoderLayer {
            attn_norm_w: vec![1.0; hidden],
            q_proj: make_packed_test_proj(
                "talker.blk.0.attn_q.weight",
                12,
                hidden,
                hidden,
                1,
                None,
            )?,
            k_proj: make_packed_test_proj(
                "talker.blk.0.attn_k.weight",
                12,
                hidden,
                num_kv_heads * head_dim,
                2,
                None,
            )?,
            v_proj: make_packed_test_proj(
                "talker.blk.0.attn_v.weight",
                12,
                hidden,
                num_kv_heads * head_dim,
                3,
                None,
            )?,
            o_proj: make_packed_test_proj(
                "talker.blk.0.attn_output.weight",
                12,
                hidden,
                hidden,
                4,
                None,
            )?,
            q_norm_w: vec![1.0; head_dim],
            k_norm_w: vec![1.0; head_dim],
            ffn_norm_w: vec![1.0; hidden],
            gate_proj: make_packed_test_proj(
                "talker.blk.0.ffn_gate.weight",
                12,
                hidden,
                intermediate,
                5,
                None,
            )?,
            up_proj: make_packed_test_proj(
                "talker.blk.0.ffn_up.weight",
                12,
                hidden,
                intermediate,
                6,
                None,
            )?,
            down_proj: make_packed_test_proj(
                "talker.blk.0.ffn_down.weight",
                12,
                intermediate,
                hidden,
                7,
                None,
            )?,
        };
        layer.repack_q4_k_if_aligned();

        let seq_len = 5_usize;
        let inputs: Vec<f32> = (0..seq_len * hidden)
            .map(|i| f32::from(i16::try_from((i * 7 + 11) % 37).unwrap_or(0) - 18) * 0.04)
            .collect();
        let mut seq_kv = LayerKvCache::default();
        let mut seq_out = Vec::with_capacity(inputs.len());
        for t in 0..seq_len {
            let step = layer.forward_step_parallel(
                &inputs[t * hidden..(t + 1) * hidden],
                num_q_heads,
                num_kv_heads,
                head_dim,
                1_000_000.0,
                1e-6,
                &mut seq_kv,
                None,
                4,
            )?;
            seq_out.extend_from_slice(&step);
        }

        let mut batch_kv = LayerKvCache::default();
        let mut batch_out = Vec::new();
        layer.forward_batch_into(
            &inputs,
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            1_000_000.0,
            1e-6,
            &mut batch_kv,
            None,
            4,
            false,
            &mut batch_out,
        )?;
        assert_eq!(batch_kv.seq_len, seq_kv.seq_len);
        assert_eq!(batch_kv.k, seq_kv.k);
        assert_eq!(batch_kv.v, seq_kv.v);
        for (a, b) in batch_out.iter().zip(&seq_out) {
            assert!((a - b).abs() < 1e-4, "batch={a} seq={b}");
        }

        let mut sliced_kv = LayerKvCache::default();
        let mut sliced_out = Vec::new();
        layer.forward_batch_into(
            &inputs,
            seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            1_000_000.0,
            1e-6,
            &mut sliced_kv,
            None,
            4,
            true,
            &mut sliced_out,
        )?;
        let last_start = (seq_len - 1) * hidden;
        for (a, b) in sliced_out[last_start..].iter().zip(&seq_out[last_start..]) {
            assert!((a - b).abs() < 1e-4, "last={a} seq={b}");
        }
        Ok(())
    }

    #[test]
    fn q8_8row_8x_gemm_and_mixed_group_reuse_match_bit_exact() -> std::io::Result<()> {
        let in_dim = 256_usize;
        let big_biased_q8 = make_packed_test_proj(
            "talker.blk.0.ffn_gate.weight",
            8,
            in_dim,
            64,
            10,
            Some(
                (0..64)
                    .map(|i| 1.25 + super::usize_to_f32(i) * 0.125)
                    .collect(),
            ),
        )?;
        let q8_unbiased =
            make_packed_test_proj("talker.blk.0.attn_q.weight", 8, in_dim, 19, 11, None)?;
        let q4_biased = make_packed_test_proj(
            "talker.blk.0.attn_k.weight",
            12,
            in_dim,
            13,
            12,
            Some(vec![-0.25_f32; 13]),
        )?;
        let q6_unbiased =
            make_packed_test_proj("talker.blk.0.attn_v.weight", 14, in_dim, 9, 13, None)?;

        // First call with large biased Q8_0 fills GROUP_COMBINED with large values.
        let warm_in: Vec<f32> = (0..in_dim)
            .map(|i| f32::from(i16::try_from((i * 5 + 1) % 31).unwrap_or(0) - 15) * 0.05)
            .collect();
        let mut warm_out_a = Vec::new();
        let mut warm_out_b = Vec::new();
        super::forward_group_into(
            &mut [
                (&big_biased_q8, None, &mut warm_out_a),
                (&big_biased_q8, None, &mut warm_out_b),
            ],
            &warm_in,
            4,
        )?;
        assert_eq!(
            warm_out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            warm_out_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // Now run unbiased + mixed Q8_0 + Q4_K + Q6_K group; stale GROUP_COMBINED must not leak.
        let mut ref_q8 = Vec::new();
        let mut ref_q4 = Vec::new();
        let mut ref_q6 = Vec::new();
        q8_unbiased.forward_vec_into(&warm_in, None, None, 1, &mut ref_q8)?;
        q4_biased.forward_vec_into(&warm_in, None, None, 1, &mut ref_q4)?;
        q6_unbiased.forward_vec_into(&warm_in, None, None, 1, &mut ref_q6)?;

        for threads in [1_usize, 4] {
            let mut grp_q8 = Vec::new();
            let mut grp_q4 = Vec::new();
            let mut grp_q6 = Vec::new();
            super::forward_group_into(
                &mut [
                    (&q8_unbiased, None, &mut grp_q8),
                    (&q4_biased, None, &mut grp_q4),
                    (&q6_unbiased, None, &mut grp_q6),
                ],
                &warm_in,
                threads,
            )?;
            assert_eq!(
                grp_q8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_q8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "mixed group Q8_0 threads={threads}"
            );
            assert_eq!(
                grp_q4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_q4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "mixed group Q4_K threads={threads}"
            );
            assert_eq!(
                grp_q6.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_q6.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "mixed group Q6_K threads={threads}"
            );
        }

        // Verify Q8_0 batch GEMM across 8x8, 8x4, 8x2, 8x1 tiles and row tails (19 = 8 + 8 + 3).
        for seq_len in [1_usize, 2, 3, 5, 8, 9, 17] {
            let batch_in: Vec<f32> = (0..seq_len * in_dim)
                .map(|i| f32::from(i16::try_from((i * 13 + 7) % 43).unwrap_or(0) - 21) * 0.03125)
                .collect();
            let mut ref_batch = Vec::with_capacity(seq_len * q8_unbiased.out_dim);
            let mut step_out = Vec::new();
            for t in 0..seq_len {
                q8_unbiased.forward_vec_into(
                    &batch_in[t * in_dim..(t + 1) * in_dim],
                    None,
                    None,
                    1,
                    &mut step_out,
                )?;
                ref_batch.extend_from_slice(&step_out);
            }
            for threads in [1_usize, 4] {
                let mut got_batch = Vec::new();
                q8_unbiased.forward_batch_into(
                    &batch_in,
                    seq_len,
                    None,
                    threads,
                    &mut got_batch,
                )?;
                assert_eq!(
                    got_batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref_batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "Q8_0 batch GEMM seq_len={seq_len} threads={threads}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn cached_rope_divisors_and_tables_match_uncached_bit_exact() -> std::io::Result<()> {
        let configs = [
            (64_usize, 1_000_000.0_f32),
            (128, 1_000_000.0),
            (64, 10_000.0),
            (32, 10_000.0),
            (264, 1_000_000.0),
        ];
        // Run two full sweeps (exceeding the 4-entry divisor ring) and repeated pos hits.
        for _sweep in 0..2 {
            for (head_dim, theta) in configs {
                let half = head_dim / 2;
                for pos in [0_usize, 1, 7, 15, 255] {
                    let mut exp_cos = vec![0.0_f32; half];
                    let mut exp_sin = vec![0.0_f32; half];
                    super::compute_rope_tables_uncached(
                        head_dim,
                        pos,
                        theta,
                        &mut exp_cos,
                        &mut exp_sin,
                    );

                    // Twice per pos to exercise both step-cache miss (with cached divisors) and hit.
                    for _hit in 0..2 {
                        let mut got_cos = vec![0.0_f32; half];
                        let mut got_sin = vec![0.0_f32; half];
                        super::compute_rope_tables(
                            head_dim,
                            pos,
                            theta,
                            &mut got_cos,
                            &mut got_sin,
                        );
                        assert_eq!(
                            got_cos.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_cos.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "cos mismatch hd={head_dim} theta={theta} pos={pos}"
                        );
                        assert_eq!(
                            got_sin.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_sin.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "sin mismatch hd={head_dim} theta={theta} pos={pos}"
                        );
                    }

                    let num_heads = 3_usize;
                    let base_heads: Vec<f32> = (0..num_heads * head_dim)
                        .map(|i| f32::from(i16::try_from((i * 19) % 47).unwrap_or(0) - 23) * 0.1)
                        .collect();
                    let mut exp_heads = base_heads.clone();
                    super::apply_rope_neox_with_tables(
                        &mut exp_heads,
                        num_heads,
                        head_dim,
                        &exp_cos,
                        &exp_sin,
                    )?;
                    let mut got_heads = base_heads;
                    super::apply_rope_neox_in_place(
                        &mut got_heads,
                        num_heads,
                        head_dim,
                        pos,
                        theta,
                    )?;
                    assert_eq!(
                        got_heads.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        exp_heads.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "in-place RoPE mismatch hd={head_dim} theta={theta} pos={pos}"
                    );
                }

                // Batch table cache hit/miss check.
                let initial_seq = 3_usize;
                let seq_len = 9_usize;
                for _layer in 0..3 {
                    super::with_rope_batch_tables(
                        head_dim,
                        initial_seq,
                        seq_len,
                        theta,
                        |t, cos_got, sin_got| {
                            let mut cos_ref = vec![0.0_f32; half];
                            let mut sin_ref = vec![0.0_f32; half];
                            super::compute_rope_tables_uncached(
                                head_dim,
                                initial_seq + t,
                                theta,
                                &mut cos_ref,
                                &mut sin_ref,
                            );
                            assert_eq!(
                                cos_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                cos_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                            assert_eq!(
                                sin_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                sin_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                            Ok(())
                        },
                    )?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fused_normalize_and_rope_qk_batch_matches_sequential_bits() -> std::io::Result<()> {
        for (seq_len, num_q_heads, num_kv_heads, head_dim, initial_seq) in [
            (2_usize, 16_usize, 8_usize, 128_usize, 0_usize),
            (16, 8, 4, 128, 17),
            (21, 16, 8, 128, 5),
        ] {
            let query_width = num_q_heads * head_dim;
            let kv_width = num_kv_heads * head_dim;
            let q_init: Vec<f32> = (0..seq_len * query_width)
                .map(|i| f32::from(i16::try_from((i * 13 + 7) % 41).unwrap_or(0) - 20) * 0.05)
                .collect();
            let k_init: Vec<f32> = (0..seq_len * kv_width)
                .map(|i| f32::from(i16::try_from((i * 19 + 3) % 37).unwrap_or(0) - 18) * 0.0625)
                .collect();
            let q_norm_w: Vec<f32> = (0..head_dim)
                .map(|i| 0.75 + f32::from(u8::try_from(i % 11).unwrap_or(0)) * 0.05)
                .collect();
            let k_norm_w: Vec<f32> = (0..head_dim)
                .map(|i| 1.25 - f32::from(u8::try_from(i % 9).unwrap_or(0)) * 0.05)
                .collect();

            let mut q_seq = q_init.clone();
            let mut k_seq = k_init.clone();
            super::normalize_and_rope_qk_batch(
                &mut q_seq,
                &mut k_seq,
                seq_len,
                num_q_heads,
                num_kv_heads,
                head_dim,
                &q_norm_w,
                &k_norm_w,
                initial_seq,
                1_000_000.0,
                1e-6,
                1,
            )?;

            for workers in [8_usize, 4] {
                let mut q_par = q_init.clone();
                let mut k_par = k_init.clone();
                super::normalize_and_rope_qk_batch(
                    &mut q_par,
                    &mut k_par,
                    seq_len,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    &q_norm_w,
                    &k_norm_w,
                    initial_seq,
                    1_000_000.0,
                    1e-6,
                    workers,
                )?;
                assert_eq!(
                    q_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    q_seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "Q mismatch seq_len={seq_len} workers={workers}"
                );
                assert_eq!(
                    k_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    k_seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "K mismatch seq_len={seq_len} workers={workers}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn q8_k_panels_and_finite_strips_match_single_token_bit_exact() -> std::io::Result<()> {
        let in_dim = 512_usize;
        let mut p_repack = make_packed_test_proj(
            "talker.blk.0.attn_q.weight",
            12,
            in_dim,
            24,
            1,
            Some((0..24).map(|i| 0.05 * super::usize_to_f32(i % 7)).collect()),
        )?;
        p_repack.repack_q4_k_if_aligned();
        let p_q6 = make_packed_test_proj(
            "talker.blk.0.ffn_down.weight",
            14,
            in_dim,
            16,
            2,
            Some(vec![-0.125; 16]),
        )?;
        let mut p_repack_q6 = p_q6.clone();
        p_repack_q6.repack_q6_k_if_aligned();
        let p_q8 = make_packed_test_proj(
            "talker.blk.0.attn_k.weight",
            8,
            in_dim,
            24,
            3,
            Some(
                (0..24)
                    .map(|i| -0.03 * super::usize_to_f32(i % 5))
                    .collect(),
            ),
        )?;

        for seq_len in [1_usize, 2, 5, 8, 9, 17, 19] {
            let inputs: Vec<f32> = (0..seq_len * in_dim)
                .map(|i| f32::from(i16::try_from((i * 13 + 7) % 41).unwrap_or(0) - 20) * 0.04)
                .collect();
            for proj in [&p_repack, &p_q6, &p_repack_q6, &p_q8] {
                let mut ref_batch = Vec::with_capacity(seq_len * proj.out_dim);
                let mut step = Vec::new();
                for t in 0..seq_len {
                    proj.forward_vec_into(
                        &inputs[t * in_dim..(t + 1) * in_dim],
                        None,
                        None,
                        1,
                        &mut step,
                    )?;
                    ref_batch.extend_from_slice(&step);
                }
                for threads in [1_usize, 4] {
                    let mut got = Vec::new();
                    proj.forward_batch_into(&inputs, seq_len, None, threads, &mut got)?;
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ref_batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "proj={} seq_len={seq_len} threads={threads}",
                        proj.name
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn repacked_q8_0_8_matches_packed_q8_0_bit_exact_and_rejects_non_finite() -> std::io::Result<()>
    {
        let in_dim = 128_usize;
        let out_dim = 24_usize;
        let p_packed = make_packed_test_proj(
            "code_pred.blk.0.attn_q.weight",
            8,
            in_dim,
            out_dim,
            19,
            Some(
                (0..out_dim)
                    .map(|i| -0.025 * super::usize_to_f32((i % 7) + 1))
                    .collect(),
            ),
        )?;
        let mut p_repacked = p_packed.clone();
        p_repacked.repack_q8_0_if_aligned();
        if bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect().dotprod {
            assert!(matches!(
                p_repacked.weight,
                WeightQuantization::RepackedQ8_0_8 { .. }
            ));
        }

        // Non-finite F16 scale must leave the projection as Packed instead of repacking.
        let mut bad_bytes = match &p_packed.weight {
            WeightQuantization::Packed { bytes, .. } => bytes.clone(),
            _ => Vec::new(),
        };
        bad_bytes[0..2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        let mut p_bad = LinearProjection {
            name: "bad.q8_0".to_string(),
            in_dim,
            out_dim,
            weight: WeightQuantization::Packed {
                ggml_type: 8,
                bytes: bad_bytes,
            },
            bias: None,
        };
        p_bad.repack_q8_0_if_aligned();
        assert!(matches!(p_bad.weight, WeightQuantization::Packed { .. }));

        // Bit-exact 0-ULP parity across batch = 1, 2, 8 (and grouped dispatch) across worker counts.
        let p_q8_nobias =
            make_packed_test_proj("code_pred.blk.0.attn_k.weight", 8, in_dim, 16, 31, None)?;
        let mut p_rep_nobias = p_q8_nobias.clone();
        p_rep_nobias.repack_q8_0_if_aligned();

        for batch in [1_usize, 2, 8] {
            let inputs: Vec<f32> = (0..batch * in_dim)
                .map(|i| f32::from(i16::try_from((i * 11 + 5) % 43).unwrap_or(0) - 21) * 0.03)
                .collect();
            for threads in [1_usize, 4] {
                let mut want = Vec::new();
                let mut got = Vec::new();
                if batch == 1 {
                    p_packed.forward_vec_into(&inputs, None, None, threads, &mut want)?;
                    p_repacked.forward_vec_into(&inputs, None, None, threads, &mut got)?;
                } else {
                    p_packed.forward_batch_into(&inputs, batch, None, threads, &mut want)?;
                    p_repacked.forward_batch_into(&inputs, batch, None, threads, &mut got)?;
                }
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "RepackedQ8_0_8 single parity batch={batch} threads={threads}"
                );

                // Grouped dispatch parity across (RepackedQ8_0_8 + bias) and (RepackedQ8_0_8 no bias)
                let mut want_a = Vec::new();
                let mut want_b = Vec::new();
                let mut got_a = Vec::new();
                let mut got_b = Vec::new();
                if batch == 1 {
                    super::forward_group_into(
                        &mut [
                            (&p_packed, None, &mut want_a),
                            (&p_q8_nobias, None, &mut want_b),
                        ],
                        &inputs,
                        threads,
                    )?;
                    super::forward_group_into(
                        &mut [
                            (&p_repacked, None, &mut got_a),
                            (&p_rep_nobias, None, &mut got_b),
                        ],
                        &inputs,
                        threads,
                    )?;
                } else {
                    LinearProjection::forward_batch_group_into(
                        &mut [
                            (&p_packed, None, &mut want_a),
                            (&p_q8_nobias, None, &mut want_b),
                        ],
                        &inputs,
                        batch,
                        threads,
                    )?;
                    LinearProjection::forward_batch_group_into(
                        &mut [
                            (&p_repacked, None, &mut got_a),
                            (&p_rep_nobias, None, &mut got_b),
                        ],
                        &inputs,
                        batch,
                        threads,
                    )?;
                }
                assert_eq!(
                    got_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "RepackedQ8_0_8 group_a parity batch={batch} threads={threads}"
                );
                assert_eq!(
                    got_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "RepackedQ8_0_8 group_b parity batch={batch} threads={threads}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn repacked_q6_k_8_matches_packed_q6_k_bit_exact_and_rejects_non_finite() -> std::io::Result<()>
    {
        let in_dim = 512_usize;
        for out_dim in [16_usize, 24, 32] {
            let p_packed = make_packed_test_proj(
                "talker.blk.0.ffn_down.weight",
                14,
                in_dim,
                out_dim,
                23,
                Some(
                    (0..out_dim)
                        .map(|i| -0.025 * super::usize_to_f32((i % 7) + 1))
                        .collect(),
                ),
            )?;
            let mut p_repacked = p_packed.clone();
            p_repacked.repack_q6_k_if_aligned();
            if bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect().dotprod {
                assert!(matches!(
                    p_repacked.weight,
                    WeightQuantization::RepackedQ6K8 { .. }
                ));
            }

            let p_q6_nobias =
                make_packed_test_proj("talker.blk.0.attn_v.weight", 14, in_dim, 32, 37, None)?;
            let mut p_rep_nobias = p_q6_nobias.clone();
            p_rep_nobias.repack_q6_k_if_aligned();

            for batch in [1_usize, 2, 4, 8, 9, 17] {
                let inputs: Vec<f32> = (0..batch * in_dim)
                    .map(|i| f32::from(i16::try_from((i * 11 + 5) % 43).unwrap_or(0) - 21) * 0.03)
                    .collect();
                for threads in [1_usize, 4] {
                    let mut want = Vec::new();
                    let mut got = Vec::new();
                    if batch == 1 {
                        p_packed.forward_vec_into(&inputs, None, None, threads, &mut want)?;
                        p_repacked.forward_vec_into(&inputs, None, None, threads, &mut got)?;
                    } else {
                        p_packed.forward_batch_into(&inputs, batch, None, threads, &mut want)?;
                        p_repacked.forward_batch_into(&inputs, batch, None, threads, &mut got)?;
                    }
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "RepackedQ6K8 single parity out_dim={out_dim} batch={batch} threads={threads}"
                    );

                    let mut want_a = Vec::new();
                    let mut want_b = Vec::new();
                    let mut got_a = Vec::new();
                    let mut got_b = Vec::new();
                    if batch == 1 {
                        super::forward_group_into(
                            &mut [
                                (&p_packed, None, &mut want_a),
                                (&p_q6_nobias, None, &mut want_b),
                            ],
                            &inputs,
                            threads,
                        )?;
                        super::forward_group_into(
                            &mut [
                                (&p_repacked, None, &mut got_a),
                                (&p_rep_nobias, None, &mut got_b),
                            ],
                            &inputs,
                            threads,
                        )?;
                    } else {
                        LinearProjection::forward_batch_group_into(
                            &mut [
                                (&p_packed, None, &mut want_a),
                                (&p_q6_nobias, None, &mut want_b),
                            ],
                            &inputs,
                            batch,
                            threads,
                        )?;
                        LinearProjection::forward_batch_group_into(
                            &mut [
                                (&p_repacked, None, &mut got_a),
                                (&p_rep_nobias, None, &mut got_b),
                            ],
                            &inputs,
                            batch,
                            threads,
                        )?;
                    }
                    assert_eq!(
                        got_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "RepackedQ6K8 group_a parity out_dim={out_dim} batch={batch} threads={threads}"
                    );
                    assert_eq!(
                        got_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "RepackedQ6K8 group_b parity out_dim={out_dim} batch={batch} threads={threads}"
                    );
                }
            }
        }

        // Non-finite F16 `d` scale must leave the projection as Packed instead of repacking.
        let p_packed = make_packed_test_proj("bad.q6_k.src", 14, in_dim, 16, 41, None)?;
        let mut bad_bytes = match &p_packed.weight {
            WeightQuantization::Packed { bytes, .. } => bytes.clone(),
            _ => Vec::new(),
        };
        bad_bytes[208..210].copy_from_slice(&0x7e00_u16.to_le_bytes());
        let mut p_bad = LinearProjection {
            name: "bad.q6_k".to_string(),
            in_dim,
            out_dim: 16,
            weight: WeightQuantization::Packed {
                ggml_type: 14,
                bytes: bad_bytes,
            },
            bias: None,
        };
        p_bad.repack_q6_k_if_aligned();
        assert!(matches!(p_bad.weight, WeightQuantization::Packed { .. }));
        Ok(())
    }

    #[test]
    fn cluster_aware_decode_thread_budget_caps_auto_and_preserves_explicit_overrides() {
        // Talker decode auto mode caps to <= 8 and applies ~256 KiB/worker floor.
        assert_eq!(super::decode_worker_budget(16, 4096, 8 * 1024 * 1024), 8);
        assert_eq!(super::decode_worker_budget(10, 4096, 8 * 1024 * 1024), 8);
        assert_eq!(super::decode_worker_budget(16, 1024, 576 * 1024), 2);
        assert_eq!(super::decode_worker_budget(16, 64, 64 * 1024), 1);

        // Batch prefill keeps avail - 2 (up to 18) outside CodePredictor.
        assert_eq!(super::batch_worker_budget(16, 2048), 16);
        assert_eq!(super::batch_worker_budget(10, 1024), 10);

        // Inside CodePredictor, auto mode caps <= 2048-row projections to <= 6 and > 2048 to <= 8.
        super::with_code_predictor_scope(|| {
            assert_eq!(super::decode_worker_budget(16, 2048, 2 * 1024 * 1024), 6);
            assert_eq!(super::decode_worker_budget(16, 1024, 590 * 1024), 2);
            assert_eq!(super::decode_worker_budget(16, 3072, 4 * 1024 * 1024), 8);
            assert_eq!(super::batch_worker_budget(16, 2048), 6);
            assert_eq!(super::batch_worker_budget(16, 3072), 8);
        });

        // Explicit --threads overrides bypass auto cluster/byte caps everywhere.
        super::with_explicit_threads(true, || {
            assert_eq!(super::decode_worker_budget(16, 2048, 64 * 1024), 16);
            assert_eq!(super::decode_worker_budget(1, 4096, 8 * 1024 * 1024), 1);
            super::with_code_predictor_scope(|| {
                assert_eq!(super::decode_worker_budget(12, 2048, 64 * 1024), 12);
                assert_eq!(super::batch_worker_budget(16, 2048), 16);
            });
        });
    }

    #[test]
    fn rms_norm_rejects_invalid_eps_and_sum_sq_overflow() {
        let w = [1.0_f32; 4];
        assert!(super::rms_norm(&[1.0_f32; 4], &w, 0.0).is_err());
        assert!(super::rms_norm(&[1.0_f32; 4], &w, -1.0).is_err());
        assert!(super::rms_norm(&[1.0_f32; 4], &w, f32::NAN).is_err());
        assert!(super::rms_norm(&[1.0e20_f32; 4], &w, 1e-6).is_err());
        let mut buf = [1.0e20_f32; 4];
        assert!(super::rms_norm_in_place(&mut buf, &w, 1e-6).is_err());
    }

    #[test]
    fn rms_norm_batch_and_head_norm_reject_invalid_eps_and_overflow() -> super::io::Result<()> {
        let w4 = [1.0_f32; 4];
        let mut out = Vec::new();
        assert_eq!(
            super::rms_norm_batch_into(&[1.0_f32; 8], 2, &w4, 0.0, 1, &mut out)
                .err()
                .map(|e| e.kind()),
            Some(super::io::ErrorKind::InvalidInput)
        );
        assert_eq!(
            super::rms_norm_batch_into(&[1.0_f32; 8], 2, &w4, f32::NAN, 1, &mut out)
                .err()
                .map(|e| e.kind()),
            Some(super::io::ErrorKind::InvalidInput)
        );
        // Sequential overflow row
        let mut seq_in = [1.0_f32; 8];
        seq_in[4..8].fill(1.0e20_f32);
        assert_eq!(
            super::rms_norm_batch_into(&seq_in, 2, &w4, 1e-6, 1, &mut out)
                .err()
                .map(|e| e.kind()),
            Some(super::io::ErrorKind::InvalidData)
        );
        // Parallel >= 16_384 overflow row
        let hidden = 64_usize;
        let seq_len = 256_usize;
        let w64 = [1.0_f32; 64];
        let mut par_in = vec![1.0_f32; seq_len * hidden];
        par_in[hidden * 200..hidden * 201].fill(1.0e20_f32);
        assert_eq!(
            super::rms_norm_batch_into(&par_in, seq_len, &w64, 1e-6, 2, &mut out)
                .err()
                .map(|e| e.kind()),
            Some(super::io::ErrorKind::InvalidData)
        );

        // normalize_heads_in_place_level invalid eps / head_dim / overflow
        let level = fearless_simd::Level::new();
        let mut head_buf = [1.0_f32; 8];
        assert_eq!(
            super::normalize_heads_in_place_level(level, &mut head_buf, 2, 4, &w4, 0.0)
                .err()
                .map(|e| e.kind()),
            Some(super::io::ErrorKind::InvalidInput)
        );
        assert_eq!(
            super::normalize_heads_in_place_level(level, &mut head_buf, 2, 0, &w4, 1e-6)
                .err()
                .map(|e| e.kind()),
            Some(super::io::ErrorKind::InvalidInput)
        );
        head_buf[4..8].fill(1.0e20_f32);
        assert_eq!(
            super::normalize_heads_in_place_level(level, &mut head_buf, 2, 4, &w4, 1e-6)
                .err()
                .map(|e| e.kind()),
            Some(super::io::ErrorKind::InvalidData)
        );
        Ok(())
    }

    #[test]
    fn softmax_row_simd_returns_nan_on_nonfinite_sum_exp() {
        let level = fearless_simd::Level::new();
        super::dispatch!(level, simd => {
            let mut finite = [0.0_f32; 4];
            let inv = super::softmax_row_simd(simd, &mut finite, 0.0_f32);
            assert!((inv - 0.25_f32).abs() < 1e-5);

            let mut with_nan = [0.0_f32, f32::NAN, 0.0, 0.0, 0.0];
            assert!(super::softmax_row_simd(simd, &mut with_nan, 0.0_f32).is_nan());

            let mut inf_scores = [0.0_f32; 5];
            assert!(super::softmax_row_simd(simd, &mut inf_scores, f32::NEG_INFINITY).is_nan());
        });
    }

    #[test]
    fn strips_into_band_multi_strip_parity_and_nonfinite_propagation() -> std::io::Result<()> {
        let caps = bonsai_windows_process::quant_kernels::Arm64QuantCaps::detect();
        if !caps.dotprod {
            return Ok(());
        }
        let in_dim = 512_usize;
        let out_odd = 29_usize;
        let out_rep = 32_usize;
        let bias_odd: Vec<f32> = (0..out_odd)
            .map(|i| (super::usize_to_f32(i % 13) - 6.0) * 0.125)
            .collect();
        let bias_rep: Vec<f32> = (0..out_rep)
            .map(|i| (super::usize_to_f32(i % 11) - 5.0) * 0.0625)
            .collect();

        let p_q8_odd = make_packed_test_proj(
            "talker.blk.0.attn_q.weight",
            8,
            in_dim,
            out_odd,
            17,
            Some(bias_odd.clone()),
        )?;
        let p_q8_odd_nobias =
            make_packed_test_proj("talker.blk.0.attn_k.weight", 8, in_dim, out_odd, 23, None)?;
        let p_q6_odd = make_packed_test_proj(
            "talker.blk.0.ffn_down.weight",
            14,
            in_dim,
            out_odd,
            29,
            Some(bias_odd.clone()),
        )?;

        let p_q8_src = make_packed_test_proj(
            "code_pred.blk.0.attn_q.weight",
            8,
            in_dim,
            out_rep,
            31,
            Some(bias_rep.clone()),
        )?;
        let mut p_rep_q8 = p_q8_src.clone();
        p_rep_q8.repack_q8_0_if_aligned();
        assert!(matches!(
            p_rep_q8.weight,
            WeightQuantization::RepackedQ8_0_8 { .. }
        ));

        let p_q4_src = make_packed_test_proj(
            "talker.blk.0.ffn_gate.weight",
            12,
            in_dim,
            out_rep,
            37,
            Some(bias_rep.clone()),
        )?;
        let mut p_rep_q4 = p_q4_src.clone();
        p_rep_q4.repack_q4_k_if_aligned();
        assert!(matches!(
            p_rep_q4.weight,
            WeightQuantization::RepackedQ4K8 { .. }
        ));

        let p_q6_src = make_packed_test_proj(
            "talker.blk.0.ffn_up.weight",
            14,
            in_dim,
            out_rep,
            41,
            Some(bias_rep.clone()),
        )?;
        let mut p_rep_q6 = p_q6_src.clone();
        p_rep_q6.repack_q6_k_if_aligned();
        assert!(matches!(
            p_rep_q6.weight,
            WeightQuantization::RepackedQ6K8 { .. }
        ));

        let cases: [(&str, &LinearProjection, &LinearProjection); 6] = [
            ("q8_odd_biased", &p_q8_odd, &p_q8_odd),
            ("q8_odd_nobias", &p_q8_odd_nobias, &p_q8_odd_nobias),
            ("q6k_odd_biased", &p_q6_odd, &p_q6_odd),
            ("repacked_q8_biased", &p_rep_q8, &p_q8_src),
            ("repacked_q4k_biased", &p_rep_q4, &p_q4_src),
            ("repacked_q6k_biased", &p_rep_q6, &p_q6_src),
        ];

        for batch in [8_usize, 16, 17, 23, 100] {
            let inputs: Vec<f32> = (0..batch * in_dim)
                .map(|i| f32::from(i16::try_from((i * 13 + 7) % 59).unwrap_or(0) - 29) * 0.03125)
                .collect();

            for (label, proj, ref_proj) in cases {
                let mut ref_out = vec![0.0_f32; batch * ref_proj.out_dim];
                let mut row_scratch = Vec::with_capacity(ref_proj.out_dim);
                for t in 0..batch {
                    ref_proj.forward_vec_into(
                        &inputs[t * in_dim..(t + 1) * in_dim],
                        None,
                        None,
                        1,
                        &mut row_scratch,
                    )?;
                    ref_out[t * ref_proj.out_dim..(t + 1) * ref_proj.out_dim]
                        .copy_from_slice(&row_scratch);
                }
                let ref_bits: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();

                for threads in [1_usize, 4] {
                    let mut got = Vec::new();
                    proj.forward_batch_into(&inputs, batch, None, threads, &mut got)?;
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ref_bits,
                        "{label} batch={batch} threads={threads}"
                    );
                }

                // Unaligned start row (`start_row = 3`, `rows_here = out_dim - 3`) exercises
                // leading partial strip (`abs_row % 8 != 0`), multi-strip `*_strips_into_band`,
                // tail tokens, and trailing `< 8` rows.
                let mut unaligned_out = vec![0.0_f32; batch * proj.out_dim];
                assert!(
                    super::quant_dispatch::run_band_quant_with_band_cols_for_test(
                        proj,
                        &inputs,
                        batch,
                        &[3, proj.out_dim - 3],
                        &mut unaligned_out,
                    )
                );
                assert_eq!(
                    unaligned_out
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    ref_bits,
                    "{label} unaligned start_row=3 batch={batch}"
                );
            }
        }

        // Non-finite scale propagation through all 5 `*_strips_into_band` kernels.
        let batch_nf = 17_usize;
        let inputs_nf: Vec<f32> = (0..batch_nf * in_dim)
            .map(|i| f32::from(i16::try_from((i * 7 + 3) % 41).unwrap_or(0) - 20) * 0.03125)
            .collect();

        let q8_blocks = in_dim / bonsai_windows_process::quant_kernels::Q8_0_BLOCK_ELEMENTS;
        let qk_blocks = in_dim / bonsai_windows_process::quant_kernels::QK_K;
        let mut out_odd_nf = vec![0.0_f32; batch_nf * out_odd];
        let mut out_rep_nf = vec![0.0_f32; batch_nf * out_rep];

        let mut bad_q8 = p_q8_odd;
        if let WeightQuantization::Packed { bytes, .. } = &mut bad_q8.weight {
            let off =
                (10 * q8_blocks + 1) * bonsai_windows_process::quant_kernels::Q8_0_BLOCK_BYTES;
            bytes[off..off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        }
        assert!(
            !super::quant_dispatch::run_band_quant_with_band_cols_for_test(
                &bad_q8,
                &inputs_nf,
                batch_nf,
                &[out_odd],
                &mut out_odd_nf,
            )
        );

        let mut bad_q6 = p_q6_odd;
        if let WeightQuantization::Packed { bytes, .. } = &mut bad_q6.weight {
            let off = (11 * qk_blocks + 1)
                * bonsai_windows_process::quant_kernels::Q6_K_BLOCK_BYTES
                + 208;
            bytes[off..off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        }
        assert!(
            !super::quant_dispatch::run_band_quant_with_band_cols_for_test(
                &bad_q6,
                &inputs_nf,
                batch_nf,
                &[out_odd],
                &mut out_odd_nf,
            )
        );

        let mut bad_rep_q8 = p_rep_q8;
        if let WeightQuantization::RepackedQ8_0_8 { bytes } = &mut bad_rep_q8.weight {
            let off =
                q8_blocks * bonsai_windows_process::quant_kernels::REPACKED_Q8_0_8_BLOCK_BYTES + 4;
            bytes[off..off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        }
        assert!(
            !super::quant_dispatch::run_band_quant_with_band_cols_for_test(
                &bad_rep_q8,
                &inputs_nf,
                batch_nf,
                &[out_rep],
                &mut out_rep_nf,
            )
        );

        let mut bad_rep_q4 = p_rep_q4;
        if let WeightQuantization::RepackedQ4K8 { bytes } = &mut bad_rep_q4.weight {
            let off =
                qk_blocks * bonsai_windows_process::quant_kernels::Q4_K_REPACK8_BLOCK_BYTES + 6;
            bytes[off..off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        }
        assert!(
            !super::quant_dispatch::run_band_quant_with_band_cols_for_test(
                &bad_rep_q4,
                &inputs_nf,
                batch_nf,
                &[out_rep],
                &mut out_rep_nf,
            )
        );

        let mut bad_rep_q6 = p_rep_q6;
        if let WeightQuantization::RepackedQ6K8 { bytes } = &mut bad_rep_q6.weight {
            let off =
                qk_blocks * bonsai_windows_process::quant_kernels::REPACKED_Q6_K_8_BLOCK_BYTES + 6;
            bytes[off..off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        }
        assert!(
            !super::quant_dispatch::run_band_quant_with_band_cols_for_test(
                &bad_rep_q6,
                &inputs_nf,
                batch_nf,
                &[out_rep],
                &mut out_rep_nf,
            )
        );

        Ok(())
    }
}
