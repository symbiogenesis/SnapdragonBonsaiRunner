//! Bit-exact safe SIMD kernels for Qwen3-ASR projections, attention, and PCM validation.
#![forbid(unsafe_code)]
#![expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#![allow(
    clippy::suboptimal_flops,
    reason = "Non-fused multiply and add preserve exact left-to-right scalar f32 bit parity."
)]

use bonsai_windows_process::quant_kernels;
#[cfg(all(windows, feature = "rust-service"))]
use bonsai_windows_process::quant_kernels::{
    Arm64QuantCaps, Q8_0ActBlock, Q8_0ActPanel8, Q8_KActBlock, Q8_KActPanel8, RowMajorBand,
};
use std::sync::OnceLock;

use crate::row_workers;
use fearless_simd::{Level, dispatch, f32x4, i32x4, prelude::*, u8x16, u32x4};

static SIMD_LEVEL: OnceLock<Level> = OnceLock::new();

pub(super) fn simd_level() -> Level {
    *SIMD_LEVEL.get_or_init(Level::new)
}

/// Borrowed weight slice for row-major `F32`, `Q8_0`, repacked `Q8_0`, `Q4_K`, repacked `Q4_K`, or `Q6_K` matrices.
#[derive(Clone, Copy)]
pub(super) enum WeightSlice<'a> {
    Float(&'a [f32]),
    Q8(&'a [u8]),
    #[cfg(all(windows, feature = "rust-service"))]
    RepackedQ8_0_8(&'a [u8]),
    Q4K(&'a [u8]),
    #[cfg(all(windows, feature = "rust-service"))]
    RepackedQ4K8(&'a [u8]),
    Q6K(&'a [u8]),
}

/// Borrowed matrix geometry paired with its row-major weight slice.
#[derive(Clone, Copy)]
pub(super) struct WeightMatrix<'a> {
    pub(super) input: usize,
    pub(super) output: usize,
    pub(super) data: WeightSlice<'a>,
}

/// Four-position-packed input activations so sibling projections share transposition,
/// and reusable quantized activation buffers so quantized projections skip scalar transposes.
#[derive(Default)]
pub(super) struct PreparedBatch {
    input: usize,
    batch: usize,
    num_quads: usize,
    num_panels16: usize,
    quads: Vec<[f32; 4]>,
    panels16: Vec<[f32; 16]>,
    quads_ready: bool,
    panels16_ready: bool,
    #[cfg(all(windows, feature = "rust-service"))]
    act_q8_0: Vec<Q8_0ActBlock>,
    #[cfg(all(windows, feature = "rust-service"))]
    act_q8_0_panels8: Vec<Q8_0ActPanel8>,
    #[cfg(all(windows, feature = "rust-service"))]
    act_q8_k: Vec<Q8_KActBlock>,
    #[cfg(all(windows, feature = "rust-service"))]
    act_q8_k_panels8: Vec<Q8_KActPanel8>,
    #[cfg(all(windows, feature = "rust-service"))]
    q8_0_ready: bool,
    #[cfg(all(windows, feature = "rust-service"))]
    q8_0_panel_count: usize,
    #[cfg(all(windows, feature = "rust-service"))]
    q8_k_ready: bool,
    #[cfg(all(windows, feature = "rust-service"))]
    q8_k_panel_count: usize,
}

#[inline(always)]
fn transpose_quads_simd<S: Simd>(
    simd: S,
    raw_input: &[f32],
    batch: usize,
    input: usize,
    start_quad: usize,
    out_quads: &mut [f32],
) {
    let quad_stride = 4 * input;
    let full_quads = batch / 4;
    let col_chunks = input / 4;
    let rem = batch % 4;
    let zero = f32x4::splat(simd, 0.0_f32);
    for (local_q, dst) in out_quads.chunks_exact_mut(quad_stride).enumerate() {
        let q = start_quad + local_q;
        let base = q * 4;
        if q < full_quads {
            let p0 = &raw_input[base * input..(base + 1) * input];
            let p1 = &raw_input[(base + 1) * input..(base + 2) * input];
            let p2 = &raw_input[(base + 2) * input..(base + 3) * input];
            let p3 = &raw_input[(base + 3) * input..(base + 4) * input];
            for c in 0..col_chunks {
                let col = c * 4;
                let cols = transpose_4x4(
                    simd,
                    [
                        f32x4::from_slice(simd, &p0[col..col + 4]),
                        f32x4::from_slice(simd, &p1[col..col + 4]),
                        f32x4::from_slice(simd, &p2[col..col + 4]),
                        f32x4::from_slice(simd, &p3[col..col + 4]),
                    ],
                );
                let dst_base = col * 4;
                cols[0].store_slice(&mut dst[dst_base..dst_base + 4]);
                cols[1].store_slice(&mut dst[dst_base + 4..dst_base + 8]);
                cols[2].store_slice(&mut dst[dst_base + 8..dst_base + 12]);
                cols[3].store_slice(&mut dst[dst_base + 12..dst_base + 16]);
            }
            for col in (col_chunks * 4)..input {
                let dst_base = col * 4;
                dst[dst_base] = p0[col];
                dst[dst_base + 1] = p1[col];
                dst[dst_base + 2] = p2[col];
                dst[dst_base + 3] = p3[col];
            }
        } else if rem > 0 {
            let p0 = &raw_input[base * input..(base + 1) * input];
            let p1 = if rem > 1 {
                &raw_input[(base + 1) * input..(base + 2) * input]
            } else {
                p0
            };
            let p2 = if rem > 2 {
                &raw_input[(base + 2) * input..(base + 3) * input]
            } else {
                p0
            };
            for c in 0..col_chunks {
                let col = c * 4;
                let r0 = f32x4::from_slice(simd, &p0[col..col + 4]);
                let r1 = if rem > 1 {
                    f32x4::from_slice(simd, &p1[col..col + 4])
                } else {
                    zero
                };
                let r2 = if rem > 2 {
                    f32x4::from_slice(simd, &p2[col..col + 4])
                } else {
                    zero
                };
                let cols = transpose_4x4(simd, [r0, r1, r2, zero]);
                let dst_base = col * 4;
                cols[0].store_slice(&mut dst[dst_base..dst_base + 4]);
                cols[1].store_slice(&mut dst[dst_base + 4..dst_base + 8]);
                cols[2].store_slice(&mut dst[dst_base + 8..dst_base + 12]);
                cols[3].store_slice(&mut dst[dst_base + 12..dst_base + 16]);
            }
            for col in (col_chunks * 4)..input {
                let dst_base = col * 4;
                dst[dst_base] = p0[col];
                dst[dst_base + 1] = if rem > 1 { p1[col] } else { 0.0 };
                dst[dst_base + 2] = if rem > 2 { p2[col] } else { 0.0 };
                dst[dst_base + 3] = 0.0;
            }
        }
    }
}

impl PreparedBatch {
    #[cfg(test)]
    pub(super) fn new(raw_input: &[f32], batch: usize, input: usize) -> Self {
        let mut prepared = Self::default();
        prepared.prepare_into(raw_input, batch, input);
        prepared
    }

    pub(super) fn clear_bounded(&mut self, max_retain: usize) {
        self.input = 0;
        self.batch = 0;
        self.num_quads = 0;
        self.num_panels16 = 0;
        self.quads_ready = false;
        self.panels16_ready = false;
        self.quads.clear();
        self.panels16.clear();
        if self.quads.capacity() > max_retain.saturating_mul(2) {
            self.quads.shrink_to(max_retain);
        }
        let p16_cap = (max_retain / 4).max(16);
        if self.panels16.capacity() > p16_cap.saturating_mul(2) {
            self.panels16.shrink_to(p16_cap);
        }
        #[cfg(all(windows, feature = "rust-service"))]
        {
            self.q8_0_ready = false;
            self.q8_0_panel_count = 0;
            self.q8_k_ready = false;
            self.q8_k_panel_count = 0;
            self.act_q8_0.clear();
            self.act_q8_0_panels8.clear();
            self.act_q8_k.clear();
            self.act_q8_k_panels8.clear();
            let q8_0_cap = (max_retain / 8).max(64);
            let q8_k_cap = (max_retain / 64).max(16);
            if self.act_q8_0.capacity() > q8_0_cap.saturating_mul(2) {
                self.act_q8_0.shrink_to(q8_0_cap);
            }
            let p8_cap = (q8_0_cap / 8).max(16);
            if self.act_q8_0_panels8.capacity() > p8_cap.saturating_mul(2) {
                self.act_q8_0_panels8.shrink_to(p8_cap);
            }
            if self.act_q8_k.capacity() > q8_k_cap.saturating_mul(2) {
                self.act_q8_k.shrink_to(q8_k_cap);
            }
            let pk8_cap = (q8_k_cap / 8).max(16);
            if self.act_q8_k_panels8.capacity() > pk8_cap.saturating_mul(2) {
                self.act_q8_k_panels8.shrink_to(pk8_cap);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn quads_capacity(&self) -> usize {
        self.quads.capacity()
    }

    /// Record batch geometry in `O(1)` without eagerly transposing `raw_input` into `quads`
    /// or quantizing activations until a projection actually consumes them.
    pub(super) fn prepare_meta(&mut self, batch: usize, input: usize) {
        self.input = input;
        self.batch = batch;
        self.num_quads = batch.div_ceil(4);
        self.num_panels16 = batch.div_ceil(16);
        self.quads_ready = false;
        self.panels16_ready = false;
        #[cfg(all(windows, feature = "rust-service"))]
        {
            self.q8_0_ready = false;
            self.q8_0_panel_count = 0;
            self.q8_k_ready = false;
            self.q8_k_panel_count = 0;
        }
    }

    /// Populate 16-position-packed `panels16` (`[num_p16][input][16]`) directly via
    /// `fill_panels16(first_p16, dst_panels)` without an intermediate `[batch, input]` matrix.
    pub(super) fn prepare_panels16_direct(
        &mut self,
        batch: usize,
        input: usize,
        workers: usize,
        fill_panels16: &(impl Fn(usize, &mut [[f32; 16]]) + Sync + ?Sized),
    ) {
        self.prepare_meta(batch, input);
        if self.num_panels16 == 0 || self.input == 0 {
            self.panels16.clear();
            self.panels16_ready = true;
            return;
        }
        let needed = self.num_panels16 * self.input;
        self.panels16.resize(needed, [0.0; 16]);
        let flat = self.panels16.as_flattened_mut();
        if workers > 1 && self.num_panels16 >= 2 && flat.len() >= 8_192 {
            row_workers::run_aligned(flat, workers, 16 * input, &|elem_off, slice| {
                let first_p16 = elem_off / (16 * input);
                let (panels_mut, _) = slice.as_chunks_mut::<16>();
                fill_panels16(first_p16, panels_mut);
            });
        } else {
            fill_panels16(0, &mut self.panels16[..needed]);
        }
        self.panels16_ready = true;
    }

    /// Populate four-position-packed `quads` on demand using parallel SIMD 4x4 transpose.
    pub(super) fn ensure_quads(&mut self, raw_input: &[f32], workers: usize) {
        if self.quads_ready {
            return;
        }
        if self.num_quads == 0 || self.input == 0 {
            self.quads.clear();
            self.quads_ready = true;
            return;
        }
        let needed = self.num_quads * self.input;
        self.quads.resize(needed, [0.0; 4]);
        let level = simd_level();
        let batch = self.batch;
        let input = self.input;
        let flat = self.quads.as_flattened_mut();
        if workers > 1 && self.num_quads >= 2 && flat.len() >= 8_192 {
            row_workers::run_aligned(flat, workers, 4 * input, &|elem_off, slice| {
                let first_quad = elem_off / (4 * input);
                dispatch!(
                    level,
                    simd => transpose_quads_simd(simd, raw_input, batch, input, first_quad, slice)
                );
            });
        } else {
            dispatch!(
                level,
                simd => transpose_quads_simd(simd, raw_input, batch, input, 0, flat)
            );
        }
        self.quads_ready = true;
    }

    #[cfg(test)]
    pub(super) fn prepare_into(&mut self, raw_input: &[f32], batch: usize, input: usize) {
        self.prepare_meta(batch, input);
        self.ensure_quads(raw_input, 1);
    }

    pub(super) const fn batch(&self) -> usize {
        self.batch
    }

    pub(super) const fn input(&self) -> usize {
        self.input
    }
}

/// Return `true` if every sample is finite and within `[-1.0, 1.0]`.
pub(super) fn pcm_in_unit_range(pcm: &[f32]) -> bool {
    let level = simd_level();
    dispatch!(level, simd => pcm_in_unit_range_simd(simd, pcm))
}

#[inline(always)]
fn pcm_in_unit_range_simd<S: Simd>(simd: S, pcm: &[f32]) -> bool {
    let min_v = f32x4::splat(simd, -1.0_f32);
    let max_v = f32x4::splat(simd, 1.0_f32);
    let (chunks, tail) = pcm.as_chunks::<4>();
    for chunk in chunks {
        let v = f32x4::from_slice(simd, chunk);
        let valid = v.simd_ge(min_v) & v.simd_le(max_v);
        if !valid.all_true() {
            return false;
        }
    }
    tail.iter()
        .all(|sample| sample.is_finite() && (-1.0..=1.0).contains(sample))
}

#[inline(always)]
fn half_scale(bytes: &[u8]) -> f32 {
    bonsai_ternary::half_to_float(u16::from_le_bytes([bytes[0], bytes[1]]))
}

#[inline]
pub(super) const fn unpack_q4_k_scale_min(group: usize, packed: &[u8]) -> (u8, u8) {
    bonsai_ternary::unpack_q4_k_scale_min(group, packed)
}

/// Decode one row of `Q4_K` super-blocks (`144` bytes / `256` elements) into `out`.
pub(super) fn decode_q4_k_row(row_bytes: &[u8], out: &mut [f32]) {
    for (block, dst_block) in row_bytes
        .as_chunks::<144>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<256>().0)
    {
        bonsai_artifacts::speech_quant::decode_q4_k_block(block, dst_block);
    }
}

/// Decode one row of `Q6_K` super-blocks (`210` bytes / `256` elements) into `out`.
pub(super) fn decode_q6_k_row(row_bytes: &[u8], out: &mut [f32]) {
    for (block, dst_block) in row_bytes
        .as_chunks::<210>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<256>().0)
    {
        bonsai_artifacts::speech_quant::decode_q6_k_block(block, dst_block);
    }
}

#[inline(always)]
fn unsigned_lanes<S: Simd>(simd: S, bytes: u8x16<S>) -> [f32x4<S>; 4] {
    let (lo, hi) = simd.widen_u8x16(bytes);
    let (a, b) = simd.widen_u16x8(lo);
    let (c, d) = simd.widen_u16x8(hi);
    [a, b, c, d].map(|value| simd.cvt_f32_u32x4(value))
}

#[inline(always)]
fn signed_lanes<S: Simd>(simd: S, bytes: u8x16<S>) -> [f32x4<S>; 4] {
    let (lo, hi) = simd.widen_i8x16(bytes.bitcast());
    let (a, b) = simd.widen_i16x8(lo);
    let (c, d) = simd.widen_i16x8(hi);
    [a, b, c, d].map(|value| simd.cvt_f32_i32x4(value))
}

#[inline(always)]
fn transpose_4x4<S: Simd>(simd: S, rows: [f32x4<S>; 4]) -> [f32x4<S>; 4] {
    let t0 = simd.zip_low_f32x4(rows[0], rows[1]);
    let t1 = simd.zip_high_f32x4(rows[0], rows[1]);
    let t2 = simd.zip_low_f32x4(rows[2], rows[3]);
    let t3 = simd.zip_high_f32x4(rows[2], rows[3]);
    let c0: f32x4<S> = simd.zip_low_u64x2(t0.bitcast(), t2.bitcast()).bitcast();
    let c1: f32x4<S> = simd.zip_high_u64x2(t0.bitcast(), t2.bitcast()).bitcast();
    let c2: f32x4<S> = simd.zip_low_u64x2(t1.bitcast(), t3.bitcast()).bitcast();
    let c3: f32x4<S> = simd.zip_high_u64x2(t1.bitcast(), t3.bitcast()).bitcast();
    [c0, c1, c2, c3]
}

#[inline(always)]
fn single_f32_4rows<S: Simd>(simd: S, rows: [&[f32]; 4], input: &[f32], out: &mut [f32]) {
    let mut acc = f32x4::splat(simd, 0.0_f32);
    let len = input.len();
    let chunks = len / 4;
    for chunk_idx in 0..chunks {
        let base = chunk_idx * 4;
        let r0 = f32x4::from_slice(simd, &rows[0][base..base + 4]);
        let r1 = f32x4::from_slice(simd, &rows[1][base..base + 4]);
        let r2 = f32x4::from_slice(simd, &rows[2][base..base + 4]);
        let r3 = f32x4::from_slice(simd, &rows[3][base..base + 4]);
        let cols = transpose_4x4(simd, [r0, r1, r2, r3]);
        for k in 0..4 {
            let act = f32x4::splat(simd, input[base + k]);
            acc += cols[k] * act;
        }
    }
    for col in (chunks * 4)..len {
        let w = f32x4::from_slice(
            simd,
            &[rows[0][col], rows[1][col], rows[2][col], rows[3][col]],
        );
        acc += w * f32x4::splat(simd, input[col]);
    }
    acc.store_slice(out);
}

#[inline(always)]
fn single_q8_4rows<S: Simd>(simd: S, rows: [&[u8]; 4], input: &[f32], out: &mut [f32]) {
    let mut acc = f32x4::splat(simd, 0.0_f32);
    let blocks = input.len() / 32;
    for block_idx in 0..blocks {
        let b_off = block_idx * 34;
        let i_off = block_idx * 32;
        let s0 = f32x4::splat(simd, half_scale(&rows[0][b_off..b_off + 2]));
        let s1 = f32x4::splat(simd, half_scale(&rows[1][b_off..b_off + 2]));
        let s2 = f32x4::splat(simd, half_scale(&rows[2][b_off..b_off + 2]));
        let s3 = f32x4::splat(simd, half_scale(&rows[3][b_off..b_off + 2]));
        for part in 0..2 {
            let q_off = b_off + 2 + part * 16;
            let p_off = i_off + part * 16;
            let q0 = signed_lanes(simd, u8x16::from_slice(simd, &rows[0][q_off..q_off + 16]));
            let q1 = signed_lanes(simd, u8x16::from_slice(simd, &rows[1][q_off..q_off + 16]));
            let q2 = signed_lanes(simd, u8x16::from_slice(simd, &rows[2][q_off..q_off + 16]));
            let q3 = signed_lanes(simd, u8x16::from_slice(simd, &rows[3][q_off..q_off + 16]));
            for group in 0..4 {
                let col_base = p_off + group * 4;
                let w0 = s0 * q0[group];
                let w1 = s1 * q1[group];
                let w2 = s2 * q2[group];
                let w3 = s3 * q3[group];
                let cols = transpose_4x4(simd, [w0, w1, w2, w3]);
                for k in 0..4 {
                    acc += cols[k] * f32x4::splat(simd, input[col_base + k]);
                }
            }
        }
    }
    acc.store_slice(out);
}

#[inline(always)]
fn single_q8_1row<S: Simd>(simd: S, row: &[u8], input: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (block, activations) in row
        .as_chunks::<34>()
        .0
        .iter()
        .zip(input.as_chunks::<32>().0)
    {
        let scale = f32x4::splat(simd, half_scale(&block[..2]));
        let q_lo = signed_lanes(simd, u8x16::from_slice(simd, &block[2..18]));
        let q_hi = signed_lanes(simd, u8x16::from_slice(simd, &block[18..34]));
        for (group_idx, q) in q_lo.into_iter().chain(q_hi).enumerate() {
            let w = scale * q;
            let a = f32x4::from_slice(simd, &activations[group_idx * 4..group_idx * 4 + 4]);
            let prod: [f32; 4] = (w * a).into();
            acc += prod[0];
            acc += prod[1];
            acc += prod[2];
            acc += prod[3];
        }
    }
    acc
}

#[inline(always)]
fn single_f32_1row(row: &[f32], input: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (weight, activation) in row.iter().zip(input) {
        acc += *weight * *activation;
    }
    acc
}

#[cfg(test)]
fn dot_q4_k_row_scalar(row_bytes: &[u8], input: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (block, in_block) in row_bytes
        .as_chunks::<144>()
        .0
        .iter()
        .zip(input.as_chunks::<256>().0)
    {
        let d = half_scale(&block[0..2]);
        let dmin = half_scale(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];
        for chunk_idx in 0..4 {
            let (s_lo, m_lo) = unpack_q4_k_scale_min(chunk_idx * 2, scales);
            let (s_hi, m_hi) = unpack_q4_k_scale_min(chunk_idx * 2 + 1, scales);
            let sc_lo = d * f32::from(s_lo);
            let min_lo = dmin * f32::from(m_lo);
            let sc_hi = d * f32::from(s_hi);
            let min_hi = dmin * f32::from(m_hi);
            let q_chunk = &qs[chunk_idx * 32..(chunk_idx + 1) * 32];
            let in_lo = &in_block[chunk_idx * 64..chunk_idx * 64 + 32];
            for (&q, &a) in q_chunk.iter().zip(in_lo) {
                sum += (sc_lo * f32::from(q & 0x0f) - min_lo) * a;
            }
            let in_hi = &in_block[chunk_idx * 64 + 32..chunk_idx * 64 + 64];
            for (&q, &a) in q_chunk.iter().zip(in_hi) {
                sum += (sc_hi * f32::from(q >> 4) - min_hi) * a;
            }
        }
    }
    sum
}

#[cfg(test)]
fn dot_q6_k_row_scalar(row_bytes: &[u8], input: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (block, in_block) in row_bytes
        .as_chunks::<210>()
        .0
        .iter()
        .zip(input.as_chunks::<256>().0)
    {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let d = half_scale(&block[208..210]);
        for n128 in 0..2 {
            let ql_s = &ql[n128 * 64..];
            let qh_s = &qh[n128 * 32..];
            let sc_s = &scales[n128 * 8..];
            let in_s = &in_block[n128 * 128..];
            for l in 0..32 {
                let is = l / 16;
                let ql0 = ql_s[l];
                let ql1 = ql_s[l + 32];
                let qh_v = qh_s[l];
                let q1 = i16::from((ql0 & 0x0f) | ((qh_v & 3) << 4)) - 32;
                let q2 = i16::from((ql1 & 0x0f) | (((qh_v >> 2) & 3) << 4)) - 32;
                let q3 = i16::from((ql0 >> 4) | (((qh_v >> 4) & 3) << 4)) - 32;
                let q4 = i16::from((ql1 >> 4) | (((qh_v >> 6) & 3) << 4)) - 32;
                sum += ((d * f32::from(sc_s[is].cast_signed())) * f32::from(q1)) * in_s[l];
                sum += ((d * f32::from(sc_s[is + 2].cast_signed())) * f32::from(q2)) * in_s[l + 32];
                sum += ((d * f32::from(sc_s[is + 4].cast_signed())) * f32::from(q3)) * in_s[l + 64];
                sum += ((d * f32::from(sc_s[is + 6].cast_signed())) * f32::from(q4)) * in_s[l + 96];
            }
        }
    }
    sum
}

#[inline(always)]
fn single_q4_k_4rows<S: Simd>(simd: S, rows: [&[u8]; 4], input: &[f32], out: &mut [f32]) {
    let mut acc = f32x4::splat(simd, 0.0_f32);
    let mask_0f = u8x16::splat(simd, 0x0f);
    let blocks = input.len() / 256;
    for block_idx in 0..blocks {
        let b_off = block_idx * 144;
        let i_off = block_idx * 256;
        let d_dmin = rows.map(|row| {
            (
                half_scale(&row[b_off..b_off + 2]),
                half_scale(&row[b_off + 2..b_off + 4]),
                &row[b_off + 4..b_off + 16],
            )
        });
        for chunk_idx in 0..4 {
            let params = d_dmin.map(|(d, dmin, scales)| {
                let (s_lo, m_lo) = unpack_q4_k_scale_min(chunk_idx * 2, scales);
                let (s_hi, m_hi) = unpack_q4_k_scale_min(chunk_idx * 2 + 1, scales);
                (
                    (
                        f32x4::splat(simd, d * f32::from(s_lo)),
                        f32x4::splat(simd, dmin * f32::from(m_lo)),
                    ),
                    (
                        f32x4::splat(simd, d * f32::from(s_hi)),
                        f32x4::splat(simd, dmin * f32::from(m_hi)),
                    ),
                )
            });
            let qs_base = b_off + 16 + chunk_idx * 32;
            let in_base = i_off + chunk_idx * 64;
            for (half_idx, is_hi) in [false, true].into_iter().enumerate() {
                let p_off = in_base + half_idx * 32;
                for part in 0..2 {
                    let q_off = qs_base + part * 16;
                    let col_part = p_off + part * 16;
                    let weights: [[f32x4<S>; 4]; 4] = std::array::from_fn(|r| {
                        let raw = u8x16::from_slice(simd, &rows[r][q_off..q_off + 16]);
                        let nibs = if is_hi { raw >> 4 } else { raw & mask_0f };
                        let (sc, min) = if is_hi { params[r].1 } else { params[r].0 };
                        unsigned_lanes(simd, nibs).map(|qv| sc * qv - min)
                    });
                    for group in 0..4 {
                        let col_base = col_part + group * 4;
                        let cols = transpose_4x4(
                            simd,
                            [
                                weights[0][group],
                                weights[1][group],
                                weights[2][group],
                                weights[3][group],
                            ],
                        );
                        for k in 0..4 {
                            acc += cols[k] * f32x4::splat(simd, input[col_base + k]);
                        }
                    }
                }
            }
        }
    }
    acc.store_slice(out);
}

#[inline(always)]
fn single_q4_k_1row<S: Simd>(simd: S, row: &[u8], input: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    let mask_0f = u8x16::splat(simd, 0x0f);
    for (block, in_block) in row
        .as_chunks::<144>()
        .0
        .iter()
        .zip(input.as_chunks::<256>().0)
    {
        let d = half_scale(&block[0..2]);
        let dmin = half_scale(&block[2..4]);
        let scales = &block[4..16];
        let qs = &block[16..144];
        for chunk_idx in 0..4 {
            let (s_lo, m_lo) = unpack_q4_k_scale_min(chunk_idx * 2, scales);
            let (s_hi, m_hi) = unpack_q4_k_scale_min(chunk_idx * 2 + 1, scales);
            let sc_lo = f32x4::splat(simd, d * f32::from(s_lo));
            let min_lo = f32x4::splat(simd, dmin * f32::from(m_lo));
            let sc_hi = f32x4::splat(simd, d * f32::from(s_hi));
            let min_hi = f32x4::splat(simd, dmin * f32::from(m_hi));
            let qs_base = chunk_idx * 32;
            let in_base = chunk_idx * 64;
            for (half_idx, is_hi) in [false, true].into_iter().enumerate() {
                let (sc, min) = if is_hi {
                    (sc_hi, min_hi)
                } else {
                    (sc_lo, min_lo)
                };
                let p_off = in_base + half_idx * 32;
                for part in 0..2 {
                    let q_off = qs_base + part * 16;
                    let col_part = p_off + part * 16;
                    let raw = u8x16::from_slice(simd, &qs[q_off..q_off + 16]);
                    let nibs = if is_hi { raw >> 4 } else { raw & mask_0f };
                    for (group_idx, qv) in unsigned_lanes(simd, nibs).into_iter().enumerate() {
                        let w = sc * qv - min;
                        let col_base = col_part + group_idx * 4;
                        let a = f32x4::from_slice(simd, &in_block[col_base..col_base + 4]);
                        let prod: [f32; 4] = (w * a).into();
                        acc += prod[0];
                        acc += prod[1];
                        acc += prod[2];
                        acc += prod[3];
                    }
                }
            }
        }
    }
    acc
}

#[inline(always)]
fn single_q6_k_4rows<S: Simd>(simd: S, rows: [&[u8]; 4], input: &[f32], out: &mut [f32]) {
    let mut acc = f32x4::splat(simd, 0.0_f32);
    let mask_0f = u8x16::splat(simd, 0x0f);
    let mask_03 = u8x16::splat(simd, 0x03);
    let thirty_two = f32x4::splat(simd, 32.0_f32);
    let blocks = input.len() / 256;
    for block_idx in 0..blocks {
        let b_off = block_idx * 210;
        let i_off = block_idx * 256;
        let d = rows.map(|row| half_scale(&row[b_off + 208..b_off + 210]));
        for n128 in 0..2 {
            let ql_base = b_off + n128 * 64;
            let qh_base = b_off + 128 + n128 * 32;
            let sc_base = b_off + 192 + n128 * 8;
            let in_base = i_off + n128 * 128;
            for part in 0..2 {
                let p_off = part * 16;
                let dequant_q = |r: usize, scale_idx: usize, quants: u8x16<S>| -> [f32x4<S>; 4] {
                    let sc = f32x4::splat(
                        simd,
                        d[r] * f32::from(rows[r][sc_base + scale_idx].cast_signed()),
                    );
                    unsigned_lanes(simd, quants).map(|qv| sc * (qv - thirty_two))
                };
                let weights: [[[f32x4<S>; 4]; 4]; 4] = std::array::from_fn(|r| {
                    let ql0 =
                        u8x16::from_slice(simd, &rows[r][ql_base + p_off..ql_base + p_off + 16]);
                    let ql1 = u8x16::from_slice(
                        simd,
                        &rows[r][ql_base + 32 + p_off..ql_base + 32 + p_off + 16],
                    );
                    let qh_v =
                        u8x16::from_slice(simd, &rows[r][qh_base + p_off..qh_base + p_off + 16]);
                    let q1 = (ql0 & mask_0f) | ((qh_v & mask_03) << 4);
                    let q2 = (ql1 & mask_0f) | (((qh_v >> 2) & mask_03) << 4);
                    let q3 = (ql0 >> 4) | (((qh_v >> 4) & mask_03) << 4);
                    let q4 = (ql1 >> 4) | (((qh_v >> 6) & mask_03) << 4);
                    [
                        dequant_q(r, part, q1),
                        dequant_q(r, part + 2, q2),
                        dequant_q(r, part + 4, q3),
                        dequant_q(r, part + 6, q4),
                    ]
                });
                for group in 0..4 {
                    let l_base = p_off + group * 4;
                    let c1 = transpose_4x4(
                        simd,
                        [
                            weights[0][0][group],
                            weights[1][0][group],
                            weights[2][0][group],
                            weights[3][0][group],
                        ],
                    );
                    let c2 = transpose_4x4(
                        simd,
                        [
                            weights[0][1][group],
                            weights[1][1][group],
                            weights[2][1][group],
                            weights[3][1][group],
                        ],
                    );
                    let c3 = transpose_4x4(
                        simd,
                        [
                            weights[0][2][group],
                            weights[1][2][group],
                            weights[2][2][group],
                            weights[3][2][group],
                        ],
                    );
                    let c4 = transpose_4x4(
                        simd,
                        [
                            weights[0][3][group],
                            weights[1][3][group],
                            weights[2][3][group],
                            weights[3][3][group],
                        ],
                    );
                    for k in 0..4 {
                        let col = in_base + l_base + k;
                        acc += c1[k] * f32x4::splat(simd, input[col]);
                        acc += c2[k] * f32x4::splat(simd, input[col + 32]);
                        acc += c3[k] * f32x4::splat(simd, input[col + 64]);
                        acc += c4[k] * f32x4::splat(simd, input[col + 96]);
                    }
                }
            }
        }
    }
    acc.store_slice(out);
}

#[inline(always)]
fn single_q6_k_1row<S: Simd>(simd: S, row: &[u8], input: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    let mask_0f = u8x16::splat(simd, 0x0f);
    let mask_03 = u8x16::splat(simd, 0x03);
    let thirty_two = f32x4::splat(simd, 32.0_f32);
    for (block, in_block) in row
        .as_chunks::<210>()
        .0
        .iter()
        .zip(input.as_chunks::<256>().0)
    {
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let d = half_scale(&block[208..210]);
        for n128 in 0..2 {
            let ql_s = &ql[n128 * 64..];
            let qh_s = &qh[n128 * 32..];
            let sc_s = &scales[n128 * 8..];
            let in_s = &in_block[n128 * 128..];
            for part in 0..2 {
                let p_off = part * 16;
                let ql0 = u8x16::from_slice(simd, &ql_s[p_off..p_off + 16]);
                let ql1 = u8x16::from_slice(simd, &ql_s[32 + p_off..32 + p_off + 16]);
                let qh_v = u8x16::from_slice(simd, &qh_s[p_off..p_off + 16]);
                let dequant = |scale_idx: usize, quants: u8x16<S>| -> [f32x4<S>; 4] {
                    let sc = f32x4::splat(simd, d * f32::from(sc_s[scale_idx].cast_signed()));
                    unsigned_lanes(simd, quants).map(|qv| sc * (qv - thirty_two))
                };
                let w1 = dequant(part, (ql0 & mask_0f) | ((qh_v & mask_03) << 4));
                let w2 = dequant(part + 2, (ql1 & mask_0f) | (((qh_v >> 2) & mask_03) << 4));
                let w3 = dequant(part + 4, (ql0 >> 4) | (((qh_v >> 4) & mask_03) << 4));
                let w4 = dequant(part + 6, (ql1 >> 4) | (((qh_v >> 6) & mask_03) << 4));
                for group in 0..4 {
                    let l_base = p_off + group * 4;
                    let p1: [f32; 4] =
                        (w1[group] * f32x4::from_slice(simd, &in_s[l_base..l_base + 4])).into();
                    let p2: [f32; 4] = (w2[group]
                        * f32x4::from_slice(simd, &in_s[l_base + 32..l_base + 36]))
                    .into();
                    let p3: [f32; 4] = (w3[group]
                        * f32x4::from_slice(simd, &in_s[l_base + 64..l_base + 68]))
                    .into();
                    let p4: [f32; 4] = (w4[group]
                        * f32x4::from_slice(simd, &in_s[l_base + 96..l_base + 100]))
                    .into();
                    for k in 0..4 {
                        acc += p1[k];
                        acc += p2[k];
                        acc += p3[k];
                        acc += p4[k];
                    }
                }
            }
        }
    }
    acc
}

#[inline(always)]
fn four_rows<T>(data: &[T], start_row: usize, stride: usize) -> [&[T]; 4] {
    let row0 = start_row * stride;
    std::array::from_fn(|r| &data[row0 + r * stride..row0 + (r + 1) * stride])
}

#[inline(always)]
fn single_rows_simd<S: Simd>(
    simd: S,
    weights: WeightMatrix<'_>,
    start_row: usize,
    input: &[f32],
    out: &mut [f32],
) {
    let width = weights.input;
    let mut processed = 0;
    match weights.data {
        WeightSlice::Float(data) => {
            for dst in out.as_chunks_mut::<4>().0 {
                single_f32_4rows(
                    simd,
                    four_rows(data, start_row + processed, width),
                    input,
                    dst,
                );
                processed += 4;
            }
            for (local_idx, dst) in out[processed..].iter_mut().enumerate() {
                let off = (start_row + processed + local_idx) * width;
                *dst = single_f32_1row(&data[off..off + width], input);
            }
        }
        WeightSlice::Q8(data) => {
            let row_bytes = width / 32 * 34;
            for dst in out.as_chunks_mut::<4>().0 {
                single_q8_4rows(
                    simd,
                    four_rows(data, start_row + processed, row_bytes),
                    input,
                    dst,
                );
                processed += 4;
            }
            for (local_idx, dst) in out[processed..].iter_mut().enumerate() {
                let off = (start_row + processed + local_idx) * row_bytes;
                *dst = single_q8_1row(simd, &data[off..off + row_bytes], input);
            }
        }
        WeightSlice::Q4K(data) => {
            let row_bytes = width / 256 * 144;
            for dst in out.as_chunks_mut::<4>().0 {
                single_q4_k_4rows(
                    simd,
                    four_rows(data, start_row + processed, row_bytes),
                    input,
                    dst,
                );
                processed += 4;
            }
            for (local_idx, dst) in out[processed..].iter_mut().enumerate() {
                let off = (start_row + processed + local_idx) * row_bytes;
                *dst = single_q4_k_1row(simd, &data[off..off + row_bytes], input);
            }
        }
        #[cfg(all(windows, feature = "rust-service"))]
        WeightSlice::RepackedQ4K8(_) | WeightSlice::RepackedQ8_0_8(_) => {}
        WeightSlice::Q6K(data) => {
            let row_bytes = width / 256 * 210;
            for dst in out.as_chunks_mut::<4>().0 {
                single_q6_k_4rows(
                    simd,
                    four_rows(data, start_row + processed, row_bytes),
                    input,
                    dst,
                );
                processed += 4;
            }
            for (local_idx, dst) in out[processed..].iter_mut().enumerate() {
                let off = (start_row + processed + local_idx) * row_bytes;
                *dst = single_q6_k_1row(simd, &data[off..off + row_bytes], input);
            }
        }
    }
}

#[cfg(all(windows, feature = "rust-service"))]
fn run_single_rows_quant<A>(
    data: &[u8],
    start_row: usize,
    row_bytes: usize,
    act: &[A],
    out: &mut [f32],
    dot4: impl Fn([&[u8]; 4], &[A]) -> [f32; 4],
    dot1: impl Fn(&[u8], &[A]) -> f32,
) {
    let mut processed = 0;
    for dst in out.as_chunks_mut::<4>().0 {
        *dst = dot4(four_rows(data, start_row + processed, row_bytes), act);
        processed += 4;
    }
    for (local_idx, dst) in out[processed..].iter_mut().enumerate() {
        let off = (start_row + processed + local_idx) * row_bytes;
        *dst = dot1(&data[off..off + row_bytes], act);
    }
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Executes repacked 8-row quantized decode strips with optional 8-row tail alignment."
)]
fn run_single_rows_repacked8<A>(
    data: &[u8],
    width: usize,
    block_elems: usize,
    strip_block_bytes: usize,
    start_row: usize,
    act: &[A],
    out: &mut [f32],
    dot_strips: impl Fn(&[u8], usize, usize, &[A], &mut [f32]),
    dot_strip: impl Fn(&[u8], &[A]) -> [f32; 8],
) {
    let strip_bytes = (width / block_elems) * strip_block_bytes;
    let mut idx = 0_usize;
    while idx < out.len() {
        let abs_row = start_row + idx;
        let strip_idx = abs_row / 8;
        let lane = abs_row % 8;
        if lane == 0 && out.len() - idx >= 8 {
            let strip_count = (out.len() - idx) / 8;
            let take = strip_count * 8;
            dot_strips(data, strip_idx, strip_count, act, &mut out[idx..idx + take]);
            idx += take;
            continue;
        }
        let strip = &data[strip_idx * strip_bytes..(strip_idx + 1) * strip_bytes];
        let vals = dot_strip(strip, act);
        let take = (8 - lane).min(out.len() - idx);
        out[idx..idx + take].copy_from_slice(&vals[lane..lane + take]);
        idx += take;
    }
}

#[cfg(all(test, windows, feature = "rust-service"))]
fn run_single_rows_repacked_q4_k(
    caps: Arm64QuantCaps,
    data: &[u8],
    width: usize,
    start_row: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    run_single_rows_repacked8(
        data,
        width,
        quant_kernels::QK_K,
        quant_kernels::Q4_K_REPACK8_BLOCK_BYTES,
        start_row,
        act,
        out,
        |d, strip_idx, strip_count, a, o| {
            quant_kernels::dot_q4_k_repacked8_finite_scales_strips(
                caps,
                d,
                strip_idx,
                strip_count,
                a,
                o,
            );
        },
        |strip, a| quant_kernels::dot_q4_k_repacked8(caps, strip, a),
    );
}

#[cfg(all(windows, feature = "rust-service"))]
#[inline(always)]
fn eight_rows<T>(data: &[T], start_row: usize, stride: usize) -> [&[T]; 8] {
    let row0 = start_row * stride;
    std::array::from_fn(|r| &data[row0 + r * stride..row0 + (r + 1) * stride])
}

#[cfg(all(windows, feature = "rust-service"))]
std::thread_local! {
    static DECODE_ACT_Q8_0: std::cell::RefCell<Vec<Q8_0ActBlock>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static DECODE_ACT_Q8_K: std::cell::RefCell<Vec<Q8_KActBlock>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(all(windows, feature = "rust-service"))]
fn with_decode_act_buffers<'a>(
    weights: impl IntoIterator<Item = WeightMatrix<'a>>,
    input: &[f32],
    width: usize,
    workers: usize,
    body: impl FnOnce(Arm64QuantCaps, &[Q8_0ActBlock], &[Q8_KActBlock]),
) {
    let (need_q8_0, need_q8_k) = activation_needs(weights);
    DECODE_ACT_Q8_0.with(|q8_cell| {
        DECODE_ACT_Q8_K.with(|qk_cell| {
            if let (Ok(mut q8_guard), Ok(mut qk_guard)) =
                (q8_cell.try_borrow_mut(), qk_cell.try_borrow_mut())
            {
                let caps = quantize_batch_activations_flags(
                    need_q8_0,
                    need_q8_k,
                    input,
                    1,
                    width,
                    workers,
                    &mut q8_guard,
                    &mut qk_guard,
                );
                body(caps, &q8_guard, &qk_guard);
            } else {
                let mut q8_fallback = Vec::new();
                let mut qk_fallback = Vec::new();
                let caps = quantize_batch_activations_flags(
                    need_q8_0,
                    need_q8_k,
                    input,
                    1,
                    width,
                    workers,
                    &mut q8_fallback,
                    &mut qk_fallback,
                );
                body(caps, &q8_fallback, &qk_fallback);
            }
        });
    });
}

#[cfg(all(windows, feature = "rust-service"))]
#[inline(always)]
const fn quant_row_align(data: WeightSlice<'_>) -> usize {
    match data {
        WeightSlice::Q8(_)
        | WeightSlice::RepackedQ8_0_8(_)
        | WeightSlice::RepackedQ4K8(_)
        | WeightSlice::Q6K(_) => 8,
        WeightSlice::Q4K(_) | WeightSlice::Float(_) => 4,
    }
}

#[cfg(all(windows, feature = "rust-service"))]
fn run_single_rows_quant8_strips<A>(
    data: &[u8],
    start_row: usize,
    row_bytes: usize,
    act: &[A],
    out: &mut [f32],
    dot_strips: impl Fn(&[u8], usize, usize, &[A], &mut [f32]),
    dot4: impl Fn([&[u8]; 4], &[A]) -> [f32; 4],
    dot1: impl Fn(&[u8], &[A]) -> f32,
) {
    let full_strips = out.len() / 8;
    if full_strips > 0 {
        dot_strips(
            data,
            start_row,
            full_strips,
            act,
            &mut out[..full_strips * 8],
        );
    }
    let processed = full_strips * 8;
    let mut rem = out.len() - processed;
    let mut cur_off = processed;
    if rem >= 4 {
        let four = dot4(four_rows(data, start_row + cur_off, row_bytes), act);
        out[cur_off..cur_off + 4].copy_from_slice(&four);
        cur_off += 4;
        rem -= 4;
    }
    for local_idx in 0..rem {
        let off = (start_row + cur_off + local_idx) * row_bytes;
        out[cur_off + local_idx] = dot1(&data[off..off + row_bytes], act);
    }
}

#[cfg(all(windows, feature = "rust-service"))]
fn single_rows_quant_arm64(
    caps: Arm64QuantCaps,
    weights: WeightMatrix<'_>,
    start_row: usize,
    act_q8_0: &[Q8_0ActBlock],
    act_q8_k: &[Q8_KActBlock],
    out: &mut [f32],
) {
    let width = weights.input;
    match weights.data {
        WeightSlice::Q8(data) => run_single_rows_quant8_strips(
            data,
            start_row,
            width / 32 * 34,
            act_q8_0,
            out,
            |d, sr, sc, a, o| {
                quant_kernels::dot_q8_0_16rows_finite_scales_strips(caps, d, sr, sc, a, o)
            },
            |rows, a| quant_kernels::dot_q8_0_4rows(caps, rows, a),
            |row, a| quant_kernels::dot_q8_0_row(caps, row, a),
        ),
        WeightSlice::RepackedQ8_0_8(data) => run_single_rows_repacked8(
            data,
            width,
            quant_kernels::Q8_0_BLOCK_ELEMENTS,
            quant_kernels::REPACKED_Q8_0_8_BLOCK_BYTES,
            start_row,
            act_q8_0,
            out,
            |d, strip_idx, strip_count, a, o| {
                // RepackedQ8_0_8 scales are validated finite at load time in decoder.rs and repack_q8_0_8rows.
                quant_kernels::dot_repacked_q8_0_16_finite_scales_strips(
                    caps,
                    d,
                    strip_idx,
                    strip_count,
                    a,
                    o,
                );
            },
            |strip, a| quant_kernels::dot_repacked_q8_0_8_finite_scales(caps, strip, a),
        ),
        WeightSlice::Q4K(data) => run_single_rows_quant(
            data,
            start_row,
            width / 256 * 144,
            act_q8_k,
            out,
            |rows, a| quant_kernels::dot_q4_k_4rows(caps, rows, a),
            |row, a| quant_kernels::dot_q4_k_row(caps, row, a),
        ),
        WeightSlice::RepackedQ4K8(data) => run_single_rows_repacked8(
            data,
            width,
            quant_kernels::QK_K,
            quant_kernels::Q4_K_REPACK8_BLOCK_BYTES,
            start_row,
            act_q8_k,
            out,
            |d, strip_idx, strip_count, a, o| {
                // RepackedQ4K8 scales are validated finite at load time in decoder.rs and repack_q4_k_8rows.
                quant_kernels::dot_q4_k_repacked8_finite_scales_strips(
                    caps,
                    d,
                    strip_idx,
                    strip_count,
                    a,
                    o,
                );
            },
            |strip, a| quant_kernels::dot_q4_k_repacked8(caps, strip, a),
        ),
        WeightSlice::Q6K(data) => run_single_rows_quant8_strips(
            data,
            start_row,
            width / 256 * 210,
            act_q8_k,
            out,
            |d, sr, sc, a, o| {
                quant_kernels::dot_q6_k_8rows_finite_scales_strips(caps, d, sr, sc, a, o)
            },
            |rows, a| quant_kernels::dot_q6_k_4rows(caps, rows, a),
            |row, a| quant_kernels::dot_q6_k_row(caps, row, a),
        ),
        WeightSlice::Float(_) => {}
    }
}

#[inline(always)]
fn effective_matmul_row_align(base_align: usize, rows: usize, workers: usize) -> usize {
    let requested = workers.clamp(1, crate::threads::MAX_WORKERS);
    let base = base_align.max(1);
    if base < 8 && rows >= requested.saturating_mul(8) {
        8
    } else {
        base
    }
}

/// Bit-exact matrix-vector multiplication across `1x4` SIMD tiles (or ARM64 `SDOT` kernels) and `row_workers`.
pub(super) fn multiply_single_into(
    weights: WeightMatrix<'_>,
    input: &[f32],
    workers: usize,
    out: &mut [f32],
) {
    #[cfg(all(windows, feature = "rust-service"))]
    if !matches!(weights.data, WeightSlice::Float(_)) {
        let align = effective_matmul_row_align(quant_row_align(weights.data), out.len(), workers);
        with_decode_act_buffers(
            [weights],
            input,
            weights.input,
            workers,
            |caps, act_q8_0, act_q8_k| {
                row_workers::run_aligned(out, workers, align, &|start_row, slice| {
                    single_rows_quant_arm64(caps, weights, start_row, act_q8_0, act_q8_k, slice);
                });
            },
        );
        return;
    }
    let level = simd_level();
    let align = effective_matmul_row_align(4, out.len(), workers);
    row_workers::run_aligned(out, workers, align, &|start_row, slice| {
        dispatch!(level, simd => single_rows_simd(simd, weights, start_row, input, slice));
    });
}

fn run_single_group_with_acts(
    targets: &mut [(WeightMatrix<'_>, &mut [f32])],
    input: &[f32],
    workers: usize,
    scratch: &mut Vec<f32>,
    #[cfg(all(windows, feature = "rust-service"))] caps: Arm64QuantCaps,
    #[cfg(all(windows, feature = "rust-service"))] act_q8_0: &[Q8_0ActBlock],
    #[cfg(all(windows, feature = "rust-service"))] act_q8_k: &[Q8_KActBlock],
) {
    let level = simd_level();
    if workers <= 1 {
        for (weights, out) in targets.iter_mut() {
            #[cfg(all(windows, feature = "rust-service"))]
            if !matches!(weights.data, WeightSlice::Float(_)) {
                single_rows_quant_arm64(caps, *weights, 0, act_q8_0, act_q8_k, out);
                continue;
            }
            dispatch!(level, simd => single_rows_simd(simd, *weights, 0, input, out));
        }
        return;
    }

    #[cfg(all(windows, feature = "rust-service"))]
    let base_align = targets
        .iter()
        .map(|(w, _)| quant_row_align(w.data))
        .max()
        .unwrap_or(4);
    #[cfg(not(all(windows, feature = "rust-service")))]
    let base_align = 4_usize;
    let total_out: usize = targets.iter().map(|(w, _)| w.output).sum();
    let row_align = effective_matmul_row_align(base_align, total_out, workers);

    let mut offsets = [0_usize; 4];
    let mut padded_total = 0_usize;
    for (idx, (weights, _)) in targets.iter().enumerate() {
        offsets[idx] = padded_total;
        padded_total += weights.output.next_multiple_of(row_align);
    }
    scratch.resize(padded_total, 0.0);
    let matrices: [WeightMatrix<'_>; 4] = [
        targets[0].0,
        targets[1].0,
        targets.get(2).map_or(targets[0].0, |t| t.0),
        targets.get(3).map_or(targets[0].0, |t| t.0),
    ];
    let count = targets.len();
    row_workers::run_aligned(scratch, workers, row_align, &|chunk_start, slice| {
        let chunk_end = chunk_start + slice.len();
        for t_idx in 0..count {
            let t_start = offsets[t_idx];
            let t_end = t_start + matrices[t_idx].output;
            let lo = chunk_start.max(t_start);
            let hi = chunk_end.min(t_end);
            if lo >= hi {
                continue;
            }
            let local_row = lo - t_start;
            let dst = &mut slice[lo - chunk_start..hi - chunk_start];
            #[cfg(all(windows, feature = "rust-service"))]
            if !matches!(matrices[t_idx].data, WeightSlice::Float(_)) {
                single_rows_quant_arm64(caps, matrices[t_idx], local_row, act_q8_0, act_q8_k, dst);
                continue;
            }
            dispatch!(
                level,
                simd => single_rows_simd(simd, matrices[t_idx], local_row, input, dst)
            );
        }
    });
    for (idx, (_, out)) in targets.iter_mut().enumerate() {
        let start = offsets[idx];
        out.copy_from_slice(&scratch[start..start + out.len()]);
    }
}

/// Execute multiple sibling projections sharing `input` (`query + key + value` or `gate + up`)
/// in one quantized activation pass and one worker barrier when `workers > 1`.
pub(super) fn multiply_single_group_into(
    targets: &mut [(WeightMatrix<'_>, &mut [f32])],
    input: &[f32],
    workers: usize,
    scratch: &mut Vec<f32>,
) {
    if targets.is_empty() {
        return;
    }
    if targets.len() == 1 {
        let (weights, out) = &mut targets[0];
        multiply_single_into(*weights, input, workers, out);
        return;
    }

    #[cfg(all(windows, feature = "rust-service"))]
    if targets
        .iter()
        .any(|(w, _)| !matches!(w.data, WeightSlice::Float(_)))
    {
        let matrices: [WeightMatrix<'_>; 4] = [
            targets[0].0,
            targets[1].0,
            targets.get(2).map_or(targets[0].0, |t| t.0),
            targets.get(3).map_or(targets[0].0, |t| t.0),
        ];
        let count = targets.len();
        with_decode_act_buffers(
            matrices[..count].iter().copied(),
            input,
            input.len(),
            workers,
            |caps, act_q8_0, act_q8_k| {
                run_single_group_with_acts(
                    targets, input, workers, scratch, caps, act_q8_0, act_q8_k,
                );
            },
        );
        return;
    }

    #[cfg(all(windows, feature = "rust-service"))]
    run_single_group_with_acts(
        targets,
        input,
        workers,
        scratch,
        Arm64QuantCaps::portable(),
        &[],
        &[],
    );
    #[cfg(not(all(windows, feature = "rust-service")))]
    run_single_group_with_acts(targets, input, workers, scratch);
}

#[inline(always)]
fn batch_f32_4rows_quads<S: Simd, const Q: usize>(
    simd: S,
    rows: [&[f32]; 4],
    quads: &[[f32; 4]],
    num_quads: usize,
    q: usize,
    transposed_rows: &mut [f32],
) {
    const K_BLOCK: usize = 512;
    let width = rows[0].len();
    let row_stride = num_quads * 4;
    let mut acc: [[f32x4<S>; 4]; Q] = std::array::from_fn(|_| [f32x4::splat(simd, 0.0_f32); 4]);

    for k_start in (0..width).step_by(K_BLOCK) {
        let k_end = (k_start + K_BLOCK).min(width);
        let mut col = k_start;
        while col + 4 <= k_end {
            let w0: [f32; 4] = f32x4::from_slice(simd, &rows[0][col..col + 4]).into();
            let w1: [f32; 4] = f32x4::from_slice(simd, &rows[1][col..col + 4]).into();
            let w2: [f32; 4] = f32x4::from_slice(simd, &rows[2][col..col + 4]).into();
            let w3: [f32; 4] = f32x4::from_slice(simd, &rows[3][col..col + 4]).into();
            for lane in 0..4 {
                let c = col + lane;
                let act: [f32x4<S>; Q] =
                    std::array::from_fn(|qi| f32x4::from_slice(simd, &quads[(q + qi) * width + c]));
                let w_lanes = [w0[lane], w1[lane], w2[lane], w3[lane]];
                for r in 0..4 {
                    let w = f32x4::splat(simd, w_lanes[r]);
                    for qi in 0..Q {
                        acc[qi][r] += w * act[qi];
                    }
                }
            }
            col += 4;
        }
        while col < k_end {
            let act: [f32x4<S>; Q] =
                std::array::from_fn(|qi| f32x4::from_slice(simd, &quads[(q + qi) * width + col]));
            for r in 0..4 {
                let w = f32x4::splat(simd, rows[r][col]);
                for qi in 0..Q {
                    acc[qi][r] += w * act[qi];
                }
            }
            col += 1;
        }
    }

    for r in 0..4 {
        for qi in 0..Q {
            let base = r * row_stride + (q + qi) * 4;
            acc[qi][r].store_slice(&mut transposed_rows[base..base + 4]);
        }
    }
}

// Compute all `num_quads` quads for a 4-row block across K_BLOCK=512 chunks while keeping
// `Q_BLOCK=4` accumulators in registers (zero reloads) and preserving exact left-to-right
// non-FMA summation order, storing at `transposed_rows[r * row_stride + q * 4 .. +4]`.
#[inline(always)]
fn batch_f32_4rows<S: Simd>(
    simd: S,
    rows: [&[f32]; 4],
    quads: &[[f32; 4]],
    num_quads: usize,
    transposed_rows: &mut [f32],
) {
    if num_quads == 0 {
        return;
    }
    let mut q = 0_usize;
    while q + 3 < num_quads {
        batch_f32_4rows_quads::<S, 4>(simd, rows, quads, num_quads, q, transposed_rows);
        q += 4;
    }
    if q + 1 < num_quads {
        batch_f32_4rows_quads::<S, 2>(simd, rows, quads, num_quads, q, transposed_rows);
        q += 2;
    }
    if q < num_quads {
        batch_f32_4rows_quads::<S, 1>(simd, rows, quads, num_quads, q, transposed_rows);
    }
}

#[inline(always)]
fn batch_f32_1row_quads<S: Simd, const Q: usize>(
    simd: S,
    row: &[f32],
    quads: &[[f32; 4]],
    q: usize,
    transposed_row: &mut [f32],
) {
    let width = row.len();
    let mut acc = [f32x4::splat(simd, 0.0_f32); Q];
    for (col, &weight) in row.iter().enumerate() {
        let w = f32x4::splat(simd, weight);
        for qi in 0..Q {
            acc[qi] += w * f32x4::from_slice(simd, &quads[(q + qi) * width + col]);
        }
    }
    for qi in 0..Q {
        let base = (q + qi) * 4;
        acc[qi].store_slice(&mut transposed_row[base..base + 4]);
    }
}

#[inline(always)]
fn batch_f32_1row<S: Simd>(
    simd: S,
    row: &[f32],
    quads: &[[f32; 4]],
    num_quads: usize,
    transposed_row: &mut [f32],
) {
    let mut q = 0;
    while q + 1 < num_quads {
        batch_f32_1row_quads::<S, 2>(simd, row, quads, q, transposed_row);
        q += 2;
    }
    if q < num_quads {
        batch_f32_1row_quads::<S, 1>(simd, row, quads, q, transposed_row);
    }
}

#[cfg(not(all(windows, feature = "rust-service")))]
fn batch_f32_nonfma_4x16_fallback(
    rows: [&[f32]; 4],
    act_panel: &[[f32; 16]],
    acc: &mut [[f32; 16]; 4],
) {
    for (k, panel_k) in act_panel.iter().enumerate() {
        for r in 0..4 {
            let w = rows[r][k];
            for (dst, &a) in acc[r].iter_mut().zip(panel_k.iter()) {
                *dst += w * a;
            }
        }
    }
}

#[inline(always)]
fn batch_f32_1row_panels16<S: Simd>(
    simd: S,
    row: &[f32],
    panels16: &[[f32; 16]],
    num_p16: usize,
    out_row: &mut [f32],
) {
    let width = row.len();
    for p_idx in 0..num_p16 {
        let panel = &panels16[p_idx * width..(p_idx + 1) * width];
        let mut acc = [f32x4::splat(simd, 0.0_f32); 4];
        for (k, &weight) in row.iter().enumerate() {
            let w = f32x4::splat(simd, weight);
            let pk = &panel[k];
            acc[0] += w * f32x4::from_slice(simd, &pk[0..4]);
            acc[1] += w * f32x4::from_slice(simd, &pk[4..8]);
            acc[2] += w * f32x4::from_slice(simd, &pk[8..12]);
            acc[3] += w * f32x4::from_slice(simd, &pk[12..16]);
        }
        let base = p_idx * 16;
        for (q, vec) in acc.into_iter().enumerate() {
            vec.store_slice(&mut out_row[base + q * 4..base + q * 4 + 4]);
        }
    }
}

#[inline(always)]
fn batch_f32_panels16<S: Simd>(
    simd: S,
    data: &[f32],
    start_row: usize,
    width: usize,
    panels16: &[[f32; 16]],
    num_p16: usize,
    out_slice: &mut [f32],
) {
    const STRIP_TILE: usize = 8;
    const P16_TILE: usize = 2;
    const K_BLOCK: usize = 256;

    let row_stride = num_p16 * 16;
    let rows_here = out_slice.len() / row_stride;
    let full_strips = rows_here / 4;
    let mut acc = [[[[0.0_f32; 16]; 4]; P16_TILE]; STRIP_TILE];

    for p_base in (0..num_p16).step_by(P16_TILE) {
        let p_len = (num_p16 - p_base).min(P16_TILE);
        for s_base in (0..full_strips).step_by(STRIP_TILE) {
            let s_len = (full_strips - s_base).min(STRIP_TILE);
            for s_acc in &mut acc[..s_len] {
                for p_acc in &mut s_acc[..p_len] {
                    *p_acc = [[0.0_f32; 16]; 4];
                }
            }
            for k_base in (0..width).step_by(K_BLOCK) {
                let k_end = (k_base + K_BLOCK).min(width);
                for p_local in 0..p_len {
                    let p_idx = p_base + p_local;
                    let panel_k = &panels16[p_idx * width + k_base..p_idx * width + k_end];
                    for s_local in 0..s_len {
                        let r0 = start_row + (s_base + s_local) * 4;
                        let rows4 = [
                            &data[r0 * width + k_base..r0 * width + k_end],
                            &data[(r0 + 1) * width + k_base..(r0 + 1) * width + k_end],
                            &data[(r0 + 2) * width + k_base..(r0 + 2) * width + k_end],
                            &data[(r0 + 3) * width + k_base..(r0 + 3) * width + k_end],
                        ];
                        #[cfg(all(windows, feature = "rust-service"))]
                        quant_kernels::gemm_f32_nonfma_4x16(
                            rows4,
                            panel_k,
                            &mut acc[s_local][p_local],
                        );
                        #[cfg(not(all(windows, feature = "rust-service")))]
                        batch_f32_nonfma_4x16_fallback(rows4, panel_k, &mut acc[s_local][p_local]);
                    }
                }
            }
            for (s_local, s_acc) in acc[..s_len].iter().enumerate() {
                let out_row_base = (s_base + s_local) * 4;
                for (p_local, p_acc) in s_acc[..p_len].iter().enumerate() {
                    let p_off = (p_base + p_local) * 16;
                    for (r, row_vals) in p_acc.iter().enumerate() {
                        let dst_off = (out_row_base + r) * row_stride + p_off;
                        out_slice[dst_off..dst_off + 16].copy_from_slice(row_vals);
                    }
                }
            }
        }
    }

    for local_r in (full_strips * 4)..rows_here {
        let w_row = &data[(start_row + local_r) * width..(start_row + local_r + 1) * width];
        let out_row = &mut out_slice[local_r * row_stride..(local_r + 1) * row_stride];
        batch_f32_1row_panels16(simd, w_row, panels16, num_p16, out_row);
    }
}

#[inline(always)]
fn batch_q8_4rows_quads<S: Simd, const Q: usize>(
    simd: S,
    rows: [&[u8]; 4],
    width: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    q: usize,
    transposed_rows: &mut [f32],
) {
    let blocks = width / 32;
    let row_stride = num_quads * 4;
    let mut acc: [[f32x4<S>; 4]; Q] = std::array::from_fn(|_| [f32x4::splat(simd, 0.0_f32); 4]);
    for block_idx in 0..blocks {
        let b_off = block_idx * 34;
        let i_off = block_idx * 32;
        let s = rows.map(|row| f32x4::splat(simd, half_scale(&row[b_off..b_off + 2])));
        for part in 0..2 {
            let q_off = b_off + 2 + part * 16;
            let p_off = i_off + part * 16;
            let qs: [[f32x4<S>; 4]; 4] = std::array::from_fn(|r| {
                signed_lanes(simd, u8x16::from_slice(simd, &rows[r][q_off..q_off + 16]))
            });
            for group in 0..4 {
                let col_base = p_off + group * 4;
                let w: [[f32; 4]; 4] = std::array::from_fn(|r| (s[r] * qs[r][group]).into());
                for k in 0..4 {
                    let col = col_base + k;
                    let act: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                        f32x4::from_slice(simd, &quads[(q + qi) * width + col])
                    });
                    for (r, wr) in w.iter().enumerate() {
                        let wv = f32x4::splat(simd, wr[k]);
                        for qi in 0..Q {
                            acc[qi][r] += wv * act[qi];
                        }
                    }
                }
            }
        }
    }
    for r in 0..4 {
        for qi in 0..Q {
            let base = r * row_stride + (q + qi) * 4;
            acc[qi][r].store_slice(&mut transposed_rows[base..base + 4]);
        }
    }
}

#[inline(always)]
fn batch_q8_4rows<S: Simd>(
    simd: S,
    rows: [&[u8]; 4],
    width: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    transposed_rows: &mut [f32],
) {
    let mut q = 0;
    while q + 1 < num_quads {
        batch_q8_4rows_quads::<S, 2>(simd, rows, width, quads, num_quads, q, transposed_rows);
        q += 2;
    }
    if q < num_quads {
        batch_q8_4rows_quads::<S, 1>(simd, rows, width, quads, num_quads, q, transposed_rows);
    }
}

#[inline(always)]
fn batch_q8_1row_quads<S: Simd, const Q: usize>(
    simd: S,
    row: &[u8],
    width: usize,
    quads: &[[f32; 4]],
    q: usize,
    transposed_row: &mut [f32],
) {
    let blocks = width / 32;
    let mut acc = [f32x4::splat(simd, 0.0_f32); Q];
    for block_idx in 0..blocks {
        let b_off = block_idx * 34;
        let i_off = block_idx * 32;
        let scale = f32x4::splat(simd, half_scale(&row[b_off..b_off + 2]));
        let q_lo = signed_lanes(simd, u8x16::from_slice(simd, &row[b_off + 2..b_off + 18]));
        let q_hi = signed_lanes(simd, u8x16::from_slice(simd, &row[b_off + 18..b_off + 34]));
        for (group_idx, group_q) in q_lo.into_iter().chain(q_hi).enumerate() {
            let w: [f32; 4] = (scale * group_q).into();
            let col_base = i_off + group_idx * 4;
            for (k, &wk) in w.iter().enumerate() {
                let col = col_base + k;
                let wv = f32x4::splat(simd, wk);
                for qi in 0..Q {
                    acc[qi] += wv * f32x4::from_slice(simd, &quads[(q + qi) * width + col]);
                }
            }
        }
    }
    for qi in 0..Q {
        let base = (q + qi) * 4;
        acc[qi].store_slice(&mut transposed_row[base..base + 4]);
    }
}

#[inline(always)]
fn batch_q8_1row<S: Simd>(
    simd: S,
    row: &[u8],
    width: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    transposed_row: &mut [f32],
) {
    let mut q = 0;
    while q + 1 < num_quads {
        batch_q8_1row_quads::<S, 2>(simd, row, width, quads, q, transposed_row);
        q += 2;
    }
    if q < num_quads {
        batch_q8_1row_quads::<S, 1>(simd, row, width, quads, q, transposed_row);
    }
}

#[inline(always)]
fn dot_q4_k_4rows_simd<S: Simd, const Q: usize>(
    simd: S,
    rows: [&[u8]; 4],
    width: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    q: usize,
    transposed_rows: &mut [f32],
) {
    let blocks = width / 256;
    let row_stride = num_quads * 4;
    let mask_0f = u8x16::splat(simd, 0x0f);
    let mut acc: [[f32x4<S>; 4]; Q] = std::array::from_fn(|_| [f32x4::splat(simd, 0.0_f32); 4]);
    for block_idx in 0..blocks {
        let b_off = block_idx * 144;
        let i_off = block_idx * 256;
        let d_dmin = rows.map(|row| {
            (
                half_scale(&row[b_off..b_off + 2]),
                half_scale(&row[b_off + 2..b_off + 4]),
                &row[b_off + 4..b_off + 16],
            )
        });
        for chunk_idx in 0..4 {
            let params = d_dmin.map(|(d, dmin, scales)| {
                let (s_lo, m_lo) = unpack_q4_k_scale_min(chunk_idx * 2, scales);
                let (s_hi, m_hi) = unpack_q4_k_scale_min(chunk_idx * 2 + 1, scales);
                (
                    (
                        f32x4::splat(simd, d * f32::from(s_lo)),
                        f32x4::splat(simd, dmin * f32::from(m_lo)),
                    ),
                    (
                        f32x4::splat(simd, d * f32::from(s_hi)),
                        f32x4::splat(simd, dmin * f32::from(m_hi)),
                    ),
                )
            });
            let qs_base = b_off + 16 + chunk_idx * 32;
            let in_base = i_off + chunk_idx * 64;
            for (half_idx, is_hi) in [false, true].into_iter().enumerate() {
                let p_off = in_base + half_idx * 32;
                for part in 0..2 {
                    let q_off = qs_base + part * 16;
                    let col_part = p_off + part * 16;
                    let weights: [[f32x4<S>; 4]; 4] = std::array::from_fn(|r| {
                        let raw = u8x16::from_slice(simd, &rows[r][q_off..q_off + 16]);
                        let nibs = if is_hi { raw >> 4 } else { raw & mask_0f };
                        let (sc, min) = if is_hi { params[r].1 } else { params[r].0 };
                        unsigned_lanes(simd, nibs).map(|qv| sc * qv - min)
                    });
                    for group in 0..4 {
                        let col_base = col_part + group * 4;
                        let w: [[f32; 4]; 4] = std::array::from_fn(|r| weights[r][group].into());
                        for k in 0..4 {
                            let col = col_base + k;
                            let act: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                                f32x4::from_slice(simd, &quads[(q + qi) * width + col])
                            });
                            for (r, wr) in w.iter().enumerate() {
                                let wv = f32x4::splat(simd, wr[k]);
                                for qi in 0..Q {
                                    acc[qi][r] += wv * act[qi];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for r in 0..4 {
        for qi in 0..Q {
            let base = r * row_stride + (q + qi) * 4;
            acc[qi][r].store_slice(&mut transposed_rows[base..base + 4]);
        }
    }
}

#[inline(always)]
fn batch_q4_k_4rows<S: Simd>(
    simd: S,
    rows: [&[u8]; 4],
    width: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    transposed_rows: &mut [f32],
) {
    let mut q = 0;
    while q + 1 < num_quads {
        dot_q4_k_4rows_simd::<S, 2>(simd, rows, width, quads, num_quads, q, transposed_rows);
        q += 2;
    }
    if q < num_quads {
        dot_q4_k_4rows_simd::<S, 1>(simd, rows, width, quads, num_quads, q, transposed_rows);
    }
}

#[inline(always)]
fn batch_q4_k_1row_quads<S: Simd, const Q: usize>(
    simd: S,
    row: &[u8],
    width: usize,
    quads: &[[f32; 4]],
    q: usize,
    transposed_row: &mut [f32],
) {
    let blocks = width / 256;
    let mask_0f = u8x16::splat(simd, 0x0f);
    let mut acc = [f32x4::splat(simd, 0.0_f32); Q];
    for block_idx in 0..blocks {
        let b_off = block_idx * 144;
        let i_off = block_idx * 256;
        let d = half_scale(&row[b_off..b_off + 2]);
        let dmin = half_scale(&row[b_off + 2..b_off + 4]);
        let scales = &row[b_off + 4..b_off + 16];
        for chunk_idx in 0..4 {
            let (s_lo, m_lo) = unpack_q4_k_scale_min(chunk_idx * 2, scales);
            let (s_hi, m_hi) = unpack_q4_k_scale_min(chunk_idx * 2 + 1, scales);
            let sc_lo = f32x4::splat(simd, d * f32::from(s_lo));
            let min_lo = f32x4::splat(simd, dmin * f32::from(m_lo));
            let sc_hi = f32x4::splat(simd, d * f32::from(s_hi));
            let min_hi = f32x4::splat(simd, dmin * f32::from(m_hi));
            let qs_base = b_off + 16 + chunk_idx * 32;
            let in_base = i_off + chunk_idx * 64;
            for (half_idx, is_hi) in [false, true].into_iter().enumerate() {
                let (sc, min) = if is_hi {
                    (sc_hi, min_hi)
                } else {
                    (sc_lo, min_lo)
                };
                let p_off = in_base + half_idx * 32;
                for part in 0..2 {
                    let q_off = qs_base + part * 16;
                    let col_part = p_off + part * 16;
                    let raw = u8x16::from_slice(simd, &row[q_off..q_off + 16]);
                    let nibs = if is_hi { raw >> 4 } else { raw & mask_0f };
                    for (group_idx, qv) in unsigned_lanes(simd, nibs).into_iter().enumerate() {
                        let w: [f32; 4] = (sc * qv - min).into();
                        let col_base = col_part + group_idx * 4;
                        for (k, &wk) in w.iter().enumerate() {
                            let col = col_base + k;
                            let wv = f32x4::splat(simd, wk);
                            for qi in 0..Q {
                                acc[qi] +=
                                    wv * f32x4::from_slice(simd, &quads[(q + qi) * width + col]);
                            }
                        }
                    }
                }
            }
        }
    }
    for qi in 0..Q {
        let base = (q + qi) * 4;
        acc[qi].store_slice(&mut transposed_row[base..base + 4]);
    }
}

#[inline(always)]
fn batch_q4_k_1row<S: Simd>(
    simd: S,
    row: &[u8],
    width: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    transposed_row: &mut [f32],
) {
    let mut q = 0;
    while q + 1 < num_quads {
        batch_q4_k_1row_quads::<S, 2>(simd, row, width, quads, q, transposed_row);
        q += 2;
    }
    if q < num_quads {
        batch_q4_k_1row_quads::<S, 1>(simd, row, width, quads, q, transposed_row);
    }
}

#[inline(always)]
fn dot_q6_k_4rows_simd<S: Simd, const Q: usize>(
    simd: S,
    rows: [&[u8]; 4],
    width: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    q: usize,
    transposed_rows: &mut [f32],
) {
    let blocks = width / 256;
    let row_stride = num_quads * 4;
    let mask_0f = u8x16::splat(simd, 0x0f);
    let mask_03 = u8x16::splat(simd, 0x03);
    let thirty_two = f32x4::splat(simd, 32.0_f32);
    let mut acc: [[f32x4<S>; 4]; Q] = std::array::from_fn(|_| [f32x4::splat(simd, 0.0_f32); 4]);
    for block_idx in 0..blocks {
        let b_off = block_idx * 210;
        let i_off = block_idx * 256;
        let d = rows.map(|row| half_scale(&row[b_off + 208..b_off + 210]));
        for n128 in 0..2 {
            let ql_base = b_off + n128 * 64;
            let qh_base = b_off + 128 + n128 * 32;
            let sc_base = b_off + 192 + n128 * 8;
            let in_base = i_off + n128 * 128;
            for part in 0..2 {
                let p_off = part * 16;
                let dequant_q = |r: usize, scale_idx: usize, quants: u8x16<S>| -> [f32x4<S>; 4] {
                    let sc = f32x4::splat(
                        simd,
                        d[r] * f32::from(rows[r][sc_base + scale_idx].cast_signed()),
                    );
                    unsigned_lanes(simd, quants).map(|qv| sc * (qv - thirty_two))
                };
                let weights: [[[f32x4<S>; 4]; 4]; 4] = std::array::from_fn(|r| {
                    let ql0 =
                        u8x16::from_slice(simd, &rows[r][ql_base + p_off..ql_base + p_off + 16]);
                    let ql1 = u8x16::from_slice(
                        simd,
                        &rows[r][ql_base + 32 + p_off..ql_base + 32 + p_off + 16],
                    );
                    let qh_v =
                        u8x16::from_slice(simd, &rows[r][qh_base + p_off..qh_base + p_off + 16]);
                    let q1 = (ql0 & mask_0f) | ((qh_v & mask_03) << 4);
                    let q2 = (ql1 & mask_0f) | (((qh_v >> 2) & mask_03) << 4);
                    let q3 = (ql0 >> 4) | (((qh_v >> 4) & mask_03) << 4);
                    let q4 = (ql1 >> 4) | (((qh_v >> 6) & mask_03) << 4);
                    [
                        dequant_q(r, part, q1),
                        dequant_q(r, part + 2, q2),
                        dequant_q(r, part + 4, q3),
                        dequant_q(r, part + 6, q4),
                    ]
                });
                for group in 0..4 {
                    let l_base = p_off + group * 4;
                    let w1: [[f32; 4]; 4] = std::array::from_fn(|r| weights[r][0][group].into());
                    let w2: [[f32; 4]; 4] = std::array::from_fn(|r| weights[r][1][group].into());
                    let w3: [[f32; 4]; 4] = std::array::from_fn(|r| weights[r][2][group].into());
                    let w4: [[f32; 4]; 4] = std::array::from_fn(|r| weights[r][3][group].into());
                    for k in 0..4 {
                        let col = in_base + l_base + k;
                        let a0: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                            f32x4::from_slice(simd, &quads[(q + qi) * width + col])
                        });
                        let a1: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                            f32x4::from_slice(simd, &quads[(q + qi) * width + col + 32])
                        });
                        let a2: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                            f32x4::from_slice(simd, &quads[(q + qi) * width + col + 64])
                        });
                        let a3: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                            f32x4::from_slice(simd, &quads[(q + qi) * width + col + 96])
                        });
                        for r in 0..4 {
                            let v1 = f32x4::splat(simd, w1[r][k]);
                            let v2 = f32x4::splat(simd, w2[r][k]);
                            let v3 = f32x4::splat(simd, w3[r][k]);
                            let v4 = f32x4::splat(simd, w4[r][k]);
                            for qi in 0..Q {
                                acc[qi][r] += v1 * a0[qi];
                                acc[qi][r] += v2 * a1[qi];
                                acc[qi][r] += v3 * a2[qi];
                                acc[qi][r] += v4 * a3[qi];
                            }
                        }
                    }
                }
            }
        }
    }
    for r in 0..4 {
        for qi in 0..Q {
            let base = r * row_stride + (q + qi) * 4;
            acc[qi][r].store_slice(&mut transposed_rows[base..base + 4]);
        }
    }
}

#[inline(always)]
fn batch_q6_k_4rows<S: Simd>(
    simd: S,
    rows: [&[u8]; 4],
    width: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    transposed_rows: &mut [f32],
) {
    let mut q = 0;
    while q + 1 < num_quads {
        dot_q6_k_4rows_simd::<S, 2>(simd, rows, width, quads, num_quads, q, transposed_rows);
        q += 2;
    }
    if q < num_quads {
        dot_q6_k_4rows_simd::<S, 1>(simd, rows, width, quads, num_quads, q, transposed_rows);
    }
}

#[inline(always)]
fn batch_q6_k_1row_quads<S: Simd, const Q: usize>(
    simd: S,
    row: &[u8],
    width: usize,
    quads: &[[f32; 4]],
    q: usize,
    transposed_row: &mut [f32],
) {
    let blocks = width / 256;
    let mask_0f = u8x16::splat(simd, 0x0f);
    let mask_03 = u8x16::splat(simd, 0x03);
    let thirty_two = f32x4::splat(simd, 32.0_f32);
    let mut acc = [f32x4::splat(simd, 0.0_f32); Q];
    for block_idx in 0..blocks {
        let b_off = block_idx * 210;
        let i_off = block_idx * 256;
        let d = half_scale(&row[b_off + 208..b_off + 210]);
        for n128 in 0..2 {
            let ql_base = b_off + n128 * 64;
            let qh_base = b_off + 128 + n128 * 32;
            let sc_base = b_off + 192 + n128 * 8;
            let in_base = i_off + n128 * 128;
            for part in 0..2 {
                let p_off = part * 16;
                let ql0 = u8x16::from_slice(simd, &row[ql_base + p_off..ql_base + p_off + 16]);
                let ql1 =
                    u8x16::from_slice(simd, &row[ql_base + 32 + p_off..ql_base + 32 + p_off + 16]);
                let qh_v = u8x16::from_slice(simd, &row[qh_base + p_off..qh_base + p_off + 16]);
                let dequant = |scale_idx: usize, quants: u8x16<S>| -> [f32x4<S>; 4] {
                    let sc =
                        f32x4::splat(simd, d * f32::from(row[sc_base + scale_idx].cast_signed()));
                    unsigned_lanes(simd, quants).map(|qv| sc * (qv - thirty_two))
                };
                let w1 = dequant(part, (ql0 & mask_0f) | ((qh_v & mask_03) << 4));
                let w2 = dequant(part + 2, (ql1 & mask_0f) | (((qh_v >> 2) & mask_03) << 4));
                let w3 = dequant(part + 4, (ql0 >> 4) | (((qh_v >> 4) & mask_03) << 4));
                let w4 = dequant(part + 6, (ql1 >> 4) | (((qh_v >> 6) & mask_03) << 4));
                for group in 0..4 {
                    let l_base = p_off + group * 4;
                    let g1: [f32; 4] = w1[group].into();
                    let g2: [f32; 4] = w2[group].into();
                    let g3: [f32; 4] = w3[group].into();
                    let g4: [f32; 4] = w4[group].into();
                    for k in 0..4 {
                        let col = in_base + l_base + k;
                        let a0: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                            f32x4::from_slice(simd, &quads[(q + qi) * width + col])
                        });
                        let a1: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                            f32x4::from_slice(simd, &quads[(q + qi) * width + col + 32])
                        });
                        let a2: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                            f32x4::from_slice(simd, &quads[(q + qi) * width + col + 64])
                        });
                        let a3: [f32x4<S>; Q] = std::array::from_fn(|qi| {
                            f32x4::from_slice(simd, &quads[(q + qi) * width + col + 96])
                        });
                        let v1 = f32x4::splat(simd, g1[k]);
                        let v2 = f32x4::splat(simd, g2[k]);
                        let v3 = f32x4::splat(simd, g3[k]);
                        let v4 = f32x4::splat(simd, g4[k]);
                        for qi in 0..Q {
                            acc[qi] += v1 * a0[qi];
                            acc[qi] += v2 * a1[qi];
                            acc[qi] += v3 * a2[qi];
                            acc[qi] += v4 * a3[qi];
                        }
                    }
                }
            }
        }
    }
    for qi in 0..Q {
        let base = (q + qi) * 4;
        acc[qi].store_slice(&mut transposed_row[base..base + 4]);
    }
}

#[inline(always)]
fn batch_q6_k_1row<S: Simd>(
    simd: S,
    row: &[u8],
    width: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    transposed_row: &mut [f32],
) {
    let mut q = 0;
    while q + 1 < num_quads {
        batch_q6_k_1row_quads::<S, 2>(simd, row, width, quads, q, transposed_row);
        q += 2;
    }
    if q < num_quads {
        batch_q6_k_1row_quads::<S, 1>(simd, row, width, quads, q, transposed_row);
    }
}

#[inline(always)]
fn batch_rows_simd<S: Simd>(
    simd: S,
    weights: WeightMatrix<'_>,
    start_row: usize,
    quads: &[[f32; 4]],
    num_quads: usize,
    transposed_slice: &mut [f32],
) {
    let width = weights.input;
    let row_stride = num_quads * 4;
    let mut processed = 0;
    match weights.data {
        WeightSlice::Float(data) => {
            for chunk in transposed_slice.chunks_exact_mut(4 * row_stride) {
                batch_f32_4rows(
                    simd,
                    four_rows(data, start_row + processed, width),
                    quads,
                    num_quads,
                    chunk,
                );
                processed += 4;
            }
            for (local_idx, row_out) in transposed_slice[processed * row_stride..]
                .chunks_exact_mut(row_stride)
                .enumerate()
            {
                let off = (start_row + processed + local_idx) * width;
                batch_f32_1row(simd, &data[off..off + width], quads, num_quads, row_out);
            }
        }
        WeightSlice::Q8(data) => {
            let row_bytes = width / 32 * 34;
            for chunk in transposed_slice.chunks_exact_mut(4 * row_stride) {
                batch_q8_4rows(
                    simd,
                    four_rows(data, start_row + processed, row_bytes),
                    width,
                    quads,
                    num_quads,
                    chunk,
                );
                processed += 4;
            }
            for (local_idx, row_out) in transposed_slice[processed * row_stride..]
                .chunks_exact_mut(row_stride)
                .enumerate()
            {
                let off = (start_row + processed + local_idx) * row_bytes;
                batch_q8_1row(
                    simd,
                    &data[off..off + row_bytes],
                    width,
                    quads,
                    num_quads,
                    row_out,
                );
            }
        }
        WeightSlice::Q4K(data) => {
            let row_bytes = width / 256 * 144;
            for chunk in transposed_slice.chunks_exact_mut(4 * row_stride) {
                batch_q4_k_4rows(
                    simd,
                    four_rows(data, start_row + processed, row_bytes),
                    width,
                    quads,
                    num_quads,
                    chunk,
                );
                processed += 4;
            }
            for (local_idx, row_out) in transposed_slice[processed * row_stride..]
                .chunks_exact_mut(row_stride)
                .enumerate()
            {
                let off = (start_row + processed + local_idx) * row_bytes;
                batch_q4_k_1row(
                    simd,
                    &data[off..off + row_bytes],
                    width,
                    quads,
                    num_quads,
                    row_out,
                );
            }
        }
        #[cfg(all(windows, feature = "rust-service"))]
        WeightSlice::RepackedQ4K8(_) | WeightSlice::RepackedQ8_0_8(_) => {}
        WeightSlice::Q6K(data) => {
            let row_bytes = width / 256 * 210;
            for chunk in transposed_slice.chunks_exact_mut(4 * row_stride) {
                batch_q6_k_4rows(
                    simd,
                    four_rows(data, start_row + processed, row_bytes),
                    width,
                    quads,
                    num_quads,
                    chunk,
                );
                processed += 4;
            }
            for (local_idx, row_out) in transposed_slice[processed * row_stride..]
                .chunks_exact_mut(row_stride)
                .enumerate()
            {
                let off = (start_row + processed + local_idx) * row_bytes;
                batch_q6_k_1row(
                    simd,
                    &data[off..off + row_bytes],
                    width,
                    quads,
                    num_quads,
                    row_out,
                );
            }
        }
    }
}

#[inline(always)]
fn scatter_quads_simd<S: Simd>(
    simd: S,
    transposed: &[f32],
    row_stride: usize,
    output: usize,
    start_elem: usize,
    bias: Option<&[f32]>,
    out_quads: &mut [f32],
) -> bool {
    let inf = f32x4::splat(simd, f32::INFINITY);
    let mut all_finite = true;
    let start_quad = start_elem / (4 * output);
    let quad_count = out_quads.len() / (4 * output);
    let row_quads = output / 4;
    for local_q in 0..quad_count {
        let q = start_quad + local_q;
        let dst_q = &mut out_quads[local_q * 4 * output..(local_q + 1) * 4 * output];
        let (p0_p1, p2_p3) = dst_q.split_at_mut(2 * output);
        let (p0, p1) = p0_p1.split_at_mut(output);
        let (p2, p3) = p2_p3.split_at_mut(output);
        for rq in 0..row_quads {
            let r = rq * 4;
            let r0 = f32x4::from_slice(
                simd,
                &transposed[r * row_stride + q * 4..r * row_stride + q * 4 + 4],
            );
            let r1 = f32x4::from_slice(
                simd,
                &transposed[(r + 1) * row_stride + q * 4..(r + 1) * row_stride + q * 4 + 4],
            );
            let r2 = f32x4::from_slice(
                simd,
                &transposed[(r + 2) * row_stride + q * 4..(r + 2) * row_stride + q * 4 + 4],
            );
            let r3 = f32x4::from_slice(
                simd,
                &transposed[(r + 3) * row_stride + q * 4..(r + 3) * row_stride + q * 4 + 4],
            );
            let mut cols = transpose_4x4(simd, [r0, r1, r2, r3]);
            if let Some(b) = bias {
                let bv = f32x4::from_slice(simd, &b[r..r + 4]);
                cols[0] += bv;
                cols[1] += bv;
                cols[2] += bv;
                cols[3] += bv;
            }
            if !(cols[0].abs().simd_lt(inf)
                & cols[1].abs().simd_lt(inf)
                & cols[2].abs().simd_lt(inf)
                & cols[3].abs().simd_lt(inf))
            .all_true()
            {
                all_finite = false;
            }
            cols[0].store_slice(&mut p0[r..r + 4]);
            cols[1].store_slice(&mut p1[r..r + 4]);
            cols[2].store_slice(&mut p2[r..r + 4]);
            cols[3].store_slice(&mut p3[r..r + 4]);
        }
        for r in (row_quads * 4)..output {
            let base = r * row_stride + q * 4;
            let (v0, v1, v2, v3) = if let Some(b) = bias {
                let bv = b[r];
                (
                    transposed[base] + bv,
                    transposed[base + 1] + bv,
                    transposed[base + 2] + bv,
                    transposed[base + 3] + bv,
                )
            } else {
                (
                    transposed[base],
                    transposed[base + 1],
                    transposed[base + 2],
                    transposed[base + 3],
                )
            };
            if !(v0.is_finite() && v1.is_finite() && v2.is_finite() && v3.is_finite()) {
                all_finite = false;
            }
            p0[r] = v0;
            p1[r] = v1;
            p2[r] = v2;
            p3[r] = v3;
        }
    }
    all_finite
}

#[cfg(all(windows, feature = "rust-service"))]
fn activation_needs<'a>(weights: impl IntoIterator<Item = WeightMatrix<'a>>) -> (bool, bool) {
    let mut needs_q8_0 = false;
    let mut needs_q8_k = false;
    for w in weights {
        match w.data {
            WeightSlice::Q8(_) | WeightSlice::RepackedQ8_0_8(_) => needs_q8_0 = true,
            WeightSlice::Q4K(_) | WeightSlice::RepackedQ4K8(_) | WeightSlice::Q6K(_) => {
                needs_q8_k = true;
            }
            WeightSlice::Float(_) => {}
        }
    }
    (needs_q8_0, needs_q8_k)
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Quantizes requested Q8_0/Q8_K activations directly into caller-owned reusable buffers."
)]
fn quantize_batch_activations_flags(
    needs_q8_0: bool,
    needs_q8_k: bool,
    raw_input: &[f32],
    batch: usize,
    width: usize,
    workers: usize,
    act_q8_0: &mut Vec<Q8_0ActBlock>,
    act_q8_k: &mut Vec<Q8_KActBlock>,
) -> Arm64QuantCaps {
    const PARALLEL_QUANT_WORK: usize = 8_192;
    let caps = Arm64QuantCaps::detect();
    let q8_0_blocks = width / 32;
    let q8_k_blocks = width / 256;
    if needs_q8_0 {
        act_q8_0.resize(batch * q8_0_blocks, Q8_0ActBlock::default());
    }
    if needs_q8_k {
        act_q8_k.resize(batch * q8_k_blocks, Q8_KActBlock::default());
    }

    let run_q8_0 = needs_q8_0 && q8_0_blocks > 0;
    let run_q8_k = needs_q8_k && q8_k_blocks > 0;
    let active_workers = workers.clamp(1, crate::threads::MAX_WORKERS).min(batch);
    if active_workers > 1
        && batch.saturating_mul(width) >= PARALLEL_QUANT_WORK
        && (run_q8_0 || run_q8_k)
    {
        if run_q8_0 {
            row_workers::run_slice_aligned(
                &mut act_q8_0[..batch * q8_0_blocks],
                active_workers,
                q8_0_blocks,
                &|block_off, out_slice| {
                    let start_t = block_off / q8_0_blocks;
                    for (local_t, dst) in out_slice.chunks_exact_mut(q8_0_blocks).enumerate() {
                        let t = start_t + local_t;
                        quant_kernels::quantize_row_q8_0(
                            &raw_input[t * width..(t + 1) * width],
                            dst,
                        );
                    }
                },
            );
        }
        if run_q8_k {
            row_workers::run_slice_aligned(
                &mut act_q8_k[..batch * q8_k_blocks],
                active_workers,
                q8_k_blocks,
                &|block_off, out_slice| {
                    let start_t = block_off / q8_k_blocks;
                    for (local_t, dst) in out_slice.chunks_exact_mut(q8_k_blocks).enumerate() {
                        let t = start_t + local_t;
                        quant_kernels::quantize_row_q8_k(
                            &raw_input[t * width..(t + 1) * width],
                            dst,
                        );
                    }
                },
            );
        }
    } else {
        if run_q8_0 {
            for t in 0..batch {
                quant_kernels::quantize_row_q8_0(
                    &raw_input[t * width..(t + 1) * width],
                    &mut act_q8_0[t * q8_0_blocks..(t + 1) * q8_0_blocks],
                );
            }
        }
        if run_q8_k {
            for t in 0..batch {
                quant_kernels::quantize_row_q8_k(
                    &raw_input[t * width..(t + 1) * width],
                    &mut act_q8_k[t * q8_k_blocks..(t + 1) * q8_k_blocks],
                );
            }
        }
    }
    caps
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Shared panel-8 activation packing helper for both Q8_0 and Q8_K batch GEMM paths."
)]
fn pack_act_panels8<B: Sync, P: Default + Send>(
    acts: &[B],
    blocks: usize,
    batch: usize,
    width: usize,
    workers: usize,
    caps: Arm64QuantCaps,
    panels_buf: &mut Vec<P>,
    pack_fn: impl Fn(&[B], usize, usize, &mut [P]) + Sync,
) -> usize {
    const PARALLEL_PACK_WORK: usize = 8_192;
    let panel_count = batch / 8;
    if !caps.i8mm || panel_count == 0 || blocks == 0 {
        return 0;
    }
    let needed = panel_count * blocks;
    panels_buf.resize_with(needed, P::default);
    let panels = &mut panels_buf[..needed];
    let active_workers = workers
        .clamp(1, crate::threads::MAX_WORKERS)
        .min(panel_count);
    if active_workers > 1 && batch.saturating_mul(width) >= PARALLEL_PACK_WORK {
        row_workers::run_slice_aligned(panels, active_workers, blocks, &|elem_off, panel_slice| {
            let first_p = elem_off / blocks;
            let p_here = panel_slice.len() / blocks;
            pack_fn(&acts[first_p * 8 * blocks..], blocks, p_here, panel_slice);
        });
    } else {
        pack_fn(acts, blocks, panel_count, panels);
    }
    panel_count
}

#[cfg(all(windows, feature = "rust-service"))]
fn quantize_batch_activations_into<'a>(
    prepared: &mut PreparedBatch,
    weights: impl IntoIterator<Item = WeightMatrix<'a>>,
    raw_input: &[f32],
    batch: usize,
    width: usize,
    workers: usize,
) -> Arm64QuantCaps {
    let (need_q8_0, need_q8_k) = activation_needs(weights);
    let run_q8_0 = need_q8_0 && !prepared.q8_0_ready;
    let run_q8_k = need_q8_k && !prepared.q8_k_ready;
    let caps = quantize_batch_activations_flags(
        run_q8_0,
        run_q8_k,
        raw_input,
        batch,
        width,
        workers,
        &mut prepared.act_q8_0,
        &mut prepared.act_q8_k,
    );
    if run_q8_0 {
        prepared.q8_0_panel_count = pack_act_panels8(
            &prepared.act_q8_0,
            width / 32,
            batch,
            width,
            workers,
            caps,
            &mut prepared.act_q8_0_panels8,
            quant_kernels::pack_q8_0_act_panels8,
        );
    }
    if run_q8_k {
        prepared.q8_k_panel_count = pack_act_panels8(
            &prepared.act_q8_k,
            width / quant_kernels::QK_K,
            batch,
            width,
            workers,
            caps,
            &mut prepared.act_q8_k_panels8,
            quant_kernels::pack_q8_k_act_panels8,
        );
    }
    if need_q8_0 {
        prepared.q8_0_ready = true;
    }
    if need_q8_k {
        prepared.q8_k_ready = true;
    }
    caps
}

#[cfg(all(test, windows, feature = "rust-service"))]
fn quantize_batch_activations<'a>(
    weights: impl IntoIterator<Item = WeightMatrix<'a>>,
    raw_input: &[f32],
    batch: usize,
    width: usize,
    workers: usize,
) -> (Arm64QuantCaps, Vec<Q8_0ActBlock>, Vec<Q8_KActBlock>) {
    let (need_q8_0, need_q8_k) = activation_needs(weights);
    let mut act_q8_0 = Vec::new();
    let mut act_q8_k = Vec::new();
    let caps = quantize_batch_activations_flags(
        need_q8_0,
        need_q8_k,
        raw_input,
        batch,
        width,
        workers,
        &mut act_q8_0,
        &mut act_q8_k,
    );
    (caps, act_q8_0, act_q8_k)
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Parameterizes Q8_0/Q4_K/Q6_K batched row quantization kernels without extra state structs."
)]
fn run_batch_rows_quant<A>(
    data: &[u8],
    start_row: usize,
    row_bytes: usize,
    blocks: usize,
    batch: usize,
    act: &[A],
    transposed_slice: &mut [f32],
    gemm4x2: impl Fn([&[u8]; 4], &[A], &[A]) -> [[f32; 2]; 4],
    dot4: impl Fn([&[u8]; 4], &[A]) -> [f32; 4],
    dot1: impl Fn(&[u8], &[A]) -> f32,
) {
    let mut processed = 0_usize;
    for chunk in transposed_slice.chunks_exact_mut(4 * batch) {
        let row_slices = four_rows(data, start_row + processed, row_bytes);
        let mut t = 0_usize;
        while t + 1 < batch {
            let res = gemm4x2(
                row_slices,
                &act[t * blocks..(t + 1) * blocks],
                &act[(t + 1) * blocks..(t + 2) * blocks],
            );
            for (r, pair) in res.iter().enumerate() {
                chunk[r * batch + t] = pair[0];
                chunk[r * batch + t + 1] = pair[1];
            }
            t += 2;
        }
        if t < batch {
            let res = dot4(row_slices, &act[t * blocks..(t + 1) * blocks]);
            for (r, &v) in res.iter().enumerate() {
                chunk[r * batch + t] = v;
            }
        }
        processed += 4;
    }
    for (local_idx, row_out) in transposed_slice[processed * batch..]
        .chunks_exact_mut(batch)
        .enumerate()
    {
        let off = (start_row + processed + local_idx) * row_bytes;
        let w_row = &data[off..off + row_bytes];
        for (t, dst) in row_out.iter_mut().enumerate() {
            *dst = dot1(w_row, &act[t * blocks..(t + 1) * blocks]);
        }
    }
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "8-row I8MM GEMM kernel driver handles pre-packed panels, 8x8/8x4/8x2/8x1 tiles, and <8-row tails."
)]
fn run_batch_rows_quant8<A>(
    data: &[u8],
    start_row: usize,
    row_bytes: usize,
    blocks: usize,
    batch: usize,
    act: &[A],
    panel_count: usize,
    gemm_panels: impl Fn([&[u8]; 8], &mut [f32], usize),
    transposed_slice: &mut [f32],
    gemm8x8: impl Fn([&[u8]; 8], [&[A]; 8]) -> [[f32; 8]; 8],
    gemm8x4: impl Fn([&[u8]; 8], [&[A]; 4]) -> [[f32; 4]; 8],
    gemm8x2: impl Fn([&[u8]; 8], [&[A]; 2]) -> [[f32; 2]; 8],
    dot8: impl Fn([&[u8]; 8], &[A]) -> [f32; 8],
    gemm4x2: impl Fn([&[u8]; 4], &[A], &[A]) -> [[f32; 2]; 4],
    dot4: impl Fn([&[u8]; 4], &[A]) -> [f32; 4],
    dot1: impl Fn(&[u8], &[A]) -> f32,
) {
    let mut processed = 0_usize;
    for chunk in transposed_slice.chunks_exact_mut(8 * batch) {
        let row_slices = eight_rows(data, start_row + processed, row_bytes);
        let mut t = 0_usize;
        if panel_count > 0 {
            gemm_panels(row_slices, chunk, batch);
            t = panel_count * 8;
        } else {
            while t + 8 <= batch {
                let acts: [&[A]; 8] =
                    std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
                let tile = gemm8x8(row_slices, acts);
                for (r, row_vals) in tile.iter().enumerate() {
                    chunk[r * batch + t..r * batch + t + 8].copy_from_slice(row_vals);
                }
                t += 8;
            }
        }
        if t + 4 <= batch {
            let acts: [&[A]; 4] =
                std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
            let tile = gemm8x4(row_slices, acts);
            for (r, row_vals) in tile.iter().enumerate() {
                chunk[r * batch + t..r * batch + t + 4].copy_from_slice(row_vals);
            }
            t += 4;
        }
        if t + 2 <= batch {
            let acts: [&[A]; 2] =
                std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
            let tile = gemm8x2(row_slices, acts);
            for (r, row_vals) in tile.iter().enumerate() {
                chunk[r * batch + t..r * batch + t + 2].copy_from_slice(row_vals);
            }
            t += 2;
        }
        if t < batch {
            let col = dot8(row_slices, &act[t * blocks..(t + 1) * blocks]);
            for (r, &v) in col.iter().enumerate() {
                chunk[r * batch + t] = v;
            }
        }
        processed += 8;
    }
    if processed * batch < transposed_slice.len() {
        run_batch_rows_quant(
            data,
            start_row + processed,
            row_bytes,
            blocks,
            batch,
            act,
            &mut transposed_slice[processed * batch..],
            gemm4x2,
            dot4,
            dot1,
        );
    }
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Executes repacked 8-row quantized batched GEMM with optional pre-packed SMMLA panels and tail tiles."
)]
fn run_batch_rows_repacked8<A>(
    data: &[u8],
    width: usize,
    block_elems: usize,
    strip_block_bytes: usize,
    start_row: usize,
    batch: usize,
    act: &[A],
    panel_count: usize,
    transposed_slice: &mut [f32],
    gemm_panels: impl Fn(&[u8], &mut [f32], usize),
    gemm_8x8: impl Fn(&[u8], [&[A]; 8]) -> [[f32; 8]; 8],
    gemm_8x4: impl Fn(&[u8], [&[A]; 4]) -> [[f32; 4]; 8],
    gemm_8x2: impl Fn(&[u8], [&[A]; 2]) -> [[f32; 2]; 8],
    dot_strip: impl Fn(&[u8], &[A]) -> [f32; 8],
) {
    let blocks = width / block_elems;
    let strip_bytes = blocks * strip_block_bytes;
    let rows_here = transposed_slice.len() / batch;
    let mut row_idx = 0_usize;
    while row_idx < rows_here {
        let abs_row = start_row + row_idx;
        let strip_idx = abs_row / 8;
        let lane = abs_row % 8;
        let strip = &data[strip_idx * strip_bytes..(strip_idx + 1) * strip_bytes];
        let take = (8 - lane).min(rows_here - row_idx);
        let mut t = 0_usize;
        if panel_count > 0 && lane == 0 && take == 8 {
            gemm_panels(strip, &mut transposed_slice[row_idx * batch..], batch);
            t = panel_count * 8;
        } else {
            while t + 8 <= batch {
                let acts: [&[A]; 8] =
                    std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
                let tile = gemm_8x8(strip, acts);
                for local_r in 0..take {
                    let dst = &mut transposed_slice[(row_idx + local_r) * batch + t..];
                    dst[..8].copy_from_slice(&tile[lane + local_r]);
                }
                t += 8;
            }
        }
        if t + 4 <= batch {
            let acts: [&[A]; 4] =
                std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
            let tile = gemm_8x4(strip, acts);
            for local_r in 0..take {
                let dst = &mut transposed_slice[(row_idx + local_r) * batch + t..];
                dst[..4].copy_from_slice(&tile[lane + local_r]);
            }
            t += 4;
        }
        if t + 2 <= batch {
            let tile = gemm_8x2(
                strip,
                [
                    &act[t * blocks..(t + 1) * blocks],
                    &act[(t + 1) * blocks..(t + 2) * blocks],
                ],
            );
            for local_r in 0..take {
                let base = (row_idx + local_r) * batch + t;
                transposed_slice[base] = tile[lane + local_r][0];
                transposed_slice[base + 1] = tile[lane + local_r][1];
            }
            t += 2;
        }
        if t < batch {
            let col = dot_strip(strip, &act[t * blocks..(t + 1) * blocks]);
            for local_r in 0..take {
                transposed_slice[(row_idx + local_r) * batch + t] = col[lane + local_r];
            }
        }
        row_idx += take;
    }
}

#[cfg(all(test, windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Test wrapper exercising arbitrary row offsets on repacked Q4_K strips."
)]
fn run_batch_rows_repacked_q4_k(
    caps: Arm64QuantCaps,
    data: &[u8],
    width: usize,
    start_row: usize,
    batch: usize,
    act: &[Q8_KActBlock],
    act_q8_k_panels8: &[Q8_KActPanel8],
    q8_k_panel_count: usize,
    transposed_slice: &mut [f32],
) {
    let blocks = width / quant_kernels::QK_K;
    let panels = if q8_k_panel_count > 0 {
        &act_q8_k_panels8[..q8_k_panel_count * blocks]
    } else {
        &[]
    };
    run_batch_rows_repacked8(
        data,
        width,
        quant_kernels::QK_K,
        quant_kernels::Q4_K_REPACK8_BLOCK_BYTES,
        start_row,
        batch,
        act,
        q8_k_panel_count,
        transposed_slice,
        |strip, out_rows, stride| {
            quant_kernels::gemm_q4_k_repacked8_8x_panels(
                caps,
                strip,
                panels,
                q8_k_panel_count,
                blocks,
                out_rows,
                stride,
            );
        },
        |strip, a| quant_kernels::gemm_q4_k_repacked8_8x8(caps, strip, a),
        |strip, a| quant_kernels::gemm_q4_k_repacked8_8x4(caps, strip, a),
        |strip, [a0, a1]| quant_kernels::gemm_q4_k_repacked8_8x2(caps, strip, a0, a1),
        |strip, a| quant_kernels::dot_q4_k_repacked8(caps, strip, a),
    );
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Dispatches ARM64 quantized batch kernels with optional pre-packed Q8_0 and Q8_K SMMLA panels."
)]
fn batch_rows_quant_arm64(
    caps: Arm64QuantCaps,
    weights: WeightMatrix<'_>,
    start_row: usize,
    batch: usize,
    act_q8_0: &[Q8_0ActBlock],
    act_q8_0_panels8: &[Q8_0ActPanel8],
    q8_0_panel_count: usize,
    act_q8_k: &[Q8_KActBlock],
    act_q8_k_panels8: &[Q8_KActPanel8],
    q8_k_panel_count: usize,
    transposed_slice: &mut [f32],
) {
    let width = weights.input;
    match weights.data {
        WeightSlice::Q8(data) => {
            let blocks = width / 32;
            let panels = if q8_0_panel_count > 0 {
                &act_q8_0_panels8[..q8_0_panel_count * blocks]
            } else {
                &[]
            };
            run_batch_rows_quant8(
                data,
                start_row,
                blocks * 34,
                blocks,
                batch,
                act_q8_0,
                q8_0_panel_count,
                |r, out_rows, stride| {
                    quant_kernels::gemm_q8_0_8x_panels(
                        caps,
                        r,
                        panels,
                        q8_0_panel_count,
                        blocks,
                        out_rows,
                        stride,
                    );
                },
                transposed_slice,
                |r, a| quant_kernels::gemm_q8_0_8x8_finite_scales(caps, r, a),
                |r, a| quant_kernels::gemm_q8_0_8x4_finite_scales(caps, r, a),
                |r, a| quant_kernels::gemm_q8_0_8x2_finite_scales(caps, r, a),
                |r, a| quant_kernels::dot_q8_0_8rows_finite_scales(caps, r, a),
                |r, a, b| quant_kernels::gemm_q8_0_4x2(caps, r, a, b),
                |r, a| quant_kernels::dot_q8_0_4rows(caps, r, a),
                |r, a| quant_kernels::dot_q8_0_row(caps, r, a),
            );
        }
        WeightSlice::Q4K(data) => {
            let blocks = width / 256;
            run_batch_rows_quant(
                data,
                start_row,
                blocks * 144,
                blocks,
                batch,
                act_q8_k,
                transposed_slice,
                |r, a, b| quant_kernels::gemm_q4_k_4x2(caps, r, a, b),
                |r, a| quant_kernels::dot_q4_k_4rows(caps, r, a),
                |r, a| quant_kernels::dot_q4_k_row(caps, r, a),
            );
        }
        WeightSlice::RepackedQ8_0_8(data) => {
            let blocks = width / quant_kernels::Q8_0_BLOCK_ELEMENTS;
            let panels = if q8_0_panel_count > 0 {
                &act_q8_0_panels8[..q8_0_panel_count * blocks]
            } else {
                &[]
            };
            run_batch_rows_repacked8(
                data,
                width,
                quant_kernels::Q8_0_BLOCK_ELEMENTS,
                quant_kernels::REPACKED_Q8_0_8_BLOCK_BYTES,
                start_row,
                batch,
                act_q8_0,
                q8_0_panel_count,
                transposed_slice,
                |strip, out_rows, stride| {
                    quant_kernels::gemm_repacked_q8_0_8_8x_panels_finite_scales(
                        caps,
                        strip,
                        panels,
                        q8_0_panel_count,
                        blocks,
                        out_rows,
                        stride,
                    );
                },
                |strip, a| quant_kernels::gemm_repacked_q8_0_8_8x8(caps, strip, a),
                |strip, a| quant_kernels::gemm_repacked_q8_0_8_8x4(caps, strip, a),
                |strip, a| quant_kernels::gemm_repacked_q8_0_8_8x2(caps, strip, a),
                |strip, a| quant_kernels::dot_repacked_q8_0_8_finite_scales(caps, strip, a),
            );
        }
        WeightSlice::RepackedQ4K8(data) => {
            let blocks = width / quant_kernels::QK_K;
            let panels = if q8_k_panel_count > 0 {
                &act_q8_k_panels8[..q8_k_panel_count * blocks]
            } else {
                &[]
            };
            run_batch_rows_repacked8(
                data,
                width,
                quant_kernels::QK_K,
                quant_kernels::Q4_K_REPACK8_BLOCK_BYTES,
                start_row,
                batch,
                act_q8_k,
                q8_k_panel_count,
                transposed_slice,
                |strip, out_rows, stride| {
                    quant_kernels::gemm_q4_k_repacked8_8x_panels(
                        caps,
                        strip,
                        panels,
                        q8_k_panel_count,
                        blocks,
                        out_rows,
                        stride,
                    );
                },
                |strip, a| quant_kernels::gemm_q4_k_repacked8_8x8(caps, strip, a),
                |strip, a| quant_kernels::gemm_q4_k_repacked8_8x4(caps, strip, a),
                |strip, [a0, a1]| quant_kernels::gemm_q4_k_repacked8_8x2(caps, strip, a0, a1),
                |strip, a| quant_kernels::dot_q4_k_repacked8(caps, strip, a),
            );
        }
        WeightSlice::Q6K(data) => {
            let blocks = width / 256;
            let panels = if q8_k_panel_count > 0 {
                &act_q8_k_panels8[..q8_k_panel_count * blocks]
            } else {
                &[]
            };
            run_batch_rows_quant8(
                data,
                start_row,
                blocks * 210,
                blocks,
                batch,
                act_q8_k,
                q8_k_panel_count,
                |r, out_rows, stride| {
                    quant_kernels::gemm_q6_k_8x_panels(
                        caps,
                        r,
                        panels,
                        q8_k_panel_count,
                        blocks,
                        out_rows,
                        stride,
                    );
                },
                transposed_slice,
                |r, a| quant_kernels::gemm_q6_k_8x8(caps, r, a),
                |r, a| quant_kernels::gemm_q6_k_8x4(caps, r, a),
                |r, a| quant_kernels::gemm_q6_k_8x2(caps, r, a),
                |r, a| quant_kernels::dot_q6_k_8rows_finite_scales(caps, r, a),
                |r, a, b| quant_kernels::gemm_q6_k_4x2(caps, r, a, b),
                |r, a| quant_kernels::dot_q6_k_4rows(caps, r, a),
                |r, a| quant_kernels::dot_q6_k_row(caps, r, a),
            );
        }
        WeightSlice::Float(_) => {}
    }
}

fn scatter_tail_rows(
    transposed: &[f32],
    row_stride: usize,
    output: usize,
    batch: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    let full_quads = batch / 4;
    let rem = batch % 4;
    if rem == 0 {
        return true;
    }
    let mut all_finite = true;
    let tail_quad = full_quads * 4;
    let tail_out = &mut out[tail_quad * output..batch * output];
    for pos in 0..rem {
        let dst_row = &mut tail_out[pos * output..(pos + 1) * output];
        if let Some(b) = bias {
            for ((r, dst), &bv) in dst_row.iter_mut().enumerate().zip(b) {
                let v = transposed[r * row_stride + tail_quad + pos] + bv;
                if !v.is_finite() {
                    all_finite = false;
                }
                *dst = v;
            }
        } else {
            for (r, dst) in dst_row.iter_mut().enumerate() {
                let v = transposed[r * row_stride + tail_quad + pos];
                if !v.is_finite() {
                    all_finite = false;
                }
                *dst = v;
            }
        }
    }
    all_finite
}

fn scatter_transposed_to_batch(
    transposed: &[f32],
    row_stride: usize,
    output: usize,
    batch: usize,
    workers: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> bool {
    const PARALLEL_SCATTER_WORK: usize = 8_192;
    if batch == 0 || output == 0 {
        return true;
    }
    let level = simd_level();
    let full_quads = batch / 4;
    let all_finite = std::sync::atomic::AtomicBool::new(true);
    if full_quads > 0 {
        let quad_out = &mut out[..full_quads * 4 * output];
        if workers > 1 && full_quads >= 2 && quad_out.len() >= PARALLEL_SCATTER_WORK {
            row_workers::run_aligned(quad_out, workers, 4 * output, &|elem_off, slice| {
                let ok = dispatch!(
                    level,
                    simd => scatter_quads_simd(simd, transposed, row_stride, output, elem_off, bias, slice)
                );
                if !ok {
                    all_finite.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            });
        } else if !dispatch!(
            level,
            simd => scatter_quads_simd(simd, transposed, row_stride, output, 0, bias, quad_out)
        ) {
            all_finite.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let tail_ok = scatter_tail_rows(transposed, row_stride, output, batch, bias, out);
    all_finite.load(std::sync::atomic::Ordering::Relaxed) && tail_ok
}

#[cfg(test)]
fn scatter_rows_to_batch(
    transposed: &[f32],
    output: usize,
    batch: usize,
    workers: usize,
    out: &mut [f32],
) {
    let _ = scatter_transposed_to_batch(transposed, batch, output, batch, workers, None, out);
}

#[expect(
    clippy::too_many_arguments,
    reason = "Scatters all sibling group outputs, fuses optional biases, and checks finiteness in one barrier."
)]
fn scatter_group_to_batch(
    transposed: &[f32],
    row_offsets: &[usize],
    row_stride: usize,
    outputs: &[usize],
    biases: &[Option<&[f32]>],
    batch: usize,
    workers: usize,
    outs: &mut [&mut [f32]],
) -> bool {
    const PARALLEL_SCATTER_WORK: usize = 8_192;
    let count = outs.len();
    if batch == 0 || count == 0 {
        return true;
    }
    let level = simd_level();
    let full_quads = batch / 4;
    let total_quad_elems: usize = outputs.iter().map(|&o| full_quads * 4 * o).sum();
    let all_finite = std::sync::atomic::AtomicBool::new(true);

    if full_quads > 0 {
        let active_workers = workers
            .clamp(1, crate::threads::MAX_WORKERS)
            .min(full_quads);
        if active_workers > 1 && total_quad_elems >= PARALLEL_SCATTER_WORK {
            let chunk_quads = full_quads.div_ceil(active_workers);
            let num_tasks = full_quads.div_ceil(chunk_quads);
            let mut tasks: [[Option<&mut [f32]>; 4]; crate::threads::MAX_WORKERS] =
                [const { [const { None }; 4] }; crate::threads::MAX_WORKERS];
            let tasks = &mut tasks[..num_tasks];
            for (idx, out) in outs.iter_mut().enumerate() {
                let output = outputs[idx];
                if output > 0 {
                    let quad_len = full_quads * 4 * output;
                    let chunk_elems = chunk_quads * 4 * output;
                    for (task, chunk) in tasks
                        .iter_mut()
                        .zip(out[..quad_len].chunks_mut(chunk_elems))
                    {
                        task[idx] = Some(chunk);
                    }
                }
            }
            row_workers::run_slice_aligned(tasks, active_workers, 1, &|start_task, tasks| {
                for (local_idx, task) in tasks.iter_mut().enumerate() {
                    let q_start = (start_task + local_idx) * chunk_quads;
                    for (idx, chunk) in task[..count].iter_mut().enumerate() {
                        if let Some(out_chunk) = chunk.as_deref_mut() {
                            let output = outputs[idx];
                            let t_base = row_offsets[idx] * row_stride;
                            let elem_off = q_start * 4 * output;
                            let ok = dispatch!(
                                level,
                                simd => scatter_quads_simd(
                                    simd,
                                    &transposed[t_base..],
                                    row_stride,
                                    output,
                                    elem_off,
                                    biases[idx],
                                    out_chunk,
                                )
                            );
                            if !ok {
                                all_finite.store(false, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    }
                }
            });
        } else {
            for idx in 0..count {
                let output = outputs[idx];
                if output == 0 {
                    continue;
                }
                let t_base = row_offsets[idx] * row_stride;
                let quad_out = &mut outs[idx][..full_quads * 4 * output];
                if !dispatch!(
                    level,
                    simd => scatter_quads_simd(
                        simd,
                        &transposed[t_base..],
                        row_stride,
                        output,
                        0,
                        biases[idx],
                        quad_out,
                    )
                ) {
                    all_finite.store(false, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
    }

    let mut tail_ok = true;
    for idx in 0..count {
        let output = outputs[idx];
        if output > 0 {
            let t_base = row_offsets[idx] * row_stride;
            if !scatter_tail_rows(
                &transposed[t_base..],
                row_stride,
                output,
                batch,
                biases[idx],
                outs[idx],
            ) {
                tail_ok = false;
            }
        }
    }
    all_finite.load(std::sync::atomic::Ordering::Relaxed) && tail_ok
}

/// Transpose row-major `[rows, cols]` `f32` matrix into `[cols, rows]` using
/// `4x4` SIMD shuffles and `row_workers` (`0 ULP` bit-exact).
pub(super) fn transpose_f32_matrix(
    src: &[f32],
    rows: usize,
    cols: usize,
    workers: usize,
    dst: &mut [f32],
) {
    let _ = scatter_transposed_to_batch(src, cols, rows, cols, workers, None, dst);
}

#[inline(always)]
fn add_bias_and_check_finite_simd<S: Simd>(
    simd: S,
    values: &mut [f32],
    bias: Option<&[f32]>,
) -> bool {
    let inf = f32x4::splat(simd, f32::INFINITY);
    let mut all_finite = true;
    if let Some(b) = bias {
        let (v_chunks, v_tail) = values.as_chunks_mut::<4>();
        let (b_chunks, b_tail) = b.as_chunks::<4>();
        for (vc, bc) in v_chunks.iter_mut().zip(b_chunks) {
            let sum = f32x4::from_slice(simd, vc) + f32x4::from_slice(simd, bc);
            if !sum.abs().simd_lt(inf).all_true() {
                all_finite = false;
            }
            sum.store_slice(vc);
        }
        for (v, &bv) in v_tail.iter_mut().zip(b_tail) {
            *v += bv;
            if !v.is_finite() {
                all_finite = false;
            }
        }
    } else {
        all_finite = ensure_finite_simd(simd, values);
    }
    all_finite
}

#[cfg(all(windows, feature = "rust-service"))]
struct TargetBandPlan {
    cols: Vec<usize>,
    workers: Vec<usize>,
}

#[cfg(all(windows, feature = "rust-service"))]
fn plan_group_band_buckets(
    outputs: &[usize],
    row_align: usize,
    workers: usize,
) -> (usize, Vec<TargetBandPlan>) {
    let align = row_align.max(1);
    let total_groups: usize = outputs
        .iter()
        .filter(|&&out| out > 0)
        .map(|&out| out.div_ceil(align))
        .sum();
    if total_groups == 0 {
        return (0, Vec::new());
    }
    let target_workers = workers
        .clamp(1, crate::threads::MAX_WORKERS)
        .min(total_groups);
    let base = total_groups / target_workers;
    let rem = total_groups % target_workers;
    let mut worker_idx = 0_usize;
    let mut worker_rem_groups = base + usize::from(0 < rem);
    let mut plans = Vec::with_capacity(outputs.len());
    for &output in outputs {
        let mut rem_rows = output;
        let mut rem_groups = if output == 0 {
            0
        } else {
            output.div_ceil(align)
        };
        let mut cols = Vec::new();
        let mut band_workers = Vec::new();
        while rem_groups > 0 {
            let take_groups = rem_groups.min(worker_rem_groups);
            let take_rows = take_groups.saturating_mul(align).min(rem_rows);
            cols.push(take_rows);
            band_workers.push(worker_idx);
            rem_rows -= take_rows;
            rem_groups -= take_groups;
            worker_rem_groups -= take_groups;
            if worker_rem_groups == 0 && worker_idx + 1 < target_workers {
                worker_idx += 1;
                worker_rem_groups = base + usize::from(worker_idx < rem);
            }
        }
        plans.push(TargetBandPlan {
            cols,
            workers: band_workers,
        });
    }
    (target_workers, plans)
}

#[cfg(all(windows, feature = "rust-service"))]
fn aligned_band_cols(output: usize, workers: usize, align: usize) -> Vec<usize> {
    if output == 0 {
        return Vec::new();
    }
    let eff_align = align.max(1);
    let groups = output.div_ceil(eff_align);
    let active = workers
        .clamp(1, crate::threads::MAX_WORKERS)
        .min(groups.max(1));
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

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Writes the remaining 0..7 tail tokens for an 8-row unaligned/row-major strip into a RowMajorBand."
)]
fn write_8row_tail_tokens<A>(
    row_slices: [&[u8]; 8],
    blocks: usize,
    batch: usize,
    mut t: usize,
    act: &[A],
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    b_slice: Option<&[f32]>,
    gemm8x4: &(impl Fn([&[u8]; 8], [&[A]; 4]) -> [[f32; 4]; 8] + ?Sized),
    gemm8x2: &(impl Fn([&[u8]; 8], [&[A]; 2]) -> [[f32; 2]; 8] + ?Sized),
    dot8: &(impl Fn([&[u8]; 8], &[A]) -> [f32; 8] + ?Sized),
) -> bool {
    let mut all_finite = true;
    if t + 4 <= batch {
        let acts: [&[A]; 4] = std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
        let tile = gemm8x4(row_slices, acts);
        for k in 0..4 {
            let col: [f32; 8] = std::array::from_fn(|r| tile[r][k]);
            if !band.write_token_slice_biased(t + k, local_col, &col, b_slice) {
                all_finite = false;
            }
        }
        t += 4;
    }
    if t + 2 <= batch {
        let acts: [&[A]; 2] = std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
        let tile = gemm8x2(row_slices, acts);
        for k in 0..2 {
            let col: [f32; 8] = std::array::from_fn(|r| tile[r][k]);
            if !band.write_token_slice_biased(t + k, local_col, &col, b_slice) {
                all_finite = false;
            }
        }
        t += 2;
    }
    if t < batch {
        let col = dot8(row_slices, &act[t * blocks..(t + 1) * blocks]);
        if !band.write_token_slice_biased(t, local_col, &col, b_slice) {
            all_finite = false;
        }
    }
    all_finite
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Executes quantized 8-row/4-row/1-row GEMMs directly into a disjoint RowMajorBand with optional fused bias."
)]
fn run_band_8row_quant<A>(
    data: &[u8],
    row_bytes: usize,
    blocks: usize,
    batch: usize,
    bias: Option<&[f32]>,
    act: &[A],
    panel_count: usize,
    band: &mut RowMajorBand<'_>,
    gemm_strips_into_band: impl Fn(usize, usize, &mut RowMajorBand<'_>, usize, Option<&[f32]>) -> bool,
    gemm8x8: impl Fn([&[u8]; 8], [&[A]; 8]) -> [[f32; 8]; 8],
    gemm8x4: impl Fn([&[u8]; 8], [&[A]; 4]) -> [[f32; 4]; 8],
    gemm8x2: impl Fn([&[u8]; 8], [&[A]; 2]) -> [[f32; 2]; 8],
    dot8: impl Fn([&[u8]; 8], &[A]) -> [f32; 8],
    gemm4x2: impl Fn([&[u8]; 4], &[A], &[A]) -> [[f32; 2]; 4],
    dot4: impl Fn([&[u8]; 4], &[A]) -> [f32; 4],
    dot1: impl Fn(&[u8], &[A]) -> f32,
) -> bool {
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
        if t_panel_end < batch {
            for s in 0..strip_count {
                let s_local_col = s * 8;
                let abs_row = start_row + s_local_col;
                let row_slices = eight_rows(data, abs_row, row_bytes);
                let b_slice = bias.map(|b| &b[abs_row..abs_row + 8]);
                if !write_8row_tail_tokens(
                    row_slices,
                    blocks,
                    batch,
                    t_panel_end,
                    act,
                    band,
                    s_local_col,
                    b_slice,
                    &gemm8x4,
                    &gemm8x2,
                    &dot8,
                ) {
                    all_finite = false;
                }
            }
        }
        local_col = strip_rows;
    } else {
        while local_col + 8 <= rows_here {
            let abs_row = start_row + local_col;
            let row_slices = eight_rows(data, abs_row, row_bytes);
            let b_slice = bias.map(|b| &b[abs_row..abs_row + 8]);
            let mut t = 0_usize;
            while t + 8 <= batch {
                let acts: [&[A]; 8] =
                    std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
                let tile = gemm8x8(row_slices, acts);
                for k in 0..8 {
                    let col: [f32; 8] = std::array::from_fn(|r| tile[r][k]);
                    if !band.write_token_slice_biased(t + k, local_col, &col, b_slice) {
                        all_finite = false;
                    }
                }
                t += 8;
            }
            if !write_8row_tail_tokens(
                row_slices, blocks, batch, t, act, band, local_col, b_slice, &gemm8x4, &gemm8x2,
                &dot8,
            ) {
                all_finite = false;
            }
            local_col += 8;
        }
    }
    while local_col + 4 <= rows_here {
        let abs_row = start_row + local_col;
        let row_slices = four_rows(data, abs_row, row_bytes);
        let b4: Option<[f32; 4]> = bias.map(|b| std::array::from_fn(|r| b[abs_row + r]));
        let b_slice = b4.as_ref().map(|a| a.as_slice());
        let mut t = 0_usize;
        while t + 1 < batch {
            let res = gemm4x2(
                row_slices,
                &act[t * blocks..(t + 1) * blocks],
                &act[(t + 1) * blocks..(t + 2) * blocks],
            );
            let c0: [f32; 4] = std::array::from_fn(|r| res[r][0]);
            let c1: [f32; 4] = std::array::from_fn(|r| res[r][1]);
            if !band.write_token_slice_biased(t, local_col, &c0, b_slice) {
                all_finite = false;
            }
            if !band.write_token_slice_biased(t + 1, local_col, &c1, b_slice) {
                all_finite = false;
            }
            t += 2;
        }
        if t < batch {
            let col = dot4(row_slices, &act[t * blocks..(t + 1) * blocks]);
            if !band.write_token_slice_biased(t, local_col, &col, b_slice) {
                all_finite = false;
            }
        }
        local_col += 4;
    }
    while local_col < rows_here {
        let abs_row = start_row + local_col;
        let w_row = &data[abs_row * row_bytes..(abs_row + 1) * row_bytes];
        let b1 = bias.map(|b| [b[abs_row]]);
        let b_slice = b1.as_ref().map(|a| a.as_slice());
        for t in 0..batch {
            let val = dot1(w_row, &act[t * blocks..(t + 1) * blocks]);
            if !band.write_token_slice_biased(t, local_col, &[val], b_slice) {
                all_finite = false;
            }
        }
        local_col += 1;
    }
    all_finite
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Writes the remaining 0..7 tail tokens for a repacked 8-row strip into a RowMajorBand."
)]
fn write_repacked_tail_tokens<A>(
    strip: &[u8],
    blocks: usize,
    batch: usize,
    mut t: usize,
    act: &[A],
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    lane: usize,
    take: usize,
    b_slice: Option<&[f32]>,
    gemm_8x4: &(impl Fn(&[u8], [&[A]; 4]) -> [[f32; 4]; 8] + ?Sized),
    gemm_8x2: &(impl Fn(&[u8], [&[A]; 2]) -> [[f32; 2]; 8] + ?Sized),
    dot_strip: &(impl Fn(&[u8], &[A]) -> [f32; 8] + ?Sized),
) -> bool {
    let mut all_finite = true;
    if t + 4 <= batch {
        let acts: [&[A]; 4] = std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
        let tile = gemm_8x4(strip, acts);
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
    if t + 2 <= batch {
        let tile = gemm_8x2(
            strip,
            [
                &act[t * blocks..(t + 1) * blocks],
                &act[(t + 1) * blocks..(t + 2) * blocks],
            ],
        );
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
    if t < batch {
        let col = dot_strip(strip, &act[t * blocks..(t + 1) * blocks]);
        if !band.write_token_slice_biased(t, local_col, &col[lane..lane + take], b_slice) {
            all_finite = false;
        }
    }
    all_finite
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Executes repacked 8-row quantized band GEMM directly into a disjoint RowMajorBand."
)]
fn run_band_repacked8_quant<A>(
    data: &[u8],
    width: usize,
    block_elems: usize,
    strip_block_bytes: usize,
    batch: usize,
    bias: Option<&[f32]>,
    act: &[A],
    panel_count: usize,
    band: &mut RowMajorBand<'_>,
    gemm_strips_into_band: impl Fn(usize, usize, &mut RowMajorBand<'_>, usize, Option<&[f32]>) -> bool,
    gemm_8x8: impl Fn(&[u8], [&[A]; 8]) -> [[f32; 8]; 8],
    gemm_8x4: impl Fn(&[u8], [&[A]; 4]) -> [[f32; 4]; 8],
    gemm_8x2: impl Fn(&[u8], [&[A]; 2]) -> [[f32; 2]; 8],
    dot_strip: impl Fn(&[u8], &[A]) -> [f32; 8],
) -> bool {
    let blocks = width / block_elems;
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
            if t_panel_end < batch {
                for s in 0..strip_count {
                    let s_local_col = local_col + s * 8;
                    let s_abs_row = abs_row + s * 8;
                    let strip =
                        &data[(strip_idx + s) * strip_bytes..(strip_idx + s + 1) * strip_bytes];
                    let b_slice = bias.map(|b| &b[s_abs_row..s_abs_row + 8]);
                    if !write_repacked_tail_tokens(
                        strip,
                        blocks,
                        batch,
                        t_panel_end,
                        act,
                        band,
                        s_local_col,
                        0,
                        8,
                        b_slice,
                        &gemm_8x4,
                        &gemm_8x2,
                        &dot_strip,
                    ) {
                        all_finite = false;
                    }
                }
            }
            local_col += strip_rows;
            continue;
        }
        let strip = &data[strip_idx * strip_bytes..(strip_idx + 1) * strip_bytes];
        let take = (8 - lane).min(rows_here - local_col);
        let b_slice = bias.map(|b| &b[abs_row..abs_row + take]);
        let mut t = 0_usize;
        while t + 8 <= batch {
            let acts: [&[A]; 8] =
                std::array::from_fn(|k| &act[(t + k) * blocks..(t + k + 1) * blocks]);
            let tile = gemm_8x8(strip, acts);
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
            strip, blocks, batch, t, act, band, local_col, lane, take, b_slice, &gemm_8x4,
            &gemm_8x2, &dot_strip,
        ) {
            all_finite = false;
        }
        local_col += take;
    }
    all_finite
}

#[cfg(all(windows, feature = "rust-service"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Executes quantized GEMM directly into a disjoint RowMajorBand with fused bias and finiteness check."
)]
fn run_band_quant_arm64(
    caps: Arm64QuantCaps,
    weights: WeightMatrix<'_>,
    batch: usize,
    bias: Option<&[f32]>,
    act_q8_0: &[Q8_0ActBlock],
    act_q8_0_panels8: &[Q8_0ActPanel8],
    q8_0_panel_count: usize,
    act_q8_k: &[Q8_KActBlock],
    act_q8_k_panels8: &[Q8_KActPanel8],
    q8_k_panel_count: usize,
    band: &mut RowMajorBand<'_>,
) -> bool {
    let width = weights.input;
    match weights.data {
        WeightSlice::Q8(data) => {
            let blocks = width / 32;
            let panels = if q8_0_panel_count > 0 {
                &act_q8_0_panels8[..q8_0_panel_count * blocks]
            } else {
                &[]
            };
            run_band_8row_quant(
                data,
                blocks * 34,
                blocks,
                batch,
                bias,
                act_q8_0,
                q8_0_panel_count,
                band,
                |start_row, strip_count, b, local_col, bias_slice| {
                    quant_kernels::gemm_q8_0_8x_panels_strips_into_band::<true>(
                        caps,
                        data,
                        start_row,
                        strip_count,
                        panels,
                        q8_0_panel_count,
                        blocks,
                        b,
                        local_col,
                        bias_slice,
                    )
                },
                |r, a| quant_kernels::gemm_q8_0_8x8_finite_scales(caps, r, a),
                |r, a| quant_kernels::gemm_q8_0_8x4_finite_scales(caps, r, a),
                |r, a| quant_kernels::gemm_q8_0_8x2_finite_scales(caps, r, a),
                |r, a| quant_kernels::dot_q8_0_8rows_finite_scales(caps, r, a),
                |r, a, b| quant_kernels::gemm_q8_0_4x2(caps, r, a, b),
                |r, a| quant_kernels::dot_q8_0_4rows(caps, r, a),
                |r, a| quant_kernels::dot_q8_0_row(caps, r, a),
            )
        }
        WeightSlice::Q4K(data) => {
            let blocks = width / 256;
            let row_bytes = blocks * 144;
            let start_row = band.col_start();
            let rows_here = band.col_len();
            let mut local_col = 0_usize;
            let mut all_finite = true;
            while local_col + 4 <= rows_here {
                let abs_row = start_row + local_col;
                let row_slices = four_rows(data, abs_row, row_bytes);
                let b4: Option<[f32; 4]> = bias.map(|b| std::array::from_fn(|r| b[abs_row + r]));
                let b_slice = b4.as_ref().map(|a| a.as_slice());
                let mut t = 0_usize;
                while t + 1 < batch {
                    let res = quant_kernels::gemm_q4_k_4x2(
                        caps,
                        row_slices,
                        &act_q8_k[t * blocks..(t + 1) * blocks],
                        &act_q8_k[(t + 1) * blocks..(t + 2) * blocks],
                    );
                    let c0: [f32; 4] = std::array::from_fn(|r| res[r][0]);
                    let c1: [f32; 4] = std::array::from_fn(|r| res[r][1]);
                    if !band.write_token_slice_biased(t, local_col, &c0, b_slice) {
                        all_finite = false;
                    }
                    if !band.write_token_slice_biased(t + 1, local_col, &c1, b_slice) {
                        all_finite = false;
                    }
                    t += 2;
                }
                if t < batch {
                    let col = quant_kernels::dot_q4_k_4rows(
                        caps,
                        row_slices,
                        &act_q8_k[t * blocks..(t + 1) * blocks],
                    );
                    if !band.write_token_slice_biased(t, local_col, &col, b_slice) {
                        all_finite = false;
                    }
                }
                local_col += 4;
            }
            while local_col < rows_here {
                let abs_row = start_row + local_col;
                let w_row = &data[abs_row * row_bytes..(abs_row + 1) * row_bytes];
                let b1 = bias.map(|b| [b[abs_row]]);
                let b_slice = b1.as_ref().map(|a| a.as_slice());
                for t in 0..batch {
                    let val = quant_kernels::dot_q4_k_row(
                        caps,
                        w_row,
                        &act_q8_k[t * blocks..(t + 1) * blocks],
                    );
                    if !band.write_token_slice_biased(t, local_col, &[val], b_slice) {
                        all_finite = false;
                    }
                }
                local_col += 1;
            }
            all_finite
        }
        WeightSlice::RepackedQ8_0_8(data) => {
            let blocks = width / quant_kernels::Q8_0_BLOCK_ELEMENTS;
            let panels = if q8_0_panel_count > 0 {
                &act_q8_0_panels8[..q8_0_panel_count * blocks]
            } else {
                &[]
            };
            run_band_repacked8_quant(
                data,
                width,
                quant_kernels::Q8_0_BLOCK_ELEMENTS,
                quant_kernels::REPACKED_Q8_0_8_BLOCK_BYTES,
                batch,
                bias,
                act_q8_0,
                q8_0_panel_count,
                band,
                |start_strip, strip_count, b, local_col, bias_slice| {
                    quant_kernels::gemm_repacked_q8_0_8_8x_panels_finite_scales_strips_into_band(
                        caps,
                        data,
                        start_strip,
                        strip_count,
                        panels,
                        q8_0_panel_count,
                        blocks,
                        b,
                        local_col,
                        bias_slice,
                    )
                },
                |strip, a| quant_kernels::gemm_repacked_q8_0_8_8x8(caps, strip, a),
                |strip, a| quant_kernels::gemm_repacked_q8_0_8_8x4(caps, strip, a),
                |strip, a| quant_kernels::gemm_repacked_q8_0_8_8x2(caps, strip, a),
                |strip, a| quant_kernels::dot_repacked_q8_0_8_finite_scales(caps, strip, a),
            )
        }
        WeightSlice::RepackedQ4K8(data) => {
            let blocks = width / quant_kernels::QK_K;
            let panels = if q8_k_panel_count > 0 {
                &act_q8_k_panels8[..q8_k_panel_count * blocks]
            } else {
                &[]
            };
            run_band_repacked8_quant(
                data,
                width,
                quant_kernels::QK_K,
                quant_kernels::Q4_K_REPACK8_BLOCK_BYTES,
                batch,
                bias,
                act_q8_k,
                q8_k_panel_count,
                band,
                |start_strip, strip_count, b, local_col, bias_slice| {
                    quant_kernels::gemm_q4_k_repacked8_8x_panels_strips_into_band::<true>(
                        caps,
                        data,
                        start_strip,
                        strip_count,
                        panels,
                        q8_k_panel_count,
                        blocks,
                        b,
                        local_col,
                        bias_slice,
                    )
                },
                |strip, a| quant_kernels::gemm_q4_k_repacked8_8x8(caps, strip, a),
                |strip, a| quant_kernels::gemm_q4_k_repacked8_8x4(caps, strip, a),
                |strip, [a0, a1]| quant_kernels::gemm_q4_k_repacked8_8x2(caps, strip, a0, a1),
                |strip, a| quant_kernels::dot_q4_k_repacked8(caps, strip, a),
            )
        }
        WeightSlice::Q6K(data) => {
            let blocks = width / 256;
            let panels = if q8_k_panel_count > 0 {
                &act_q8_k_panels8[..q8_k_panel_count * blocks]
            } else {
                &[]
            };
            run_band_8row_quant(
                data,
                blocks * 210,
                blocks,
                batch,
                bias,
                act_q8_k,
                q8_k_panel_count,
                band,
                |start_row, strip_count, b, local_col, bias_slice| {
                    quant_kernels::gemm_q6_k_8x_panels_strips_into_band::<true>(
                        caps,
                        data,
                        start_row,
                        strip_count,
                        panels,
                        q8_k_panel_count,
                        blocks,
                        b,
                        local_col,
                        bias_slice,
                    )
                },
                |r, a| quant_kernels::gemm_q6_k_8x8(caps, r, a),
                |r, a| quant_kernels::gemm_q6_k_8x4(caps, r, a),
                |r, a| quant_kernels::gemm_q6_k_8x2(caps, r, a),
                |r, a| quant_kernels::dot_q6_k_8rows_finite_scales(caps, r, a),
                |r, a, b| quant_kernels::gemm_q6_k_4x2(caps, r, a, b),
                |r, a| quant_kernels::dot_q6_k_4rows(caps, r, a),
                |r, a| quant_kernels::dot_q6_k_row(caps, r, a),
            )
        }
        WeightSlice::Float(_) => true,
    }
}

/// Matrix multiplication for a pre-transposed batch `[batch, input]` into `[batch, output]`
/// using `4x8` / `4x4` SIMD tiles (or ARM64 `I8MM`/`SDOT` kernels) and `row_workers`,
/// with optional fused bias and in-register finiteness check, returning `false` on non-finite output.
pub(super) fn multiply_batch_prepared_biased_into(
    weights: WeightMatrix<'_>,
    prepared: &mut PreparedBatch,
    raw_input: &[f32],
    bias: Option<&[f32]>,
    workers: usize,
    transposed_scratch: &mut Vec<f32>,
    out: &mut [f32],
) -> bool {
    let output = weights.output;
    let batch = prepared.batch;
    if batch == 0 || output == 0 {
        return true;
    }
    let level = simd_level();
    #[cfg(all(windows, feature = "rust-service"))]
    if !matches!(weights.data, WeightSlice::Float(_)) {
        if batch == 1 {
            multiply_single_into(weights, raw_input, workers, out);
            return dispatch!(level, simd => add_bias_and_check_finite_simd(simd, out, bias));
        }
        let caps = quantize_batch_activations_into(
            prepared,
            [weights],
            raw_input,
            batch,
            weights.input,
            workers,
        );
        let row_align = effective_matmul_row_align(quant_row_align(weights.data), output, workers);
        let band_cols = aligned_band_cols(output, workers, row_align);
        if let Some(mut bands) =
            quant_kernels::split_row_major_bands(out, batch, output, &band_cols)
        {
            let all_finite = std::sync::atomic::AtomicBool::new(true);
            let active_workers = workers
                .clamp(1, crate::threads::MAX_WORKERS)
                .min(bands.len().max(1));
            row_workers::run_slice_aligned(&mut bands, active_workers, 1, &|_, worker_bands| {
                for band in worker_bands {
                    if !run_band_quant_arm64(
                        caps,
                        weights,
                        batch,
                        bias,
                        &prepared.act_q8_0,
                        &prepared.act_q8_0_panels8,
                        prepared.q8_0_panel_count,
                        &prepared.act_q8_k,
                        &prepared.act_q8_k_panels8,
                        prepared.q8_k_panel_count,
                        band,
                    ) {
                        all_finite.store(false, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            });
            return all_finite.load(std::sync::atomic::Ordering::Relaxed);
        }
        return false;
    }

    prepared.ensure_quads(raw_input, workers);
    let num_quads = prepared.num_quads;
    if num_quads > 0 && output > 0 {
        let row_stride = num_quads * 4;
        let needed = output * row_stride;
        if transposed_scratch.len() < needed {
            transposed_scratch.resize(needed, 0.0);
        }
        let transposed = &mut transposed_scratch[..needed];
        let row_align = effective_matmul_row_align(4, output, workers);
        row_workers::run_aligned(
            transposed,
            workers,
            row_align * row_stride,
            &|elem_off, slice| {
                let start_row = elem_off / row_stride;
                dispatch!(
                    level,
                    simd => batch_rows_simd(simd, weights, start_row, &prepared.quads, num_quads, slice)
                );
            },
        );
        return scatter_transposed_to_batch(
            transposed,
            row_stride,
            output,
            prepared.batch,
            workers,
            bias,
            out,
        );
    }
    true
}

/// Bit-exact matrix multiplication for a pre-transposed batch `[batch, input]`
/// using `4x8` / `4x4` SIMD tiles (or ARM64 `I8MM`/`SDOT` kernels) and `row_workers`.
#[cfg(test)]
pub(super) fn multiply_batch_prepared_into(
    weights: WeightMatrix<'_>,
    prepared: &mut PreparedBatch,
    raw_input: &[f32],
    workers: usize,
    transposed_scratch: &mut Vec<f32>,
    out: &mut [f32],
) {
    let _ = multiply_batch_prepared_biased_into(
        weights,
        prepared,
        raw_input,
        None,
        workers,
        transposed_scratch,
        out,
    );
}

/// Bit-exact batched matrix multiplication writing directly in `[output, batch]` channel-major
/// layout, avoiding batch transpose scatter for callers that consume channel-major tensors.
pub(super) fn multiply_batch_channel_major_into(
    weights: WeightMatrix<'_>,
    prepared: &mut PreparedBatch,
    raw_input: &[f32],
    workers: usize,
    transposed_scratch: &mut Vec<f32>,
    out: &mut [f32],
) {
    let output = weights.output;
    let batch = prepared.batch;
    if batch == 0 || output == 0 {
        return;
    }
    #[cfg(all(windows, feature = "rust-service"))]
    if !matches!(weights.data, WeightSlice::Float(_)) {
        if batch == 1 {
            multiply_single_into(weights, raw_input, workers, out);
            return;
        }
        let caps = quantize_batch_activations_into(
            prepared,
            [weights],
            raw_input,
            batch,
            weights.input,
            workers,
        );
        let row_align = effective_matmul_row_align(quant_row_align(weights.data), output, workers);
        row_workers::run_aligned(out, workers, row_align * batch, &|elem_off, slice| {
            let start_row = elem_off / batch;
            batch_rows_quant_arm64(
                caps,
                weights,
                start_row,
                batch,
                &prepared.act_q8_0,
                &prepared.act_q8_0_panels8,
                prepared.q8_0_panel_count,
                &prepared.act_q8_k,
                &prepared.act_q8_k_panels8,
                prepared.q8_k_panel_count,
                slice,
            );
        });
        return;
    }

    if let WeightSlice::Float(data) = weights.data
        && prepared.panels16_ready
    {
        let num_p16 = prepared.num_panels16;
        let level = simd_level();
        if num_p16 > 0 && output > 0 {
            let row_stride = num_p16 * 16;
            let row_align = effective_matmul_row_align(4, output, workers);
            if row_stride == batch {
                row_workers::run_aligned(out, workers, row_align * batch, &|elem_off, slice| {
                    let start_row = elem_off / batch;
                    dispatch!(
                        level,
                        simd => batch_f32_panels16(
                            simd,
                            data,
                            start_row,
                            weights.input,
                            &prepared.panels16,
                            num_p16,
                            slice,
                        )
                    );
                });
                return;
            }
            let needed = output * row_stride;
            if transposed_scratch.len() < needed {
                transposed_scratch.resize(needed, 0.0);
            }
            let transposed = &mut transposed_scratch[..needed];
            row_workers::run_aligned(
                transposed,
                workers,
                row_align * row_stride,
                &|elem_off, slice| {
                    let start_row = elem_off / row_stride;
                    dispatch!(
                        level,
                        simd => batch_f32_panels16(
                            simd,
                            data,
                            start_row,
                            weights.input,
                            &prepared.panels16,
                            num_p16,
                            slice,
                        )
                    );
                },
            );
            if workers > 1 && out.len() >= 8_192 {
                row_workers::run_aligned(out, workers, batch, &|elem_off, dst_slice| {
                    let first_row = elem_off / batch;
                    for (local_r, dst_row) in dst_slice.chunks_exact_mut(batch).enumerate() {
                        let src_off = (first_row + local_r) * row_stride;
                        dst_row.copy_from_slice(&transposed[src_off..src_off + batch]);
                    }
                });
            } else {
                for (r, dst_row) in out.chunks_exact_mut(batch).enumerate() {
                    let src_off = r * row_stride;
                    dst_row.copy_from_slice(&transposed[src_off..src_off + batch]);
                }
            }
        }
        return;
    }

    prepared.ensure_quads(raw_input, workers);
    let num_quads = prepared.num_quads;
    let level = simd_level();
    if num_quads > 0 && output > 0 {
        let row_stride = num_quads * 4;
        let row_align = effective_matmul_row_align(4, output, workers);
        if row_stride == batch {
            row_workers::run_aligned(out, workers, row_align * batch, &|elem_off, slice| {
                let start_row = elem_off / batch;
                dispatch!(
                    level,
                    simd => batch_rows_simd(simd, weights, start_row, &prepared.quads, num_quads, slice)
                );
            });
            return;
        }
        let needed = output * row_stride;
        if transposed_scratch.len() < needed {
            transposed_scratch.resize(needed, 0.0);
        }
        let transposed = &mut transposed_scratch[..needed];
        row_workers::run_aligned(
            transposed,
            workers,
            row_align * row_stride,
            &|elem_off, slice| {
                let start_row = elem_off / row_stride;
                dispatch!(
                    level,
                    simd => batch_rows_simd(simd, weights, start_row, &prepared.quads, num_quads, slice)
                );
            },
        );
        if workers > 1 && out.len() >= 8_192 {
            row_workers::run_aligned(out, workers, batch, &|elem_off, dst_slice| {
                let first_row = elem_off / batch;
                for (local_r, dst_row) in dst_slice.chunks_exact_mut(batch).enumerate() {
                    let src_off = (first_row + local_r) * row_stride;
                    dst_row.copy_from_slice(&transposed[src_off..src_off + batch]);
                }
            });
        } else {
            for (r, dst_row) in out.chunks_exact_mut(batch).enumerate() {
                let src_off = r * row_stride;
                dst_row.copy_from_slice(&transposed[src_off..src_off + batch]);
            }
        }
    }
}

/// Compute batched sibling projections sharing `prepared` / `raw_input` (`query + key + value`
/// or `gate + up`) with optional biases in one activation pass, one compute pass, and one
/// unified scatter+finite pass, returning `false` if any output element is non-finite.
pub(super) fn multiply_batch_group_biased_into(
    targets: &mut [(WeightMatrix<'_>, Option<&[f32]>, &mut [f32])],
    prepared: &mut PreparedBatch,
    raw_input: &[f32],
    workers: usize,
    transposed_scratch: &mut Vec<f32>,
) -> bool {
    if targets.is_empty() {
        return true;
    }
    if targets.len() == 1 {
        let (weights, bias, out) = &mut targets[0];
        return multiply_batch_prepared_biased_into(
            *weights,
            prepared,
            raw_input,
            *bias,
            workers,
            transposed_scratch,
            out,
        );
    }
    let batch = prepared.batch;
    if batch == 0 {
        return true;
    }
    let level = simd_level();
    if batch == 1 {
        let mut single_targets: [(WeightMatrix<'_>, &mut [f32]); 4] = [
            (targets[0].0, &mut []),
            (targets[0].0, &mut []),
            (targets[0].0, &mut []),
            (targets[0].0, &mut []),
        ];
        let count = targets.len();
        let mut biases: [Option<&[f32]>; 4] = [None; 4];
        for (idx, (w, bias, out)) in targets.iter_mut().enumerate() {
            single_targets[idx] = (*w, *out);
            biases[idx] = *bias;
        }
        multiply_single_group_into(
            &mut single_targets[..count],
            raw_input,
            workers,
            transposed_scratch,
        );
        let mut all_finite = true;
        for (idx, (_, out)) in single_targets[..count].iter_mut().enumerate() {
            if !dispatch!(level, simd => add_bias_and_check_finite_simd(simd, out, biases[idx])) {
                all_finite = false;
            }
        }
        return all_finite;
    }

    let count = targets.len();
    let matrices = [
        targets[0].0,
        targets[1].0,
        targets.get(2).map_or(targets[0].0, |t| t.0),
        targets.get(3).map_or(targets[0].0, |t| t.0),
    ];
    let outputs = [
        targets[0].0.output,
        targets[1].0.output,
        targets.get(2).map_or(0, |t| t.0.output),
        targets.get(3).map_or(0, |t| t.0.output),
    ];
    let biases = [
        targets[0].1,
        targets[1].1,
        targets.get(2).and_then(|t| t.1),
        targets.get(3).and_then(|t| t.1),
    ];

    #[cfg(all(windows, feature = "rust-service"))]
    {
        let all_quant = targets
            .iter()
            .all(|(w, _, _)| !matches!(w.data, WeightSlice::Float(_)));
        if all_quant {
            let caps = quantize_batch_activations_into(
                prepared,
                matrices[..count].iter().copied(),
                raw_input,
                batch,
                prepared.input,
                workers,
            );
            let base_align = matrices[..count]
                .iter()
                .map(|w| quant_row_align(w.data))
                .max()
                .unwrap_or(4);
            let total_out: usize = outputs[..count].iter().sum();
            let row_align = effective_matmul_row_align(base_align, total_out, workers);
            let (target_workers, plans) =
                plan_group_band_buckets(&outputs[..count], row_align, workers);
            if target_workers == 0 {
                return true;
            }
            struct GroupBandTask<'a> {
                weights: WeightMatrix<'a>,
                bias: Option<&'a [f32]>,
                band: RowMajorBand<'a>,
            }
            struct WorkerBucket<'a> {
                tasks: Vec<GroupBandTask<'a>>,
            }
            let mut worker_buckets: Vec<WorkerBucket<'_>> = (0..target_workers)
                .map(|_| WorkerBucket {
                    tasks: Vec::with_capacity(2),
                })
                .collect();
            for ((idx, (_, bias_opt, out)), plan) in targets.iter_mut().enumerate().zip(&plans) {
                let w = matrices[idx];
                if w.output == 0 {
                    continue;
                }
                let Some(bands) =
                    quant_kernels::split_row_major_bands(*out, batch, w.output, &plan.cols)
                else {
                    return false;
                };
                for (band, &bucket_idx) in bands.into_iter().zip(&plan.workers) {
                    worker_buckets[bucket_idx].tasks.push(GroupBandTask {
                        weights: w,
                        bias: *bias_opt,
                        band,
                    });
                }
            }
            let all_finite = std::sync::atomic::AtomicBool::new(true);
            let bucket_count = worker_buckets.len();
            row_workers::run_slice_aligned(&mut worker_buckets, bucket_count, 1, &|_, buckets| {
                for bucket in buckets {
                    for task in &mut bucket.tasks {
                        if !run_band_quant_arm64(
                            caps,
                            task.weights,
                            batch,
                            task.bias,
                            &prepared.act_q8_0,
                            &prepared.act_q8_0_panels8,
                            prepared.q8_0_panel_count,
                            &prepared.act_q8_k,
                            &prepared.act_q8_k_panels8,
                            prepared.q8_k_panel_count,
                            &mut task.band,
                        ) {
                            all_finite.store(false, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            });
            return all_finite.load(std::sync::atomic::Ordering::Relaxed);
        }
    }

    let all_float = targets
        .iter()
        .all(|(w, _, _)| matches!(w.data, WeightSlice::Float(_)));
    if all_float {
        prepared.ensure_quads(raw_input, workers);
        let num_quads = prepared.num_quads;
        if num_quads == 0 {
            return true;
        }
        let row_stride = num_quads * 4;
        let total_out: usize = outputs[..count].iter().sum();
        let row_align = effective_matmul_row_align(4, total_out, workers);
        let mut offsets = [0_usize; 4];
        let mut padded_rows = 0_usize;
        for (idx, w) in matrices[..count].iter().enumerate() {
            offsets[idx] = padded_rows;
            padded_rows += w.output.next_multiple_of(row_align);
        }
        let needed = padded_rows * row_stride;
        if transposed_scratch.len() < needed {
            transposed_scratch.resize(needed, 0.0);
        }
        let transposed = &mut transposed_scratch[..needed];
        row_workers::run_aligned(
            transposed,
            workers,
            row_align * row_stride,
            &|elem_off, slice| {
                let start_row_global = elem_off / row_stride;
                let end_row_global = start_row_global + slice.len() / row_stride;
                for (idx, w) in matrices[..count].iter().enumerate() {
                    let t_start = offsets[idx];
                    let t_end = t_start + w.output;
                    let lo = start_row_global.max(t_start);
                    let hi = end_row_global.min(t_end);
                    if lo >= hi {
                        continue;
                    }
                    let slice_lo = (lo - start_row_global) * row_stride;
                    let slice_hi = (hi - start_row_global) * row_stride;
                    dispatch!(
                        level,
                        simd => batch_rows_simd(
                            simd,
                            *w,
                            lo - t_start,
                            &prepared.quads,
                            num_quads,
                            &mut slice[slice_lo..slice_hi],
                        )
                    );
                }
            },
        );
        let mut outs: [&mut [f32]; 4] = [&mut [], &mut [], &mut [], &mut []];
        for (idx, (_, _, out)) in targets.iter_mut().enumerate() {
            outs[idx] = *out;
        }
        return scatter_group_to_batch(
            transposed,
            &offsets[..count],
            row_stride,
            &outputs[..count],
            &biases[..count],
            batch,
            workers,
            &mut outs[..count],
        );
    }

    let mut all_finite = true;
    for (weights, bias, out) in targets.iter_mut() {
        if !multiply_batch_prepared_biased_into(
            *weights,
            prepared,
            raw_input,
            *bias,
            workers,
            transposed_scratch,
            out,
        ) {
            all_finite = false;
        }
    }
    all_finite
}

#[cfg(test)]
/// Compute batched sibling projections sharing `prepared` / `raw_input`.
pub(super) fn multiply_batch_group_into(
    targets: &mut [(WeightMatrix<'_>, &mut [f32])],
    prepared: &mut PreparedBatch,
    raw_input: &[f32],
    workers: usize,
    transposed_scratch: &mut Vec<f32>,
) {
    let count = targets.len();
    let mut biased: [(WeightMatrix<'_>, Option<&[f32]>, &mut [f32]); 4] = [
        (targets[0].0, None, &mut []),
        (targets[0].0, None, &mut []),
        (targets[0].0, None, &mut []),
        (targets[0].0, None, &mut []),
    ];
    for (idx, (w, out)) in targets.iter_mut().enumerate() {
        biased[idx] = (*w, None, *out);
    }
    let _ = multiply_batch_group_biased_into(
        &mut biased[..count],
        prepared,
        raw_input,
        workers,
        transposed_scratch,
    );
}

#[cfg(test)]
/// Compute scaled dot products between `query` and 4 key slices in exact left-to-right order.
pub(super) fn dot_4keys_seq(query: &[f32], keys: [&[f32]; 4], divisor: f32) -> [f32; 4] {
    let level = simd_level();
    dispatch!(level, simd => dot_4keys_seq_simd(simd, query, keys, divisor))
}

#[inline(always)]
fn dot_4keys_seq_simd<S: Simd>(
    simd: S,
    query: &[f32],
    keys: [&[f32]; 4],
    divisor: f32,
) -> [f32; 4] {
    let mut acc = f32x4::splat(simd, 0.0_f32);
    let len = query.len();
    let chunks = len / 4;
    for chunk_idx in 0..chunks {
        let base = chunk_idx * 4;
        let k0 = f32x4::from_slice(simd, &keys[0][base..base + 4]);
        let k1 = f32x4::from_slice(simd, &keys[1][base..base + 4]);
        let k2 = f32x4::from_slice(simd, &keys[2][base..base + 4]);
        let k3 = f32x4::from_slice(simd, &keys[3][base..base + 4]);
        let cols = transpose_4x4(simd, [k0, k1, k2, k3]);
        for k in 0..4 {
            acc += f32x4::splat(simd, query[base + k]) * cols[k];
        }
    }
    for d in (chunks * 4)..len {
        let kv = f32x4::from_slice(simd, &[keys[0][d], keys[1][d], keys[2][d], keys[3][d]]);
        acc += f32x4::splat(simd, query[d]) * kv;
    }
    (acc / f32x4::splat(simd, divisor)).into()
}

#[cfg(test)]
/// Accumulate `out[d] += w * v[d]` in exact left-to-right non-FMA order for 4 value rows.
pub(super) fn weighted_value_accum_4(out: &mut [f32], values: [&[f32]; 4], weights: [f32; 4]) {
    let level = simd_level();
    dispatch!(level, simd => weighted_value_accum_4_simd(simd, out, values, weights));
}

#[inline(always)]
fn weighted_value_accum_4_simd<S: Simd>(
    simd: S,
    out: &mut [f32],
    values: [&[f32]; 4],
    weights: [f32; 4],
) {
    let w0 = f32x4::splat(simd, weights[0]);
    let w1 = f32x4::splat(simd, weights[1]);
    let w2 = f32x4::splat(simd, weights[2]);
    let w3 = f32x4::splat(simd, weights[3]);
    let chunks = out.len() / 4;
    for chunk_idx in 0..chunks {
        let base = chunk_idx * 4;
        let dst = &mut out[base..base + 4];
        let mut ov = f32x4::from_slice(simd, dst);
        ov += w0 * f32x4::from_slice(simd, &values[0][base..base + 4]);
        ov += w1 * f32x4::from_slice(simd, &values[1][base..base + 4]);
        ov += w2 * f32x4::from_slice(simd, &values[2][base..base + 4]);
        ov += w3 * f32x4::from_slice(simd, &values[3][base..base + 4]);
        ov.store_slice(dst);
    }
    for d in (chunks * 4)..out.len() {
        out[d] += weights[0] * values[0][d];
        out[d] += weights[1] * values[1][d];
        out[d] += weights[2] * values[2][d];
        out[d] += weights[3] * values[3][d];
    }
}

#[cfg(test)]
/// Accumulate `out[d] += weight * v[d]` in exact non-FMA order.
pub(super) fn weighted_value_accum(out: &mut [f32], value: &[f32], weight: f32) {
    let level = simd_level();
    dispatch!(level, simd => weighted_value_accum_simd(simd, out, value, weight));
}

#[inline(always)]
fn weighted_value_accum_simd<S: Simd>(simd: S, out: &mut [f32], value: &[f32], weight: f32) {
    let wv = f32x4::splat(simd, weight);
    let (out_chunks, out_tail) = out.as_chunks_mut::<4>();
    let (v_chunks, v_tail) = value.as_chunks::<4>();
    for (dst, src) in out_chunks.iter_mut().zip(v_chunks) {
        let ov = f32x4::from_slice(simd, dst);
        let vv = f32x4::from_slice(simd, src);
        (ov + wv * vv).store_slice(dst);
    }
    for (dst, src) in out_tail.iter_mut().zip(v_tail) {
        *dst += weight * *src;
    }
}

/// Convert a bounded dimension or position to `f32`.
#[allow(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "Admitted encoder/decoder dimensions and positions are bounded by 65,536 and convert exactly."
)]
pub(super) const fn scalar_f32(value: usize) -> f32 {
    value as f32
}

#[inline(always)]
fn ensure_finite_simd<S: Simd>(simd: S, values: &[f32]) -> bool {
    let inf = f32x4::splat(simd, f32::INFINITY);
    let (chunks, tail) = values.as_chunks::<4>();
    for chunk in chunks {
        if !f32x4::from_slice(simd, chunk).abs().simd_lt(inf).all_true() {
            return false;
        }
    }
    tail.iter().all(|value| value.is_finite())
}

/// Verify every slice element is finite, mapping failures with `invalid`.
pub(super) fn ensure_finite(
    values: &[f32],
    invalid: impl Fn() -> std::io::Error,
) -> std::io::Result<()> {
    let level = simd_level();
    if dispatch!(level, simd => ensure_finite_simd(simd, values)) {
        Ok(())
    } else {
        Err(invalid())
    }
}

#[inline(always)]
fn add_residual_slice_simd<S: Simd>(simd: S, dst: &mut [f32], add: &[f32]) -> bool {
    let inf = f32x4::splat(simd, f32::INFINITY);
    let mut all_finite = true;
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    let (add_chunks, add_tail) = add.as_chunks::<4>();
    for (d_chunk, a_chunk) in dst_chunks.iter_mut().zip(add_chunks) {
        let sum = f32x4::from_slice(simd, d_chunk) + f32x4::from_slice(simd, a_chunk);
        if !sum.abs().simd_lt(inf).all_true() {
            all_finite = false;
        }
        sum.store_slice(d_chunk);
    }
    for (out, &delta) in dst_tail.iter_mut().zip(add_tail) {
        *out += delta;
        if !out.is_finite() {
            all_finite = false;
        }
    }
    all_finite
}

/// Add `add` into `dst` element-wise across row workers and validate finiteness.
pub(super) fn add_residual_batch(
    dst: &mut [f32],
    add: &[f32],
    workers: usize,
    width: usize,
    invalid: impl Fn() -> std::io::Error + Sync,
) -> std::io::Result<()> {
    if add.len() < dst.len() {
        return Err(invalid());
    }
    let level = simd_level();
    row_workers::try_run_aligned(dst, workers, width, &|elem_off, slice| {
        let end = elem_off + slice.len();
        let ok = dispatch!(
            level,
            simd => add_residual_slice_simd(simd, slice, &add[elem_off..end])
        );
        if ok { Ok(()) } else { Err(invalid()) }
    })
}

trait KvSource: Copy {
    type Scratch;
    fn new_scratch() -> Self::Scratch;
    fn validate(
        head_dim: usize,
        q_len: usize,
        out_len: usize,
        invalid: &(impl Fn() -> std::io::Error + ?Sized),
    ) -> std::io::Result<()>;
    fn quad_rows<'a>(
        self,
        base_row: usize,
        row_width: usize,
        offset: usize,
        head_dim: usize,
        buf: &'a mut Self::Scratch,
    ) -> [&'a [f32]; 4]
    where
        Self: 'a;
    fn row<'a>(
        self,
        row: usize,
        row_width: usize,
        offset: usize,
        head_dim: usize,
        buf: &'a mut Self::Scratch,
    ) -> &'a [f32]
    where
        Self: 'a;
}

impl KvSource for &[f32] {
    type Scratch = ();

    fn new_scratch() -> Self::Scratch {}

    fn validate(
        _head_dim: usize,
        _q_len: usize,
        _out_len: usize,
        _invalid: &(impl Fn() -> std::io::Error + ?Sized),
    ) -> std::io::Result<()> {
        Ok(())
    }

    fn quad_rows<'a>(
        self,
        base_row: usize,
        row_width: usize,
        offset: usize,
        head_dim: usize,
        (): &'a mut Self::Scratch,
    ) -> [&'a [f32]; 4]
    where
        Self: 'a,
    {
        let row = |r: usize| {
            let start = (base_row + r) * row_width + offset;
            &self[start..start + head_dim]
        };
        [row(0), row(1), row(2), row(3)]
    }

    fn row<'a>(
        self,
        row: usize,
        row_width: usize,
        offset: usize,
        head_dim: usize,
        (): &'a mut Self::Scratch,
    ) -> &'a [f32]
    where
        Self: 'a,
    {
        let start = row * row_width + offset;
        &self[start..start + head_dim]
    }
}

impl KvSource for &[u16] {
    type Scratch = [[f32; 256]; 4];

    fn new_scratch() -> Self::Scratch {
        [[0.0_f32; 256]; 4]
    }

    fn validate(
        head_dim: usize,
        q_len: usize,
        out_len: usize,
        invalid: &(impl Fn() -> std::io::Error + ?Sized),
    ) -> std::io::Result<()> {
        if head_dim > 256 || q_len != head_dim || out_len != head_dim {
            return Err(invalid());
        }
        Ok(())
    }

    fn quad_rows<'a>(
        self,
        base_row: usize,
        row_width: usize,
        offset: usize,
        head_dim: usize,
        buf: &'a mut Self::Scratch,
    ) -> [&'a [f32]; 4]
    where
        Self: 'a,
    {
        for (row_off, dst) in buf.iter_mut().enumerate() {
            let start = (base_row + row_off) * row_width + offset;
            widen_f16_slice(&self[start..start + head_dim], &mut dst[..head_dim]);
        }
        let [b0, b1, b2, b3] = buf;
        [
            &b0[..head_dim],
            &b1[..head_dim],
            &b2[..head_dim],
            &b3[..head_dim],
        ]
    }

    fn row<'a>(
        self,
        row: usize,
        row_width: usize,
        offset: usize,
        head_dim: usize,
        buf: &'a mut Self::Scratch,
    ) -> &'a [f32]
    where
        Self: 'a,
    {
        let start = row * row_width + offset;
        widen_f16_slice(&self[start..start + head_dim], &mut buf[0][..head_dim]);
        &buf[0][..head_dim]
    }
}

#[inline(always)]
fn dot_row_simd<S: Simd>(simd: S, q_head: &[f32], k: &[f32], divisor: f32) -> f32 {
    let mut dot = 0.0_f32;
    let (q_chunks, q_tail) = q_head.as_chunks::<4>();
    let (k_chunks, k_tail) = k.as_chunks::<4>();
    for (qc, kc) in q_chunks.iter().zip(k_chunks) {
        let prod: [f32; 4] = (f32x4::from_slice(simd, qc) * f32x4::from_slice(simd, kc)).into();
        dot += prod[0];
        dot += prod[1];
        dot += prod[2];
        dot += prod[3];
    }
    for (q_elem, k_elem) in q_tail.iter().zip(k_tail) {
        dot += *q_elem * *k_elem;
    }
    dot / divisor
}

#[inline(always)]
fn max_finite_simd<S: Simd>(simd: S, scores: &[f32]) -> f32 {
    let (chunks, tail) = scores.as_chunks::<4>();
    let mut max_v = f32x4::splat(simd, f32::NEG_INFINITY);
    for chunk in chunks {
        max_v = max_v.max_precise(f32x4::from_slice(simd, chunk));
    }
    let lanes: [f32; 4] = max_v.into();
    let mut max_val = lanes[0].max(lanes[1]).max(lanes[2].max(lanes[3]));
    for &s in tail {
        max_val = max_val.max(s);
    }
    max_val
}

#[inline(always)]
fn exp_f32x4<S: Simd>(simd: S, x: f32x4<S>) -> f32x4<S> {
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

#[inline(always)]
fn swiglu_slice_simd<S: Simd>(simd: S, gate: &mut [f32], up: &[f32]) -> bool {
    let zero = f32x4::splat(simd, 0.0_f32);
    let one = f32x4::splat(simd, 1.0_f32);
    let inf_v = f32x4::splat(simd, f32::INFINITY);
    let mut all_finite = true;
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
        let res = silu * uv;
        if !res.abs().simd_lt(inf_v).all_true() {
            all_finite = false;
        }
        res.store_slice(gc);
    }
    for (g, &u) in g_tail.iter_mut().zip(u_tail) {
        let silu = *g / (1.0_f32 + (-*g).exp());
        let res = silu * u;
        if !res.is_finite() {
            all_finite = false;
        }
        *g = res;
    }
    all_finite
}

/// Apply in-place SwiGLU `(gate * sigmoid(gate)) * up` across `gate[..n]`,
/// returning `false` if any element becomes non-finite.
pub(super) fn swiglu_in_place(gate: &mut [f32], up: &[f32]) -> bool {
    let level = simd_level();
    dispatch!(level, simd => swiglu_slice_simd(simd, gate, up))
}

#[inline(always)]
fn softmax_scores_simd<S: Simd>(
    simd: S,
    scores: &mut [f32],
    max: f32,
    invalid: &(impl Fn() -> std::io::Error + ?Sized),
) -> std::io::Result<()> {
    let max_v = f32x4::splat(simd, max);
    let mut sum_v = f32x4::splat(simd, 0.0_f32);
    let (chunks, tail) = scores.as_chunks_mut::<4>();
    for chunk in chunks {
        let sv = f32x4::from_slice(simd, chunk);
        let ev = exp_f32x4(simd, sv - max_v);
        ev.store_slice(chunk);
        sum_v += ev;
    }
    let lanes: [f32; 4] = sum_v.into();
    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for score in tail {
        *score = (*score - max).exp();
        sum += *score;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err(invalid());
    }
    let inv_sum = 1.0_f32 / sum;
    let inv_v = f32x4::splat(simd, inv_sum);
    let (chunks, tail) = scores.as_chunks_mut::<4>();
    for chunk in chunks {
        (f32x4::from_slice(simd, chunk) * inv_v).store_slice(chunk);
    }
    for score in tail {
        *score *= inv_sum;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn softmax_scores_test_ref(
    scores: &mut [f32],
    invalid: impl Fn() -> std::io::Error,
) -> std::io::Result<()> {
    let level = simd_level();
    dispatch!(level, simd => {
        let max = max_finite_simd(simd, scores);
        softmax_scores_simd(simd, scores, max, &invalid)
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared single-head attention kernel reuses caller score/output storage without allocating."
)]
#[inline(always)]
fn attend_head_impl_simd<S: Simd, T: KvSource>(
    simd: S,
    q_head: &[f32],
    keys: T,
    values: T,
    history_rows: usize,
    row_width: usize,
    offset: usize,
    head_dim: usize,
    divisor: f32,
    current_kv: Option<(&[f32], &[f32])>,
    scores: &mut [f32],
    out_head: &mut [f32],
    invalid: &(impl Fn() -> std::io::Error + ?Sized),
) -> std::io::Result<()> {
    T::validate(head_dim, q_head.len(), out_head.len(), invalid)?;
    let mut buf = T::new_scratch();
    let full_quads = history_rows / 4;
    for quad in 0..full_quads {
        let r = quad * 4;
        let k_refs = keys.quad_rows(r, row_width, offset, head_dim, &mut buf);
        scores[r..r + 4].copy_from_slice(&dot_4keys_seq_simd(simd, q_head, k_refs, divisor));
    }
    for (row, score) in scores
        .iter_mut()
        .enumerate()
        .take(history_rows)
        .skip(full_quads * 4)
    {
        let k = keys.row(row, row_width, offset, head_dim, &mut buf);
        *score = dot_row_simd(simd, q_head, k, divisor);
    }
    if let Some((k, _)) = current_kv {
        scores[history_rows] = dot_row_simd(simd, q_head, k, divisor);
    }
    if !ensure_finite_simd(simd, scores) {
        return Err(invalid());
    }
    let max = max_finite_simd(simd, scores);
    softmax_scores_simd(simd, scores, max, invalid)?;
    out_head.fill(0.0);
    for quad in 0..full_quads {
        let r = quad * 4;
        let weights = [scores[r], scores[r + 1], scores[r + 2], scores[r + 3]];
        let v_refs = values.quad_rows(r, row_width, offset, head_dim, &mut buf);
        weighted_value_accum_4_simd(simd, out_head, v_refs, weights);
    }
    for (row, &weight) in scores
        .iter()
        .enumerate()
        .take(history_rows)
        .skip(full_quads * 4)
    {
        let v = values.row(row, row_width, offset, head_dim, &mut buf);
        weighted_value_accum_simd(simd, out_head, v, weight);
    }
    if let Some((_, v)) = current_kv {
        weighted_value_accum_simd(simd, out_head, v, scores[history_rows]);
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared single-head attention kernel reuses caller score/output storage without allocating."
)]
fn attend_head_impl<T: KvSource>(
    q_head: &[f32],
    keys: T,
    values: T,
    history_rows: usize,
    row_width: usize,
    offset: usize,
    head_dim: usize,
    divisor: f32,
    current_kv: Option<(&[f32], &[f32])>,
    scores: &mut [f32],
    out_head: &mut [f32],
    invalid: &(impl Fn() -> std::io::Error + ?Sized),
) -> std::io::Result<()> {
    let level = simd_level();
    dispatch!(
        level,
        simd => attend_head_impl_simd(
            simd,
            q_head,
            keys,
            values,
            history_rows,
            row_width,
            offset,
            head_dim,
            divisor,
            current_kv,
            scores,
            out_head,
            invalid,
        )
    )
}

#[cfg(test)]
/// Evaluate one attention head over cached/history rows plus an optional current key/value pair.
///
/// Preserves exact left-to-right quad dot/accumulation order and scalar tail summation.
#[expect(
    clippy::too_many_arguments,
    reason = "Shared single-head attention kernel reuses caller score/output storage without allocating."
)]
pub(super) fn attend_head(
    q_head: &[f32],
    keys: &[f32],
    values: &[f32],
    history_rows: usize,
    row_width: usize,
    offset: usize,
    head_dim: usize,
    divisor: f32,
    current_kv: Option<(&[f32], &[f32])>,
    scores: &mut [f32],
    out_head: &mut [f32],
    invalid: impl Fn() -> std::io::Error,
) -> std::io::Result<()> {
    attend_head_impl(
        q_head,
        keys,
        values,
        history_rows,
        row_width,
        offset,
        head_dim,
        divisor,
        current_kv,
        scores,
        out_head,
        &invalid,
    )
}

/// Narrows finite `f32` to IEEE binary16 bits using round-ties-to-even, returning `None`
/// when `value` is nonfinite or rounds to infinity (`|value| >= 65520`).
#[cfg(test)]
#[inline]
pub(super) fn checked_float_to_half(value: f32) -> Option<u16> {
    bonsai_ternary::checked_float_to_half(value)
}

/// Narrow finite `f32` values into IEEE binary16 words (`FCVTN` SIMD on ARM64 Windows),
/// returning `false` on non-finite input, length mismatch, or overflow past finite `f16` range.
pub(super) fn narrow_f32_to_f16_slice(src: &[f32], dst: &mut [u16]) -> bool {
    bonsai_neon_dot::narrow_f32_slice_checked(src, dst)
}

/// Widen IEEE binary16 words into `f32` values (`FCVTL` SIMD on ARM64 Windows).
pub(super) fn widen_f16_slice(src: &[u16], dst: &mut [f32]) {
    bonsai_neon_dot::widen_f16_slice(src, dst);
}

#[cfg(test)]
/// Evaluate one attention head over packed `u16` (`F16`) cached KV storage without
/// retaining a shadow `f32` cache, producing identical bits to `attend_head`.
#[expect(
    clippy::too_many_arguments,
    reason = "Shared single-head attention kernel reuses caller score/output storage without allocations."
)]
pub(super) fn attend_head_f16(
    q_head: &[f32],
    keys: &[u16],
    values: &[u16],
    history_rows: usize,
    row_width: usize,
    offset: usize,
    head_dim: usize,
    divisor: f32,
    current_kv: Option<(&[f32], &[f32])>,
    scores: &mut [f32],
    out_head: &mut [f32],
    invalid: impl Fn() -> std::io::Error,
) -> std::io::Result<()> {
    attend_head_impl(
        q_head,
        keys,
        values,
        history_rows,
        row_width,
        offset,
        head_dim,
        divisor,
        current_kv,
        scores,
        out_head,
        &invalid,
    )
}

#[inline(always)]
fn dot_4keys_tile_simd<S: Simd, const N: usize>(
    simd: S,
    q_tile: [&[f32]; N],
    keys: [&[f32]; 4],
    head_dim: usize,
    divisor: f32,
) -> [[f32; 4]; N] {
    let mut acc = [f32x4::splat(simd, 0.0_f32); N];
    let chunks = head_dim / 4;
    for chunk_idx in 0..chunks {
        let base = chunk_idx * 4;
        let k0 = f32x4::from_slice(simd, &keys[0][base..base + 4]);
        let k1 = f32x4::from_slice(simd, &keys[1][base..base + 4]);
        let k2 = f32x4::from_slice(simd, &keys[2][base..base + 4]);
        let k3 = f32x4::from_slice(simd, &keys[3][base..base + 4]);
        let cols = transpose_4x4(simd, [k0, k1, k2, k3]);
        for k in 0..4 {
            let col = cols[k];
            for g in 0..N {
                acc[g] += f32x4::splat(simd, q_tile[g][base + k]) * col;
            }
        }
    }
    for d in (chunks * 4)..head_dim {
        let kv = f32x4::from_slice(simd, &[keys[0][d], keys[1][d], keys[2][d], keys[3][d]]);
        for g in 0..N {
            acc[g] += f32x4::splat(simd, q_tile[g][d]) * kv;
        }
    }
    let div_v = f32x4::splat(simd, divisor);
    let mut out = [[0.0_f32; 4]; N];
    for g in 0..N {
        out[g] = (acc[g] / div_v).into();
    }
    out
}

#[inline(always)]
fn weighted_value_accum_4_tile_simd<S: Simd, const N: usize>(
    simd: S,
    out_tile: [&mut [f32]; N],
    values: [&[f32]; 4],
    weights: [[f32; 4]; N],
    head_dim: usize,
) {
    let w0: [f32x4<S>; N] = std::array::from_fn(|g| f32x4::splat(simd, weights[g][0]));
    let w1: [f32x4<S>; N] = std::array::from_fn(|g| f32x4::splat(simd, weights[g][1]));
    let w2: [f32x4<S>; N] = std::array::from_fn(|g| f32x4::splat(simd, weights[g][2]));
    let w3: [f32x4<S>; N] = std::array::from_fn(|g| f32x4::splat(simd, weights[g][3]));
    let chunks = head_dim / 4;
    for chunk_idx in 0..chunks {
        let base = chunk_idx * 4;
        let v0 = f32x4::from_slice(simd, &values[0][base..base + 4]);
        let v1 = f32x4::from_slice(simd, &values[1][base..base + 4]);
        let v2 = f32x4::from_slice(simd, &values[2][base..base + 4]);
        let v3 = f32x4::from_slice(simd, &values[3][base..base + 4]);
        for g in 0..N {
            let dst = &mut out_tile[g][base..base + 4];
            let mut ov = f32x4::from_slice(simd, dst);
            ov += w0[g] * v0;
            ov += w1[g] * v1;
            ov += w2[g] * v2;
            ov += w3[g] * v3;
            ov.store_slice(dst);
        }
    }
    for d in (chunks * 4)..head_dim {
        for g in 0..N {
            out_tile[g][d] += weights[g][0] * values[0][d];
            out_tile[g][d] += weights[g][1] * values[1][d];
            out_tile[g][d] += weights[g][2] * values[2][d];
            out_tile[g][d] += weights[g][3] * values[3][d];
        }
    }
}

#[inline]
fn dot_row_fma_scalar(q: &[f32], k: &[f32], divisor: f32) -> f32 {
    let mut acc = 0.0_f32;
    for (&qv, &kv) in q.iter().zip(k) {
        acc = qv.mul_add(kv, acc);
    }
    acc / divisor
}

#[inline]
fn axpy_row_fma_scalar(out: &mut [f32], v: &[f32], weight: f32) {
    for (dst, &vv) in out.iter_mut().zip(v) {
        *dst = weight.mul_add(vv, *dst);
    }
}

#[inline]
fn dot_pair_f32_fma_scalar(q0: &[f32], q1: &[f32], k: &[f32]) -> (f32, f32) {
    let mut d0 = 0.0_f32;
    let mut d1 = 0.0_f32;
    for ((&kv, &a), &b) in k.iter().zip(q0).zip(q1) {
        d0 = a.mul_add(kv, d0);
        d1 = b.mul_add(kv, d1);
    }
    (d0, d1)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Tiles up to 4 encoder query rows per head over shared bidirectional K/V windows."
)]
#[inline(always)]
fn attend_q_tile_head_simd<S: Simd, const N: usize>(
    simd: S,
    q_tile: [&[f32]; N],
    keys: &[f32],
    values: &[f32],
    win_len: usize,
    kv_stride: usize,
    kv_head_base: usize,
    head_dim: usize,
    divisor: f32,
    scores: &mut [f32],
    mut out_tile: [&mut [f32]; N],
    invalid: &(impl Fn() -> std::io::Error + ?Sized),
) -> std::io::Result<()> {
    let full_quads = win_len / 4;
    for quad in 0..full_quads {
        let r = quad * 4;
        let k_refs = [
            &keys[kv_head_base + r * kv_stride..kv_head_base + r * kv_stride + head_dim],
            &keys
                [kv_head_base + (r + 1) * kv_stride..kv_head_base + (r + 1) * kv_stride + head_dim],
            &keys
                [kv_head_base + (r + 2) * kv_stride..kv_head_base + (r + 2) * kv_stride + head_dim],
            &keys
                [kv_head_base + (r + 3) * kv_stride..kv_head_base + (r + 3) * kv_stride + head_dim],
        ];
        if N == 4 {
            let q4 = [q_tile[0], q_tile[1], q_tile[2], q_tile[3]];
            let res = quant_kernels::dot_4x4_f32_fma(q4, k_refs, divisor);
            for g in 0..4 {
                scores[g * win_len + r..g * win_len + r + 4].copy_from_slice(&res[g]);
            }
        } else {
            for g in 0..N {
                for (ki, k_ref) in k_refs.iter().enumerate() {
                    scores[g * win_len + r + ki] = dot_row_fma_scalar(q_tile[g], k_ref, divisor);
                }
            }
        }
    }
    for r in (full_quads * 4)..win_len {
        let k = &keys[kv_head_base + r * kv_stride..kv_head_base + r * kv_stride + head_dim];
        for g in 0..N {
            scores[g * win_len + r] = dot_row_fma_scalar(q_tile[g], k, divisor);
        }
    }
    if !ensure_finite_simd(simd, &scores[..N * win_len]) {
        return Err(invalid());
    }
    for g in 0..N {
        let head_scores = &mut scores[g * win_len..(g + 1) * win_len];
        let max = max_finite_simd(simd, head_scores);
        softmax_scores_simd(simd, head_scores, max, invalid)?;
    }
    for out in &mut out_tile {
        out.fill(0.0);
    }
    if let [o0, o1, o2, o3] = out_tile.as_mut_slice() {
        let (s0, rest) = scores[..4 * win_len].split_at(win_len);
        let (s1, rest) = rest.split_at(win_len);
        let (s2, s3) = rest.split_at(win_len);
        quant_kernels::axpy_4x_rows_f32_fma(
            &mut [o0, o1, o2, o3],
            &values[kv_head_base..],
            kv_stride,
            [s0, s1, s2, s3],
        );
    } else {
        for r in 0..win_len {
            let v = &values[kv_head_base + r * kv_stride..kv_head_base + r * kv_stride + head_dim];
            for g in 0..N {
                axpy_row_fma_scalar(out_tile[g], v, scores[g * win_len + r]);
            }
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates all encoder attention heads for a tile of 1..=4 query rows under one SIMD dispatch."
)]
fn attend_q_rows_bidirectional_inner_f32(
    q_rows: &[f32],
    keys: &[f32],
    values: &[f32],
    win_len: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    divisor: f32,
    head_major_kv: bool,
    scores: &mut [f32],
    out_rows: &mut [f32],
    invalid: &(impl Fn() -> std::io::Error + ?Sized),
) -> std::io::Result<()> {
    let tile_rows = q_rows.len() / hidden;
    if !(1..=4).contains(&tile_rows)
        || head_dim == 0
        || win_len == 0
        || q_rows.len() != tile_rows * hidden
        || out_rows.len() != tile_rows * hidden
        || scores.len() < tile_rows * win_len
    {
        return Err(invalid());
    }
    let kv_stride = if head_major_kv { head_dim } else { hidden };
    let level = simd_level();
    dispatch!(level, simd => {
        for head in 0..heads {
            let offset = head * head_dim;
            let kv_head_base = if head_major_kv {
                head * win_len * head_dim
            } else {
                offset
            };
            match tile_rows {
                4 => {
                    let q_tile = [
                        &q_rows[offset..offset + head_dim],
                        &q_rows[hidden + offset..hidden + offset + head_dim],
                        &q_rows[2 * hidden + offset..2 * hidden + offset + head_dim],
                        &q_rows[3 * hidden + offset..3 * hidden + offset + head_dim],
                    ];
                    let (r0, rest) = out_rows.split_at_mut(hidden);
                    let (r1, rest) = rest.split_at_mut(hidden);
                    let (r2, r3) = rest.split_at_mut(hidden);
                    attend_q_tile_head_simd(
                        simd,
                        q_tile,
                        keys,
                        values,
                        win_len,
                        kv_stride,
                        kv_head_base,
                        head_dim,
                        divisor,
                        scores,
                        [
                            &mut r0[offset..offset + head_dim],
                            &mut r1[offset..offset + head_dim],
                            &mut r2[offset..offset + head_dim],
                            &mut r3[offset..offset + head_dim],
                        ],
                        invalid,
                    )?;
                }
                3 => {
                    let q_tile = [
                        &q_rows[offset..offset + head_dim],
                        &q_rows[hidden + offset..hidden + offset + head_dim],
                        &q_rows[2 * hidden + offset..2 * hidden + offset + head_dim],
                    ];
                    let (r0, rest) = out_rows.split_at_mut(hidden);
                    let (r1, r2) = rest.split_at_mut(hidden);
                    attend_q_tile_head_simd(
                        simd,
                        q_tile,
                        keys,
                        values,
                        win_len,
                        kv_stride,
                        kv_head_base,
                        head_dim,
                        divisor,
                        scores,
                        [
                            &mut r0[offset..offset + head_dim],
                            &mut r1[offset..offset + head_dim],
                            &mut r2[offset..offset + head_dim],
                        ],
                        invalid,
                    )?;
                }
                2 => {
                    let q_tile = [
                        &q_rows[offset..offset + head_dim],
                        &q_rows[hidden + offset..hidden + offset + head_dim],
                    ];
                    let (r0, r1) = out_rows.split_at_mut(hidden);
                    attend_q_tile_head_simd(
                        simd,
                        q_tile,
                        keys,
                        values,
                        win_len,
                        kv_stride,
                        kv_head_base,
                        head_dim,
                        divisor,
                        scores,
                        [
                            &mut r0[offset..offset + head_dim],
                            &mut r1[offset..offset + head_dim],
                        ],
                        invalid,
                    )?;
                }
                _ => {
                    attend_q_tile_head_simd(
                        simd,
                        [&q_rows[offset..offset + head_dim]],
                        keys,
                        values,
                        win_len,
                        kv_stride,
                        kv_head_base,
                        head_dim,
                        divisor,
                        scores,
                        [&mut out_rows[offset..offset + head_dim]],
                        invalid,
                    )?;
                }
            }
        }
        Ok(())
    })
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates all encoder attention heads for a tile of 1..=4 query rows under one SIMD dispatch."
)]
pub(super) fn attend_q_rows_bidirectional_f32(
    q_rows: &[f32],
    keys: &[f32],
    values: &[f32],
    win_len: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    divisor: f32,
    scores: &mut [f32],
    out_rows: &mut [f32],
    invalid: impl Fn() -> std::io::Error,
) -> std::io::Result<()> {
    attend_q_rows_bidirectional_inner_f32(
        q_rows, keys, values, win_len, hidden, heads, head_dim, divisor, false, scores, out_rows,
        &invalid,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Evaluates all encoder attention heads for a tile of 1..=4 query rows against head-major K/V windows."
)]
pub(super) fn attend_q_rows_bidirectional_head_major_f32(
    q_rows: &[f32],
    keys_hm: &[f32],
    values_hm: &[f32],
    win_len: usize,
    hidden: usize,
    heads: usize,
    head_dim: usize,
    divisor: f32,
    scores: &mut [f32],
    out_rows: &mut [f32],
    invalid: impl Fn() -> std::io::Error,
) -> std::io::Result<()> {
    attend_q_rows_bidirectional_inner_f32(
        q_rows, keys_hm, values_hm, win_len, hidden, heads, head_dim, divisor, true, scores,
        out_rows, &invalid,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Applies one shared K quad across all query heads in a GQA group in exact scalar order."
)]
fn dot_4keys_group_simd<S: Simd>(
    simd: S,
    q_group: &[f32],
    k_refs: [&[f32]; 4],
    head_dim: usize,
    gqa_group: usize,
    total_rows: usize,
    row_base: usize,
    divisor: f32,
    scores: &mut [f32],
) {
    let mut g_base = 0;
    while g_base < gqa_group {
        let rem = gqa_group - g_base;
        let q_at = |local_g: usize| -> &[f32] {
            let start = (g_base + local_g) * head_dim;
            &q_group[start..start + head_dim]
        };
        let mut store = |local_g: usize, vals: [f32; 4]| {
            let start = (g_base + local_g) * total_rows + row_base;
            scores[start..start + 4].copy_from_slice(&vals);
        };
        if rem >= 4 {
            let res = dot_4keys_tile_simd(
                simd,
                [q_at(0), q_at(1), q_at(2), q_at(3)],
                k_refs,
                head_dim,
                divisor,
            );
            for (local_g, vals) in res.into_iter().enumerate() {
                store(local_g, vals);
            }
            g_base += 4;
        } else if rem == 3 {
            let res =
                dot_4keys_tile_simd(simd, [q_at(0), q_at(1), q_at(2)], k_refs, head_dim, divisor);
            for (local_g, vals) in res.into_iter().enumerate() {
                store(local_g, vals);
            }
            g_base += 3;
        } else if rem == 2 {
            let res = dot_4keys_tile_simd(simd, [q_at(0), q_at(1)], k_refs, head_dim, divisor);
            for (local_g, vals) in res.into_iter().enumerate() {
                store(local_g, vals);
            }
            g_base += 2;
        } else {
            let res = dot_4keys_tile_simd(simd, [q_at(0)], k_refs, head_dim, divisor);
            store(0, res[0]);
            g_base += 1;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Accumulates one shared V quad across all query heads in a GQA group in exact scalar order."
)]
fn weighted_value_accum_4_group_simd<S: Simd>(
    simd: S,
    out_group: &mut [f32],
    v_refs: [&[f32]; 4],
    scores: &[f32],
    head_dim: usize,
    gqa_group: usize,
    total_rows: usize,
    row_base: usize,
) {
    let mut g_base = 0;
    while g_base < gqa_group {
        let rem = gqa_group - g_base;
        let weights_at = |local_g: usize| -> [f32; 4] {
            let g = g_base + local_g;
            let s = &scores[g * total_rows + row_base..g * total_rows + row_base + 4];
            [s[0], s[1], s[2], s[3]]
        };
        let tile_out = &mut out_group[g_base * head_dim..];
        if rem >= 4 {
            let (o0, r1) = tile_out.split_at_mut(head_dim);
            let (o1, r2) = r1.split_at_mut(head_dim);
            let (o2, r3) = r2.split_at_mut(head_dim);
            let (o3, _) = r3.split_at_mut(head_dim);
            weighted_value_accum_4_tile_simd(
                simd,
                [o0, o1, o2, o3],
                v_refs,
                [weights_at(0), weights_at(1), weights_at(2), weights_at(3)],
                head_dim,
            );
            g_base += 4;
        } else if rem == 3 {
            let (o0, r1) = tile_out.split_at_mut(head_dim);
            let (o1, r2) = r1.split_at_mut(head_dim);
            let (o2, _) = r2.split_at_mut(head_dim);
            weighted_value_accum_4_tile_simd(
                simd,
                [o0, o1, o2],
                v_refs,
                [weights_at(0), weights_at(1), weights_at(2)],
                head_dim,
            );
            g_base += 3;
        } else if rem == 2 {
            let (o0, r1) = tile_out.split_at_mut(head_dim);
            let (o1, _) = r1.split_at_mut(head_dim);
            weighted_value_accum_4_tile_simd(
                simd,
                [o0, o1],
                v_refs,
                [weights_at(0), weights_at(1)],
                head_dim,
            );
            g_base += 2;
        } else {
            let (o0, _) = tile_out.split_at_mut(head_dim);
            weighted_value_accum_4_tile_simd(simd, [o0], v_refs, [weights_at(0)], head_dim);
            g_base += 1;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared GQA KV-group attention kernel reuses caller score/output storage without allocating."
)]
fn attend_kv_group_impl<T: KvSource>(
    q_group: &[f32],
    keys: T,
    values: T,
    history_rows: usize,
    row_width: usize,
    offset: usize,
    head_dim: usize,
    gqa_group: usize,
    divisor: f32,
    current_kv: Option<(&[f32], &[f32])>,
    scores: &mut [f32],
    out_group: &mut [f32],
    invalid: &(impl Fn() -> std::io::Error + ?Sized),
) -> std::io::Result<()> {
    let total_rows = history_rows
        .checked_add(usize::from(current_kv.is_some()))
        .ok_or_else(invalid)?;
    let group_elems = gqa_group.checked_mul(head_dim).ok_or_else(invalid)?;
    let scores_elems = gqa_group.checked_mul(total_rows).ok_or_else(invalid)?;
    if gqa_group == 0
        || head_dim == 0
        || q_group.len() != group_elems
        || out_group.len() != group_elems
        || scores.len() != scores_elems
        || current_kv.is_some_and(|(k, v)| k.len() != head_dim || v.len() != head_dim)
    {
        return Err(invalid());
    }
    if gqa_group == 1 {
        return attend_head_impl(
            q_group,
            keys,
            values,
            history_rows,
            row_width,
            offset,
            head_dim,
            divisor,
            current_kv,
            scores,
            out_group,
            invalid,
        );
    }
    T::validate(head_dim, head_dim, head_dim, invalid)?;
    let mut buf = T::new_scratch();
    let full_quads = history_rows / 4;
    let level = simd_level();
    dispatch!(level, simd => {
        for quad in 0..full_quads {
            let r = quad * 4;
            let k_refs = keys.quad_rows(r, row_width, offset, head_dim, &mut buf);
            dot_4keys_group_simd(
                simd,
                q_group,
                k_refs,
                head_dim,
                gqa_group,
                total_rows,
                r,
                divisor,
                scores,
            );
        }
        for row in (full_quads * 4)..history_rows {
            let k = keys.row(row, row_width, offset, head_dim, &mut buf);
            for g in 0..gqa_group {
                let q_head = &q_group[g * head_dim..(g + 1) * head_dim];
                scores[g * total_rows + row] = dot_row_simd(simd, q_head, k, divisor);
            }
        }
        if let Some((k, _)) = current_kv {
            for g in 0..gqa_group {
                let q_head = &q_group[g * head_dim..(g + 1) * head_dim];
                scores[g * total_rows + history_rows] = dot_row_simd(simd, q_head, k, divisor);
            }
        }
        if !ensure_finite_simd(simd, scores) {
            return Err(invalid());
        }

        for g in 0..gqa_group {
            let head_scores = &mut scores[g * total_rows..(g + 1) * total_rows];
            let max = max_finite_simd(simd, head_scores);
            softmax_scores_simd(simd, head_scores, max, invalid)?;
        }

        out_group.fill(0.0);
        for quad in 0..full_quads {
            let r = quad * 4;
            let v_refs = values.quad_rows(r, row_width, offset, head_dim, &mut buf);
            weighted_value_accum_4_group_simd(
                simd,
                out_group,
                v_refs,
                scores,
                head_dim,
                gqa_group,
                total_rows,
                r,
            );
        }
        for row in (full_quads * 4)..history_rows {
            let v = values.row(row, row_width, offset, head_dim, &mut buf);
            for g in 0..gqa_group {
                let w = scores[g * total_rows + row];
                let out_head = &mut out_group[g * head_dim..(g + 1) * head_dim];
                weighted_value_accum_simd(simd, out_head, v, w);
            }
        }
        if let Some((_, v)) = current_kv {
            for g in 0..gqa_group {
                let w = scores[g * total_rows + history_rows];
                let out_head = &mut out_group[g * head_dim..(g + 1) * head_dim];
                weighted_value_accum_simd(simd, out_head, v, w);
            }
        }
        Ok(())
    })
}

/// Evaluate all `gqa_group` query heads sharing one `F32` KV head in a single pass
/// over `keys`/`values`, producing bit-identical outputs to calling `attend_head` per head.
#[expect(
    clippy::too_many_arguments,
    reason = "Shared GQA KV-group attention kernel reuses caller score/output storage without allocating."
)]
pub(super) fn attend_kv_group_f32(
    q_group: &[f32],
    keys: &[f32],
    values: &[f32],
    history_rows: usize,
    row_width: usize,
    offset: usize,
    head_dim: usize,
    gqa_group: usize,
    divisor: f32,
    current_kv: Option<(&[f32], &[f32])>,
    scores: &mut [f32],
    out_group: &mut [f32],
    invalid: impl Fn() -> std::io::Error,
) -> std::io::Result<()> {
    attend_kv_group_impl(
        q_group,
        keys,
        values,
        history_rows,
        row_width,
        offset,
        head_dim,
        gqa_group,
        divisor,
        current_kv,
        scores,
        out_group,
        &invalid,
    )
}

/// Evaluate all `gqa_group` query heads sharing one `F16` KV head in a single pass,
/// widening each K/V vector once per position and matching `attend_head_f16` bit-for-bit.
#[expect(
    clippy::too_many_arguments,
    reason = "Shared GQA KV-group attention kernel reuses caller score/output storage without allocating."
)]
pub(super) fn attend_kv_group_f16(
    q_group: &[f32],
    keys: &[u16],
    values: &[u16],
    history_rows: usize,
    row_width: usize,
    offset: usize,
    head_dim: usize,
    gqa_group: usize,
    divisor: f32,
    current_kv: Option<(&[f32], &[f32])>,
    scores: &mut [f32],
    out_group: &mut [f32],
    invalid: impl Fn() -> std::io::Error,
) -> std::io::Result<()> {
    if gqa_group >= 2 && gqa_group.is_multiple_of(2) {
        let total_rows = history_rows
            .checked_add(usize::from(current_kv.is_some()))
            .ok_or_else(&invalid)?;
        let group_elems = gqa_group.checked_mul(head_dim).ok_or_else(&invalid)?;
        let scores_elems = gqa_group.checked_mul(total_rows).ok_or_else(&invalid)?;
        if head_dim == 0
            || head_dim > 256
            || q_group.len() != group_elems
            || out_group.len() != group_elems
            || scores.len() != scores_elems
            || current_kv.is_some_and(|(k, v)| k.len() != head_dim || v.len() != head_dim)
        {
            return Err(invalid());
        }
        let level = simd_level();
        dispatch!(level, simd => {
            if history_rows > 0 {
                let mut g_base = 0_usize;
                while g_base < gqa_group {
                    let q0 = &q_group[g_base * head_dim..(g_base + 1) * head_dim];
                    let q1 = &q_group[(g_base + 1) * head_dim..(g_base + 2) * head_dim];
                    let (s0_region, s1_region) =
                        scores[g_base * total_rows..(g_base + 2) * total_rows]
                            .split_at_mut(total_rows);
                    let _ = quant_kernels::score_f16_pair_f32_rows_div_finite(
                        [q0, q1],
                        &keys[offset..],
                        row_width,
                        divisor,
                        [
                            &mut s0_region[..history_rows],
                            &mut s1_region[..history_rows],
                        ],
                    );
                    g_base += 2;
                }
            }
            if let Some((k, _)) = current_kv {
                let mut g_base = 0_usize;
                while g_base < gqa_group {
                    let q0 = &q_group[g_base * head_dim..(g_base + 1) * head_dim];
                    let q1 = &q_group[(g_base + 1) * head_dim..(g_base + 2) * head_dim];
                    let (d0, d1) = dot_pair_f32_fma_scalar(q0, q1, k);
                    scores[g_base * total_rows + history_rows] = d0 / divisor;
                    scores[(g_base + 1) * total_rows + history_rows] = d1 / divisor;
                    g_base += 2;
                }
            }
            if !ensure_finite_simd(simd, scores) {
                return Err(invalid());
            }
            for g in 0..gqa_group {
                let head_scores = &mut scores[g * total_rows..(g + 1) * total_rows];
                let max = max_finite_simd(simd, head_scores);
                softmax_scores_simd(simd, head_scores, max, &invalid)?;
            }
            out_group.fill(0.0);
            if history_rows > 0 {
                let mut g_base = 0_usize;
                while g_base < gqa_group {
                    let s0 = &scores[g_base * total_rows..g_base * total_rows + history_rows];
                    let s1 =
                        &scores[(g_base + 1) * total_rows..(g_base + 1) * total_rows + history_rows];
                    let (o0, o1) =
                        out_group[g_base * head_dim..(g_base + 2) * head_dim].split_at_mut(head_dim);
                    quant_kernels::axpy_f16_pair_f32_rows_finite(
                        &values[offset..],
                        row_width,
                        [s0, s1],
                        [1.0_f32, 1.0_f32],
                        o0,
                        o1,
                    );
                    g_base += 2;
                }
            }
            if let Some((_, v)) = current_kv {
                for g in 0..gqa_group {
                    let w = scores[g * total_rows + history_rows];
                    let out_head = &mut out_group[g * head_dim..(g + 1) * head_dim];
                    axpy_row_fma_scalar(out_head, v, w);
                }
            }
            if !ensure_finite_simd(simd, out_group) {
                return Err(invalid());
            }
            Ok(())
        })
    } else {
        attend_kv_group_impl(
            q_group,
            keys,
            values,
            history_rows,
            row_width,
            offset,
            head_dim,
            gqa_group,
            divisor,
            current_kv,
            scores,
            out_group,
            &invalid,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "2-position GQA causal attention shares head-major F32 KV loads across adjacent queries."
)]
#[inline(always)]
fn attend_kv_group_2pos_f32_simd<S: Simd>(
    simd: S,
    q_group_a: &[f32],
    q_group_b: &[f32],
    keys_hm: &[f32],
    values_hm: &[f32],
    len_a: usize,
    len_b: usize,
    head_dim: usize,
    gqa_group: usize,
    divisor: f32,
    scores_a: &mut [f32],
    scores_b: &mut [f32],
    out_group_a: &mut [f32],
    out_group_b: &mut [f32],
    invalid: &(impl Fn() -> std::io::Error + ?Sized),
) -> std::io::Result<()> {
    let shared_quads = len_a / 4;
    for quad in 0..shared_quads {
        let r = quad * 4;
        let k_refs = [
            &keys_hm[r * head_dim..(r + 1) * head_dim],
            &keys_hm[(r + 1) * head_dim..(r + 2) * head_dim],
            &keys_hm[(r + 2) * head_dim..(r + 3) * head_dim],
            &keys_hm[(r + 3) * head_dim..(r + 4) * head_dim],
        ];
        let mut g_base = 0_usize;
        while g_base + 1 < gqa_group {
            let qa0 = &q_group_a[g_base * head_dim..(g_base + 1) * head_dim];
            let qa1 = &q_group_a[(g_base + 1) * head_dim..(g_base + 2) * head_dim];
            let qb0 = &q_group_b[g_base * head_dim..(g_base + 1) * head_dim];
            let qb1 = &q_group_b[(g_base + 1) * head_dim..(g_base + 2) * head_dim];
            let res = quant_kernels::dot_4x4_f32_fma([qa0, qa1, qb0, qb1], k_refs, divisor);
            scores_a[g_base * len_a + r..g_base * len_a + r + 4].copy_from_slice(&res[0]);
            scores_a[(g_base + 1) * len_a + r..(g_base + 1) * len_a + r + 4]
                .copy_from_slice(&res[1]);
            scores_b[g_base * len_b + r..g_base * len_b + r + 4].copy_from_slice(&res[2]);
            scores_b[(g_base + 1) * len_b + r..(g_base + 1) * len_b + r + 4]
                .copy_from_slice(&res[3]);
            g_base += 2;
        }
        if g_base < gqa_group {
            let qa0 = &q_group_a[g_base * head_dim..(g_base + 1) * head_dim];
            let qb0 = &q_group_b[g_base * head_dim..(g_base + 1) * head_dim];
            for (ki, k_ref) in k_refs.iter().enumerate() {
                scores_a[g_base * len_a + r + ki] = dot_row_fma_scalar(qa0, k_ref, divisor);
                scores_b[g_base * len_b + r + ki] = dot_row_fma_scalar(qb0, k_ref, divisor);
            }
        }
    }
    for row in (shared_quads * 4)..len_a {
        let k = &keys_hm[row * head_dim..(row + 1) * head_dim];
        for g in 0..gqa_group {
            let qa = &q_group_a[g * head_dim..(g + 1) * head_dim];
            let qb = &q_group_b[g * head_dim..(g + 1) * head_dim];
            scores_a[g * len_a + row] = dot_row_fma_scalar(qa, k, divisor);
            scores_b[g * len_b + row] = dot_row_fma_scalar(qb, k, divisor);
        }
    }
    {
        let k_last = &keys_hm[len_a * head_dim..(len_a + 1) * head_dim];
        for g in 0..gqa_group {
            let qb = &q_group_b[g * head_dim..(g + 1) * head_dim];
            scores_b[g * len_b + len_a] = dot_row_fma_scalar(qb, k_last, divisor);
        }
    }

    if !ensure_finite_simd(simd, scores_a) || !ensure_finite_simd(simd, scores_b) {
        return Err(invalid());
    }
    for g in 0..gqa_group {
        let ha = &mut scores_a[g * len_a..(g + 1) * len_a];
        let max_a = max_finite_simd(simd, ha);
        softmax_scores_simd(simd, ha, max_a, invalid)?;
        let hb = &mut scores_b[g * len_b..(g + 1) * len_b];
        let max_b = max_finite_simd(simd, hb);
        softmax_scores_simd(simd, hb, max_b, invalid)?;
    }

    out_group_a.fill(0.0);
    out_group_b.fill(0.0);
    if len_a > 0 {
        let mut g_base = 0_usize;
        while g_base + 1 < gqa_group {
            let (oa0, oa1) =
                out_group_a[g_base * head_dim..(g_base + 2) * head_dim].split_at_mut(head_dim);
            let (ob0, ob1) =
                out_group_b[g_base * head_dim..(g_base + 2) * head_dim].split_at_mut(head_dim);
            let sa0 = &scores_a[g_base * len_a..(g_base + 1) * len_a];
            let sa1 = &scores_a[(g_base + 1) * len_a..(g_base + 2) * len_a];
            let sb0 = &scores_b[g_base * len_b..g_base * len_b + len_a];
            let sb1 = &scores_b[(g_base + 1) * len_b..(g_base + 1) * len_b + len_a];
            quant_kernels::axpy_4x_rows_f32_fma(
                &mut [oa0, oa1, ob0, ob1],
                values_hm,
                head_dim,
                [sa0, sa1, sb0, sb1],
            );
            g_base += 2;
        }
        if g_base < gqa_group {
            let oa0 = &mut out_group_a[g_base * head_dim..(g_base + 1) * head_dim];
            let ob0 = &mut out_group_b[g_base * head_dim..(g_base + 1) * head_dim];
            for row in 0..len_a {
                let v = &values_hm[row * head_dim..(row + 1) * head_dim];
                axpy_row_fma_scalar(oa0, v, scores_a[g_base * len_a + row]);
                axpy_row_fma_scalar(ob0, v, scores_b[g_base * len_b + row]);
            }
        }
    }
    {
        let v_last = &values_hm[len_a * head_dim..(len_a + 1) * head_dim];
        for g in 0..gqa_group {
            let ob = &mut out_group_b[g * head_dim..(g + 1) * head_dim];
            axpy_row_fma_scalar(ob, v_last, scores_b[g * len_b + len_a]);
        }
    }

    if !ensure_finite_simd(simd, out_group_a) || !ensure_finite_simd(simd, out_group_b) {
        return Err(invalid());
    }
    Ok(())
}

/// Evaluate two adjacent causal positions `(pos_a, pos_a + 1)` sharing one head-major `F32` KV
/// slab (`keys_hm`, `values_hm`) at `0-ULP` parity with independent `attend_kv_group_f32` calls.
#[expect(
    clippy::too_many_arguments,
    reason = "2-position GQA causal attention shares head-major F32 KV loads across adjacent queries."
)]
pub(super) fn attend_kv_group_2pos_f32(
    q_group_a: &[f32],
    q_group_b: &[f32],
    keys_hm: &[f32],
    values_hm: &[f32],
    len_a: usize,
    len_b: usize,
    head_dim: usize,
    gqa_group: usize,
    divisor: f32,
    scores_a: &mut [f32],
    scores_b: &mut [f32],
    out_group_a: &mut [f32],
    out_group_b: &mut [f32],
    invalid: impl Fn() -> std::io::Error,
) -> std::io::Result<()> {
    let group_elems = gqa_group.checked_mul(head_dim).ok_or_else(&invalid)?;
    let sa_elems = gqa_group.checked_mul(len_a).ok_or_else(&invalid)?;
    let sb_elems = gqa_group.checked_mul(len_b).ok_or_else(&invalid)?;
    let kv_elems = len_b.checked_mul(head_dim).ok_or_else(&invalid)?;
    if gqa_group == 0
        || head_dim == 0
        || len_a == 0
        || len_b != len_a + 1
        || q_group_a.len() != group_elems
        || q_group_b.len() != group_elems
        || out_group_a.len() != group_elems
        || out_group_b.len() != group_elems
        || scores_a.len() != sa_elems
        || scores_b.len() != sb_elems
        || keys_hm.len() < kv_elems
        || values_hm.len() < kv_elems
    {
        return Err(invalid());
    }
    let level = simd_level();
    dispatch!(
        level,
        simd => attend_kv_group_2pos_f32_simd(
            simd,
            q_group_a,
            q_group_b,
            keys_hm,
            values_hm,
            len_a,
            len_b,
            head_dim,
            gqa_group,
            divisor,
            scores_a,
            scores_b,
            out_group_a,
            out_group_b,
            &invalid,
        )
    )
}

#[inline(always)]
fn argmax_finite_f32_simd<S: Simd>(simd: S, values: &[f32]) -> Option<usize> {
    if values.is_empty() || u32::try_from(values.len()).is_err() {
        return None;
    }
    let inf_v = f32x4::splat(simd, f32::INFINITY);
    let mut best_vals = f32x4::splat(simd, f32::NEG_INFINITY);
    let mut best_idxs = u32x4::splat(simd, u32::MAX);
    let mut idx_v = u32x4::from_slice(simd, &[0_u32, 1, 2, 3]);
    let step_v = u32x4::splat(simd, 4);
    let mut valid_mask = inf_v.simd_lt(inf_v) | f32x4::splat(simd, 0.0).simd_lt(inf_v);

    let (chunks, tail) = values.as_chunks::<4>();
    for chunk in chunks {
        let v = f32x4::from_slice(simd, chunk);
        valid_mask = valid_mask & v.abs().simd_lt(inf_v);
        let better = v.simd_gt(best_vals);
        best_vals = better.select(v, best_vals);
        best_idxs = better.select(idx_v, best_idxs);
        idx_v += step_v;
    }
    if !valid_mask.all_true() {
        return None;
    }

    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = usize::MAX;
    if !chunks.is_empty() {
        let vals: [f32; 4] = best_vals.into();
        let idxs: [u32; 4] = best_idxs.into();
        for l in 0..4 {
            let idx = usize::try_from(idxs[l]).ok()?;
            if vals[l] > best_val || (vals[l] == best_val && idx < best_idx) {
                best_val = vals[l];
                best_idx = idx;
            }
        }
    }

    let tail_base = chunks.len() * 4;
    for (offset, &val) in tail.iter().enumerate() {
        if !val.is_finite() {
            return None;
        }
        let idx = tail_base + offset;
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    Some(best_idx)
}

/// Single-pass SIMD argmax rejecting empty or non-finite slices, with strict lowest-index tie-breaking.
pub(super) fn argmax_finite_f32(values: &[f32]) -> Option<usize> {
    let level = simd_level();
    dispatch!(level, simd => argmax_finite_f32_simd(simd, values))
}

#[derive(Clone, Copy)]
struct ArgmaxSlot {
    val: f32,
    idx: usize,
    finite: bool,
}

impl ArgmaxSlot {
    const EMPTY: Self = Self {
        val: f32::NEG_INFINITY,
        idx: usize::MAX,
        finite: true,
    };

    fn reduce_chunk(&mut self, base_row: usize, values: &[f32]) {
        if !self.finite {
            return;
        }
        let Some(local_idx) = argmax_finite_f32(values) else {
            self.finite = false;
            return;
        };
        let val = values[local_idx];
        let global_idx = base_row + local_idx;
        if self.idx == usize::MAX || val > self.val || (val == self.val && global_idx < self.idx) {
            self.val = val;
            self.idx = global_idx;
        }
    }
}

fn eval_argmax_range(
    start_row: usize,
    end_row: usize,
    eval_chunk: &(impl Fn(usize, &mut [f32]) + ?Sized),
) -> ArgmaxSlot {
    const CHUNK_ROWS: usize = 512;
    let mut slot = ArgmaxSlot::EMPTY;
    let mut buf = [0.0_f32; CHUNK_ROWS];
    let mut row = start_row;
    while row < end_row {
        let take = (end_row - row).min(CHUNK_ROWS);
        let chunk = &mut buf[..take];
        eval_chunk(row, chunk);
        slot.reduce_chunk(row, chunk);
        if !slot.finite {
            break;
        }
        row += take;
    }
    slot
}

fn reduce_argmax_parallel(
    output: usize,
    row_align: usize,
    workers: usize,
    eval_chunk: &(impl Fn(usize, &mut [f32]) + Sync + ?Sized),
) -> Option<usize> {
    if output == 0 {
        return None;
    }
    let groups = output.div_ceil(row_align);
    let active_workers = workers.clamp(1, crate::threads::MAX_WORKERS).min(groups);
    if active_workers <= 1 || output < 256 {
        let slot = eval_argmax_range(0, output, eval_chunk);
        return (slot.finite && slot.idx != usize::MAX).then_some(slot.idx);
    }
    let groups_per_task = groups.div_ceil(active_workers);
    let rows_per_task = groups_per_task * row_align;
    let num_tasks = output.div_ceil(rows_per_task);
    let mut slots = [ArgmaxSlot::EMPTY; crate::threads::MAX_WORKERS];
    row_workers::run_slice_aligned(
        &mut slots[..num_tasks],
        active_workers,
        1,
        &|first_task, task_slice| {
            for (local_idx, slot) in task_slice.iter_mut().enumerate() {
                let task_idx = first_task + local_idx;
                let start_row = task_idx * rows_per_task;
                let end_row = (start_row + rows_per_task).min(output);
                *slot = eval_argmax_range(start_row, end_row, eval_chunk);
            }
        },
    );
    let mut best = ArgmaxSlot::EMPTY;
    for slot in &slots[..num_tasks] {
        if !slot.finite {
            return None;
        }
        if slot.idx != usize::MAX
            && (best.idx == usize::MAX
                || slot.val > best.val
                || (slot.val == best.val && slot.idx < best.idx))
        {
            best.val = slot.val;
            best.idx = slot.idx;
        }
    }
    (best.idx != usize::MAX).then_some(best.idx)
}

/// Fused matrix-vector multiplication, finiteness check, and lowest-index argmax
/// in `512`-row stack tiles across `row_workers`, avoiding a full `[output]` logits allocation.
pub(super) fn multiply_single_argmax(
    weights: WeightMatrix<'_>,
    input: &[f32],
    workers: usize,
) -> Option<usize> {
    if weights.output == 0 || input.len() != weights.input {
        return None;
    }
    #[cfg(all(windows, feature = "rust-service"))]
    if !matches!(weights.data, WeightSlice::Float(_)) {
        let align = match weights.data {
            WeightSlice::Q8(_) | WeightSlice::RepackedQ8_0_8(_)
                if weights.output.is_multiple_of(16) =>
            {
                16
            }
            _ => quant_row_align(weights.data),
        };
        let mut result = None;
        with_decode_act_buffers(
            [weights],
            input,
            weights.input,
            workers,
            |caps, act_q8_0, act_q8_k| {
                result =
                    reduce_argmax_parallel(weights.output, align, workers, &|start_row, slice| {
                        single_rows_quant_arm64(
                            caps, weights, start_row, act_q8_0, act_q8_k, slice,
                        );
                    });
            },
        );
        return result;
    }
    let level = simd_level();
    reduce_argmax_parallel(weights.output, 4, workers, &|start_row, slice| {
        dispatch!(level, simd => single_rows_simd(simd, weights, start_row, input, slice));
    })
}

#[cfg(test)]
mod tests {
    use super::{
        PreparedBatch, WeightMatrix, WeightSlice, attend_head, attend_head_f16, decode_q4_k_row,
        decode_q6_k_row, dot_4keys_seq, multiply_batch_group_into, multiply_batch_prepared_into,
        multiply_single_group_into, multiply_single_into, narrow_f32_to_f16_slice,
        weighted_value_accum, weighted_value_accum_4, widen_f16_slice,
    };
    use std::io;

    fn scalar_multiply_reference(weights: WeightMatrix<'_>, input: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0_f32; weights.output];
        for (row, target) in output.iter_mut().enumerate() {
            match weights.data {
                WeightSlice::Float(data) => {
                    for (weight, activation) in data[row * weights.input..(row + 1) * weights.input]
                        .iter()
                        .zip(input)
                    {
                        *target += *weight * *activation;
                    }
                }
                WeightSlice::Q8(data) => {
                    let row_bytes = weights.input / 32 * 34;
                    for (block, activations) in data[row * row_bytes..(row + 1) * row_bytes]
                        .as_chunks::<34>()
                        .0
                        .iter()
                        .zip(input.as_chunks::<32>().0)
                    {
                        let scale = super::half_scale(&block[0..2]);
                        for (&byte, activation) in block[2..].iter().zip(activations) {
                            *target += (scale * f32::from(byte.cast_signed())) * *activation;
                        }
                    }
                }
                WeightSlice::Q4K(data) => {
                    let row_bytes = weights.input / 256 * 144;
                    *target = super::dot_q4_k_row_scalar(
                        &data[row * row_bytes..(row + 1) * row_bytes],
                        input,
                    );
                }
                #[cfg(all(windows, feature = "rust-service"))]
                WeightSlice::RepackedQ4K8(_) | WeightSlice::RepackedQ8_0_8(_) => {}
                WeightSlice::Q6K(data) => {
                    let row_bytes = weights.input / 256 * 210;
                    *target = super::dot_q6_k_row_scalar(
                        &data[row * row_bytes..(row + 1) * row_bytes],
                        input,
                    );
                }
            }
        }
        output
    }

    #[cfg(all(windows, feature = "rust-service"))]
    fn scalar_q8_x_q8_reference(weights: WeightMatrix<'_>, input: &[f32]) -> Vec<f32> {
        let WeightSlice::Q8(data) = weights.data else {
            return scalar_multiply_reference(weights, input);
        };
        let row_bytes = weights.input / 32 * 34;
        let mut act_blocks = Vec::with_capacity(weights.input / 32);
        for chunk in input.as_chunks::<32>().0 {
            let amax = chunk.iter().copied().fold(0.0_f32, |m, v| m.max(v.abs()));
            if amax == 0.0 || !amax.is_finite() {
                act_blocks.push((0.0_f32, [0_i32; 32]));
                continue;
            }
            let d = amax / 127.0_f32;
            let inv_d = 127.0_f32 / amax;
            let mut qs = [0_i32; 32];
            for (dst, &val) in qs.iter_mut().zip(chunk) {
                let scaled = (val * inv_d).round_ties_even().clamp(-127.0, 127.0);
                // scaled.abs() is an exact integer in 0..=127; adding 2^23 aligns it in bits 0..7.
                let mag =
                    i32::try_from((scaled.abs() + 8_388_608.0_f32).to_bits() & 0x7f).unwrap_or(0);
                *dst = if scaled < 0.0 { -mag } else { mag };
            }
            act_blocks.push((d, qs));
        }
        let mut output = vec![0.0_f32; weights.output];
        for (row, target) in output.iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            for (w_blk, (act_d, act_qs)) in data[row * row_bytes..(row + 1) * row_bytes]
                .as_chunks::<34>()
                .0
                .iter()
                .zip(&act_blocks)
            {
                let w_d = super::half_scale(&w_blk[0..2]);
                let mut idot = 0_i32;
                for (&wb, &ab) in w_blk[2..].iter().zip(act_qs) {
                    idot += i32::from(wb.cast_signed()) * ab;
                }
                let hi = i16::try_from(idot.div_euclid(65_536)).unwrap_or(0);
                let lo = u16::try_from(idot.rem_euclid(65_536)).unwrap_or(0);
                let idot_f32 = f32::from(hi) * 65_536.0_f32 + f32::from(lo);
                sum += w_d * (*act_d * idot_f32);
            }
            *target = sum;
        }
        output
    }

    #[test]
    fn packed_asr_f32_and_q8_single_and_batch_match_scalar_bits() -> io::Result<()> {
        let scales = [0x3555_u16, 0xb955, 0x3c00, 0x8000, 0x3801];
        for (is_q8, input) in [(false, 37_usize), (true, 96_usize)] {
            for output in [1_usize, 3, 4, 5, 9, 11] {
                let raw_q8;
                let raw_f32;
                let weights = if is_q8 {
                    let row_bytes = input / 32 * 34;
                    let mut bytes = vec![0_u8; row_bytes * output];
                    for (blk_idx, block) in bytes.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                        let [s0, s1, qs @ ..] = block;
                        [*s0, *s1] = scales[blk_idx % scales.len()].to_le_bytes();
                        for (q_idx, byte) in qs.iter_mut().enumerate() {
                            let val = i8::try_from(
                                ((blk_idx * 17 + q_idx * 13) % 251).cast_signed() - 125,
                            )
                            .unwrap_or(0);
                            *byte = val.cast_unsigned();
                        }
                    }
                    raw_q8 = bytes;
                    WeightMatrix {
                        input,
                        output,
                        data: WeightSlice::Q8(&raw_q8),
                    }
                } else {
                    raw_f32 = (0..input * output)
                        .map(|idx| {
                            if idx % 19 == 0 {
                                -0.0
                            } else {
                                (f32::from(u16::try_from(idx % 37).unwrap_or(0)) - 18.0) * 0.0625
                            }
                        })
                        .collect::<Vec<_>>();
                    WeightMatrix {
                        input,
                        output,
                        data: WeightSlice::Float(&raw_f32),
                    }
                };

                const WORKERS_LIST: [usize; 3] = [8, 3, 1];
                let max_batch = 19_usize;
                let raw_input_full: Vec<f32> = (0..max_batch * input)
                    .map(|idx| {
                        if idx % 23 == 0 {
                            -0.0
                        } else {
                            (f32::from(u16::try_from((idx * 7) % 41).unwrap_or(0)) - 20.0) * 0.03125
                        }
                    })
                    .collect();
                let mut expected_full = Vec::with_capacity(max_batch * output);
                for pos in 0..max_batch {
                    expected_full.extend(scalar_multiply_reference(
                        weights,
                        &raw_input_full[pos * input..(pos + 1) * input],
                    ));
                }
                let expected_bits_full: Vec<u32> =
                    expected_full.iter().map(|v| v.to_bits()).collect();
                #[cfg(all(windows, feature = "rust-service"))]
                let q8_ref_bits_full: Vec<u32> = if is_q8 {
                    let mut q8_ref = Vec::with_capacity(max_batch * output);
                    for pos in 0..max_batch {
                        q8_ref.extend(scalar_q8_x_q8_reference(
                            weights,
                            &raw_input_full[pos * input..(pos + 1) * input],
                        ));
                    }
                    q8_ref.iter().map(|v| v.to_bits()).collect()
                } else {
                    Vec::new()
                };
                let single_bits_by_workers: Vec<Vec<u32>> = WORKERS_LIST
                    .iter()
                    .map(|&workers| {
                        let mut all_single_bits = Vec::with_capacity(max_batch * output);
                        let mut single_out = vec![0.0_f32; output];
                        for pos in 0..max_batch {
                            multiply_single_into(
                                weights,
                                &raw_input_full[pos * input..(pos + 1) * input],
                                workers,
                                &mut single_out,
                            );
                            all_single_bits.extend(single_out.iter().map(|v| v.to_bits()));
                        }
                        all_single_bits
                    })
                    .collect();

                for batch in [1_usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, max_batch] {
                    let raw_input = &raw_input_full[..batch * input];
                    #[cfg(all(windows, feature = "rust-service"))]
                    let expected = &expected_full[..batch * output];
                    let expected_bits = &expected_bits_full[..batch * output];
                    let mut worker1_batch_bits: Option<Vec<u32>> = None;
                    let mut prepared = PreparedBatch::new(raw_input, batch, input);
                    let mut scratch = Vec::new();
                    let mut batch_out = vec![0.0_f32; batch * output];

                    for (w_idx, &workers) in WORKERS_LIST.iter().enumerate() {
                        batch_out.fill(0.0);
                        multiply_batch_prepared_into(
                            weights,
                            &mut prepared,
                            raw_input,
                            workers,
                            &mut scratch,
                            &mut batch_out,
                        );
                        let batch_bits: Vec<u32> = batch_out.iter().map(|v| v.to_bits()).collect();
                        if let Some(prev) = &worker1_batch_bits {
                            assert_eq!(
                                &batch_bits, prev,
                                "worker invariance q8={is_q8} out={output} batch={batch} workers={workers}"
                            );
                        } else {
                            worker1_batch_bits = Some(batch_bits.clone());
                        }
                        assert_eq!(
                            single_bits_by_workers[w_idx][..batch * output],
                            batch_bits[..],
                            "single vs batch q8={is_q8} out={output} batch={batch} workers={workers}"
                        );
                        #[cfg(not(all(windows, feature = "rust-service")))]
                        assert_eq!(
                            batch_bits.as_slice(),
                            expected_bits,
                            "exact bits q8={is_q8} out={output} batch={batch} workers={workers}"
                        );
                        #[cfg(all(windows, feature = "rust-service"))]
                        if !is_q8 {
                            assert_eq!(
                                batch_bits.as_slice(),
                                expected_bits,
                                "exact bits q8={is_q8} out={output} batch={batch} workers={workers}"
                            );
                        } else {
                            assert_eq!(
                                batch_bits.as_slice(),
                                &q8_ref_bits_full[..batch * output],
                                "exact Q8xQ8 bits out={output} batch={batch} workers={workers}"
                            );
                            for (&got, &want) in batch_out.iter().zip(expected) {
                                let tol = 2.5_f32.max(want.abs() * 0.02);
                                assert!(
                                    (got - want).abs() <= tol,
                                    "q8={is_q8} out={output} batch={batch} got={got} want={want}"
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_q4_k_q6_k_fused_groups_and_f16_kv_match_reference() -> io::Result<()> {
        let input = 256_usize;
        let out_a = 9_usize;
        let out_b = 5_usize;
        let mut q4 = vec![0_u8; out_a * 144];
        for (row, block) in q4.chunks_exact_mut(144).enumerate() {
            block[0..2].copy_from_slice(&0x3800_u16.to_le_bytes());
            block[2..4].copy_from_slice(&0x3400_u16.to_le_bytes());
            for (i, byte) in block[4..16].iter_mut().enumerate() {
                *byte = u8::try_from((row * 7 + i * 3 + 1) % 31).unwrap_or(1);
            }
            for (i, byte) in block[16..].iter_mut().enumerate() {
                *byte = u8::try_from((row * 13 + i * 5) % 256).unwrap_or(0);
            }
        }
        let mut q6 = vec![0_u8; out_b * 210];
        for (row, block) in q6.chunks_exact_mut(210).enumerate() {
            block[208..210].copy_from_slice(&0x3800_u16.to_le_bytes());
            for (i, byte) in block[..192].iter_mut().enumerate() {
                *byte = u8::try_from((row * 11 + i * 9) % 256).unwrap_or(0);
            }
            for (i, byte) in block[192..208].iter_mut().enumerate() {
                let sc = i8::try_from(((row * 3 + i) % 15).cast_signed() - 7).unwrap_or(0);
                *byte = sc.cast_unsigned();
            }
        }

        let mut dec4 = vec![0.0_f32; input];
        decode_q4_k_row(&q4[..144], &mut dec4);
        let unit = vec![1.0_f32; input];
        assert!(
            (dec4.iter().sum::<f32>() - super::dot_q4_k_row_scalar(&q4[..144], &unit)).abs() < 1e-3
        );
        let mut dec6 = vec![0.0_f32; input];
        decode_q6_k_row(&q6[..210], &mut dec6);
        assert!(
            (dec6.iter().sum::<f32>() - super::dot_q6_k_row_scalar(&q6[..210], &unit)).abs() < 1e-3
        );

        let wm4 = WeightMatrix {
            input,
            output: out_a,
            data: WeightSlice::Q4K(&q4),
        };
        let wm6 = WeightMatrix {
            input,
            output: out_b,
            data: WeightSlice::Q6K(&q6),
        };
        let batch = 5_usize;
        let raw_in: Vec<f32> = (0..batch * input)
            .map(|i| (f32::from(u16::try_from(i % 29).unwrap_or(0)) - 14.0) * 0.03125)
            .collect();
        let mut prepared = PreparedBatch::new(&raw_in, batch, input);

        let mut exp_a = vec![0.0_f32; batch * out_a];
        let mut exp_b = vec![0.0_f32; batch * out_b];
        let mut scratch = Vec::new();
        multiply_batch_prepared_into(wm4, &mut prepared, &raw_in, 1, &mut scratch, &mut exp_a);
        multiply_batch_prepared_into(wm6, &mut prepared, &raw_in, 1, &mut scratch, &mut exp_b);

        for workers in [1_usize, 4] {
            let mut got_a = vec![0.0_f32; batch * out_a];
            let mut got_b = vec![0.0_f32; batch * out_b];
            multiply_batch_group_into(
                &mut [(wm4, &mut got_a), (wm6, &mut got_b)],
                &mut prepared,
                &raw_in,
                workers,
                &mut scratch,
            );
            assert_eq!(
                got_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                got_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );

            let mut s_a = vec![0.0_f32; out_a];
            let mut s_b = vec![0.0_f32; out_b];
            multiply_single_group_into(
                &mut [(wm4, &mut s_a), (wm6, &mut s_b)],
                &raw_in[..input],
                workers,
                &mut scratch,
            );
            assert_eq!(
                s_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp_a[..out_a]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                s_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp_b[..out_b]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
        }

        // Verify F16 KV narrow/widen and attend_head_f16 match attend_head bit-for-bit.
        let src_kv: Vec<f32> = (0..120_usize)
            .map(|i| {
                if i % 11 == 0 {
                    -0.0
                } else {
                    (f32::from(u8::try_from(i % 19).unwrap_or(0)) - 9.0) * 0.125
                }
            })
            .collect();
        let mut f16_bits = vec![0_u16; src_kv.len()];
        assert!(narrow_f32_to_f16_slice(&src_kv, &mut f16_bits));
        let mut f32_cache = vec![0.0_f32; src_kv.len()];
        widen_f16_slice(&f16_bits, &mut f32_cache);
        let q_head = vec![0.25_f32; 8];
        let mut s_a = [0.0_f32; 6];
        let mut s_b = [0.0_f32; 6];
        let mut out_a = [0.0_f32; 8];
        let mut out_b = [0.0_f32; 8];
        let inv = || io::Error::other("err");
        attend_head(
            &q_head,
            &f32_cache,
            &f32_cache,
            5,
            16,
            8,
            8,
            8.0_f32.sqrt(),
            Some((&q_head, &q_head)),
            &mut s_a,
            &mut out_a,
            inv,
        )?;
        attend_head_f16(
            &q_head,
            &f16_bits,
            &f16_bits,
            5,
            16,
            8,
            8,
            8.0_f32.sqrt(),
            Some((&q_head, &q_head)),
            &mut s_b,
            &mut out_b,
            inv,
        )?;
        assert_eq!(
            out_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn packed_attention_dots_and_values_match_scalar_bits() {
        for dim in [2_usize, 4, 6, 64] {
            let query: Vec<f32> = (0..dim)
                .map(|i| {
                    if i % 5 == 0 {
                        -0.0
                    } else {
                        (f32::from(u16::try_from(i).unwrap_or(0)) - 3.0) * 0.125
                    }
                })
                .collect();
            let keys: [Vec<f32>; 4] = std::array::from_fn(|k| {
                (0..dim)
                    .map(|i| {
                        ((f32::from(u16::try_from((i + 1) * (k + 3)).unwrap_or(0)) % 17.0) - 8.0)
                            * 0.25
                    })
                    .collect()
            });
            let divisor = f32::from(u16::try_from(dim).unwrap_or(1)).sqrt();
            let simd_dots =
                dot_4keys_seq(&query, [&keys[0], &keys[1], &keys[2], &keys[3]], divisor);
            for (k_idx, &actual) in simd_dots.iter().enumerate() {
                let mut sum = 0.0_f32;
                for (q, k) in query.iter().zip(&keys[k_idx]) {
                    sum += *q * *k;
                }
                let expected = sum / divisor;
                assert_eq!(actual.to_bits(), expected.to_bits(), "dim={dim} k={k_idx}");
            }

            let weights = [0.25_f32, -0.0, 0.375, 0.125];
            let mut out_simd = vec![-0.0_f32; dim];
            let mut out_scalar = out_simd.clone();
            weighted_value_accum_4(
                &mut out_simd,
                [&keys[0], &keys[1], &keys[2], &keys[3]],
                weights,
            );
            for (k_slice, w) in keys.iter().zip(weights) {
                for (dst, v) in out_scalar.iter_mut().zip(k_slice) {
                    *dst += w * *v;
                }
            }
            assert_eq!(
                out_simd.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out_scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "accum_4 dim={dim}"
            );

            let mut single_simd = vec![0.5_f32; dim];
            let mut single_scalar = single_simd.clone();
            weighted_value_accum(&mut single_simd, &keys[2], 0.3125);
            for (dst, v) in single_scalar.iter_mut().zip(&keys[2]) {
                *dst += 0.3125 * *v;
            }
            assert_eq!(
                single_simd.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                single_scalar
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                "accum_1 dim={dim}"
            );
        }
    }

    #[test]
    fn packed_q4_k_q6_k_four_row_and_tail_batch_match_scalar_bits() {
        let input = 512_usize;
        const MAX_ROWS: usize = 24;
        const MAX_BATCH: usize = 19;
        let mut q4_max = vec![0_u8; MAX_ROWS * 2 * 144];
        for (blk_idx, block) in q4_max.chunks_exact_mut(144).enumerate() {
            block[0..2].copy_from_slice(
                &(0x2c00_u16 + u16::try_from(blk_idx % 5).unwrap_or(0) * 0x100).to_le_bytes(),
            );
            block[2..4].copy_from_slice(
                &(0x2800_u16 + u16::try_from(blk_idx % 3).unwrap_or(0) * 0x100).to_le_bytes(),
            );
            for (i, byte) in block[4..16].iter_mut().enumerate() {
                *byte = u8::try_from((blk_idx * 7 + i * 5 + 3) % 63).unwrap_or(1);
            }
            for (i, byte) in block[16..].iter_mut().enumerate() {
                *byte = u8::try_from((blk_idx * 17 + i * 11) % 256).unwrap_or(0);
            }
        }
        let mut q6_max = vec![0_u8; MAX_ROWS * 2 * 210];
        for (blk_idx, block) in q6_max.chunks_exact_mut(210).enumerate() {
            block[208..210].copy_from_slice(
                &(0x2c00_u16 + u16::try_from(blk_idx % 4).unwrap_or(0) * 0x100).to_le_bytes(),
            );
            for (i, byte) in block[..192].iter_mut().enumerate() {
                *byte = u8::try_from((blk_idx * 13 + i * 9) % 256).unwrap_or(0);
            }
            for (i, byte) in block[192..208].iter_mut().enumerate() {
                let sc = i8::try_from(((blk_idx * 3 + i * 5) % 31).cast_signed() - 15).unwrap_or(0);
                *byte = sc.cast_unsigned();
            }
        }
        let full_raw_in: Vec<f32> = (0..MAX_BATCH * input)
            .map(|i| {
                if i % 29 == 0 {
                    -0.0
                } else {
                    (f32::from(u16::try_from((i * 7) % 41).unwrap_or(0)) - 20.0) * 0.03125
                }
            })
            .collect();
        let wm4_max = WeightMatrix {
            input,
            output: MAX_ROWS,
            data: WeightSlice::Q4K(&q4_max),
        };
        let wm6_max = WeightMatrix {
            input,
            output: MAX_ROWS,
            data: WeightSlice::Q6K(&q6_max),
        };
        let mut full_exp_q4 = Vec::with_capacity(MAX_BATCH * MAX_ROWS);
        let mut full_exp_q6 = Vec::with_capacity(MAX_BATCH * MAX_ROWS);
        for t in 0..MAX_BATCH {
            let row_in = &full_raw_in[t * input..(t + 1) * input];
            full_exp_q4.extend(scalar_multiply_reference(wm4_max, row_in));
            full_exp_q6.extend(scalar_multiply_reference(wm6_max, row_in));
        }

        let batches = [1_usize, 2, 4, 5, 8, 9, 12, 13, 16, 19];
        let mut prepared_batches: Vec<PreparedBatch> = batches
            .iter()
            .map(|&batch| PreparedBatch::new(&full_raw_in[..batch * input], batch, input))
            .collect();
        let mut got = Vec::new();
        let mut scratch = Vec::new();
        for out_rows in [1_usize, 3, 4, 5, 8, 9, 11, 13, 16, 24] {
            let wm4 = WeightMatrix {
                input,
                output: out_rows,
                data: WeightSlice::Q4K(&q4_max[..out_rows * 2 * 144]),
            };
            let wm6 = WeightMatrix {
                input,
                output: out_rows,
                data: WeightSlice::Q6K(&q6_max[..out_rows * 2 * 210]),
            };
            let mut single_row = vec![0.0_f32; out_rows];
            let mut full_single_q4 = Vec::with_capacity(MAX_BATCH * out_rows);
            let mut full_single_q6 = Vec::with_capacity(MAX_BATCH * out_rows);
            for t in 0..MAX_BATCH {
                let row_in = &full_raw_in[t * input..(t + 1) * input];
                multiply_single_into(wm4, row_in, 1, &mut single_row);
                full_single_q4.extend(single_row.iter().map(|v| v.to_bits()));
                multiply_single_into(wm6, row_in, 1, &mut single_row);
                full_single_q6.extend(single_row.iter().map(|v| v.to_bits()));
            }
            for (batch, prepared) in batches.iter().copied().zip(prepared_batches.iter_mut()) {
                let raw_in = &full_raw_in[..batch * input];
                for (name, wm, full_exp, full_single_bits) in [
                    ("q4_k", wm4, &full_exp_q4, &full_single_q4),
                    ("q6_k", wm6, &full_exp_q6, &full_single_q6),
                ] {
                    let single_ref_bits = &full_single_bits[..batch * out_rows];
                    let mut exp_batch = Vec::with_capacity(batch * out_rows);
                    for t in 0..batch {
                        exp_batch
                            .extend_from_slice(&full_exp[t * MAX_ROWS..t * MAX_ROWS + out_rows]);
                    }
                    #[cfg(not(all(windows, feature = "rust-service")))]
                    let exp_bits: Vec<u32> = exp_batch.iter().map(|v| v.to_bits()).collect();
                    let mut prev_bits: Option<Vec<u32>> = None;
                    let worker_list: &[usize] =
                        if matches!(out_rows, 1 | 5 | 13 | 24) && matches!(batch, 1 | 5 | 19) {
                            &[8, 3, 1]
                        } else {
                            &[1]
                        };
                    for &workers in worker_list {
                        got.resize(batch * out_rows, 0.0_f32);
                        got.fill(0.0_f32);
                        multiply_batch_prepared_into(
                            wm,
                            prepared,
                            raw_in,
                            workers,
                            &mut scratch,
                            &mut got,
                        );
                        let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                        assert_eq!(
                            got_bits, single_ref_bits,
                            "batch vs single {name} out={out_rows} batch={batch} workers={workers}"
                        );
                        if let Some(prev) = &prev_bits {
                            assert_eq!(
                                &got_bits, prev,
                                "worker invariance {name} out={out_rows} batch={batch} workers={workers}"
                            );
                        } else {
                            prev_bits = Some(got_bits.clone());
                        }
                        #[cfg(not(all(windows, feature = "rust-service")))]
                        assert_eq!(
                            got_bits, exp_bits,
                            "exact SIMD bits {name} out={out_rows} batch={batch} workers={workers}"
                        );
                        #[cfg(all(windows, feature = "rust-service"))]
                        for (&g, &w) in got.iter().zip(&exp_batch) {
                            let tol = 2.0_f32.max(w.abs() * 0.03);
                            assert!(
                                (g - w).abs() <= tol,
                                "{name} out={out_rows} batch={batch} got={g} want={w}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(all(windows, feature = "rust-service"))]
    #[test]
    fn parallel_quantize_batch_activations_matches_serial_bits() {
        let batch = 19_usize;
        let width = 1024_usize;
        let raw_input: Vec<f32> = (0..batch * width)
            .map(|i| (f32::from(u16::try_from((i * 11) % 67).unwrap_or(0)) - 33.0) * 0.0625)
            .collect();
        let q8_data = vec![0_u8; (width / 32) * 34];
        let q4_data = vec![0_u8; (width / 256) * 144];
        let matrices = [
            WeightMatrix {
                input: width,
                output: 1,
                data: WeightSlice::Q8(&q8_data),
            },
            WeightMatrix {
                input: width,
                output: 1,
                data: WeightSlice::Q4K(&q4_data),
            },
        ];
        let (_, seq_q8, seq_qk) =
            super::quantize_batch_activations(matrices, &raw_input, batch, width, 1);
        for workers in [8_usize, 4, 2] {
            let (_, par_q8, par_qk) =
                super::quantize_batch_activations(matrices, &raw_input, batch, width, workers);
            assert_eq!(par_q8.len(), seq_q8.len());
            for (a, b) in par_q8.iter().zip(&seq_q8) {
                assert_eq!(a.d.to_bits(), b.d.to_bits());
                assert_eq!(a.qs, b.qs);
            }
            assert_eq!(par_qk.len(), seq_qk.len());
            for (a, b) in par_qk.iter().zip(&seq_qk) {
                assert_eq!(a.d.to_bits(), b.d.to_bits());
                assert_eq!(a.qs, b.qs);
                assert_eq!(a.bsums, b.bsums);
            }
        }

        // Calling inside an active row_workers scope falls back cleanly without deadlock.
        let mut outer = [0.0_f32; 4];
        super::row_workers::run_aligned(&mut outer, 4, 1, &|_, slice| {
            let (_, nested_q8, nested_qk) =
                super::quantize_batch_activations(matrices, &raw_input, batch, width, 4);
            assert_eq!(nested_q8.len(), seq_q8.len());
            for (a, b) in nested_q8.iter().zip(&seq_q8) {
                assert_eq!(a.d.to_bits(), b.d.to_bits());
                assert_eq!(a.qs, b.qs);
            }
            assert_eq!(nested_qk.len(), seq_qk.len());
            for (a, b) in nested_qk.iter().zip(&seq_qk) {
                assert_eq!(a.d.to_bits(), b.d.to_bits());
                assert_eq!(a.qs, b.qs);
                assert_eq!(a.bsums, b.bsums);
            }
            slice.fill(1.0);
        });
        assert_eq!(outer, [1.0_f32; 4]);
    }

    #[cfg(all(windows, feature = "rust-service"))]
    #[test]
    fn repacked_q4_k_single_batch_and_groups_match_raw_q4_k_bits() -> io::Result<()> {
        let input = 512_usize;
        for out_rows in [8_usize, 16, 24] {
            let blocks_per_row = input / 256;
            let mut q4 = vec![0_u8; out_rows * blocks_per_row * 144];
            for (blk_idx, block) in q4.chunks_exact_mut(144).enumerate() {
                block[0..2].copy_from_slice(
                    &(0x2c00_u16 + u16::try_from(blk_idx % 5).unwrap_or(0) * 0x100).to_le_bytes(),
                );
                block[2..4].copy_from_slice(
                    &(0x2800_u16 + u16::try_from(blk_idx % 3).unwrap_or(0) * 0x100).to_le_bytes(),
                );
                for (i, byte) in block[4..16].iter_mut().enumerate() {
                    *byte = u8::try_from((blk_idx * 7 + i * 5 + 3) % 63).unwrap_or(1);
                }
                for (i, byte) in block[16..].iter_mut().enumerate() {
                    *byte = u8::try_from((blk_idx * 17 + i * 11) % 256).unwrap_or(0);
                }
            }
            let repacked = super::quant_kernels::repack_q4_k_8rows(&q4, input, out_rows)
                .ok_or_else(|| io::Error::other("expected aligned Q4_K repack to succeed"))?;
            assert_eq!(
                repacked.len(),
                (out_rows / 8) * blocks_per_row * super::quant_kernels::Q4_K_REPACK8_BLOCK_BYTES
            );

            let wm_raw = WeightMatrix {
                input,
                output: out_rows,
                data: WeightSlice::Q4K(&q4),
            };
            let wm_repack = WeightMatrix {
                input,
                output: out_rows,
                data: WeightSlice::RepackedQ4K8(&repacked),
            };

            let q8_blocks = input / 32;
            let mut q8_data = vec![0_u8; out_rows * q8_blocks * 34];
            for (blk_idx, block) in q8_data.chunks_exact_mut(34).enumerate() {
                block[0..2].copy_from_slice(&0x3555_u16.to_le_bytes());
                for (i, byte) in block[2..].iter_mut().enumerate() {
                    let v =
                        i8::try_from(((blk_idx * 5 + i * 3) % 25).cast_signed() - 12).unwrap_or(0);
                    *byte = v.cast_unsigned();
                }
            }
            let wm_q8 = WeightMatrix {
                input,
                output: out_rows,
                data: WeightSlice::Q8(&q8_data),
            };

            const MAX_BATCH: usize = 19;
            let full_raw_in: Vec<f32> = (0..MAX_BATCH * input)
                .map(|i| (f32::from(u16::try_from((i * 11) % 59).unwrap_or(0)) - 29.0) * 0.03125)
                .collect();
            let mut full_exp_single = Vec::with_capacity(MAX_BATCH * out_rows);
            let mut single_buf = vec![0.0_f32; out_rows];
            for t in 0..MAX_BATCH {
                multiply_single_into(
                    wm_raw,
                    &full_raw_in[t * input..(t + 1) * input],
                    1,
                    &mut single_buf,
                );
                full_exp_single.extend_from_slice(&single_buf);
            }
            let full_exp_bits: Vec<u32> = full_exp_single.iter().map(|v| v.to_bits()).collect();
            for workers in [8_usize, 3, 1] {
                let mut single_repack = Vec::with_capacity(MAX_BATCH * out_rows);
                for t in 0..MAX_BATCH {
                    multiply_single_into(
                        wm_repack,
                        &full_raw_in[t * input..(t + 1) * input],
                        workers,
                        &mut single_buf,
                    );
                    single_repack.extend_from_slice(&single_buf);
                }
                assert_eq!(
                    single_repack
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    full_exp_bits,
                    "repacked GEMV mismatch out={out_rows} workers={workers}"
                );
            }

            let mut scratch = Vec::new();
            for batch in [1_usize, 2, 3, 4, 5, 8, 9, 12, 16, 19] {
                let raw_in = &full_raw_in[..batch * input];
                let exp_bits = &full_exp_bits[..batch * out_rows];
                let mut prepared = PreparedBatch::new(raw_in, batch, input);

                let mut exp_q8 = vec![0.0_f32; batch * out_rows];
                multiply_batch_prepared_into(
                    wm_q8,
                    &mut prepared,
                    raw_in,
                    1,
                    &mut scratch,
                    &mut exp_q8,
                );
                let exp_q8_bits: Vec<u32> = exp_q8.iter().map(|v| v.to_bits()).collect();

                for workers in [8_usize, 3, 1] {
                    scratch.resize(out_rows * batch + 16, f32::NAN);
                    let mut batch_repack = vec![f32::NAN; batch * out_rows];
                    multiply_batch_prepared_into(
                        wm_repack,
                        &mut prepared,
                        raw_in,
                        workers,
                        &mut scratch,
                        &mut batch_repack,
                    );
                    assert_eq!(
                        batch_repack.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        exp_bits,
                        "repacked GEMM mismatch out={out_rows} batch={batch} workers={workers}"
                    );

                    let mut grp_repack = vec![0.0_f32; batch * out_rows];
                    let mut grp_q8 = vec![0.0_f32; batch * out_rows];
                    multiply_batch_group_into(
                        &mut [(wm_q8, &mut grp_q8), (wm_repack, &mut grp_repack)],
                        &mut prepared,
                        raw_in,
                        workers,
                        &mut scratch,
                    );
                    assert_eq!(
                        grp_repack.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        exp_bits,
                        "repacked batch group mismatch out={out_rows} batch={batch} workers={workers}"
                    );
                    assert_eq!(
                        grp_q8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        exp_q8_bits,
                        "repacked batch group Q8 sibling mismatch out={out_rows} batch={batch} workers={workers}"
                    );
                }
            }

            if out_rows >= 16 {
                let raw_in: Vec<f32> = (0..3 * input)
                    .map(|i| (f32::from(u16::try_from(i % 37).unwrap_or(0)) - 18.0) * 0.05)
                    .collect();
                let (caps, _, act_qk) =
                    super::quantize_batch_activations([wm_repack], &raw_in, 3, input, 1);
                let mut full_single = vec![0.0_f32; out_rows];
                super::run_single_rows_repacked_q4_k(
                    caps,
                    &repacked,
                    input,
                    0,
                    &act_qk[..blocks_per_row],
                    &mut full_single,
                );
                let mut sub_single = vec![0.0_f32; 7];
                super::run_single_rows_repacked_q4_k(
                    caps,
                    &repacked,
                    input,
                    3,
                    &act_qk[..blocks_per_row],
                    &mut sub_single,
                );
                assert_eq!(
                    sub_single.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    full_single[3..10]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );

                let mut full_batch = vec![0.0_f32; out_rows * 3];
                super::run_batch_rows_repacked_q4_k(
                    caps,
                    &repacked,
                    input,
                    0,
                    3,
                    &act_qk,
                    &[],
                    0,
                    &mut full_batch,
                );
                let mut sub_batch = vec![0.0_f32; 7 * 3];
                super::run_batch_rows_repacked_q4_k(
                    caps,
                    &repacked,
                    input,
                    3,
                    3,
                    &act_qk,
                    &[],
                    0,
                    &mut sub_batch,
                );
                assert_eq!(
                    sub_batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    full_batch[3 * 3..10 * 3]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn scatter_rows_to_batch_simd_and_parallel_match_scalar_bits() {
        for (output, batch) in [
            (0_usize, 5_usize),
            (5, 0),
            (1, 1),
            (3, 5),
            (5, 3),
            (7, 7),
            (9, 13),
            (1025, 17),
        ] {
            let transposed: Vec<f32> = (0..output * batch)
                .map(|i| {
                    if i % 17 == 0 {
                        -0.0
                    } else {
                        f32::from(u16::try_from((i * 13 + 5) % 401).unwrap_or(0)) * 0.125 - 25.0
                    }
                })
                .collect();
            let mut expected = vec![0.0_f32; batch * output];
            for t in 0..batch {
                for r in 0..output {
                    expected[t * output + r] = transposed[r * batch + t];
                }
            }
            let expected_bits: Vec<u32> = expected.iter().map(|v| v.to_bits()).collect();
            for workers in [4_usize, 2, 1] {
                let mut actual = vec![f32::NAN; batch * output];
                super::scatter_rows_to_batch(&transposed, output, batch, workers, &mut actual);
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected_bits,
                    "scatter mismatch output={output} batch={batch} workers={workers}"
                );
            }
        }
    }

    #[test]
    fn add_residual_batch_and_ensure_finite_simd_match_scalar_and_reject_nonfinite()
    -> io::Result<()> {
        let inv = || io::Error::other("nonfinite");
        for len in 0_usize..=11 {
            let finite_vals: Vec<f32> = (0..len)
                .map(|i| {
                    if i == 0 {
                        -0.0
                    } else if i == len.saturating_sub(1) {
                        f32::MAX
                    } else {
                        f32::from(u16::try_from(i).unwrap_or(0)) * 0.5 - 2.0
                    }
                })
                .collect();
            super::ensure_finite(&finite_vals, inv)?;
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for pos in 0..len {
                    let mut invalid_vals = finite_vals.clone();
                    invalid_vals[pos] = bad;
                    assert!(super::ensure_finite(&invalid_vals, inv).is_err());
                }
            }
        }

        for width in [1_usize, 3, 4, 7, 33] {
            let rows = 5_usize;
            let dst_init: Vec<f32> = (0..rows * width)
                .map(|i| {
                    if i % 9 == 0 {
                        -0.0
                    } else {
                        (f32::from(u16::try_from(i % 29).unwrap_or(0)) - 14.0) * 0.125
                    }
                })
                .collect();
            let add: Vec<f32> = (0..rows * width)
                .map(|i| {
                    if i % 11 == 0 {
                        -0.0
                    } else {
                        (f32::from(u16::try_from((i * 5) % 23).unwrap_or(0)) - 11.0) * 0.0625
                    }
                })
                .collect();
            let expected_bits: Vec<u32> = dst_init
                .iter()
                .zip(&add)
                .map(|(&a, &b)| (a + b).to_bits())
                .collect();
            for workers in [3_usize, 1] {
                let mut actual = dst_init.clone();
                super::add_residual_batch(&mut actual, &add, workers, width, inv)?;
                assert_eq!(
                    actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected_bits,
                    "residual mismatch width={width} workers={workers}"
                );
            }
            let mut overflow_dst = dst_init.clone();
            let mut overflow_add = add.clone();
            overflow_dst[rows * width - 1] = f32::MAX;
            overflow_add[rows * width - 1] = f32::MAX;
            assert!(
                super::add_residual_batch(&mut overflow_dst, &overflow_add, 2, width, inv).is_err()
            );
            let mut nan_add = add;
            nan_add[0] = f32::NAN;
            let mut dst_copy = dst_init;
            assert!(super::add_residual_batch(&mut dst_copy, &nan_add, 2, width, inv).is_err());
            assert!(
                super::add_residual_batch(
                    &mut dst_copy,
                    &nan_add[..rows * width - 1],
                    2,
                    width,
                    inv
                )
                .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn q8_8x_gemm_kblocked_float_channel_major_and_lazy_prepared_batch_bit_exact() {
        // 1) Q8_0 8-row/8x8/8x4/8x2/1x and lazy PreparedBatch zero-quads check.
        for input in [32_usize, 96] {
            let blocks = input / 32;
            for output in [1_usize, 5, 8, 13, 19] {
                let mut q8_data = Vec::with_capacity(output * blocks * 34);
                for r in 0..output {
                    for b in 0..blocks {
                        let scale = if (r + b) % 5 == 0 {
                            -0.025_f32
                        } else {
                            0.015_f32 * f32::from(u8::try_from((r + b) % 11 + 1).unwrap_or(1))
                        };
                        let bits = super::checked_float_to_half(scale).unwrap_or(0);
                        q8_data.extend_from_slice(&bits.to_le_bytes());
                        for k in 0..32 {
                            let q = i8::try_from(
                                isize::try_from((r * 19 + b * 11 + k * 7) % 255).unwrap_or(0) - 127,
                            )
                            .unwrap_or(0);
                            q8_data.push(q.cast_unsigned());
                        }
                    }
                }
                let wm = WeightMatrix {
                    input,
                    output,
                    data: WeightSlice::Q8(&q8_data),
                };
                const MAX_Q8_BATCH: usize = 17;
                let full_raw_in: Vec<f32> = (0..MAX_Q8_BATCH * input)
                    .map(|i| {
                        if i % 23 == 0 {
                            -0.0
                        } else {
                            (f32::from(u16::try_from((i * 13) % 59).unwrap_or(0)) - 29.0) * 0.03125
                        }
                    })
                    .collect();
                let mut full_exp_single = Vec::with_capacity(MAX_Q8_BATCH * output);
                for t in 0..MAX_Q8_BATCH {
                    #[cfg(all(windows, feature = "rust-service"))]
                    let row_buf =
                        scalar_q8_x_q8_reference(wm, &full_raw_in[t * input..(t + 1) * input]);
                    #[cfg(not(all(windows, feature = "rust-service")))]
                    let row_buf =
                        scalar_multiply_reference(wm, &full_raw_in[t * input..(t + 1) * input]);
                    full_exp_single.extend_from_slice(&row_buf);
                }
                let full_exp_bits: Vec<u32> = full_exp_single.iter().map(|v| v.to_bits()).collect();
                for batch in [1_usize, 2, 3, 5, 8, 9, 13, 17] {
                    let raw_in = &full_raw_in[..batch * input];
                    let exp_bits = &full_exp_bits[..batch * output];
                    let mut exp_ch_bits = vec![0_u32; output * batch];
                    for t in 0..batch {
                        for r in 0..output {
                            exp_ch_bits[r * batch + t] = exp_bits[t * output + r];
                        }
                    }

                    for workers in [3_usize, 1] {
                        let mut prepared = PreparedBatch::default();
                        prepared.prepare_meta(batch, input);
                        assert_eq!(prepared.quads_capacity(), 0);
                        let mut scratch = Vec::new();
                        let mut batch_out = vec![f32::NAN; batch * output];
                        multiply_batch_prepared_into(
                            wm,
                            &mut prepared,
                            raw_in,
                            workers,
                            &mut scratch,
                            &mut batch_out,
                        );
                        #[cfg(all(windows, feature = "rust-service"))]
                        assert_eq!(
                            prepared.quads_capacity(),
                            0,
                            "Q8 batch path must not allocate float quads"
                        );
                        assert_eq!(
                            batch_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_bits,
                            "Q8 batch mismatch out={output} batch={batch} input={input} workers={workers}"
                        );

                        prepared.prepare_meta(batch, input);
                        let mut ch_out = vec![f32::NAN; output * batch];
                        super::multiply_batch_channel_major_into(
                            wm,
                            &mut prepared,
                            raw_in,
                            workers,
                            &mut scratch,
                            &mut ch_out,
                        );
                        #[cfg(all(windows, feature = "rust-service"))]
                        assert_eq!(prepared.quads_capacity(), 0);
                        assert_eq!(
                            ch_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_ch_bits,
                            "Q8 channel-major mismatch out={output} batch={batch} workers={workers}"
                        );

                        let mut grp_a = vec![f32::NAN; batch * output];
                        let mut grp_b = vec![f32::NAN; batch * output];
                        prepared.prepare_meta(batch, input);
                        multiply_batch_group_into(
                            &mut [(wm, &mut grp_a), (wm, &mut grp_b)],
                            &mut prepared,
                            raw_in,
                            workers,
                            &mut scratch,
                        );
                        #[cfg(all(windows, feature = "rust-service"))]
                        assert_eq!(prepared.quads_capacity(), 0);
                        assert_eq!(
                            grp_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_bits
                        );
                        assert_eq!(
                            grp_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_bits
                        );
                    }
                }
            }
        }

        // 2) K_BLOCK=512 4x16 Float GEMM, lazy ensure_quads, and Float channel-major layout.
        for input in [5_usize, 64, 65, 131, 513] {
            for output in [3_usize, 9] {
                let weights_f32: Vec<f32> = (0..output * input)
                    .map(|i| {
                        if i % 19 == 0 {
                            -0.0
                        } else {
                            (f32::from(u16::try_from((i * 17) % 43).unwrap_or(0)) - 21.0) * 0.03125
                        }
                    })
                    .collect();
                let wm = WeightMatrix {
                    input,
                    output,
                    data: WeightSlice::Float(&weights_f32),
                };
                const MAX_FLOAT_BATCH: usize = 21;
                let full_raw_in: Vec<f32> = (0..MAX_FLOAT_BATCH * input)
                    .map(|i| {
                        if i % 11 == 0 {
                            -0.0
                        } else {
                            (f32::from(u16::try_from((i * 23) % 53).unwrap_or(0)) - 26.0) * 0.0625
                        }
                    })
                    .collect();
                let mut full_exp = Vec::with_capacity(MAX_FLOAT_BATCH * output);
                for t in 0..MAX_FLOAT_BATCH {
                    full_exp.extend(scalar_multiply_reference(
                        wm,
                        &full_raw_in[t * input..(t + 1) * input],
                    ));
                }
                let full_exp_bits: Vec<u32> = full_exp.iter().map(|v| v.to_bits()).collect();
                for batch in [1_usize, 4, 8, 17, 21] {
                    let raw_in = &full_raw_in[..batch * input];
                    let exp_bits = &full_exp_bits[..batch * output];
                    let mut exp_ch_bits = vec![0_u32; output * batch];
                    for t in 0..batch {
                        for r in 0..output {
                            exp_ch_bits[r * batch + t] = exp_bits[t * output + r];
                        }
                    }

                    for workers in [3_usize, 1] {
                        let mut prepared = PreparedBatch::default();
                        prepared.prepare_meta(batch, input);
                        assert_eq!(prepared.quads_capacity(), 0);
                        let mut scratch = vec![f32::NAN; output * batch.div_ceil(4) * 4 + 8];
                        let mut batch_out = vec![f32::NAN; batch * output];
                        multiply_batch_prepared_into(
                            wm,
                            &mut prepared,
                            raw_in,
                            workers,
                            &mut scratch,
                            &mut batch_out,
                        );
                        assert!(prepared.quads_capacity() >= batch.div_ceil(4) * input);
                        assert_eq!(
                            batch_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_bits,
                            "Float K-blocked mismatch in={input} out={output} batch={batch} workers={workers}"
                        );

                        let mut ch_out = vec![f32::NAN; output * batch];
                        super::multiply_batch_channel_major_into(
                            wm,
                            &mut prepared,
                            raw_in,
                            workers,
                            &mut scratch,
                            &mut ch_out,
                        );
                        assert_eq!(
                            ch_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_ch_bits,
                            "Float channel-major mismatch in={input} out={output} batch={batch} workers={workers}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exp_f32x4_matches_scalar_exp_within_two_ulp_and_exact_zero() {
        use fearless_simd::SimdBase as _;
        let level = super::simd_level();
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
    fn attend_kv_group_2pos_matches_single_position_bit_exact() -> io::Result<()> {
        let inv = || io::Error::other("attn err");
        for gqa_group in [1_usize, 2, 3, 4] {
            for head_dim in [6_usize, 64] {
                for len_a in [1_usize, 3, 4, 5, 19, 35] {
                    let len_b = len_a + 1;
                    let group_elems = gqa_group * head_dim;
                    let q_a: Vec<f32> = (0..group_elems)
                        .map(|i| {
                            (f32::from(u16::try_from((i * 11 + 3) % 29).unwrap_or(0)) - 14.0)
                                * 0.0625
                        })
                        .collect();
                    let q_b: Vec<f32> = (0..group_elems)
                        .map(|i| {
                            (f32::from(u16::try_from((i * 17 + 7) % 31).unwrap_or(0)) - 15.0)
                                * 0.0625
                        })
                        .collect();
                    let keys_hm: Vec<f32> = (0..len_b * head_dim)
                        .map(|i| {
                            (f32::from(u16::try_from((i * 7 + 5) % 23).unwrap_or(0)) - 11.0) * 0.05
                        })
                        .collect();
                    let values_hm: Vec<f32> = (0..len_b * head_dim)
                        .map(|i| {
                            (f32::from(u16::try_from((i * 13 + 1) % 25).unwrap_or(0)) - 12.0)
                                * 0.0625
                        })
                        .collect();
                    let divisor = super::scalar_f32(head_dim).sqrt();

                    let mut exp_a = vec![0.0_f32; group_elems];
                    let mut exp_b = vec![0.0_f32; group_elems];
                    let mut sa_exp = vec![0.0_f32; gqa_group * len_a];
                    let mut sb_exp = vec![0.0_f32; gqa_group * len_b];
                    super::attend_kv_group_f32(
                        &q_a,
                        &keys_hm,
                        &values_hm,
                        len_a,
                        head_dim,
                        0,
                        head_dim,
                        gqa_group,
                        divisor,
                        None,
                        &mut sa_exp,
                        &mut exp_a,
                        inv,
                    )?;
                    super::attend_kv_group_f32(
                        &q_b,
                        &keys_hm,
                        &values_hm,
                        len_b,
                        head_dim,
                        0,
                        head_dim,
                        gqa_group,
                        divisor,
                        None,
                        &mut sb_exp,
                        &mut exp_b,
                        inv,
                    )?;

                    let mut got_a = vec![f32::NAN; group_elems];
                    let mut got_b = vec![f32::NAN; group_elems];
                    let mut sa_got = vec![0.0_f32; gqa_group * len_a];
                    let mut sb_got = vec![0.0_f32; gqa_group * len_b];
                    super::attend_kv_group_2pos_f32(
                        &q_a,
                        &q_b,
                        &keys_hm,
                        &values_hm,
                        len_a,
                        len_b,
                        head_dim,
                        gqa_group,
                        divisor,
                        &mut sa_got,
                        &mut sb_got,
                        &mut got_a,
                        &mut got_b,
                        inv,
                    )?;
                    // Exact 0-ULP parity against scalar sequential mul_add FMA reference, plus
                    // <= 1e-5 max abs diff against non-FMA single-position attend_kv_group_f32.
                    let mut fma_a = vec![0.0_f32; group_elems];
                    let mut fma_b = vec![0.0_f32; group_elems];
                    let attend_pos_fma =
                        |q_grp: &[f32], len: usize, out_grp: &mut [f32]| -> io::Result<()> {
                            for g in 0..gqa_group {
                                let q_h = &q_grp[g * head_dim..(g + 1) * head_dim];
                                let mut sc = vec![0.0_f32; len];
                                for row in 0..len {
                                    sc[row] = super::dot_row_fma_scalar(
                                        q_h,
                                        &keys_hm[row * head_dim..(row + 1) * head_dim],
                                        divisor,
                                    );
                                }
                                super::softmax_scores_test_ref(&mut sc, inv)?;
                                let out_h = &mut out_grp[g * head_dim..(g + 1) * head_dim];
                                out_h.fill(0.0);
                                for row in 0..len {
                                    super::axpy_row_fma_scalar(
                                        out_h,
                                        &values_hm[row * head_dim..(row + 1) * head_dim],
                                        sc[row],
                                    );
                                }
                            }
                            Ok(())
                        };
                    attend_pos_fma(&q_a, len_a, &mut fma_a)?;
                    attend_pos_fma(&q_b, len_b, &mut fma_b)?;
                    assert_eq!(
                        got_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        fma_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "2pos A scalar-FMA mismatch gqa={gqa_group} dim={head_dim} len_a={len_a}"
                    );
                    assert_eq!(
                        got_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        fma_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "2pos B scalar-FMA mismatch gqa={gqa_group} dim={head_dim} len_a={len_a}"
                    );
                    let max_diff_a = got_a
                        .iter()
                        .zip(&exp_a)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    let max_diff_b = got_b
                        .iter()
                        .zip(&exp_b)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_diff_a <= 1e-5 && max_diff_b <= 1e-5,
                        "2pos non-FMA drift exceeded 1e-5: a={max_diff_a} b={max_diff_b}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn argmax_finite_f32_preserves_lowest_index_ties_and_rejects_nonfinite() {
        assert_eq!(super::argmax_finite_f32(&[]), None);
        assert_eq!(super::argmax_finite_f32(&[-0.0, 0.0]), Some(0));
        assert_eq!(super::argmax_finite_f32(&[-f32::MAX; 7]), Some(0));
        for len in 1_usize..=19 {
            for pos in 0..len {
                let mut v = vec![-1.0_f32; len];
                v[pos] = 5.0;
                if pos + 3 < len {
                    v[pos + 3] = 5.0;
                }
                assert_eq!(super::argmax_finite_f32(&v), Some(pos));
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut bad_v = v.clone();
                    bad_v[pos] = bad;
                    assert_eq!(super::argmax_finite_f32(&bad_v), None);
                }
            }
        }
        let mut large = vec![-3.0_f32; 1029];
        large[511] = 9.0;
        large[1028] = 9.0;
        assert_eq!(super::argmax_finite_f32(&large), Some(511));
        large[1028] = f32::NAN;
        assert_eq!(super::argmax_finite_f32(&large), None);
    }

    #[test]
    fn scatter_group_to_batch_fuses_bias_and_detects_nonfinite() {
        let outputs = [5_usize, 0, 1025];
        let batch = 29_usize;
        let t0: Vec<f32> = (0..outputs[0] * batch)
            .map(|i| f32::from(u16::try_from(i % 23).unwrap_or(0)) * 0.25 - 2.0)
            .collect();
        let t1: Vec<f32> = (0..outputs[2] * batch)
            .map(|i| f32::from(u16::try_from((i * 7) % 31).unwrap_or(0)) * 0.125 - 1.5)
            .collect();
        let b0: Vec<f32> = (0..outputs[0])
            .map(|i| f32::from(u16::try_from(i).unwrap_or(0)) * 0.5)
            .collect();
        let b1: Vec<f32> = (0..outputs[2])
            .map(|i| f32::from(u16::try_from(i % 13).unwrap_or(0)) * 0.25)
            .collect();
        let mut combined = Vec::with_capacity((outputs[0] + outputs[2]) * batch);
        combined.extend_from_slice(&t0);
        combined.extend_from_slice(&t1);
        let mut out0 = vec![0.0_f32; batch * outputs[0]];
        let mut out1 = vec![0.0_f32; batch * outputs[2]];
        let ok = super::scatter_group_to_batch(
            &combined,
            &[0, outputs[0], outputs[0]],
            batch,
            &outputs,
            &[Some(&b0), None, Some(&b1)],
            batch,
            4,
            &mut [&mut out0, &mut [], &mut out1],
        );
        assert!(ok);
        for t in 0..batch {
            for r in 0..outputs[0] {
                assert_eq!(
                    out0[t * outputs[0] + r].to_bits(),
                    (t0[r * batch + t] + b0[r]).to_bits()
                );
            }
            for r in 0..outputs[2] {
                assert_eq!(
                    out1[t * outputs[2] + r].to_bits(),
                    (t1[r * batch + t] + b1[r]).to_bits()
                );
            }
        }
        combined[outputs[0] * batch + 13] = f32::NAN;
        assert!(!super::scatter_group_to_batch(
            &combined,
            &[0, outputs[0], outputs[0]],
            batch,
            &outputs,
            &[Some(&b0), None, Some(&b1)],
            batch,
            4,
            &mut [&mut out0, &mut [], &mut out1],
        ));
    }

    #[test]
    fn multiply_single_argmax_matches_full_logits_and_lowest_index_ties() {
        let input = 64_usize;
        for output in [11_usize, 255, 256, 521, 1032] {
            let mut weights_f32 = vec![0.0_f32; output * input];
            let winner = (output / 3).min(output - 1);
            let tie = (output * 2 / 3).min(output - 1);
            for r in 0..output {
                let val = if r == winner || r == tie {
                    2.0
                } else {
                    (f32::from(u16::try_from(r % 17).unwrap_or(0)) - 8.0) * 0.125
                };
                weights_f32[r * input] = val;
            }
            let wm_f32 = WeightMatrix {
                input,
                output,
                data: WeightSlice::Float(&weights_f32),
            };
            let act: Vec<f32> = (0..input)
                .map(|i| if i == 0 { 1.0 } else { 0.05 })
                .collect();
            let mut logits = vec![0.0_f32; output];
            multiply_single_into(wm_f32, &act, 4, &mut logits);
            let expected = super::argmax_finite_f32(&logits);
            for workers in [8_usize, 3, 1] {
                assert_eq!(
                    super::multiply_single_argmax(wm_f32, &act, workers),
                    expected
                );
            }

            // Overflow/nonfinite row must reject even if smaller than winner.
            let mut bad_f32 = weights_f32;
            bad_f32[(output - 1) * input] = f32::INFINITY;
            let wm_bad = WeightMatrix {
                input,
                output,
                data: WeightSlice::Float(&bad_f32),
            };
            assert_eq!(super::multiply_single_argmax(wm_bad, &act, 4), None);

            // Q8_0 parallel argmax parity vs multiply_single_into + argmax_finite_f32.
            let blocks = input / 32;
            let mut q8_data = vec![0_u8; output * blocks * 34];
            for (blk_idx, block) in q8_data.chunks_exact_mut(34).enumerate() {
                block[0..2].copy_from_slice(&0x3555_u16.to_le_bytes());
                for (q_idx, byte) in block[2..].iter_mut().enumerate() {
                    let v = i8::try_from(((blk_idx * 13 + q_idx * 7) % 101).cast_signed() - 50)
                        .unwrap_or(0);
                    *byte = v.cast_unsigned();
                }
            }
            let wm_q8 = WeightMatrix {
                input,
                output,
                data: WeightSlice::Q8(&q8_data),
            };
            multiply_single_into(wm_q8, &act, 4, &mut logits);
            let expected_q8 = super::argmax_finite_f32(&logits);
            for workers in [8_usize, 3, 1] {
                assert_eq!(
                    super::multiply_single_argmax(wm_q8, &act, workers),
                    expected_q8
                );
            }
        }
    }

    #[cfg(all(windows, feature = "rust-service"))]
    #[test]
    fn repacked_q8_0_8_matches_raw_q8_0_decode_prefill_and_argmax_bit_exact() -> io::Result<()> {
        let input = 256_usize;
        let blocks_per_row = input / 32;
        let edge_scales: [u16; 8] = [
            0x0001, 0x8001, 0x0000, 0x8000, 0x3555, 0xb666, 0x3c00, 0xbc00,
        ];
        for out_rows in [8_usize, 16, 24, 520, 1032] {
            let mut q8_raw = vec![0_u8; out_rows * blocks_per_row * 34];
            for (blk_idx, block) in q8_raw.chunks_exact_mut(34).enumerate() {
                let scale_bits = edge_scales[blk_idx % edge_scales.len()];
                block[0..2].copy_from_slice(&scale_bits.to_le_bytes());
                for (i, byte) in block[2..].iter_mut().enumerate() {
                    let v =
                        i8::try_from(((blk_idx * 7 + i * 5) % 99).cast_signed() - 49).unwrap_or(0);
                    *byte = v.cast_unsigned();
                }
            }
            let repacked = super::quant_kernels::repack_q8_0_8rows(&q8_raw, input, out_rows)
                .ok_or_else(|| io::Error::other("expected aligned Q8_0 repack to succeed"))?;
            assert_eq!(
                repacked.len(),
                (out_rows / 8) * blocks_per_row * super::quant_kernels::REPACKED_Q8_0_8_BLOCK_BYTES
            );

            let wm_raw = WeightMatrix {
                input,
                output: out_rows,
                data: WeightSlice::Q8(&q8_raw),
            };
            let wm_repack = WeightMatrix {
                input,
                output: out_rows,
                data: WeightSlice::RepackedQ8_0_8(&repacked),
            };

            let act_single: Vec<f32> = (0..input)
                .map(|i| (f32::from(u16::try_from((i * 13) % 61).unwrap_or(0)) - 30.0) * 0.03125)
                .collect();
            let mut exp_single = vec![0.0_f32; out_rows];
            multiply_single_into(wm_raw, &act_single, 1, &mut exp_single);
            let exp_single_bits: Vec<u32> = exp_single.iter().map(|v| v.to_bits()).collect();
            let exp_argmax = super::argmax_finite_f32(&exp_single);

            for workers in [8_usize, 3, 1] {
                let mut got_raw = vec![0.0_f32; out_rows];
                let mut got_repack = vec![0.0_f32; out_rows];
                multiply_single_into(wm_raw, &act_single, workers, &mut got_raw);
                multiply_single_into(wm_repack, &act_single, workers, &mut got_repack);
                assert_eq!(
                    got_raw.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    exp_single_bits,
                    "raw Q8_0 decode parity out={out_rows} workers={workers}"
                );
                assert_eq!(
                    got_repack.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    exp_single_bits,
                    "RepackedQ8_0_8 decode parity out={out_rows} workers={workers}"
                );
                assert_eq!(
                    super::multiply_single_argmax(wm_raw, &act_single, workers),
                    exp_argmax,
                    "raw Q8_0 argmax parity out={out_rows} workers={workers}"
                );
                assert_eq!(
                    super::multiply_single_argmax(wm_repack, &act_single, workers),
                    exp_argmax,
                    "RepackedQ8_0_8 argmax parity out={out_rows} workers={workers}"
                );
            }

            if out_rows <= 24 {
                let bias: Vec<f32> = (0..out_rows)
                    .map(|r| (f32::from(u16::try_from(r % 11).unwrap_or(0)) - 5.0) * 0.125)
                    .collect();
                for batch in [1_usize, 2, 4, 8, 9, 17, 19] {
                    let raw_in: Vec<f32> = (0..batch * input)
                        .map(|i| {
                            (f32::from(u16::try_from((i * 11) % 59).unwrap_or(0)) - 29.0) * 0.03125
                        })
                        .collect();
                    let mut prep_raw = PreparedBatch::new(&raw_in, batch, input);
                    let mut prep_rep = PreparedBatch::new(&raw_in, batch, input);

                    let mut scratch = Vec::new();
                    let mut exp_batch = vec![0.0_f32; batch * out_rows];
                    assert!(super::multiply_batch_prepared_biased_into(
                        wm_raw,
                        &mut prep_raw,
                        &raw_in,
                        Some(&bias),
                        1,
                        &mut scratch,
                        &mut exp_batch,
                    ));
                    let exp_bits: Vec<u32> = exp_batch.iter().map(|v| v.to_bits()).collect();

                    for workers in [8_usize, 3, 1] {
                        let mut got_batch = vec![0.0_f32; batch * out_rows];
                        assert!(super::multiply_batch_prepared_biased_into(
                            wm_repack,
                            &mut prep_rep,
                            &raw_in,
                            Some(&bias),
                            workers,
                            &mut scratch,
                            &mut got_batch,
                        ));
                        assert_eq!(
                            got_batch.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_bits,
                            "RepackedQ8_0_8 prefill parity out={out_rows} batch={batch} workers={workers}"
                        );

                        // Also check grouped prefill path (RowMajorBand) without bias and with bias.
                        let mut grp_a = vec![0.0_f32; batch * out_rows];
                        let mut grp_b = vec![0.0_f32; batch * out_rows];
                        multiply_batch_group_into(
                            &mut [(wm_repack, &mut grp_a), (wm_raw, &mut grp_b)],
                            &mut prep_rep,
                            &raw_in,
                            workers,
                            &mut scratch,
                        );
                        assert_eq!(
                            grp_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            grp_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "RepackedQ8_0_8 vs raw Q8_0 group parity out={out_rows} batch={batch} workers={workers}"
                        );
                        assert!(super::multiply_batch_group_biased_into(
                            &mut [
                                (wm_repack, Some(bias.as_slice()), &mut grp_a),
                                (wm_raw, Some(bias.as_slice()), &mut grp_b),
                            ],
                            &mut prep_rep,
                            &raw_in,
                            workers,
                            &mut scratch,
                        ));
                        assert_eq!(
                            grp_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_bits,
                            "RepackedQ8_0_8 biased group A parity out={out_rows} batch={batch} workers={workers}"
                        );
                        assert_eq!(
                            grp_b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp_bits,
                            "raw Q8_0 biased group B parity out={out_rows} batch={batch} workers={workers}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(all(windows, feature = "rust-service"))]
    #[test]
    fn multiply_batch_group_bucket_partition_balances_x1_x2_qkv_zero_ulp() -> io::Result<()> {
        // 1. Check bucket partition spread <= row_align on X1 (10) & X2 (16) decoder & encoder QKV.
        for (outputs, row_align) in [
            (&[2048_usize, 1024, 1024][..], 8_usize),
            (&[1024_usize, 1024, 1024][..], 8_usize),
            (&[20_usize, 12, 28][..], 8_usize),
            (&[0_usize, 16, 8][..], 8_usize),
        ] {
            for workers in [10_usize, 16] {
                let (target_workers, plans) =
                    super::plan_group_band_buckets(outputs, row_align, workers);
                assert!(target_workers <= workers);
                assert!(target_workers > 0);
                assert_eq!(plans.len(), outputs.len());

                let mut worker_rows = vec![0_usize; target_workers];
                for (&expected_out, plan) in outputs.iter().zip(&plans) {
                    let sum: usize = plan.cols.iter().sum();
                    assert_eq!(sum, expected_out);
                    assert_eq!(plan.cols.len(), plan.workers.len());
                    let mut offset = 0_usize;
                    for (&band_rows, &w_idx) in plan.cols.iter().zip(&plan.workers) {
                        assert!(band_rows > 0);
                        assert!(offset.is_multiple_of(row_align));
                        worker_rows[w_idx] += band_rows;
                        offset += band_rows;
                    }
                }
                let min_rows = worker_rows.iter().copied().min().unwrap_or(0);
                let max_rows = worker_rows.iter().copied().max().unwrap_or(0);
                assert!(
                    max_rows - min_rows <= row_align,
                    "imbalanced buckets for outputs={outputs:?} workers={workers}: min={min_rows} max={max_rows} align={row_align}"
                );
            }
        }

        // 2. End-to-end 0-ULP parity on X1/X2 QKV shapes ([2048, 1024, 1024] & [1024, 1024, 1024]).
        let input = 256_usize;
        let blocks_per_row = input / 32;
        let make_q8_repacked = |out_rows: usize, seed: usize| -> Vec<u8> {
            let mut raw = vec![0_u8; out_rows * blocks_per_row * 34];
            for (blk_idx, block) in raw.chunks_exact_mut(34).enumerate() {
                let scale_bits =
                    0x3500_u16.wrapping_add(u16::try_from((blk_idx + seed) % 9).unwrap_or(0));
                block[0..2].copy_from_slice(&scale_bits.to_le_bytes());
                for (i, byte) in block[2..].iter_mut().enumerate() {
                    let v = i8::try_from(((blk_idx * 3 + seed + i * 5) % 41).cast_signed() - 20)
                        .unwrap_or(0);
                    *byte = v.cast_unsigned();
                }
            }
            super::quant_kernels::repack_q8_0_8rows(&raw, input, out_rows).unwrap_or_default()
        };

        for shape in [[2048_usize, 1024, 1024], [1024_usize, 1024, 1024]] {
            let w0 = make_q8_repacked(shape[0], 1);
            let w1 = make_q8_repacked(shape[1], 2);
            let w2 = make_q8_repacked(shape[2], 3);
            let m0 = WeightMatrix {
                input,
                output: shape[0],
                data: WeightSlice::RepackedQ8_0_8(&w0),
            };
            let m1 = WeightMatrix {
                input,
                output: shape[1],
                data: WeightSlice::RepackedQ8_0_8(&w1),
            };
            let m2 = WeightMatrix {
                input,
                output: shape[2],
                data: WeightSlice::RepackedQ8_0_8(&w2),
            };
            let b0: Vec<f32> = (0..shape[0])
                .map(|r| (f32::from(u16::try_from(r % 13).unwrap_or(0)) - 6.0) * 0.0625)
                .collect();
            let b1: Vec<f32> = (0..shape[1])
                .map(|r| (f32::from(u16::try_from(r % 11).unwrap_or(0)) - 5.0) * 0.0625)
                .collect();
            let b2: Vec<f32> = (0..shape[2])
                .map(|r| (f32::from(u16::try_from(r % 7).unwrap_or(0)) - 3.0) * 0.0625)
                .collect();
            let batch = 9_usize;
            let raw_in: Vec<f32> = (0..batch * input)
                .map(|i| (f32::from(u16::try_from((i * 7) % 53).unwrap_or(0)) - 26.0) * 0.03125)
                .collect();

            let mut scratch = Vec::new();
            let mut ref0 = vec![0.0_f32; batch * shape[0]];
            let mut ref1 = vec![0.0_f32; batch * shape[1]];
            let mut ref2 = vec![0.0_f32; batch * shape[2]];
            let mut prep_ref = PreparedBatch::new(&raw_in, batch, input);
            assert!(super::multiply_batch_prepared_biased_into(
                m0,
                &mut prep_ref,
                &raw_in,
                Some(&b0),
                1,
                &mut scratch,
                &mut ref0,
            ));
            assert!(super::multiply_batch_prepared_biased_into(
                m1,
                &mut prep_ref,
                &raw_in,
                Some(&b1),
                1,
                &mut scratch,
                &mut ref1,
            ));
            assert!(super::multiply_batch_prepared_biased_into(
                m2,
                &mut prep_ref,
                &raw_in,
                Some(&b2),
                1,
                &mut scratch,
                &mut ref2,
            ));

            for workers in [10_usize, 16] {
                let mut got0 = vec![0.0_f32; batch * shape[0]];
                let mut got1 = vec![0.0_f32; batch * shape[1]];
                let mut got2 = vec![0.0_f32; batch * shape[2]];
                let mut prep = PreparedBatch::new(&raw_in, batch, input);
                assert!(super::multiply_batch_group_biased_into(
                    &mut [
                        (m0, Some(b0.as_slice()), &mut got0),
                        (m1, Some(b1.as_slice()), &mut got1),
                        (m2, Some(b2.as_slice()), &mut got2),
                    ],
                    &mut prep,
                    &raw_in,
                    workers,
                    &mut scratch,
                ));
                assert_eq!(
                    got0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "QKV target 0 0-ULP mismatch shape={shape:?} workers={workers}"
                );
                assert_eq!(
                    got1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "QKV target 1 0-ULP mismatch shape={shape:?} workers={workers}"
                );
                assert_eq!(
                    got2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ref2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "QKV target 2 0-ULP mismatch shape={shape:?} workers={workers}"
                );
            }
        }
        Ok(())
    }

    #[cfg(all(windows, feature = "rust-service"))]
    #[test]
    fn reduce_argmax_parallel_16_row_align_consistent_across_workers() -> io::Result<()> {
        let input = 64_usize;
        let blocks_per_row = input / 32;
        for out_rows in [272_usize, 304, 512, 1024] {
            let mut raw = vec![0_u8; out_rows * blocks_per_row * 34];
            let winner = out_rows / 4 + 3;
            let tie = out_rows * 3 / 4 + 7;
            for r in 0..out_rows {
                for b in 0..blocks_per_row {
                    let off = (r * blocks_per_row + b) * 34;
                    raw[off..off + 2].copy_from_slice(&0x3800_u16.to_le_bytes());
                    let q_val: i8 = if r == winner || r == tie {
                        30
                    } else {
                        i8::try_from(((r * 5 + b * 7) % 31).cast_signed() - 15).unwrap_or(0)
                    };
                    for byte in &mut raw[off + 2..off + 34] {
                        *byte = q_val.cast_unsigned();
                    }
                }
            }
            let repacked =
                super::quant_kernels::repack_q8_0_8rows(&raw, input, out_rows).unwrap_or_default();
            assert_eq!(
                repacked.len(),
                (out_rows / 8) * blocks_per_row * super::quant_kernels::REPACKED_Q8_0_8_BLOCK_BYTES
            );
            let wm_raw = WeightMatrix {
                input,
                output: out_rows,
                data: WeightSlice::Q8(&raw),
            };
            let wm_repack = WeightMatrix {
                input,
                output: out_rows,
                data: WeightSlice::RepackedQ8_0_8(&repacked),
            };
            let act: Vec<f32> = (0..input)
                .map(|i| (f32::from(u16::try_from((i * 3) % 19).unwrap_or(0)) + 1.0) * 0.0625)
                .collect();

            let mut full_logits = vec![0.0_f32; out_rows];
            multiply_single_into(wm_repack, &act, 1, &mut full_logits);
            let expected_idx = super::argmax_finite_f32(&full_logits);
            assert_eq!(expected_idx, Some(winner));
            let expected_val_bits = expected_idx.map(|idx| full_logits[idx].to_bits());

            for workers in [1_usize, 8, 10, 16] {
                let got_raw = super::multiply_single_argmax(wm_raw, &act, workers);
                let got_repack = super::multiply_single_argmax(wm_repack, &act, workers);
                assert_eq!(
                    got_raw, expected_idx,
                    "raw Q8_0 argmax mismatch out={out_rows} workers={workers}"
                );
                assert_eq!(
                    got_repack, expected_idx,
                    "RepackedQ8_0_8 argmax mismatch out={out_rows} workers={workers}"
                );
                assert_eq!(
                    got_repack.map(|idx| full_logits[idx].to_bits()),
                    expected_val_bits
                );
            }
        }
        Ok(())
    }

    #[cfg(all(windows, feature = "rust-service"))]
    #[test]
    fn strips_into_band_multi_strip_parity_and_nonfinite_propagation() -> io::Result<()> {
        let input = 512_usize;
        let q8_blocks = input / 32;
        let qk_blocks = input / 256;

        let make_q8 = |out_rows: usize| -> Vec<u8> {
            let mut raw = vec![0_u8; out_rows * q8_blocks * 34];
            for (blk_idx, block) in raw.chunks_exact_mut(34).enumerate() {
                let scale_bits =
                    0x3500_u16.wrapping_add(u16::try_from(blk_idx % 11).unwrap_or(0) * 0x40);
                block[0..2].copy_from_slice(&scale_bits.to_le_bytes());
                for (i, byte) in block[2..].iter_mut().enumerate() {
                    let v =
                        i8::try_from(((blk_idx * 7 + i * 5) % 63).cast_signed() - 31).unwrap_or(0);
                    *byte = v.cast_unsigned();
                }
            }
            raw
        };

        let make_q4 = |out_rows: usize| -> Vec<u8> {
            let mut raw = vec![0_u8; out_rows * qk_blocks * 144];
            for (blk_idx, block) in raw.chunks_exact_mut(144).enumerate() {
                block[0..2].copy_from_slice(
                    &(0x2c00_u16 + u16::try_from(blk_idx % 5).unwrap_or(0) * 0x100).to_le_bytes(),
                );
                block[2..4].copy_from_slice(
                    &(0x2800_u16 + u16::try_from(blk_idx % 3).unwrap_or(0) * 0x100).to_le_bytes(),
                );
                for (i, byte) in block[4..16].iter_mut().enumerate() {
                    *byte = u8::try_from((blk_idx * 7 + i * 5 + 3) % 63).unwrap_or(1);
                }
                for (i, byte) in block[16..].iter_mut().enumerate() {
                    *byte = u8::try_from((blk_idx * 17 + i * 11) % 256).unwrap_or(0);
                }
            }
            raw
        };

        let make_q6 = |out_rows: usize| -> Vec<u8> {
            let mut raw = vec![0_u8; out_rows * qk_blocks * 210];
            for (blk_idx, block) in raw.chunks_exact_mut(210).enumerate() {
                for (i, byte) in block[0..128].iter_mut().enumerate() {
                    *byte = u8::try_from((blk_idx * 13 + i * 7) % 256).unwrap_or(0);
                }
                for (i, byte) in block[128..192].iter_mut().enumerate() {
                    *byte = u8::try_from((blk_idx * 19 + i * 11) % 256).unwrap_or(0);
                }
                for (i, byte) in block[192..208].iter_mut().enumerate() {
                    let s =
                        i8::try_from(((blk_idx * 5 + i * 3) % 31).cast_signed() - 15).unwrap_or(0);
                    *byte = s.cast_unsigned();
                }
                let d_bits =
                    0x2e00_u16.wrapping_add(u16::try_from(blk_idx % 7).unwrap_or(0) * 0x80);
                block[208..210].copy_from_slice(&d_bits.to_le_bytes());
            }
            raw
        };

        // 1. Odd out_dim = 29 for Q8/Q6K and aligned out_dim = 32 for RepackedQ8/RepackedQ4K across multi-strip batches.
        let out_odd = 29_usize;
        let q8_odd = make_q8(out_odd);
        let q6_odd = make_q6(out_odd);
        let bias_odd: Vec<f32> = (0..out_odd)
            .map(|r| (f32::from(u16::try_from(r % 13).unwrap_or(0)) - 6.0) * 0.125)
            .collect();

        let out_rep = 32_usize;
        let q8_for_rep = make_q8(out_rep);
        let rep_q8 = super::quant_kernels::repack_q8_0_8rows(&q8_for_rep, input, out_rep)
            .ok_or_else(|| io::Error::other("repack_q8_0_8rows failed"))?;
        let q4_for_rep = make_q4(out_rep);
        let rep_q4 = super::quant_kernels::repack_q4_k_8rows(&q4_for_rep, input, out_rep)
            .ok_or_else(|| io::Error::other("repack_q4_k_8rows failed"))?;
        let bias_rep: Vec<f32> = (0..out_rep)
            .map(|r| (f32::from(u16::try_from(r % 11).unwrap_or(0)) - 5.0) * 0.0625)
            .collect();

        let caps = super::quant_kernels::Arm64QuantCaps::detect();
        if !caps.dotprod {
            return Ok(());
        }

        for batch in [8_usize, 16, 17, 23, 100] {
            let raw_in: Vec<f32> = (0..batch * input)
                .map(|i| {
                    (f32::from(u16::try_from((i * 13 + 7) % 59).unwrap_or(0)) - 29.0) * 0.03125
                })
                .collect();
            let mut scratch = Vec::new();
            let mut prep = PreparedBatch::new(&raw_in, batch, input);

            for (label, wm, bias_opt) in [
                (
                    "q8_odd_biased",
                    WeightMatrix {
                        input,
                        output: out_odd,
                        data: WeightSlice::Q8(&q8_odd),
                    },
                    Some(bias_odd.as_slice()),
                ),
                (
                    "q8_odd_nobias",
                    WeightMatrix {
                        input,
                        output: out_odd,
                        data: WeightSlice::Q8(&q8_odd),
                    },
                    None,
                ),
                (
                    "q6k_odd_biased",
                    WeightMatrix {
                        input,
                        output: out_odd,
                        data: WeightSlice::Q6K(&q6_odd),
                    },
                    Some(bias_odd.as_slice()),
                ),
                (
                    "repacked_q8_biased",
                    WeightMatrix {
                        input,
                        output: out_rep,
                        data: WeightSlice::RepackedQ8_0_8(&rep_q8),
                    },
                    Some(bias_rep.as_slice()),
                ),
                (
                    "repacked_q4k_biased",
                    WeightMatrix {
                        input,
                        output: out_rep,
                        data: WeightSlice::RepackedQ4K8(&rep_q4),
                    },
                    Some(bias_rep.as_slice()),
                ),
            ] {
                let mut ref_out = vec![0.0_f32; batch * wm.output];
                let mut single_row = vec![0.0_f32; wm.output];
                for t in 0..batch {
                    multiply_single_into(
                        wm,
                        &raw_in[t * input..(t + 1) * input],
                        1,
                        &mut single_row,
                    );
                    if let Some(b) = bias_opt {
                        for (dst, (&v, &bv)) in ref_out[t * wm.output..(t + 1) * wm.output]
                            .iter_mut()
                            .zip(single_row.iter().zip(b))
                        {
                            *dst = v + bv;
                        }
                    } else {
                        ref_out[t * wm.output..(t + 1) * wm.output].copy_from_slice(&single_row);
                    }
                }
                let ref_bits: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();

                for workers in [1_usize, 4] {
                    let mut got = vec![0.0_f32; batch * wm.output];
                    assert!(super::multiply_batch_prepared_biased_into(
                        wm,
                        &mut prep,
                        &raw_in,
                        bias_opt,
                        workers,
                        &mut scratch,
                        &mut got,
                    ));
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ref_bits,
                        "{label} batch={batch} workers={workers}"
                    );
                }

                // Unaligned band start row (`start_row = 3`, `rows_here = wm.output - 3`) exercises
                // leading partial strip (`abs_row % 8 != 0`), multi-strip `*_strips_into_band`,
                // tail tokens, and trailing `< 8` rows in one call.
                let mut unaligned_out = vec![0.0_f32; batch * wm.output];
                let mut bands = super::quant_kernels::split_row_major_bands(
                    &mut unaligned_out,
                    batch,
                    wm.output,
                    &[3, wm.output - 3],
                )
                .ok_or_else(|| io::Error::other("split_row_major_bands failed"))?;
                for band in &mut bands {
                    assert!(super::run_band_quant_arm64(
                        caps,
                        wm,
                        batch,
                        bias_opt,
                        &prep.act_q8_0,
                        &prep.act_q8_0_panels8,
                        prep.q8_0_panel_count,
                        &prep.act_q8_k,
                        &prep.act_q8_k_panels8,
                        prep.q8_k_panel_count,
                        band,
                    ));
                }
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

        // 2. Non-finite scale propagation through all 4 `*_strips_into_band` paths.
        let batch_nf = 17_usize;
        let raw_in_nf: Vec<f32> = (0..batch_nf * input)
            .map(|i| (f32::from(u16::try_from((i * 7 + 3) % 41).unwrap_or(0)) - 20.0) * 0.03125)
            .collect();
        let mut prep_nf = PreparedBatch::new(&raw_in_nf, batch_nf, input);
        let mut scratch_nf = Vec::new();

        let mut q8_bad = q8_odd;
        let q8_bad_off = (10 * q8_blocks + 1) * 34;
        q8_bad[q8_bad_off..q8_bad_off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        let mut out_nf = vec![0.0_f32; batch_nf * out_odd];
        assert!(!super::multiply_batch_prepared_biased_into(
            WeightMatrix {
                input,
                output: out_odd,
                data: WeightSlice::Q8(&q8_bad),
            },
            &mut prep_nf,
            &raw_in_nf,
            Some(&bias_odd),
            1,
            &mut scratch_nf,
            &mut out_nf,
        ));

        let mut q6_bad = q6_odd;
        let q6_bad_off = (11 * qk_blocks + 1) * 210 + 208;
        q6_bad[q6_bad_off..q6_bad_off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        assert!(!super::multiply_batch_prepared_biased_into(
            WeightMatrix {
                input,
                output: out_odd,
                data: WeightSlice::Q6K(&q6_bad),
            },
            &mut prep_nf,
            &raw_in_nf,
            Some(&bias_odd),
            1,
            &mut scratch_nf,
            &mut out_nf,
        ));

        let mut rep_q8_bad = rep_q8;
        let rep_q8_off = q8_blocks * super::quant_kernels::REPACKED_Q8_0_8_BLOCK_BYTES + 4;
        rep_q8_bad[rep_q8_off..rep_q8_off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        let mut out_rep_nf = vec![0.0_f32; batch_nf * out_rep];
        assert!(!super::multiply_batch_prepared_biased_into(
            WeightMatrix {
                input,
                output: out_rep,
                data: WeightSlice::RepackedQ8_0_8(&rep_q8_bad),
            },
            &mut prep_nf,
            &raw_in_nf,
            Some(&bias_rep),
            1,
            &mut scratch_nf,
            &mut out_rep_nf,
        ));

        let mut rep_q4_bad = rep_q4;
        let rep_q4_off = qk_blocks * super::quant_kernels::Q4_K_REPACK8_BLOCK_BYTES + 6;
        rep_q4_bad[rep_q4_off..rep_q4_off + 2].copy_from_slice(&0x7e00_u16.to_le_bytes());
        assert!(!super::multiply_batch_prepared_biased_into(
            WeightMatrix {
                input,
                output: out_rep,
                data: WeightSlice::RepackedQ4K8(&rep_q4_bad),
            },
            &mut prep_nf,
            &raw_in_nf,
            Some(&bias_rep),
            1,
            &mut scratch_nf,
            &mut out_rep_nf,
        ));

        Ok(())
    }

    #[test]
    fn matmul_eight_row_aligned_dispatch_matches_single_worker_bits() {
        assert_eq!(super::effective_matmul_row_align(4, 32, 4), 8);
        assert_eq!(super::effective_matmul_row_align(4, 31, 4), 4);
        assert_eq!(super::effective_matmul_row_align(8, 12, 4), 8);
        assert_eq!(super::effective_matmul_row_align(4, 16, 1), 8);

        let input = 256_usize;
        let rows = 37_usize;
        let batch = 3_usize;
        let raw_in: Vec<f32> = (0..batch * input)
            .map(|i| (f32::from(i16::try_from(i % 41).unwrap_or(0)) - 20.0) * 0.03125)
            .collect();
        let bias: Vec<f32> = (0..rows)
            .map(|i| (f32::from(i16::try_from(i % 13).unwrap_or(0)) - 6.0) * 0.0625)
            .collect();

        let float_w: Vec<f32> = (0..rows * input)
            .map(|i| (f32::from(i16::try_from((i * 7) % 53).unwrap_or(0)) - 26.0) * 0.015625)
            .collect();
        let mut q8_w: Vec<u8> = (0..rows * (input / 32) * 34)
            .map(|i| u8::try_from((i * 37 + 13) % 256).unwrap_or(0))
            .collect();
        for (idx, block) in q8_w.chunks_exact_mut(34).enumerate() {
            let scale = [0x3400_u16, 0x3555, 0xb400, 0x3000][idx % 4];
            block[..2].copy_from_slice(&scale.to_le_bytes());
        }
        let mut q4_w: Vec<u8> = (0..rows * (input / 256) * 144)
            .map(|i| u8::try_from((i * 53 + 19) % 256).unwrap_or(0))
            .collect();
        for (idx, block) in q4_w.chunks_exact_mut(144).enumerate() {
            let d = [0x3400_u16, 0x3555, 0x3000, 0x2c00][idx % 4];
            let dmin = [0x2c00_u16, 0x2800, 0x3000, 0x2400][idx % 4];
            block[..2].copy_from_slice(&d.to_le_bytes());
            block[2..4].copy_from_slice(&dmin.to_le_bytes());
        }

        let matrices = [
            WeightMatrix {
                input,
                output: rows,
                data: WeightSlice::Float(&float_w),
            },
            WeightMatrix {
                input,
                output: rows,
                data: WeightSlice::Q8(&q8_w),
            },
            WeightMatrix {
                input,
                output: rows,
                data: WeightSlice::Q4K(&q4_w),
            },
        ];
        let mut scratch = Vec::new();
        for (kind_idx, wm) in matrices.into_iter().enumerate() {
            let mut single_ref = vec![0.0_f32; rows];
            let mut single_par = vec![0.0_f32; rows];
            multiply_single_into(wm, &raw_in[..input], 1, &mut single_ref);
            multiply_single_into(wm, &raw_in[..input], 4, &mut single_par);
            assert_eq!(
                single_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                single_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "single 8-row aligned mismatch kind={kind_idx}"
            );

            let mut batch_ref = vec![0.0_f32; batch * rows];
            let mut batch_par = vec![0.0_f32; batch * rows];
            let mut prep_ref = PreparedBatch::new(&raw_in, batch, input);
            let mut prep_par = PreparedBatch::new(&raw_in, batch, input);
            assert!(super::multiply_batch_prepared_biased_into(
                wm,
                &mut prep_ref,
                &raw_in,
                Some(&bias),
                1,
                &mut scratch,
                &mut batch_ref,
            ));
            assert!(super::multiply_batch_prepared_biased_into(
                wm,
                &mut prep_par,
                &raw_in,
                Some(&bias),
                4,
                &mut scratch,
                &mut batch_par,
            ));
            assert_eq!(
                batch_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                batch_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "batch 8-row aligned mismatch kind={kind_idx}"
            );

            // Sibling group dispatch (two identical-input projections sharing activations).
            let mut g0_ref = vec![0.0_f32; batch * rows];
            let mut g1_ref = vec![0.0_f32; batch * rows];
            let mut g0_par = vec![0.0_f32; batch * rows];
            let mut g1_par = vec![0.0_f32; batch * rows];
            let mut prep_g_ref = PreparedBatch::new(&raw_in, batch, input);
            let mut prep_g_par = PreparedBatch::new(&raw_in, batch, input);
            assert!(super::multiply_batch_group_biased_into(
                &mut [
                    (wm, Some(bias.as_slice()), &mut g0_ref),
                    (wm, Some(bias.as_slice()), &mut g1_ref),
                ],
                &mut prep_g_ref,
                &raw_in,
                1,
                &mut scratch,
            ));
            assert!(super::multiply_batch_group_biased_into(
                &mut [
                    (wm, Some(bias.as_slice()), &mut g0_par),
                    (wm, Some(bias.as_slice()), &mut g1_par),
                ],
                &mut prep_g_par,
                &raw_in,
                4,
                &mut scratch,
            ));
            assert_eq!(
                g0_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                g0_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "group target 0 8-row aligned mismatch kind={kind_idx}"
            );
            assert_eq!(
                g1_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                g1_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "group target 1 8-row aligned mismatch kind={kind_idx}"
            );
        }
    }
}
