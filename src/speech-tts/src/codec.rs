//! Pure-Rust Qwen3-TTS 12 Hz / 48 kHz causal audio codec.
//!
//! Implements both the 24 kHz (`TOKENIZER_HOP_24K = 1920`) and 48 kHz
//! (`takuma104/Qwen3-TTS-Tokenizer-12Hz-48kHz`, `TOKENIZER_HOP_48K = 3840`)
//! causal `ConvNeXt`/`SnakeBeta` decoder pipelines and the `SEANet` +
//! Mimi transformer + RVQ reference encoder.
#![forbid(unsafe_code)]
#![expect(
    clippy::missing_errors_doc,
    reason = "Internal codec and convolution shape checks return io::ErrorKind::InvalidInput."
)]

use std::{cell::RefCell, io};

use bonsai_windows_process::conv_kernels;
use fearless_simd::{Level, dispatch, f32x4, prelude::*};

use crate::{SAMPLE_RATE, SAMPLE_RATE_48K, engine::row_workers, numerics::usize_to_f32};

thread_local! {
    static CONVNEXT_SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
    static MULTI_ACC_SCRATCH: RefCell<Vec<[f32; 16]>> = const { RefCell::new(Vec::new()) };
    static IC_PANEL_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

const CONV_F_PANEL: usize = conv_kernels::F_PANEL_SIZE;
const OC_MULTI_CHUNK: usize = 32;

fn with_multi_acc_scratch<R>(len: usize, f: impl FnOnce(&mut [[f32; 16]]) -> R) -> R {
    MULTI_ACC_SCRATCH.with(|slot| {
        if let Ok(mut buf) = slot.try_borrow_mut() {
            if buf.len() < len {
                buf.resize(len, [0.0_f32; 16]);
            }
            let slice = &mut buf[..len];
            slice.fill([0.0_f32; 16]);
            f(slice)
        } else {
            let mut buf = vec![[0.0_f32; 16]; len];
            f(&mut buf)
        }
    })
}

fn with_ic_panel_scratch_vec<R>(f: impl FnOnce(&mut Vec<f32>) -> R) -> R {
    IC_PANEL_SCRATCH.with(|slot| {
        if let Ok(mut buf) = slot.try_borrow_mut() {
            f(&mut buf)
        } else {
            let mut buf = Vec::new();
            f(&mut buf)
        }
    })
}

fn with_ic_panel_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    with_ic_panel_scratch_vec(|buf| {
        if buf.len() < len {
            buf.resize(len, 0.0_f32);
        }
        f(&mut buf[..len])
    })
}

fn with_convnext_scratch<R>(
    c: usize,
    mid_c: usize,
    f: impl FnOnce(&mut [f32], &mut [f32]) -> R,
) -> R {
    CONVNEXT_SCRATCH.with(|slot| {
        if let Ok(mut bufs) = slot.try_borrow_mut() {
            let (y, mid) = &mut *bufs;
            if y.len() < c {
                y.resize(c, 0.0_f32);
            }
            if mid.len() < mid_c {
                mid.resize(mid_c, 0.0_f32);
            }
            f(&mut y[..c], &mut mid[..mid_c])
        } else {
            let mut y = vec![0.0_f32; c];
            let mut mid = vec![0.0_f32; mid_c];
            f(&mut y, &mut mid)
        }
    })
}

/// Reusable `DacDecoder` frame buffers inside [`CodecDecodeScratch`].
#[derive(Default)]
pub(crate) struct DacDecodeScratch {
    conv_ext: Vec<f32>,
    dac_a: Vec<f32>,
    dac_b: Vec<f32>,
    res_buf: Vec<f32>,
    block_buf: Vec<f32>,
    audio: Vec<f32>,
}

/// Reusable frame-decoding buffers across `RvqDecoder`, `CausalConv1d`,
/// `CausalTransConv1d`, `ConvNeXtBlock`, and `DacDecoder` stages.
#[derive(Default)]
pub struct CodecDecodeScratch {
    rvq_sem_codes: Vec<i32>,
    rvq_aco_codes: Vec<i32>,
    rvq_sum_emb: Vec<f32>,
    pub(crate) rvq_sem_out: Vec<f32>,
    rvq_aco_out: Vec<f32>,
    pub(crate) conv_ext: Vec<f32>,
    pub(crate) trans_carry: Vec<f32>,
    pub(crate) pre_out: Vec<f32>,
    pub(crate) upsample_a: Vec<f32>,
    pub(crate) upsample_b: Vec<f32>,
    pub(crate) latents: Vec<f32>,
    pub(crate) dac: DacDecodeScratch,
}

fn frame_workers(threads: usize, frames: usize, work: usize) -> usize {
    if frames <= 1 || work < 65_536 {
        1
    } else {
        // Preserve the shared Talker/codec team size through 2/4/8-frame
        // stages; fewer jobs may use that team without recreating its workers.
        threads.clamp(1, 18)
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn slice_binop_in_place_simd<S: Simd, const SUB: bool>(simd: S, dst: &mut [f32], src: &[f32]) {
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    let (src_chunks, src_tail) = src.as_chunks::<4>();
    for (d, s) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
        let dv = f32x4::from_slice(simd, d);
        let sv = f32x4::from_slice(simd, s);
        (if SUB { dv - sv } else { dv + sv }).store_slice(d);
    }
    for (d, &s) in dst_tail.iter_mut().zip(src_tail.iter()) {
        if SUB {
            *d -= s;
        } else {
            *d += s;
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn add_slice_in_place_simd<S: Simd>(simd: S, dst: &mut [f32], src: &[f32]) {
    slice_binop_in_place_simd::<S, false>(simd, dst, src);
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn sub_slice_in_place_simd<S: Simd>(simd: S, dst: &mut [f32], src: &[f32]) {
    slice_binop_in_place_simd::<S, true>(simd, dst, src);
}

#[inline]
fn reduce_f32x4<S: Simd>(v: f32x4<S>) -> f32 {
    let mut a = [0.0_f32; 4];
    v.store_slice(&mut a);
    (a[0] + a[2]) + (a[1] + a[3])
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn dot_f32_simd<S: Simd>(simd: S, a: &[f32], b: &[f32], init: f32) -> f32 {
    let zero = f32x4::splat(simd, 0.0);
    let mut acc0 = zero;
    let mut acc1 = zero;
    let (a8, a_rem8) = a.as_chunks::<8>();
    let (b8, b_rem8) = b.as_chunks::<8>();
    for (ac, bc) in a8.iter().zip(b8.iter()) {
        let av0 = f32x4::from_slice(simd, &ac[..4]);
        let bv0 = f32x4::from_slice(simd, &bc[..4]);
        let av1 = f32x4::from_slice(simd, &ac[4..]);
        let bv1 = f32x4::from_slice(simd, &bc[4..]);
        acc0 = av0.mul_add(bv0, acc0);
        acc1 = av1.mul_add(bv1, acc1);
    }
    let (a4, a_tail) = a_rem8.as_chunks::<4>();
    let (b4, b_tail) = b_rem8.as_chunks::<4>();
    for (ac, bc) in a4.iter().zip(b4.iter()) {
        let av = f32x4::from_slice(simd, ac);
        let bv = f32x4::from_slice(simd, bc);
        acc0 = av.mul_add(bv, acc0);
    }
    let mut sum = init + reduce_f32x4(acc0 + acc1);
    for (&av, &bv) in a_tail.iter().zip(b_tail.iter()) {
        sum = av.mul_add(bv, sum);
    }
    sum
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn dot_four_rows_f32_simd<S: Simd>(
    simd: S,
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
    x: &[f32],
    inits: [f32; 4],
) -> [f32; 4] {
    let zero = f32x4::splat(simd, 0.0);
    let mut a0_0 = zero;
    let mut a0_1 = zero;
    let mut a1_0 = zero;
    let mut a1_1 = zero;
    let mut a2_0 = zero;
    let mut a2_1 = zero;
    let mut a3_0 = zero;
    let mut a3_1 = zero;

    let (x8, x_rem8) = x.as_chunks::<8>();
    let (w0_8, w0_rem8) = w0.as_chunks::<8>();
    let (w1_8, w1_rem8) = w1.as_chunks::<8>();
    let (w2_8, w2_rem8) = w2.as_chunks::<8>();
    let (w3_8, w3_rem8) = w3.as_chunks::<8>();

    for (idx, xc) in x8.iter().enumerate() {
        let xv0 = f32x4::from_slice(simd, &xc[..4]);
        let xv1 = f32x4::from_slice(simd, &xc[4..]);

        let r0 = &w0_8[idx];
        a0_0 = f32x4::from_slice(simd, &r0[..4]).mul_add(xv0, a0_0);
        a0_1 = f32x4::from_slice(simd, &r0[4..]).mul_add(xv1, a0_1);

        let r1 = &w1_8[idx];
        a1_0 = f32x4::from_slice(simd, &r1[..4]).mul_add(xv0, a1_0);
        a1_1 = f32x4::from_slice(simd, &r1[4..]).mul_add(xv1, a1_1);

        let r2 = &w2_8[idx];
        a2_0 = f32x4::from_slice(simd, &r2[..4]).mul_add(xv0, a2_0);
        a2_1 = f32x4::from_slice(simd, &r2[4..]).mul_add(xv1, a2_1);

        let r3 = &w3_8[idx];
        a3_0 = f32x4::from_slice(simd, &r3[..4]).mul_add(xv0, a3_0);
        a3_1 = f32x4::from_slice(simd, &r3[4..]).mul_add(xv1, a3_1);
    }

    let (x4, x_tail) = x_rem8.as_chunks::<4>();
    let (w0_4, w0_tail) = w0_rem8.as_chunks::<4>();
    let (w1_4, w1_tail) = w1_rem8.as_chunks::<4>();
    let (w2_4, w2_tail) = w2_rem8.as_chunks::<4>();
    let (w3_4, w3_tail) = w3_rem8.as_chunks::<4>();

    for (idx, xc) in x4.iter().enumerate() {
        let xv = f32x4::from_slice(simd, xc);
        a0_0 = f32x4::from_slice(simd, &w0_4[idx]).mul_add(xv, a0_0);
        a1_0 = f32x4::from_slice(simd, &w1_4[idx]).mul_add(xv, a1_0);
        a2_0 = f32x4::from_slice(simd, &w2_4[idx]).mul_add(xv, a2_0);
        a3_0 = f32x4::from_slice(simd, &w3_4[idx]).mul_add(xv, a3_0);
    }

    let mut s0 = inits[0] + reduce_f32x4(a0_0 + a0_1);
    let mut s1 = inits[1] + reduce_f32x4(a1_0 + a1_1);
    let mut s2 = inits[2] + reduce_f32x4(a2_0 + a2_1);
    let mut s3 = inits[3] + reduce_f32x4(a3_0 + a3_1);

    for (idx, &xv) in x_tail.iter().enumerate() {
        s0 = w0_tail[idx].mul_add(xv, s0);
        s1 = w1_tail[idx].mul_add(xv, s1);
        s2 = w2_tail[idx].mul_add(xv, s2);
        s3 = w3_tail[idx].mul_add(xv, s3);
    }
    [s0, s1, s2, s3]
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn matvec_4rows_simd<S: Simd>(
    simd: S,
    weight: &[f32],
    input: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) {
    let in_c = input.len();
    let (out_quads, out_rem) = out.as_chunks_mut::<4>();
    for (q_idx, quad) in out_quads.iter_mut().enumerate() {
        let o_base = q_idx * 4;
        let w_base = o_base * in_c;
        let inits = bias.map_or([0.0_f32; 4], |b| {
            [b[o_base], b[o_base + 1], b[o_base + 2], b[o_base + 3]]
        });
        *quad = dot_four_rows_f32_simd(
            simd,
            &weight[w_base..w_base + in_c],
            &weight[w_base + in_c..w_base + 2 * in_c],
            &weight[w_base + 2 * in_c..w_base + 3 * in_c],
            &weight[w_base + 3 * in_c..w_base + 4 * in_c],
            input,
            inits,
        );
    }
    let rem_base = out_quads.len() * 4;
    for (r_idx, slot) in out_rem.iter_mut().enumerate() {
        let o = rem_base + r_idx;
        let init = bias.map_or(0.0_f32, |b| b[o]);
        *slot = dot_f32_simd(simd, &weight[o * in_c..(o + 1) * in_c], input, init);
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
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

const CONV_F_TILE: usize = 120;

#[inline]
fn gemm_16oc_ic_tiled(
    w_blk: &[f32],
    input: &[f32],
    first_row: usize,
    f_len: usize,
    in_c: usize,
    acc_tile: &mut [[f32; 16]],
) {
    conv_kernels::gemm_f32_fma_16oc_strided(
        w_blk,
        &input[first_row * in_c..],
        in_c,
        in_c,
        f_len,
        acc_tile,
    );
}

#[inline]
fn conv1d_16oc_tile_acc(
    w_blk: &[f32],
    ext: &[f32],
    (first_frame, f_start, f_len, stride, in_c, kernel, dilation): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    acc_tile: &mut [[f32; 16]],
) {
    let ext_base = (first_frame + f_start) * stride * in_c;
    conv_kernels::conv1d_f32_fma_16oc_strided(
        w_blk,
        &ext[ext_base..],
        in_c,
        kernel,
        stride,
        dilation,
        f_len,
        acc_tile,
    );
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit fused store-epilogue arguments avoid wrapper allocations on the hot path."
)]
#[inline(always)]
fn store_16oc_time_first<S: Simd>(
    simd: S,
    acc: &[[f32; 16]],
    bias_vec: Option<[f32x4<S>; 4]>,
    residual: Option<&[f32]>,
    snake: Option<(&SnakeBetaConsts<S>, [f32x4<S>; 4], [f32x4<S>; 4])>,
    next_snake: Option<(&SnakeBetaConsts<S>, [f32x4<S>; 4], [f32x4<S>; 4])>,
    f: usize,
    num_rows: usize,
    oc_base: usize,
    out: &mut [f32],
    mut next_out: Option<&mut [f32]>,
) {
    for (df, acc_row) in acc.iter().enumerate() {
        let dst_off = (f + df) * num_rows + oc_base;
        let (aq, _) = acc_row.as_chunks::<4>();
        let mut v0 = f32x4::from_slice(simd, &aq[0]);
        let mut v1 = f32x4::from_slice(simd, &aq[1]);
        let mut v2 = f32x4::from_slice(simd, &aq[2]);
        let mut v3 = f32x4::from_slice(simd, &aq[3]);
        if let Some(bv) = bias_vec {
            v0 += bv[0];
            v1 += bv[1];
            v2 += bv[2];
            v3 += bv[3];
        }
        if let Some(res) = residual {
            v0 += f32x4::from_slice(simd, &res[dst_off..dst_off + 4]);
            v1 += f32x4::from_slice(simd, &res[dst_off + 4..dst_off + 8]);
            v2 += f32x4::from_slice(simd, &res[dst_off + 8..dst_off + 12]);
            v3 += f32x4::from_slice(simd, &res[dst_off + 12..dst_off + 16]);
        }
        if let (Some((n_sc, n_as, n_ibs)), Some(n_out)) = (next_snake, next_out.as_deref_mut()) {
            let ys = n_sc.eval_4quads(simd, [v0, v1, v2, v3], n_as, n_ibs);
            let n_dst = &mut n_out[dst_off..dst_off + 16];
            ys[0].store_slice(&mut n_dst[0..4]);
            ys[1].store_slice(&mut n_dst[4..8]);
            ys[2].store_slice(&mut n_dst[8..12]);
            ys[3].store_slice(&mut n_dst[12..16]);
        }
        if let Some((sc, as_, ibs)) = snake {
            let ys = sc.eval_4quads(simd, [v0, v1, v2, v3], as_, ibs);
            v0 = ys[0];
            v1 = ys[1];
            v2 = ys[2];
            v3 = ys[3];
        }
        let dst = &mut out[dst_off..dst_off + 16];
        v0.store_slice(&mut dst[0..4]);
        v1.store_slice(&mut dst[4..8]);
        v2.store_slice(&mut dst[8..12]);
        v3.store_slice(&mut dst[12..16]);
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit fused scatter-epilogue arguments avoid wrapper allocations on the hot path."
)]
#[inline(always)]
fn scatter_16oc_snake_time_first_simd<S: Simd>(
    simd: S,
    sc: &SnakeBetaConsts<S>,
    acc_tile: &[[f32; 16]],
    bias: Option<&[f32]>,
    residual: Option<&[f32]>,
    (a_blk, ib_blk): (&[f32], &[f32]),
    (residual_stride, residual_col, start_row): (usize, usize, usize),
    band: &mut conv_kernels::TimeFirstBand<'_>,
    mut dual_raw_band: Option<&mut conv_kernels::TimeFirstBand<'_>>,
) {
    let bv = bias.map(|b| {
        [
            f32x4::from_slice(simd, &b[0..4]),
            f32x4::from_slice(simd, &b[4..8]),
            f32x4::from_slice(simd, &b[8..12]),
            f32x4::from_slice(simd, &b[12..16]),
        ]
    });
    let as_ = [
        f32x4::from_slice(simd, &a_blk[0..4]),
        f32x4::from_slice(simd, &a_blk[4..8]),
        f32x4::from_slice(simd, &a_blk[8..12]),
        f32x4::from_slice(simd, &a_blk[12..16]),
    ];
    let ibs = [
        f32x4::from_slice(simd, &ib_blk[0..4]),
        f32x4::from_slice(simd, &ib_blk[4..8]),
        f32x4::from_slice(simd, &ib_blk[8..12]),
        f32x4::from_slice(simd, &ib_blk[12..16]),
    ];
    for (df, acc_row) in acc_tile.iter().enumerate() {
        let row = start_row + df;
        let (aq, _) = acc_row.as_chunks::<4>();
        let mut v0 = f32x4::from_slice(simd, &aq[0]);
        let mut v1 = f32x4::from_slice(simd, &aq[1]);
        let mut v2 = f32x4::from_slice(simd, &aq[2]);
        let mut v3 = f32x4::from_slice(simd, &aq[3]);
        if let Some(b) = bv {
            v0 += b[0];
            v1 += b[1];
            v2 += b[2];
            v3 += b[3];
        }
        if let Some(res) = residual {
            let res_row = &res[row * residual_stride + residual_col..][..16];
            v0 += f32x4::from_slice(simd, &res_row[0..4]);
            v1 += f32x4::from_slice(simd, &res_row[4..8]);
            v2 += f32x4::from_slice(simd, &res_row[8..12]);
            v3 += f32x4::from_slice(simd, &res_row[12..16]);
        }
        if let Some(raw_band) = dual_raw_band.as_deref_mut()
            && let Some(raw_dst) = raw_band.row_mut(row)
        {
            v0.store_slice(&mut raw_dst[0..4]);
            v1.store_slice(&mut raw_dst[4..8]);
            v2.store_slice(&mut raw_dst[8..12]);
            v3.store_slice(&mut raw_dst[12..16]);
        }
        let ys = sc.eval_4quads(simd, [v0, v1, v2, v3], as_, ibs);
        let Some(dst) = band.row_mut(row) else {
            return;
        };
        ys[0].store_slice(&mut dst[0..4]);
        ys[1].store_slice(&mut dst[4..8]);
        ys[2].store_slice(&mut dst[8..12]);
        ys[3].store_slice(&mut dst[12..16]);
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn conv1d_tail_oc_frames_acc<S: Simd, const F: usize>(
    simd: S,
    w_blk: &[f32],
    ext: &[f32],
    (first_frame, f, stride, in_c, kernel, dilation, lane_w): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
) -> [[f32; 16]; F] {
    let mut out = [[0.0_f32; 16]; F];
    let f_offs: [usize; F] = core::array::from_fn(|df| (first_frame + f + df) * stride);
    let quads = lane_w / 4;
    let k_stride = in_c * lane_w;

    for qg in 0..quads {
        let lane_off = qg * 4;
        let mut acc = [f32x4::splat(simd, 0.0_f32); F];
        for k in 0..kernel {
            let tap_shift = k * dilation;
            let x_rows: [&[f32]; F] = core::array::from_fn(|df| {
                let off = (f_offs[df] + tap_shift) * in_c;
                &ext[off..off + in_c]
            });
            let w_k = &w_blk[k * k_stride..(k + 1) * k_stride];
            for ic in 0..in_c {
                let wv = f32x4::from_slice(
                    simd,
                    &w_k[ic * lane_w + lane_off..ic * lane_w + lane_off + 4],
                );
                for df in 0..F {
                    acc[df] = f32x4::splat(simd, x_rows[df][ic]).mul_add(wv, acc[df]);
                }
            }
        }
        for df in 0..F {
            acc[df].store_slice(&mut out[df][lane_off..lane_off + 4]);
        }
    }

    for lane in (quads * 4)..lane_w {
        let mut acc = [0.0_f32; F];
        for k in 0..kernel {
            let tap_shift = k * dilation;
            let x_rows: [&[f32]; F] = core::array::from_fn(|df| {
                let off = (f_offs[df] + tap_shift) * in_c;
                &ext[off..off + in_c]
            });
            let w_k = &w_blk[k * k_stride..(k + 1) * k_stride];
            for ic in 0..in_c {
                let wv = w_k[ic * lane_w + lane];
                for df in 0..F {
                    acc[df] = x_rows[df][ic].mul_add(wv, acc[df]);
                }
            }
        }
        for df in 0..F {
            out[df][lane] = acc[df];
        }
    }
    out
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn conv1d_unpacked_row_frames_acc_simd<S: Simd, const F: usize>(
    simd: S,
    w_row: &[f32],
    ext: &[f32],
    (first_frame, f, stride, in_c, kernel, dilation): (usize, usize, usize, usize, usize, usize),
) -> [f32; F] {
    let zero = f32x4::splat(simd, 0.0_f32);
    let mut acc0 = [zero; F];
    let mut acc1 = [zero; F];
    let mut acc2 = [zero; F];
    let mut acc3 = [zero; F];
    let mut tail_acc = [0.0_f32; F];
    let f_offs: [usize; F] = core::array::from_fn(|df| (first_frame + f + df) * stride);
    for k in 0..kernel {
        let tap_shift = k * dilation;
        let x_rows: [&[f32]; F] = core::array::from_fn(|df| {
            let off = (f_offs[df] + tap_shift) * in_c;
            &ext[off..off + in_c]
        });
        let w_k = &w_row[k * in_c..(k + 1) * in_c];
        let (w16, w_rem16) = w_k.as_chunks::<16>();
        for (chunk_idx, wc) in w16.iter().enumerate() {
            let base = chunk_idx * 16;
            let wv0 = f32x4::from_slice(simd, &wc[0..4]);
            let wv1 = f32x4::from_slice(simd, &wc[4..8]);
            let wv2 = f32x4::from_slice(simd, &wc[8..12]);
            let wv3 = f32x4::from_slice(simd, &wc[12..16]);
            for df in 0..F {
                let x = &x_rows[df][base..base + 16];
                acc0[df] = f32x4::from_slice(simd, &x[0..4]).mul_add(wv0, acc0[df]);
                acc1[df] = f32x4::from_slice(simd, &x[4..8]).mul_add(wv1, acc1[df]);
                acc2[df] = f32x4::from_slice(simd, &x[8..12]).mul_add(wv2, acc2[df]);
                acc3[df] = f32x4::from_slice(simd, &x[12..16]).mul_add(wv3, acc3[df]);
            }
        }
        let rem16_base = w16.len() * 16;
        let (w4, w_tail) = w_rem16.as_chunks::<4>();
        for (chunk_idx, wc) in w4.iter().enumerate() {
            let base = rem16_base + chunk_idx * 4;
            let wv = f32x4::from_slice(simd, wc);
            for df in 0..F {
                let xv = f32x4::from_slice(simd, &x_rows[df][base..base + 4]);
                acc0[df] = xv.mul_add(wv, acc0[df]);
            }
        }
        let tail_base = rem16_base + w4.len() * 4;
        for (t_idx, &wv) in w_tail.iter().enumerate() {
            let ic = tail_base + t_idx;
            for df in 0..F {
                tail_acc[df] = x_rows[df][ic].mul_add(wv, tail_acc[df]);
            }
        }
    }
    core::array::from_fn(|df| {
        reduce_f32x4((acc0[df] + acc1[df]) + (acc2[df] + acc3[df])) + tail_acc[df]
    })
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn validate_finite_and_clamp_pcm_simd<S: Simd>(simd: S, audio: &mut [f32]) -> bool {
    let lo = f32x4::splat(simd, -1.0_f32);
    let hi = f32x4::splat(simd, 1.0_f32);
    let inf = f32x4::splat(simd, f32::INFINITY);
    let (chunks16, rem16) = audio.as_chunks_mut::<16>();
    for chunk in chunks16 {
        let v0 = f32x4::from_slice(simd, &chunk[0..4]);
        let v1 = f32x4::from_slice(simd, &chunk[4..8]);
        let v2 = f32x4::from_slice(simd, &chunk[8..12]);
        let v3 = f32x4::from_slice(simd, &chunk[12..16]);
        let finite = v0.abs().simd_lt(inf)
            & v1.abs().simd_lt(inf)
            & v2.abs().simd_lt(inf)
            & v3.abs().simd_lt(inf);
        if !finite.all_true() {
            return false;
        }
        v0.simd_lt(lo)
            .select(lo, hi.simd_lt(v0).select(hi, v0))
            .store_slice(&mut chunk[0..4]);
        v1.simd_lt(lo)
            .select(lo, hi.simd_lt(v1).select(hi, v1))
            .store_slice(&mut chunk[4..8]);
        v2.simd_lt(lo)
            .select(lo, hi.simd_lt(v2).select(hi, v2))
            .store_slice(&mut chunk[8..12]);
        v3.simd_lt(lo)
            .select(lo, hi.simd_lt(v3).select(hi, v3))
            .store_slice(&mut chunk[12..16]);
    }
    let (chunks4, tail) = rem16.as_chunks_mut::<4>();
    for chunk in chunks4 {
        let v = f32x4::from_slice(simd, chunk);
        if !v.abs().simd_lt(inf).all_true() {
            return false;
        }
        v.simd_lt(lo)
            .select(lo, hi.simd_lt(v).select(hi, v))
            .store_slice(chunk);
    }
    for sample in tail {
        if !sample.is_finite() {
            return false;
        }
        *sample = sample.clamp(-1.0_f32, 1.0_f32);
    }
    true
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn bias_vec_16<S: Simd>(
    simd: S,
    bias_rows: Option<&[f32]>,
    oc_base: usize,
) -> Option<[f32x4<S>; 4]> {
    bias_rows.map(|b| {
        [
            f32x4::from_slice(simd, &b[oc_base..oc_base + 4]),
            f32x4::from_slice(simd, &b[oc_base + 4..oc_base + 8]),
            f32x4::from_slice(simd, &b[oc_base + 8..oc_base + 12]),
            f32x4::from_slice(simd, &b[oc_base + 12..oc_base + 16]),
        ]
    })
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn snake_beta_tail_row_simd<S: Simd>(
    simd: S,
    sc: &SnakeBetaConsts<S>,
    row: &mut [f32],
    a: &[f32],
    inv_b: &[f32],
) {
    let (row_q, row_rem) = row.as_chunks_mut::<4>();
    let (a_q, a_rem) = a.as_chunks::<4>();
    let (ib_q, ib_rem) = inv_b.as_chunks::<4>();
    for ((rq, aq), ibq) in row_q.iter_mut().zip(a_q).zip(ib_q) {
        sc.eval_quad_checked(
            simd,
            f32x4::from_slice(simd, rq),
            f32x4::from_slice(simd, aq),
            f32x4::from_slice(simd, ibq),
        )
        .store_slice(rq);
    }
    for ((slot, &a_v), &ib_v) in row_rem.iter_mut().zip(a_rem).zip(ib_rem) {
        *slot = snake_beta_scalar(*slot, a_v, ib_v);
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn snake_16_vecs<'a, S: Simd>(
    simd: S,
    sc: &'a SnakeBetaConsts<S>,
    a: &[f32],
    inv_b: &[f32],
    oc_base: usize,
) -> (&'a SnakeBetaConsts<S>, [f32x4<S>; 4], [f32x4<S>; 4]) {
    let as_ = [
        f32x4::from_slice(simd, &a[oc_base..oc_base + 4]),
        f32x4::from_slice(simd, &a[oc_base + 4..oc_base + 8]),
        f32x4::from_slice(simd, &a[oc_base + 8..oc_base + 12]),
        f32x4::from_slice(simd, &a[oc_base + 12..oc_base + 16]),
    ];
    let ibs = [
        f32x4::from_slice(simd, &inv_b[oc_base..oc_base + 4]),
        f32x4::from_slice(simd, &inv_b[oc_base + 4..oc_base + 8]),
        f32x4::from_slice(simd, &inv_b[oc_base + 8..oc_base + 12]),
        f32x4::from_slice(simd, &inv_b[oc_base + 12..oc_base + 16]),
    ];
    (sc, as_, ibs)
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit tiled convolution arguments avoid wrapper allocations on the hot path."
)]
#[inline(always)]
fn conv1d_16oc_f_tile_time_first_simd<S: Simd>(
    simd: S,
    w_blk: &[f32],
    bias_vec: Option<[f32x4<S>; 4]>,
    residual: Option<&[f32]>,
    snake: Option<(&SnakeBetaConsts<S>, [f32x4<S>; 4], [f32x4<S>; 4])>,
    next_snake: Option<(&SnakeBetaConsts<S>, [f32x4<S>; 4], [f32x4<S>; 4])>,
    ext: &[f32],
    (first_frame, f_start, f_len, stride, in_c, kernel, dilation, num_rows, oc_base): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    out: &mut [f32],
    next_out: Option<&mut [f32]>,
) {
    let mut acc_tile = [[0.0_f32; 16]; CONV_F_TILE];
    conv1d_16oc_tile_acc(
        w_blk,
        ext,
        (first_frame, f_start, f_len, stride, in_c, kernel, dilation),
        &mut acc_tile[..f_len],
    );
    store_16oc_time_first(
        simd,
        &acc_tile[..f_len],
        bias_vec,
        residual,
        snake,
        next_snake,
        f_start,
        num_rows,
        oc_base,
        out,
        next_out,
    );
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit tail-OC convolution arguments avoid wrapper allocations on the hot path."
)]
#[inline(always)]
fn conv1d_tail_oc_f_range_time_first_simd<S: Simd>(
    simd: S,
    w_blk: &[f32],
    bias_rows: Option<&[f32]>,
    residual: Option<&[f32]>,
    snake: Option<(&SnakeBetaConsts<S>, &[f32], &[f32])>,
    next_snake: Option<(&SnakeBetaConsts<S>, &[f32], &[f32])>,
    ext: &[f32],
    (first_frame, f_start, f_end, stride, in_c, kernel, dilation, num_rows, oc_base, lane_w): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    out: &mut [f32],
    mut next_out: Option<&mut [f32]>,
) {
    let mut f = f_start;
    while f + 4 <= f_end {
        let acc = conv1d_tail_oc_frames_acc::<S, 4>(
            simd,
            w_blk,
            ext,
            (first_frame, f, stride, in_c, kernel, dilation, lane_w),
        );
        for (df, acc_row) in acc.iter().enumerate() {
            let dst_off = (f + df) * num_rows + oc_base;
            for lane in 0..lane_w {
                let with_bias = acc_row[lane] + bias_rows.map_or(0.0_f32, |b| b[oc_base + lane]);
                out[dst_off + lane] = residual.map_or(with_bias, |r| with_bias + r[dst_off + lane]);
            }
            if let (Some((n_sc, n_a, n_ib)), Some(n_out)) = (next_snake, next_out.as_deref_mut()) {
                n_out[dst_off..dst_off + lane_w].copy_from_slice(&out[dst_off..dst_off + lane_w]);
                snake_beta_tail_row_simd(
                    simd,
                    n_sc,
                    &mut n_out[dst_off..dst_off + lane_w],
                    &n_a[oc_base..oc_base + lane_w],
                    &n_ib[oc_base..oc_base + lane_w],
                );
            }
            if let Some((sc, a, ib)) = snake {
                snake_beta_tail_row_simd(
                    simd,
                    sc,
                    &mut out[dst_off..dst_off + lane_w],
                    &a[oc_base..oc_base + lane_w],
                    &ib[oc_base..oc_base + lane_w],
                );
            }
        }
        f += 4;
    }
    while f < f_end {
        let [acc_row] = conv1d_tail_oc_frames_acc::<S, 1>(
            simd,
            w_blk,
            ext,
            (first_frame, f, stride, in_c, kernel, dilation, lane_w),
        );
        let dst_off = f * num_rows + oc_base;
        for lane in 0..lane_w {
            let with_bias = acc_row[lane] + bias_rows.map_or(0.0_f32, |b| b[oc_base + lane]);
            out[dst_off + lane] = residual.map_or(with_bias, |r| with_bias + r[dst_off + lane]);
        }
        if let (Some((n_sc, n_a, n_ib)), Some(n_out)) = (next_snake, next_out.as_deref_mut()) {
            n_out[dst_off..dst_off + lane_w].copy_from_slice(&out[dst_off..dst_off + lane_w]);
            snake_beta_tail_row_simd(
                simd,
                n_sc,
                &mut n_out[dst_off..dst_off + lane_w],
                &n_a[oc_base..oc_base + lane_w],
                &n_ib[oc_base..oc_base + lane_w],
            );
        }
        if let Some((sc, a, ib)) = snake {
            snake_beta_tail_row_simd(
                simd,
                sc,
                &mut out[dst_off..dst_off + lane_w],
                &a[oc_base..oc_base + lane_w],
                &ib[oc_base..oc_base + lane_w],
            );
        }
        f += 1;
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit tiled convolution arguments avoid an extra wrapper struct in the SIMD inner loop."
)]
#[inline(always)]
fn conv1d_oc_outer_time_first_simd<S: Simd>(
    simd: S,
    w_packed: &[f32],
    bias_rows: Option<&[f32]>,
    residual: Option<&[f32]>,
    post_snake: Option<(&[f32], &[f32])>,
    next_pre_snake: Option<(&[f32], &[f32])>,
    ext: &[f32],
    (first_frame, num_frames, stride, packed_16): (usize, usize, usize, bool),
    geom: (usize, usize, usize),
    out: &mut [f32],
    mut next_out: Option<&mut [f32]>,
) {
    let (in_c, kernel, dilation) = geom;
    let k_in_c = kernel * in_c;
    let num_rows = w_packed.len() / k_in_c;
    let f_tile = (65_536 / k_in_c.max(1)).clamp(16, 128) & !3;

    if !packed_16 {
        for oc in 0..num_rows {
            let w_row = &w_packed[oc * k_in_c..(oc + 1) * k_in_c];
            let bias_val = bias_rows.map_or(0.0_f32, |b| b[oc]);
            for f_start in (0..num_frames).step_by(f_tile) {
                let f_end = (f_start + f_tile).min(num_frames);
                let mut f = f_start;
                while f + 4 <= f_end {
                    let vals = conv1d_unpacked_row_frames_acc_simd::<S, 4>(
                        simd,
                        w_row,
                        ext,
                        (first_frame, f, stride, in_c, kernel, dilation),
                    );
                    for (df, val) in vals.into_iter().enumerate() {
                        let dst_off = (f + df) * num_rows + oc;
                        let with_bias = val + bias_val;
                        out[dst_off] = residual.map_or(with_bias, |r| with_bias + r[dst_off]);
                    }
                    f += 4;
                }
                while f < f_end {
                    let [val] = conv1d_unpacked_row_frames_acc_simd::<S, 1>(
                        simd,
                        w_row,
                        ext,
                        (first_frame, f, stride, in_c, kernel, dilation),
                    );
                    let dst_off = f * num_rows + oc;
                    let with_bias = val + bias_val;
                    out[dst_off] = residual.map_or(with_bias, |r| with_bias + r[dst_off]);
                    f += 1;
                }
            }
        }
        if let (Some((n_a, n_ib)), Some(n_out)) = (next_pre_snake, next_out.as_deref_mut()) {
            snake_beta_copy_slice_simd(simd, out, n_out, num_rows, n_a, n_ib);
        }
        if let Some((a, ib)) = post_snake {
            snake_beta_slice_simd(simd, out, num_rows, a, ib);
        }
        return;
    }

    let snake_sc = post_snake.map(|_| SnakeBetaConsts::new(simd));
    let snake_ctx = post_snake
        .zip(snake_sc.as_ref())
        .map(|((a, ib), sc)| (sc, a, ib));
    let next_snake_sc = next_pre_snake.map(|_| SnakeBetaConsts::new(simd));
    let next_snake_ctx = next_pre_snake
        .zip(next_snake_sc.as_ref())
        .map(|((a, ib), sc)| (sc, a, ib));
    let oc_blocks = num_rows.div_ceil(16);
    let oc_blocks16 = num_rows / 16;
    let pack_or_large_input = num_frames.saturating_mul(in_c).saturating_mul(4) > 48 * 1024
        || (num_frames >= 2 && stride.saturating_mul(in_c) >= conv_kernels::IC_PANEL_TILE);
    if num_frames >= 2 && oc_blocks16 >= 2 && pack_or_large_input {
        const MAX_HOISTED_PANEL_ELEMS: usize = 131_072;
        let w_blk_stride = k_in_c * 16;
        with_ic_panel_scratch_vec(|panel_scratch| {
            for f_start in (0..num_frames).step_by(CONV_F_PANEL) {
                let f_len = (num_frames - f_start).min(CONV_F_PANEL);
                let ext_base = (first_frame + f_start) * stride * in_c;
                let span_rows = f_len + (kernel - 1) * dilation;
                let hoisted_panel_len = if stride == 1 && in_c > conv_kernels::IC_PANEL_TILE {
                    conv_kernels::ic_panel_total_len(span_rows, in_c)
                        .filter(|&elems| elems <= MAX_HOISTED_PANEL_ELEMS)
                        .and_then(|elems| {
                            if panel_scratch.len() < elems {
                                panel_scratch.resize(elems, 0.0_f32);
                            }
                            conv_kernels::pack_ic_panels(
                                &ext[ext_base..],
                                in_c,
                                in_c,
                                span_rows,
                                panel_scratch,
                            )
                        })
                } else {
                    None
                };
                for oc_chunk_start in (0..oc_blocks16).step_by(OC_MULTI_CHUNK) {
                    let oc_chunk = (oc_blocks16 - oc_chunk_start).min(OC_MULTI_CHUNK);
                    let oc_base0 = oc_chunk_start * 16;
                    let w_slice = &w_packed[oc_base0 * k_in_c..(oc_base0 + oc_chunk * 16) * k_in_c];
                    with_multi_acc_scratch(oc_chunk * f_len, |acc_buf| {
                        if let Some(packed_len) = hoisted_panel_len {
                            let panel = &panel_scratch[..packed_len];
                            for k in 0..kernel {
                                conv_kernels::gemm_f32_fma_multi_16oc_ic_panels(
                                    &w_slice[k * in_c * 16..],
                                    oc_chunk,
                                    w_blk_stride,
                                    panel,
                                    span_rows,
                                    k * dilation,
                                    in_c,
                                    f_len,
                                    acc_buf,
                                    f_len,
                                );
                            }
                        } else {
                            conv_kernels::conv1d_f32_fma_multi_16oc_strided_with_scratch(
                                w_slice,
                                oc_chunk,
                                w_blk_stride,
                                &ext[ext_base..],
                                in_c,
                                kernel,
                                stride,
                                dilation,
                                f_len,
                                acc_buf,
                                f_len,
                                panel_scratch,
                            );
                        }
                        for local_blk in 0..oc_chunk {
                            let oc_base = (oc_chunk_start + local_blk) * 16;
                            let bias_vec = bias_vec_16(simd, bias_rows, oc_base);
                            let snake_16 = snake_ctx
                                .map(|(sc, a, ib)| snake_16_vecs(simd, sc, a, ib, oc_base));
                            let next_snake_16 = next_snake_ctx
                                .map(|(sc, a, ib)| snake_16_vecs(simd, sc, a, ib, oc_base));
                            store_16oc_time_first(
                                simd,
                                &acc_buf[local_blk * f_len..(local_blk + 1) * f_len],
                                bias_vec,
                                residual,
                                snake_16,
                                next_snake_16,
                                f_start,
                                num_rows,
                                oc_base,
                                out,
                                next_out.as_deref_mut(),
                            );
                        }
                    });
                }
                if oc_blocks16 < oc_blocks {
                    let oc_base = oc_blocks16 * 16;
                    let lane_w = num_rows - oc_base;
                    let w_blk = &w_packed[oc_base * k_in_c..(oc_base + lane_w) * k_in_c];
                    conv1d_tail_oc_f_range_time_first_simd(
                        simd,
                        w_blk,
                        bias_rows,
                        residual,
                        snake_ctx,
                        next_snake_ctx,
                        ext,
                        (
                            first_frame,
                            f_start,
                            f_start + f_len,
                            stride,
                            in_c,
                            kernel,
                            dilation,
                            num_rows,
                            oc_base,
                            lane_w,
                        ),
                        out,
                        next_out.as_deref_mut(),
                    );
                }
            }
        });
        return;
    }

    if num_frames.saturating_mul(in_c).saturating_mul(4) > 48 * 1024 {
        for f_start in (0..num_frames).step_by(CONV_F_TILE) {
            let f_len = (num_frames - f_start).min(CONV_F_TILE);
            for oc_blk in 0..oc_blocks {
                let oc_base = oc_blk * 16;
                let lane_w = 16.min(num_rows - oc_base);
                let w_blk = &w_packed[oc_base * k_in_c..(oc_base + lane_w) * k_in_c];
                if lane_w == 16 {
                    let bias_vec = bias_vec_16(simd, bias_rows, oc_base);
                    let snake_16 =
                        snake_ctx.map(|(sc, a, ib)| snake_16_vecs(simd, sc, a, ib, oc_base));
                    let next_snake_16 =
                        next_snake_ctx.map(|(sc, a, ib)| snake_16_vecs(simd, sc, a, ib, oc_base));
                    conv1d_16oc_f_tile_time_first_simd(
                        simd,
                        w_blk,
                        bias_vec,
                        residual,
                        snake_16,
                        next_snake_16,
                        ext,
                        (
                            first_frame,
                            f_start,
                            f_len,
                            stride,
                            in_c,
                            kernel,
                            dilation,
                            num_rows,
                            oc_base,
                        ),
                        out,
                        next_out.as_deref_mut(),
                    );
                } else {
                    conv1d_tail_oc_f_range_time_first_simd(
                        simd,
                        w_blk,
                        bias_rows,
                        residual,
                        snake_ctx,
                        next_snake_ctx,
                        ext,
                        (
                            first_frame,
                            f_start,
                            f_start + f_len,
                            stride,
                            in_c,
                            kernel,
                            dilation,
                            num_rows,
                            oc_base,
                            lane_w,
                        ),
                        out,
                        next_out.as_deref_mut(),
                    );
                }
            }
        }
        return;
    }

    for oc_blk in 0..oc_blocks {
        let oc_base = oc_blk * 16;
        let lane_w = 16.min(num_rows - oc_base);
        let w_blk = &w_packed[oc_base * k_in_c..(oc_base + lane_w) * k_in_c];
        if lane_w == 16 {
            let bias_vec = bias_vec_16(simd, bias_rows, oc_base);
            let snake_16 = snake_ctx.map(|(sc, a, ib)| snake_16_vecs(simd, sc, a, ib, oc_base));
            let next_snake_16 =
                next_snake_ctx.map(|(sc, a, ib)| snake_16_vecs(simd, sc, a, ib, oc_base));
            for f_start in (0..num_frames).step_by(CONV_F_TILE) {
                let f_len = (num_frames - f_start).min(CONV_F_TILE);
                conv1d_16oc_f_tile_time_first_simd(
                    simd,
                    w_blk,
                    bias_vec,
                    residual,
                    snake_16,
                    next_snake_16,
                    ext,
                    (
                        first_frame,
                        f_start,
                        f_len,
                        stride,
                        in_c,
                        kernel,
                        dilation,
                        num_rows,
                        oc_base,
                    ),
                    out,
                    next_out.as_deref_mut(),
                );
            }
        } else {
            for f_start in (0..num_frames).step_by(f_tile) {
                let f_end = (f_start + f_tile).min(num_frames);
                conv1d_tail_oc_f_range_time_first_simd(
                    simd,
                    w_blk,
                    bias_rows,
                    residual,
                    snake_ctx,
                    next_snake_ctx,
                    ext,
                    (
                        first_frame,
                        f_start,
                        f_end,
                        stride,
                        in_c,
                        kernel,
                        dilation,
                        num_rows,
                        oc_base,
                        lane_w,
                    ),
                    out,
                    next_out.as_deref_mut(),
                );
            }
        }
    }
}

struct DualTimeFirstBand<'a> {
    out: conv_kernels::TimeFirstBand<'a>,
    next: Option<conv_kernels::TimeFirstBand<'a>>,
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit fused band scatter arguments avoid wrapper allocations on the hot path."
)]
#[inline(always)]
fn conv1d_oc_bands_multi_simd<S: Simd>(
    simd: S,
    w_packed: &[f32],
    bias_rows: Option<&[f32]>,
    residual: Option<&[f32]>,
    post_snake: Option<&SnakeBeta>,
    next_pre_snake: Option<&SnakeBeta>,
    ext: &[f32],
    (num_frames, stride, total_out_c): (usize, usize, usize),
    (in_c, kernel, dilation): (usize, usize, usize),
    bands: &mut [DualTimeFirstBand<'_>],
) {
    let k_in_c = kernel * in_c;
    let w_blk_stride = k_in_c * 16;
    let snake_sc = post_snake.map(|_| SnakeBetaConsts::new(simd));
    let next_sc = next_pre_snake.map(|_| SnakeBetaConsts::new(simd));
    with_ic_panel_scratch_vec(|panel_scratch| {
        for f_start in (0..num_frames).step_by(CONV_F_PANEL) {
            let f_len = (num_frames - f_start).min(CONV_F_PANEL);
            let ext_base = f_start * stride * in_c;
            for band_chunk in bands.chunks_mut(OC_MULTI_CHUNK) {
                let oc_chunk = band_chunk.len();
                let oc_base0 = band_chunk[0].out.col_start();
                let w_slice = &w_packed[oc_base0 * k_in_c..(oc_base0 + oc_chunk * 16) * k_in_c];
                with_multi_acc_scratch(oc_chunk * f_len, |acc_buf| {
                    conv_kernels::conv1d_f32_fma_multi_16oc_strided_with_scratch(
                        w_slice,
                        oc_chunk,
                        w_blk_stride,
                        &ext[ext_base..],
                        in_c,
                        kernel,
                        stride,
                        dilation,
                        f_len,
                        acc_buf,
                        f_len,
                        panel_scratch,
                    );
                    for (local_blk, band) in band_chunk.iter_mut().enumerate() {
                        let oc_base = band.out.col_start();
                        let bias_blk = bias_rows.map(|b| &b[oc_base..oc_base + 16]);
                        let acc_tile = &acc_buf[local_blk * f_len..(local_blk + 1) * f_len];
                        if let (Some(snake), Some(sc)) = (post_snake, snake_sc.as_ref()) {
                            scatter_16oc_snake_time_first_simd(
                                simd,
                                sc,
                                acc_tile,
                                bias_blk,
                                residual,
                                (
                                    &snake.a[oc_base..oc_base + 16],
                                    &snake.inv_b[oc_base..oc_base + 16],
                                ),
                                (total_out_c, oc_base, f_start),
                                &mut band.out,
                                None,
                            );
                        } else if let (Some(next_snake), Some(n_sc), Some(next_band)) =
                            (next_pre_snake, next_sc.as_ref(), band.next.as_mut())
                        {
                            scatter_16oc_snake_time_first_simd(
                                simd,
                                n_sc,
                                acc_tile,
                                bias_blk,
                                residual,
                                (
                                    &next_snake.a[oc_base..oc_base + 16],
                                    &next_snake.inv_b[oc_base..oc_base + 16],
                                ),
                                (total_out_c, oc_base, f_start),
                                next_band,
                                Some(&mut band.out),
                            );
                        } else {
                            conv_kernels::scatter_16oc_time_first(
                                acc_tile,
                                bias_blk,
                                residual,
                                total_out_c,
                                oc_base,
                                f_start,
                                &mut band.out,
                            );
                        }
                    }
                });
            }
        }
    });
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit band convolution arguments avoid an extra wrapper struct in the SIMD inner loop."
)]
#[inline(always)]
fn conv1d_oc_band_simd<S: Simd>(
    simd: S,
    w_packed: &[f32],
    bias_rows: Option<&[f32]>,
    residual: Option<&[f32]>,
    post_snake: Option<&SnakeBeta>,
    next_pre_snake: Option<&SnakeBeta>,
    ext: &[f32],
    (num_frames, stride, packed_16, total_out_c): (usize, usize, bool, usize),
    geom: (usize, usize, usize),
    band: &mut DualTimeFirstBand<'_>,
) {
    let (in_c, kernel, dilation) = geom;
    let k_in_c = kernel * in_c;
    let oc_base = band.out.col_start();
    let lane_w = band.out.col_len();
    let w_blk = &w_packed[oc_base * k_in_c..(oc_base + lane_w) * k_in_c];

    if !packed_16 {
        for local_oc in 0..lane_w {
            let oc = oc_base + local_oc;
            let w_row = &w_blk[local_oc * k_in_c..(local_oc + 1) * k_in_c];
            let bias_val = bias_rows.map_or(0.0_f32, |b| b[oc]);
            let mut f = 0_usize;
            while f + 4 <= num_frames {
                let vals = conv1d_unpacked_row_frames_acc_simd::<S, 4>(
                    simd,
                    w_row,
                    ext,
                    (0, f, stride, in_c, kernel, dilation),
                );
                for (df, val) in vals.into_iter().enumerate() {
                    let row = f + df;
                    let with_bias = val + bias_val;
                    let out_v =
                        residual.map_or(with_bias, |r| with_bias + r[row * total_out_c + oc]);
                    if let Some(dst) = band.out.row_mut(row) {
                        dst[local_oc] = out_v;
                    }
                    if let Some(nb) = band.next.as_mut()
                        && let Some(ndst) = nb.row_mut(row)
                    {
                        ndst[local_oc] = out_v;
                    }
                }
                f += 4;
            }
            while f < num_frames {
                let [val] = conv1d_unpacked_row_frames_acc_simd::<S, 1>(
                    simd,
                    w_row,
                    ext,
                    (0, f, stride, in_c, kernel, dilation),
                );
                let with_bias = val + bias_val;
                let out_v = residual.map_or(with_bias, |r| with_bias + r[f * total_out_c + oc]);
                if let Some(dst) = band.out.row_mut(f) {
                    dst[local_oc] = out_v;
                }
                if let Some(nb) = band.next.as_mut()
                    && let Some(ndst) = nb.row_mut(f)
                {
                    ndst[local_oc] = out_v;
                }
                f += 1;
            }
        }
        if let (Some(ns), Some(nb)) = (next_pre_snake, band.next.as_mut()) {
            let n_sc = SnakeBetaConsts::new(simd);
            let a_sub = &ns.a[oc_base..oc_base + lane_w];
            let ib_sub = &ns.inv_b[oc_base..oc_base + lane_w];
            for row in 0..num_frames {
                if let Some(ndst) = nb.row_mut(row) {
                    snake_beta_tail_row_simd(simd, &n_sc, ndst, a_sub, ib_sub);
                }
            }
        }
        if let Some(snake) = post_snake {
            let sc = SnakeBetaConsts::new(simd);
            let a_sub = &snake.a[oc_base..oc_base + lane_w];
            let ib_sub = &snake.inv_b[oc_base..oc_base + lane_w];
            for row in 0..num_frames {
                if let Some(dst) = band.out.row_mut(row) {
                    snake_beta_tail_row_simd(simd, &sc, dst, a_sub, ib_sub);
                }
            }
        }
        return;
    }

    let snake_sc = post_snake.map(|_| SnakeBetaConsts::new(simd));
    let next_sc = next_pre_snake.map(|_| SnakeBetaConsts::new(simd));
    if lane_w == 16 {
        let bias_blk = bias_rows.map(|b| &b[oc_base..oc_base + 16]);
        for f_start in (0..num_frames).step_by(CONV_F_TILE) {
            let f_len = (num_frames - f_start).min(CONV_F_TILE);
            let mut acc_tile = [[0.0_f32; 16]; CONV_F_TILE];
            conv1d_16oc_tile_acc(
                w_blk,
                ext,
                (0, f_start, f_len, stride, in_c, kernel, dilation),
                &mut acc_tile[..f_len],
            );
            if let (Some(snake), Some(sc)) = (post_snake, snake_sc.as_ref()) {
                scatter_16oc_snake_time_first_simd(
                    simd,
                    sc,
                    &acc_tile[..f_len],
                    bias_blk,
                    residual,
                    (
                        &snake.a[oc_base..oc_base + 16],
                        &snake.inv_b[oc_base..oc_base + 16],
                    ),
                    (total_out_c, oc_base, f_start),
                    &mut band.out,
                    None,
                );
            } else if let (Some(next_snake), Some(n_sc), Some(next_band)) =
                (next_pre_snake, next_sc.as_ref(), band.next.as_mut())
            {
                scatter_16oc_snake_time_first_simd(
                    simd,
                    n_sc,
                    &acc_tile[..f_len],
                    bias_blk,
                    residual,
                    (
                        &next_snake.a[oc_base..oc_base + 16],
                        &next_snake.inv_b[oc_base..oc_base + 16],
                    ),
                    (total_out_c, oc_base, f_start),
                    next_band,
                    Some(&mut band.out),
                );
            } else {
                conv_kernels::scatter_16oc_time_first(
                    &acc_tile[..f_len],
                    bias_blk,
                    residual,
                    total_out_c,
                    oc_base,
                    f_start,
                    &mut band.out,
                );
            }
        }
    } else {
        let mut f = 0_usize;
        let a_tail = post_snake.map(|s| &s.a[oc_base..oc_base + lane_w]);
        let ib_tail = post_snake.map(|s| &s.inv_b[oc_base..oc_base + lane_w]);
        let next_a_tail = next_pre_snake.map(|s| &s.a[oc_base..oc_base + lane_w]);
        let next_ib_tail = next_pre_snake.map(|s| &s.inv_b[oc_base..oc_base + lane_w]);
        while f + 4 <= num_frames {
            let acc = conv1d_tail_oc_frames_acc::<S, 4>(
                simd,
                w_blk,
                ext,
                (0, f, stride, in_c, kernel, dilation, lane_w),
            );
            for (df, acc_row) in acc.iter().enumerate() {
                let row = f + df;
                let Some(dst) = band.out.row_mut(row) else {
                    continue;
                };
                for lane in 0..lane_w {
                    let with_bias =
                        acc_row[lane] + bias_rows.map_or(0.0_f32, |b| b[oc_base + lane]);
                    dst[lane] = residual.map_or(with_bias, |r| {
                        with_bias + r[row * total_out_c + oc_base + lane]
                    });
                }
                if let (Some(n_sc), Some(na), Some(nib), Some(nb)) = (
                    next_sc.as_ref(),
                    next_a_tail,
                    next_ib_tail,
                    band.next.as_mut(),
                ) && let Some(ndst) = nb.row_mut(row)
                {
                    ndst.copy_from_slice(dst);
                    snake_beta_tail_row_simd(simd, n_sc, ndst, na, nib);
                }
                if let (Some(sc), Some(a), Some(ib)) = (snake_sc.as_ref(), a_tail, ib_tail) {
                    snake_beta_tail_row_simd(simd, sc, dst, a, ib);
                }
            }
            f += 4;
        }
        while f < num_frames {
            let [acc_row] = conv1d_tail_oc_frames_acc::<S, 1>(
                simd,
                w_blk,
                ext,
                (0, f, stride, in_c, kernel, dilation, lane_w),
            );
            if let Some(dst) = band.out.row_mut(f) {
                for lane in 0..lane_w {
                    let with_bias =
                        acc_row[lane] + bias_rows.map_or(0.0_f32, |b| b[oc_base + lane]);
                    dst[lane] = residual.map_or(with_bias, |r| {
                        with_bias + r[f * total_out_c + oc_base + lane]
                    });
                }
                if let (Some(n_sc), Some(na), Some(nib), Some(nb)) = (
                    next_sc.as_ref(),
                    next_a_tail,
                    next_ib_tail,
                    band.next.as_mut(),
                ) && let Some(ndst) = nb.row_mut(f)
                {
                    ndst.copy_from_slice(dst);
                    snake_beta_tail_row_simd(simd, n_sc, ndst, na, nib);
                }
                if let (Some(sc), Some(a), Some(ib)) = (snake_sc.as_ref(), a_tail, ib_tail) {
                    snake_beta_tail_row_simd(simd, sc, dst, a, ib);
                }
            }
            f += 1;
        }
    }
}

#[inline]
const fn trans_conv_phase_taps(kernel: usize, stride: usize, phase: usize) -> usize {
    (kernel - phase).div_ceil(stride)
}

#[inline]
const fn trans_conv_phase_tap_offset(kernel: usize, stride: usize, phase: usize) -> usize {
    let q = kernel / stride;
    let r = kernel % stride;
    phase * q + if phase < r { phase } else { r }
}

#[inline]
fn trans_conv_tile_16oc_band(
    input: &[f32],
    w_tile: &[f32],
    bias_blk: Option<&[f32]>,
    (q_start, q_len, n_taps, in_c, q_origin): (usize, usize, usize, usize, usize),
    band: &mut conv_kernels::TimeFirstBand<'_>,
) {
    let mut acc_tile = [[0.0_f32; 16]; CONV_F_TILE];
    let tap_stride = in_c * 16;

    for tap_idx in 0..n_taps {
        let m = n_taps - 1 - tap_idx;
        let t0 = q_start - m;
        let w_tap = &w_tile[tap_idx * tap_stride..(tap_idx + 1) * tap_stride];
        gemm_16oc_ic_tiled(w_tap, input, t0, q_len, in_c, &mut acc_tile[..q_len]);
    }

    conv_kernels::scatter_16oc_time_first(
        &acc_tile[..q_len],
        bias_blk,
        None,
        0,
        0,
        q_start - q_origin,
        band,
    );
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn trans_conv_frames_tail_oc_band_simd<S: Simd, const F: usize>(
    simd: S,
    input: &[f32],
    w_tile: &[f32],
    bias_blk: Option<&[f32]>,
    (t0_base, n_taps, in_c, lane_w, band_row_base): (usize, usize, usize, usize, usize),
    band: &mut conv_kernels::TimeFirstBand<'_>,
) {
    let tap_stride = in_c * lane_w;
    let quads = lane_w / 4;

    for qg in 0..quads {
        let lane_off = qg * 4;
        let mut acc = [f32x4::splat(simd, 0.0_f32); F];
        for tap_idx in 0..n_taps {
            let m = n_taps - 1 - tap_idx;
            let t0 = t0_base - m;
            let x_rows: [&[f32]; F] =
                core::array::from_fn(|f| &input[(t0 + f) * in_c..(t0 + f + 1) * in_c]);
            let w_tap = &w_tile[tap_idx * tap_stride..(tap_idx + 1) * tap_stride];
            for ic in 0..in_c {
                let wv = f32x4::from_slice(
                    simd,
                    &w_tap[ic * lane_w + lane_off..ic * lane_w + lane_off + 4],
                );
                for f in 0..F {
                    acc[f] = f32x4::splat(simd, x_rows[f][ic]).mul_add(wv, acc[f]);
                }
            }
        }
        if let Some(b) = bias_blk {
            let bv = f32x4::from_slice(simd, &b[lane_off..lane_off + 4]);
            for (f, &acc_v) in acc.iter().enumerate() {
                if let Some(dst) = band.row_mut(band_row_base + f) {
                    (acc_v + bv).store_slice(&mut dst[lane_off..lane_off + 4]);
                }
            }
        } else {
            for (f, &acc_v) in acc.iter().enumerate() {
                if let Some(dst) = band.row_mut(band_row_base + f) {
                    acc_v.store_slice(&mut dst[lane_off..lane_off + 4]);
                }
            }
        }
    }

    for lane in (quads * 4)..lane_w {
        let mut acc = [0.0_f32; F];
        for tap_idx in 0..n_taps {
            let m = n_taps - 1 - tap_idx;
            let t0 = t0_base - m;
            let x_rows: [&[f32]; F] =
                core::array::from_fn(|f| &input[(t0 + f) * in_c..(t0 + f + 1) * in_c]);
            let w_tap = &w_tile[tap_idx * tap_stride..(tap_idx + 1) * tap_stride];
            for ic in 0..in_c {
                let wv = w_tap[ic * lane_w + lane];
                for f in 0..F {
                    acc[f] = x_rows[f][ic].mul_add(wv, acc[f]);
                }
            }
        }
        if let Some(b) = bias_blk {
            let bv = b[lane];
            for (f, &acc_v) in acc.iter().enumerate() {
                if let Some(dst) = band.row_mut(band_row_base + f) {
                    dst[lane] = acc_v + bv;
                }
            }
        } else {
            for (f, &acc_v) in acc.iter().enumerate() {
                if let Some(dst) = band.row_mut(band_row_base + f) {
                    dst[lane] = acc_v;
                }
            }
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn trans_conv_edge_1frame_16oc_simd<S: Simd>(
    simd: S,
    input: &[f32],
    w_tile: &[f32],
    init_carry: Option<&[f32]>,
    bias_blk: Option<&[f32]>,
    (q, frames, n_taps, in_c): (usize, usize, usize, usize),
    dst_row: &mut [f32],
) {
    let mut acc = [init_carry.map_or([0.0_f32; 16], |c| core::array::from_fn(|i| c[i]))];

    let m_hi = q.min(n_taps - 1);
    let m_lo = (q + 1).saturating_sub(frames);
    let tap_start = (n_taps - 1) - m_hi;
    let tap_end = n_taps - m_lo;
    let tap_stride = in_c * 16;

    for tap_idx in tap_start..tap_end {
        let m = n_taps - 1 - tap_idx;
        let t = q - m;
        let w_tap = &w_tile[tap_idx * tap_stride..(tap_idx + 1) * tap_stride];
        gemm_16oc_ic_tiled(w_tap, input, t, 1, in_c, &mut acc);
    }

    let (aq, _) = acc[0].as_chunks::<4>();
    let mut v0 = f32x4::from_slice(simd, &aq[0]);
    let mut v1 = f32x4::from_slice(simd, &aq[1]);
    let mut v2 = f32x4::from_slice(simd, &aq[2]);
    let mut v3 = f32x4::from_slice(simd, &aq[3]);
    if let Some(b) = bias_blk {
        v0 += f32x4::from_slice(simd, &b[0..4]);
        v1 += f32x4::from_slice(simd, &b[4..8]);
        v2 += f32x4::from_slice(simd, &b[8..12]);
        v3 += f32x4::from_slice(simd, &b[12..16]);
    }
    v0.store_slice(&mut dst_row[0..4]);
    v1.store_slice(&mut dst_row[4..8]);
    v2.store_slice(&mut dst_row[8..12]);
    v3.store_slice(&mut dst_row[12..16]);
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn trans_conv_edge_1frame_tail_oc_simd<S: Simd>(
    simd: S,
    input: &[f32],
    w_tile: &[f32],
    init_carry: Option<&[f32]>,
    bias_blk: Option<&[f32]>,
    (q, frames, n_taps, in_c, lane_w): (usize, usize, usize, usize, usize),
    dst_row: &mut [f32],
) {
    let m_hi = q.min(n_taps - 1);
    let m_lo = (q + 1).saturating_sub(frames);
    let tap_start = (n_taps - 1) - m_hi;
    let tap_end = n_taps - m_lo;
    let tap_stride = in_c * lane_w;
    let quads = lane_w / 4;

    for qg in 0..quads {
        let lane_off = qg * 4;
        let mut acc = init_carry.map_or_else(
            || f32x4::splat(simd, 0.0_f32),
            |c| f32x4::from_slice(simd, &c[lane_off..lane_off + 4]),
        );
        for tap_idx in tap_start..tap_end {
            let m = n_taps - 1 - tap_idx;
            let t = q - m;
            let x_row = &input[t * in_c..(t + 1) * in_c];
            let w_tap = &w_tile[tap_idx * tap_stride..(tap_idx + 1) * tap_stride];
            for ic in 0..in_c {
                let wv = f32x4::from_slice(
                    simd,
                    &w_tap[ic * lane_w + lane_off..ic * lane_w + lane_off + 4],
                );
                acc = f32x4::splat(simd, x_row[ic]).mul_add(wv, acc);
            }
        }
        if let Some(b) = bias_blk {
            acc += f32x4::from_slice(simd, &b[lane_off..lane_off + 4]);
        }
        acc.store_slice(&mut dst_row[lane_off..lane_off + 4]);
    }

    for lane in (quads * 4)..lane_w {
        let mut acc = init_carry.map_or(0.0_f32, |c| c[lane]);
        for tap_idx in tap_start..tap_end {
            let m = n_taps - 1 - tap_idx;
            let t = q - m;
            let x_row = &input[t * in_c..(t + 1) * in_c];
            let w_tap = &w_tile[tap_idx * tap_stride..(tap_idx + 1) * tap_stride];
            for ic in 0..in_c {
                acc = x_row[ic].mul_add(w_tap[ic * lane_w + lane], acc);
            }
        }
        if let Some(b) = bias_blk {
            acc += b[lane];
        }
        dst_row[lane] = acc;
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit range and hoisted panel arguments avoid extra allocations on the hot path."
)]
#[inline(always)]
fn trans_conv_run_q_range_simd<S: Simd>(
    simd: S,
    input: &[f32],
    packed_panels: Option<&[f32]>,
    carry: &[f32],
    w_tile: &[f32],
    bias_blk: Option<&[f32]>,
    (phase, stride, frames, n_taps, in_c, out_c, oc_base, lane_w): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    (q_begin, q_end): (usize, usize),
    band: &mut conv_kernels::TimeFirstBand<'_>,
    q_origin: usize,
) {
    let q_count = frames + n_taps - 1;
    let interior_start = (n_taps - 1).min(q_count);
    let edge1_end = interior_start.clamp(q_begin, q_end);
    let mid_start = edge1_end;
    let mid_end = frames.clamp(mid_start, q_end);
    let edge2_start = mid_end;

    let mut q = q_begin;
    while q < edge1_end {
        let y = q * stride + phase;
        let carry_row = &carry[y * out_c + oc_base..y * out_c + oc_base + lane_w];
        let b_opt = (q < frames).then_some(bias_blk).flatten();
        if let Some(dst_row) = band.row_mut(q - q_origin) {
            if lane_w == 16 {
                trans_conv_edge_1frame_16oc_simd(
                    simd,
                    input,
                    w_tile,
                    Some(carry_row),
                    b_opt,
                    (q, frames, n_taps, in_c),
                    dst_row,
                );
            } else {
                trans_conv_edge_1frame_tail_oc_simd(
                    simd,
                    input,
                    w_tile,
                    Some(carry_row),
                    b_opt,
                    (q, frames, n_taps, in_c, lane_w),
                    dst_row,
                );
            }
        }
        q += 1;
    }

    if lane_w == 16 {
        if let Some(panels) = packed_panels {
            let tap_stride = in_c * 16;
            for q_start in (mid_start..mid_end).step_by(CONV_F_PANEL) {
                let q_len = (mid_end - q_start).min(CONV_F_PANEL);
                let mut acc_tile = [[0.0_f32; 16]; CONV_F_PANEL];
                for tap_idx in 0..n_taps {
                    let m = n_taps - 1 - tap_idx;
                    let t0 = q_start - m;
                    let w_tap = &w_tile[tap_idx * tap_stride..(tap_idx + 1) * tap_stride];
                    conv_kernels::gemm_f32_fma_16oc_ic_panels(
                        w_tap,
                        panels,
                        frames,
                        t0,
                        in_c,
                        q_len,
                        &mut acc_tile[..q_len],
                    );
                }
                conv_kernels::scatter_16oc_time_first(
                    &acc_tile[..q_len],
                    bias_blk,
                    None,
                    0,
                    0,
                    q_start - q_origin,
                    band,
                );
            }
        } else {
            for q_start in (mid_start..mid_end).step_by(CONV_F_TILE) {
                let q_len = (mid_end - q_start).min(CONV_F_TILE);
                trans_conv_tile_16oc_band(
                    input,
                    w_tile,
                    bias_blk,
                    (q_start, q_len, n_taps, in_c, q_origin),
                    band,
                );
            }
        }
    } else {
        let mut q_mid = mid_start;
        while q_mid + 4 <= mid_end {
            trans_conv_frames_tail_oc_band_simd::<S, 4>(
                simd,
                input,
                w_tile,
                bias_blk,
                (q_mid, n_taps, in_c, lane_w, q_mid - q_origin),
                band,
            );
            q_mid += 4;
        }
        let rem = mid_end - q_mid;
        if rem > 0 {
            let row_base = q_mid - q_origin;
            match rem {
                3 => trans_conv_frames_tail_oc_band_simd::<S, 3>(
                    simd,
                    input,
                    w_tile,
                    bias_blk,
                    (q_mid, n_taps, in_c, lane_w, row_base),
                    band,
                ),
                2 => trans_conv_frames_tail_oc_band_simd::<S, 2>(
                    simd,
                    input,
                    w_tile,
                    bias_blk,
                    (q_mid, n_taps, in_c, lane_w, row_base),
                    band,
                ),
                _ => trans_conv_frames_tail_oc_band_simd::<S, 1>(
                    simd,
                    input,
                    w_tile,
                    bias_blk,
                    (q_mid, n_taps, in_c, lane_w, row_base),
                    band,
                ),
            }
        }
    }

    for q_edge in edge2_start..q_end {
        if let Some(dst_row) = band.row_mut(q_edge - q_origin) {
            if lane_w == 16 {
                trans_conv_edge_1frame_16oc_simd(
                    simd,
                    input,
                    w_tile,
                    None,
                    None,
                    (q_edge, frames, n_taps, in_c),
                    dst_row,
                );
            } else {
                trans_conv_edge_1frame_tail_oc_simd(
                    simd,
                    input,
                    w_tile,
                    None,
                    None,
                    (q_edge, frames, n_taps, in_c, lane_w),
                    dst_row,
                );
            }
        }
    }
}

struct SnakeBetaConsts<S: Simd> {
    limit_v: f32x4<S>,
    inv_pi_v: f32x4<S>,
    neg_pi1_v: f32x4<S>,
    neg_pi2_v: f32x4<S>,
    neg_pi3_v: f32x4<S>,
    c3_v: f32x4<S>,
    c5_v: f32x4<S>,
    c7_v: f32x4<S>,
    c9_v: f32x4<S>,
    c11_v: f32x4<S>,
    c13_v: f32x4<S>,
}

impl<S: Simd> SnakeBetaConsts<S> {
    #[inline(always)]
    fn new(simd: S) -> Self {
        // Three Cody-Waite pi parts where PI1/PI2 retain 14 trailing mantissa zero
        // bits so `k * PI1` and `k * PI2` remain exact in `f32` up to `|k| <= 16_384`
        // (`|z| <= 32_768`). Because `sin^2(r + k * pi) == sin^2(r)` for every integer
        // `k`, no quadrant sign correction is needed before squaring `sin(r)`.
        const INV_PI: f32 = std::f32::consts::FRAC_1_PI;
        const PI1: f32 = f32::from_bits(0x4049_0000);
        const PI2: f32 = f32::from_bits(0x3a7d_a000);
        const PI3: f32 = f32::from_bits(0x3422_2169);
        const RANGE_LIMIT: f32 = 32_768.0;
        const C3: f32 = f32::from_bits(0xbe2a_aaab);
        const C5: f32 = f32::from_bits(0x3c08_8889);
        const C7: f32 = f32::from_bits(0xb950_0d01);
        const C9: f32 = f32::from_bits(0x3638_ef1d);
        const C11: f32 = f32::from_bits(0xb2d7_322b);
        const C13: f32 = f32::from_bits(0x2f30_9231);
        Self {
            limit_v: f32x4::splat(simd, RANGE_LIMIT),
            inv_pi_v: f32x4::splat(simd, INV_PI),
            neg_pi1_v: f32x4::splat(simd, -PI1),
            neg_pi2_v: f32x4::splat(simd, -PI2),
            neg_pi3_v: f32x4::splat(simd, -PI3),
            c3_v: f32x4::splat(simd, C3),
            c5_v: f32x4::splat(simd, C5),
            c7_v: f32x4::splat(simd, C7),
            c9_v: f32x4::splat(simd, C9),
            c11_v: f32x4::splat(simd, C11),
            c13_v: f32x4::splat(simd, C13),
        }
    }

    #[inline(always)]
    fn estrin_quad(&self, x: f32x4<S>, z: f32x4<S>, ib: f32x4<S>) -> f32x4<S> {
        let k = (z * self.inv_pi_v).round_ties_even();
        let mut r = self.neg_pi1_v.mul_add(k, z);
        r = self.neg_pi2_v.mul_add(k, r);
        r = self.neg_pi3_v.mul_add(k, r);
        let u = r * r;
        let u2 = u * u;
        let u4 = u2 * u2;
        let p01 = self.c5_v.mul_add(u, self.c3_v);
        let p23 = self.c9_v.mul_add(u, self.c7_v);
        let p45 = self.c13_v.mul_add(u, self.c11_v);
        let q0 = p23.mul_add(u2, p01);
        let p = p45.mul_add(u4, q0);
        let s = (r * u).mul_add(p, r);
        (s * s).mul_add(ib, x)
    }

    #[inline(always)]
    fn eval_quad_checked(&self, simd: S, x: f32x4<S>, a: f32x4<S>, ib: f32x4<S>) -> f32x4<S> {
        let z = a * x;
        if z.abs().simd_le(self.limit_v).all_true() {
            self.estrin_quad(x, z, ib)
        } else {
            let x_arr: [f32; 4] = x.into();
            let a_arr: [f32; 4] = a.into();
            let ib_arr: [f32; 4] = ib.into();
            let mut out = [0.0_f32; 4];
            for i in 0..4 {
                out[i] = snake_beta_scalar(x_arr[i], a_arr[i], ib_arr[i]);
            }
            f32x4::from_slice(simd, &out)
        }
    }

    #[inline(always)]
    fn eval_4quads(
        &self,
        simd: S,
        xs: [f32x4<S>; 4],
        as_: [f32x4<S>; 4],
        ibs: [f32x4<S>; 4],
    ) -> [f32x4<S>; 4] {
        let z0 = as_[0] * xs[0];
        let z1 = as_[1] * xs[1];
        let z2 = as_[2] * xs[2];
        let z3 = as_[3] * xs[3];
        let in_range = z0.abs().simd_le(self.limit_v)
            & z1.abs().simd_le(self.limit_v)
            & z2.abs().simd_le(self.limit_v)
            & z3.abs().simd_le(self.limit_v);
        if in_range.all_true() {
            [
                self.estrin_quad(xs[0], z0, ibs[0]),
                self.estrin_quad(xs[1], z1, ibs[1]),
                self.estrin_quad(xs[2], z2, ibs[2]),
                self.estrin_quad(xs[3], z3, ibs[3]),
            ]
        } else {
            [
                self.eval_quad_checked(simd, xs[0], as_[0], ibs[0]),
                self.eval_quad_checked(simd, xs[1], as_[1], ibs[1]),
                self.eval_quad_checked(simd, xs[2], as_[2], ibs[2]),
                self.eval_quad_checked(simd, xs[3], as_[3], ibs[3]),
            ]
        }
    }
}

#[inline]
fn snake_beta_scalar(x: f32, a: f32, inv_b: f32) -> f32 {
    let s = (a * x).sin();
    (s * s).mul_add(inv_b, x)
}

#[inline(always)]
fn snake_beta_row_simd<S: Simd>(
    simd: S,
    c: &SnakeBetaConsts<S>,
    row: &mut [f32],
    a: &[f32],
    inv_b: &[f32],
) {
    let (row_16, row_rem16) = row.as_chunks_mut::<16>();
    let (a_16, a_rem16) = a.as_chunks::<16>();
    let (ib_16, ib_rem16) = inv_b.as_chunks::<16>();
    for ((r16, a16), ib16) in row_16.iter_mut().zip(a_16).zip(ib_16) {
        let xs = [
            f32x4::from_slice(simd, &r16[0..4]),
            f32x4::from_slice(simd, &r16[4..8]),
            f32x4::from_slice(simd, &r16[8..12]),
            f32x4::from_slice(simd, &r16[12..16]),
        ];
        let as_ = [
            f32x4::from_slice(simd, &a16[0..4]),
            f32x4::from_slice(simd, &a16[4..8]),
            f32x4::from_slice(simd, &a16[8..12]),
            f32x4::from_slice(simd, &a16[12..16]),
        ];
        let ibs = [
            f32x4::from_slice(simd, &ib16[0..4]),
            f32x4::from_slice(simd, &ib16[4..8]),
            f32x4::from_slice(simd, &ib16[8..12]),
            f32x4::from_slice(simd, &ib16[12..16]),
        ];
        let ys = c.eval_4quads(simd, xs, as_, ibs);
        ys[0].store_slice(&mut r16[0..4]);
        ys[1].store_slice(&mut r16[4..8]);
        ys[2].store_slice(&mut r16[8..12]);
        ys[3].store_slice(&mut r16[12..16]);
    }
    snake_beta_tail_row_simd(simd, c, row_rem16, a_rem16, ib_rem16);
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn snake_beta_slice_simd<S: Simd>(
    simd: S,
    slice: &mut [f32],
    channels: usize,
    a: &[f32],
    inv_b: &[f32],
) {
    let c = SnakeBetaConsts::new(simd);
    for row in slice.chunks_exact_mut(channels) {
        snake_beta_row_simd(simd, &c, row, a, inv_b);
    }
}

#[inline(always)]
fn snake_beta_copy_row_simd<S: Simd>(
    simd: S,
    c: &SnakeBetaConsts<S>,
    src_row: &[f32],
    dst_row: &mut [f32],
    a: &[f32],
    inv_b: &[f32],
) {
    let (src_16, src_rem16) = src_row.as_chunks::<16>();
    let (dst_16, dst_rem16) = dst_row.as_chunks_mut::<16>();
    let (a_16, a_rem16) = a.as_chunks::<16>();
    let (ib_16, ib_rem16) = inv_b.as_chunks::<16>();
    for (((s16, d16), a16), ib16) in src_16.iter().zip(dst_16).zip(a_16).zip(ib_16) {
        let xs = [
            f32x4::from_slice(simd, &s16[0..4]),
            f32x4::from_slice(simd, &s16[4..8]),
            f32x4::from_slice(simd, &s16[8..12]),
            f32x4::from_slice(simd, &s16[12..16]),
        ];
        let as_ = [
            f32x4::from_slice(simd, &a16[0..4]),
            f32x4::from_slice(simd, &a16[4..8]),
            f32x4::from_slice(simd, &a16[8..12]),
            f32x4::from_slice(simd, &a16[12..16]),
        ];
        let ibs = [
            f32x4::from_slice(simd, &ib16[0..4]),
            f32x4::from_slice(simd, &ib16[4..8]),
            f32x4::from_slice(simd, &ib16[8..12]),
            f32x4::from_slice(simd, &ib16[12..16]),
        ];
        let ys = c.eval_4quads(simd, xs, as_, ibs);
        ys[0].store_slice(&mut d16[0..4]);
        ys[1].store_slice(&mut d16[4..8]);
        ys[2].store_slice(&mut d16[8..12]);
        ys[3].store_slice(&mut d16[12..16]);
    }
    let (src_q, src_rem) = src_rem16.as_chunks::<4>();
    let (dst_q, dst_rem) = dst_rem16.as_chunks_mut::<4>();
    let (a_q, a_rem) = a_rem16.as_chunks::<4>();
    let (ib_q, ib_rem) = ib_rem16.as_chunks::<4>();
    for (((sq, dq), aq), ibq) in src_q.iter().zip(dst_q).zip(a_q).zip(ib_q) {
        c.eval_quad_checked(
            simd,
            f32x4::from_slice(simd, sq),
            f32x4::from_slice(simd, aq),
            f32x4::from_slice(simd, ibq),
        )
        .store_slice(dq);
    }
    for (((&x_s, dst_s), &a_v), &ib_v) in src_rem.iter().zip(dst_rem).zip(a_rem).zip(ib_rem) {
        *dst_s = snake_beta_scalar(x_s, a_v, ib_v);
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn snake_beta_copy_slice_simd<S: Simd>(
    simd: S,
    src_slice: &[f32],
    dst_slice: &mut [f32],
    channels: usize,
    a: &[f32],
    inv_b: &[f32],
) {
    let c = SnakeBetaConsts::new(simd);
    for (src_row, dst_row) in src_slice
        .chunks_exact(channels)
        .zip(dst_slice.chunks_exact_mut(channels))
    {
        snake_beta_copy_row_simd(simd, &c, src_row, dst_row, a, inv_b);
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn tanh_pade_f32x4<S: Simd>(simd: S, z: f32x4<S>) -> (f32x4<S>, f32x4<S>) {
    // [7/6] Padé approximant for |z| < 1.25 (error < 2e-8; preserves -0.0).
    let z2 = z * z;
    let p_num = z * z2.mul_add(
        z2.mul_add(
            z2 + f32x4::splat(simd, 378.0_f32),
            f32x4::splat(simd, 17_325.0_f32),
        ),
        f32x4::splat(simd, 135_135.0_f32),
    );
    let p_den = z2.mul_add(
        z2.mul_add(
            z2.mul_add(
                f32x4::splat(simd, 28.0_f32),
                f32x4::splat(simd, 3_150.0_f32),
            ),
            f32x4::splat(simd, 62_370.0_f32),
        ),
        f32x4::splat(simd, 135_135.0_f32),
    );
    (p_num, p_den)
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn tanh_exp_f32x4<S: Simd>(simd: S, z: f32x4<S>, az: f32x4<S>) -> (f32x4<S>, f32x4<S>) {
    // For |z| >= 1.25: exp(-2 * |z|) via [4/4] Padé on w/32 and 5 squarings.
    let zero = f32x4::splat(simd, 0.0_f32);
    let half = f32x4::splat(simd, 0.5_f32);
    let one = f32x4::splat(simd, 1.0_f32);
    let nine_half = f32x4::splat(simd, 9.5_f32);
    let az_clamped = az.simd_ge(nine_half).select(nine_half, az);
    let u = az_clamped * f32x4::splat(simd, -0.062_5_f32);
    let u2 = u * u;
    let pe = u2.mul_add(
        u2.mul_add(
            f32x4::splat(simd, 0.000_595_238_1_f32),
            f32x4::splat(simd, 0.107_142_86_f32),
        ),
        one,
    );
    let uq = u * u2.mul_add(f32x4::splat(simd, 0.011_904_762_f32), half);
    let mut r = (pe + uq) / (pe - uq);
    for _ in 0..5 {
        r = r * r;
    }
    let signed_diff = z.simd_lt(zero).select(r - one, one - r);
    let sum_r = one + r;
    (signed_diff, sum_r)
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn tanh_f32x4<S: Simd>(simd: S, z: f32x4<S>) -> f32x4<S> {
    let pade_limit = f32x4::splat(simd, 1.25_f32);
    let az = z.abs();
    let is_small = az.simd_lt(pade_limit);
    if is_small.all_true() {
        let (p_num, p_den) = tanh_pade_f32x4(simd, z);
        return p_num / p_den;
    }
    if (!is_small).all_true() {
        let (signed_diff, sum_r) = tanh_exp_f32x4(simd, z, az);
        return signed_diff / sum_r;
    }
    let (p_num, p_den) = tanh_pade_f32x4(simd, z);
    let (signed_diff, sum_r) = tanh_exp_f32x4(simd, z, az);
    let num = is_small.select(p_num, signed_diff);
    let den = is_small.select(p_den, sum_r);
    num / den
}

#[inline]
fn tanh_scalar(z: f32) -> f32 {
    let az = z.abs();
    if az < 1.25_f32 {
        let z2 = z * z;
        let p_num = z * z2.mul_add(z2.mul_add(z2 + 378.0_f32, 17_325.0_f32), 135_135.0_f32);
        let p_den = z2.mul_add(
            z2.mul_add(z2.mul_add(28.0_f32, 3_150.0_f32), 62_370.0_f32),
            135_135.0_f32,
        );
        return p_num / p_den;
    }
    let az_clamped = if az >= 9.5_f32 { 9.5_f32 } else { az };
    let u = az_clamped * -0.062_5_f32;
    let u2 = u * u;
    let pe = u2.mul_add(u2.mul_add(0.000_595_238_1_f32, 0.107_142_86_f32), 1.0_f32);
    let uq = u * u2.mul_add(0.011_904_762_f32, 0.5_f32);
    let mut r = (pe + uq) / (pe - uq);
    for _ in 0..5 {
        r = r * r;
    }
    let signed_diff = if z < 0.0_f32 {
        r - 1.0_f32
    } else {
        1.0_f32 - r
    };
    signed_diff / (1.0_f32 + r)
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn gelu_tanh_f32x4<S: Simd>(simd: S, val: f32x4<S>) -> f32x4<S> {
    let k_gelu = (2.0_f32 / core::f32::consts::PI).sqrt();
    let k_gelu_v = f32x4::splat(simd, k_gelu);
    let c_gelu_v = f32x4::splat(simd, 0.044_715_f32);
    let half_v = f32x4::splat(simd, 0.5_f32);
    let one_v = f32x4::splat(simd, 1.0_f32);
    let inner = k_gelu_v * c_gelu_v.mul_add(val * val * val, val);
    half_v * val * (one_v + tanh_f32x4(simd, inner))
}

#[inline]
fn gelu_tanh_scalar(val: f32) -> f32 {
    let k_gelu = (2.0_f32 / core::f32::consts::PI).sqrt();
    let inner = k_gelu * 0.044_715_f32.mul_add(val * val * val, val);
    0.5_f32 * val * (1.0_f32 + tanh_scalar(inner))
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn convnext_dw_layernorm_row_simd<S: Simd>(
    simd: S,
    ext: &[f32],
    frame: usize,
    (channels, kernel, inv_c): (usize, usize, f32),
    (dw_weight_kc, dw_bias, norm_w, norm_b): (&[f32], &[f32], &[f32], &[f32]),
    norm_row: &mut [f32],
) {
    // 1. Depthwise causal conv across `channels` channels (4 channels per f32x4 lane)
    let (y_quads, y_rem) = norm_row.as_chunks_mut::<4>();
    let (b_quads, b_rem) = dw_bias.as_chunks::<4>();
    for (q_idx, (yq, bq)) in y_quads.iter_mut().zip(b_quads.iter()).enumerate() {
        let ch_base = q_idx * 4;
        let mut acc = f32x4::from_slice(simd, bq);
        for ki in 0..kernel {
            let ext_off = (frame + ki) * channels + ch_base;
            let w_off = ki * channels + ch_base;
            let xv = f32x4::from_slice(simd, &ext[ext_off..ext_off + 4]);
            let wv = f32x4::from_slice(simd, &dw_weight_kc[w_off..w_off + 4]);
            acc = wv.mul_add(xv, acc);
        }
        acc.store_slice(yq);
    }
    let rem_base = y_quads.len() * 4;
    for (r_idx, (ys, &bias)) in y_rem.iter_mut().zip(b_rem.iter()).enumerate() {
        let ch = rem_base + r_idx;
        let mut acc = bias;
        for ki in 0..kernel {
            acc = dw_weight_kc[ki * channels + ch].mul_add(ext[(frame + ki) * channels + ch], acc);
        }
        *ys = acc;
    }

    // 2. LayerNorm across `channels` channels
    let mean = norm_row.iter().copied().sum::<f32>() * inv_c;
    let mean_v = f32x4::splat(simd, mean);
    let mut var_acc = f32x4::splat(simd, 0.0);
    let (y_chunks, y_tail) = norm_row.as_chunks::<4>();
    for yc in y_chunks {
        let diff = f32x4::from_slice(simd, yc) - mean_v;
        var_acc = diff.mul_add(diff, var_acc);
    }
    let mut var_sum = reduce_f32x4(var_acc);
    for &val in y_tail {
        let diff = val - mean;
        var_sum = diff.mul_add(diff, var_sum);
    }
    let inv_std = 1.0_f32 / var_sum.mul_add(inv_c, 1e-6_f32).sqrt();
    if !mean.is_finite() || !var_sum.is_finite() || !inv_std.is_finite() {
        norm_row.fill(f32::NAN);
        return;
    }
    let inv_std_v = f32x4::splat(simd, inv_std);
    let (y_quads, y_rem) = norm_row.as_chunks_mut::<4>();
    let (weight_quads, weight_rem) = norm_w.as_chunks::<4>();
    let (bias_quads, bias_rem) = norm_b.as_chunks::<4>();
    for ((yq, wq), bq) in y_quads
        .iter_mut()
        .zip(weight_quads.iter())
        .zip(bias_quads.iter())
    {
        let yv = (f32x4::from_slice(simd, yq) - mean_v) * inv_std_v;
        yv.mul_add(f32x4::from_slice(simd, wq), f32x4::from_slice(simd, bq))
            .store_slice(yq);
    }
    for ((ys, &nw), &nb) in y_rem.iter_mut().zip(weight_rem.iter()).zip(bias_rem.iter()) {
        *ys = ((*ys - mean) * inv_std).mul_add(nw, nb);
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn pack_16_rows_to_ic_16<S: Simd>(simd: S, w_16_rows: &[f32], in_c: usize, packed: &mut [f32]) {
    let quad_ic = in_c / 4;
    let tail_start = quad_ic * 4;
    for rq in 0..4 {
        let row_base = rq * 4;
        let r0 = &w_16_rows[row_base * in_c..(row_base + 1) * in_c];
        let r1 = &w_16_rows[(row_base + 1) * in_c..(row_base + 2) * in_c];
        let r2 = &w_16_rows[(row_base + 2) * in_c..(row_base + 3) * in_c];
        let r3 = &w_16_rows[(row_base + 3) * in_c..(row_base + 4) * in_c];
        for q in 0..quad_ic {
            let ic0 = q * 4;
            let cols = transpose_4x4(
                simd,
                [
                    f32x4::from_slice(simd, &r0[ic0..ic0 + 4]),
                    f32x4::from_slice(simd, &r1[ic0..ic0 + 4]),
                    f32x4::from_slice(simd, &r2[ic0..ic0 + 4]),
                    f32x4::from_slice(simd, &r3[ic0..ic0 + 4]),
                ],
            );
            cols[0].store_slice(&mut packed[ic0 * 16 + row_base..ic0 * 16 + row_base + 4]);
            cols[1]
                .store_slice(&mut packed[(ic0 + 1) * 16 + row_base..(ic0 + 1) * 16 + row_base + 4]);
            cols[2]
                .store_slice(&mut packed[(ic0 + 2) * 16 + row_base..(ic0 + 2) * 16 + row_base + 4]);
            cols[3]
                .store_slice(&mut packed[(ic0 + 3) * 16 + row_base..(ic0 + 3) * 16 + row_base + 4]);
        }
        for ic in tail_start..in_c {
            let dst = &mut packed[ic * 16 + row_base..ic * 16 + row_base + 4];
            dst[0] = r0[ic];
            dst[1] = r1[ic];
            dst[2] = r2[ic];
            dst[3] = r3[ic];
        }
    }
}

#[inline]
fn dot_4rows_sequential_ic<const F: usize>(
    w_quad: &[f32],
    x_rows: [&[f32]; F],
    in_c: usize,
) -> [[f32; 4]; F] {
    let mut acc = [[0.0_f32; 4]; F];
    let w0 = &w_quad[0..in_c];
    let w1 = &w_quad[in_c..2 * in_c];
    let w2 = &w_quad[2 * in_c..3 * in_c];
    let w3 = &w_quad[3 * in_c..4 * in_c];
    let (w0_4, w0_t) = w0.as_chunks::<4>();
    let (w1_4, w1_t) = w1.as_chunks::<4>();
    let (w2_4, w2_t) = w2.as_chunks::<4>();
    let (w3_4, w3_t) = w3.as_chunks::<4>();
    let x_quads: [&[[f32; 4]]; F] = core::array::from_fn(|f| x_rows[f][..in_c].as_chunks::<4>().0);
    for q in 0..w0_4.len() {
        let r0 = &w0_4[q];
        let r1 = &w1_4[q];
        let r2 = &w2_4[q];
        let r3 = &w3_4[q];
        for k in 0..4 {
            let wv0 = r0[k];
            let wv1 = r1[k];
            let wv2 = r2[k];
            let wv3 = r3[k];
            for df in 0..F {
                let xk = x_quads[df][q][k];
                acc[df][0] = xk.mul_add(wv0, acc[df][0]);
                acc[df][1] = xk.mul_add(wv1, acc[df][1]);
                acc[df][2] = xk.mul_add(wv2, acc[df][2]);
                acc[df][3] = xk.mul_add(wv3, acc[df][3]);
            }
        }
    }
    let tail_base = w0_4.len() * 4;
    for t in 0..w0_t.len() {
        let wv0 = w0_t[t];
        let wv1 = w1_t[t];
        let wv2 = w2_t[t];
        let wv3 = w3_t[t];
        for df in 0..F {
            let xk = x_rows[df][tail_base + t];
            acc[df][0] = xk.mul_add(wv0, acc[df][0]);
            acc[df][1] = xk.mul_add(wv1, acc[df][1]);
            acc[df][2] = xk.mul_add(wv2, acc[df][2]);
            acc[df][3] = xk.mul_add(wv3, acc[df][3]);
        }
    }
    acc
}

#[inline]
fn dot_1row_sequential_ic<const F: usize>(
    w_row: &[f32],
    x_rows: [&[f32]; F],
    in_c: usize,
) -> [f32; F] {
    let mut acc = [0.0_f32; F];
    for (ic, &wv) in w_row[..in_c].iter().enumerate() {
        for df in 0..F {
            acc[df] = x_rows[df][ic].mul_add(wv, acc[df]);
        }
    }
    acc
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn convnext_pwconv1_store_16oc_tf<S: Simd>(
    simd: S,
    acc: &[[f32; 16]],
    bias_vec: [f32x4<S>; 4],
    f: usize,
    num_rows: usize,
    oc_base: usize,
    mid_out: &mut [f32],
) {
    for (df, acc_row) in acc.iter().enumerate() {
        let (aq, _) = acc_row.as_chunks::<4>();
        let off = (f + df) * num_rows + oc_base;
        let dst = &mut mid_out[off..off + 16];
        gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &aq[0]) + bias_vec[0])
            .store_slice(&mut dst[0..4]);
        gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &aq[1]) + bias_vec[1])
            .store_slice(&mut dst[4..8]);
        gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &aq[2]) + bias_vec[2])
            .store_slice(&mut dst[8..12]);
        gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &aq[3]) + bias_vec[3])
            .store_slice(&mut dst[12..16]);
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn convnext_pwconv1_gelu_time_first_simd<S: Simd>(
    simd: S,
    w_packed: &[f32],
    b_rows: &[f32],
    norm_buf: &[f32],
    (first_frame, num_frames, in_c): (usize, usize, usize),
    mid_out: &mut [f32],
) {
    let num_rows = b_rows.len();
    let oc_blocks16 = num_rows / 16;

    if num_frames >= 2 && oc_blocks16 >= 2 {
        let w_blk_stride = in_c * 16;
        for f_start in (0..num_frames).step_by(CONV_F_PANEL) {
            let f_len = (num_frames - f_start).min(CONV_F_PANEL);
            let x_base = &norm_buf[(first_frame + f_start) * in_c..];
            for oc_chunk_start in (0..oc_blocks16).step_by(OC_MULTI_CHUNK) {
                let oc_chunk = (oc_blocks16 - oc_chunk_start).min(OC_MULTI_CHUNK);
                let oc_base0 = oc_chunk_start * 16;
                let w_slice = &w_packed[oc_base0 * in_c..(oc_base0 + oc_chunk * 16) * in_c];
                with_multi_acc_scratch(oc_chunk * f_len, |acc_buf| {
                    conv_kernels::gemm_f32_fma_multi_16oc_strided(
                        w_slice,
                        oc_chunk,
                        w_blk_stride,
                        x_base,
                        in_c,
                        in_c,
                        f_len,
                        acc_buf,
                        f_len,
                    );
                    for local_blk in 0..oc_chunk {
                        let oc_base = (oc_chunk_start + local_blk) * 16;
                        let bias_vec = [
                            f32x4::from_slice(simd, &b_rows[oc_base..oc_base + 4]),
                            f32x4::from_slice(simd, &b_rows[oc_base + 4..oc_base + 8]),
                            f32x4::from_slice(simd, &b_rows[oc_base + 8..oc_base + 12]),
                            f32x4::from_slice(simd, &b_rows[oc_base + 12..oc_base + 16]),
                        ];
                        convnext_pwconv1_store_16oc_tf(
                            simd,
                            &acc_buf[local_blk * f_len..(local_blk + 1) * f_len],
                            bias_vec,
                            f_start,
                            num_rows,
                            oc_base,
                            mid_out,
                        );
                    }
                });
            }
        }
    } else {
        for oc_blk in 0..oc_blocks16 {
            let oc_base = oc_blk * 16;
            let w_blk = &w_packed[oc_base * in_c..(oc_base + 16) * in_c];
            let bias_vec = [
                f32x4::from_slice(simd, &b_rows[oc_base..oc_base + 4]),
                f32x4::from_slice(simd, &b_rows[oc_base + 4..oc_base + 8]),
                f32x4::from_slice(simd, &b_rows[oc_base + 8..oc_base + 12]),
                f32x4::from_slice(simd, &b_rows[oc_base + 12..oc_base + 16]),
            ];
            for f_start in (0..num_frames).step_by(CONV_F_TILE) {
                let f_len = (num_frames - f_start).min(CONV_F_TILE);
                let mut acc_tile = [[0.0_f32; 16]; CONV_F_TILE];
                gemm_16oc_ic_tiled(
                    w_blk,
                    norm_buf,
                    first_frame + f_start,
                    f_len,
                    in_c,
                    &mut acc_tile[..f_len],
                );
                convnext_pwconv1_store_16oc_tf(
                    simd,
                    &acc_tile[..f_len],
                    bias_vec,
                    f_start,
                    num_rows,
                    oc_base,
                    mid_out,
                );
            }
        }
    }

    let w_rows = w_packed;

    let tail_oc_start = oc_blocks16 * 16;
    let tail_quads = (num_rows - tail_oc_start) / 4;
    for q_idx in 0..tail_quads {
        let oc = tail_oc_start + q_idx * 4;
        let w_quad = &w_rows[oc * in_c..(oc + 4) * in_c];
        let bv = f32x4::from_slice(simd, &b_rows[oc..oc + 4]);
        let mut f = 0_usize;
        while f + 4 <= num_frames {
            let x_rows: [&[f32]; 4] = core::array::from_fn(|df| {
                let off = (first_frame + f + df) * in_c;
                &norm_buf[off..off + in_c]
            });
            let dots = dot_4rows_sequential_ic(w_quad, x_rows, in_c);
            for (df, dot_row) in dots.iter().enumerate() {
                let off = (f + df) * num_rows + oc;
                gelu_tanh_f32x4(simd, f32x4::from_slice(simd, dot_row) + bv)
                    .store_slice(&mut mid_out[off..off + 4]);
            }
            f += 4;
        }
        while f < num_frames {
            let off_x = (first_frame + f) * in_c;
            let [dot_row] = dot_4rows_sequential_ic(w_quad, [&norm_buf[off_x..off_x + in_c]], in_c);
            let off = f * num_rows + oc;
            gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &dot_row) + bv)
                .store_slice(&mut mid_out[off..off + 4]);
            f += 1;
        }
    }

    for oc in (tail_oc_start + tail_quads * 4)..num_rows {
        let w_row = &w_rows[oc * in_c..(oc + 1) * in_c];
        let b = b_rows[oc];
        let bv = f32x4::splat(simd, b);
        let mut f = 0_usize;
        while f + 4 <= num_frames {
            let x_rows: [&[f32]; 4] = core::array::from_fn(|df| {
                let off = (first_frame + f + df) * in_c;
                &norm_buf[off..off + in_c]
            });
            let dots = dot_1row_sequential_ic(w_row, x_rows, in_c);
            let gelus: [f32; 4] = gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &dots) + bv).into();
            for (df, &val) in gelus.iter().enumerate() {
                mid_out[(f + df) * num_rows + oc] = val;
            }
            f += 4;
        }
        while f < num_frames {
            let off_x = (first_frame + f) * in_c;
            let [dot] = dot_1row_sequential_ic(w_row, [&norm_buf[off_x..off_x + in_c]], in_c);
            mid_out[f * num_rows + oc] = gelu_tanh_scalar(dot + b);
            f += 1;
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn convnext_pwconv1_gelu_bands_multi_simd<S: Simd>(
    simd: S,
    w_packed: &[f32],
    b_rows: &[f32],
    norm_buf: &[f32],
    (frames, in_c): (usize, usize),
    bands: &mut [conv_kernels::TimeFirstBand<'_>],
) {
    let w_blk_stride = in_c * 16;
    for f_start in (0..frames).step_by(CONV_F_PANEL) {
        let f_len = (frames - f_start).min(CONV_F_PANEL);
        let x_base = &norm_buf[f_start * in_c..];
        for band_chunk in bands.chunks_mut(OC_MULTI_CHUNK) {
            let oc_chunk = band_chunk.len();
            let oc_base0 = band_chunk[0].col_start();
            let w_slice = &w_packed[oc_base0 * in_c..(oc_base0 + oc_chunk * 16) * in_c];
            with_multi_acc_scratch(oc_chunk * f_len, |acc_buf| {
                conv_kernels::gemm_f32_fma_multi_16oc_strided(
                    w_slice,
                    oc_chunk,
                    w_blk_stride,
                    x_base,
                    in_c,
                    in_c,
                    f_len,
                    acc_buf,
                    f_len,
                );
                for (local_blk, band) in band_chunk.iter_mut().enumerate() {
                    let oc_base = band.col_start();
                    let b_slice = &b_rows[oc_base..oc_base + 16];
                    let bias_vec = [
                        f32x4::from_slice(simd, &b_slice[0..4]),
                        f32x4::from_slice(simd, &b_slice[4..8]),
                        f32x4::from_slice(simd, &b_slice[8..12]),
                        f32x4::from_slice(simd, &b_slice[12..16]),
                    ];
                    let acc_slice = &acc_buf[local_blk * f_len..(local_blk + 1) * f_len];
                    for (df, acc_row) in acc_slice.iter().enumerate() {
                        let (aq, _) = acc_row.as_chunks::<4>();
                        let Some(dst) = band.row_mut(f_start + df) else {
                            continue;
                        };
                        for rq in 0..4 {
                            let r_off = rq * 4;
                            gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &aq[rq]) + bias_vec[rq])
                                .store_slice(&mut dst[r_off..r_off + 4]);
                        }
                    }
                }
            });
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn convnext_pwconv1_gelu_band_simd<S: Simd>(
    simd: S,
    w_slice: &[f32],
    b_slice: &[f32],
    norm_buf: &[f32],
    (frames, in_c): (usize, usize),
    band: &mut conv_kernels::TimeFirstBand<'_>,
) {
    let count = band.col_len();
    if count == 16 {
        let bias_vec = [
            f32x4::from_slice(simd, &b_slice[0..4]),
            f32x4::from_slice(simd, &b_slice[4..8]),
            f32x4::from_slice(simd, &b_slice[8..12]),
            f32x4::from_slice(simd, &b_slice[12..16]),
        ];
        for f_start in (0..frames).step_by(CONV_F_TILE) {
            let f_len = (frames - f_start).min(CONV_F_TILE);
            let mut acc_tile = [[0.0_f32; 16]; CONV_F_TILE];
            gemm_16oc_ic_tiled(
                w_slice,
                norm_buf,
                f_start,
                f_len,
                in_c,
                &mut acc_tile[..f_len],
            );
            for (df, acc_row) in acc_tile[..f_len].iter().enumerate() {
                let (aq, _) = acc_row.as_chunks::<4>();
                let Some(dst) = band.row_mut(f_start + df) else {
                    continue;
                };
                for rq in 0..4 {
                    let r_off = rq * 4;
                    gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &aq[rq]) + bias_vec[rq])
                        .store_slice(&mut dst[r_off..r_off + 4]);
                }
            }
        }
        return;
    }

    let tail_quads = count / 4;
    for q_idx in 0..tail_quads {
        let oc = q_idx * 4;
        let w_quad = &w_slice[oc * in_c..(oc + 4) * in_c];
        let bv = f32x4::from_slice(simd, &b_slice[oc..oc + 4]);
        let mut f = 0_usize;
        while f + 4 <= frames {
            let x_rows: [&[f32]; 4] =
                core::array::from_fn(|df| &norm_buf[(f + df) * in_c..(f + df + 1) * in_c]);
            let dots = dot_4rows_sequential_ic(w_quad, x_rows, in_c);
            for (df, dot_row) in dots.iter().enumerate() {
                if let Some(dst) = band.row_mut(f + df) {
                    gelu_tanh_f32x4(simd, f32x4::from_slice(simd, dot_row) + bv)
                        .store_slice(&mut dst[oc..oc + 4]);
                }
            }
            f += 4;
        }
        while f < frames {
            let [dot_row] =
                dot_4rows_sequential_ic(w_quad, [&norm_buf[f * in_c..(f + 1) * in_c]], in_c);
            if let Some(dst) = band.row_mut(f) {
                gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &dot_row) + bv)
                    .store_slice(&mut dst[oc..oc + 4]);
            }
            f += 1;
        }
    }

    for oc in (tail_quads * 4)..count {
        let w_row = &w_slice[oc * in_c..(oc + 1) * in_c];
        let b = b_slice[oc];
        let bv = f32x4::splat(simd, b);
        let mut f = 0_usize;
        while f + 4 <= frames {
            let x_rows: [&[f32]; 4] =
                core::array::from_fn(|df| &norm_buf[(f + df) * in_c..(f + df + 1) * in_c]);
            let dots = dot_1row_sequential_ic(w_row, x_rows, in_c);
            let gelus: [f32; 4] = gelu_tanh_f32x4(simd, f32x4::from_slice(simd, &dots) + bv).into();
            for (df, &val) in gelus.iter().enumerate() {
                if let Some(dst) = band.row_mut(f + df) {
                    dst[oc] = val;
                }
            }
            f += 4;
        }
        while f < frames {
            let [dot] = dot_1row_sequential_ic(w_row, [&norm_buf[f * in_c..(f + 1) * in_c]], in_c);
            if let Some(dst) = band.row_mut(f) {
                dst[oc] = gelu_tanh_scalar(dot + b);
            }
            f += 1;
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn convnext_pwconv2_store_16oc_tf<S: Simd>(
    simd: S,
    acc: &[[f32; 16]],
    bias_vec: [f32x4<S>; 4],
    gamma_vec: [f32x4<S>; 4],
    residual_in: &[f32],
    (first_frame, f, num_rows, oc_base): (usize, usize, usize, usize),
    out: &mut [f32],
) {
    for (df, acc_row) in acc.iter().enumerate() {
        let (aq, _) = acc_row.as_chunks::<4>();
        let off = (f + df) * num_rows + oc_base;
        let res_off = (first_frame + f + df) * num_rows + oc_base;
        let dst = &mut out[off..off + 16];
        let res = &residual_in[res_off..res_off + 16];
        for rq in 0..4 {
            let r_off = rq * 4;
            let dv = f32x4::from_slice(simd, &aq[rq]) + bias_vec[rq];
            let rv = f32x4::from_slice(simd, &res[r_off..r_off + 4]);
            dv.mul_add(gamma_vec[rq], rv)
                .store_slice(&mut dst[r_off..r_off + 4]);
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn convnext_pwconv2_res_time_first_simd<S: Simd>(
    simd: S,
    (w_packed, b_rows, gamma_rows): (&[f32], &[f32], &[f32]),
    (mid_buf, residual_in): (&[f32], &[f32]),
    (first_frame, num_frames, mid_c): (usize, usize, usize),
    out: &mut [f32],
) {
    let num_rows = b_rows.len();
    let oc_blocks16 = num_rows / 16;

    if num_frames >= 2 && oc_blocks16 >= 2 {
        let w_blk_stride = mid_c * 16;
        for f_start in (0..num_frames).step_by(CONV_F_PANEL) {
            let f_len = (num_frames - f_start).min(CONV_F_PANEL);
            let x_base = &mid_buf[(first_frame + f_start) * mid_c..];
            for oc_chunk_start in (0..oc_blocks16).step_by(OC_MULTI_CHUNK) {
                let oc_chunk = (oc_blocks16 - oc_chunk_start).min(OC_MULTI_CHUNK);
                let oc_base0 = oc_chunk_start * 16;
                let w_slice = &w_packed[oc_base0 * mid_c..(oc_base0 + oc_chunk * 16) * mid_c];
                with_multi_acc_scratch(oc_chunk * f_len, |acc_buf| {
                    conv_kernels::gemm_f32_fma_multi_16oc_strided(
                        w_slice,
                        oc_chunk,
                        w_blk_stride,
                        x_base,
                        mid_c,
                        mid_c,
                        f_len,
                        acc_buf,
                        f_len,
                    );
                    for local_blk in 0..oc_chunk {
                        let oc_base = (oc_chunk_start + local_blk) * 16;
                        let bias_vec = [
                            f32x4::from_slice(simd, &b_rows[oc_base..oc_base + 4]),
                            f32x4::from_slice(simd, &b_rows[oc_base + 4..oc_base + 8]),
                            f32x4::from_slice(simd, &b_rows[oc_base + 8..oc_base + 12]),
                            f32x4::from_slice(simd, &b_rows[oc_base + 12..oc_base + 16]),
                        ];
                        let gamma_vec = [
                            f32x4::from_slice(simd, &gamma_rows[oc_base..oc_base + 4]),
                            f32x4::from_slice(simd, &gamma_rows[oc_base + 4..oc_base + 8]),
                            f32x4::from_slice(simd, &gamma_rows[oc_base + 8..oc_base + 12]),
                            f32x4::from_slice(simd, &gamma_rows[oc_base + 12..oc_base + 16]),
                        ];
                        convnext_pwconv2_store_16oc_tf(
                            simd,
                            &acc_buf[local_blk * f_len..(local_blk + 1) * f_len],
                            bias_vec,
                            gamma_vec,
                            residual_in,
                            (first_frame, f_start, num_rows, oc_base),
                            out,
                        );
                    }
                });
            }
        }
    } else {
        for oc_blk in 0..oc_blocks16 {
            let oc_base = oc_blk * 16;
            let w_blk = &w_packed[oc_base * mid_c..(oc_base + 16) * mid_c];
            let bias_vec = [
                f32x4::from_slice(simd, &b_rows[oc_base..oc_base + 4]),
                f32x4::from_slice(simd, &b_rows[oc_base + 4..oc_base + 8]),
                f32x4::from_slice(simd, &b_rows[oc_base + 8..oc_base + 12]),
                f32x4::from_slice(simd, &b_rows[oc_base + 12..oc_base + 16]),
            ];
            let gamma_vec = [
                f32x4::from_slice(simd, &gamma_rows[oc_base..oc_base + 4]),
                f32x4::from_slice(simd, &gamma_rows[oc_base + 4..oc_base + 8]),
                f32x4::from_slice(simd, &gamma_rows[oc_base + 8..oc_base + 12]),
                f32x4::from_slice(simd, &gamma_rows[oc_base + 12..oc_base + 16]),
            ];
            for f_start in (0..num_frames).step_by(CONV_F_TILE) {
                let f_len = (num_frames - f_start).min(CONV_F_TILE);
                let mut acc_tile = [[0.0_f32; 16]; CONV_F_TILE];
                gemm_16oc_ic_tiled(
                    w_blk,
                    mid_buf,
                    first_frame + f_start,
                    f_len,
                    mid_c,
                    &mut acc_tile[..f_len],
                );
                convnext_pwconv2_store_16oc_tf(
                    simd,
                    &acc_tile[..f_len],
                    bias_vec,
                    gamma_vec,
                    residual_in,
                    (first_frame, f_start, num_rows, oc_base),
                    out,
                );
            }
        }
    }

    let w_rows = w_packed;

    let tail_oc_start = oc_blocks16 * 16;
    let tail_quads = (num_rows - tail_oc_start) / 4;
    for q_idx in 0..tail_quads {
        let oc = tail_oc_start + q_idx * 4;
        let w_quad = &w_rows[oc * mid_c..(oc + 4) * mid_c];
        let bv = f32x4::from_slice(simd, &b_rows[oc..oc + 4]);
        let gv = f32x4::from_slice(simd, &gamma_rows[oc..oc + 4]);
        let mut f = 0_usize;
        while f + 4 <= num_frames {
            let x_rows: [&[f32]; 4] = core::array::from_fn(|df| {
                let off = (first_frame + f + df) * mid_c;
                &mid_buf[off..off + mid_c]
            });
            let dots = dot_4rows_sequential_ic(w_quad, x_rows, mid_c);
            for (df, dot_row) in dots.iter().enumerate() {
                let off = (f + df) * num_rows + oc;
                let res_off = (first_frame + f + df) * num_rows + oc;
                let dv = f32x4::from_slice(simd, dot_row) + bv;
                let rv = f32x4::from_slice(simd, &residual_in[res_off..res_off + 4]);
                dv.mul_add(gv, rv).store_slice(&mut out[off..off + 4]);
            }
            f += 4;
        }
        while f < num_frames {
            let off_x = (first_frame + f) * mid_c;
            let [dot_row] =
                dot_4rows_sequential_ic(w_quad, [&mid_buf[off_x..off_x + mid_c]], mid_c);
            let off = f * num_rows + oc;
            let res_off = (first_frame + f) * num_rows + oc;
            let dv = f32x4::from_slice(simd, &dot_row) + bv;
            let rv = f32x4::from_slice(simd, &residual_in[res_off..res_off + 4]);
            dv.mul_add(gv, rv).store_slice(&mut out[off..off + 4]);
            f += 1;
        }
    }

    for oc in (tail_oc_start + tail_quads * 4)..num_rows {
        let w_row = &w_rows[oc * mid_c..(oc + 1) * mid_c];
        let b = b_rows[oc];
        let g = gamma_rows[oc];
        let mut f = 0_usize;
        while f + 4 <= num_frames {
            let x_rows: [&[f32]; 4] = core::array::from_fn(|df| {
                let off = (first_frame + f + df) * mid_c;
                &mid_buf[off..off + mid_c]
            });
            let dots = dot_1row_sequential_ic(w_row, x_rows, mid_c);
            for (df, &val) in dots.iter().enumerate() {
                let off = (f + df) * num_rows + oc;
                let res_off = (first_frame + f + df) * num_rows + oc;
                out[off] = (val + b).mul_add(g, residual_in[res_off]);
            }
            f += 4;
        }
        while f < num_frames {
            let off_x = (first_frame + f) * mid_c;
            let [dot] = dot_1row_sequential_ic(w_row, [&mid_buf[off_x..off_x + mid_c]], mid_c);
            let off = f * num_rows + oc;
            let res_off = (first_frame + f) * num_rows + oc;
            out[off] = (dot + b).mul_add(g, residual_in[res_off]);
            f += 1;
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn convnext_pwconv2_res_bands_multi_simd<S: Simd>(
    simd: S,
    (w_packed, b_rows, gamma_rows): (&[f32], &[f32], &[f32]),
    (mid_buf, residual_in): (&[f32], &[f32]),
    (frames, mid_c, total_c): (usize, usize, usize),
    bands: &mut [conv_kernels::TimeFirstBand<'_>],
) {
    let w_blk_stride = mid_c * 16;
    for f_start in (0..frames).step_by(CONV_F_PANEL) {
        let f_len = (frames - f_start).min(CONV_F_PANEL);
        let x_base = &mid_buf[f_start * mid_c..];
        for band_chunk in bands.chunks_mut(OC_MULTI_CHUNK) {
            let oc_chunk = band_chunk.len();
            let oc_base0 = band_chunk[0].col_start();
            let w_slice = &w_packed[oc_base0 * mid_c..(oc_base0 + oc_chunk * 16) * mid_c];
            with_multi_acc_scratch(oc_chunk * f_len, |acc_buf| {
                conv_kernels::gemm_f32_fma_multi_16oc_strided(
                    w_slice,
                    oc_chunk,
                    w_blk_stride,
                    x_base,
                    mid_c,
                    mid_c,
                    f_len,
                    acc_buf,
                    f_len,
                );
                for (local_blk, band) in band_chunk.iter_mut().enumerate() {
                    let oc_abs_base = band.col_start();
                    let b_slice = &b_rows[oc_abs_base..oc_abs_base + 16];
                    let g_slice = &gamma_rows[oc_abs_base..oc_abs_base + 16];
                    let bias_vec = [
                        f32x4::from_slice(simd, &b_slice[0..4]),
                        f32x4::from_slice(simd, &b_slice[4..8]),
                        f32x4::from_slice(simd, &b_slice[8..12]),
                        f32x4::from_slice(simd, &b_slice[12..16]),
                    ];
                    let gamma_vec = [
                        f32x4::from_slice(simd, &g_slice[0..4]),
                        f32x4::from_slice(simd, &g_slice[4..8]),
                        f32x4::from_slice(simd, &g_slice[8..12]),
                        f32x4::from_slice(simd, &g_slice[12..16]),
                    ];
                    let acc_slice = &acc_buf[local_blk * f_len..(local_blk + 1) * f_len];
                    for (df, acc_row) in acc_slice.iter().enumerate() {
                        let f = f_start + df;
                        let (aq, _) = acc_row.as_chunks::<4>();
                        let res =
                            &residual_in[f * total_c + oc_abs_base..f * total_c + oc_abs_base + 16];
                        let Some(dst) = band.row_mut(f) else {
                            continue;
                        };
                        for rq in 0..4 {
                            let r_off = rq * 4;
                            let dv = f32x4::from_slice(simd, &aq[rq]) + bias_vec[rq];
                            let rv = f32x4::from_slice(simd, &res[r_off..r_off + 4]);
                            dv.mul_add(gamma_vec[rq], rv)
                                .store_slice(&mut dst[r_off..r_off + 4]);
                        }
                    }
                }
            });
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn convnext_pwconv2_res_band_simd<S: Simd>(
    simd: S,
    (w_slice, b_slice, g_slice): (&[f32], &[f32], &[f32]),
    (mid_buf, residual_in): (&[f32], &[f32]),
    (frames, mid_c, total_c, oc_abs_base): (usize, usize, usize, usize),
    band: &mut conv_kernels::TimeFirstBand<'_>,
) {
    let count = band.col_len();
    if count == 16 {
        let bias_vec = [
            f32x4::from_slice(simd, &b_slice[0..4]),
            f32x4::from_slice(simd, &b_slice[4..8]),
            f32x4::from_slice(simd, &b_slice[8..12]),
            f32x4::from_slice(simd, &b_slice[12..16]),
        ];
        let gamma_vec = [
            f32x4::from_slice(simd, &g_slice[0..4]),
            f32x4::from_slice(simd, &g_slice[4..8]),
            f32x4::from_slice(simd, &g_slice[8..12]),
            f32x4::from_slice(simd, &g_slice[12..16]),
        ];
        for f_start in (0..frames).step_by(CONV_F_TILE) {
            let f_len = (frames - f_start).min(CONV_F_TILE);
            let mut acc_tile = [[0.0_f32; 16]; CONV_F_TILE];
            gemm_16oc_ic_tiled(
                w_slice,
                mid_buf,
                f_start,
                f_len,
                mid_c,
                &mut acc_tile[..f_len],
            );
            for (df, acc_row) in acc_tile[..f_len].iter().enumerate() {
                let f = f_start + df;
                let (aq, _) = acc_row.as_chunks::<4>();
                let res = &residual_in[f * total_c + oc_abs_base..f * total_c + oc_abs_base + 16];
                let Some(dst) = band.row_mut(f) else {
                    continue;
                };
                for rq in 0..4 {
                    let r_off = rq * 4;
                    let dv = f32x4::from_slice(simd, &aq[rq]) + bias_vec[rq];
                    let rv = f32x4::from_slice(simd, &res[r_off..r_off + 4]);
                    dv.mul_add(gamma_vec[rq], rv)
                        .store_slice(&mut dst[r_off..r_off + 4]);
                }
            }
        }
        return;
    }

    let tail_quads = count / 4;
    for q_idx in 0..tail_quads {
        let oc = q_idx * 4;
        let oc_abs = oc_abs_base + oc;
        let w_quad = &w_slice[oc * mid_c..(oc + 4) * mid_c];
        let bv = f32x4::from_slice(simd, &b_slice[oc..oc + 4]);
        let gv = f32x4::from_slice(simd, &g_slice[oc..oc + 4]);
        let mut f = 0_usize;
        while f + 4 <= frames {
            let x_rows: [&[f32]; 4] =
                core::array::from_fn(|df| &mid_buf[(f + df) * mid_c..(f + df + 1) * mid_c]);
            let dots = dot_4rows_sequential_ic(w_quad, x_rows, mid_c);
            for (df, dot_row) in dots.iter().enumerate() {
                let row = f + df;
                let res_off = row * total_c + oc_abs;
                let dv = f32x4::from_slice(simd, dot_row) + bv;
                let rv = f32x4::from_slice(simd, &residual_in[res_off..res_off + 4]);
                if let Some(dst) = band.row_mut(row) {
                    dv.mul_add(gv, rv).store_slice(&mut dst[oc..oc + 4]);
                }
            }
            f += 4;
        }
        while f < frames {
            let [dot_row] =
                dot_4rows_sequential_ic(w_quad, [&mid_buf[f * mid_c..(f + 1) * mid_c]], mid_c);
            let res_off = f * total_c + oc_abs;
            let dv = f32x4::from_slice(simd, &dot_row) + bv;
            let rv = f32x4::from_slice(simd, &residual_in[res_off..res_off + 4]);
            if let Some(dst) = band.row_mut(f) {
                dv.mul_add(gv, rv).store_slice(&mut dst[oc..oc + 4]);
            }
            f += 1;
        }
    }

    for oc in (tail_quads * 4)..count {
        let oc_abs = oc_abs_base + oc;
        let w_row = &w_slice[oc * mid_c..(oc + 1) * mid_c];
        let b = b_slice[oc];
        let g = g_slice[oc];
        let mut f = 0_usize;
        while f + 4 <= frames {
            let x_rows: [&[f32]; 4] =
                core::array::from_fn(|df| &mid_buf[(f + df) * mid_c..(f + df + 1) * mid_c]);
            let dots = dot_1row_sequential_ic(w_row, x_rows, mid_c);
            for (df, &val) in dots.iter().enumerate() {
                let row = f + df;
                if let Some(dst) = band.row_mut(row) {
                    dst[oc] = (val + b).mul_add(g, residual_in[row * total_c + oc_abs]);
                }
            }
            f += 4;
        }
        while f < frames {
            let [dot] =
                dot_1row_sequential_ic(w_row, [&mid_buf[f * mid_c..(f + 1) * mid_c]], mid_c);
            if let Some(dst) = band.row_mut(f) {
                dst[oc] = (dot + b).mul_add(g, residual_in[f * total_c + oc_abs]);
            }
            f += 1;
        }
    }
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
fn rvq_argmin_simd<S: Simd>(
    simd: S,
    cb: &[f32],
    sq: &[f32],
    r: &[f32],
    codebook_size: usize,
    d: usize,
) -> Option<usize> {
    let mut best_e = 0_usize;
    let mut best_sc = f32::INFINITY;
    let quads = codebook_size / 4;
    for q_idx in 0..quads {
        let e_base = q_idx * 4;
        let w_base = e_base * d;
        let dots = dot_four_rows_f32_simd(
            simd,
            &cb[w_base..w_base + d],
            &cb[w_base + d..w_base + 2 * d],
            &cb[w_base + 2 * d..w_base + 3 * d],
            &cb[w_base + 3 * d..w_base + 4 * d],
            r,
            [0.0_f32; 4],
        );
        for (k, &dot) in dots.iter().enumerate() {
            let e = e_base + k;
            let sc = (-2.0_f32).mul_add(dot, sq[e]);
            if !sc.is_finite() {
                return None;
            }
            if sc < best_sc {
                best_sc = sc;
                best_e = e;
            }
        }
    }
    for e in (quads * 4)..codebook_size {
        let c = &cb[e * d..(e + 1) * d];
        let dot = dot_f32_simd(simd, r, c, 0.0_f32);
        let sc = (-2.0_f32).mul_add(dot, sq[e]);
        if !sc.is_finite() {
            return None;
        }
        if sc < best_sc {
            best_sc = sc;
            best_e = e;
        }
    }
    Some(best_e)
}

/// Samples per 12.5 Hz codec frame at 24 kHz (`1920`).
pub const TOKENIZER_HOP_24K: usize = 1920;
/// Samples per 12.5 Hz codec frame at 48 kHz (`3840`).
pub const TOKENIZER_HOP_48K: usize = 3840;

/// Decimate a 48 kHz mono waveform 2:1 to 24 kHz (`ref_audio_24k`) for
/// `VoiceDesign` reference extraction when a 48 kHz codec is active.
#[must_use]
pub fn decimate_48k_to_24k(samples_48k: &[f32]) -> Vec<f32> {
    let pairs = samples_48k.len() / 2;
    let mut out = Vec::with_capacity(pairs);
    for i in 0..pairs {
        out.push(f32::midpoint(samples_48k[2 * i], samples_48k[2 * i + 1]));
    }
    out
}

/// Padding mode for causal 1D convolutions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    /// Zero padding on left/right boundaries (`SEANet` and DAC decoder).
    Constant,
    /// Edge replication padding (Mimi encoder `k = 4, s = 2` downsample).
    Replicate,
}

fn pack_conv_okic(weight: &[f32], out_c: usize, in_c: usize, kernel: usize) -> Vec<f32> {
    let mut okic = vec![0.0_f32; weight.len()];
    let stride_oc = in_c * kernel;
    for oc in 0..out_c {
        let src_oc = &weight[oc * stride_oc..(oc + 1) * stride_oc];
        let dst_oc = &mut okic[oc * stride_oc..(oc + 1) * stride_oc];
        for ic in 0..in_c {
            let src_ic = &src_oc[ic * kernel..(ic + 1) * kernel];
            for (k, &v) in src_ic.iter().enumerate() {
                dst_oc[k * in_c + ic] = v;
            }
        }
    }
    okic
}

fn pack_conv_weights(weight: &[f32], out_c: usize, in_c: usize, kernel: usize) -> Vec<f32> {
    if out_c < 16 {
        return pack_conv_okic(weight, out_c, in_c, kernel);
    }
    let mut packed = vec![0.0_f32; weight.len()];
    let oc_blocks = out_c.div_ceil(16);
    let stride_oc = in_c * kernel;
    for oc_blk in 0..oc_blocks {
        let oc_base = oc_blk * 16;
        let lane_w = 16.min(out_c - oc_base);
        let blk_base = oc_base * kernel * in_c;
        for k in 0..kernel {
            let k_dst = blk_base + k * in_c * lane_w;
            for ic in 0..in_c {
                let ic_dst = k_dst + ic * lane_w;
                for lane in 0..lane_w {
                    let oc = oc_base + lane;
                    packed[ic_dst + lane] = weight[oc * stride_oc + ic * kernel + k];
                }
            }
        }
    }
    packed
}

/// Causal 1D convolution layer (`[out_c, in_c, kernel]` row-major weights,
/// with optional load-time `[out_c, kernel, in_c]` layout for `kernel > 1`).
#[derive(Clone, Debug)]
pub struct CausalConv1d {
    /// Output channels.
    pub out_c: usize,
    /// Input channels.
    pub in_c: usize,
    /// Kernel width.
    pub kernel: usize,
    /// Dilation factor (`>= 1`).
    pub dilation: usize,
    /// Stride (`>= 1`).
    pub stride: usize,
    /// Padding mode.
    pub pad_mode: PadMode,
    /// Weights `[out_c * in_c * kernel]`.
    pub weight: Vec<f32>,
    /// Pre-repacked `[out_c, kernel, in_c]` weights when `kernel > 1` (`None` for `kernel == 1` or raw struct literals).
    pub weight_okic: Option<Vec<f32>>,
    /// Optional bias `[out_c]`.
    pub bias: Option<Vec<f32>>,
}

impl CausalConv1d {
    /// Construct a `CausalConv1d` from `[out_c, in_c, kernel]` weights,
    /// repacking into `[out_c, kernel, in_c]` order at load time when `kernel > 1`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit convolution geometry and owned weights avoid an extra configuration struct."
    )]
    pub fn from_oc_ic_k(
        out_c: usize,
        in_c: usize,
        kernel: usize,
        dilation: usize,
        stride: usize,
        pad_mode: PadMode,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> io::Result<Self> {
        Self::from_oc_ic_k_inner(
            out_c, in_c, kernel, dilation, stride, pad_mode, weight, bias, false,
        )
    }

    /// Construct a `CausalConv1d` from `[out_c, in_c, kernel]` weights,
    /// dropping the duplicate unpacked `weight` when `weight_okic` (`kernel > 1`) is populated.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit convolution geometry and owned weights avoid an extra configuration struct."
    )]
    pub fn from_oc_ic_k_packed_only(
        out_c: usize,
        in_c: usize,
        kernel: usize,
        dilation: usize,
        stride: usize,
        pad_mode: PadMode,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    ) -> io::Result<Self> {
        Self::from_oc_ic_k_inner(
            out_c, in_c, kernel, dilation, stride, pad_mode, weight, bias, true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shared internal constructor for retained vs packed-only weight storage."
    )]
    fn from_oc_ic_k_inner(
        out_c: usize,
        in_c: usize,
        kernel: usize,
        dilation: usize,
        stride: usize,
        pad_mode: PadMode,
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
        drop_unpacked_when_packed: bool,
    ) -> io::Result<Self> {
        let expected = out_c
            .checked_mul(in_c)
            .and_then(|v| v.checked_mul(kernel))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "CausalConv1d weight dimensions overflow.",
                )
            })?;
        if out_c == 0
            || in_c == 0
            || kernel == 0
            || dilation == 0
            || stride == 0
            || weight.len() != expected
            || bias.as_ref().is_some_and(|b| b.len() != out_c)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CausalConv1d dimensions.",
            ));
        }
        let weight_okic =
            (kernel > 1 || out_c >= 16).then(|| pack_conv_weights(&weight, out_c, in_c, kernel));
        let weight = if drop_unpacked_when_packed && weight_okic.is_some() {
            Vec::new()
        } else {
            weight
        };
        Ok(Self {
            out_c,
            in_c,
            kernel,
            dilation,
            stride,
            pad_mode,
            weight,
            weight_okic,
            bias,
        })
    }

    fn weights_valid(&self, expected: Option<usize>) -> bool {
        match self.weight_okic.as_deref() {
            Some(okic) => {
                expected == Some(okic.len())
                    && (self.weight.is_empty() || self.weight.len() == okic.len())
            }
            None => expected == Some(self.weight.len()),
        }
    }

    /// Effective dilated kernel span `(kernel - 1) * dilation + 1`.
    #[must_use]
    pub const fn kernel_eff(&self) -> usize {
        (self.kernel - 1) * self.dilation + 1
    }

    /// Left-context frame count `(kernel - 1) * dilation` required for `stride == 1` streaming.
    #[must_use]
    pub const fn stream_context_frames(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// Offline causal forward pass on `[frames, in_c]` time-first input.
    pub fn forward(&self, input: &[f32], frames: usize) -> io::Result<(Vec<f32>, usize)> {
        self.forward_parallel(input, frames, 1)
    }

    /// Offline forward pass using bounded workers for independent output frames.
    pub fn forward_parallel(
        &self,
        input: &[f32],
        frames: usize,
        threads: usize,
    ) -> io::Result<(Vec<f32>, usize)> {
        self.forward_parallel_with_activation(input, frames, threads, None)
    }

    pub(crate) fn forward_parallel_with_activation(
        &self,
        input: &[f32],
        frames: usize,
        threads: usize,
        activate: Option<fn(&mut [f32], usize)>,
    ) -> io::Result<(Vec<f32>, usize)> {
        let expected = self
            .out_c
            .checked_mul(self.in_c)
            .and_then(|v| v.checked_mul(self.kernel));
        if frames == 0
            || self.in_c == 0
            || self.out_c == 0
            || self.stride == 0
            || self.dilation == 0
            || self.kernel == 0
            || input.len() != frames * self.in_c
            || !self.weights_valid(expected)
            || self.bias.as_ref().is_some_and(|b| b.len() != self.out_c)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CausalConv1d dimensions.",
            ));
        }
        let k_eff = self.kernel_eff();
        let pad_left = k_eff.saturating_sub(self.stride);
        let out_frames = (frames + pad_left - k_eff).div_ceil(self.stride) + 1;
        let ideal_len = (out_frames - 1) * self.stride + k_eff - pad_left;
        let extra_pad = ideal_len.saturating_sub(frames);
        if pad_left == 0 && extra_pad == 0 && activate.is_none() {
            let mut out = Vec::new();
            self.compute_frames_into(input, out_frames, self.stride, threads, None, &mut out);
            return Ok((out, out_frames));
        }
        let padded_len = pad_left + frames + extra_pad;

        let mut padded = Vec::with_capacity(padded_len * self.in_c);
        padded.resize(pad_left * self.in_c, 0.0);
        padded.extend_from_slice(input);
        if let Some(activate) = activate {
            activate(&mut padded[pad_left * self.in_c..], threads);
        }
        padded.resize(padded_len * self.in_c, 0.0);
        if self.pad_mode == PadMode::Replicate {
            let (left, rest) = padded.split_at_mut(pad_left * self.in_c);
            let (body, right) = rest.split_at_mut(input.len());
            for frame in left.chunks_exact_mut(self.in_c) {
                frame.copy_from_slice(&body[..self.in_c]);
            }
            for frame in right.chunks_exact_mut(self.in_c) {
                frame.copy_from_slice(&body[body.len() - self.in_c..]);
            }
        }

        let mut out = Vec::new();
        self.compute_frames_into(&padded, out_frames, self.stride, threads, None, &mut out);
        Ok((out, out_frames))
    }

    /// Stateful streaming causal forward pass (`stride == 1`) updating `state` (`[L, in_c]`) in place.
    pub fn forward_stream(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut [f32],
    ) -> io::Result<Vec<f32>> {
        self.forward_stream_parallel(input, frames, state, 1)
    }

    /// Stream independent output frames on bounded workers, preserving context order.
    pub fn forward_stream_parallel(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut [f32],
        threads: usize,
    ) -> io::Result<Vec<f32>> {
        let mut ext = Vec::new();
        let mut out = Vec::new();
        self.forward_stream_into(input, frames, state, threads, &mut ext, &mut out)?;
        Ok(out)
    }

    pub(crate) fn forward_stream_into(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut [f32],
        threads: usize,
        ext_scratch: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        self.forward_stream_into_with_activations(
            input,
            frames,
            state,
            threads,
            ext_scratch,
            None,
            None,
            None,
            out,
        )
    }

    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "Reuses caller-owned context scratch and optional skip residual without extra allocations."
    )]
    pub(crate) fn forward_stream_into_with_residual(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut [f32],
        threads: usize,
        ext_scratch: &mut Vec<f32>,
        residual: Option<&[f32]>,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        self.forward_stream_into_with_activations(
            input,
            frames,
            state,
            threads,
            ext_scratch,
            residual,
            None,
            None,
            out,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shares streaming geometry checks for causal convolution, residuals and fused activations."
    )]
    fn forward_stream_into_with_activations(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut [f32],
        threads: usize,
        ext_scratch: &mut Vec<f32>,
        residual: Option<&[f32]>,
        pre_snake: Option<&SnakeBeta>,
        post_snake: Option<&SnakeBeta>,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        self.forward_stream_into_with_dual_activations(
            input,
            frames,
            state,
            threads,
            ext_scratch,
            residual,
            pre_snake,
            None,
            post_snake,
            None,
            out,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shares streaming geometry checks for causal convolution, residuals, precomputed context and dual fused activations."
    )]
    fn forward_stream_into_with_dual_activations(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut [f32],
        threads: usize,
        ext_scratch: &mut Vec<f32>,
        residual: Option<&[f32]>,
        pre_snake: Option<&SnakeBeta>,
        precomputed_ext: Option<&mut [f32]>,
        post_snake: Option<&SnakeBeta>,
        next_pre_snake: Option<(&SnakeBeta, &mut [f32])>,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        let ctx_frames = self.stream_context_frames();
        let expected = self
            .out_c
            .checked_mul(self.in_c)
            .and_then(|v| v.checked_mul(self.kernel));
        if self.stride != 1
            || self.in_c == 0
            || self.out_c == 0
            || self.kernel == 0
            || self.dilation == 0
            || frames == 0
            || input.len() != frames * self.in_c
            || state.len() != ctx_frames * self.in_c
            || !self.weights_valid(expected)
            || self.bias.as_ref().is_some_and(|b| b.len() != self.out_c)
            || residual.is_some_and(|r| r.len() != frames * self.out_c)
            || pre_snake.is_some_and(|s| s.a.len() != self.in_c || s.inv_b.len() != self.in_c)
            || precomputed_ext
                .as_ref()
                .is_some_and(|ext| ext.len() != state.len() + input.len())
            || post_snake.is_some_and(|s| s.a.len() != self.out_c || s.inv_b.len() != self.out_c)
            || next_pre_snake.as_ref().is_some_and(|(s, dst)| {
                s.a.len() != self.out_c
                    || s.inv_b.len() != self.out_c
                    || dst.len() != frames * self.out_c
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid streaming CausalConv1d state or input.",
            ));
        }

        let out_len = frames * self.out_c;
        if out.len() < out_len {
            out.resize(out_len, 0.0_f32);
        } else {
            out.truncate(out_len);
        }

        if let Some(pre_ext) = precomputed_ext {
            pre_ext[..state.len()].copy_from_slice(state);
            state.copy_from_slice(&pre_ext[input.len()..]);
            self.compute_frames_slice(
                pre_ext,
                frames,
                1,
                threads,
                residual,
                post_snake,
                next_pre_snake,
                out,
            );
        } else if let Some(snake) = pre_snake {
            // Activation already needs to write the new frames. Write them into
            // the causal window after the saved, already activated history, so
            // the convolution can dispatch once over the entire chunk.
            ext_scratch.resize(state.len() + input.len(), 0.0);
            let (history, activated) = ext_scratch.split_at_mut(state.len());
            history.copy_from_slice(state);
            snake.apply_from_into_slice(input, activated, frames, threads);
            state.copy_from_slice(&ext_scratch[input.len()..]);
            self.compute_frames_slice(
                ext_scratch,
                frames,
                1,
                threads,
                residual,
                post_snake,
                next_pre_snake,
                out,
            );
        } else if ctx_frames == 0 {
            self.compute_frames_slice(
                input,
                frames,
                1,
                threads,
                residual,
                post_snake,
                next_pre_snake,
                &mut out[..out_len],
            );
        } else if frames > ctx_frames {
            let ctx_elems = ctx_frames * self.in_c;
            ext_scratch.clear();
            ext_scratch.reserve(2 * ctx_elems);
            ext_scratch.extend_from_slice(state);
            ext_scratch.extend_from_slice(&input[..ctx_elems]);
            state.copy_from_slice(&input[(frames - ctx_frames) * self.in_c..]);

            let prefix_out_len = ctx_frames * self.out_c;
            let (out_prefix, out_interior) = out[..out_len].split_at_mut(prefix_out_len);
            let (res_prefix, res_interior) = match residual {
                Some(r) => {
                    let (head, tail) = r.split_at(prefix_out_len);
                    (Some(head), Some(tail))
                }
                None => (None, None),
            };
            let (next_prefix, next_interior) = match next_pre_snake {
                Some((s, dst)) => {
                    let (head, tail) = dst.split_at_mut(prefix_out_len);
                    (Some((s, head)), Some((s, tail)))
                }
                None => (None, None),
            };
            self.compute_frames_slice(
                ext_scratch,
                ctx_frames,
                1,
                threads,
                res_prefix,
                post_snake,
                next_prefix,
                out_prefix,
            );
            self.compute_frames_slice(
                input,
                frames - ctx_frames,
                1,
                threads,
                res_interior,
                post_snake,
                next_interior,
                out_interior,
            );
        } else {
            let ext = update_stream_context(state, input, ext_scratch);
            self.compute_frames_slice(
                ext,
                frames,
                1,
                threads,
                residual,
                post_snake,
                next_pre_snake,
                &mut out[..out_len],
            );
        }
        Ok(())
    }

    fn compute_frames_into(
        &self,
        ext: &[f32],
        out_frames: usize,
        stride: usize,
        threads: usize,
        residual: Option<&[f32]>,
        out: &mut Vec<f32>,
    ) {
        let out_len = out_frames * self.out_c;
        if out.len() < out_len {
            out.resize(out_len, 0.0_f32);
        } else {
            out.truncate(out_len);
        }
        self.compute_frames_slice(
            ext,
            out_frames,
            stride,
            threads,
            residual,
            None,
            None,
            &mut out[..out_len],
        );
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Dispatches pre-sized output slices for offline, zero-copy interior, and dual fused epilogue paths."
    )]
    fn compute_frames_slice(
        &self,
        ext: &[f32],
        out_frames: usize,
        stride: usize,
        threads: usize,
        residual: Option<&[f32]>,
        post_snake: Option<&SnakeBeta>,
        next_pre_snake: Option<(&SnakeBeta, &mut [f32])>,
        out: &mut [f32],
    ) {
        const OC_PARALLEL_THRESHOLD_BYTES: usize = 1_048_576;
        const OC_PARALLEL_LARGE_BYTES: usize = 4_194_304;
        const OC_PARALLEL_MAX_FRAMES: usize = 320;
        const OC_PARALLEL_LARGE_MAX_FRAMES: usize = 2048;
        const OC_PARALLEL_SCRATCH_MAX_ELEMS: usize = 4_194_304;

        let packed_16 = self.out_c >= 16;
        let packed_fallback;
        let weight_packed: &[f32] = if let Some(okic) = self.weight_okic.as_deref() {
            okic
        } else if packed_16 {
            packed_fallback = pack_conv_weights(&self.weight, self.out_c, self.in_c, self.kernel);
            &packed_fallback
        } else if self.kernel == 1 {
            &self.weight
        } else {
            packed_fallback = pack_conv_okic(&self.weight, self.out_c, self.in_c, self.kernel);
            &packed_fallback
        };

        let level = Level::new();
        let bias = self.bias.as_deref();
        let geom = (self.in_c, self.kernel, self.dilation);
        let k_in_c = self.kernel * self.in_c;
        let active_threads = threads.clamp(1, 18);
        let weight_len = weight_packed.len();
        let weight_bytes = weight_len.saturating_mul(size_of::<f32>());
        let work = out_frames.saturating_mul(weight_len);
        let oc_max_frames = if weight_bytes >= OC_PARALLEL_LARGE_BYTES {
            (OC_PARALLEL_SCRATCH_MAX_ELEMS / self.out_c.max(1))
                .clamp(OC_PARALLEL_MAX_FRAMES, OC_PARALLEL_LARGE_MAX_FRAMES)
        } else {
            OC_PARALLEL_MAX_FRAMES
        };
        let oc_align = if packed_16 { 16 } else { 4 };

        // Low-frame / large-weight stages (`conv_pre`, Block 0, TTFA `count = 1..4`):
        // scatter each worker's `[oc..oc+16]` columns directly into time-first `out`
        // via disjoint `TimeFirstBand`s in a single `row_workers` barrier.
        if active_threads > 1
            && out_frames <= oc_max_frames
            && weight_bytes >= OC_PARALLEL_THRESHOLD_BYTES
            && self.out_c > 4
        {
            if out_frames == 1 {
                if let Some((n_snake, n_out)) = next_pre_snake {
                    let n_blocks = self.out_c.div_ceil(oc_align);
                    let blocks_per_worker = n_blocks.div_ceil(active_threads).max(1);
                    let chunk_elems = blocks_per_worker * oc_align;
                    let mut tasks: Vec<(usize, &mut [f32], &mut [f32])> = out
                        .chunks_mut(chunk_elems)
                        .zip(n_out.chunks_mut(chunk_elems))
                        .enumerate()
                        .map(|(i, (o, no))| (i * chunk_elems, o, no))
                        .collect();
                    row_workers::run_slice_aligned(
                        &mut tasks,
                        active_threads,
                        1,
                        &|_, worker_tasks| {
                            for (oc_off, out_rows, n_out_rows) in worker_tasks {
                                let oc_off = *oc_off;
                                let rows = out_rows.len();
                                let w_slice =
                                    &weight_packed[oc_off * k_in_c..(oc_off + rows) * k_in_c];
                                let b_slice = bias.map(|b| &b[oc_off..oc_off + rows]);
                                let r_slice = residual.map(|r| &r[oc_off..oc_off + rows]);
                                let snake_slice = post_snake.map(|s| {
                                    (&s.a[oc_off..oc_off + rows], &s.inv_b[oc_off..oc_off + rows])
                                });
                                let n_snake_slice = (
                                    &n_snake.a[oc_off..oc_off + rows],
                                    &n_snake.inv_b[oc_off..oc_off + rows],
                                );
                                dispatch!(
                                    level,
                                    simd => conv1d_oc_outer_time_first_simd(
                                        simd,
                                        w_slice,
                                        b_slice,
                                        r_slice,
                                        snake_slice,
                                        Some(n_snake_slice),
                                        ext,
                                        (0, 1, stride, packed_16),
                                        geom,
                                        out_rows,
                                        Some(n_out_rows),
                                    )
                                );
                            }
                        },
                    );
                } else {
                    row_workers::run_aligned(out, active_threads, oc_align, &|oc_off, out_rows| {
                        let rows = out_rows.len();
                        let w_slice = &weight_packed[oc_off * k_in_c..(oc_off + rows) * k_in_c];
                        let b_slice = bias.map(|b| &b[oc_off..oc_off + rows]);
                        let r_slice = residual.map(|r| &r[oc_off..oc_off + rows]);
                        let snake_slice = post_snake.map(|s| {
                            (&s.a[oc_off..oc_off + rows], &s.inv_b[oc_off..oc_off + rows])
                        });
                        dispatch!(
                            level,
                            simd => conv1d_oc_outer_time_first_simd(
                                simd,
                                w_slice,
                                b_slice,
                                r_slice,
                                snake_slice,
                                None,
                                ext,
                                (0, 1, stride, packed_16),
                                geom,
                                out_rows,
                                None,
                            )
                        );
                    });
                }
                return;
            }
            if let Some(out_bands) =
                conv_kernels::split_time_first_bands(out, out_frames, self.out_c, oc_align)
            {
                let (next_snake_ref, mut dual_bands): (
                    Option<&SnakeBeta>,
                    Vec<DualTimeFirstBand<'_>>,
                ) = if let Some((n_snake, n_out)) = next_pre_snake
                    && let Some(next_bands) = conv_kernels::split_time_first_bands(
                        n_out, out_frames, self.out_c, oc_align,
                    ) {
                    (
                        Some(n_snake),
                        out_bands
                            .into_iter()
                            .zip(next_bands)
                            .map(|(o, n)| DualTimeFirstBand {
                                out: o,
                                next: Some(n),
                            })
                            .collect(),
                    )
                } else {
                    (
                        None,
                        out_bands
                            .into_iter()
                            .map(|o| DualTimeFirstBand { out: o, next: None })
                            .collect(),
                    )
                };
                row_workers::run_slice_aligned(
                    &mut dual_bands,
                    active_threads,
                    1,
                    &|_, worker_bands| {
                        let full_16_count = if packed_16 {
                            worker_bands
                                .iter()
                                .take_while(|b| b.out.col_len() == 16)
                                .count()
                        } else {
                            0
                        };
                        let multi_count = if out_frames >= 2 && full_16_count >= 2 {
                            dispatch!(
                                level,
                                simd => conv1d_oc_bands_multi_simd(
                                    simd,
                                    weight_packed,
                                    bias,
                                    residual,
                                    post_snake,
                                    next_snake_ref,
                                    ext,
                                    (out_frames, stride, self.out_c),
                                    geom,
                                    &mut worker_bands[..full_16_count],
                                )
                            );
                            full_16_count
                        } else {
                            0
                        };
                        for band in &mut worker_bands[multi_count..] {
                            dispatch!(
                                level,
                                simd => conv1d_oc_band_simd(
                                    simd,
                                    weight_packed,
                                    bias,
                                    residual,
                                    post_snake,
                                    next_snake_ref,
                                    ext,
                                    (out_frames, stride, packed_16, self.out_c),
                                    geom,
                                    band,
                                )
                            );
                        }
                    },
                );
                return;
            }
        }

        let workers = frame_workers(threads, out_frames, work);
        let snake_full = post_snake.map(|s| (s.a.as_slice(), s.inv_b.as_slice()));
        if let Some((n_snake, n_out)) = next_pre_snake {
            let n_snake_full = (n_snake.a.as_slice(), n_snake.inv_b.as_slice());
            let chunk_frames = out_frames.div_ceil(workers).max(1);
            let chunk_elems = chunk_frames * self.out_c;
            let mut tasks: [Option<(usize, &mut [f32], &mut [f32])>; 18] =
                core::array::from_fn(|_| None);
            let mut task_count = 0_usize;
            for (i, (o, no)) in out
                .chunks_mut(chunk_elems)
                .zip(n_out.chunks_mut(chunk_elems))
                .enumerate()
            {
                tasks[i] = Some((i * chunk_elems, o, no));
                task_count += 1;
            }
            row_workers::run_slice_aligned(
                &mut tasks[..task_count],
                workers,
                1,
                &|_, worker_tasks| {
                    for (offset, output, next_output) in worker_tasks.iter_mut().flatten() {
                        let offset = *offset;
                        let first_frame = offset / self.out_c;
                        let worker_frames = output.len() / self.out_c;
                        let res_slice = residual.map(|r| &r[offset..offset + output.len()]);
                        let output: &mut [f32] = output;
                        let next_output: &mut [f32] = next_output;
                        dispatch!(
                            level,
                            simd => conv1d_oc_outer_time_first_simd(
                                simd,
                                weight_packed,
                                bias,
                                res_slice,
                                snake_full,
                                Some(n_snake_full),
                                ext,
                                (first_frame, worker_frames, stride, packed_16),
                                geom,
                                output,
                                Some(next_output),
                            )
                        );
                    }
                },
            );
        } else {
            row_workers::run_aligned(out, workers, self.out_c, &|offset, output| {
                let first_frame = offset / self.out_c;
                let worker_frames = output.len() / self.out_c;
                let res_slice = residual.map(|r| &r[offset..offset + output.len()]);
                dispatch!(
                    level,
                    simd => conv1d_oc_outer_time_first_simd(
                        simd,
                        weight_packed,
                        bias,
                        res_slice,
                        snake_full,
                        None,
                        ext,
                        (first_frame, worker_frames, stride, packed_16),
                        geom,
                        output,
                        None,
                    )
                );
            });
        }
    }
}

fn update_stream_context<'a>(
    state: &mut [f32],
    input: &'a [f32],
    ext_buf: &'a mut Vec<f32>,
) -> &'a [f32] {
    if state.is_empty() {
        return input;
    }
    ext_buf.clear();
    ext_buf.reserve(state.len() + input.len());
    ext_buf.extend_from_slice(state);
    ext_buf.extend_from_slice(input);
    state.copy_from_slice(&ext_buf[input.len()..]);
    ext_buf
}

/// Causal 1D transposed convolution (pre-packed `[phase, oc_block(16), k_tap, ic, oc_lane]` layout).
#[derive(Clone, Debug)]
pub struct CausalTransConv1d {
    /// Input channels.
    pub in_c: usize,
    /// Output channels.
    pub out_c: usize,
    /// Kernel width (`>= stride`).
    pub kernel: usize,
    /// Upsampling stride (`>= 1`).
    pub stride: usize,
    /// Weights `[kernel * in_c * out_c]` in `[phase, oc_block(16), k_tap(descending k), ic, oc_lane]` order.
    pub weight: Vec<f32>,
    /// Optional bias `[out_c]`.
    pub bias: Option<Vec<f32>>,
}

impl CausalTransConv1d {
    /// Construct a `CausalTransConv1d` from `PyTorch`/`GGUF` `[in_c, out_c, kernel]` weights,
    /// pre-packing into `[phase, oc_block(16), k_tap(descending k = ascending t), ic, oc_lane]` order
    /// for zero-spill phase-blocked gather GEMM.
    pub fn from_ic_oc_k(
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: usize,
        weight_ic_oc_k: &[f32],
        bias: Option<Vec<f32>>,
    ) -> io::Result<Self> {
        let expected = in_c
            .checked_mul(out_c)
            .and_then(|v| v.checked_mul(kernel))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "CausalTransConv1d weight dimensions overflow.",
                )
            })?;
        if in_c == 0
            || out_c == 0
            || kernel == 0
            || stride == 0
            || kernel < stride
            || weight_ic_oc_k.len() != expected
            || bias.as_ref().is_some_and(|b| b.len() != out_c)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CausalTransConv1d dimensions.",
            ));
        }
        let mut weight = vec![0.0_f32; expected];
        let oc_blocks = out_c.div_ceil(16);
        for phase in 0..stride {
            let n_taps = trans_conv_phase_taps(kernel, stride, phase);
            let phase_base = trans_conv_phase_tap_offset(kernel, stride, phase) * in_c * out_c;
            for oc_blk in 0..oc_blocks {
                let oc_base = oc_blk * 16;
                let lane_w = 16.min(out_c - oc_base);
                let blk_base = phase_base + oc_base * n_taps * in_c;
                for tap_idx in 0..n_taps {
                    let m = n_taps - 1 - tap_idx;
                    let k = m * stride + phase;
                    let tap_dst = blk_base + tap_idx * in_c * lane_w;
                    for ic in 0..in_c {
                        let ic_dst = tap_dst + ic * lane_w;
                        for lane in 0..lane_w {
                            let oc = oc_base + lane;
                            weight[ic_dst + lane] = weight_ic_oc_k[(ic * out_c + oc) * kernel + k];
                        }
                    }
                }
            }
        }
        Ok(Self {
            in_c,
            out_c,
            kernel,
            stride,
            weight,
            bias,
        })
    }

    /// Overlap carry frames `kernel - stride` retained across streaming chunks.
    #[must_use]
    pub const fn carry_frames(&self) -> usize {
        self.kernel.saturating_sub(self.stride)
    }

    /// Offline causal transposed convolution on `[frames, in_c]` time-first input,
    /// returning `[frames * stride, out_c]`.
    pub fn forward(&self, input: &[f32], frames: usize) -> io::Result<(Vec<f32>, usize)> {
        self.forward_parallel(input, frames, 1)
    }

    /// Offline transposed convolution using bounded workers over output windows.
    pub fn forward_parallel(
        &self,
        input: &[f32],
        frames: usize,
        threads: usize,
    ) -> io::Result<(Vec<f32>, usize)> {
        let mut carry = Vec::new();
        let mut out = Vec::new();
        let out_frames = self.forward_into(input, frames, threads, &mut carry, &mut out)?;
        Ok((out, out_frames))
    }

    pub(crate) fn forward_into(
        &self,
        input: &[f32],
        frames: usize,
        threads: usize,
        carry_scratch: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> io::Result<usize> {
        let carry_len = self.carry_frames() * self.out_c;
        carry_scratch.clear();
        carry_scratch.resize(carry_len, 0.0_f32);
        self.forward_stream_into(input, frames, &mut carry_scratch[..carry_len], threads, out)?;
        Ok(frames * self.stride)
    }

    /// Stateful streaming causal transposed convolution updating `carry` (`[kernel - stride, out_c]`).
    pub fn forward_stream(
        &self,
        input: &[f32],
        frames: usize,
        carry: &mut [f32],
    ) -> io::Result<Vec<f32>> {
        self.forward_stream_parallel(input, frames, carry, 1)
    }

    /// Stream disjoint output windows while retaining source-frame and FMA order.
    pub fn forward_stream_parallel(
        &self,
        input: &[f32],
        frames: usize,
        carry: &mut [f32],
        threads: usize,
    ) -> io::Result<Vec<f32>> {
        let mut raw = Vec::new();
        self.forward_stream_into(input, frames, carry, threads, &mut raw)?;
        Ok(raw)
    }

    pub(crate) fn forward_stream_into(
        &self,
        input: &[f32],
        frames: usize,
        carry: &mut [f32],
        threads: usize,
        raw: &mut Vec<f32>,
    ) -> io::Result<()> {
        const PHASE_OC_SCRATCH_MAX_ELEMS: usize = 524_288;
        const PHASE_OC_THRESHOLD_BYTES: usize = 1_048_576;

        let trim = self.carry_frames();
        if frames == 0
            || self.in_c == 0
            || self.out_c == 0
            || self.stride == 0
            || self.kernel < self.stride
            || input.len() != frames * self.in_c
            || carry.len() != trim * self.out_c
            || self.weight.len() != self.in_c * self.out_c * self.kernel
            || self.bias.as_ref().is_some_and(|b| b.len() != self.out_c)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid CausalTransConv1d dimensions.",
            ));
        }
        let emit = frames * self.stride;
        let raw_frames = emit + trim;
        let raw_len = raw_frames * self.out_c;
        if raw.len() < raw_len {
            raw.resize(raw_len, 0.0_f32);
        } else {
            raw.truncate(raw_len);
        }

        let level = Level::new();
        let bias_ref = self.bias.as_deref();
        let active_threads = threads.clamp(1, 18);
        let oc_blocks = self.out_c.div_ceil(16);
        let total_tiles = self.stride * oc_blocks;
        let weight_bytes = self.weight.len().saturating_mul(size_of::<f32>());
        let work = frames.saturating_mul(self.weight.len());

        // Low-frame / large-weight stages (Block 0, Upsample, Block 1-2 low count):
        // parallelize across `(phase, oc_block)` directly into disjoint phase-strided
        // `TimeFirstBand`s of `raw` in a single `row_workers` barrier.
        if active_threads > 1
            && total_tiles >= 2
            && work >= 65_536
            && (frames < active_threads * 4
                || (weight_bytes >= PHASE_OC_THRESHOLD_BYTES
                    && raw_frames * self.out_c <= PHASE_OC_SCRATCH_MAX_ELEMS))
        {
            if let Some(mut bands) = conv_kernels::split_phase_time_first_bands(
                raw,
                raw_frames,
                self.out_c,
                self.stride,
                self.kernel,
                frames,
                16,
            ) {
                const PHASE_OC_PANEL_MAX_ELEMS: usize = 524_288;
                let worker_panel_len = if frames >= 2 && self.out_c >= 16 {
                    conv_kernels::ic_panel_total_len(frames, self.in_c)
                        .filter(|&len| len <= PHASE_OC_PANEL_MAX_ELEMS)
                } else {
                    None
                };
                row_workers::run_slice_aligned(
                    &mut bands,
                    active_threads,
                    1,
                    &|_, worker_bands| {
                        let run_bands =
                            |worker_bands: &mut [(usize, conv_kernels::TimeFirstBand<'_>)],
                             packed_panels: Option<&[f32]>| {
                                for (phase, band) in worker_bands {
                                    let phase = *phase;
                                    let n_taps =
                                        trans_conv_phase_taps(self.kernel, self.stride, phase);
                                    let q_count = frames + n_taps - 1;
                                    let oc_base = band.col_start();
                                    let lane_w = band.col_len();
                                    let phase_base = trans_conv_phase_tap_offset(
                                        self.kernel,
                                        self.stride,
                                        phase,
                                    ) * self.in_c
                                        * self.out_c;
                                    let blk_base = phase_base + oc_base * n_taps * self.in_c;
                                    let w_tile = &self.weight
                                        [blk_base..blk_base + n_taps * self.in_c * lane_w];
                                    let bias_blk = bias_ref.map(|b| &b[oc_base..oc_base + lane_w]);
                                    dispatch!(
                                        level,
                                        simd => trans_conv_run_q_range_simd(
                                            simd,
                                            input,
                                            packed_panels,
                                            carry,
                                            w_tile,
                                            bias_blk,
                                            (phase, self.stride, frames, n_taps, self.in_c, self.out_c, oc_base, lane_w),
                                            (0, q_count),
                                            band,
                                            0,
                                        )
                                    );
                                }
                            };
                        if let Some(panel_len) = worker_panel_len
                            && worker_bands.iter().any(|(_, b)| b.col_len() == 16)
                        {
                            with_ic_panel_scratch(panel_len, |panel_buf| {
                                let packed_panels = conv_kernels::pack_ic_panels(
                                    input, self.in_c, self.in_c, frames, panel_buf,
                                )
                                .map(|n| &panel_buf[..n]);
                                run_bands(worker_bands, packed_panels);
                            });
                        } else {
                            run_bands(worker_bands, None);
                        }
                    },
                );
                if trim > 0 {
                    carry.copy_from_slice(&raw[emit * self.out_c..]);
                }
                raw.truncate(emit * self.out_c);
                return Ok(());
            }
        }

        // High-frame / small-weight stages (DAC Blocks 1-3 steady state):
        // split raw output along `stride * out_c` boundaries (`phase == 0` aligned) and
        // run `(q_block, phase)` directly into each worker's disjoint raw slice.
        let workers = frame_workers(threads, raw_frames, work);
        row_workers::run_aligned(raw, workers, self.stride * self.out_c, &|offset, output| {
            const Q_TILE: usize = CONV_F_TILE;
            let first_frame = offset / self.out_c;
            let end_frame = first_frame + output.len() / self.out_c;
            let q_start = first_frame / self.stride;
            let oc_blocks16 = self.out_c / 16;
            let max_n_taps = trans_conv_phase_taps(self.kernel, self.stride, 0);
            let common_mid_start = q_start.max(max_n_taps - 1);
            let common_mid_end = (end_frame / self.stride).min(frames);
            let use_hoisted_panels = oc_blocks16 >= 1
                && common_mid_end.saturating_sub(common_mid_start) >= 2
                && (self.in_c >= 128 || self.stride * oc_blocks16 >= 4)
                && conv_kernels::ic_panel_total_len(CONV_F_PANEL + max_n_taps - 1, self.in_c)
                    .is_some();

            if use_hoisted_panels {
                for q_tile_start in (common_mid_start..common_mid_end).step_by(CONV_F_PANEL) {
                    let q_len = (common_mid_end - q_tile_start).min(CONV_F_PANEL);
                    let t_lo = q_tile_start - (max_n_taps - 1);
                    let t_count = q_len + (max_n_taps - 1);
                    if let Some(panel_len) = conv_kernels::ic_panel_total_len(t_count, self.in_c) {
                        with_ic_panel_scratch(panel_len, |panel_buf| {
                            if conv_kernels::pack_ic_panels(
                                &input[t_lo * self.in_c..],
                                self.in_c,
                                self.in_c,
                                t_count,
                                panel_buf,
                            )
                            .is_none()
                            {
                                return;
                            }
                            for phase in 0..self.stride {
                                let n_taps = trans_conv_phase_taps(self.kernel, self.stride, phase);
                                let q_count = frames + n_taps - 1;
                                let q_end = end_frame
                                    .saturating_sub(phase)
                                    .div_ceil(self.stride)
                                    .min(q_count);
                                let q_begin = q_start.min(q_end);
                                if q_begin >= q_end {
                                    continue;
                                }
                                let phase_base =
                                    trans_conv_phase_tap_offset(self.kernel, self.stride, phase)
                                        * self.in_c
                                        * self.out_c;
                                let band_rows = q_end - q_begin;
                                let phase_off = phase * self.out_c;
                                let w_blk_stride = n_taps * self.in_c * 16;
                                for oc_chunk_start in (0..oc_blocks16).step_by(OC_MULTI_CHUNK) {
                                    let oc_chunk =
                                        (oc_blocks16 - oc_chunk_start).min(OC_MULTI_CHUNK);
                                    let oc_base0 = oc_chunk_start * 16;
                                    let w_phase_slice = &self.weight[phase_base
                                        + oc_base0 * n_taps * self.in_c
                                        ..phase_base
                                            + (oc_base0 + oc_chunk * 16) * n_taps * self.in_c];
                                    with_multi_acc_scratch(oc_chunk * q_len, |acc_buf| {
                                        for tap_idx in 0..n_taps {
                                            let m = n_taps - 1 - tap_idx;
                                            let t_offset = (max_n_taps - 1) - m;
                                            let w_tap_blocks =
                                                &w_phase_slice[tap_idx * self.in_c * 16..];
                                            conv_kernels::gemm_f32_fma_multi_16oc_ic_panels(
                                                w_tap_blocks,
                                                oc_chunk,
                                                w_blk_stride,
                                                panel_buf,
                                                t_count,
                                                t_offset,
                                                self.in_c,
                                                q_len,
                                                acc_buf,
                                                q_len,
                                            );
                                        }
                                        for local_blk in 0..oc_chunk {
                                            let oc_base = oc_base0 + local_blk * 16;
                                            let bias_blk =
                                                bias_ref.map(|b| &b[oc_base..oc_base + 16]);
                                            if let Some(mut band) =
                                                conv_kernels::TimeFirstBand::from_slice_strided(
                                                    &mut output[phase_off..],
                                                    band_rows,
                                                    self.stride * self.out_c,
                                                    oc_base,
                                                    16,
                                                )
                                            {
                                                conv_kernels::scatter_16oc_time_first(
                                                    &acc_buf[local_blk * q_len
                                                        ..(local_blk + 1) * q_len],
                                                    bias_blk,
                                                    None,
                                                    0,
                                                    0,
                                                    q_tile_start - q_begin,
                                                    &mut band,
                                                );
                                            }
                                        }
                                    });
                                }
                            }
                        });
                    }
                }
            }

            for phase in 0..self.stride {
                let n_taps = trans_conv_phase_taps(self.kernel, self.stride, phase);
                let q_count = frames + n_taps - 1;
                let q_end = end_frame
                    .saturating_sub(phase)
                    .div_ceil(self.stride)
                    .min(q_count);
                let q_begin = q_start.min(q_end);
                if q_begin >= q_end {
                    continue;
                }
                let phase_base = trans_conv_phase_tap_offset(self.kernel, self.stride, phase)
                    * self.in_c
                    * self.out_c;
                let band_rows = q_end - q_begin;
                let phase_off = phase * self.out_c;
                for oc_blk in 0..oc_blocks {
                    let oc_base = oc_blk * 16;
                    let lane_w = 16.min(self.out_c - oc_base);
                    let blk_base = phase_base + oc_base * n_taps * self.in_c;
                    let w_tile = &self.weight[blk_base..blk_base + n_taps * self.in_c * lane_w];
                    let bias_blk = bias_ref.map(|b| &b[oc_base..oc_base + lane_w]);
                    if let Some(mut band) = conv_kernels::TimeFirstBand::from_slice_strided(
                        &mut output[phase_off..],
                        band_rows,
                        self.stride * self.out_c,
                        oc_base,
                        lane_w,
                    ) {
                        let ranges: [(usize, usize); 2] = if use_hoisted_panels && lane_w == 16 {
                            [
                                (q_begin, common_mid_start.min(q_end)),
                                (common_mid_end.max(q_begin), q_end),
                            ]
                        } else {
                            [(q_begin, q_end), (0, 0)]
                        };
                        for (range_start, range_end) in ranges {
                            let mut q_chunk = range_start;
                            while q_chunk < range_end {
                                let q_chunk_end = (q_chunk + Q_TILE).min(range_end);
                                dispatch!(
                                    level,
                                    simd => trans_conv_run_q_range_simd(
                                        simd,
                                        input,
                                        None,
                                        carry,
                                        w_tile,
                                        bias_blk,
                                        (phase, self.stride, frames, n_taps, self.in_c, self.out_c, oc_base, lane_w),
                                        (q_chunk, q_chunk_end),
                                        &mut band,
                                        q_begin,
                                    )
                                );
                                q_chunk = q_chunk_end;
                            }
                        }
                    }
                }
            }
        });

        if trim > 0 {
            carry.copy_from_slice(&raw[emit * self.out_c..]);
        }

        raw.truncate(emit * self.out_c);
        Ok(())
    }
}

/// Precomputed `SnakeBeta` activation parameters (`a = exp(alpha)`, `inv_b = 1 / (exp(beta) + 1e-9)`).
#[derive(Clone, Debug)]
pub struct SnakeBeta {
    /// Pre-folded `exp(alpha)` per channel `[channels]`.
    pub a: Vec<f32>,
    /// Pre-folded `1.0 / (exp(beta) + 1e-9)` per channel `[channels]`.
    pub inv_b: Vec<f32>,
}

impl SnakeBeta {
    /// Construct `SnakeBeta` from raw log-space `alpha` and `beta` tensors.
    pub fn from_log_params(alpha: &[f32], beta: &[f32]) -> io::Result<Self> {
        if alpha.is_empty() || alpha.len() != beta.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "SnakeBeta alpha/beta length mismatch.",
            ));
        }
        let a = alpha.iter().map(|&v| v.exp()).collect();
        let inv_b = beta
            .iter()
            .map(|&v| 1.0_f32 / (v.exp() + 1e-9_f32))
            .collect();
        Ok(Self { a, inv_b })
    }

    /// Apply `y = x + sin^2(a * x) * inv_b` in place over `[frames, channels]` time-first data.
    pub fn apply_in_place(&self, data: &mut [f32], frames: usize) -> io::Result<()> {
        self.apply_in_place_parallel(data, frames, 1)
    }

    /// Apply `y = x + sin^2(a * x) * inv_b` in place over `[frames, channels]` time-first data
    /// using up to `threads` reusable frame workers.
    pub fn apply_in_place_parallel(
        &self,
        data: &mut [f32],
        frames: usize,
        threads: usize,
    ) -> io::Result<()> {
        let channels = self.a.len();
        if self.inv_b.len() != channels || frames.checked_mul(channels) != Some(data.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "SnakeBeta input shape mismatch.",
            ));
        }
        if frames == 0 || channels == 0 {
            return Ok(());
        }
        let level = Level::new();
        let workers = if frames <= 1 || data.len() < 4096 {
            1
        } else {
            threads.clamp(1, 18)
        };
        row_workers::run_aligned(data, workers, channels, &|_, slice| {
            dispatch!(
                level,
                simd => snake_beta_slice_simd(simd, slice, channels, &self.a, &self.inv_b)
            );
        });
        Ok(())
    }

    /// Apply `y = x + sin^2(a * x) * inv_b` reading `src` and writing `dst` directly
    /// across up to `threads` reusable frame workers, avoiding a separate input copy.
    pub fn apply_from_into(
        &self,
        src: &[f32],
        dst: &mut Vec<f32>,
        frames: usize,
        threads: usize,
    ) -> io::Result<()> {
        let channels = self.a.len();
        if self.inv_b.len() != channels || frames.checked_mul(channels) != Some(src.len()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "SnakeBeta input shape mismatch.",
            ));
        }
        dst.resize(src.len(), 0.0_f32);
        self.apply_from_into_slice(src, dst, frames, threads);
        Ok(())
    }

    fn apply_from_into_slice(&self, src: &[f32], dst: &mut [f32], frames: usize, threads: usize) {
        let channels = self.a.len();
        if frames == 0 || channels == 0 {
            return;
        }
        let level = Level::new();
        let workers = if frames <= 1 || src.len() < 4096 {
            1
        } else {
            threads.clamp(1, 18)
        };
        row_workers::run_aligned(dst, workers, channels, &|offset, dst_slice| {
            let src_slice = &src[offset..offset + dst_slice.len()];
            dispatch!(
                level,
                simd => snake_beta_copy_slice_simd(
                    simd,
                    src_slice,
                    dst_slice,
                    channels,
                    &self.a,
                    &self.inv_b,
                )
            );
        });
    }
}

/// Dilated DAC residual unit (`act1 -> conv1(k=7, dilation) -> act2 -> conv2(k=1) + skip`).
#[derive(Clone, Debug)]
pub struct DacResUnit {
    /// First `SnakeBeta` activation.
    pub act1: SnakeBeta,
    /// Dilated `k = 7` causal convolution.
    pub conv1: CausalConv1d,
    /// Second `SnakeBeta` activation.
    pub act2: SnakeBeta,
    /// Pointwise `k = 1` convolution.
    pub conv2: CausalConv1d,
}

impl DacResUnit {
    /// Execute a residual unit using bounded convolution workers.
    pub fn forward_stream_parallel(
        &self,
        input: &[f32],
        frames: usize,
        conv1_state: &mut [f32],
        threads: usize,
    ) -> io::Result<Vec<f32>> {
        let mut h = Vec::new();
        h.extend_from_slice(input);
        let mut conv_ext = Vec::new();
        let mut res_buf = Vec::new();
        let mut block_buf = Vec::new();
        self.forward_stream_into(
            &mut h,
            frames,
            conv1_state,
            threads,
            &mut conv_ext,
            &mut res_buf,
            &mut block_buf,
            None,
            false,
            None,
        )?;
        Ok(h)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Reuses caller-owned convolution and residual scratch buffers across all DAC residual units."
    )]
    fn forward_stream_into(
        &self,
        input_and_out: &mut Vec<f32>,
        frames: usize,
        conv1_state: &mut [f32],
        threads: usize,
        conv_ext: &mut Vec<f32>,
        res_buf: &mut Vec<f32>,
        block_buf: &mut Vec<f32>,
        output_activation: Option<&SnakeBeta>,
        use_precomputed_ext: bool,
        next_pre_snake: Option<(&SnakeBeta, usize)>,
    ) -> io::Result<()> {
        if use_precomputed_ext {
            let expected_ext = conv1_state.len() + input_and_out.len();
            if conv_ext.len() < expected_ext {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "Invalid precomputed DacResUnit activation buffer.",
                ));
            }
            self.conv1.forward_stream_into_with_dual_activations(
                input_and_out,
                frames,
                conv1_state,
                threads,
                res_buf,
                None,
                None,
                Some(&mut conv_ext[..expected_ext]),
                Some(&self.act2),
                None,
                block_buf,
            )?;
        } else {
            self.conv1.forward_stream_into_with_activations(
                input_and_out,
                frames,
                conv1_state,
                threads,
                res_buf,
                None,
                Some(&self.act1),
                Some(&self.act2),
                block_buf,
            )?;
        }
        let mut dummy_state = [];
        if let Some((next_act1, next_state_len)) = next_pre_snake {
            let next_act_len = frames * self.conv2.out_c;
            conv_ext.resize(next_state_len + next_act_len, 0.0_f32);
            let mut unused_ext = Vec::new();
            self.conv2.forward_stream_into_with_dual_activations(
                block_buf,
                frames,
                &mut dummy_state,
                threads,
                &mut unused_ext,
                Some(input_and_out),
                None,
                None,
                output_activation,
                Some((next_act1, &mut conv_ext[next_state_len..])),
                res_buf,
            )?;
        } else {
            self.conv2.forward_stream_into_with_activations(
                block_buf,
                frames,
                &mut dummy_state,
                threads,
                conv_ext,
                Some(input_and_out),
                None,
                output_activation,
                res_buf,
            )?;
        }
        std::mem::swap(input_and_out, res_buf);
        Ok(())
    }
}

/// One DAC upsampling block (`snake1 -> CausalTransConv1d -> 3 DacResUnits`).
#[derive(Clone, Debug)]
pub struct DacBlock {
    /// Pre-upsample `SnakeBeta` activation.
    pub snake1: SnakeBeta,
    /// Causal transposed convolution (`kernel = 2 * stride`).
    pub trans_conv: CausalTransConv1d,
    /// Three dilated residual units (`dilations = [1, 3, 9]`).
    pub res_units: [DacResUnit; 3],
}

impl DacBlock {
    /// Execute a DAC block with bounded independent-frame convolution workers,
    /// upsampling `frames` to `frames * stride`.
    pub fn forward_stream_parallel(
        &self,
        input: &[f32],
        frames: usize,
        carry: &mut [f32],
        ru_states: &mut [Vec<f32>; 3],
        threads: usize,
    ) -> io::Result<(Vec<f32>, usize)> {
        let mut conv_ext = Vec::new();
        let mut block_buf = Vec::new();
        let mut res_buf = Vec::new();
        let mut out = Vec::new();
        let out_frames = self.forward_stream_into(
            input,
            frames,
            carry,
            ru_states,
            threads,
            &mut conv_ext,
            &mut block_buf,
            &mut res_buf,
            &mut out,
            false,
            None,
        )?;
        Ok((out, out_frames))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Reuses caller-owned block and residual scratch buffers across DAC upsample stages."
    )]
    fn forward_stream_into(
        &self,
        input: &[f32],
        frames: usize,
        carry: &mut [f32],
        ru_states: &mut [Vec<f32>; 3],
        threads: usize,
        conv_ext: &mut Vec<f32>,
        block_buf: &mut Vec<f32>,
        res_buf: &mut Vec<f32>,
        out: &mut Vec<f32>,
        input_activated: bool,
        output_activation: Option<&SnakeBeta>,
    ) -> io::Result<usize> {
        let activated = if input_activated {
            input
        } else {
            self.snake1
                .apply_from_into(input, block_buf, frames, threads)?;
            block_buf.as_slice()
        };
        self.trans_conv
            .forward_stream_into(activated, frames, carry, threads, out)?;
        let out_frames = frames * self.trans_conv.stride;
        let mut precomputed_next_ext = false;
        for (i, ru) in self.res_units.iter().enumerate() {
            let use_precomputed_ext = precomputed_next_ext;
            let next_pre_snake = if let Some(next_ru) = self.res_units.get(i + 1)
                && ru.conv2.stream_context_frames() == 0
                && ru.conv2.stride == 1
                && next_ru.act1.a.len() == ru.conv2.out_c
                && next_ru.act1.inv_b.len() == ru.conv2.out_c
                && next_ru.conv1.stride == 1
                && next_ru.conv1.in_c == ru.conv2.out_c
                && ru_states[i + 1].len()
                    == next_ru.conv1.stream_context_frames() * next_ru.conv1.in_c
            {
                Some((&next_ru.act1, ru_states[i + 1].len()))
            } else {
                None
            };
            precomputed_next_ext = next_pre_snake.is_some();
            ru.forward_stream_into(
                out,
                out_frames,
                &mut ru_states[i],
                threads,
                conv_ext,
                res_buf,
                block_buf,
                if i + 1 == self.res_units.len() {
                    output_activation
                } else {
                    None
                },
                use_precomputed_ext,
                next_pre_snake,
            )?;
        }
        Ok(out_frames)
    }
}

/// `ConvNeXt` block used in the 12 Hz codec upsample stage.
#[derive(Clone, Debug)]
pub struct ConvNeXtBlock {
    /// Number of channels (`1024`).
    pub channels: usize,
    /// Depthwise causal kernel width (`7`).
    pub kernel: usize,
    /// Depthwise weights `[channels * kernel]`.
    pub dw_weight: Vec<f32>,
    /// Optional pre-packed depthwise weights `[kernel, channels]` for contiguous SIMD loads.
    pub dw_weight_kc: Option<Vec<f32>>,
    /// Depthwise bias `[channels]`.
    pub dw_bias: Vec<f32>,
    /// `LayerNorm` scale `[channels]`.
    pub norm_w: Vec<f32>,
    /// `LayerNorm` bias `[channels]`.
    pub norm_b: Vec<f32>,
    /// Pointwise expansion `[4 * channels, channels]` (`out_c, in_c`), or empty when `pwconv1_w_packed` is populated.
    pub pwconv1_w: Vec<f32>,
    /// Optional pre-packed pointwise expansion `[oc_blk(16), channels, 16]` (+ row-major tail) weights.
    pub pwconv1_w_packed: Option<Vec<f32>>,
    /// Pointwise expansion bias `[4 * channels]`.
    pub pwconv1_b: Vec<f32>,
    /// Pointwise projection `[channels, 4 * channels]` (`out_c, in_c`), or empty when `pwconv2_w_packed` is populated.
    pub pwconv2_w: Vec<f32>,
    /// Optional pre-packed pointwise projection `[oc_blk(16), 4 * channels, 16]` (+ row-major tail) weights.
    pub pwconv2_w_packed: Option<Vec<f32>>,
    /// Pointwise projection bias `[channels]`.
    pub pwconv2_b: Vec<f32>,
    /// `LayerScale` `[channels]`.
    pub gamma: Vec<f32>,
}

impl ConvNeXtBlock {
    /// Pre-pack depthwise `[channels, kernel]` weights into `[kernel, channels]` order
    /// for contiguous 4-channel SIMD loads.
    #[must_use]
    pub fn pack_dw_kc(dw_weight: &[f32], channels: usize, kernel: usize) -> Vec<f32> {
        let mut kc = vec![0.0_f32; dw_weight.len()];
        for ch in 0..channels {
            let src = &dw_weight[ch * kernel..(ch + 1) * kernel];
            for (ki, &v) in src.iter().enumerate() {
                kc[ki * channels + ch] = v;
            }
        }
        kc
    }

    /// Pre-pack pointwise `[out_c, in_c]` weights into `[oc_blk(16), in_c, 16]` order
    /// for full 16-channel blocks, retaining any remaining `out_c % 16` rows in row-major order.
    #[must_use]
    pub fn pack_pw_weights(w_rows: &[f32], out_c: usize, in_c: usize) -> Vec<f32> {
        let mut packed = vec![0.0_f32; w_rows.len()];
        let full_blocks = out_c / 16;
        if full_blocks > 0 {
            let level = Level::new();
            dispatch!(level, simd => {
                for blk in 0..full_blocks {
                    let base = blk * 16 * in_c;
                    pack_16_rows_to_ic_16(
                        simd,
                        &w_rows[base..base + 16 * in_c],
                        in_c,
                        &mut packed[base..base + 16 * in_c],
                    );
                }
            });
        }
        let tail_start = full_blocks * 16 * in_c;
        if tail_start < w_rows.len() {
            packed[tail_start..].copy_from_slice(&w_rows[tail_start..]);
        }
        packed
    }

    /// Construct a `ConvNeXtBlock` from raw weights, pre-packing `dw_weight`, `pwconv1_w`,
    /// and `pwconv2_w` at load time and dropping raw `pwconv1_w`/`pwconv2_w` copies when packed.
    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit ConvNeXt layer parameters and owned weights avoid an extra configuration struct."
    )]
    pub fn from_weights_packed_only(
        channels: usize,
        kernel: usize,
        dw_weight: Vec<f32>,
        dw_bias: Vec<f32>,
        norm_w: Vec<f32>,
        norm_b: Vec<f32>,
        pwconv1_w: Vec<f32>,
        pwconv1_b: Vec<f32>,
        pwconv2_w: Vec<f32>,
        pwconv2_b: Vec<f32>,
        gamma: Vec<f32>,
    ) -> io::Result<Self> {
        let mid_c = pwconv1_b.len();
        let expected_dw = channels.checked_mul(kernel);
        let expected_pw = channels.checked_mul(mid_c);
        if channels == 0
            || kernel == 0
            || mid_c == 0
            || expected_dw != Some(dw_weight.len())
            || dw_bias.len() != channels
            || norm_w.len() != channels
            || norm_b.len() != channels
            || expected_pw != Some(pwconv1_w.len())
            || expected_pw != Some(pwconv2_w.len())
            || pwconv2_b.len() != channels
            || gamma.len() != channels
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid ConvNeXtBlock dimensions.",
            ));
        }
        let dw_weight_kc = Some(Self::pack_dw_kc(&dw_weight, channels, kernel));
        let pwconv1_w_packed =
            (mid_c >= 16).then(|| Self::pack_pw_weights(&pwconv1_w, mid_c, channels));
        let pwconv2_w_packed =
            (channels >= 16).then(|| Self::pack_pw_weights(&pwconv2_w, channels, mid_c));
        let pwconv1_w = if pwconv1_w_packed.is_some() {
            Vec::new()
        } else {
            pwconv1_w
        };
        let pwconv2_w = if pwconv2_w_packed.is_some() {
            Vec::new()
        } else {
            pwconv2_w
        };
        Ok(Self {
            channels,
            kernel,
            dw_weight,
            dw_weight_kc,
            dw_bias,
            norm_w,
            norm_b,
            pwconv1_w,
            pwconv1_w_packed,
            pwconv1_b,
            pwconv2_w,
            pwconv2_w_packed,
            pwconv2_b,
            gamma,
        })
    }

    fn pw_weights_valid(raw: &[f32], packed: Option<&[f32]>, expected: Option<usize>) -> bool {
        match packed {
            Some(p) => expected == Some(p.len()) && (raw.is_empty() || raw.len() == p.len()),
            None => expected == Some(raw.len()),
        }
    }

    /// Run the `ConvNeXt` block on `[frames, channels]` time-first input with `dw_state` (`[kernel - 1, channels]`).
    pub fn forward_stream(
        &self,
        input: &[f32],
        frames: usize,
        dw_state: &mut [f32],
    ) -> io::Result<Vec<f32>> {
        self.forward_stream_parallel(input, frames, dw_state, 1)
    }

    /// Execute independent frames on bounded workers with unchanged normalization.
    pub fn forward_stream_parallel(
        &self,
        input: &[f32],
        frames: usize,
        dw_state: &mut [f32],
        threads: usize,
    ) -> io::Result<Vec<f32>> {
        let mut ext_buf = Vec::new();
        let mut out = Vec::new();
        self.forward_stream_into(input, frames, dw_state, threads, &mut ext_buf, &mut out)?;
        Ok(out)
    }

    pub(crate) fn forward_stream_into(
        &self,
        input: &[f32],
        frames: usize,
        dw_state: &mut [f32],
        threads: usize,
        ext_buf: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        const OC_PARALLEL_THRESHOLD_BYTES: usize = 262_144;
        const OC_PARALLEL_LARGE_BYTES: usize = 4_194_304;
        const OC_PARALLEL_MAX_FRAMES: usize = 320;
        const OC_PARALLEL_LARGE_MAX_FRAMES: usize = 2048;
        const OC_PARALLEL_SCRATCH_MAX_ELEMS: usize = 4_194_304;

        let c = self.channels;
        let k = self.kernel;
        let ctx_len = k.saturating_sub(1);
        let mid_c = self.pwconv1_b.len();
        let expected_pw = c.checked_mul(mid_c);
        if frames == 0
            || c == 0
            || k == 0
            || mid_c == 0
            || input.len() != frames * c
            || dw_state.len() != ctx_len * c
            || self.dw_weight.len() != c * k
            || self.dw_weight_kc.as_ref().is_some_and(|w| w.len() != c * k)
            || self.dw_bias.len() != c
            || self.norm_w.len() != c
            || self.norm_b.len() != c
            || !Self::pw_weights_valid(
                &self.pwconv1_w,
                self.pwconv1_w_packed.as_deref(),
                expected_pw,
            )
            || !Self::pw_weights_valid(
                &self.pwconv2_w,
                self.pwconv2_w_packed.as_deref(),
                expected_pw,
            )
            || self.pwconv2_b.len() != c
            || self.gamma.len() != c
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid ConvNeXtBlock dimensions.",
            ));
        }
        let ext = update_stream_context(dw_state, input, ext_buf);
        let inv_c = 1.0_f32 / usize_to_f32(c);
        let level = Level::new();
        let active_threads = threads.clamp(1, 18);
        out.clear();
        out.resize(frames * c, 0.0_f32);

        let packed_dw;
        let dw_weight_kc: &[f32] = if let Some(kc) = self.dw_weight_kc.as_deref() {
            kc
        } else {
            packed_dw = Self::pack_dw_kc(&self.dw_weight, c, k);
            &packed_dw
        };
        let pw1_packed_fallback;
        let pw1_w: &[f32] = if let Some(p) = self.pwconv1_w_packed.as_deref() {
            p
        } else if mid_c >= 16 {
            pw1_packed_fallback = Self::pack_pw_weights(&self.pwconv1_w, mid_c, c);
            &pw1_packed_fallback
        } else {
            &self.pwconv1_w
        };
        let pw2_packed_fallback;
        let pw2_w: &[f32] = if let Some(p) = self.pwconv2_w_packed.as_deref() {
            p
        } else if c >= 16 {
            pw2_packed_fallback = Self::pack_pw_weights(&self.pwconv2_w, c, mid_c);
            &pw2_packed_fallback
        } else {
            &self.pwconv2_w
        };

        with_convnext_scratch(frames * c, frames * mid_c, |norm_buf, mid_buf| {
            // Stage 1: parallel depthwise causal conv + LayerNorm across frames.
            let stage1_workers = if frames > 1 && norm_buf.len() >= 2048 {
                active_threads
            } else {
                1
            };
            row_workers::run_aligned(norm_buf, stage1_workers, c, &|offset, slice| {
                let first_frame = offset / c;
                for (local_f, norm_row) in slice.chunks_exact_mut(c).enumerate() {
                    dispatch!(
                        level,
                        simd => convnext_dw_layernorm_row_simd(
                            simd,
                            ext,
                            first_frame + local_f,
                            (c, k, inv_c),
                            (dw_weight_kc, &self.dw_bias, &self.norm_w, &self.norm_b),
                            norm_row,
                        )
                    );
                }
            });

            // Stage 2: channel-parallel `oc`-outer x `frame_tile`-inner `pwconv1` + fused SIMD GELU.
            let pw1_bytes = pw1_w.len().saturating_mul(size_of::<f32>());
            let pw1_work = frames.saturating_mul(pw1_w.len());
            let pw1_max_frames = if pw1_bytes >= OC_PARALLEL_LARGE_BYTES {
                (OC_PARALLEL_SCRATCH_MAX_ELEMS / mid_c.max(1))
                    .clamp(OC_PARALLEL_MAX_FRAMES, OC_PARALLEL_LARGE_MAX_FRAMES)
            } else {
                OC_PARALLEL_MAX_FRAMES
            };
            let pw1_align = if mid_c >= 16 { 16 } else { 4 };
            if active_threads > 1
                && frames <= pw1_max_frames
                && pw1_bytes >= OC_PARALLEL_THRESHOLD_BYTES
                && mid_c > 4
            {
                if frames == 1 {
                    row_workers::run_aligned(
                        mid_buf,
                        active_threads,
                        pw1_align,
                        &|oc_off, rows| {
                            let count = rows.len();
                            let w_slice = &pw1_w[oc_off * c..(oc_off + count) * c];
                            let b_slice = &self.pwconv1_b[oc_off..oc_off + count];
                            dispatch!(
                                level,
                                simd => convnext_pwconv1_gelu_time_first_simd(
                                    simd,
                                    w_slice,
                                    b_slice,
                                    norm_buf,
                                    (0, 1, c),
                                    rows,
                                )
                            );
                        },
                    );
                } else if let Some(mut bands) =
                    conv_kernels::split_time_first_bands(mid_buf, frames, mid_c, pw1_align)
                {
                    row_workers::run_slice_aligned(
                        &mut bands,
                        active_threads,
                        1,
                        &|_, worker_bands| {
                            let full_16_count = worker_bands
                                .iter()
                                .take_while(|b| b.col_len() == 16)
                                .count();
                            let multi_count = if frames >= 2 && full_16_count >= 2 {
                                dispatch!(
                                    level,
                                    simd => convnext_pwconv1_gelu_bands_multi_simd(
                                        simd,
                                        pw1_w,
                                        &self.pwconv1_b,
                                        norm_buf,
                                        (frames, c),
                                        &mut worker_bands[..full_16_count],
                                    )
                                );
                                full_16_count
                            } else {
                                0
                            };
                            for band in &mut worker_bands[multi_count..] {
                                let oc_base = band.col_start();
                                let count = band.col_len();
                                let w_slice = &pw1_w[oc_base * c..(oc_base + count) * c];
                                let b_slice = &self.pwconv1_b[oc_base..oc_base + count];
                                dispatch!(
                                    level,
                                    simd => convnext_pwconv1_gelu_band_simd(
                                        simd,
                                        w_slice,
                                        b_slice,
                                        norm_buf,
                                        (frames, c),
                                        band,
                                    )
                                );
                            }
                        },
                    );
                }
            } else {
                let pw1_workers = frame_workers(threads, frames, pw1_work);
                row_workers::run_aligned(mid_buf, pw1_workers, mid_c, &|offset, slice| {
                    let first_frame = offset / mid_c;
                    let worker_frames = slice.len() / mid_c;
                    dispatch!(
                        level,
                        simd => convnext_pwconv1_gelu_time_first_simd(
                            simd,
                            pw1_w,
                            &self.pwconv1_b,
                            norm_buf,
                            (first_frame, worker_frames, c),
                            slice,
                        )
                    );
                });
            }

            // Stage 3: channel-parallel `pwconv2` + fused `* gamma + residual`.
            let pw2_bytes = pw2_w.len().saturating_mul(size_of::<f32>());
            let pw2_work = frames.saturating_mul(pw2_w.len());
            let pw2_max_frames = if pw2_bytes >= OC_PARALLEL_LARGE_BYTES {
                (OC_PARALLEL_SCRATCH_MAX_ELEMS / c.max(1))
                    .clamp(OC_PARALLEL_MAX_FRAMES, OC_PARALLEL_LARGE_MAX_FRAMES)
            } else {
                OC_PARALLEL_MAX_FRAMES
            };
            let pw2_align = if c >= 16 { 16 } else { 4 };
            if active_threads > 1
                && frames <= pw2_max_frames
                && pw2_bytes >= OC_PARALLEL_THRESHOLD_BYTES
                && c > 4
            {
                if frames == 1 {
                    row_workers::run_aligned(out, active_threads, pw2_align, &|oc_off, rows| {
                        let count = rows.len();
                        let w_slice = &pw2_w[oc_off * mid_c..(oc_off + count) * mid_c];
                        let b_slice = &self.pwconv2_b[oc_off..oc_off + count];
                        let g_slice = &self.gamma[oc_off..oc_off + count];
                        let res_slice = &input[oc_off..oc_off + count];
                        dispatch!(
                            level,
                            simd => convnext_pwconv2_res_time_first_simd(
                                simd,
                                (w_slice, b_slice, g_slice),
                                (mid_buf, res_slice),
                                (0, 1, mid_c),
                                rows,
                            )
                        );
                    });
                } else if let Some(mut bands) =
                    conv_kernels::split_time_first_bands(out, frames, c, pw2_align)
                {
                    row_workers::run_slice_aligned(
                        &mut bands,
                        active_threads,
                        1,
                        &|_, worker_bands| {
                            let full_16_count = worker_bands
                                .iter()
                                .take_while(|b| b.col_len() == 16)
                                .count();
                            let multi_count = if frames >= 2 && full_16_count >= 2 {
                                dispatch!(
                                    level,
                                    simd => convnext_pwconv2_res_bands_multi_simd(
                                        simd,
                                        (pw2_w, &self.pwconv2_b, &self.gamma),
                                        (mid_buf, input),
                                        (frames, mid_c, c),
                                        &mut worker_bands[..full_16_count],
                                    )
                                );
                                full_16_count
                            } else {
                                0
                            };
                            for band in &mut worker_bands[multi_count..] {
                                let oc_base = band.col_start();
                                let count = band.col_len();
                                let w_slice = &pw2_w[oc_base * mid_c..(oc_base + count) * mid_c];
                                let b_slice = &self.pwconv2_b[oc_base..oc_base + count];
                                let g_slice = &self.gamma[oc_base..oc_base + count];
                                dispatch!(
                                    level,
                                    simd => convnext_pwconv2_res_band_simd(
                                        simd,
                                        (w_slice, b_slice, g_slice),
                                        (mid_buf, input),
                                        (frames, mid_c, c, oc_base),
                                        band,
                                    )
                                );
                            }
                        },
                    );
                }
            } else {
                let pw2_workers = frame_workers(threads, frames, pw2_work);
                row_workers::run_aligned(out, pw2_workers, c, &|offset, slice| {
                    let first_frame = offset / c;
                    let worker_frames = slice.len() / c;
                    dispatch!(
                        level,
                        simd => convnext_pwconv2_res_time_first_simd(
                            simd,
                            (pw2_w, &self.pwconv2_b, &self.gamma),
                            (mid_buf, input),
                            (first_frame, worker_frames, mid_c),
                            slice,
                        )
                    );
                });
            }
        });
        Ok(())
    }
}

/// Split RVQ group (semantic or acoustic) for the 12 Hz codec decoder.
#[derive(Clone, Debug)]
pub struct RvqGroup {
    /// Number of codebooks in this split (`1` for semantic, `15` for acoustic).
    pub num_codebooks: usize,
    /// Number of entries per codebook (`2048`).
    pub codebook_size: usize,
    /// Internal embedding dimension (`256`).
    pub codebook_dim: usize,
    /// Output hidden dimension (`512`).
    pub hidden_dim: usize,
    /// Codebook tables: `num_codebooks` tables of `[codebook_size * codebook_dim]`.
    pub codebooks: Vec<Vec<f32>>,
    /// 1x1 output projection `[hidden_dim * codebook_dim]` (`[out_c, in_c]`).
    pub out_proj_w: Vec<f32>,
}

impl RvqGroup {
    /// Decode `[frames, num_codebooks]` time-first codes into `[frames, hidden_dim]`.
    fn decode_into(
        &self,
        codes: &[i32],
        frames: usize,
        sum_emb: &mut Vec<f32>,
        out: &mut Vec<f32>,
    ) -> io::Result<()> {
        if codes.len() != frames * self.num_codebooks
            || self.codebooks.len() != self.num_codebooks
            || self.out_proj_w.len() != self.hidden_dim * self.codebook_dim
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid RVQ group decode dimensions.",
            ));
        }
        out.clear();
        out.resize(frames * self.hidden_dim, 0.0_f32);
        sum_emb.clear();
        sum_emb.resize(self.codebook_dim, 0.0_f32);
        let level = Level::new();
        for t in 0..frames {
            sum_emb.fill(0.0_f32);
            for k in 0..self.num_codebooks {
                let idx = usize::try_from(codes[t * self.num_codebooks + k]).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "Negative RVQ code index.")
                })?;
                if idx >= self.codebook_size {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "RVQ code index exceeds codebook_size.",
                    ));
                }
                let row =
                    &self.codebooks[k][idx * self.codebook_dim..(idx + 1) * self.codebook_dim];
                dispatch!(level, simd => add_slice_in_place_simd(simd, sum_emb, row));
            }
            let out_row = &mut out[t * self.hidden_dim..(t + 1) * self.hidden_dim];
            dispatch!(
                level,
                simd => matvec_4rows_simd(simd, &self.out_proj_w, sum_emb, None, out_row)
            );
        }
        Ok(())
    }
}

/// Split RVQ decoder (`1` semantic + `15` acoustic codebooks -> `512` channels).
#[derive(Clone, Debug)]
pub struct RvqDecoder {
    /// Semantic RVQ split (`1` codebook).
    pub semantic: RvqGroup,
    /// Acoustic RVQ split (`15` codebooks).
    pub acoustic: RvqGroup,
}

impl RvqDecoder {
    /// Decode `[frames, 16]` time-first codes into `[frames, 512]`.
    pub fn decode(&self, codes: &[i32], frames: usize) -> io::Result<Vec<f32>> {
        let mut scratch = CodecDecodeScratch::default();
        self.decode_into(codes, frames, &mut scratch)?;
        Ok(scratch.rvq_sem_out)
    }

    pub(crate) fn decode_into(
        &self,
        codes: &[i32],
        frames: usize,
        scratch: &mut CodecDecodeScratch,
    ) -> io::Result<()> {
        let k_sem = self.semantic.num_codebooks;
        let k_aco = self.acoustic.num_codebooks;
        let total_k = k_sem + k_aco;
        if codes.len() != frames * total_k || self.semantic.hidden_dim != self.acoustic.hidden_dim {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid RvqDecoder input codes.",
            ));
        }
        if frames == 1 {
            self.semantic.decode_into(
                &codes[..k_sem],
                1,
                &mut scratch.rvq_sum_emb,
                &mut scratch.rvq_sem_out,
            )?;
            self.acoustic.decode_into(
                &codes[k_sem..],
                1,
                &mut scratch.rvq_sum_emb,
                &mut scratch.rvq_aco_out,
            )?;
        } else {
            scratch.rvq_sem_codes.clear();
            scratch.rvq_aco_codes.clear();
            scratch.rvq_sem_codes.reserve(frames * k_sem);
            scratch.rvq_aco_codes.reserve(frames * k_aco);
            for t in 0..frames {
                let row = &codes[t * total_k..(t + 1) * total_k];
                scratch.rvq_sem_codes.extend_from_slice(&row[..k_sem]);
                scratch.rvq_aco_codes.extend_from_slice(&row[k_sem..]);
            }
            self.semantic.decode_into(
                &scratch.rvq_sem_codes,
                frames,
                &mut scratch.rvq_sum_emb,
                &mut scratch.rvq_sem_out,
            )?;
            self.acoustic.decode_into(
                &scratch.rvq_aco_codes,
                frames,
                &mut scratch.rvq_sum_emb,
                &mut scratch.rvq_aco_out,
            )?;
        }
        let level = Level::new();
        dispatch!(
            level,
            simd => add_slice_in_place_simd(simd, &mut scratch.rvq_sem_out, &scratch.rvq_aco_out)
        );
        Ok(())
    }
}

/// Host-side L2 nearest-centroid RVQ encoder side (`input_proj` + residual codebooks).
#[derive(Clone, Debug)]
pub struct RvqEncodeSide {
    /// Number of residual layers (`1` for semantic, `15` for acoustic).
    pub num_layers: usize,
    /// Codebook vocabulary size (`2048`).
    pub codebook_size: usize,
    /// Internal codebook dimension (`256`).
    pub codebook_dim: usize,
    /// Input hidden dimension (`512`).
    pub hidden_size: usize,
    /// Input 1x1 projection `[codebook_dim, hidden_size]` (`out_c, in_c`).
    pub input_proj: Vec<f32>,
    /// Codebook centroids `[num_layers][codebook_size * codebook_dim]`.
    pub codebooks: Vec<Vec<f32>>,
    /// Precomputed `||c_e||^2` per entry `[num_layers][codebook_size]`.
    pub sqsum: Vec<Vec<f32>>,
}

impl RvqEncodeSide {
    /// Construct an RVQ encode side and precompute centroid squared norms `||c_e||^2`.
    pub fn new(
        codebook_size: usize,
        codebook_dim: usize,
        hidden_size: usize,
        input_proj: Vec<f32>,
        codebooks: Vec<Vec<f32>>,
    ) -> io::Result<Self> {
        let num_layers = codebooks.len();
        if num_layers == 0
            || codebook_size == 0
            || codebook_dim == 0
            || hidden_size == 0
            || i32::try_from(codebook_size - 1).is_err()
            || codebook_dim.checked_mul(hidden_size) != Some(input_proj.len())
            || input_proj.iter().any(|value| !value.is_finite())
            || codebooks.iter().any(|cb| {
                codebook_size.checked_mul(codebook_dim) != Some(cb.len())
                    || cb.iter().any(|value| !value.is_finite())
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid RvqEncodeSide dimensions.",
            ));
        }
        let level = Level::new();
        let mut sqsum = Vec::with_capacity(num_layers);
        for cb in &codebooks {
            let mut layer_sq = Vec::with_capacity(codebook_size);
            for e in 0..codebook_size {
                let row = &cb[e * codebook_dim..(e + 1) * codebook_dim];
                let norm_sq = dispatch!(level, simd => dot_f32_simd(simd, row, row, 0.0_f32));
                if !norm_sq.is_finite() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "Nonfinite RVQ centroid squared norm.",
                    ));
                }
                layer_sq.push(norm_sq);
            }
            sqsum.push(layer_sq);
        }
        Ok(Self {
            num_layers,
            codebook_size,
            codebook_dim,
            hidden_size,
            input_proj,
            codebooks,
            sqsum,
        })
    }

    /// Quantize `[frames, hidden_size]` into `[num_layers, frames]` codes.
    /// Failure or unwinding preserves every preexisting output code.
    pub fn encode(
        &self,
        hidden: &[f32],
        frames: usize,
        codes_out: &mut Vec<i32>,
    ) -> io::Result<()> {
        self.encode_parallel(hidden, frames, 1, codes_out)
    }

    /// Parallel counterpart to [`Self::encode`] distributing independent frames across bounded workers.
    pub fn encode_parallel(
        &self,
        hidden: &[f32],
        frames: usize,
        threads: usize,
        codes_out: &mut Vec<i32>,
    ) -> io::Result<()> {
        use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

        if frames == 0
            || self.num_layers == 0
            || self.codebook_size == 0
            || self.codebook_dim == 0
            || self.hidden_size == 0
            || i32::try_from(self.codebook_size - 1).is_err()
            || frames.checked_mul(self.hidden_size) != Some(hidden.len())
            || self.codebook_dim.checked_mul(self.hidden_size) != Some(self.input_proj.len())
            || self.codebooks.len() != self.num_layers
            || self.sqsum.len() != self.num_layers
            || self
                .codebooks
                .iter()
                .any(|cb| self.codebook_size.checked_mul(self.codebook_dim) != Some(cb.len()))
            || self.sqsum.iter().any(|sq| sq.len() != self.codebook_size)
            || hidden.iter().any(|value| !value.is_finite())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Invalid RvqEncodeSide input or geometry.",
            ));
        }
        let d = self.codebook_dim;
        let elements = frames.checked_mul(d).ok_or_else(rvq_numerical_error)?;
        let mut res = vec![0.0_f32; elements];
        let level = Level::new();
        let active_threads = threads.clamp(1, 18);
        let work = frames
            .saturating_mul(self.num_layers)
            .saturating_mul(self.codebook_size)
            .saturating_mul(d);
        if active_threads > 1 && frames >= 2 && work >= 16_384 {
            let total_codes = self
                .num_layers
                .checked_mul(frames)
                .ok_or_else(rvq_numerical_error)?;
            let atomic_codes: Vec<AtomicI32> =
                (0..total_codes).map(|_| AtomicI32::new(0)).collect();
            let had_error = AtomicBool::new(false);
            row_workers::run_aligned(&mut res, active_threads, d, &|elem_off, res_chunk| {
                let first_frame = elem_off / d;
                for (local_t, r) in res_chunk.chunks_exact_mut(d).enumerate() {
                    let t = first_frame + local_t;
                    let x = &hidden[t * self.hidden_size..(t + 1) * self.hidden_size];
                    dispatch!(
                        level,
                        simd => matvec_4rows_simd(simd, &self.input_proj, x, None, r)
                    );
                    if r.iter().any(|value| !value.is_finite()) {
                        had_error.store(true, Ordering::Relaxed);
                        return;
                    }
                    for l in 0..self.num_layers {
                        let cb = &self.codebooks[l];
                        let sq = &self.sqsum[l];
                        let Some(best_e) = dispatch!(
                            level,
                            simd => rvq_argmin_simd(simd, cb, sq, r, self.codebook_size, d)
                        ) else {
                            had_error.store(true, Ordering::Relaxed);
                            return;
                        };
                        let Ok(code) = i32::try_from(best_e) else {
                            had_error.store(true, Ordering::Relaxed);
                            return;
                        };
                        atomic_codes[l * frames + t].store(code, Ordering::Relaxed);
                        let best_centroid = &cb[best_e * d..(best_e + 1) * d];
                        dispatch!(level, simd => sub_slice_in_place_simd(simd, r, best_centroid));
                        if r.iter().any(|value| !value.is_finite()) {
                            had_error.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                }
            });
            if had_error.load(Ordering::Relaxed) {
                return Err(rvq_numerical_error());
            }
            codes_out.reserve(total_codes);
            codes_out.extend(atomic_codes.into_iter().map(AtomicI32::into_inner));
            return Ok(());
        }

        for t in 0..frames {
            let x = &hidden[t * self.hidden_size..(t + 1) * self.hidden_size];
            let y = &mut res[t * d..(t + 1) * d];
            dispatch!(
                level,
                simd => matvec_4rows_simd(simd, &self.input_proj, x, None, y)
            );
            if y.iter().any(|value| !value.is_finite()) {
                return Err(rvq_numerical_error());
            }
        }

        let mut append = RvqCodeAppend::new(codes_out);
        for l in 0..self.num_layers {
            let cb = &self.codebooks[l];
            let sq = &self.sqsum[l];
            for t in 0..frames {
                let r = &mut res[t * d..(t + 1) * d];
                let best_e = dispatch!(
                    level,
                    simd => rvq_argmin_simd(simd, cb, sq, r, self.codebook_size, d)
                )
                .ok_or_else(rvq_numerical_error)?;
                append
                    .codes
                    .push(i32::try_from(best_e).map_err(|_| rvq_numerical_error())?);
                let best_centroid = &cb[best_e * d..(best_e + 1) * d];
                dispatch!(level, simd => sub_slice_in_place_simd(simd, r, best_centroid));
                if r.iter().any(|value| !value.is_finite()) {
                    return Err(rvq_numerical_error());
                }
            }
        }
        append.committed = true;
        Ok(())
    }
}

fn rvq_numerical_error() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "Invalid RVQ numerical result.")
}

#[cfg(test)]
#[path = "codec/rvq_tests.rs"]
mod rvq_tests;

#[cfg(test)]
#[path = "codec/dac_tests.rs"]
mod dac_tests;

// Avoid a duplicate code buffer while preventing partial reference publication.
struct RvqCodeAppend<'a> {
    codes: &'a mut Vec<i32>,
    original: usize,
    committed: bool,
}

impl<'a> RvqCodeAppend<'a> {
    fn new(codes: &'a mut Vec<i32>) -> Self {
        Self {
            original: codes.len(),
            codes,
            committed: false,
        }
    }
}

impl Drop for RvqCodeAppend<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.codes.truncate(self.original);
        }
    }
}

/// Complete streaming state for the 12 Hz / 48 kHz causal audio decoder.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CodecStreamState {
    /// Absolute frame cursor.
    pub pos: usize,
    /// `pre_conv` (`k = 3`) left-context `[2, 512]`.
    pub pre_conv: Vec<f32>,
    /// Upsample `ConvNeXt` depthwise left-contexts (`[dwconv_kernel - 1, channels]` per block).
    pub upsample_dw: Vec<Vec<f32>>,
    /// DAC `conv_pre` (`k = 7`) left-context `[6, 1024]`.
    pub dac_pre: Vec<f32>,
    /// DAC transposed-conv overlap carries (`[stride, out_ch]` per block, 4 blocks @ 24 kHz or 5 @ 48 kHz).
    pub dac_carry: Vec<Vec<f32>>,
    /// DAC residual-unit `conv1` (`k = 7` dilated) left-contexts (`[3][6 * dilation, out_ch]` per block).
    pub dac_ru: Vec<[Vec<f32>; 3]>,
    /// DAC `conv_post` (`k = 7`) left-context.
    pub dac_post: Vec<f32>,
    /// Sliding-window pre-transformer K ring cache.
    pub kv_k: Vec<f32>,
    /// Sliding-window pre-transformer V ring cache.
    pub kv_v: Vec<f32>,
}

/// Complete DAC decoder supporting both 24 kHz (`4` blocks: `8/5/4/3`) and
/// drop-in 48 kHz (`takuma104/Qwen3-TTS-Tokenizer-12Hz-48kHz`, `5` blocks: `8/5/4/3/2`).
#[derive(Clone, Debug)]
pub struct DacDecoder {
    /// Entry causal conv (`k = 7, 1024 -> 1536`).
    pub conv_pre: CausalConv1d,
    /// Upsampling blocks (`4` blocks for 24 kHz, `5` blocks for 48 kHz).
    pub blocks: Vec<DacBlock>,
    /// Post-block `SnakeBeta` activation (`96` channels @ 24 kHz, `48` channels @ 48 kHz).
    pub snake_post: SnakeBeta,
    /// Final causal conv (`k = 7 -> 1` mono channel).
    pub conv_post: CausalConv1d,
}

impl DacDecoder {
    /// Output sample rate (`24_000` Hz for 4 blocks, `48_000` Hz when the 5th 2x block is present).
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        let total_stride: usize = self.blocks.iter().map(|b| b.trans_conv.stride).product();
        if total_stride == 960 {
            SAMPLE_RATE_48K
        } else {
            SAMPLE_RATE
        }
    }

    /// Execute streaming DAC decode over `[frames, in_c]` post-upsample latents,
    /// clamping output samples to `[-1.0, 1.0]`.
    pub fn forward_stream(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut CodecStreamState,
    ) -> io::Result<Vec<f32>> {
        self.forward_stream_parallel(input, frames, state, 1)
    }

    /// Decode using bounded workers for each independent convolution stage.
    pub fn forward_stream_parallel(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut CodecStreamState,
        threads: usize,
    ) -> io::Result<Vec<f32>> {
        let mut scratch = CodecDecodeScratch::default();
        self.forward_stream_with_scratch(input, frames, state, threads, &mut scratch)?;
        Ok(scratch.dac.audio)
    }

    /// Decode into `scratch` reusing all intermediate buffers across streaming frames.
    pub fn forward_stream_with_scratch<'a>(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut CodecStreamState,
        threads: usize,
        scratch: &'a mut CodecDecodeScratch,
    ) -> io::Result<&'a [f32]> {
        self.forward_stream_with_dac_scratch(input, frames, state, threads, &mut scratch.dac)
    }

    pub(crate) fn forward_stream_with_dac_scratch<'a>(
        &self,
        input: &[f32],
        frames: usize,
        state: &mut CodecStreamState,
        threads: usize,
        scratch: &'a mut DacDecodeScratch,
    ) -> io::Result<&'a [f32]> {
        if state.dac_carry.len() != self.blocks.len() || state.dac_ru.len() != self.blocks.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "DAC streaming state block count mismatch.",
            ));
        }
        let DacDecodeScratch {
            conv_ext,
            dac_a,
            dac_b,
            res_buf,
            block_buf,
            audio,
        } = scratch;
        // Apply each stage's input activation as the previous convolution
        // stores its output. For incompatible public configurations, preserve
        // validation at the consuming stage.
        let activation_after = |conv: &CausalConv1d, next_block: usize| {
            let snake = self
                .blocks
                .get(next_block)
                .map_or(&self.snake_post, |block| &block.snake1);
            (snake.a.len() == conv.out_c && snake.inv_b.len() == conv.out_c).then_some(snake)
        };
        let mut activation = activation_after(&self.conv_pre, 0);
        self.conv_pre.forward_stream_into_with_activations(
            input,
            frames,
            &mut state.dac_pre,
            threads,
            conv_ext,
            None,
            None,
            activation,
            dac_a,
        )?;
        let mut cur_frames = frames;
        for (i, blk) in self.blocks.iter().enumerate() {
            let next_activation = activation_after(&blk.res_units[2].conv2, i + 1);
            cur_frames = blk.forward_stream_into(
                dac_a,
                cur_frames,
                &mut state.dac_carry[i],
                &mut state.dac_ru[i],
                threads,
                conv_ext,
                block_buf,
                res_buf,
                dac_b,
                activation.is_some(),
                next_activation,
            )?;
            std::mem::swap(dac_a, dac_b);
            activation = next_activation;
        }
        if activation.is_none() {
            self.snake_post
                .apply_in_place_parallel(dac_a, cur_frames, threads)?;
        }
        self.conv_post.forward_stream_into(
            dac_a,
            cur_frames,
            &mut state.dac_post,
            threads,
            conv_ext,
            audio,
        )?;
        // Clamping infinity would turn a failed graph into apparently valid
        // full-scale PCM before Codec's final finite-output admission.
        let level = Level::new();
        if !dispatch!(level, simd => validate_finite_and_clamp_pcm_simd(simd, audio)) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid DAC numerical result.",
            ));
        }
        Ok(audio.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CausalConv1d, CausalTransConv1d, CodecStreamState, ConvNeXtBlock, DacBlock, DacDecoder,
        DacResUnit, PadMode, RvqDecoder, RvqEncodeSide, RvqGroup, SnakeBeta, decimate_48k_to_24k,
    };
    use crate::{SAMPLE_RATE, SAMPLE_RATE_48K};

    fn values(count: usize) -> Vec<f32> {
        let base: [f32; 37] =
            std::array::from_fn(|i| f32::from(i16::try_from(i).unwrap_or(0) - 18) * 0.013);
        let mut tile = [0.0_f32; 37 * 16];
        for chunk in tile.chunks_exact_mut(37) {
            chunk.copy_from_slice(&base);
        }
        let mut out = vec![0.0_f32; count];
        let mut chunks = out.chunks_exact_mut(tile.len());
        for chunk in &mut chunks {
            chunk.copy_from_slice(&tile);
        }
        for chunk in chunks.into_remainder().chunks_mut(37) {
            chunk.copy_from_slice(&base[..chunk.len()]);
        }
        out
    }

    fn assert_f32_bits_eq(actual: &[f32], expected: &[f32], context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}: length mismatch");
        for (idx, (got, want)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{context}: bit mismatch at {idx} (got={got} want={want})"
            );
        }
    }

    #[test]
    fn parallel_codec_frames_preserve_bits_context_and_scatter_order() -> std::io::Result<()> {
        // Odd widths exercise SIMD tails; enough fixed work selects workers.
        let conv = CausalConv1d::from_oc_ic_k(
            17,
            19,
            7,
            3,
            1,
            PadMode::Constant,
            values(19 * 17 * 7),
            Some(values(17)),
        )?;
        let input = values(41 * 19);
        let mut serial_state = values(conv.stream_context_frames() * 19);
        let mut parallel_state = serial_state.clone();
        let serial = conv.forward_stream(&input, 41, &mut serial_state)?;
        let parallel = conv.forward_stream_parallel(&input, 41, &mut parallel_state, 4)?;
        assert_eq!(
            serial.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            parallel.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(serial_state, parallel_state);
        assert_eq!(
            conv.forward(&input, 41)?,
            conv.forward_parallel(&input, 41, 4)?
        );

        for (kernel, stride) in [(16, 8), (9, 2), (4, 4)] {
            let raw_weight = values(41 * 17 * kernel);
            let trans = CausalTransConv1d::from_ic_oc_k(
                41,
                17,
                kernel,
                stride,
                &raw_weight,
                Some(values(17)),
            )?;
            let frames = 41;
            let input = values(frames * trans.in_c);
            let initial = values(trans.carry_frames() * trans.out_c);
            let mut expected =
                vec![0.0_f32; (frames * stride + trans.carry_frames()) * trans.out_c];
            expected[..initial.len()].copy_from_slice(&initial);
            // Independent scalar replay of the original whole-window scatter.
            for t in 0..frames {
                for ic in 0..trans.in_c {
                    for oc in 0..trans.out_c {
                        for k in 0..kernel {
                            let dest = (t * stride + k) * trans.out_c + oc;
                            expected[dest] = input[t * trans.in_c + ic].mul_add(
                                raw_weight[(ic * trans.out_c + oc) * kernel + k],
                                expected[dest],
                            );
                        }
                    }
                }
            }
            let expected_carry = expected[frames * stride * trans.out_c..].to_vec();
            expected.truncate(frames * stride * trans.out_c);
            for row in expected.chunks_exact_mut(trans.out_c) {
                for (value, bias) in row.iter_mut().zip(trans.bias.as_deref().unwrap_or(&[])) {
                    *value += bias;
                }
            }
            for threads in [18, 4, 1] {
                let mut carry = initial.clone();
                let output = trans.forward_stream_parallel(&input, frames, &mut carry, threads)?;
                assert_eq!(
                    output.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                );
                assert_eq!(carry, expected_carry);
            }
        }

        let channels = 17;
        let mid = channels * 4;
        let block = ConvNeXtBlock {
            channels,
            kernel: 7,
            dw_weight: values(channels * 7),
            dw_weight_kc: None,
            dw_bias: values(channels),
            norm_w: vec![1.0; channels],
            norm_b: values(channels),
            pwconv1_w: values(channels * mid),
            pwconv1_w_packed: None,
            pwconv1_b: values(mid),
            pwconv2_w: values(channels * mid),
            pwconv2_w_packed: None,
            pwconv2_b: values(channels),
            gamma: values(channels),
        };
        let input = values(41 * channels);
        let mut serial_state = values(6 * channels);
        let mut parallel_state = serial_state.clone();
        let serial = block.forward_stream(&input, 41, &mut serial_state)?;
        let parallel = block.forward_stream_parallel(&input, 41, &mut parallel_state, 4)?;
        assert_eq!(
            serial.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            parallel.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(serial_state, parallel_state);
        Ok(())
    }

    #[test]
    fn short_codec_convolutions_tile_channels_without_changing_pcm_or_context()
    -> std::io::Result<()> {
        for kernel in [1, 3] {
            for out_c in [128, 129] {
                let layer = CausalConv1d::from_oc_ic_k(
                    out_c,
                    512,
                    kernel,
                    2,
                    1,
                    PadMode::Constant,
                    values(out_c * 512 * kernel),
                    Some(values(out_c)),
                )?;
                for frames in [1, 2, 4] {
                    let input = values(frames * 512);
                    let mut serial_state = values(layer.stream_context_frames() * 512);
                    let mut parallel_state = serial_state.clone();
                    let serial =
                        layer.forward_stream_parallel(&input, frames, &mut serial_state, 1)?;
                    let parallel =
                        layer.forward_stream_parallel(&input, frames, &mut parallel_state, 8)?;
                    assert_eq!(
                        serial
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        parallel
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>()
                    );
                    assert_eq!(serial_state, parallel_state);
                    // A later callback must observe exactly the same retained
                    // convolution context after the channel-tiled work joins.
                    let tail = values(512);
                    assert_eq!(
                        layer.forward_stream_parallel(&tail, 1, &mut serial_state, 1)?,
                        layer.forward_stream_parallel(&tail, 1, &mut parallel_state, 8)?
                    );
                    assert_eq!(serial_state, parallel_state);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn codec_stage_sizes_preserve_selected_worker_team() {
        for frames in [2, 4, 8, 32, 1920] {
            assert_eq!(super::frame_workers(18, frames, 65_536), 18);
        }
        assert_eq!(super::frame_workers(18, 1, 1_000_000), 1);
        assert_eq!(super::frame_workers(18, 1920, 65_535), 1);
    }

    #[test]
    fn causal_conv1d_and_trans_conv1d_streaming_match_offline_bit_for_bit() -> std::io::Result<()> {
        let conv = CausalConv1d {
            out_c: 2,
            in_c: 2,
            kernel: 3,
            dilation: 2,
            stride: 1,
            pad_mode: PadMode::Constant,
            weight: (0..12)
                .map(|i| f32::from(u8::try_from(i + 1).unwrap_or(1)) * 0.05)
                .collect(),
            weight_okic: None,
            bias: Some(vec![0.1, -0.2]),
        };
        let input: Vec<f32> = (0..16)
            .map(|i| f32::from(u8::try_from(i).unwrap_or(0)).mul_add(0.1, -0.4))
            .collect();
        let (offline, out_frames) = conv.forward(&input, 8)?;
        assert_eq!(out_frames, 8);

        let mut state = vec![0.0_f32; conv.stream_context_frames() * conv.in_c];
        let mut streamed = Vec::new();
        for chunk in input.chunks(4) {
            streamed.extend(conv.forward_stream(chunk, 2, &mut state)?);
        }
        assert_eq!(offline, streamed);

        let tconv_weights: Vec<f32> = (0..16)
            .map(|i| f32::from(u8::try_from(i + 1).unwrap_or(1)) * 0.03)
            .collect();
        let tconv =
            CausalTransConv1d::from_ic_oc_k(2, 2, 4, 2, &tconv_weights, Some(vec![0.05, -0.05]))?;
        let (t_offline, t_frames) = tconv.forward(&input, 8)?;
        assert_eq!(t_frames, 16);

        let mut carry = vec![0.0_f32; tconv.carry_frames() * tconv.out_c];
        let mut t_streamed = Vec::new();
        for chunk in input.chunks(4) {
            t_streamed.extend(tconv.forward_stream(chunk, 2, &mut carry)?);
        }
        assert_eq!(t_offline, t_streamed);
        Ok(())
    }

    #[test]
    fn rvq_encode_and_decode_round_trip_nearest_centroids() -> std::io::Result<()> {
        let side = RvqEncodeSide::new(
            4,
            2,
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![vec![
                -1.0, -1.0, // 0
                -1.0, 1.0, // 1
                1.0, -1.0, // 2
                1.0, 1.0, // 3
            ]],
        )?;
        let hidden = vec![0.9, -0.8, -0.95, 0.85];
        let mut codes = Vec::new();
        side.encode(&hidden, 2, &mut codes)?;
        assert_eq!(codes, vec![2, 1]);

        let dec = RvqDecoder {
            semantic: RvqGroup {
                num_codebooks: 1,
                codebook_size: 4,
                codebook_dim: 2,
                hidden_dim: 2,
                codebooks: side.codebooks.clone(),
                out_proj_w: vec![1.0, 0.0, 0.0, 1.0],
            },
            acoustic: RvqGroup {
                num_codebooks: 1,
                codebook_size: 4,
                codebook_dim: 2,
                hidden_dim: 2,
                codebooks: side.codebooks,
                out_proj_w: vec![0.5, 0.0, 0.0, 0.5],
            },
        };
        let decoded = dec.decode(&[2, 0, 1, 3], 2)?;
        assert_eq!(decoded.len(), 4);
        assert!(decoded.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies both 4-block 24 kHz and 5-block 48 kHz DAC decode and 2:1 decimation in one test."
    )]
    fn dac_decoder_supports_24k_and_48k_upsample_blocks_and_decimation() -> std::io::Result<()> {
        let make_res = |ch: usize, dil: usize| -> std::io::Result<DacResUnit> {
            Ok(DacResUnit {
                act1: SnakeBeta::from_log_params(&vec![0.0; ch], &vec![0.0; ch])?,
                conv1: CausalConv1d::from_oc_ic_k(
                    ch,
                    ch,
                    7,
                    dil,
                    1,
                    PadMode::Constant,
                    vec![0.01; ch * ch * 7],
                    Some(vec![0.0; ch]),
                )?,
                act2: SnakeBeta::from_log_params(&vec![0.0; ch], &vec![0.0; ch])?,
                conv2: CausalConv1d::from_oc_ic_k(
                    ch,
                    ch,
                    1,
                    1,
                    1,
                    PadMode::Constant,
                    vec![0.01; ch * ch],
                    Some(vec![0.0; ch]),
                )?,
            })
        };
        let make_block = |in_c: usize, out_c: usize, stride: usize| -> std::io::Result<DacBlock> {
            Ok(DacBlock {
                snake1: SnakeBeta::from_log_params(&vec![0.0; in_c], &vec![0.0; in_c])?,
                trans_conv: CausalTransConv1d::from_ic_oc_k(
                    in_c,
                    out_c,
                    2 * stride,
                    stride,
                    &vec![0.02; in_c * out_c * 2 * stride],
                    Some(vec![0.0; out_c]),
                )?,
                res_units: [
                    make_res(out_c, 1)?,
                    make_res(out_c, 3)?,
                    make_res(out_c, 9)?,
                ],
            })
        };
        let blocks_24k = vec![
            make_block(4, 4, 8)?,
            make_block(4, 2, 5)?,
            make_block(2, 2, 4)?,
            make_block(2, 2, 3)?,
        ];
        let mut blocks_48k = blocks_24k.clone();
        blocks_48k.push(make_block(2, 2, 2)?);

        let dec_24k = DacDecoder {
            conv_pre: CausalConv1d::from_oc_ic_k(
                4,
                2,
                7,
                1,
                1,
                PadMode::Constant,
                vec![0.02; 4 * 2 * 7],
                Some(vec![0.0; 4]),
            )?,
            blocks: blocks_24k,
            snake_post: SnakeBeta::from_log_params(&[0.0; 2], &[0.0; 2])?,
            conv_post: CausalConv1d::from_oc_ic_k(
                1,
                2,
                7,
                1,
                1,
                PadMode::Constant,
                vec![0.05; 2 * 7],
                Some(vec![0.0]),
            )?,
        };
        assert_eq!(dec_24k.sample_rate(), SAMPLE_RATE);

        let dec_48k = DacDecoder {
            blocks: blocks_48k,
            ..dec_24k
        };
        assert_eq!(dec_48k.sample_rate(), SAMPLE_RATE_48K);

        let cn = ConvNeXtBlock {
            channels: 2,
            kernel: 3,
            dw_weight: vec![0.1; 6],
            dw_weight_kc: None,
            dw_bias: vec![0.0; 2],
            norm_w: vec![1.0; 2],
            norm_b: vec![0.0; 2],
            pwconv1_w: vec![0.05; 16],
            pwconv1_w_packed: None,
            pwconv1_b: vec![0.0; 8],
            pwconv2_w: vec![0.05; 16],
            pwconv2_w_packed: None,
            pwconv2_b: vec![0.0; 2],
            gamma: vec![0.5; 2],
        };
        let mut dw_state = vec![0.0_f32; 4];
        let up_out = cn.forward_stream(&[0.2, -0.1, 0.3, 0.4], 2, &mut dw_state)?;
        assert_eq!(up_out.len(), 4);

        let decimated = decimate_48k_to_24k(&[0.2, 0.6, -0.4, 0.0]);
        assert_eq!(decimated, vec![0.4, -0.2]);
        Ok(())
    }

    #[test]
    fn simd_wide_conv_convnext_and_rvq_preserve_streaming_and_centroid_parity()
    -> std::io::Result<()> {
        let conv = CausalConv1d {
            out_c: 10,
            in_c: 9,
            kernel: 3,
            dilation: 2,
            stride: 1,
            pad_mode: PadMode::Constant,
            weight: (0..(10 * 9 * 3))
                .map(|i| f32::from(u16::try_from((i % 29) + 1).unwrap_or(1)) * 0.01)
                .collect(),
            weight_okic: None,
            bias: Some(
                (0..10)
                    .map(|i| f32::from(u8::try_from(i).unwrap_or(0)) * 0.02)
                    .collect(),
            ),
        };
        let input: Vec<f32> = (0..(6 * 9))
            .map(|i| f32::from(u8::try_from(i % 13).unwrap_or(0)).mul_add(0.05, -0.3))
            .collect();
        let (offline, _) = conv.forward(&input, 6)?;
        let mut state = vec![0.0_f32; conv.stream_context_frames() * conv.in_c];
        let mut streamed = Vec::new();
        for chunk in input.chunks(2 * 9) {
            streamed.extend(conv.forward_stream(chunk, 2, &mut state)?);
        }
        assert_eq!(offline, streamed);

        let tconv_w: Vec<f32> = (0..(6 * 10 * 4))
            .map(|i| f32::from(u16::try_from((i % 19) + 1).unwrap_or(1)) * 0.015)
            .collect();
        let tconv = CausalTransConv1d::from_ic_oc_k(
            6,
            10,
            4,
            2,
            &tconv_w,
            Some(
                (0..10)
                    .map(|i| f32::from(u8::try_from(i).unwrap_or(0)) * -0.01)
                    .collect(),
            ),
        )?;
        let t_input: Vec<f32> = (0..(4 * 6))
            .map(|i| f32::from(u8::try_from(i % 11).unwrap_or(0)).mul_add(0.07, -0.2))
            .collect();
        let (t_offline, _) = tconv.forward(&t_input, 4)?;
        let mut carry = vec![0.0_f32; tconv.carry_frames() * tconv.out_c];
        let mut t_streamed = Vec::new();
        for chunk in t_input.chunks(2 * 6) {
            t_streamed.extend(tconv.forward_stream(chunk, 2, &mut carry)?);
        }
        assert_eq!(t_offline, t_streamed);

        let c = 10;
        let mid_c = 18;
        let cn = ConvNeXtBlock {
            channels: c,
            kernel: 3,
            dw_weight: vec![0.05; c * 3],
            dw_weight_kc: None,
            dw_bias: vec![0.01; c],
            norm_w: vec![1.0; c],
            norm_b: vec![0.0; c],
            pwconv1_w: (0..(mid_c * c))
                .map(|i| f32::from(u16::try_from((i % 17) + 1).unwrap_or(1)) * 0.01)
                .collect(),
            pwconv1_w_packed: None,
            pwconv1_b: vec![0.02; mid_c],
            pwconv2_w: (0..(c * mid_c))
                .map(|i| f32::from(u16::try_from((i % 23) + 1).unwrap_or(1)) * 0.01)
                .collect(),
            pwconv2_w_packed: None,
            pwconv2_b: vec![-0.01; c],
            gamma: vec![0.5; c],
        };
        let cn_in: Vec<f32> = (0..(4 * c))
            .map(|i| f32::from(u8::try_from(i % 9).unwrap_or(0)).mul_add(0.1, -0.4))
            .collect();
        let mut dw_all = vec![0.0_f32; 2 * c];
        let cn_batch = cn.forward_stream(&cn_in, 4, &mut dw_all)?;
        let mut dw_step = vec![0.0_f32; 2 * c];
        let mut cn_stream = Vec::new();
        for chunk in cn_in.chunks(2 * c) {
            cn_stream.extend(cn.forward_stream(chunk, 2, &mut dw_step)?);
        }
        assert_eq!(cn_batch, cn_stream);
        assert_eq!(dw_all, dw_step);
        Ok(())
    }

    #[test]
    fn snake_beta_parallel_matches_sequential_bits() -> std::io::Result<()> {
        let channels = 96_usize;
        let frames = 65_usize;
        let alpha: Vec<f32> = (0..channels)
            .map(|c| (f32::from(u8::try_from(c % 17).unwrap_or(0)) - 8.0) * 0.05)
            .collect();
        let beta: Vec<f32> = (0..channels)
            .map(|c| (f32::from(u8::try_from((c * 3) % 19).unwrap_or(0)) - 9.0) * 0.04)
            .collect();
        let snake = SnakeBeta::from_log_params(&alpha, &beta)?;
        let original: Vec<f32> = (0..frames * channels)
            .map(|i| (f32::from(u16::try_from(i % 97).unwrap_or(0)) - 48.0) * 0.03125)
            .collect();
        let mut seq = original.clone();
        snake.apply_in_place(&mut seq, frames)?;
        for threads in [18_usize, 4, 2] {
            let mut par = original.clone();
            snake.apply_in_place_parallel(&mut par, frames, threads)?;
            assert_eq!(
                par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "threads {threads}",
            );
        }
        // Verify SIMD sin^2 accuracy against f64 across signed values, non-quad tail, and fallback.
        let test_channels = 7_usize;
        let test_snake = SnakeBeta {
            a: vec![1.0, 2.5, 100.0, 0.5, 40_000.0, 3.0, 1.25],
            inv_b: vec![0.25, 0.5, 1.0, 0.75, 0.5, 0.25, 0.8],
        };
        let inputs = vec![
            0.5_f32, -0.75, 327.675, -0.0, 1.0, 10.5, -3.15, -1.5, 1.5, -10.0, 2.0, -2.0, 0.0,
            0.125,
        ];
        let mut actual = inputs.clone();
        test_snake.apply_in_place(&mut actual, 2)?;
        for frame in 0..2 {
            for ch in 0..test_channels {
                let raw_x = inputs[frame * test_channels + ch];
                let z = f64::from(test_snake.a[ch] * raw_x);
                let x = f64::from(raw_x);
                let ib = f64::from(test_snake.inv_b[ch]);
                let s = z.sin();
                let expected = s * s * ib + x;
                let got = f64::from(actual[frame * test_channels + ch]);
                let tol = 3.0e-7_f64.max(expected.abs() * 3.0e-7);
                assert!(
                    (got - expected).abs() <= tol,
                    "frame={frame} ch={ch} got={got} expected={expected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn zero_context_convolutions_and_convnext_match_padded_bits() -> std::io::Result<()> {
        let in_c = 6_usize;
        let out_c = 5_usize;
        let frames = 7_usize;
        let conv = CausalConv1d::from_oc_ic_k(
            out_c,
            in_c,
            1,
            1,
            1,
            PadMode::Constant,
            (0..out_c * in_c)
                .map(|i| (f32::from(u16::try_from(i % 13).unwrap_or(0)) - 6.0) * 0.0625)
                .collect(),
            Some(
                (0..out_c)
                    .map(|o| (f32::from(u8::try_from(o).unwrap_or(0)) - 2.0) * 0.125)
                    .collect(),
            ),
        )?;
        assert!(conv.weight_okic.is_none());
        let input: Vec<f32> = (0..frames * in_c)
            .map(|i| (f32::from(u16::try_from(i % 19).unwrap_or(0)) - 9.0) * 0.05)
            .collect();
        let mut expected = vec![0.0_f32; frames * out_c];
        for t in 0..frames {
            for o in 0..out_c {
                let mut acc = conv.bias.as_ref().map_or(0.0_f32, |b| b[o]);
                for c in 0..in_c {
                    acc = conv.weight[o * in_c + c].mul_add(input[t * in_c + c], acc);
                }
                expected[t * out_c + o] = acc;
            }
        }
        // Verify exact bit parity across offline/streaming and serial/parallel zero-context paths.
        let (off_out, off_frames) = conv.forward(&input, frames)?;
        assert_eq!(off_frames, frames);
        let mut empty_state = [];
        let stream_out = conv.forward_stream(&input, frames, &mut empty_state)?;
        assert_eq!(
            off_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            stream_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        for (got, want) in off_out.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6);
        }
        for threads in [4_usize, 2] {
            let (par_off, _) = conv.forward_parallel(&input, frames, threads)?;
            let par_stream =
                conv.forward_stream_parallel(&input, frames, &mut empty_state, threads)?;
            assert_eq!(
                par_off.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                off_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                par_stream.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                off_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }

        let c = 8_usize;
        let cn = ConvNeXtBlock {
            channels: c,
            kernel: 1,
            dw_weight: vec![0.25; c],
            dw_weight_kc: None,
            dw_bias: vec![-0.1; c],
            norm_w: vec![1.0; c],
            norm_b: vec![0.0; c],
            pwconv1_w: vec![0.05; 4 * c * c],
            pwconv1_w_packed: None,
            pwconv1_b: vec![0.01; 4 * c],
            pwconv2_w: vec![-0.02; c * 4 * c],
            pwconv2_w_packed: None,
            pwconv2_b: vec![0.03; c],
            gamma: vec![0.5; c],
        };
        let cn_in: Vec<f32> = (0..frames * c)
            .map(|i| (f32::from(u16::try_from(i % 11).unwrap_or(0)) - 5.0) * 0.1)
            .collect();
        let mut empty_dw = [];
        let cn_seq = cn.forward_stream(&cn_in, frames, &mut empty_dw)?;
        let cn_par = cn.forward_stream_parallel(&cn_in, frames, &mut empty_dw, 4)?;
        assert_eq!(
            cn_par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            cn_seq.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn dac_decode_with_poisoned_scratch_matches_fresh_bits() -> std::io::Result<()> {
        let dac = DacDecoder {
            conv_pre: CausalConv1d::from_oc_ic_k(
                8,
                4,
                7,
                1,
                1,
                PadMode::Constant,
                vec![0.03; 8 * 4 * 7],
                Some(vec![0.01; 8]),
            )?,
            blocks: vec![DacBlock {
                snake1: SnakeBeta::from_log_params(&[0.1; 8], &[0.0; 8])?,
                trans_conv: CausalTransConv1d::from_ic_oc_k(
                    8,
                    4,
                    4,
                    2,
                    &[0.05; 8 * 4 * 4],
                    Some(vec![-0.02; 4]),
                )?,
                res_units: std::array::from_fn(|u| DacResUnit {
                    act1: SnakeBeta {
                        a: vec![1.0; 4],
                        inv_b: vec![0.5; 4],
                    },
                    conv1: CausalConv1d {
                        out_c: 4,
                        in_c: 4,
                        kernel: 7,
                        dilation: [1, 3, 9][u],
                        stride: 1,
                        pad_mode: PadMode::Constant,
                        weight: vec![0.02; 4 * 4 * 7],
                        weight_okic: None,
                        bias: Some(vec![0.01; 4]),
                    },
                    act2: SnakeBeta {
                        a: vec![0.8; 4],
                        inv_b: vec![0.6; 4],
                    },
                    conv2: CausalConv1d {
                        out_c: 4,
                        in_c: 4,
                        kernel: 1,
                        dilation: 1,
                        stride: 1,
                        pad_mode: PadMode::Constant,
                        weight: vec![-0.03; 4 * 4],
                        weight_okic: None,
                        bias: Some(vec![0.0; 4]),
                    },
                }),
            }],
            snake_post: SnakeBeta::from_log_params(&[0.0; 4], &[0.1; 4])?,
            conv_post: CausalConv1d::from_oc_ic_k(
                1,
                4,
                7,
                1,
                1,
                PadMode::Constant,
                vec![0.04; 4 * 7],
                Some(vec![0.0]),
            )?,
        };
        let make_state = || CodecStreamState {
            pos: 0,
            pre_conv: Vec::new(),
            upsample_dw: Vec::new(),
            dac_pre: vec![0.0; 6 * 4],
            dac_carry: vec![vec![0.0; 2 * 4]],
            dac_ru: vec![[vec![0.0; 6 * 4], vec![0.0; 18 * 4], vec![0.0; 54 * 4]]],
            dac_post: vec![0.0; 6 * 4],
            kv_k: Vec::new(),
            kv_v: Vec::new(),
        };
        let mut seq_state = make_state();
        let mut scratch_state = make_state();
        let mut scratch = super::CodecDecodeScratch {
            conv_ext: vec![f32::NAN; 512],
            trans_carry: vec![f32::NAN; 64],
            dac: super::DacDecodeScratch {
                conv_ext: vec![f32::NAN; 512],
                dac_a: vec![f32::NAN; 256],
                dac_b: vec![f32::NAN; 256],
                res_buf: vec![f32::NAN; 256],
                block_buf: vec![f32::NAN; 256],
                audio: vec![f32::NAN; 64],
            },
            ..super::CodecDecodeScratch::default()
        };
        for step in 0..3_usize {
            let input: Vec<f32> = (0..2 * 4)
                .map(|i| (f32::from(u8::try_from((i + step * 3) % 11).unwrap_or(0)) - 5.0) * 0.1)
                .collect();
            let expected = dac.forward_stream_parallel(&input, 2, &mut seq_state, 2)?;
            let actual =
                dac.forward_stream_with_scratch(&input, 2, &mut scratch_state, 2, &mut scratch)?;
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "step {step}"
            );
        }
        Ok(())
    }

    #[test]
    fn convnext_vectorized_tanh_gelu_matches_f64_reference() -> std::io::Result<()> {
        use fearless_simd::{Level, dispatch, f32x4, prelude::*};
        let level = Level::new();
        let mut grid: Vec<f32> = (-2000_i32..=2000)
            .map(|i| f32::from(i16::try_from(i).unwrap_or(0)) * 0.01)
            .collect();
        grid.extend([
            -0.0_f32, 0.0, 0.499, 0.5, 0.501, -0.499, -0.5, -0.501, 9.4, 9.5, 12.0,
        ]);
        for chunk in grid.chunks(4) {
            let mut buf = [0.0_f32; 4];
            for (i, &v) in chunk.iter().enumerate() {
                buf[i] = v;
            }
            let got_simd: [f32; 4] = dispatch!(level, simd => {
                super::tanh_f32x4(simd, f32x4::from_slice(simd, &buf)).into()
            });
            for (i, &z) in chunk.iter().enumerate() {
                let got_sc = super::tanh_scalar(z);
                assert_eq!(
                    got_simd[i].to_bits(),
                    got_sc.to_bits(),
                    "SIMD vs scalar tanh mismatch at z={z}"
                );
                let expected = f64::from(z).tanh();
                let err = (f64::from(got_simd[i]) - expected).abs();
                assert!(err <= 4.0e-7, "tanh error {err} at z={z}");
            }
        }

        let channels = 9_usize;
        let kernel = 3_usize;
        let frames = 6_usize;
        let mid_c = 19_usize;
        let cn = ConvNeXtBlock {
            channels,
            kernel,
            dw_weight: values(channels * kernel),
            dw_weight_kc: None,
            dw_bias: values(channels),
            norm_w: vec![1.0; channels],
            norm_b: values(channels),
            pwconv1_w: values(mid_c * channels),
            pwconv1_w_packed: None,
            pwconv1_b: values(mid_c),
            pwconv2_w: values(channels * mid_c),
            pwconv2_w_packed: None,
            pwconv2_b: values(channels),
            gamma: values(channels),
        };
        let input = values(frames * channels);
        let mut dw_state = values((kernel - 1) * channels);
        let actual = cn.forward_stream(&input, frames, &mut dw_state)?;

        // Verify ConvNeXt output against exact f64 tanh-GELU reference.
        let mut ext = values((kernel - 1) * channels);
        ext.extend_from_slice(&input);
        let k_gelu = (2.0_f64 / core::f64::consts::PI).sqrt();
        for t in 0..frames {
            let mut norm = vec![0.0_f64; channels];
            for ch in 0..channels {
                let mut acc = f64::from(cn.dw_bias[ch]);
                for ki in 0..kernel {
                    acc += f64::from(cn.dw_weight[ch * kernel + ki])
                        * f64::from(ext[(t + ki) * channels + ch]);
                }
                norm[ch] = acc;
            }
            let mean = norm.iter().sum::<f64>() / f64::from(u8::try_from(channels).unwrap_or(1));
            let var = norm.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>()
                / f64::from(u8::try_from(channels).unwrap_or(1));
            let inv_std = 1.0_f64 / (var + 1e-6_f64).sqrt();
            for ch in 0..channels {
                norm[ch] = (norm[ch] - mean) * inv_std * f64::from(cn.norm_w[ch])
                    + f64::from(cn.norm_b[ch]);
            }
            let mut mid = vec![0.0_f64; mid_c];
            for m in 0..mid_c {
                let mut acc = f64::from(cn.pwconv1_b[m]);
                for ch in 0..channels {
                    acc += f64::from(cn.pwconv1_w[m * channels + ch]) * norm[ch];
                }
                let inner = k_gelu * (acc + 0.044_715_f64 * acc * acc * acc);
                mid[m] = 0.5_f64 * acc * (1.0_f64 + inner.tanh());
            }
            for ch in 0..channels {
                let mut acc = f64::from(cn.pwconv2_b[ch]);
                for m in 0..mid_c {
                    acc += f64::from(cn.pwconv2_w[ch * mid_c + m]) * mid[m];
                }
                let expected = f64::from(input[t * channels + ch]) + acc * f64::from(cn.gamma[ch]);
                let got = f64::from(actual[t * channels + ch]);
                assert!(
                    (got - expected).abs() <= 2.0e-6,
                    "t={t} ch={ch} got={got} expected={expected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn causal_conv1d_four_frame_tiled_gemm_matches_single_frame_bits() -> std::io::Result<()> {
        for (kernel, dilation, in_c, out_c) in
            [(1_usize, 1_usize, 259_usize, 131_usize), (3, 2, 129, 133)]
        {
            let conv = CausalConv1d::from_oc_ic_k(
                out_c,
                in_c,
                kernel,
                dilation,
                1,
                PadMode::Constant,
                values(out_c * in_c * kernel),
                Some(values(out_c)),
            )?;
            for frames in [4_usize, 5, 9] {
                let input = values(frames * in_c);
                let init_state = values(conv.stream_context_frames() * in_c);
                let mut per_frame_state = init_state.clone();
                let mut per_frame = Vec::with_capacity(frames * out_c);
                for f in 0..frames {
                    per_frame.extend(conv.forward_stream(
                        &input[f * in_c..(f + 1) * in_c],
                        1,
                        &mut per_frame_state,
                    )?);
                }
                for threads in [18_usize, 4, 1] {
                    let mut batch_state = init_state.clone();
                    let batched =
                        conv.forward_stream_parallel(&input, frames, &mut batch_state, threads)?;
                    assert_eq!(
                        batched.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        per_frame.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "kernel={kernel} frames={frames} threads={threads}"
                    );
                    assert_eq!(batch_state, per_frame_state);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn causal_conv1d_okic_zero_spill_matches_f64_and_parallel_streaming_bits() -> std::io::Result<()>
    {
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .clamp(1, 16);
        // Exercise both small odd dims and large >= 1 MiB weights (oc-parallel + 4x4 SIMD transpose).
        for (in_c, out_c, kernel, dilation) in
            [(19_usize, 17_usize, 7_usize, 9_usize), (131, 289, 7, 9)]
        {
            let weight = values(out_c * in_c * kernel);
            let bias = values(out_c);
            let conv = CausalConv1d::from_oc_ic_k(
                out_c,
                in_c,
                kernel,
                dilation,
                1,
                PadMode::Constant,
                weight.clone(),
                Some(bias.clone()),
            )?;
            assert!(conv.weight_okic.is_some());
            let mut conv_fallback = conv.clone();
            conv_fallback.weight_okic = None;

            let ctx_frames = conv.stream_context_frames();
            let full_input = values(64 * in_c);
            let mut full_ref = vec![0.0_f64; 64 * out_c];
            let row_chunk = 64_usize.div_ceil(workers);
            std::thread::scope(|scope| {
                for (chunk_idx, out_chunk) in full_ref.chunks_mut(row_chunk * out_c).enumerate() {
                    let t_start = chunk_idx * row_chunk;
                    let weight_ref = &weight;
                    let bias_ref = &bias;
                    let input_ref = &full_input;
                    scope.spawn(move || {
                        for (local_t, row) in out_chunk.chunks_exact_mut(out_c).enumerate() {
                            let t = t_start + local_t;
                            for (oc, slot) in row.iter_mut().enumerate() {
                                let mut acc = f64::from(bias_ref[oc]);
                                for k in 0..kernel {
                                    let src_t = t + k * dilation;
                                    if src_t >= ctx_frames {
                                        let in_t = src_t - ctx_frames;
                                        for ic in 0..in_c {
                                            acc += f64::from(
                                                weight_ref[(oc * in_c + ic) * kernel + k],
                                            ) * f64::from(input_ref[in_t * in_c + ic]);
                                        }
                                    }
                                }
                                *slot = acc;
                            }
                        }
                    });
                }
            });

            let frame_list: &[usize] = if in_c == 131 {
                &[1, 4, 32, 64]
            } else {
                &[1, 2, 3, 4, 32, 64]
            };
            let mut cases = Vec::with_capacity(frame_list.len());
            for &frames in frame_list {
                let input = &full_input[..frames * in_c];
                let (offline_t1, out_frames) = conv.forward_parallel(input, frames, 1)?;
                assert_eq!(out_frames, frames);

                // Verify f64 reference within <= 2e-5 (causal left-padding makes prefix references exact).
                for (idx, (&got_f32, &acc)) in offline_t1
                    .iter()
                    .zip(&full_ref[..frames * out_c])
                    .enumerate()
                {
                    let got = f64::from(got_f32);
                    let t = idx / out_c;
                    let oc = idx % out_c;
                    assert!(
                        (got - acc).abs() <= 2e-5,
                        "f64 mismatch in_c={in_c} out_c={out_c} frames={frames} t={t} oc={oc}: got={got} expected={acc}"
                    );
                }

                cases.push((frames, input, offline_t1));
            }

            // Keep independent callers concurrent. Each caller can reuse its
            // native worker team and scratch across all frame sizes.
            std::thread::scope(|scope| -> std::io::Result<()> {
                let h_threads = scope.spawn(|| -> std::io::Result<()> {
                    let mut st = vec![0.0_f32; ctx_frames * in_c];
                    for &(frames, input, ref offline_ref) in &cases {
                        let thread_counts: &[usize] =
                            if matches!(frames, 1 | 4) || (in_c != 131 && frames == 64) {
                                &[16, 10, 4, 1]
                            } else {
                                &[16, 1]
                            };
                        for &threads in thread_counts {
                            if threads > 1 {
                                let (par_off, _) = conv.forward_parallel(input, frames, threads)?;
                                assert_f32_bits_eq(
                                    &par_off,
                                    offline_ref,
                                    &format!(
                                        "offline threads={threads} in_c={in_c} out_c={out_c} frames={frames}"
                                    ),
                                );
                            }
                            st.fill(0.0);
                            let par_stream =
                                conv.forward_stream_parallel(input, frames, &mut st, threads)?;
                            assert_f32_bits_eq(
                                &par_stream,
                                offline_ref,
                                &format!(
                                    "stream threads={threads} in_c={in_c} out_c={out_c} frames={frames}"
                                ),
                            );
                        }
                    }
                    Ok(())
                });
                let h_fallback = scope.spawn(|| -> std::io::Result<()> {
                    for &(frames, input, ref offline_ref) in &cases {
                        if matches!(frames, 1 | 4 | 64) {
                            let (fallback_out, _) =
                                conv_fallback.forward_parallel(input, frames, 16)?;
                            assert_f32_bits_eq(
                                &fallback_out,
                                offline_ref,
                                &format!(
                                    "fallback weight_okic=None mismatch in_c={in_c} out_c={out_c} frames={frames}"
                                ),
                            );
                        }
                    }
                    Ok(())
                });
                let h_chunked = scope.spawn(|| -> std::io::Result<()> {
                    let mut chunk_state = vec![0.0_f32; ctx_frames * in_c];
                    for &(frames, input, ref offline_ref) in &cases {
                        // Verify chunked [1, 2, 4, 8] streaming vs offline bits.
                        chunk_state.fill(0.0);
                        let mut streamed = Vec::with_capacity(frames * out_c);
                        let mut cursor = 0_usize;
                        let mut chunk_cycle = [1_usize, 2, 4, 8].into_iter().cycle();
                        while cursor < frames {
                            let take = chunk_cycle.next().unwrap_or(1).min(frames - cursor);
                            streamed.extend(conv.forward_stream_parallel(
                                &input[cursor * in_c..(cursor + take) * in_c],
                                take,
                                &mut chunk_state,
                                16,
                            )?);
                            cursor += take;
                        }
                        assert_f32_bits_eq(
                            &streamed,
                            offline_ref,
                            &format!(
                                "chunked [1,2,4,8] streaming mismatch in_c={in_c} out_c={out_c} frames={frames}"
                            ),
                        );
                    }
                    Ok(())
                });
                h_threads
                    .join()
                    .map_err(|_| std::io::Error::other("conv thread sweep panicked"))??;
                h_fallback
                    .join()
                    .map_err(|_| std::io::Error::other("conv fallback panicked"))??;
                h_chunked
                    .join()
                    .map_err(|_| std::io::Error::other("conv chunked panicked"))??;
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn causal_trans_conv1d_dac_block0_and_odd_shapes_preserve_zero_ulp_bits() -> std::io::Result<()>
    {
        std::thread::scope(|outer| -> std::io::Result<()> {
            let odd_handle = outer.spawn(|| -> std::io::Result<()> {
                // Odd out_c and kernel > 2 * stride against complete scalar reference across frames & threads.
                for (in_c, out_c, kernel, stride) in
                    [(19_usize, 17_usize, 11_usize, 3_usize), (37, 23, 9, 2)]
                {
                    let raw_weight = values(in_c * out_c * kernel);
                    let bias = values(out_c);
                    let trans = CausalTransConv1d::from_ic_oc_k(
                        in_c,
                        out_c,
                        kernel,
                        stride,
                        &raw_weight,
                        Some(bias.clone()),
                    )?;
                    let initial_carry = values(trans.carry_frames() * out_c);
                    let full_input = values(32 * in_c);
                    for frames in [1_usize, 2, 4, 13, 32] {
                        let input = &full_input[..frames * in_c];
                        let mut expected =
                            vec![0.0_f32; (frames * stride + trans.carry_frames()) * out_c];
                        expected[..initial_carry.len()].copy_from_slice(&initial_carry);
                        for t in 0..frames {
                            for ic in 0..in_c {
                                for oc in 0..out_c {
                                    for k in 0..kernel {
                                        let dest = (t * stride + k) * out_c + oc;
                                        expected[dest] = input[t * in_c + ic].mul_add(
                                            raw_weight[(ic * out_c + oc) * kernel + k],
                                            expected[dest],
                                        );
                                    }
                                }
                            }
                        }
                        let expected_carry = expected[frames * stride * out_c..].to_vec();
                        expected.truncate(frames * stride * out_c);
                        for row in expected.chunks_exact_mut(out_c) {
                            for (value, &b) in row.iter_mut().zip(&bias) {
                                *value += b;
                            }
                        }
                        for threads in [16_usize, 10, 4, 1] {
                            let mut carry = initial_carry.clone();
                            let actual =
                                trans.forward_stream_parallel(input, frames, &mut carry, threads)?;
                            assert_f32_bits_eq(
                                &actual,
                                &expected,
                                &format!("odd tconv mismatch in_c={in_c} out_c={out_c} k={kernel} s={stride} frames={frames} threads={threads}"),
                            );
                            assert_f32_bits_eq(
                                &carry,
                                &expected_carry,
                                &format!("odd tconv carry in_c={in_c} out_c={out_c} frames={frames} threads={threads}"),
                            );
                        }
                    }
                }
                Ok(())
            });

            // Phase-OC parallel DAC-style geometry >= PHASE_OC_THRESHOLD_BYTES (1 MiB): in_c=192, out_c=96, k=16, s=8.
            let in_c = 192_usize;
            let out_c = 96_usize;
            let kernel = 16_usize;
            let stride = 8_usize;
            let raw_weight = values(in_c * out_c * kernel);
            let bias = values(out_c);
            let block0 = CausalTransConv1d::from_ic_oc_k(
                in_c,
                out_c,
                kernel,
                stride,
                &raw_weight,
                Some(bias.clone()),
            )?;
            let initial_carry = values(block0.carry_frames() * out_c);
            let full_input = values(32 * in_c);
            let block0_ref = &block0;
            let initial_carry_ref = &initial_carry;
            let full_input_ref = &full_input;
            let raw_weight_ref = &raw_weight;
            let bias_ref = &bias;

            const BLOCK0_FRAMES: [usize; 3] = [1, 4, 32];
            let block0_coords: Vec<Vec<(usize, usize)>> = BLOCK0_FRAMES
                .iter()
                .map(|&frames| {
                    if frames <= 4 {
                        (0..frames * stride + block0_ref.carry_frames())
                            .flat_map(|y| {
                                [0_usize, 15, 16, 17, 47, 95]
                                    .into_iter()
                                    .map(move |oc| (y, oc))
                            })
                            .collect()
                    } else {
                        [0_usize, 7, 8, 9, 127, 255, 256, 263]
                            .into_iter()
                            .flat_map(|y| {
                                [0_usize, 15, 16, 63, 95].into_iter().map(move |oc| (y, oc))
                            })
                            .collect()
                    }
                })
                .collect();

            let (t1_runs, par_runs, coords_runs) =
                std::thread::scope(|inner| -> std::io::Result<_> {
                    let t1_h = inner.spawn(|| -> std::io::Result<Vec<_>> {
                        let mut out = Vec::with_capacity(BLOCK0_FRAMES.len());
                        for &frames in &BLOCK0_FRAMES {
                            let input = &full_input_ref[..frames * in_c];
                            let mut carry_ref = initial_carry_ref.clone();
                            let out_t1 = block0_ref.forward_stream_parallel(
                                input,
                                frames,
                                &mut carry_ref,
                                1,
                            )?;
                            out.push((out_t1, carry_ref));
                        }
                        Ok(out)
                    });
                    // Reuse one thread-local RowWorkerPool across every [1, 4, 32] frame batch.
                    let par_h = inner.spawn(|| -> std::io::Result<Vec<_>> {
                        let mut runs = Vec::with_capacity(BLOCK0_FRAMES.len() * 2);
                        for &frames in &BLOCK0_FRAMES {
                            let input = &full_input_ref[..frames * in_c];
                            let mut frame_runs = Vec::with_capacity(2);
                            for threads in [16_usize, 10] {
                                let mut carry = initial_carry_ref.clone();
                                let out_par = block0_ref
                                    .forward_stream_parallel(input, frames, &mut carry, threads)?;
                                frame_runs.push((threads, out_par, carry));
                            }
                            runs.push(frame_runs);
                        }
                        Ok(runs)
                    });
                    let coords_ref = &block0_coords;
                    let coords_h = inner.spawn(move || -> Vec<Vec<(usize, usize, u32)>> {
                        BLOCK0_FRAMES
                            .iter()
                            .zip(coords_ref)
                            .map(|(&frames, coords)| {
                                let input = &full_input_ref[..frames * in_c];
                                coords
                                    .iter()
                                    .map(|&(y, oc)| {
                                        let mut acc = if y < block0_ref.carry_frames() {
                                            initial_carry_ref[y * out_c + oc]
                                        } else {
                                            0.0_f32
                                        };
                                        for t in 0..frames {
                                            if y >= t * stride && y < t * stride + kernel {
                                                let k = y - t * stride;
                                                for ic in 0..in_c {
                                                    acc = input[t * in_c + ic].mul_add(
                                                        raw_weight_ref
                                                            [(ic * out_c + oc) * kernel + k],
                                                        acc,
                                                    );
                                                }
                                            }
                                        }
                                        if y < frames * stride {
                                            acc += bias_ref[oc];
                                        }
                                        (y, oc, acc.to_bits())
                                    })
                                    .collect()
                            })
                            .collect()
                    });
                    let t1_runs = t1_h
                        .join()
                        .map_err(|_| std::io::Error::other("block0 t=1 worker panicked"))??;
                    let par_runs = par_h
                        .join()
                        .map_err(|_| std::io::Error::other("block0 parallel worker panicked"))??;
                    let coords_runs = coords_h
                        .join()
                        .map_err(|_| std::io::Error::other("block0 scalar worker panicked"))?;
                    Ok((t1_runs, par_runs, coords_runs))
                })?;

            for (((frames, (out_t1, carry_ref)), frame_par), scalar_expected) in BLOCK0_FRAMES
                .into_iter()
                .zip(t1_runs)
                .zip(par_runs)
                .zip(coords_runs)
            {
                for (y, oc, expected_bits) in scalar_expected {
                    if y < frames * stride {
                        assert_eq!(
                            out_t1[y * out_c + oc].to_bits(),
                            expected_bits,
                            "DAC Block 0 0-ULP scalar mismatch frames={frames} y={y} oc={oc}"
                        );
                    } else {
                        let cy = y - frames * stride;
                        assert_eq!(
                            carry_ref[cy * out_c + oc].to_bits(),
                            expected_bits,
                            "DAC Block 0 0-ULP carry mismatch frames={frames} cy={cy} oc={oc}"
                        );
                    }
                }
                for (threads, out_par, carry) in frame_par {
                    assert_f32_bits_eq(
                        &out_par,
                        &out_t1,
                        &format!("DAC Block 0 frames={frames} threads={threads}"),
                    );
                    assert_f32_bits_eq(
                        &carry,
                        &carry_ref,
                        &format!("DAC Block 0 carry frames={frames} threads={threads}"),
                    );
                }
            }
            odd_handle
                .join()
                .map_err(|_| std::io::Error::other("odd trans_conv worker panicked"))??;
            Ok(())
        })
    }

    #[test]
    fn convnext_three_stage_parallel_matches_single_thread_bits() -> std::io::Result<()> {
        const FRAMES_LIST: [usize; 4] = [1, 2, 4, 16];
        let setups: Vec<_> = [(129_usize, 517_usize), (192, 512)]
            .into_iter()
            .map(|(channels, mid_c)| {
                let kernel = 7_usize;
                let dw_weight = values(channels * kernel);
                let dw_weight_kc = Some(ConvNeXtBlock::pack_dw_kc(&dw_weight, channels, kernel));
                let block = ConvNeXtBlock {
                    channels,
                    kernel,
                    dw_weight,
                    dw_weight_kc,
                    dw_bias: values(channels),
                    norm_w: vec![1.05; channels],
                    norm_b: values(channels),
                    pwconv1_w: values(mid_c * channels),
                    pwconv1_w_packed: None,
                    pwconv1_b: values(mid_c),
                    pwconv2_w: values(channels * mid_c),
                    pwconv2_w_packed: None,
                    pwconv2_b: values(channels),
                    gamma: values(channels),
                };
                let full_input = values(16 * channels);
                let init_state = values((kernel - 1) * channels);
                (channels, mid_c, block, full_input, init_state)
            })
            .collect();
        let setups_ref = &setups;
        let run_all = |threads: usize| -> std::io::Result<Vec<(Vec<f32>, Vec<f32>)>> {
            let mut results = Vec::with_capacity(setups_ref.len() * FRAMES_LIST.len());
            for &(channels, _, ref block, ref full_input, ref init_state) in setups_ref {
                for &frames in &FRAMES_LIST {
                    let input = &full_input[..frames * channels];
                    let mut st = init_state.clone();
                    let out = block.forward_stream_parallel(input, frames, &mut st, threads)?;
                    results.push((out, st));
                }
            }
            Ok(results)
        };
        let (t1_runs, t16_runs) = std::thread::scope(|scope| -> std::io::Result<_> {
            let h1 = scope.spawn(|| run_all(1));
            // Reuse one thread-local RowWorkerPool across every shape and frame batch.
            let h16 = scope.spawn(|| run_all(16));
            let t1_runs = h1
                .join()
                .map_err(|_| std::io::Error::other("ConvNeXt t=1 worker panicked"))??;
            let t16_runs = h16
                .join()
                .map_err(|_| std::io::Error::other("ConvNeXt t=16 worker panicked"))??;
            Ok((t1_runs, t16_runs))
        })?;
        let labels = setups.iter().flat_map(|&(channels, mid_c, _, _, _)| {
            FRAMES_LIST
                .iter()
                .map(move |&frames| (channels, mid_c, frames))
        });
        for ((channels, mid_c, frames), ((out_t1, state_t1), (out_t16, state_t16))) in
            labels.zip(t1_runs.into_iter().zip(t16_runs))
        {
            assert_f32_bits_eq(
                &out_t16,
                &out_t1,
                &format!(
                    "ConvNeXt threads=1 vs 16 mismatch channels={channels} mid_c={mid_c} frames={frames}"
                ),
            );
            assert_eq!(state_t16, state_t1);
        }

        // Verify ConvNeXtBlock::from_weights_packed_only drops raw weights when packed and
        // matches unpacked bit-for-bit across F_TILE=32 and IC_TILE=128 boundaries.
        std::thread::scope(|scope| -> std::io::Result<()> {
            let handles: Vec<_> = setups
                .into_iter()
                .map(|(channels, mid_c, raw_block, _, _)| {
                    scope.spawn(move || -> std::io::Result<()> {
                        let kernel = raw_block.kernel;
                        let packed_block = ConvNeXtBlock::from_weights_packed_only(
                            channels,
                            kernel,
                            raw_block.dw_weight.clone(),
                            raw_block.dw_bias.clone(),
                            raw_block.norm_w.clone(),
                            raw_block.norm_b.clone(),
                            raw_block.pwconv1_w.clone(),
                            raw_block.pwconv1_b.clone(),
                            raw_block.pwconv2_w.clone(),
                            raw_block.pwconv2_b.clone(),
                            raw_block.gamma.clone(),
                        )?;
                        assert!(packed_block.pwconv1_w.is_empty());
                        assert!(packed_block.pwconv1_w_packed.is_some());
                        assert!(packed_block.pwconv2_w.is_empty());
                        assert!(packed_block.pwconv2_w_packed.is_some());

                        let raw_ref = &raw_block;
                        let pkg_ref = &packed_block;
                        std::thread::scope(|inner| -> std::io::Result<()> {
                            let h_raw = inner.spawn(move || -> std::io::Result<()> {
                                for frames in [1_usize, 7, 32, 33] {
                                    let input = values(frames * channels);
                                    let init_st = values((kernel - 1) * channels);
                                    for threads in [8_usize, 1] {
                                        let mut st_raw = init_st.clone();
                                        let out_raw = raw_ref.forward_stream_parallel(
                                            &input,
                                            frames,
                                            &mut st_raw,
                                            threads,
                                        )?;
                                        let mut st_pkg = init_st.clone();
                                        let out_pkg = pkg_ref.forward_stream_parallel(
                                            &input,
                                            frames,
                                            &mut st_pkg,
                                            threads,
                                        )?;
                                        assert_f32_bits_eq(
                                            &out_pkg,
                                            &out_raw,
                                            &format!(
                                                "ConvNeXt packed_only mismatch c={channels} mid_c={mid_c} frames={frames} threads={threads}"
                                            ),
                                        );
                                        assert_eq!(st_pkg, st_raw);
                                    }
                                }
                                Ok(())
                            });
                            h_raw
                                .join()
                                .map_err(|_| std::io::Error::other("ConvNeXt shape worker panicked"))?
                        })
                    })
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| std::io::Error::other("ConvNeXt outer worker panicked"))??;
            }
            Ok(())
        })?;
        Ok(())
    }

    #[test]
    fn snake_beta_estrin_4x_and_apply_from_into_match_f64_and_parallel_bits() -> std::io::Result<()>
    {
        for channels in [1_usize, 7, 17, 96] {
            let a: Vec<f32> = (0..channels)
                .map(|c| match c % 5 {
                    0 => 0.0,
                    1 => 1.5,
                    2 => 100.0,
                    3 => 50_000.0, // Exercises |a * x| > 32_768 fallback even inside 16-lane chunks.
                    _ => 0.75,
                })
                .collect();
            let inv_b: Vec<f32> = (0..channels)
                .map(|c| 0.25 + f32::from(u8::try_from(c % 7).unwrap_or(0)) * 0.15)
                .collect();
            let snake = SnakeBeta { a, inv_b };

            for frames in [1_usize, 2, 17, 65] {
                let src: Vec<f32> = (0..frames * channels)
                    .map(|i| {
                        let base =
                            f32::from(i16::try_from((i * 19) % 101).unwrap_or(0) - 50) * 0.67;
                        if i % 23 == 0 {
                            base * 100.0
                        } else if i % 29 == 0 {
                            -0.0_f32
                        } else {
                            base
                        }
                    })
                    .collect();

                let mut seq = src.clone();
                snake.apply_in_place_parallel(&mut seq, frames, 1)?;
                let seq_bits: Vec<u32> = seq.iter().map(|v| v.to_bits()).collect();

                // Verify <= 5e-7 accuracy against f64::sin across in-range and |a * x| > 32_768.
                for frame in 0..frames {
                    for ch in 0..channels {
                        let raw_x = src[frame * channels + ch];
                        let z = f64::from(snake.a[ch] * raw_x);
                        let s = z.sin();
                        let expected = s * s * f64::from(snake.inv_b[ch]) + f64::from(raw_x);
                        let got = f64::from(seq[frame * channels + ch]);
                        let tol = 5.0e-7_f64.max(expected.abs() * 5.0e-7);
                        assert!(
                            (got - expected).abs() <= tol,
                            "SnakeBeta f64 mismatch ch={channels} frames={frames} f={frame} c={ch}: got={got} expected={expected}"
                        );
                    }
                }

                // Verify 0-ULP parity across threads=1 vs 16 and apply_from_into (even with poisoned dst).
                for threads in [1_usize, 16] {
                    let mut par = src.clone();
                    snake.apply_in_place_parallel(&mut par, frames, threads)?;
                    assert_eq!(
                        par.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        seq_bits,
                        "apply_in_place channels={channels} frames={frames} threads={threads}"
                    );

                    let mut dst = vec![f32::NAN; src.len() + 32];
                    snake.apply_from_into(&src, &mut dst, frames, threads)?;
                    assert_eq!(
                        dst.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        seq_bits,
                        "apply_from_into channels={channels} frames={frames} threads={threads}"
                    );
                }
            }
        }

        // Verify DacResUnit fused copy + parallel residual add preserves 0-ULP across threads=1 vs 16.
        let ch = 96_usize;
        let ru = DacResUnit {
            act1: SnakeBeta::from_log_params(&vec![0.1; ch], &vec![0.05; ch])?,
            conv1: CausalConv1d::from_oc_ic_k(
                ch,
                ch,
                7,
                3,
                1,
                PadMode::Constant,
                values(ch * ch * 7),
                Some(values(ch)),
            )?,
            act2: SnakeBeta::from_log_params(&vec![-0.1; ch], &vec![0.1; ch])?,
            conv2: CausalConv1d::from_oc_ic_k(
                ch,
                ch,
                1,
                1,
                1,
                PadMode::Constant,
                values(ch * ch),
                Some(values(ch)),
            )?,
        };
        let frames = 64_usize;
        let input = values(frames * ch);
        let init_state = values(ru.conv1.stream_context_frames() * ch);
        let mut st1 = init_state.clone();
        let mut st16 = init_state;
        let out1 = ru.forward_stream_parallel(&input, frames, &mut st1, 1)?;
        let out16 = ru.forward_stream_parallel(&input, frames, &mut st16, 16)?;
        assert_eq!(
            out16.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(st16, st1);
        Ok(())
    }

    #[test]
    fn packed_only_conv_drops_duplicate_weight_and_matches_full_bits() -> std::io::Result<()> {
        for (in_c, out_c, kernel, dilation) in [
            (17_usize, 13_usize, 7_usize, 3_usize),
            (131, 289, 7, 1),
            (16, 20, 1, 1),
        ] {
            let weight = values(out_c * in_c * kernel);
            let bias = Some(values(out_c));
            let full = CausalConv1d::from_oc_ic_k(
                out_c,
                in_c,
                kernel,
                dilation,
                1,
                PadMode::Constant,
                weight.clone(),
                bias.clone(),
            )?;
            let packed = CausalConv1d::from_oc_ic_k_packed_only(
                out_c,
                in_c,
                kernel,
                dilation,
                1,
                PadMode::Constant,
                weight,
                bias,
            )?;
            if kernel > 1 || out_c >= 16 {
                assert!(packed.weight.is_empty());
                assert!(packed.weight_okic.is_some());
            } else {
                assert!(!packed.weight.is_empty());
                assert!(packed.weight_okic.is_none());
            }
            for frames in [1_usize, 5, 17] {
                let input = values(frames * in_c);
                let (full_off, _) = full.forward_parallel(&input, frames, 4)?;
                let (pack_off, _) = packed.forward_parallel(&input, frames, 4)?;
                assert_f32_bits_eq(&pack_off, &full_off, "packed_only offline");

                let mut st_full = values(full.stream_context_frames() * in_c);
                let mut st_pack = st_full.clone();
                let full_st = full.forward_stream_parallel(&input, frames, &mut st_full, 4)?;
                let pack_st = packed.forward_stream_parallel(&input, frames, &mut st_pack, 4)?;
                assert_f32_bits_eq(&pack_st, &full_st, "packed_only stream");
                assert_eq!(st_pack, st_full);
            }
        }
        Ok(())
    }

    #[test]
    fn convnext_dw_layernorm_overflow_emits_nan_instead_of_zeroing() {
        let level = fearless_simd::Level::new();
        let mut norm_row = [1.0e20_f32; 8];
        let ext = [0.0_f32; 16];
        let dw_w = [0.0_f32; 8];
        let nw = [1.0_f32; 8];
        let nb = [0.5_f32; 8];
        // Direct kernel overflow case on norm_row via alternating huge dw_b.
        let huge_b = [
            1.0e20_f32, -1.0e20, 1.0e20, -1.0e20, 1.0e20, -1.0e20, 1.0e20, -1.0e20,
        ];
        super::dispatch!(level, simd => {
            super::convnext_dw_layernorm_row_simd(
                simd,
                &ext,
                0,
                (8, 1, 1.0_f32 / 8.0_f32),
                (&dw_w, &huge_b, &nw, &nb),
                &mut norm_row,
            );
        });
        assert!(norm_row.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn direct_scatter_time_first_matches_single_thread_bits_across_codec_layers()
    -> std::io::Result<()> {
        // 1. CausalConv1d: large weights (>= 1 MiB) hitting direct-scatter TimeFirstBand
        //    with both packed_16 (non-16-aligned out_c = 133, in_c = 384, k = 7, residual)
        //    and unpacked (!packed_16, out_c = 13, in_c = 4096, k = 7) as well as stride > 1.
        for (in_c, out_c, kernel, stride, with_residual) in [
            (384_usize, 133_usize, 7_usize, 1_usize, true),
            (4096_usize, 13_usize, 7_usize, 1_usize, true),
            (384_usize, 133_usize, 7_usize, 2_usize, false),
        ] {
            let conv = CausalConv1d::from_oc_ic_k(
                out_c,
                in_c,
                kernel,
                1,
                stride,
                PadMode::Constant,
                values(out_c * in_c * kernel),
                Some(values(out_c)),
            )?;
            for frames in [2_usize, 5, 13] {
                if stride > 1 {
                    let input = values(frames * in_c);
                    let (out_t1, f1) = conv.forward_parallel(&input, frames, 1)?;
                    let (out_t16, f16) = conv.forward_parallel(&input, frames, 16)?;
                    assert_eq!(f1, f16);
                    assert_f32_bits_eq(
                        &out_t16,
                        &out_t1,
                        &format!(
                            "CausalConv1d stride={stride} direct-scatter in_c={in_c} out_c={out_c} frames={frames}"
                        ),
                    );
                } else {
                    let input = values(frames * in_c);
                    let residual = with_residual.then(|| values(frames * out_c));
                    let init_state = values(conv.stream_context_frames() * in_c);
                    let mut st1 = init_state.clone();
                    let mut st16 = init_state;
                    let mut ext1 = Vec::new();
                    let mut ext16 = Vec::new();
                    let mut out1 = Vec::new();
                    let mut out16 = Vec::new();
                    conv.forward_stream_into_with_residual(
                        &input,
                        frames,
                        &mut st1,
                        1,
                        &mut ext1,
                        residual.as_deref(),
                        &mut out1,
                    )?;
                    conv.forward_stream_into_with_residual(
                        &input,
                        frames,
                        &mut st16,
                        16,
                        &mut ext16,
                        residual.as_deref(),
                        &mut out16,
                    )?;
                    assert_f32_bits_eq(
                        &out16,
                        &out1,
                        &format!(
                            "CausalConv1d stream direct-scatter in_c={in_c} out_c={out_c} frames={frames}"
                        ),
                    );
                    assert_eq!(st16, st1);
                }
            }
        }

        // 2. CausalTransConv1d: phase-OC direct-scatter (>= 1 MiB) with non-multiple-of-16 out_c.
        {
            let (in_c, out_c, kernel, stride) = (192_usize, 101_usize, 16_usize, 8_usize);
            let trans = CausalTransConv1d::from_ic_oc_k(
                in_c,
                out_c,
                kernel,
                stride,
                &values(in_c * out_c * kernel),
                Some(values(out_c)),
            )?;
            let init_carry = values(trans.carry_frames() * out_c);
            for frames in [2_usize, 5, 13] {
                let input = values(frames * in_c);
                let mut c1 = init_carry.clone();
                let mut c16 = init_carry.clone();
                let out1 = trans.forward_stream_parallel(&input, frames, &mut c1, 1)?;
                let out16 = trans.forward_stream_parallel(&input, frames, &mut c16, 16)?;
                assert_f32_bits_eq(
                    &out16,
                    &out1,
                    &format!("CausalTransConv1d direct-scatter out_c={out_c} frames={frames}"),
                );
                assert_f32_bits_eq(
                    &c16,
                    &c1,
                    &format!(
                        "CausalTransConv1d carry direct-scatter out_c={out_c} frames={frames}"
                    ),
                );
            }
        }

        // 3. ConvNeXtBlock: Stage 2 + Stage 3 direct-scatter (>= 256 KiB) with non-multiple-of-16
        //    channels & mid_c, plus channels < 16 (`13`) exercising `pw2_align = 4`.
        for (channels, mid_c) in [(259_usize, 517_usize), (13_usize, 5120_usize)] {
            let kernel = 7_usize;
            let block = ConvNeXtBlock::from_weights_packed_only(
                channels,
                kernel,
                values(channels * kernel),
                values(channels),
                vec![1.05_f32; channels],
                values(channels),
                values(mid_c * channels),
                values(mid_c),
                values(channels * mid_c),
                values(channels),
                values(channels),
            )?;
            let init_st = values((kernel - 1) * channels);
            for frames in [2_usize, 5, 17] {
                let input = values(frames * channels);
                let mut st1 = init_st.clone();
                let mut st16 = init_st.clone();
                let out1 = block.forward_stream_parallel(&input, frames, &mut st1, 1)?;
                let out16 = block.forward_stream_parallel(&input, frames, &mut st16, 16)?;
                assert_f32_bits_eq(
                    &out16,
                    &out1,
                    &format!(
                        "ConvNeXtBlock direct-scatter c={channels} mid_c={mid_c} frames={frames}"
                    ),
                );
                assert_eq!(st16, st1);
            }
        }

        Ok(())
    }

    #[test]
    fn zero_copy_interior_streaming_matches_step_by_step_bits() -> std::io::Result<()> {
        // 1. kernel == 1 (ctx_frames == 0): bypasses ext_scratch completely and matches step-by-step.
        for (in_c, out_c, frames, with_res) in [
            (13_usize, 13_usize, 17_usize, true),
            (96, 96, 37, false),
            (96, 96, 37, true),
        ] {
            let conv = CausalConv1d::from_oc_ic_k(
                out_c,
                in_c,
                1,
                1,
                1,
                PadMode::Constant,
                values(out_c * in_c),
                Some(values(out_c)),
            )?;
            let input = values(frames * in_c);
            let residual = with_res.then(|| values(frames * out_c));
            let mut st_bulk = Vec::new();
            let mut st_step = Vec::new();
            let mut ext_bulk = vec![123.0_f32; 8];
            let mut ext_step = Vec::new();
            let mut out_bulk = Vec::new();
            let mut out_step = Vec::new();
            let mut step_all = Vec::with_capacity(frames * out_c);

            conv.forward_stream_into_with_residual(
                &input,
                frames,
                &mut st_bulk,
                4,
                &mut ext_bulk,
                residual.as_deref(),
                &mut out_bulk,
            )?;
            assert_eq!(
                ext_bulk,
                vec![123.0_f32; 8],
                "ctx_frames==0 must not touch ext_scratch"
            );

            for f in 0..frames {
                let res_f = residual.as_deref().map(|r| &r[f * out_c..(f + 1) * out_c]);
                conv.forward_stream_into_with_residual(
                    &input[f * in_c..(f + 1) * in_c],
                    1,
                    &mut st_step,
                    1,
                    &mut ext_step,
                    res_f,
                    &mut out_step,
                )?;
                step_all.extend_from_slice(&out_step);
            }
            assert_f32_bits_eq(
                &out_bulk,
                &step_all,
                &format!("ctx_frames=0 in_c={in_c} out_c={out_c} frames={frames}"),
            );
        }

        // 2. ctx_frames > 0 with frames > ctx_frames, multi-chunk streaming, and residual slicing.
        for (in_c, out_c, kernel, dilation, with_res) in [
            (13_usize, 13_usize, 7_usize, 1_usize, true),
            (96, 96, 7, 3, true),
            (96, 96, 7, 9, false),
            (192, 133, 3, 3, true),
            (384, 133, 7, 1, true),
        ] {
            let conv = CausalConv1d::from_oc_ic_k(
                out_c,
                in_c,
                kernel,
                dilation,
                1,
                PadMode::Constant,
                values(out_c * in_c * kernel),
                Some(values(out_c)),
            )?;
            let ctx = conv.stream_context_frames();
            let chunks = [ctx + 7, 3, ctx + 15];
            let total_frames: usize = chunks.iter().sum();
            let input = values(total_frames * in_c);
            let residual = with_res.then(|| values(total_frames * out_c));
            let init_state = values(ctx * in_c);

            // Reference: single-frame streaming (every call has frames = 1 <= ctx, hitting update_stream_context).
            let mut st_ref = init_state.clone();
            let mut ext_ref = Vec::new();
            let mut out_ref_f = Vec::new();
            let mut out_ref = Vec::with_capacity(total_frames * out_c);
            for f in 0..total_frames {
                let res_f = residual.as_deref().map(|r| &r[f * out_c..(f + 1) * out_c]);
                conv.forward_stream_into_with_residual(
                    &input[f * in_c..(f + 1) * in_c],
                    1,
                    &mut st_ref,
                    1,
                    &mut ext_ref,
                    res_f,
                    &mut out_ref_f,
                )?;
                out_ref.extend_from_slice(&out_ref_f);
            }

            // Multi-chunk streaming across both threads=1 and threads=16.
            for threads in [1_usize, 16] {
                let mut st_chunked = init_state.clone();
                let mut ext_chunked = Vec::new();
                let mut out_chunk = Vec::new();
                let mut out_chunked = Vec::with_capacity(total_frames * out_c);
                let mut f_off = 0_usize;
                for &chunk_frames in &chunks {
                    let res_slice = residual
                        .as_deref()
                        .map(|r| &r[f_off * out_c..(f_off + chunk_frames) * out_c]);
                    conv.forward_stream_into_with_residual(
                        &input[f_off * in_c..(f_off + chunk_frames) * in_c],
                        chunk_frames,
                        &mut st_chunked,
                        threads,
                        &mut ext_chunked,
                        res_slice,
                        &mut out_chunk,
                    )?;
                    if chunk_frames > ctx {
                        assert_eq!(
                            ext_chunked.len(),
                            2 * ctx * in_c,
                            "boundary scratch must only materialize 2 * ctx_frames"
                        );
                    }
                    out_chunked.extend_from_slice(&out_chunk);
                    f_off += chunk_frames;
                }
                assert_f32_bits_eq(
                    &out_chunked,
                    &out_ref,
                    &format!(
                        "multi-chunk stream in_c={in_c} out_c={out_c} k={kernel} d={dilation} t={threads}"
                    ),
                );
                assert_f32_bits_eq(
                    &st_chunked,
                    &st_ref,
                    &format!(
                        "multi-chunk state in_c={in_c} out_c={out_c} k={kernel} d={dilation} t={threads}"
                    ),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fused_conv1_snake_epilogue_and_dac_res_unit_match_unfused_bits() -> std::io::Result<()> {
        for (in_c, out_c, kernel, dilation) in [
            (13_usize, 13_usize, 7_usize, 1_usize),
            (96, 96, 7, 3),
            (192, 133, 7, 1),
            (192, 192, 7, 1),
        ] {
            let conv = CausalConv1d::from_oc_ic_k(
                out_c,
                in_c,
                kernel,
                dilation,
                1,
                PadMode::Constant,
                values(out_c * in_c * kernel),
                Some(values(out_c)),
            )?;
            let alpha: Vec<f32> = (0..out_c)
                .map(|c| {
                    if c % 11 == 3 {
                        10.5
                    } else {
                        -0.2 + f32::from(u8::try_from(c % 5).unwrap_or(0)) * 0.1
                    }
                })
                .collect();
            let beta: Vec<f32> = (0..out_c)
                .map(|c| 0.05 + f32::from(u8::try_from(c % 7).unwrap_or(0)) * 0.08)
                .collect();
            let snake = SnakeBeta::from_log_params(&alpha, &beta)?;
            let ctx = conv.stream_context_frames();

            for frames in [1_usize, 5, ctx + 11] {
                let input = values(frames * in_c);
                let init_st = values(ctx * in_c);
                let residual = (in_c == out_c).then(|| values(frames * out_c));
                for threads in [1_usize, 16] {
                    let mut st_unfused = init_st.clone();
                    let mut st_fused = init_st.clone();
                    let mut ext_unfused = Vec::new();
                    let mut ext_fused = Vec::new();
                    let mut out_unfused = Vec::new();
                    let mut out_fused = Vec::new();

                    conv.forward_stream_into_with_residual(
                        &input,
                        frames,
                        &mut st_unfused,
                        threads,
                        &mut ext_unfused,
                        residual.as_deref(),
                        &mut out_unfused,
                    )?;
                    snake.apply_in_place_parallel(&mut out_unfused, frames, threads)?;

                    conv.forward_stream_into_with_activations(
                        &input,
                        frames,
                        &mut st_fused,
                        threads,
                        &mut ext_fused,
                        residual.as_deref(),
                        None,
                        Some(&snake),
                        &mut out_fused,
                    )?;

                    assert_f32_bits_eq(
                        &out_fused,
                        &out_unfused,
                        &format!(
                            "fused conv+snake in_c={in_c} out_c={out_c} frames={frames} t={threads}"
                        ),
                    );
                    assert_f32_bits_eq(
                        &st_fused,
                        &st_unfused,
                        &format!(
                            "fused conv+snake state in_c={in_c} out_c={out_c} frames={frames} t={threads}"
                        ),
                    );
                }
            }
        }

        // Full multi-chunk DacResUnit parity against manual unfused act1 -> conv1 -> act2 -> conv2 + skip.
        for (ch, kernel, dilation) in [(17_usize, 1, 1), (19, 7, 9), (96, 7, 3), (208, 7, 1)] {
            let ru = DacResUnit {
                act1: SnakeBeta::from_log_params(&vec![0.15; ch], &vec![0.05; ch])?,
                conv1: CausalConv1d::from_oc_ic_k(
                    ch,
                    ch,
                    kernel,
                    dilation,
                    1,
                    PadMode::Constant,
                    values(ch * ch * kernel),
                    Some(values(ch)),
                )?,
                act2: SnakeBeta::from_log_params(&vec![-0.12; ch], &vec![0.08; ch])?,
                conv2: CausalConv1d::from_oc_ic_k(
                    ch,
                    ch,
                    1,
                    1,
                    1,
                    PadMode::Constant,
                    values(ch * ch),
                    Some(values(ch)),
                )?,
            };
            let ctx = ru.conv1.stream_context_frames();
            let chunks = [ctx + 9, 1, ctx.max(1), ctx + 17];
            let total_frames: usize = chunks.iter().sum();
            let mut input = values(total_frames * ch);
            input[0] = -0.0_f32;
            let init_st = values(ctx * ch);

            let mut st_ref = init_st.clone();
            let mut ext_ref = Vec::new();
            let mut expected = Vec::with_capacity(chunks.len());
            let mut off = 0_usize;
            for &cf in &chunks {
                let x_chunk = &input[off * ch..(off + cf) * ch];
                let mut h1 = Vec::new();
                ru.act1.apply_from_into(x_chunk, &mut h1, cf, 1)?;
                let mut h2 = Vec::new();
                ru.conv1
                    .forward_stream_into(&h1, cf, &mut st_ref, 1, &mut ext_ref, &mut h2)?;
                ru.act2.apply_in_place_parallel(&mut h2, cf, 1)?;
                let mut dummy_st = [];
                let mut h3 = Vec::new();
                ru.conv2.forward_stream_into_with_residual(
                    &h2,
                    cf,
                    &mut dummy_st,
                    1,
                    &mut ext_ref,
                    Some(x_chunk),
                    &mut h3,
                )?;
                expected.push((h3, st_ref.clone()));
                off += cf;
            }

            for threads in [1_usize, 16] {
                let mut st_ru = init_st.clone();
                let mut ext_ru = Vec::new();
                let mut res_buf = vec![f32::NAN; ctx * ch];
                let mut block_buf = Vec::new();
                let mut off_ru = 0_usize;
                for (&cf, (out_ref, state_ref)) in chunks.iter().zip(&expected) {
                    let mut output = input[off_ru * ch..(off_ru + cf) * ch].to_vec();
                    ru.forward_stream_into(
                        &mut output,
                        cf,
                        &mut st_ru,
                        threads,
                        &mut ext_ru,
                        &mut res_buf,
                        &mut block_buf,
                        None,
                        false,
                        None,
                    )?;
                    assert_f32_bits_eq(&output, out_ref, "DAC residual output");
                    assert_f32_bits_eq(&st_ru, state_ref, "DAC activated history");
                    off_ru += cf;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn dac_block_dual_store_next_pre_snake_matches_unfused_bits() -> std::io::Result<()> {
        let values = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| f32::from(i8::try_from((i * 19 + 5) % 41).unwrap_or(0) - 20) * 0.03125)
                .collect()
        };
        let make_snake = |c: usize, seed: usize| -> std::io::Result<SnakeBeta> {
            let alpha: Vec<f32> = (0..c)
                .map(|i| -0.15 + f32::from(u8::try_from((i + seed) % 7).unwrap_or(0)) * 0.08)
                .collect();
            let beta: Vec<f32> = (0..c)
                .map(|i| 0.05 + f32::from(u8::try_from((i + seed) % 5).unwrap_or(0)) * 0.06)
                .collect();
            SnakeBeta::from_log_params(&alpha, &beta)
        };
        let make_ru = |ch: usize, dilation: usize, seed: usize| -> std::io::Result<DacResUnit> {
            Ok(DacResUnit {
                act1: make_snake(ch, seed)?,
                conv1: CausalConv1d::from_oc_ic_k(
                    ch,
                    ch,
                    7,
                    dilation,
                    1,
                    PadMode::Constant,
                    values(ch * ch * 7),
                    Some(values(ch)),
                )?,
                act2: make_snake(ch, seed + 3)?,
                conv2: CausalConv1d::from_oc_ic_k(
                    ch,
                    ch,
                    1,
                    1,
                    1,
                    PadMode::Constant,
                    values(ch * ch),
                    Some(values(ch)),
                )?,
            })
        };

        for (in_c, out_c, stride) in [(32_usize, 16, 2), (24, 19, 2), (192, 96, 4)] {
            let kernel = stride * 2;
            let blk = DacBlock {
                snake1: make_snake(in_c, 1)?,
                trans_conv: CausalTransConv1d::from_ic_oc_k(
                    in_c,
                    out_c,
                    kernel,
                    stride,
                    &values(in_c * out_c * kernel),
                    Some(values(out_c)),
                )?,
                res_units: [
                    make_ru(out_c, 1, 10)?,
                    make_ru(out_c, 3, 20)?,
                    make_ru(out_c, 9, 30)?,
                ],
            };
            for frames in [1_usize, 3, 17] {
                let input = values(frames * in_c);
                let init_carry = values(blk.trans_conv.carry_frames() * out_c);
                let init_ru_states: [Vec<f32>; 3] = std::array::from_fn(|i| {
                    values(blk.res_units[i].conv1.stream_context_frames() * out_c)
                });

                // Unfused reference: snake1 -> trans_conv -> each DacResUnit independently.
                let mut ref_carry = init_carry.clone();
                let mut ref_ru = init_ru_states.clone();
                let mut act = Vec::new();
                blk.snake1.apply_from_into(&input, &mut act, frames, 1)?;
                let mut ref_out =
                    blk.trans_conv
                        .forward_stream_parallel(&act, frames, &mut ref_carry, 1)?;
                let ref_frames = frames * stride;
                for (ru, st) in blk.res_units.iter().zip(ref_ru.iter_mut()) {
                    ref_out = ru.forward_stream_parallel(&ref_out, ref_frames, st, 1)?;
                }

                for threads in [1_usize, 16] {
                    let mut got_carry = init_carry.clone();
                    let mut got_ru = init_ru_states.clone();
                    let (got_out, got_frames) = blk.forward_stream_parallel(
                        &input,
                        frames,
                        &mut got_carry,
                        &mut got_ru,
                        threads,
                    )?;
                    assert_eq!(got_frames, ref_frames);
                    assert_f32_bits_eq(
                        &got_out,
                        &ref_out,
                        &format!(
                            "DacBlock dual_store out in_c={in_c} out_c={out_c} frames={frames} t={threads}"
                        ),
                    );
                    assert_f32_bits_eq(
                        &got_carry,
                        &ref_carry,
                        &format!(
                            "DacBlock carry in_c={in_c} out_c={out_c} frames={frames} t={threads}"
                        ),
                    );
                    for i in 0..3 {
                        assert_f32_bits_eq(
                            &got_ru[i],
                            &ref_ru[i],
                            &format!(
                                "DacBlock ru_state[{i}] in_c={in_c} out_c={out_c} frames={frames} t={threads}"
                            ),
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn tanh_f32x4_fast_path_matches_scalar_bits_across_edge_lanes() {
        use fearless_simd::{Level, dispatch, f32x4, prelude::*};
        let level = Level::new();
        let quads: [[f32; 4]; 11] = [
            [-0.0_f32, 0.0, 0.5, -1.249_999_9],             // all Padé
            [-1.25_f32, 1.25, 9.5, -100.0],                 // all exp
            [f32::INFINITY, f32::NEG_INFINITY, 10.0, -9.5], // all exp + inf
            [0.25, -1.249_9, 1.25, -2.0],                   // straddling 2/2
            [-0.0_f32, 1.25, 3.0, -9.6],                    // straddling 1/3
            [1.249_999_9, -1.249_999_9, 0.0, 1.25],         // straddling 3/1
            [1.0e-38, -1.0e-38, 1.0e-20, -1.0e-20],         // subnormals / tiny Padé
            [f32::NAN, f32::NAN, f32::NAN, f32::NAN],       // all NaN
            [0.5, f32::NAN, -0.5, 0.0],                     // Padé + NaN
            [2.0, f32::NAN, -3.0, 9.5],                     // exp + NaN
            [0.5, 2.0, f32::NAN, -0.5],                     // mixed Padé + exp + NaN
        ];
        for quad in quads {
            let got_simd: [f32; 4] = dispatch!(level, simd => {
                super::tanh_f32x4(simd, f32x4::from_slice(simd, &quad)).into()
            });
            for (lane, &z) in quad.iter().enumerate() {
                let got_sc = super::tanh_scalar(z);
                if z.is_nan() {
                    assert!(
                        got_simd[lane].is_nan() && got_sc.is_nan(),
                        "NaN mismatch at quad={quad:?} lane={lane}: simd={} sc={}",
                        got_simd[lane],
                        got_sc
                    );
                } else {
                    assert_eq!(
                        got_simd[lane].to_bits(),
                        got_sc.to_bits(),
                        "tanh fast-path 0-ULP mismatch at quad={quad:?} lane={lane} z={z}"
                    );
                }
            }
        }
    }

    #[test]
    fn unpacked_conv1d_simd_matches_f64_and_parallel_streaming_bits() -> std::io::Result<()> {
        for (in_c, out_c, kernel, dilation) in [
            (1_usize, 1_usize, 7_usize, 1_usize),
            (5, 3, 3, 2),
            (16, 1, 7, 1),
            (48, 1, 7, 1),
            (53, 3, 5, 1),
            (96, 1, 7, 1),
        ] {
            let weight = values(out_c * in_c * kernel);
            let bias = values(out_c);
            let conv = CausalConv1d::from_oc_ic_k(
                out_c,
                in_c,
                kernel,
                dilation,
                1,
                PadMode::Constant,
                weight.clone(),
                Some(bias.clone()),
            )?;
            let ctx = conv.stream_context_frames();
            let frames = 11_usize;
            let input = values(frames * in_c);
            let (offline, out_frames) = conv.forward(&input, frames)?;
            assert_eq!(out_frames, frames);

            let mut state_s = vec![0.0_f32; ctx * in_c];
            let streamed = conv.forward_stream(&input, frames, &mut state_s)?;
            assert_f32_bits_eq(
                &streamed,
                &offline,
                &format!("unpacked conv1d stream in_c={in_c} out_c={out_c}"),
            );

            let mut state_p = vec![0.0_f32; ctx * in_c];
            let parallel = conv.forward_stream_parallel(&input, frames, &mut state_p, 4)?;
            assert_f32_bits_eq(
                &parallel,
                &offline,
                &format!("unpacked conv1d parallel in_c={in_c} out_c={out_c}"),
            );
            assert_eq!(state_p, state_s);

            for t in 0..frames {
                for oc in 0..out_c {
                    let mut ref_acc = f64::from(bias[oc]);
                    for k in 0..kernel {
                        let src_t = t + k * dilation;
                        if src_t >= ctx {
                            let in_t = src_t - ctx;
                            for ic in 0..in_c {
                                ref_acc += f64::from(weight[(oc * in_c + ic) * kernel + k])
                                    * f64::from(input[in_t * in_c + ic]);
                            }
                        }
                    }
                    let got = f64::from(offline[t * out_c + oc]);
                    let tol = 1.0e-5 * ref_acc.abs().max(1.0);
                    assert!(
                        (got - ref_acc).abs() <= tol,
                        "unpacked conv1d f64 mismatch in_c={in_c} out_c={out_c} t={t} oc={oc}: got={got} ref={ref_acc}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn validate_finite_and_clamp_pcm_simd_matches_scalar_bits_and_rejects_nonfinite() {
        let level = fearless_simd::Level::new();
        for len in 0_usize..=35 {
            let src: Vec<f32> = (0..len)
                .map(|i| match i % 7 {
                    0 => -0.0_f32,
                    1 => 0.0_f32,
                    2 => -1.5_f32,
                    3 => 1.75_f32,
                    4 => -1.0_f32,
                    5 => 1.0_f32,
                    _ => -0.25_f32,
                })
                .collect();
            let mut got = src.clone();
            assert!(fearless_simd::dispatch!(
                level,
                simd => super::validate_finite_and_clamp_pcm_simd(simd, &mut got)
            ));
            let expected: Vec<f32> = src.iter().map(|s| s.clamp(-1.0_f32, 1.0_f32)).collect();
            assert_f32_bits_eq(&got, &expected, &format!("clamp len={len}"));

            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                for bad_idx in 0..len {
                    let mut bad_buf = src.clone();
                    bad_buf[bad_idx] = bad;
                    assert!(!fearless_simd::dispatch!(
                        level,
                        simd => super::validate_finite_and_clamp_pcm_simd(simd, &mut bad_buf)
                    ));
                }
            }
        }
    }
}
