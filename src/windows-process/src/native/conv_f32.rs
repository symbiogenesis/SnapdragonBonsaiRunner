//! Audited ARM64 NEON `vfmaq_laneq_f32` `16oc x 4f` (`1..=4f`), `8oc x 8f`, and L1-tiled
//! multi-frame `f32` outer-product convolution/GEMM micro-kernels with exact sequential-FMA
//! portable fallbacks.

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    float32x4_t, vaddq_f32, vdupq_n_f32, vfmaq_laneq_f32, vfmaq_n_f32, vld1q_f32, vst1q_f32,
};

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_f32x4(values: &[f32; 4]) -> float32x4_t {
    // SAFETY: `values` is a valid 4-element `f32` array reference and `vld1q_f32` requires no alignment.
    unsafe { vld1q_f32(values.as_ptr()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn store_f32x4(vec: float32x4_t, out: &mut [f32; 4]) {
    // SAFETY: `out` is a valid mutable 4-element `f32` array reference and `vst1q_f32` requires no alignment.
    unsafe { vst1q_f32(out.as_mut_ptr(), vec) };
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn zero_f32x4() -> float32x4_t {
    // SAFETY: `vdupq_n_f32` is a pure register broadcast on baseline ARM64 NEON.
    unsafe { vdupq_n_f32(0.0_f32) }
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::inline_always,
    reason = "Const lane index must inline into the outer-product FMA loop so vfmaq_laneq_f32 compiles to a single instruction."
)]
#[inline(always)]
fn fma_lane_f32<const LANE: i32>(acc: float32x4_t, w: float32x4_t, x: float32x4_t) -> float32x4_t {
    // SAFETY: `vfmaq_laneq_f32` is a pure baseline ARM64 NEON register instruction with compile-time lane `0..=3`.
    unsafe { vfmaq_laneq_f32::<LANE>(acc, w, x) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn fma_n_f32(acc: float32x4_t, w: float32x4_t, x: f32) -> float32x4_t {
    // SAFETY: `vfmaq_n_f32` is a pure baseline ARM64 NEON register instruction.
    unsafe { vfmaq_n_f32(acc, w, x) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn add_f32x4(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    // SAFETY: `vaddq_f32` is a pure baseline ARM64 NEON register instruction.
    unsafe { vaddq_f32(a, b) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn prefetch_l1(ptr: *const u8) {
    // SAFETY: `prfm pldl1keep` is a non-faulting read prefetch hint on an address within a live slice.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{ptr}]",
            ptr = in(reg) ptr,
            options(nostack, preserves_flags),
        );
    }
}

#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) fn gemm_f32_fma_16oc_portable<const F: usize>(
    w_ic_16: &[f32],
    x_rows: [&[f32]; F],
    in_c: usize,
    acc: &mut [[f32; 16]; F],
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    if in_c == 0 || w_ic_16.len() < expected_w || x_rows.iter().any(|x| x.len() < in_c) {
        return;
    }
    let (w_steps, _) = w_ic_16[..expected_w].as_chunks::<16>();
    for (ic, w_16) in w_steps.iter().enumerate() {
        for f in 0..F {
            let x_val = x_rows[f][ic];
            for (oc, &w_val) in w_16.iter().enumerate() {
                acc[f][oc] = x_val.mul_add(w_val, acc[f][oc]);
            }
        }
    }
}

/// Accumulates `acc[f][oc] += sum_{ic=0..in_c} x_rows[f][ic] * w_ic_16[ic * 16 + oc]`
/// for `F` frames (`1..=4`) and 16 contiguous output channels in sequential `ic` FMA order.
///
/// No-ops if `in_c == 0` or any slice is shorter than required.
#[cfg(target_arch = "aarch64")]
pub fn gemm_f32_fma_16oc<const F: usize>(
    w_ic_16: &[f32],
    x_rows: [&[f32]; F],
    in_c: usize,
    acc: &mut [[f32; 16]; F],
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    if in_c == 0 || w_ic_16.len() < expected_w || x_rows.iter().any(|x| x.len() < in_c) {
        return;
    }

    let mut a: [[float32x4_t; 4]; F] = core::array::from_fn(|f| {
        let (quads, _) = acc[f].as_chunks::<4>();
        [
            load_f32x4(&quads[0]),
            load_f32x4(&quads[1]),
            load_f32x4(&quads[2]),
            load_f32x4(&quads[3]),
        ]
    });

    let w_used = &w_ic_16[..expected_w];
    let (w_quad_ics, w_tail_ics) = w_used.as_chunks::<64>();
    let quad_len = w_quad_ics.len();
    let x_quad_ics: [&[[f32; 4]]; F] =
        core::array::from_fn(|f| x_rows[f][..in_c].as_chunks::<4>().0);

    for (idx, w_64) in w_quad_ics.iter().enumerate() {
        if idx + 2 < quad_len {
            let next_w = &w_quad_ics[idx + 2];
            prefetch_l1(next_w[0..].as_ptr().cast::<u8>());
            prefetch_l1(next_w[16..].as_ptr().cast::<u8>());
            prefetch_l1(next_w[32..].as_ptr().cast::<u8>());
            prefetch_l1(next_w[48..].as_ptr().cast::<u8>());
        }
        let xv: [float32x4_t; F] = core::array::from_fn(|f| load_f32x4(&x_quad_ics[f][idx]));
        let (w_steps, _) = w_64.as_chunks::<16>();

        {
            let (wq, _) = w_steps[0].as_chunks::<4>();
            let w0 = load_f32x4(&wq[0]);
            let w1 = load_f32x4(&wq[1]);
            let w2 = load_f32x4(&wq[2]);
            let w3 = load_f32x4(&wq[3]);
            for f in 0..F {
                a[f][0] = fma_lane_f32::<0>(a[f][0], w0, xv[f]);
                a[f][1] = fma_lane_f32::<0>(a[f][1], w1, xv[f]);
                a[f][2] = fma_lane_f32::<0>(a[f][2], w2, xv[f]);
                a[f][3] = fma_lane_f32::<0>(a[f][3], w3, xv[f]);
            }
        }
        {
            let (wq, _) = w_steps[1].as_chunks::<4>();
            let w0 = load_f32x4(&wq[0]);
            let w1 = load_f32x4(&wq[1]);
            let w2 = load_f32x4(&wq[2]);
            let w3 = load_f32x4(&wq[3]);
            for f in 0..F {
                a[f][0] = fma_lane_f32::<1>(a[f][0], w0, xv[f]);
                a[f][1] = fma_lane_f32::<1>(a[f][1], w1, xv[f]);
                a[f][2] = fma_lane_f32::<1>(a[f][2], w2, xv[f]);
                a[f][3] = fma_lane_f32::<1>(a[f][3], w3, xv[f]);
            }
        }
        {
            let (wq, _) = w_steps[2].as_chunks::<4>();
            let w0 = load_f32x4(&wq[0]);
            let w1 = load_f32x4(&wq[1]);
            let w2 = load_f32x4(&wq[2]);
            let w3 = load_f32x4(&wq[3]);
            for f in 0..F {
                a[f][0] = fma_lane_f32::<2>(a[f][0], w0, xv[f]);
                a[f][1] = fma_lane_f32::<2>(a[f][1], w1, xv[f]);
                a[f][2] = fma_lane_f32::<2>(a[f][2], w2, xv[f]);
                a[f][3] = fma_lane_f32::<2>(a[f][3], w3, xv[f]);
            }
        }
        {
            let (wq, _) = w_steps[3].as_chunks::<4>();
            let w0 = load_f32x4(&wq[0]);
            let w1 = load_f32x4(&wq[1]);
            let w2 = load_f32x4(&wq[2]);
            let w3 = load_f32x4(&wq[3]);
            for f in 0..F {
                a[f][0] = fma_lane_f32::<3>(a[f][0], w0, xv[f]);
                a[f][1] = fma_lane_f32::<3>(a[f][1], w1, xv[f]);
                a[f][2] = fma_lane_f32::<3>(a[f][2], w2, xv[f]);
                a[f][3] = fma_lane_f32::<3>(a[f][3], w3, xv[f]);
            }
        }
    }

    let tail_base = quad_len * 4;
    let (w_tail_steps, _) = w_tail_ics.as_chunks::<16>();
    for (t_idx, w_16) in w_tail_steps.iter().enumerate() {
        let (wq, _) = w_16.as_chunks::<4>();
        let w0 = load_f32x4(&wq[0]);
        let w1 = load_f32x4(&wq[1]);
        let w2 = load_f32x4(&wq[2]);
        let w3 = load_f32x4(&wq[3]);
        for f in 0..F {
            let x_val = x_rows[f][tail_base + t_idx];
            a[f][0] = fma_n_f32(a[f][0], w0, x_val);
            a[f][1] = fma_n_f32(a[f][1], w1, x_val);
            a[f][2] = fma_n_f32(a[f][2], w2, x_val);
            a[f][3] = fma_n_f32(a[f][3], w3, x_val);
        }
    }

    let _keep_zero = zero_f32x4();
    for f in 0..F {
        let (quads, _) = acc[f].as_chunks_mut::<4>();
        store_f32x4(a[f][0], &mut quads[0]);
        store_f32x4(a[f][1], &mut quads[1]);
        store_f32x4(a[f][2], &mut quads[2]);
        store_f32x4(a[f][3], &mut quads[3]);
    }
}

/// Accumulates `acc[f][oc] += sum_{ic=0..in_c} x_rows[f][ic] * w_ic_16[ic * 16 + oc]`
/// for `F` frames (`1..=4`) and 16 contiguous output channels in sequential `ic` FMA order.
///
/// No-ops if `in_c == 0` or any slice is shorter than required.
#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_f32_fma_16oc<const F: usize>(
    w_ic_16: &[f32],
    x_rows: [&[f32]; F],
    in_c: usize,
    acc: &mut [[f32; 16]; F],
) {
    gemm_f32_fma_16oc_portable(w_ic_16, x_rows, in_c, acc);
}

#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) fn gemm_f32_fma_8oc_8f_portable(
    w_ic_8: &[f32],
    x_rows: [&[f32]; 8],
    in_c: usize,
    acc: &mut [[f32; 8]; 8],
) {
    let Some(expected_w) = in_c.checked_mul(8) else {
        return;
    };
    if in_c == 0 || w_ic_8.len() < expected_w || x_rows.iter().any(|x| x.len() < in_c) {
        return;
    }
    let (w_steps, _) = w_ic_8[..expected_w].as_chunks::<8>();
    for (ic, w_8) in w_steps.iter().enumerate() {
        for f in 0..8 {
            let x_val = x_rows[f][ic];
            for (oc, &w_val) in w_8.iter().enumerate() {
                acc[f][oc] = x_val.mul_add(w_val, acc[f][oc]);
            }
        }
    }
}

#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) fn gemm_f32_fma_16oc_frames_portable(
    w_ic_16: &[f32],
    x_rows: &[&[f32]],
    in_c: usize,
    acc_tile: &mut [[f32; 16]],
) {
    let frames = x_rows.len();
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    if frames == 0
        || acc_tile.len() < frames
        || in_c == 0
        || w_ic_16.len() < expected_w
        || x_rows.iter().any(|x| x.len() < in_c)
    {
        return;
    }
    let (w_steps, _) = w_ic_16[..expected_w].as_chunks::<16>();
    for (ic, w_16) in w_steps.iter().enumerate() {
        for (x_row, acc_row) in x_rows.iter().zip(acc_tile[..frames].iter_mut()) {
            let x_val = x_row[ic];
            for (oc, &w_val) in w_16.iter().enumerate() {
                acc_row[oc] = x_val.mul_add(w_val, acc_row[oc]);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::inline_always,
    reason = "Const lane index must inline into the outer-product FMA loop so vfmaq_laneq_f32 compiles to a single instruction."
)]
#[inline(always)]
fn step_8oc_8f_lane<const LANE: i32>(
    a: &mut [[float32x4_t; 2]; 8],
    w0: float32x4_t,
    w1: float32x4_t,
    xv: &[float32x4_t; 8],
) {
    for f in 0..8 {
        a[f][0] = fma_lane_f32::<LANE>(a[f][0], w0, xv[f]);
        a[f][1] = fma_lane_f32::<LANE>(a[f][1], w1, xv[f]);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn gemm_f32_fma_8oc_8f_strided<
    const W_STRIDE: usize,
    const W_QUAD: usize,
    const W_Q_OFF: usize,
    const ACC_STRIDE: usize,
    const ACC_Q_OFF: usize,
>(
    w_ic: &[f32],
    x_rows: [&[f32]; 8],
    in_c: usize,
    acc: &mut [[f32; ACC_STRIDE]; 8],
) {
    const {
        assert!(W_STRIDE == 8 || W_STRIDE == 16);
        assert!(W_QUAD == W_STRIDE * 4);
        assert!(W_Q_OFF + 2 <= W_STRIDE / 4);
        assert!(ACC_Q_OFF + 2 <= ACC_STRIDE / 4);
    }
    let Some(expected_w) = in_c.checked_mul(W_STRIDE) else {
        return;
    };
    if in_c == 0 || w_ic.len() < expected_w || x_rows.iter().any(|x| x.len() < in_c) {
        return;
    }

    let mut a: [[float32x4_t; 2]; 8] = core::array::from_fn(|f| {
        let (quads, _) = acc[f].as_chunks::<4>();
        [
            load_f32x4(&quads[ACC_Q_OFF]),
            load_f32x4(&quads[ACC_Q_OFF + 1]),
        ]
    });

    let w_used = &w_ic[..expected_w];
    let (w_quad_ics, w_tail_ics) = w_used.as_chunks::<W_QUAD>();
    let quad_len = w_quad_ics.len();
    let x_quad_ics: [&[[f32; 4]]; 8] =
        core::array::from_fn(|f| x_rows[f][..in_c].as_chunks::<4>().0);

    for (idx, w_quad) in w_quad_ics.iter().enumerate() {
        if W_Q_OFF == 0 && idx + 2 < quad_len {
            let next_w = &w_quad_ics[idx + 2];
            prefetch_l1(next_w[0..].as_ptr().cast::<u8>());
            prefetch_l1(next_w[16..].as_ptr().cast::<u8>());
            if W_STRIDE == 16 {
                prefetch_l1(next_w[32..].as_ptr().cast::<u8>());
                prefetch_l1(next_w[48..].as_ptr().cast::<u8>());
            }
        }
        let xv: [float32x4_t; 8] = core::array::from_fn(|f| load_f32x4(&x_quad_ics[f][idx]));
        let (w_steps, _) = w_quad.as_chunks::<W_STRIDE>();

        {
            let (wq, _) = w_steps[0].as_chunks::<4>();
            step_8oc_8f_lane::<0>(
                &mut a,
                load_f32x4(&wq[W_Q_OFF]),
                load_f32x4(&wq[W_Q_OFF + 1]),
                &xv,
            );
        }
        {
            let (wq, _) = w_steps[1].as_chunks::<4>();
            step_8oc_8f_lane::<1>(
                &mut a,
                load_f32x4(&wq[W_Q_OFF]),
                load_f32x4(&wq[W_Q_OFF + 1]),
                &xv,
            );
        }
        {
            let (wq, _) = w_steps[2].as_chunks::<4>();
            step_8oc_8f_lane::<2>(
                &mut a,
                load_f32x4(&wq[W_Q_OFF]),
                load_f32x4(&wq[W_Q_OFF + 1]),
                &xv,
            );
        }
        {
            let (wq, _) = w_steps[3].as_chunks::<4>();
            step_8oc_8f_lane::<3>(
                &mut a,
                load_f32x4(&wq[W_Q_OFF]),
                load_f32x4(&wq[W_Q_OFF + 1]),
                &xv,
            );
        }
    }

    let tail_base = quad_len * 4;
    let (w_tail_steps, _) = w_tail_ics.as_chunks::<W_STRIDE>();
    for (t_idx, w_step) in w_tail_steps.iter().enumerate() {
        let (wq, _) = w_step.as_chunks::<4>();
        let w0 = load_f32x4(&wq[W_Q_OFF]);
        let w1 = load_f32x4(&wq[W_Q_OFF + 1]);
        for f in 0..8 {
            let x_val = x_rows[f][tail_base + t_idx];
            a[f][0] = fma_n_f32(a[f][0], w0, x_val);
            a[f][1] = fma_n_f32(a[f][1], w1, x_val);
        }
    }

    for f in 0..8 {
        let (quads, _) = acc[f].as_chunks_mut::<4>();
        store_f32x4(a[f][0], &mut quads[ACC_Q_OFF]);
        store_f32x4(a[f][1], &mut quads[ACC_Q_OFF + 1]);
    }
}

/// Accumulates an 8-frame by 8-output-channel outer-product tile in sequential `ic` FMA order.
///
/// No-ops if `in_c == 0` or any slice is shorter than required.
#[cfg(target_arch = "aarch64")]
pub fn gemm_f32_fma_8oc_8f(
    w_ic_8: &[f32],
    x_rows: [&[f32]; 8],
    in_c: usize,
    acc: &mut [[f32; 8]; 8],
) {
    gemm_f32_fma_8oc_8f_strided::<8, 32, 0, 8, 0>(w_ic_8, x_rows, in_c, acc);
}

/// Accumulates an 8-frame by 8-output-channel outer-product tile in sequential `ic` FMA order.
///
/// No-ops if `in_c == 0` or any slice is shorter than required.
#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_f32_fma_8oc_8f(
    w_ic_8: &[f32],
    x_rows: [&[f32]; 8],
    in_c: usize,
    acc: &mut [[f32; 8]; 8],
) {
    gemm_f32_fma_8oc_8f_portable(w_ic_8, x_rows, in_c, acc);
}

/// Streams a packed `[in_c, 16]` weight tile across an arbitrary-length tile of frames
/// (`acc_tile[..x_rows.len()]`) using L1D-resident K-blocking and `8oc x 8f` / `16oc x 1..=4f`
/// micro-kernels in exact sequential `ic` FMA order.
///
/// No-ops if `in_c == 0`, `x_rows` is empty, or any slice is shorter than required.
#[cfg(target_arch = "aarch64")]
pub fn gemm_f32_fma_16oc_frames(
    w_ic_16: &[f32],
    x_rows: &[&[f32]],
    in_c: usize,
    acc_tile: &mut [[f32; 16]],
) {
    const IC_TILE: usize = 128;
    let frames = x_rows.len();
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    if frames == 0
        || acc_tile.len() < frames
        || in_c == 0
        || w_ic_16.len() < expected_w
        || x_rows.iter().any(|x| x.len() < in_c)
    {
        return;
    }

    let w_used = &w_ic_16[..expected_w];
    let acc_used = &mut acc_tile[..frames];

    for ic_base in (0..in_c).step_by(IC_TILE) {
        let ic_end = (ic_base + IC_TILE).min(in_c);
        let ic_len = ic_end - ic_base;
        let w_sub = &w_used[ic_base * 16..ic_end * 16];

        let (acc_chunks8, acc_rem8) = acc_used.as_chunks_mut::<8>();
        for (chunk_idx, acc8) in acc_chunks8.iter_mut().enumerate() {
            let f = chunk_idx * 8;
            let xr: [&[f32]; 8] = core::array::from_fn(|df| &x_rows[f + df][ic_base..ic_end]);
            gemm_f32_fma_8oc_8f_strided::<16, 64, 0, 16, 0>(w_sub, xr, ic_len, acc8);
            gemm_f32_fma_8oc_8f_strided::<16, 64, 2, 16, 2>(w_sub, xr, ic_len, acc8);
        }

        let f_rem8 = acc_chunks8.len() * 8;
        let (acc_chunks4, acc_rem4) = acc_rem8.as_chunks_mut::<4>();
        if let Some(acc4) = acc_chunks4.first_mut() {
            let xr: [&[f32]; 4] = core::array::from_fn(|df| &x_rows[f_rem8 + df][ic_base..ic_end]);
            gemm_f32_fma_16oc::<4>(w_sub, xr, ic_len, acc4);
        }

        let f_rem4 = f_rem8 + acc_chunks4.len() * 4;
        match acc_rem4.len() {
            3 => {
                if let Some(acc3) = acc_rem4.first_chunk_mut::<3>() {
                    let xr: [&[f32]; 3] =
                        core::array::from_fn(|df| &x_rows[f_rem4 + df][ic_base..ic_end]);
                    gemm_f32_fma_16oc::<3>(w_sub, xr, ic_len, acc3);
                }
            }
            2 => {
                if let Some(acc2) = acc_rem4.first_chunk_mut::<2>() {
                    let xr: [&[f32]; 2] =
                        core::array::from_fn(|df| &x_rows[f_rem4 + df][ic_base..ic_end]);
                    gemm_f32_fma_16oc::<2>(w_sub, xr, ic_len, acc2);
                }
            }
            1 => {
                if let Some(acc1) = acc_rem4.first_chunk_mut::<1>() {
                    let xr = [&x_rows[f_rem4][ic_base..ic_end]];
                    gemm_f32_fma_16oc::<1>(w_sub, xr, ic_len, acc1);
                }
            }
            _ => {}
        }
    }
}

/// Streams a packed `[in_c, 16]` weight tile across an arbitrary-length tile of frames
/// (`acc_tile[..x_rows.len()]`) using L1D-resident K-blocking and `8oc x 8f` / `16oc x 1..=4f`
/// micro-kernels in exact sequential `ic` FMA order.
///
/// No-ops if `in_c == 0`, `x_rows` is empty, or any slice is shorter than required.
#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_f32_fma_16oc_frames(
    w_ic_16: &[f32],
    x_rows: &[&[f32]],
    in_c: usize,
    acc_tile: &mut [[f32; 16]],
) {
    gemm_f32_fma_16oc_frames_portable(w_ic_16, x_rows, in_c, acc_tile);
}

#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) fn gemm_f32_fma_16oc_strided_portable(
    w_ic_16: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    frames: usize,
    acc_tile: &mut [[f32; 16]],
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    let Some(last_off) = frames
        .checked_sub(1)
        .and_then(|last| last.checked_mul(x_frame_stride))
    else {
        return;
    };
    let Some(needed_x) = last_off.checked_add(in_c) else {
        return;
    };
    if in_c == 0 || acc_tile.len() < frames || w_ic_16.len() < expected_w || x_base.len() < needed_x
    {
        return;
    }
    let (w_steps, _) = w_ic_16[..expected_w].as_chunks::<16>();
    for (f, acc_row) in acc_tile[..frames].iter_mut().enumerate() {
        let x_off = f * x_frame_stride;
        let x_row = &x_base[x_off..x_off + in_c];
        for (ic, w_16) in w_steps.iter().enumerate() {
            let x_val = x_row[ic];
            for (oc, &w_val) in w_16.iter().enumerate() {
                acc_row[oc] = x_val.mul_add(w_val, acc_row[oc]);
            }
        }
    }
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[expect(
    clippy::too_many_arguments,
    reason = "Strided 1D convolution micro-kernel mirrors public safe entry point signature."
)]
pub(crate) fn conv1d_f32_fma_16oc_strided_portable(
    w_blk: &[f32],
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_tile: &mut [[f32; 16]],
) {
    let Some(k_in_c) = kernel.checked_mul(in_c) else {
        return;
    };
    let Some(expected_w) = k_in_c.checked_mul(16) else {
        return;
    };
    let Some(max_f) = frames.checked_sub(1).and_then(|f| f.checked_mul(stride)) else {
        return;
    };
    let Some(max_k) = kernel.checked_sub(1).and_then(|k| k.checked_mul(dilation)) else {
        return;
    };
    let Some(needed_ext) = max_f
        .checked_add(max_k)
        .and_then(|p| p.checked_add(1))
        .and_then(|p| p.checked_mul(in_c))
    else {
        return;
    };
    if in_c == 0 || acc_tile.len() < frames || w_blk.len() < expected_w || ext.len() < needed_ext {
        return;
    }
    let w_step_stride = in_c * 16;
    for (f, acc_row) in acc_tile[..frames].iter_mut().enumerate() {
        let f_off = f * stride;
        for k in 0..kernel {
            let w_k = &w_blk[k * w_step_stride..(k + 1) * w_step_stride];
            let x_off = (f_off + k * dilation) * in_c;
            let x_row = &ext[x_off..x_off + in_c];
            let (w_steps, _) = w_k.as_chunks::<16>();
            for (ic, w_16) in w_steps.iter().enumerate() {
                let x_val = x_row[ic];
                for (oc, &w_val) in w_16.iter().enumerate() {
                    acc_row[oc] = x_val.mul_add(w_val, acc_row[oc]);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::inline_always,
    reason = "Const lane index and frame count must inline so 16oc x F accumulators stay in NEON registers."
)]
#[inline(always)]
fn step_16oc_lane<const F: usize, const LANE: i32>(
    a: &mut [[float32x4_t; 4]; F],
    w_step: &[f32; 16],
    xv: &[float32x4_t; F],
) {
    let (wq, _) = w_step.as_chunks::<4>();
    let w0 = load_f32x4(&wq[0]);
    let w1 = load_f32x4(&wq[1]);
    let w2 = load_f32x4(&wq[2]);
    let w3 = load_f32x4(&wq[3]);
    for f in 0..F {
        a[f][0] = fma_lane_f32::<LANE>(a[f][0], w0, xv[f]);
        a[f][1] = fma_lane_f32::<LANE>(a[f][1], w1, xv[f]);
        a[f][2] = fma_lane_f32::<LANE>(a[f][2], w2, xv[f]);
        a[f][3] = fma_lane_f32::<LANE>(a[f][3], w3, xv[f]);
    }
}

#[cfg(target_arch = "aarch64")]
const STRIDED_PANEL_STRIDE: usize = STRIDED_IC_TILE + 16;
#[cfg(target_arch = "aarch64")]
const MAX_PANEL_ELEMS: usize = 8192;
#[cfg(target_arch = "aarch64")]
const MULTI_TAP_L1_K_IN_C: usize = 7 * 192;
#[cfg(target_arch = "aarch64")]
const UNINIT_F32: core::mem::MaybeUninit<f32> = core::mem::MaybeUninit::uninit();

pub(crate) const STRIDED_IC_TILE: usize = 256;
pub(crate) const STRIDED_F_PANEL: usize = 20;

/// Returns the row stride (in `f32` elements) for an IC-tiled micro-panel of `ic_len` channels,
/// including 16-float padding when `ic_len` is a multiple of 128 to avoid 4 KB VIPT cache-set aliasing.
#[inline]
#[must_use]
pub const fn ic_panel_stride(ic_len: usize) -> usize {
    if ic_len.is_multiple_of(128) {
        ic_len + 16
    } else {
        ic_len
    }
}

/// Returns total `f32` elements required for `[ic_tile][frames][ic_panel_stride(ic_len)]` storage.
#[must_use]
pub fn ic_panel_total_len(frames: usize, in_c: usize) -> Option<usize> {
    if frames == 0 || in_c == 0 {
        return Some(0);
    }
    let mut total = 0_usize;
    for ic_base in (0..in_c).step_by(STRIDED_IC_TILE) {
        let ic_len = (in_c - ic_base).min(STRIDED_IC_TILE);
        let stride = ic_panel_stride(ic_len);
        let tile_elems = frames.checked_mul(stride)?;
        total = total.checked_add(tile_elems)?;
    }
    Some(total)
}

/// Packs `frames` strided input rows into `[ic_tile][f_local][ic_local]` micro-panels,
/// zeroing any VIPT alignment padding lanes. Returns `None` on overflow or insufficient buffers.
#[must_use]
pub fn pack_ic_panels(
    src: &[f32],
    src_frame_stride: usize,
    in_c: usize,
    frames: usize,
    dst: &mut [f32],
) -> Option<usize> {
    if frames == 0 || in_c == 0 {
        return Some(0);
    }
    if src_frame_stride < in_c {
        return None;
    }
    let last_off = frames.checked_sub(1)?.checked_mul(src_frame_stride)?;
    let needed_src = last_off.checked_add(in_c)?;
    if src.len() < needed_src {
        return None;
    }
    let needed_dst = ic_panel_total_len(frames, in_c)?;
    if dst.len() < needed_dst {
        return None;
    }
    let mut dst_off = 0_usize;
    for ic_base in (0..in_c).step_by(STRIDED_IC_TILE) {
        let ic_len = (in_c - ic_base).min(STRIDED_IC_TILE);
        let panel_stride = ic_panel_stride(ic_len);
        for f in 0..frames {
            let src_row = &src[f * src_frame_stride + ic_base..][..ic_len];
            let dst_row = &mut dst[dst_off + f * panel_stride..][..panel_stride];
            dst_row[..ic_len].copy_from_slice(src_row);
            if panel_stride > ic_len {
                dst_row[ic_len..].fill(0.0_f32);
            }
        }
        dst_off += frames * panel_stride;
    }
    Some(dst_off)
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::inline_always,
    reason = "Single-pass outer-product FMA accumulation must inline into caller to keep accumulators in NEON registers."
)]
#[inline(always)]
fn accum_16oc_strided<const F: usize, const PREFETCH_W: bool>(
    a: &mut [[float32x4_t; 4]; F],
    w_ic_16: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
) {
    let expected_w = in_c * 16;
    let w_used = &w_ic_16[..expected_w];
    let (w_quad_ics, w_tail_ics) = w_used.as_chunks::<64>();
    let quad_len = w_quad_ics.len();
    let x_quad_ics: [&[[f32; 4]]; F] = core::array::from_fn(|f| {
        let start = f * x_frame_stride;
        x_base[start..start + in_c].as_chunks::<4>().0
    });

    for (idx, w_64) in w_quad_ics.iter().enumerate() {
        if PREFETCH_W && idx + 2 < quad_len {
            let next_w = &w_quad_ics[idx + 2];
            prefetch_l1(next_w[0..].as_ptr().cast::<u8>());
            prefetch_l1(next_w[16..].as_ptr().cast::<u8>());
            prefetch_l1(next_w[32..].as_ptr().cast::<u8>());
            prefetch_l1(next_w[48..].as_ptr().cast::<u8>());
        }
        let xv: [float32x4_t; F] = core::array::from_fn(|f| load_f32x4(&x_quad_ics[f][idx]));
        let (w_steps, _) = w_64.as_chunks::<16>();
        step_16oc_lane::<F, 0>(a, &w_steps[0], &xv);
        step_16oc_lane::<F, 1>(a, &w_steps[1], &xv);
        step_16oc_lane::<F, 2>(a, &w_steps[2], &xv);
        step_16oc_lane::<F, 3>(a, &w_steps[3], &xv);
    }

    let tail_base = quad_len * 4;
    let (w_tail_steps, _) = w_tail_ics.as_chunks::<16>();
    for (t_idx, w_16) in w_tail_steps.iter().enumerate() {
        let (wq, _) = w_16.as_chunks::<4>();
        let w0 = load_f32x4(&wq[0]);
        let w1 = load_f32x4(&wq[1]);
        let w2 = load_f32x4(&wq[2]);
        let w3 = load_f32x4(&wq[3]);
        for f in 0..F {
            let x_val = x_base[f * x_frame_stride + tail_base + t_idx];
            a[f][0] = fma_n_f32(a[f][0], w0, x_val);
            a[f][1] = fma_n_f32(a[f][1], w1, x_val);
            a[f][2] = fma_n_f32(a[f][2], w2, x_val);
            a[f][3] = fma_n_f32(a[f][3], w3, x_val);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_acc_16oc<const F: usize>(acc: &[[f32; 16]; F]) -> [[float32x4_t; 4]; F] {
    core::array::from_fn(|f| {
        let (quads, _) = acc[f].as_chunks::<4>();
        [
            load_f32x4(&quads[0]),
            load_f32x4(&quads[1]),
            load_f32x4(&quads[2]),
            load_f32x4(&quads[3]),
        ]
    })
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn store_acc_16oc<const F: usize>(a: &[[float32x4_t; 4]; F], acc: &mut [[f32; 16]; F]) {
    for f in 0..F {
        let (quads, _) = acc[f].as_chunks_mut::<4>();
        store_f32x4(a[f][0], &mut quads[0]);
        store_f32x4(a[f][1], &mut quads[1]);
        store_f32x4(a[f][2], &mut quads[2]);
        store_f32x4(a[f][3], &mut quads[3]);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn gemm_f32_fma_16oc_strided_chunk<const F: usize, const PREFETCH_W: bool>(
    w_used: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    acc: &mut [[f32; 16]; F],
) {
    let mut a = load_acc_16oc(acc);
    accum_16oc_strided::<F, PREFETCH_W>(&mut a, w_used, x_base, x_frame_stride, in_c);
    store_acc_16oc(&a, acc);
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn gemm_f32_fma_16oc_strided_chunk_dispatch<const F: usize>(
    prefetch_w: bool,
    w_used: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    acc: &mut [[f32; 16]; F],
) {
    if prefetch_w {
        gemm_f32_fma_16oc_strided_chunk::<F, true>(w_used, x_base, x_frame_stride, in_c, acc);
    } else {
        gemm_f32_fma_16oc_strided_chunk::<F, false>(w_used, x_base, x_frame_stride, in_c, acc);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn gemm_f32_fma_16oc_strided_pass(
    w_sub: &[f32],
    x_sub: &[f32],
    x_frame_stride: usize,
    ic_len: usize,
    acc_used: &mut [[f32; 16]],
) {
    let (acc_chunks5, acc_rem5) = acc_used.as_chunks_mut::<5>();
    for (chunk_idx, acc5) in acc_chunks5.iter_mut().enumerate() {
        let f_off = chunk_idx * 5 * x_frame_stride;
        gemm_f32_fma_16oc_strided_chunk_dispatch::<5>(
            chunk_idx == 0,
            w_sub,
            &x_sub[f_off..],
            x_frame_stride,
            ic_len,
            acc5,
        );
    }

    if !acc_rem5.is_empty() {
        let f_rem5 = acc_chunks5.len() * 5;
        let prefetch_tail = acc_chunks5.is_empty();
        let x_tail = &x_sub[f_rem5 * x_frame_stride..];
        match acc_rem5.len() {
            4 => {
                if let Some(acc4) = acc_rem5.first_chunk_mut::<4>() {
                    gemm_f32_fma_16oc_strided_chunk_dispatch::<4>(
                        prefetch_tail,
                        w_sub,
                        x_tail,
                        x_frame_stride,
                        ic_len,
                        acc4,
                    );
                }
            }
            3 => {
                if let Some(acc3) = acc_rem5.first_chunk_mut::<3>() {
                    gemm_f32_fma_16oc_strided_chunk_dispatch::<3>(
                        prefetch_tail,
                        w_sub,
                        x_tail,
                        x_frame_stride,
                        ic_len,
                        acc3,
                    );
                }
            }
            2 => {
                if let Some(acc2) = acc_rem5.first_chunk_mut::<2>() {
                    gemm_f32_fma_16oc_strided_chunk_dispatch::<2>(
                        prefetch_tail,
                        w_sub,
                        x_tail,
                        x_frame_stride,
                        ic_len,
                        acc2,
                    );
                }
            }
            1 => {
                if let Some(acc1) = acc_rem5.first_chunk_mut::<1>() {
                    gemm_f32_fma_16oc_strided_chunk_dispatch::<1>(
                        prefetch_tail,
                        w_sub,
                        x_tail,
                        x_frame_stride,
                        ic_len,
                        acc1,
                    );
                }
            }
            _ => {}
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
const fn should_pack_strided(frames: usize, x_frame_stride: usize, ic_len: usize) -> bool {
    frames >= 2 && (x_frame_stride >= 256 || (x_frame_stride > ic_len && x_frame_stride >= 128))
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn pack_ic_row_into_panel(
    dst: &mut [core::mem::MaybeUninit<f32>],
    src: &[f32],
    ic_len: usize,
    panel_stride: usize,
) {
    if dst.len() < panel_stride || src.len() < ic_len || panel_stride < ic_len {
        return;
    }
    // SAFETY: `src[..ic_len]` and `dst[..ic_len]` are valid non-overlapping `ic_len`-element slices.
    unsafe {
        core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<f32>(), ic_len);
    }
    if panel_stride > ic_len {
        dst[ic_len..panel_stride].fill(core::mem::MaybeUninit::new(0.0_f32));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn assume_init_f32_slice(slice: &[core::mem::MaybeUninit<f32>]) -> &[f32] {
    // SAFETY: Callers pass slices whose elements were fully initialized via `pack_ic_row_into_panel`.
    unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<f32>(), slice.len()) }
}

#[cfg(target_arch = "aarch64")]
fn gemm_f32_fma_16oc_strided_packed_pass(
    w_sub: &[f32],
    x_sub: &[f32],
    x_frame_stride: usize,
    ic_len: usize,
    acc_used: &mut [[f32; 16]],
    panel: &mut [core::mem::MaybeUninit<f32>],
) {
    let panel_stride = ic_panel_stride(ic_len);
    let max_f = panel.len() / panel_stride;
    let step_f = ((max_f / 5) * 5).max(1);
    for f_start in (0..acc_used.len()).step_by(step_f) {
        let f_len = (acc_used.len() - f_start).min(step_f);
        let panel_elems = f_len * panel_stride;
        for df in 0..f_len {
            let src_off = (f_start + df) * x_frame_stride;
            let dst_off = df * panel_stride;
            pack_ic_row_into_panel(
                &mut panel[dst_off..dst_off + panel_stride],
                &x_sub[src_off..src_off + ic_len],
                ic_len,
                panel_stride,
            );
        }
        let panel_init = assume_init_f32_slice(&panel[..panel_elems]);
        gemm_f32_fma_16oc_strided_pass(
            w_sub,
            panel_init,
            panel_stride,
            ic_len,
            &mut acc_used[f_start..f_start + f_len],
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn conv1d_f32_fma_16oc_strided_chunk<const F: usize, const PREFETCH_W: bool>(
    w_used: &[f32],
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    acc: &mut [[f32; 16]; F],
) {
    let mut a = load_acc_16oc(acc);
    let w_k_stride = in_c * 16;
    let x_frame_stride = stride * in_c;
    for k in 0..kernel {
        let w_k = &w_used[k * w_k_stride..(k + 1) * w_k_stride];
        let ext_k = &ext[k * dilation * in_c..];
        accum_16oc_strided::<F, PREFETCH_W>(&mut a, w_k, ext_k, x_frame_stride, in_c);
    }
    store_acc_16oc(&a, acc);
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Internal dispatch helper forwards strided 1D convolution chunk arguments."
)]
#[inline]
fn conv1d_f32_fma_16oc_strided_chunk_dispatch<const F: usize>(
    prefetch_w: bool,
    w_used: &[f32],
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    acc: &mut [[f32; 16]; F],
) {
    if prefetch_w {
        conv1d_f32_fma_16oc_strided_chunk::<F, true>(
            w_used, ext, in_c, kernel, stride, dilation, acc,
        );
    } else {
        conv1d_f32_fma_16oc_strided_chunk::<F, false>(
            w_used, ext, in_c, kernel, stride, dilation, acc,
        );
    }
}

#[cfg(target_arch = "aarch64")]
fn conv1d_f32_fma_16oc_strided_pass(
    w_used: &[f32],
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    acc_used: &mut [[f32; 16]],
) {
    let frame_step = stride * in_c;
    let (acc_chunks5, acc_rem5) = acc_used.as_chunks_mut::<5>();
    for (chunk_idx, acc5) in acc_chunks5.iter_mut().enumerate() {
        let ext_off = chunk_idx * 5 * frame_step;
        conv1d_f32_fma_16oc_strided_chunk_dispatch::<5>(
            chunk_idx == 0,
            w_used,
            &ext[ext_off..],
            in_c,
            kernel,
            stride,
            dilation,
            acc5,
        );
    }

    if !acc_rem5.is_empty() {
        let f_rem5 = acc_chunks5.len() * 5;
        let prefetch_tail = acc_chunks5.is_empty();
        let ext_tail = &ext[f_rem5 * frame_step..];
        match acc_rem5.len() {
            4 => {
                if let Some(acc4) = acc_rem5.first_chunk_mut::<4>() {
                    conv1d_f32_fma_16oc_strided_chunk_dispatch::<4>(
                        prefetch_tail,
                        w_used,
                        ext_tail,
                        in_c,
                        kernel,
                        stride,
                        dilation,
                        acc4,
                    );
                }
            }
            3 => {
                if let Some(acc3) = acc_rem5.first_chunk_mut::<3>() {
                    conv1d_f32_fma_16oc_strided_chunk_dispatch::<3>(
                        prefetch_tail,
                        w_used,
                        ext_tail,
                        in_c,
                        kernel,
                        stride,
                        dilation,
                        acc3,
                    );
                }
            }
            2 => {
                if let Some(acc2) = acc_rem5.first_chunk_mut::<2>() {
                    conv1d_f32_fma_16oc_strided_chunk_dispatch::<2>(
                        prefetch_tail,
                        w_used,
                        ext_tail,
                        in_c,
                        kernel,
                        stride,
                        dilation,
                        acc2,
                    );
                }
            }
            1 => {
                if let Some(acc1) = acc_rem5.first_chunk_mut::<1>() {
                    conv1d_f32_fma_16oc_strided_chunk_dispatch::<1>(
                        prefetch_tail,
                        w_used,
                        ext_tail,
                        in_c,
                        kernel,
                        stride,
                        dilation,
                        acc1,
                    );
                }
            }
            _ => {}
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn conv1d_f32_fma_16oc_strided_unpacked(
    w_used: &[f32],
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    acc_used: &mut [[f32; 16]],
) {
    let k_in_c = kernel * in_c;
    if acc_used.len() <= 5 || k_in_c <= MULTI_TAP_L1_K_IN_C {
        conv1d_f32_fma_16oc_strided_pass(w_used, ext, in_c, kernel, stride, dilation, acc_used);
        return;
    }

    let k_tile = (MULTI_TAP_L1_K_IN_C / in_c).max(1);
    let w_k_stride = in_c * 16;
    for k_start in (0..kernel).step_by(k_tile) {
        let k_len = (kernel - k_start).min(k_tile);
        let w_slice = &w_used[k_start * w_k_stride..(k_start + k_len) * w_k_stride];
        let ext_slice = &ext[k_start * dilation * in_c..];
        conv1d_f32_fma_16oc_strided_pass(
            w_slice, ext_slice, in_c, k_len, stride, dilation, acc_used,
        );
    }
}

#[cfg(target_arch = "aarch64")]
fn gemm_f32_fma_16oc_strided_ic_tiled(
    w_used: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    acc_used: &mut [[f32; 16]],
    panel: &mut [core::mem::MaybeUninit<f32>],
) {
    let frames = acc_used.len();
    for ic_base in (0..in_c).step_by(STRIDED_IC_TILE) {
        let ic_end = (ic_base + STRIDED_IC_TILE).min(in_c);
        let ic_len = ic_end - ic_base;
        let w_sub = &w_used[ic_base * 16..ic_end * 16];
        if should_pack_strided(frames, x_frame_stride, ic_len) {
            gemm_f32_fma_16oc_strided_packed_pass(
                w_sub,
                &x_base[ic_base..],
                x_frame_stride,
                ic_len,
                acc_used,
                panel,
            );
        } else {
            gemm_f32_fma_16oc_strided_pass(
                w_sub,
                &x_base[ic_base..],
                x_frame_stride,
                ic_len,
                acc_used,
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn gemm_f32_fma_16oc_strided_ic_tiled_small(
    w_used: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    acc_used: &mut [[f32; 16]],
) {
    let mut small_panel = [UNINIT_F32; 5 * STRIDED_PANEL_STRIDE];
    gemm_f32_fma_16oc_strided_ic_tiled(
        w_used,
        x_base,
        x_frame_stride,
        in_c,
        acc_used,
        &mut small_panel,
    );
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn gemm_f32_fma_16oc_strided_ic_tiled_large(
    w_used: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    acc_used: &mut [[f32; 16]],
) {
    let mut panel = [UNINIT_F32; STRIDED_F_PANEL * STRIDED_PANEL_STRIDE];
    gemm_f32_fma_16oc_strided_ic_tiled(w_used, x_base, x_frame_stride, in_c, acc_used, &mut panel);
}

/// Streams a packed `[in_c, 16]` weight tile across `frames` rows starting at `x_base`,
/// spaced by `x_frame_stride` elements per frame, into `acc_tile[..frames]` using single-pass
/// `16oc x 6f` and `16oc x {4,3,2,1}f` NEON FMA micro-kernels in exact sequential `ic` order.
///
/// No-ops if `frames == 0`, `in_c == 0`, or any slice is shorter than required.
#[cfg(target_arch = "aarch64")]
pub fn gemm_f32_fma_16oc_strided(
    w_ic_16: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    frames: usize,
    acc_tile: &mut [[f32; 16]],
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    let Some(last_off) = frames
        .checked_sub(1)
        .and_then(|last| last.checked_mul(x_frame_stride))
    else {
        return;
    };
    let Some(needed_x) = last_off.checked_add(in_c) else {
        return;
    };
    if in_c == 0 || acc_tile.len() < frames || w_ic_16.len() < expected_w || x_base.len() < needed_x
    {
        return;
    }

    let w_used = &w_ic_16[..expected_w];
    let acc_used = &mut acc_tile[..frames];
    let first_ic_len = in_c.min(STRIDED_IC_TILE);
    if frames >= 2
        && (in_c > STRIDED_IC_TILE || should_pack_strided(frames, x_frame_stride, first_ic_len))
    {
        if frames <= 5 {
            gemm_f32_fma_16oc_strided_ic_tiled_small(
                w_used,
                x_base,
                x_frame_stride,
                in_c,
                acc_used,
            );
        } else {
            gemm_f32_fma_16oc_strided_ic_tiled_large(
                w_used,
                x_base,
                x_frame_stride,
                in_c,
                acc_used,
            );
        }
    } else {
        gemm_f32_fma_16oc_strided_pass(w_used, x_base, x_frame_stride, in_c, acc_used);
    }
}

/// Streams a packed `[in_c, 16]` weight tile across `frames` rows starting at `x_base`,
/// spaced by `x_frame_stride` elements per frame, into `acc_tile[..frames]` using single-pass
/// `16oc x 6f` and `16oc x {4,3,2,1}f` NEON FMA micro-kernels in exact sequential `ic` order.
///
/// No-ops if `frames == 0`, `in_c == 0`, or any slice is shorter than required.
#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_f32_fma_16oc_strided(
    w_ic_16: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    frames: usize,
    acc_tile: &mut [[f32; 16]],
) {
    gemm_f32_fma_16oc_strided_portable(w_ic_16, x_base, x_frame_stride, in_c, frames, acc_tile);
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn conv1d_f32_fma_16oc_strided_packed_small(
    w_used: &[f32],
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    acc_used: &mut [[f32; 16]],
) {
    let mut small_panel = [UNINIT_F32; 5 * STRIDED_PANEL_STRIDE];
    let frame_step = stride * in_c;
    let w_k_stride = in_c * 16;
    for k in 0..kernel {
        let w_k = &w_used[k * w_k_stride..(k + 1) * w_k_stride];
        let ext_k = &ext[k * dilation * in_c..];
        gemm_f32_fma_16oc_strided_ic_tiled(
            w_k,
            ext_k,
            frame_step,
            in_c,
            acc_used,
            &mut small_panel,
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn conv1d_f32_fma_16oc_strided_packed_large(
    w_used: &[f32],
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    acc_used: &mut [[f32; 16]],
) {
    let mut panel = [UNINIT_F32; STRIDED_F_PANEL * STRIDED_PANEL_STRIDE];
    let frame_step = stride * in_c;
    let w_k_stride = in_c * 16;
    for k in 0..kernel {
        let w_k = &w_used[k * w_k_stride..(k + 1) * w_k_stride];
        let ext_k = &ext[k * dilation * in_c..];
        gemm_f32_fma_16oc_strided_ic_tiled(w_k, ext_k, frame_step, in_c, acc_used, &mut panel);
    }
}

/// Accumulates a strided/dilated 1D convolution tile (`[kernel, in_c, 16]` packed weights) over
/// `frames` output frames starting at `ext`, keeping accumulators in NEON registers across
/// `k in 0..kernel` and `ic in 0..in_c` in exact sequential `(k, ic)` FMA order.
///
/// No-ops if `frames == 0`, `in_c == 0`, `kernel == 0`, or any slice is shorter than required.
#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Strided 1D convolution micro-kernel mirrors public safe entry point signature."
)]
pub fn conv1d_f32_fma_16oc_strided(
    w_blk: &[f32],
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_tile: &mut [[f32; 16]],
) {
    let Some(k_in_c) = kernel.checked_mul(in_c) else {
        return;
    };
    let Some(expected_w) = k_in_c.checked_mul(16) else {
        return;
    };
    let Some(max_f) = frames.checked_sub(1).and_then(|f| f.checked_mul(stride)) else {
        return;
    };
    let Some(max_k) = kernel.checked_sub(1).and_then(|k| k.checked_mul(dilation)) else {
        return;
    };
    let Some(needed_ext) = max_f
        .checked_add(max_k)
        .and_then(|p| p.checked_add(1))
        .and_then(|p| p.checked_mul(in_c))
    else {
        return;
    };
    if in_c == 0 || acc_tile.len() < frames || w_blk.len() < expected_w || ext.len() < needed_ext {
        return;
    }

    let w_used = &w_blk[..expected_w];
    let acc_used = &mut acc_tile[..frames];
    let frame_step = stride * in_c;
    let first_ic_len = in_c.min(STRIDED_IC_TILE);
    if should_pack_strided(frames, frame_step, first_ic_len) {
        if frames <= 5 {
            conv1d_f32_fma_16oc_strided_packed_small(
                w_used, ext, in_c, kernel, stride, dilation, acc_used,
            );
        } else {
            conv1d_f32_fma_16oc_strided_packed_large(
                w_used, ext, in_c, kernel, stride, dilation, acc_used,
            );
        }
        return;
    }

    conv1d_f32_fma_16oc_strided_unpacked(w_used, ext, in_c, kernel, stride, dilation, acc_used);
}

/// Accumulates a strided/dilated 1D convolution tile (`[kernel, in_c, 16]` packed weights) over
/// `frames` output frames starting at `ext`, keeping accumulators in NEON registers across
/// `k in 0..kernel` and `ic in 0..in_c` in exact sequential `(k, ic)` FMA order.
///
/// No-ops if `frames == 0`, `in_c == 0`, `kernel == 0`, or any slice is shorter than required.
#[cfg(not(target_arch = "aarch64"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Strided 1D convolution micro-kernel mirrors public safe entry point signature."
)]
pub fn conv1d_f32_fma_16oc_strided(
    w_blk: &[f32],
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_tile: &mut [[f32; 16]],
) {
    conv1d_f32_fma_16oc_strided_portable(
        w_blk, ext, in_c, kernel, stride, dilation, frames, acc_tile,
    );
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block GEMM entry point mirrors explicit strided kernel geometry."
)]
pub(crate) fn gemm_f32_fma_multi_16oc_strided_portable(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    let Some(last_w_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(w_blk_stride))
    else {
        return;
    };
    let Some(needed_w) = last_w_off.checked_add(expected_w) else {
        return;
    };
    let Some(last_acc_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(acc_blk_stride))
    else {
        return;
    };
    let Some(needed_acc) = last_acc_off.checked_add(frames) else {
        return;
    };
    if w_blk_stride < expected_w
        || acc_blk_stride < frames
        || w_blocks.len() < needed_w
        || acc_blocks.len() < needed_acc
    {
        return;
    }
    for b in 0..oc_blocks {
        let w_blk = &w_blocks[b * w_blk_stride..b * w_blk_stride + expected_w];
        let acc_blk = &mut acc_blocks[b * acc_blk_stride..b * acc_blk_stride + frames];
        gemm_f32_fma_16oc_strided_portable(w_blk, x_base, x_frame_stride, in_c, frames, acc_blk);
    }
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Internal multi-block packed helper forwards GEMM panel arguments."
)]
fn gemm_f32_fma_multi_16oc_strided_with_panel(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
    panel: &mut [core::mem::MaybeUninit<f32>],
) {
    let max_f = STRIDED_F_PANEL.min(frames);
    for f_start in (0..frames).step_by(max_f) {
        let f_len = (frames - f_start).min(max_f);
        for ic_base in (0..in_c).step_by(STRIDED_IC_TILE) {
            let ic_end = (ic_base + STRIDED_IC_TILE).min(in_c);
            let ic_len = ic_end - ic_base;
            if should_pack_strided(f_len, x_frame_stride, ic_len) {
                let panel_stride = ic_panel_stride(ic_len);
                let panel_elems = f_len * panel_stride;
                for df in 0..f_len {
                    let src_off = (f_start + df) * x_frame_stride + ic_base;
                    let dst_off = df * panel_stride;
                    pack_ic_row_into_panel(
                        &mut panel[dst_off..dst_off + panel_stride],
                        &x_base[src_off..src_off + ic_len],
                        ic_len,
                        panel_stride,
                    );
                }
                let panel_init = assume_init_f32_slice(&panel[..panel_elems]);
                for b in 0..oc_blocks {
                    let w_sub = &w_blocks[b * w_blk_stride + ic_base * 16..][..ic_len * 16];
                    let acc_sub = &mut acc_blocks[b * acc_blk_stride + f_start..][..f_len];
                    gemm_f32_fma_16oc_strided_pass(
                        w_sub,
                        panel_init,
                        panel_stride,
                        ic_len,
                        acc_sub,
                    );
                }
            } else {
                let x_sub = &x_base[f_start * x_frame_stride + ic_base..];
                for b in 0..oc_blocks {
                    let w_sub = &w_blocks[b * w_blk_stride + ic_base * 16..][..ic_len * 16];
                    let acc_sub = &mut acc_blocks[b * acc_blk_stride + f_start..][..f_len];
                    gemm_f32_fma_16oc_strided_pass(w_sub, x_sub, x_frame_stride, ic_len, acc_sub);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Dedicated noinline small-panel stack helper avoids __chkstk on unpacked paths."
)]
#[inline(never)]
fn gemm_f32_fma_multi_16oc_strided_packed_small(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let mut small_panel = [UNINIT_F32; 5 * STRIDED_PANEL_STRIDE];
    gemm_f32_fma_multi_16oc_strided_with_panel(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        x_base,
        x_frame_stride,
        in_c,
        frames,
        acc_blocks,
        acc_blk_stride,
        &mut small_panel,
    );
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Dedicated noinline large-panel stack helper avoids __chkstk on unpacked paths."
)]
#[inline(never)]
fn gemm_f32_fma_multi_16oc_strided_packed_large(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let mut panel = [UNINIT_F32; STRIDED_F_PANEL * STRIDED_PANEL_STRIDE];
    gemm_f32_fma_multi_16oc_strided_with_panel(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        x_base,
        x_frame_stride,
        in_c,
        frames,
        acc_blocks,
        acc_blk_stride,
        &mut panel,
    );
}

/// Streams `oc_blocks` packed `[in_c, 16]` weight blocks (spaced by `w_blk_stride` elements)
/// across `frames` strided input rows, packing each `(f_panel = 20, ic_tile = 256)` micro-panel
/// once and sweeping all `oc_blocks` against that L1D-hot panel.
///
/// Accumulates into `acc_blocks[b * acc_blk_stride .. b * acc_blk_stride + frames]` for
/// `b in 0..oc_blocks` in exact sequential `ic` FMA order. No-ops if any bound check fails.
#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block GEMM entry point mirrors explicit strided kernel geometry."
)]
pub fn gemm_f32_fma_multi_16oc_strided(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    let Some(last_w_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(w_blk_stride))
    else {
        return;
    };
    let Some(needed_w) = last_w_off.checked_add(expected_w) else {
        return;
    };
    let Some(last_acc_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(acc_blk_stride))
    else {
        return;
    };
    let Some(needed_acc) = last_acc_off.checked_add(frames) else {
        return;
    };
    let Some(last_x_off) = frames
        .checked_sub(1)
        .and_then(|last| last.checked_mul(x_frame_stride))
    else {
        return;
    };
    let Some(needed_x) = last_x_off.checked_add(in_c) else {
        return;
    };
    if in_c == 0
        || w_blk_stride < expected_w
        || acc_blk_stride < frames
        || w_blocks.len() < needed_w
        || acc_blocks.len() < needed_acc
        || x_base.len() < needed_x
    {
        return;
    }

    if oc_blocks == 1 {
        gemm_f32_fma_16oc_strided(
            &w_blocks[..expected_w],
            x_base,
            x_frame_stride,
            in_c,
            frames,
            &mut acc_blocks[..frames],
        );
        return;
    }

    let first_ic_len = in_c.min(STRIDED_IC_TILE);
    if frames >= 2
        && (in_c > STRIDED_IC_TILE || should_pack_strided(frames, x_frame_stride, first_ic_len))
    {
        if frames <= 5 {
            gemm_f32_fma_multi_16oc_strided_packed_small(
                w_blocks,
                oc_blocks,
                w_blk_stride,
                x_base,
                x_frame_stride,
                in_c,
                frames,
                acc_blocks,
                acc_blk_stride,
            );
        } else {
            gemm_f32_fma_multi_16oc_strided_packed_large(
                w_blocks,
                oc_blocks,
                w_blk_stride,
                x_base,
                x_frame_stride,
                in_c,
                frames,
                acc_blocks,
                acc_blk_stride,
            );
        }
        return;
    }

    for b in 0..oc_blocks {
        let w_sub = &w_blocks[b * w_blk_stride..b * w_blk_stride + expected_w];
        let acc_sub = &mut acc_blocks[b * acc_blk_stride..b * acc_blk_stride + frames];
        gemm_f32_fma_16oc_strided_pass(w_sub, x_base, x_frame_stride, in_c, acc_sub);
    }
}

/// Streams `oc_blocks` packed `[in_c, 16]` weight blocks (spaced by `w_blk_stride` elements)
/// across `frames` strided input rows, packing each `(f_panel = 20, ic_tile = 256)` micro-panel
/// once and sweeping all `oc_blocks` against that L1D-hot panel.
///
/// Accumulates into `acc_blocks[b * acc_blk_stride .. b * acc_blk_stride + frames]` for
/// `b in 0..oc_blocks` in exact sequential `ic` FMA order. No-ops if any bound check fails.
#[cfg(not(target_arch = "aarch64"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block GEMM entry point mirrors explicit strided kernel geometry."
)]
pub fn gemm_f32_fma_multi_16oc_strided(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    gemm_f32_fma_multi_16oc_strided_portable(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        x_base,
        x_frame_stride,
        in_c,
        frames,
        acc_blocks,
        acc_blk_stride,
    );
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block strided Conv1D entry point mirrors explicit convolution geometry."
)]
pub(crate) fn conv1d_f32_fma_multi_16oc_strided_portable(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let Some(k_in_c) = kernel.checked_mul(in_c) else {
        return;
    };
    let Some(expected_w) = k_in_c.checked_mul(16) else {
        return;
    };
    let Some(last_w_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(w_blk_stride))
    else {
        return;
    };
    let Some(needed_w) = last_w_off.checked_add(expected_w) else {
        return;
    };
    let Some(last_acc_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(acc_blk_stride))
    else {
        return;
    };
    let Some(needed_acc) = last_acc_off.checked_add(frames) else {
        return;
    };
    if w_blk_stride < expected_w
        || acc_blk_stride < frames
        || w_blocks.len() < needed_w
        || acc_blocks.len() < needed_acc
    {
        return;
    }
    for b in 0..oc_blocks {
        let w_blk = &w_blocks[b * w_blk_stride..b * w_blk_stride + expected_w];
        let acc_blk = &mut acc_blocks[b * acc_blk_stride..b * acc_blk_stride + frames];
        conv1d_f32_fma_16oc_strided_portable(
            w_blk, ext, in_c, kernel, stride, dilation, frames, acc_blk,
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Internal multi-block packed Conv1D helper forwards panel arguments."
)]
fn conv1d_f32_fma_multi_16oc_strided_with_panel(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
    panel: &mut [core::mem::MaybeUninit<f32>],
) {
    let max_f = STRIDED_F_PANEL.min(frames);
    let frame_step = stride * in_c;
    let w_k_stride = in_c * 16;
    for f_start in (0..frames).step_by(max_f) {
        let f_len = (frames - f_start).min(max_f);
        if stride == 1 && kernel > 1 {
            let span_rows = f_len + (kernel - 1) * dilation;
            let n_tiles = in_c.div_ceil(STRIDED_IC_TILE);
            if n_tiles <= 8
                && let Some(total_span_elems) = ic_panel_total_len(span_rows, in_c)
                && total_span_elems <= panel.len()
            {
                let ext_span_base = f_start * in_c;
                let mut tile_offs = [0_usize; 8];
                let mut off = 0_usize;
                for (t_idx, ic_base) in (0..in_c).step_by(STRIDED_IC_TILE).enumerate() {
                    let ic_len = (in_c - ic_base).min(STRIDED_IC_TILE);
                    let panel_stride = ic_panel_stride(ic_len);
                    tile_offs[t_idx] = off;
                    if ic_len == in_c && panel_stride == ic_len {
                        let elems = span_rows * ic_len;
                        let src = &ext[ext_span_base..ext_span_base + elems];
                        // SAFETY: `src` (`elems` f32s) and `panel[off..off + elems]` are valid non-overlapping slices.
                        unsafe {
                            core::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                panel[off..].as_mut_ptr().cast::<f32>(),
                                elems,
                            );
                        }
                    } else {
                        for df in 0..span_rows {
                            let src_off = ext_span_base + df * in_c + ic_base;
                            let dst_off = off + df * panel_stride;
                            pack_ic_row_into_panel(
                                &mut panel[dst_off..dst_off + panel_stride],
                                &ext[src_off..src_off + ic_len],
                                ic_len,
                                panel_stride,
                            );
                        }
                    }
                    off += span_rows * panel_stride;
                }
                let panel_init = assume_init_f32_slice(&panel[..off]);
                for k in 0..kernel {
                    let w_k_off = k * w_k_stride;
                    let k_row_off = k * dilation;
                    for (t_idx, ic_base) in (0..in_c).step_by(STRIDED_IC_TILE).enumerate() {
                        let ic_len = (in_c - ic_base).min(STRIDED_IC_TILE);
                        let panel_stride = ic_panel_stride(ic_len);
                        let panel_k = &panel_init[tile_offs[t_idx] + k_row_off * panel_stride..];
                        for b in 0..oc_blocks {
                            let w_sub = &w_blocks[b * w_blk_stride + w_k_off + ic_base * 16..]
                                [..ic_len * 16];
                            let acc_sub = &mut acc_blocks[b * acc_blk_stride + f_start..][..f_len];
                            gemm_f32_fma_16oc_strided_pass(
                                w_sub,
                                panel_k,
                                panel_stride,
                                ic_len,
                                acc_sub,
                            );
                        }
                    }
                }
                continue;
            }
        }
        for k in 0..kernel {
            let ext_k = &ext[(f_start * stride + k * dilation) * in_c..];
            let w_k_off = k * w_k_stride;
            for ic_base in (0..in_c).step_by(STRIDED_IC_TILE) {
                let ic_end = (ic_base + STRIDED_IC_TILE).min(in_c);
                let ic_len = ic_end - ic_base;
                if should_pack_strided(f_len, frame_step, ic_len) {
                    let panel_stride = ic_panel_stride(ic_len);
                    let panel_elems = f_len * panel_stride;
                    for df in 0..f_len {
                        let src_off = df * frame_step + ic_base;
                        let dst_off = df * panel_stride;
                        pack_ic_row_into_panel(
                            &mut panel[dst_off..dst_off + panel_stride],
                            &ext_k[src_off..src_off + ic_len],
                            ic_len,
                            panel_stride,
                        );
                    }
                    let panel_init = assume_init_f32_slice(&panel[..panel_elems]);
                    for b in 0..oc_blocks {
                        let w_sub =
                            &w_blocks[b * w_blk_stride + w_k_off + ic_base * 16..][..ic_len * 16];
                        let acc_sub = &mut acc_blocks[b * acc_blk_stride + f_start..][..f_len];
                        gemm_f32_fma_16oc_strided_pass(
                            w_sub,
                            panel_init,
                            panel_stride,
                            ic_len,
                            acc_sub,
                        );
                    }
                } else {
                    let x_sub = &ext_k[ic_base..];
                    for b in 0..oc_blocks {
                        let w_sub =
                            &w_blocks[b * w_blk_stride + w_k_off + ic_base * 16..][..ic_len * 16];
                        let acc_sub = &mut acc_blocks[b * acc_blk_stride + f_start..][..f_len];
                        gemm_f32_fma_16oc_strided_pass(w_sub, x_sub, frame_step, ic_len, acc_sub);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Dedicated noinline small-panel stack helper avoids __chkstk on unpacked paths."
)]
#[inline(never)]
fn conv1d_f32_fma_multi_16oc_strided_packed_small(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let mut small_panel = [UNINIT_F32; 5 * STRIDED_PANEL_STRIDE];
    conv1d_f32_fma_multi_16oc_strided_with_panel(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        ext,
        in_c,
        kernel,
        stride,
        dilation,
        frames,
        acc_blocks,
        acc_blk_stride,
        &mut small_panel,
    );
}

#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Dedicated noinline large-panel stack helper avoids __chkstk on unpacked paths."
)]
#[inline(never)]
fn conv1d_f32_fma_multi_16oc_strided_packed_large(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let mut panel = [UNINIT_F32; MAX_PANEL_ELEMS];
    conv1d_f32_fma_multi_16oc_strided_with_panel(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        ext,
        in_c,
        kernel,
        stride,
        dilation,
        frames,
        acc_blocks,
        acc_blk_stride,
        &mut panel,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "Bounds validator mirrors the strided multi-block Conv1D kernel signature."
)]
fn validate_conv1d_multi_bounds(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_blocks: &[[f32; 16]],
    acc_blk_stride: usize,
) -> Option<usize> {
    let k_in_c = kernel.checked_mul(in_c)?;
    let expected_w = k_in_c.checked_mul(16)?;
    let last_w_off = oc_blocks.checked_sub(1)?.checked_mul(w_blk_stride)?;
    let needed_w = last_w_off.checked_add(expected_w)?;
    let last_acc_off = oc_blocks.checked_sub(1)?.checked_mul(acc_blk_stride)?;
    let needed_acc = last_acc_off.checked_add(frames)?;
    let max_f = frames.checked_sub(1)?.checked_mul(stride)?;
    let max_k = kernel.checked_sub(1)?.checked_mul(dilation)?;
    let needed_ext = max_f
        .checked_add(max_k)?
        .checked_add(1)?
        .checked_mul(in_c)?;
    if in_c == 0
        || w_blk_stride < expected_w
        || acc_blk_stride < frames
        || w_blocks.len() < needed_w
        || acc_blocks.len() < needed_acc
        || ext.len() < needed_ext
    {
        return None;
    }
    Some(expected_w)
}

/// Accumulates a strided/dilated 1D convolution across `oc_blocks` packed `[kernel, in_c, 16]`
/// weight blocks (spaced by `w_blk_stride` elements), packing each `(f_panel = 20, k, ic_tile = 256)`
/// micro-panel once and reusing it across all `oc_blocks` in exact sequential `(k, ic)` FMA order.
///
/// Accumulates into `acc_blocks[b * acc_blk_stride .. b * acc_blk_stride + frames]` for
/// `b in 0..oc_blocks`. No-ops if any bound check fails.
#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block strided Conv1D entry point mirrors explicit convolution geometry."
)]
pub fn conv1d_f32_fma_multi_16oc_strided(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let Some(expected_w) = validate_conv1d_multi_bounds(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        ext,
        in_c,
        kernel,
        stride,
        dilation,
        frames,
        acc_blocks,
        acc_blk_stride,
    ) else {
        return;
    };

    if oc_blocks == 1 {
        conv1d_f32_fma_16oc_strided(
            &w_blocks[..expected_w],
            ext,
            in_c,
            kernel,
            stride,
            dilation,
            frames,
            &mut acc_blocks[..frames],
        );
        return;
    }

    if stride == 1 && in_c <= STRIDED_IC_TILE && ic_panel_stride(in_c) == in_c {
        let w_k_stride = in_c * 16;
        let max_f = STRIDED_F_PANEL.min(frames);
        for f_start in (0..frames).step_by(max_f) {
            let f_len = (frames - f_start).min(max_f);
            for k in 0..kernel {
                let ext_k = &ext[(f_start + k * dilation) * in_c..];
                let w_k_off = k * w_k_stride;
                for b in 0..oc_blocks {
                    let w_sub = &w_blocks[b * w_blk_stride + w_k_off..][..w_k_stride];
                    let acc_sub = &mut acc_blocks[b * acc_blk_stride + f_start..][..f_len];
                    gemm_f32_fma_16oc_strided_pass(w_sub, ext_k, in_c, in_c, acc_sub);
                }
            }
        }
        return;
    }

    let frame_step = stride * in_c;
    let first_ic_len = in_c.min(STRIDED_IC_TILE);
    let need_pack_strided = should_pack_strided(frames, frame_step, first_ic_len);
    let can_hoist_span = stride == 1 && kernel > 1 && frames >= 2 && {
        let max_f = STRIDED_F_PANEL.min(frames);
        let span_rows = max_f + (kernel - 1) * dilation;
        ic_panel_total_len(span_rows, in_c).is_some_and(|elems| elems <= MAX_PANEL_ELEMS)
    };
    let hoist_small_ic = can_hoist_span && in_c <= STRIDED_IC_TILE && oc_blocks >= 4;
    if need_pack_strided || hoist_small_ic {
        if frames <= 5 && !can_hoist_span {
            conv1d_f32_fma_multi_16oc_strided_packed_small(
                w_blocks,
                oc_blocks,
                w_blk_stride,
                ext,
                in_c,
                kernel,
                stride,
                dilation,
                frames,
                acc_blocks,
                acc_blk_stride,
            );
        } else {
            conv1d_f32_fma_multi_16oc_strided_packed_large(
                w_blocks,
                oc_blocks,
                w_blk_stride,
                ext,
                in_c,
                kernel,
                stride,
                dilation,
                frames,
                acc_blocks,
                acc_blk_stride,
            );
        }
        return;
    }

    let max_f = STRIDED_F_PANEL.min(frames);
    for f_start in (0..frames).step_by(max_f) {
        let f_len = (frames - f_start).min(max_f);
        let ext_sub = &ext[f_start * frame_step..];
        for b in 0..oc_blocks {
            let w_blk = &w_blocks[b * w_blk_stride..b * w_blk_stride + expected_w];
            let acc_sub = &mut acc_blocks[b * acc_blk_stride + f_start..][..f_len];
            conv1d_f32_fma_16oc_strided_unpacked(
                w_blk, ext_sub, in_c, kernel, stride, dilation, acc_sub,
            );
        }
    }
}

/// Accumulates a strided/dilated 1D convolution across `oc_blocks` packed `[kernel, in_c, 16]`
/// weight blocks (spaced by `w_blk_stride` elements), packing each `(f_panel = 20, k, ic_tile = 256)`
/// micro-panel once and reusing it across all `oc_blocks` in exact sequential `(k, ic)` FMA order.
///
/// Accumulates into `acc_blocks[b * acc_blk_stride .. b * acc_blk_stride + frames]` for
/// `b in 0..oc_blocks`. No-ops if any bound check fails.
#[cfg(not(target_arch = "aarch64"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block strided Conv1D entry point mirrors explicit convolution geometry."
)]
pub fn conv1d_f32_fma_multi_16oc_strided(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    conv1d_f32_fma_multi_16oc_strided_portable(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        ext,
        in_c,
        kernel,
        stride,
        dilation,
        frames,
        acc_blocks,
        acc_blk_stride,
    );
}

/// Accumulates a strided/dilated 1D convolution across `oc_blocks` packed `[kernel, in_c, 16]`
/// weight blocks using a caller-supplied `panel_scratch` buffer (capped at `131_072` floats =
/// 512 KiB) to hoist full-span `[ic_tile][span_rows][ic_panel_stride]` packing once per
/// `f_panel` when `stride == 1 && kernel > 1 && frames >= 2 && in_c > 256`, preserving exact
/// `(k, ic)` sequential FMA summation order.
///
/// Falls back to [`conv1d_f32_fma_multi_16oc_strided`] for all other shapes.
#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block strided Conv1D entry point mirrors explicit convolution geometry plus caller scratch."
)]
pub fn conv1d_f32_fma_multi_16oc_strided_with_scratch(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
    panel_scratch: &mut Vec<f32>,
) {
    const MAX_SCRATCH_PANEL_ELEMS: usize = 131_072;
    let Some(_) = validate_conv1d_multi_bounds(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        ext,
        in_c,
        kernel,
        stride,
        dilation,
        frames,
        acc_blocks,
        acc_blk_stride,
    ) else {
        return;
    };

    if oc_blocks >= 2 && stride == 1 && kernel > 1 && frames >= 2 && in_c > STRIDED_IC_TILE {
        let max_f = STRIDED_F_PANEL.min(frames);
        let max_span_rows = max_f + (kernel - 1) * dilation;
        if let Some(max_panel_elems) = ic_panel_total_len(max_span_rows, in_c)
            && max_panel_elems <= MAX_SCRATCH_PANEL_ELEMS
        {
            if panel_scratch.len() < max_panel_elems {
                panel_scratch.resize(max_panel_elems, 0.0_f32);
            }
            let w_k_stride = in_c * 16;
            for f_start in (0..frames).step_by(max_f) {
                let f_len = (frames - f_start).min(max_f);
                let span_rows = f_len + (kernel - 1) * dilation;
                let ext_span_base = f_start * in_c;
                let Some(packed_len) =
                    pack_ic_panels(&ext[ext_span_base..], in_c, in_c, span_rows, panel_scratch)
                else {
                    conv1d_f32_fma_multi_16oc_strided(
                        w_blocks,
                        oc_blocks,
                        w_blk_stride,
                        ext,
                        in_c,
                        kernel,
                        stride,
                        dilation,
                        frames,
                        acc_blocks,
                        acc_blk_stride,
                    );
                    return;
                };
                let panel = &panel_scratch[..packed_len];
                for k in 0..kernel {
                    let w_k_off = k * w_k_stride;
                    let k_row_off = k * dilation;
                    let mut tile_off = 0_usize;
                    for ic_base in (0..in_c).step_by(STRIDED_IC_TILE) {
                        let ic_len = (in_c - ic_base).min(STRIDED_IC_TILE);
                        let panel_stride = ic_panel_stride(ic_len);
                        let panel_k = &panel[tile_off + k_row_off * panel_stride..];
                        for b in 0..oc_blocks {
                            let w_sub = &w_blocks[b * w_blk_stride + w_k_off + ic_base * 16..]
                                [..ic_len * 16];
                            let acc_sub = &mut acc_blocks[b * acc_blk_stride + f_start..][..f_len];
                            gemm_f32_fma_16oc_strided_pass(
                                w_sub,
                                panel_k,
                                panel_stride,
                                ic_len,
                                acc_sub,
                            );
                        }
                        tile_off += span_rows * panel_stride;
                    }
                }
            }
            return;
        }
    }

    conv1d_f32_fma_multi_16oc_strided(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        ext,
        in_c,
        kernel,
        stride,
        dilation,
        frames,
        acc_blocks,
        acc_blk_stride,
    );
}

/// Accumulates a strided/dilated 1D convolution across `oc_blocks` packed `[kernel, in_c, 16]`
/// weight blocks using a caller-supplied `panel_scratch` buffer (capped at `131_072` floats =
/// 512 KiB) to hoist full-span `[ic_tile][span_rows][ic_panel_stride]` packing once per
/// `f_panel` when `stride == 1 && kernel > 1 && frames >= 2 && in_c > 256`, preserving exact
/// `(k, ic)` sequential FMA summation order.
///
/// Falls back to [`conv1d_f32_fma_multi_16oc_strided`] for all other shapes.
#[cfg(not(target_arch = "aarch64"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block strided Conv1D entry point mirrors explicit convolution geometry plus caller scratch."
)]
pub fn conv1d_f32_fma_multi_16oc_strided_with_scratch(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    ext: &[f32],
    in_c: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
    panel_scratch: &mut Vec<f32>,
) {
    let _ = panel_scratch;
    conv1d_f32_fma_multi_16oc_strided_portable(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        ext,
        in_c,
        kernel,
        stride,
        dilation,
        frames,
        acc_blocks,
        acc_blk_stride,
    );
}

#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) fn gemm_f32_fma_16oc_ic_panels_portable(
    w_ic_16: &[f32],
    panels: &[f32],
    panel_frames: usize,
    frame_offset: usize,
    in_c: usize,
    frames: usize,
    acc_tile: &mut [[f32; 16]],
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    let Some(end_frame) = frame_offset.checked_add(frames) else {
        return;
    };
    let Some(expected_panels) = ic_panel_total_len(panel_frames, in_c) else {
        return;
    };
    if frames == 0
        || in_c == 0
        || end_frame > panel_frames
        || acc_tile.len() < frames
        || w_ic_16.len() < expected_w
        || panels.len() < expected_panels
    {
        return;
    }
    let w_used = &w_ic_16[..expected_w];
    let acc_used = &mut acc_tile[..frames];
    let mut panel_off = 0_usize;
    for ic_base in (0..in_c).step_by(STRIDED_IC_TILE) {
        let ic_end = (ic_base + STRIDED_IC_TILE).min(in_c);
        let ic_len = ic_end - ic_base;
        let panel_stride = ic_panel_stride(ic_len);
        let tile_elems = panel_frames * panel_stride;
        let w_sub = &w_used[ic_base * 16..ic_end * 16];
        let x_sub = &panels[panel_off + frame_offset * panel_stride..];
        let (w_steps, _) = w_sub.as_chunks::<16>();
        for (f, acc_row) in acc_used.iter_mut().enumerate() {
            let x_row = &x_sub[f * panel_stride..f * panel_stride + ic_len];
            for (ic, w_16) in w_steps.iter().enumerate() {
                let x_val = x_row[ic];
                for (oc, &w_val) in w_16.iter().enumerate() {
                    acc_row[oc] = x_val.mul_add(w_val, acc_row[oc]);
                }
            }
        }
        panel_off += tile_elems;
    }
}

/// Streams a packed `[in_c, 16]` weight tile directly against pre-packed IC-tiled input panels
/// (`[ic_tile][f_local][ic_local]`, `panel_frames` rows per IC tile starting at `frame_offset`)
/// with zero input repacking in exact sequential `ic` FMA order.
///
/// No-ops if `frames == 0`, `in_c == 0`, or any slice/bounds check fails.
#[cfg(target_arch = "aarch64")]
pub fn gemm_f32_fma_16oc_ic_panels(
    w_ic_16: &[f32],
    panels: &[f32],
    panel_frames: usize,
    frame_offset: usize,
    in_c: usize,
    frames: usize,
    acc_tile: &mut [[f32; 16]],
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    let Some(end_frame) = frame_offset.checked_add(frames) else {
        return;
    };
    let Some(expected_panels) = ic_panel_total_len(panel_frames, in_c) else {
        return;
    };
    if frames == 0
        || in_c == 0
        || end_frame > panel_frames
        || acc_tile.len() < frames
        || w_ic_16.len() < expected_w
        || panels.len() < expected_panels
    {
        return;
    }

    let w_used = &w_ic_16[..expected_w];
    let acc_used = &mut acc_tile[..frames];
    let mut panel_off = 0_usize;
    for ic_base in (0..in_c).step_by(STRIDED_IC_TILE) {
        let ic_end = (ic_base + STRIDED_IC_TILE).min(in_c);
        let ic_len = ic_end - ic_base;
        let panel_stride = ic_panel_stride(ic_len);
        let tile_elems = panel_frames * panel_stride;
        let x_sub = &panels[panel_off + frame_offset * panel_stride..panel_off + tile_elems];
        let w_sub = &w_used[ic_base * 16..ic_end * 16];
        gemm_f32_fma_16oc_strided_pass(w_sub, x_sub, panel_stride, ic_len, acc_used);
        panel_off += tile_elems;
    }
}

/// Streams a packed `[in_c, 16]` weight tile directly against pre-packed IC-tiled input panels
/// (`[ic_tile][f_local][ic_local]`, `panel_frames` rows per IC tile starting at `frame_offset`)
/// with zero input repacking in exact sequential `ic` FMA order.
///
/// No-ops if `frames == 0`, `in_c == 0`, or any slice/bounds check fails.
#[cfg(not(target_arch = "aarch64"))]
pub fn gemm_f32_fma_16oc_ic_panels(
    w_ic_16: &[f32],
    panels: &[f32],
    panel_frames: usize,
    frame_offset: usize,
    in_c: usize,
    frames: usize,
    acc_tile: &mut [[f32; 16]],
) {
    gemm_f32_fma_16oc_ic_panels_portable(
        w_ic_16,
        panels,
        panel_frames,
        frame_offset,
        in_c,
        frames,
        acc_tile,
    );
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block IC-panel portable fallback mirrors explicit panel geometry."
)]
pub(crate) fn gemm_f32_fma_multi_16oc_ic_panels_portable(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    panels: &[f32],
    panel_frames: usize,
    frame_offset: usize,
    in_c: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    let Some(last_w_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(w_blk_stride))
    else {
        return;
    };
    let Some(needed_w) = last_w_off.checked_add(expected_w) else {
        return;
    };
    let Some(end_frame) = frame_offset.checked_add(frames) else {
        return;
    };
    let Some(expected_panels) = ic_panel_total_len(panel_frames, in_c) else {
        return;
    };
    let Some(last_acc_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(acc_blk_stride))
    else {
        return;
    };
    let Some(needed_acc) = last_acc_off.checked_add(frames) else {
        return;
    };
    if frames == 0
        || in_c == 0
        || w_blk_stride < expected_w
        || acc_blk_stride < frames
        || end_frame > panel_frames
        || w_blocks.len() < needed_w
        || panels.len() < expected_panels
        || acc_blocks.len() < needed_acc
    {
        return;
    }

    for b in 0..oc_blocks {
        let w_blk = &w_blocks[b * w_blk_stride..b * w_blk_stride + expected_w];
        let acc_blk = &mut acc_blocks[b * acc_blk_stride..b * acc_blk_stride + frames];
        gemm_f32_fma_16oc_ic_panels_portable(
            w_blk,
            panels,
            panel_frames,
            frame_offset,
            in_c,
            frames,
            acc_blk,
        );
    }
}

/// Streams `oc_blocks` packed `[in_c, 16]` weight blocks (spaced by `w_blk_stride` elements)
/// against pre-packed IC-tiled input panels (`[ic_tile][f_local][ic_local]`, `panel_frames`
/// rows per IC tile starting at `frame_offset`), outer-tiling `f_sub` by `20` and `ic_base` by
/// `256` and sweeping all `oc_blocks` against each L1D-resident `(f_len <= 20, ic_len <= 256)`
/// sub-panel in exact sequential `ic` FMA order.
///
/// Accumulates into `acc_blocks[b * acc_blk_stride .. b * acc_blk_stride + frames]` for
/// `b in 0..oc_blocks`. No-ops if `oc_blocks == 0`, `frames == 0`, `in_c == 0`, or any
/// slice/bounds check fails.
#[cfg(target_arch = "aarch64")]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block IC-panel GEMM entry point mirrors explicit panel geometry."
)]
pub fn gemm_f32_fma_multi_16oc_ic_panels(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    panels: &[f32],
    panel_frames: usize,
    frame_offset: usize,
    in_c: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    let Some(expected_w) = in_c.checked_mul(16) else {
        return;
    };
    let Some(last_w_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(w_blk_stride))
    else {
        return;
    };
    let Some(needed_w) = last_w_off.checked_add(expected_w) else {
        return;
    };
    let Some(end_frame) = frame_offset.checked_add(frames) else {
        return;
    };
    let Some(expected_panels) = ic_panel_total_len(panel_frames, in_c) else {
        return;
    };
    let Some(last_acc_off) = oc_blocks
        .checked_sub(1)
        .and_then(|last| last.checked_mul(acc_blk_stride))
    else {
        return;
    };
    let Some(needed_acc) = last_acc_off.checked_add(frames) else {
        return;
    };
    if frames == 0
        || in_c == 0
        || w_blk_stride < expected_w
        || acc_blk_stride < frames
        || end_frame > panel_frames
        || w_blocks.len() < needed_w
        || panels.len() < expected_panels
        || acc_blocks.len() < needed_acc
    {
        return;
    }

    for f_sub in (0..frames).step_by(STRIDED_F_PANEL) {
        let f_len = (frames - f_sub).min(STRIDED_F_PANEL);
        let mut panel_off = 0_usize;
        for ic_base in (0..in_c).step_by(STRIDED_IC_TILE) {
            let ic_end = (ic_base + STRIDED_IC_TILE).min(in_c);
            let ic_len = ic_end - ic_base;
            let panel_stride = ic_panel_stride(ic_len);
            let tile_elems = panel_frames * panel_stride;
            let x_sub =
                &panels[panel_off + (frame_offset + f_sub) * panel_stride..panel_off + tile_elems];
            for b in 0..oc_blocks {
                let w_sub = &w_blocks[b * w_blk_stride + ic_base * 16..][..ic_len * 16];
                let acc_sub = &mut acc_blocks[b * acc_blk_stride + f_sub..][..f_len];
                gemm_f32_fma_16oc_strided_pass(w_sub, x_sub, panel_stride, ic_len, acc_sub);
            }
            panel_off += tile_elems;
        }
    }
}

/// Streams `oc_blocks` packed `[in_c, 16]` weight blocks (spaced by `w_blk_stride` elements)
/// against pre-packed IC-tiled input panels (`[ic_tile][f_local][ic_local]`, `panel_frames`
/// rows per IC tile starting at `frame_offset`), outer-tiling `f_sub` by `20` and `ic_base` by
/// `256` and sweeping all `oc_blocks` against each L1D-resident `(f_len <= 20, ic_len <= 256)`
/// sub-panel in exact sequential `ic` FMA order.
///
/// Accumulates into `acc_blocks[b * acc_blk_stride .. b * acc_blk_stride + frames]` for
/// `b in 0..oc_blocks`. No-ops if `oc_blocks == 0`, `frames == 0`, `in_c == 0`, or any
/// slice/bounds check fails.
#[cfg(not(target_arch = "aarch64"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-block IC-panel GEMM entry point mirrors explicit panel geometry."
)]
pub fn gemm_f32_fma_multi_16oc_ic_panels(
    w_blocks: &[f32],
    oc_blocks: usize,
    w_blk_stride: usize,
    panels: &[f32],
    panel_frames: usize,
    frame_offset: usize,
    in_c: usize,
    frames: usize,
    acc_blocks: &mut [[f32; 16]],
    acc_blk_stride: usize,
) {
    gemm_f32_fma_multi_16oc_ic_panels_portable(
        w_blocks,
        oc_blocks,
        w_blk_stride,
        panels,
        panel_frames,
        frame_offset,
        in_c,
        frames,
        acc_blocks,
        acc_blk_stride,
    );
}

/// Disjoint mutable column band over `rows` rows spaced by `row_stride` elements
/// in a row-major `[total_rows, out_c]` buffer.
pub struct TimeFirstBand<'a> {
    ptr: *mut f32,
    col_start: usize,
    col_len: usize,
    rows: usize,
    row_stride: usize,
    _marker: core::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: Each `TimeFirstBand` owns an exclusive non-overlapping `(row_set, col_range)` region
// validated at construction, so sending distinct bands across worker threads introduces no data race.
unsafe impl Send for TimeFirstBand<'_> {}

impl<'a> TimeFirstBand<'a> {
    /// Wraps an exclusive strided slice view `[row * row_stride + col_start ..][..col_len]`
    /// for `row in 0..rows`.
    #[must_use]
    pub fn from_slice_strided(
        buf: &'a mut [f32],
        rows: usize,
        row_stride: usize,
        col_start: usize,
        col_len: usize,
    ) -> Option<Self> {
        let col_end = col_start.checked_add(col_len)?;
        if rows == 0 || col_len == 0 || row_stride < col_end {
            return None;
        }
        let last_row_off = rows.checked_sub(1)?.checked_mul(row_stride)?;
        let needed = last_row_off.checked_add(col_end)?;
        if needed > buf.len() {
            return None;
        }
        // SAFETY: `col_start < needed <= buf.len()` stays within `buf` for all `0..rows` and `0..col_len`.
        let ptr = unsafe { buf.as_mut_ptr().add(col_start) };
        Some(Self {
            ptr,
            col_start,
            col_len,
            rows,
            row_stride,
            _marker: core::marker::PhantomData,
        })
    }

    /// Starting output channel column owned by this band.
    #[must_use]
    pub const fn col_start(&self) -> usize {
        self.col_start
    }

    /// Number of contiguous output channel columns owned by this band.
    #[must_use]
    pub const fn col_len(&self) -> usize {
        self.col_len
    }

    /// Number of rows accessible through this band.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns a mutable slice over this band's `col_len` columns at `row`, or `None` if `row >= rows`.
    #[inline]
    pub fn row_mut(&mut self, row: usize) -> Option<&mut [f32]> {
        if row >= self.rows {
            return None;
        }
        let off = row * self.row_stride;
        // SAFETY: `row < self.rows` ensures `off + self.col_len` lies within the validated band region.
        let row_ptr = unsafe { self.ptr.add(off) };
        // SAFETY: `&mut self` guarantees exclusive mutable access for the returned slice lifetime.
        Some(unsafe { core::slice::from_raw_parts_mut(row_ptr, self.col_len) })
    }
}

/// Splits a row-major `[frames, out_c]` buffer into disjoint column bands of width `band_width`
/// (with the trailing band holding `out_c % band_width` if non-zero).
///
/// Returns `None` if any dimension is `0` or `out.len() != frames * out_c`.
pub fn split_time_first_bands(
    out: &mut [f32],
    frames: usize,
    out_c: usize,
    band_width: usize,
) -> Option<Vec<TimeFirstBand<'_>>> {
    if frames == 0 || out_c == 0 || band_width == 0 {
        return None;
    }
    let expected = frames.checked_mul(out_c)?;
    if out.len() != expected {
        return None;
    }
    let band_count = out_c.div_ceil(band_width);
    let base_ptr = out.as_mut_ptr();
    let mut bands = Vec::with_capacity(band_count);
    for b in 0..band_count {
        let col_start = b * band_width;
        let col_len = band_width.min(out_c - col_start);
        // SAFETY: `col_start < out_c <= out.len()` (`frames >= 1`) and column ranges `[col_start..col_start + col_len)` are pairwise disjoint.
        let ptr = unsafe { base_ptr.add(col_start) };
        bands.push(TimeFirstBand {
            ptr,
            col_start,
            col_len,
            rows: frames,
            row_stride: out_c,
            _marker: core::marker::PhantomData,
        });
    }
    Some(bands)
}

/// Splits a row-major `[total_frames, out_c]` transposed-convolution buffer into disjoint
/// `(phase, TimeFirstBand)` tiles across `phase in 0..stride` and `band_width`-wide column bands.
///
/// Returns `None` if dimensions are invalid or any phase writes past `total_frames`.
pub fn split_phase_time_first_bands(
    out: &mut [f32],
    total_frames: usize,
    out_c: usize,
    stride: usize,
    kernel: usize,
    frames: usize,
    band_width: usize,
) -> Option<Vec<(usize, TimeFirstBand<'_>)>> {
    if total_frames == 0
        || out_c == 0
        || stride == 0
        || kernel < stride
        || frames == 0
        || band_width == 0
    {
        return None;
    }
    let expected = total_frames.checked_mul(out_c)?;
    if out.len() != expected {
        return None;
    }
    let row_stride = stride.checked_mul(out_c)?;
    let oc_blocks = out_c.div_ceil(band_width);
    let total_bands = stride.checked_mul(oc_blocks)?;
    let base_ptr = out.as_mut_ptr();
    let mut bands = Vec::with_capacity(total_bands);
    for phase in 0..stride {
        let n_taps = (kernel - phase).div_ceil(stride);
        let q_count = frames.checked_add(n_taps - 1)?;
        let max_y = q_count
            .checked_sub(1)?
            .checked_mul(stride)?
            .checked_add(phase)?;
        if max_y >= total_frames {
            return None;
        }
        let phase_off = phase.checked_mul(out_c)?;
        for oc_blk in 0..oc_blocks {
            let col_start = oc_blk * band_width;
            let col_len = band_width.min(out_c - col_start);
            let off = phase_off + col_start;
            // SAFETY: Distinct `(phase, oc_blk)` pairs own disjoint `(y % stride == phase, col_start..col_start+col_len)` elements,
            // and `max_y < total_frames` guarantees every row stays within `out`.
            let ptr = unsafe { base_ptr.add(off) };
            bands.push((
                phase,
                TimeFirstBand {
                    ptr,
                    col_start,
                    col_len,
                    rows: q_count,
                    row_stride,
                    _marker: core::marker::PhantomData,
                },
            ));
        }
    }
    Some(bands)
}

#[cfg(any(not(target_arch = "aarch64"), test))]
pub(crate) fn scatter_16oc_time_first_portable(
    acc_tile: &[[f32; 16]],
    bias: Option<&[f32]>,
    residual: Option<&[f32]>,
    residual_stride: usize,
    residual_col: usize,
    start_row: usize,
    band: &mut TimeFirstBand<'_>,
) {
    if acc_tile.is_empty()
        || band.col_len != 16
        || start_row
            .checked_add(acc_tile.len())
            .is_none_or(|end| end > band.rows)
        || bias.is_some_and(|b| b.len() < 16)
    {
        return;
    }
    if let Some(res) = residual {
        let Some(res_col_end) = residual_col.checked_add(16) else {
            return;
        };
        if residual_stride < res_col_end {
            return;
        }
        let Some(needed_res) = (start_row + acc_tile.len() - 1)
            .checked_mul(residual_stride)
            .and_then(|base| base.checked_add(res_col_end))
        else {
            return;
        };
        if res.len() < needed_res {
            return;
        }
    }

    for (df, acc_row) in acc_tile.iter().enumerate() {
        let row = start_row + df;
        let Some(dst) = band.row_mut(row) else {
            return;
        };
        match (bias, residual) {
            (Some(b), Some(res)) => {
                let res_row = &res[row * residual_stride + residual_col..][..16];
                for oc in 0..16 {
                    dst[oc] = (acc_row[oc] + b[oc]) + res_row[oc];
                }
            }
            (Some(b), None) => {
                for oc in 0..16 {
                    dst[oc] = acc_row[oc] + b[oc];
                }
            }
            (None, Some(res)) => {
                let res_row = &res[row * residual_stride + residual_col..][..16];
                for oc in 0..16 {
                    dst[oc] = acc_row[oc] + res_row[oc];
                }
            }
            (None, None) => {
                dst.copy_from_slice(acc_row);
            }
        }
    }
}

/// Scatters `acc_tile` (`[f_len, 16]`) directly into disjoint 16-column rows `start_row..start_row + f_len`
/// of `band`, adding optional `bias[..16]` and optional time-first `residual` (`[frames, residual_stride]`)
/// in exact `(acc + bias) + residual` order.
///
/// No-ops if `acc_tile` is empty, `band.col_len() != 16`, or any slice/bounds check fails.
#[cfg(target_arch = "aarch64")]
pub fn scatter_16oc_time_first(
    acc_tile: &[[f32; 16]],
    bias: Option<&[f32]>,
    residual: Option<&[f32]>,
    residual_stride: usize,
    residual_col: usize,
    start_row: usize,
    band: &mut TimeFirstBand<'_>,
) {
    if acc_tile.is_empty()
        || band.col_len != 16
        || start_row
            .checked_add(acc_tile.len())
            .is_none_or(|end| end > band.rows)
        || bias.is_some_and(|b| b.len() < 16)
    {
        return;
    }
    if let Some(res) = residual {
        let Some(res_col_end) = residual_col.checked_add(16) else {
            return;
        };
        if residual_stride < res_col_end {
            return;
        }
        let Some(needed_res) = (start_row + acc_tile.len() - 1)
            .checked_mul(residual_stride)
            .and_then(|base| base.checked_add(res_col_end))
        else {
            return;
        };
        if res.len() < needed_res {
            return;
        }
    }

    let bv = bias.map(|b| {
        let (bq, _) = b[..16].as_chunks::<4>();
        [
            load_f32x4(&bq[0]),
            load_f32x4(&bq[1]),
            load_f32x4(&bq[2]),
            load_f32x4(&bq[3]),
        ]
    });

    for (df, acc_row) in acc_tile.iter().enumerate() {
        let row = start_row + df;
        let (aq, _) = acc_row.as_chunks::<4>();
        let mut v0 = load_f32x4(&aq[0]);
        let mut v1 = load_f32x4(&aq[1]);
        let mut v2 = load_f32x4(&aq[2]);
        let mut v3 = load_f32x4(&aq[3]);
        if let Some(b) = bv {
            v0 = add_f32x4(v0, b[0]);
            v1 = add_f32x4(v1, b[1]);
            v2 = add_f32x4(v2, b[2]);
            v3 = add_f32x4(v3, b[3]);
        }
        if let Some(res) = residual {
            let (rq, _) = res[row * residual_stride + residual_col..][..16].as_chunks::<4>();
            v0 = add_f32x4(v0, load_f32x4(&rq[0]));
            v1 = add_f32x4(v1, load_f32x4(&rq[1]));
            v2 = add_f32x4(v2, load_f32x4(&rq[2]));
            v3 = add_f32x4(v3, load_f32x4(&rq[3]));
        }
        let Some(dst) = band.row_mut(row) else {
            return;
        };
        let (dq, _) = dst.as_chunks_mut::<4>();
        store_f32x4(v0, &mut dq[0]);
        store_f32x4(v1, &mut dq[1]);
        store_f32x4(v2, &mut dq[2]);
        store_f32x4(v3, &mut dq[3]);
    }
}

/// Scatters `acc_tile` (`[f_len, 16]`) directly into disjoint 16-column rows `start_row..start_row + f_len`
/// of `band`, adding optional `bias[..16]` and optional time-first `residual` (`[frames, residual_stride]`)
/// in exact `(acc + bias) + residual` order.
///
/// No-ops if `acc_tile` is empty, `band.col_len() != 16`, or any slice/bounds check fails.
#[cfg(not(target_arch = "aarch64"))]
pub fn scatter_16oc_time_first(
    acc_tile: &[[f32; 16]],
    bias: Option<&[f32]>,
    residual: Option<&[f32]>,
    residual_stride: usize,
    residual_col: usize,
    start_row: usize,
    band: &mut TimeFirstBand<'_>,
) {
    scatter_16oc_time_first_portable(
        acc_tile,
        bias,
        residual,
        residual_stride,
        residual_col,
        start_row,
        band,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_edge_f32(len: usize, seed: usize) -> Vec<f32> {
        const EDGE: [u32; 8] = [
            0x0000_0000, // +0.0
            0x8000_0000, // -0.0
            0x3eaa_aaab, // 1/3
            0xbeaa_aaab, // -1/3
            0x3f80_0001, // 1 + eps
            0xbf80_0003, // -(1 + 3*eps)
            0x3b80_0000, // 2^-8
            0xc049_0fdb, // -pi
        ];
        (0..len)
            .map(|i| {
                if (seed + i) % 7 == 0 {
                    f32::from_bits(EDGE[(seed * 5 + i * 3) % EDGE.len()])
                } else {
                    let v = i16::try_from((seed * 19 + i * 31) % 251).unwrap_or(0) - 125;
                    f32::from(v) * 0.03125
                }
            })
            .collect()
    }

    #[test]
    fn strided_5f_ic256_and_4k_vipt_panel_match_portable_bit_exact() {
        // Cover in_c = 1024 (4KB frame stride), 768, 384, k = 7, stride > 1, and odd/even frames 1..=125.
        const IN_CS: [usize; 3] = [384, 768, 1024];
        const FRAMES_SWEEP: [usize; 17] = [
            1, 2, 3, 4, 5, 6, 7, 10, 11, 19, 20, 21, 59, 60, 61, 120, 125,
        ];

        for (c_idx, &in_c) in IN_CS.iter().enumerate() {
            for &frames in &FRAMES_SWEEP {
                let seed = c_idx * 97 + frames * 13 + 7;
                let w_gemm = make_edge_f32(in_c * 16, seed + 1);
                let x_stride = if frames % 2 == 0 { in_c } else { in_c + 4 };
                let x_gemm = make_edge_f32((frames - 1) * x_stride + in_c, seed + 2);
                let init: Vec<[f32; 16]> = (0..frames)
                    .map(|f| {
                        let v = make_edge_f32(16, seed + 100 + f);
                        std::array::from_fn(|oc| v[oc])
                    })
                    .collect();
                let mut acc_nat = init.clone();
                let mut acc_prt = init.clone();
                gemm_f32_fma_16oc_strided(&w_gemm, &x_gemm, x_stride, in_c, frames, &mut acc_nat);
                gemm_f32_fma_16oc_strided_portable(
                    &w_gemm,
                    &x_gemm,
                    x_stride,
                    in_c,
                    frames,
                    &mut acc_prt,
                );
                for f in 0..frames {
                    assert_eq!(
                        acc_nat[f].map(f32::to_bits),
                        acc_prt[f].map(f32::to_bits),
                        "gemm 0-ULP mismatch in_c={in_c} x_stride={x_stride} frames={frames} f={f}"
                    );
                }

                let kernel = 7_usize;
                for stride in [1_usize, 2, 3] {
                    let dilation = if stride == 1 { 3 } else { 1 };
                    let w_conv = make_edge_f32(kernel * in_c * 16, seed + stride * 17);
                    let ext_frames = (frames - 1) * stride + (kernel - 1) * dilation + 1;
                    let ext = make_edge_f32(ext_frames * in_c, seed + stride * 31);
                    let mut conv_nat = init.clone();
                    let mut conv_prt = init.clone();
                    conv1d_f32_fma_16oc_strided(
                        &w_conv,
                        &ext,
                        in_c,
                        kernel,
                        stride,
                        dilation,
                        frames,
                        &mut conv_nat,
                    );
                    conv1d_f32_fma_16oc_strided_portable(
                        &w_conv,
                        &ext,
                        in_c,
                        kernel,
                        stride,
                        dilation,
                        frames,
                        &mut conv_prt,
                    );
                    for f in 0..frames {
                        assert_eq!(
                            conv_nat[f].map(f32::to_bits),
                            conv_prt[f].map(f32::to_bits),
                            "conv1d 0-ULP mismatch in_c={in_c} k={kernel} s={stride} d={dilation} frames={frames} f={f}"
                        );
                    }
                }
            }
        }

        // Full 1..=125 frame parity sweep at in_c = 1024 (exact 4096 B stride), k = 7, s = 1.
        let in_c = 1024_usize;
        let kernel = 7_usize;
        let w = make_edge_f32(kernel * in_c * 16, 4096);
        let ext = make_edge_f32((125 + kernel - 1) * in_c, 8192);
        for frames in 1_usize..=125 {
            let init: Vec<[f32; 16]> = (0..frames)
                .map(|f| {
                    let v = make_edge_f32(16, 500 + f);
                    std::array::from_fn(|oc| v[oc])
                })
                .collect();
            let mut acc_nat = init.clone();
            let mut acc_prt = init;
            conv1d_f32_fma_16oc_strided(&w, &ext, in_c, kernel, 1, 1, frames, &mut acc_nat);
            conv1d_f32_fma_16oc_strided_portable(
                &w,
                &ext,
                in_c,
                kernel,
                1,
                1,
                frames,
                &mut acc_prt,
            );
            for f in 0..frames {
                assert_eq!(
                    acc_nat[f].map(f32::to_bits),
                    acc_prt[f].map(f32::to_bits),
                    "4KB VIPT sweep 0-ULP mismatch frames={frames} f={f}"
                );
            }
        }
    }

    #[test]
    fn time_first_band_scatter_non_multiple_of_16_matches_portable_bit_exact()
    -> Result<(), &'static str> {
        // Non-multiple-of-16 out_c (e.g., 37, 53) and multi-phase strided bands.
        for (out_c, frames) in [(37_usize, 13_usize), (53, 29)] {
            let mut out_nat = vec![0.0_f32; frames * out_c];
            let mut out_prt = vec![0.0_f32; frames * out_c];
            let bias = make_edge_f32(out_c, out_c + 3);
            let residual = make_edge_f32(frames * out_c, frames + 7);
            let acc_rows: Vec<[f32; 16]> = (0..frames)
                .map(|f| {
                    let v = make_edge_f32(16, f * 11 + 5);
                    std::array::from_fn(|oc| v[oc])
                })
                .collect();

            {
                let mut bands_nat = split_time_first_bands(&mut out_nat, frames, out_c, 16)
                    .ok_or("valid time-first bands")?;
                let mut bands_prt = split_time_first_bands(&mut out_prt, frames, out_c, 16)
                    .ok_or("valid time-first bands")?;
                assert_eq!(bands_nat.len(), out_c.div_ceil(16));
                for (nat, prt) in bands_nat.iter_mut().zip(bands_prt.iter_mut()) {
                    let oc_base = nat.col_start();
                    let lane_w = nat.col_len();
                    if lane_w == 16 {
                        scatter_16oc_time_first(
                            &acc_rows,
                            Some(&bias[oc_base..oc_base + 16]),
                            Some(&residual),
                            out_c,
                            oc_base,
                            0,
                            nat,
                        );
                        scatter_16oc_time_first_portable(
                            &acc_rows,
                            Some(&bias[oc_base..oc_base + 16]),
                            Some(&residual),
                            out_c,
                            oc_base,
                            0,
                            prt,
                        );
                    } else {
                        for (f, acc_row) in acc_rows.iter().enumerate() {
                            let dst_nat = nat.row_mut(f).ok_or("valid row")?;
                            let dst_prt = prt.row_mut(f).ok_or("valid row")?;
                            for lane in 0..lane_w {
                                let v = (acc_row[lane] + bias[oc_base + lane])
                                    + residual[f * out_c + oc_base + lane];
                                dst_nat[lane] = v;
                                dst_prt[lane] = v;
                            }
                        }
                    }
                }
            }
            assert_eq!(
                out_nat
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                out_prt
                    .iter()
                    .copied()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                "non-16-aligned TimeFirstBand scatter mismatch out_c={out_c} frames={frames}"
            );
        }

        // Phase-strided bands (stride = 3, kernel = 7, out_c = 23, frames = 5 -> raw_frames = 19).
        let (out_c, stride, kernel, frames) = (23_usize, 3_usize, 7_usize, 5_usize);
        let raw_frames = frames * stride + (kernel - stride);
        let mut raw_nat = vec![0.0_f32; raw_frames * out_c];
        let mut raw_prt = vec![0.0_f32; raw_frames * out_c];
        {
            let mut phase_bands = split_phase_time_first_bands(
                &mut raw_nat,
                raw_frames,
                out_c,
                stride,
                kernel,
                frames,
                16,
            )
            .ok_or("valid phase bands")?;
            for (phase, band) in &mut phase_bands {
                let oc_base = band.col_start();
                let lane_w = band.col_len();
                for q in 0..band.rows() {
                    let row = band.row_mut(q).ok_or("valid q row")?;
                    for (lane, slot) in row.iter_mut().enumerate() {
                        let y = q * stride + *phase;
                        let oc = oc_base + lane;
                        let v = f32::from(u16::try_from(y * out_c + oc).unwrap_or(0));
                        *slot = v;
                        raw_prt[y * out_c + oc] = v;
                    }
                    assert_eq!(row.len(), lane_w);
                }
            }
        }
        assert_eq!(
            raw_nat
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            raw_prt
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
        );
        Ok(())
    }

    #[test]
    fn multi_tap_dac_blocks_2_3_and_k_tile_match_portable_bit_exact() {
        // DAC Blocks 2 & 3 (in_c = 192, 96; k = 7; dilations = 1, 3, 9) plus k_in_c > 1344
        // unpacked k-tiled configs (in_c = 224, k = 7; in_c = 192, k = 11) and odd frame tails 1..=25.
        const CONFIGS: [(usize, usize, usize); 5] = [
            (96, 7, 1),
            (192, 7, 1),
            (96, 7, 9),
            (224, 7, 1),
            (192, 11, 3),
        ];
        for (cfg_idx, &(in_c, kernel, dilation)) in CONFIGS.iter().enumerate() {
            for frames in (1_usize..=25).chain([60_usize, 120]) {
                let seed = cfg_idx * 179 + frames * 23 + 11;
                let w = make_edge_f32(kernel * in_c * 16, seed + 1);
                let ext_frames = (frames - 1) + (kernel - 1) * dilation + 1;
                let ext = make_edge_f32(ext_frames * in_c, seed + 29);
                let init: Vec<[f32; 16]> = (0..frames)
                    .map(|f| {
                        let v = make_edge_f32(16, seed + 300 + f);
                        std::array::from_fn(|oc| v[oc])
                    })
                    .collect();
                let mut acc_nat = init.clone();
                let mut acc_prt = init;
                conv1d_f32_fma_16oc_strided(
                    &w,
                    &ext,
                    in_c,
                    kernel,
                    1,
                    dilation,
                    frames,
                    &mut acc_nat,
                );
                conv1d_f32_fma_16oc_strided_portable(
                    &w,
                    &ext,
                    in_c,
                    kernel,
                    1,
                    dilation,
                    frames,
                    &mut acc_prt,
                );
                for f in 0..frames {
                    assert_eq!(
                        acc_nat[f].map(f32::to_bits),
                        acc_prt[f].map(f32::to_bits),
                        "multi-tap 0-ULP mismatch in_c={in_c} k={kernel} d={dilation} frames={frames} f={f}"
                    );
                }
            }
        }
    }

    #[test]
    fn multi_16oc_strided_gemm_and_conv1d_match_portable_bit_exact() {
        const IN_CS: [usize; 8] = [1, 17, 96, 128, 192, 256, 384, 512];
        const OC_BLOCKS: [usize; 4] = [1, 2, 5, 17];
        const FRAMES_LIST: [usize; 12] = [1, 2, 3, 4, 5, 6, 7, 13, 19, 20, 21, 25];

        for (c_idx, &in_c) in IN_CS.iter().enumerate() {
            for (b_idx, &oc_blocks) in OC_BLOCKS.iter().enumerate() {
                for &frames in &FRAMES_LIST {
                    let seed = c_idx * 211 + b_idx * 53 + frames * 17 + 3;
                    let w_stride = in_c * 16 + if b_idx % 2 == 1 { 16 } else { 0 };
                    let w_len = (oc_blocks - 1) * w_stride + in_c * 16;
                    let w_blocks = make_edge_f32(w_len, seed + 1);
                    let x_stride = in_c + if (c_idx + frames) % 2 == 1 { 7 } else { 0 };
                    let x_base = make_edge_f32((frames - 1) * x_stride + in_c, seed + 13);
                    let acc_stride = frames + if b_idx % 2 == 1 { 3 } else { 0 };
                    let acc_total = (oc_blocks - 1) * acc_stride + frames;
                    let init: Vec<[f32; 16]> = (0..acc_total)
                        .map(|i| {
                            let v = make_edge_f32(16, seed + 500 + i);
                            std::array::from_fn(|oc| v[oc])
                        })
                        .collect();
                    let mut acc_nat = init.clone();
                    let mut acc_prt = init;
                    gemm_f32_fma_multi_16oc_strided(
                        &w_blocks,
                        oc_blocks,
                        w_stride,
                        &x_base,
                        x_stride,
                        in_c,
                        frames,
                        &mut acc_nat,
                        acc_stride,
                    );
                    gemm_f32_fma_multi_16oc_strided_portable(
                        &w_blocks,
                        oc_blocks,
                        w_stride,
                        &x_base,
                        x_stride,
                        in_c,
                        frames,
                        &mut acc_prt,
                        acc_stride,
                    );
                    for b in 0..oc_blocks {
                        for f in 0..frames {
                            let idx = b * acc_stride + f;
                            assert_eq!(
                                acc_nat[idx].map(f32::to_bits),
                                acc_prt[idx].map(f32::to_bits),
                                "multi_gemm 0-ULP mismatch in_c={in_c} oc_blocks={oc_blocks} frames={frames} b={b} f={f}"
                            );
                        }
                    }
                }
            }
        }

        // Sweep conv1d_f32_fma_multi_16oc_strided across odd frame tails 1..=25, Block 0..3 widths, and stride > 1.
        for frames in 1_usize..=25 {
            let in_c = [96_usize, 128, 192, 256, 512][frames % 5];
            let oc_blocks = [2_usize, 4, 8][frames % 3];
            let kernel = [3_usize, 7][frames % 2];
            let stride = [1_usize, 2][frames % 2];
            let dilation = [1_usize, 3, 9][frames % 3];
            let seed = frames * 97 + in_c * 7 + oc_blocks * 19;
            let k_in_c = kernel * in_c;
            let w_stride = k_in_c * 16 + if frames % 2 == 1 { 32 } else { 0 };
            let w_len = (oc_blocks - 1) * w_stride + k_in_c * 16;
            let w_blocks = make_edge_f32(w_len, seed + 2);
            let ext_frames = (frames - 1) * stride + (kernel - 1) * dilation + 1;
            let ext = make_edge_f32(ext_frames * in_c, seed + 37);
            let acc_stride = frames + (frames % 3);
            let acc_total = (oc_blocks - 1) * acc_stride + frames;
            let init: Vec<[f32; 16]> = (0..acc_total)
                .map(|i| {
                    let v = make_edge_f32(16, seed + 700 + i);
                    std::array::from_fn(|oc| v[oc])
                })
                .collect();
            let mut acc_nat = init.clone();
            let mut acc_prt = init;
            conv1d_f32_fma_multi_16oc_strided(
                &w_blocks,
                oc_blocks,
                w_stride,
                &ext,
                in_c,
                kernel,
                stride,
                dilation,
                frames,
                &mut acc_nat,
                acc_stride,
            );
            conv1d_f32_fma_multi_16oc_strided_portable(
                &w_blocks,
                oc_blocks,
                w_stride,
                &ext,
                in_c,
                kernel,
                stride,
                dilation,
                frames,
                &mut acc_prt,
                acc_stride,
            );
            for b in 0..oc_blocks {
                for f in 0..frames {
                    let idx = b * acc_stride + f;
                    assert_eq!(
                        acc_nat[idx].map(f32::to_bits),
                        acc_prt[idx].map(f32::to_bits),
                        "multi_conv1d 0-ULP mismatch in_c={in_c} oc_blocks={oc_blocks} k={kernel} s={stride} d={dilation} frames={frames} b={b} f={f}"
                    );
                }
            }
        }

        // Invalid bounds must no-op safely.
        let mut guard = [[4.5_f32; 16]; 4];
        let w = make_edge_f32(2 * 32 * 16, 7);
        let x = make_edge_f32(4 * 32, 9);
        gemm_f32_fma_multi_16oc_strided(&w, 0, 32 * 16, &x, 32, 32, 2, &mut guard, 2);
        gemm_f32_fma_multi_16oc_strided(&w, 2, 32 * 16 - 1, &x, 32, 32, 2, &mut guard, 2);
        gemm_f32_fma_multi_16oc_strided(&w, 2, 32 * 16, &x, 32, 32, 2, &mut guard, 1);
        conv1d_f32_fma_multi_16oc_strided(&w, 0, 32 * 16, &x, 32, 1, 1, 1, 2, &mut guard, 2);
        conv1d_f32_fma_multi_16oc_strided(&w, 2, 32 * 16, &x, 32, 0, 1, 1, 2, &mut guard, 2);
        assert_eq!(
            guard.map(|r| r.map(f32::to_bits)),
            [[4.5_f32.to_bits(); 16]; 4]
        );
    }

    #[test]
    fn gemm_f32_fma_16oc_ic_panels_matches_portable_and_strided_bit_exact()
    -> Result<(), &'static str> {
        const IN_CS: [usize; 8] = [9, 96, 128, 192, 256, 384, 512, 1024];
        const FRAMES_LIST: [usize; 14] = [1, 2, 3, 4, 5, 6, 7, 11, 19, 20, 21, 25, 60, 120];

        for (c_idx, &in_c) in IN_CS.iter().enumerate() {
            for &frames in &FRAMES_LIST {
                let frame_offset = (c_idx + frames) % 3;
                let panel_frames = frames + frame_offset + 1;
                let seed = c_idx * 163 + frames * 29 + 5;
                let w = make_edge_f32(in_c * 16, seed + 1);
                let x_stride = in_c + if frames % 2 == 1 { 5 } else { 0 };
                let x_src = make_edge_f32((panel_frames - 1) * x_stride + in_c, seed + 11);
                let panel_len = ic_panel_total_len(panel_frames, in_c).ok_or("panel len")?;
                let mut panels = vec![-999.0_f32; panel_len];
                let written = pack_ic_panels(&x_src, x_stride, in_c, panel_frames, &mut panels)
                    .ok_or("pack_ic_panels")?;
                assert_eq!(written, panel_len);

                let init: Vec<[f32; 16]> = (0..frames)
                    .map(|f| {
                        let v = make_edge_f32(16, seed + 400 + f);
                        std::array::from_fn(|oc| v[oc])
                    })
                    .collect();
                let mut acc_nat = init.clone();
                let mut acc_prt = init.clone();
                let mut acc_str = init;

                gemm_f32_fma_16oc_ic_panels(
                    &w,
                    &panels,
                    panel_frames,
                    frame_offset,
                    in_c,
                    frames,
                    &mut acc_nat,
                );
                gemm_f32_fma_16oc_ic_panels_portable(
                    &w,
                    &panels,
                    panel_frames,
                    frame_offset,
                    in_c,
                    frames,
                    &mut acc_prt,
                );
                gemm_f32_fma_16oc_strided_portable(
                    &w,
                    &x_src[frame_offset * x_stride..],
                    x_stride,
                    in_c,
                    frames,
                    &mut acc_str,
                );
                for f in 0..frames {
                    assert_eq!(
                        acc_nat[f].map(f32::to_bits),
                        acc_prt[f].map(f32::to_bits),
                        "ic_panels vs portable 0-ULP mismatch in_c={in_c} frames={frames} f={f}"
                    );
                    assert_eq!(
                        acc_nat[f].map(f32::to_bits),
                        acc_str[f].map(f32::to_bits),
                        "ic_panels vs strided 0-ULP mismatch in_c={in_c} frames={frames} f={f}"
                    );
                }
            }
        }

        // Invalid / overflow bounds must no-op safely.
        let w = make_edge_f32(128 * 16, 17);
        let panel_len = ic_panel_total_len(5, 128).ok_or("panel len")?;
        let panels = vec![1.0_f32; panel_len];
        let mut guard = [[6.25_f32; 16]; 3];
        gemm_f32_fma_16oc_ic_panels(&w, &panels, 5, 3, 128, 3, &mut guard);
        gemm_f32_fma_16oc_ic_panels(&w, &panels[..panel_len - 1], 5, 0, 128, 3, &mut guard);
        gemm_f32_fma_16oc_ic_panels(&w[..w.len() - 1], &panels, 5, 0, 128, 3, &mut guard);
        gemm_f32_fma_16oc_ic_panels(&w, &panels, 5, 0, 128, 0, &mut guard);
        gemm_f32_fma_16oc_ic_panels(&w, &panels, 5, 0, 0, 3, &mut guard);
        assert_eq!(
            guard.map(|r| r.map(f32::to_bits)),
            [[6.25_f32.to_bits(); 16]; 3]
        );
        Ok(())
    }

    #[test]
    fn gemm_f32_fma_multi_16oc_ic_panels_matches_portable_and_strided_bit_exact()
    -> Result<(), &'static str> {
        const IN_CS: [usize; 8] = [9, 96, 128, 192, 256, 384, 512, 1024];
        const FRAMES_LIST: [usize; 7] = [1, 2, 5, 19, 20, 21, 25];
        const OC_BLOCKS: [usize; 4] = [1, 2, 5, 8];

        for (c_idx, &in_c) in IN_CS.iter().enumerate() {
            for &frames in &FRAMES_LIST {
                let oc_blocks = OC_BLOCKS[(c_idx + frames) % OC_BLOCKS.len()];
                let frame_offset = (c_idx + frames) % 3;
                let panel_frames = frames + frame_offset + 1;
                let seed = c_idx * 193 + frames * 31 + oc_blocks * 7 + 3;
                let w_stride = in_c * 16 + if frames % 2 == 1 { 32 } else { 0 };
                let w_blocks = make_edge_f32((oc_blocks - 1) * w_stride + in_c * 16, seed + 1);
                let x_stride = in_c + if c_idx % 2 == 1 { 5 } else { 0 };
                let x_src = make_edge_f32((panel_frames - 1) * x_stride + in_c, seed + 11);
                let panel_len = ic_panel_total_len(panel_frames, in_c).ok_or("panel len")?;
                let mut panels = vec![-999.0_f32; panel_len];
                let written = pack_ic_panels(&x_src, x_stride, in_c, panel_frames, &mut panels)
                    .ok_or("pack_ic_panels")?;
                assert_eq!(written, panel_len);

                let acc_stride = frames + (frames % 3);
                let acc_len = (oc_blocks - 1) * acc_stride + frames;
                let init: Vec<[f32; 16]> = (0..acc_len)
                    .map(|i| {
                        let v = make_edge_f32(16, seed + 500 + i);
                        std::array::from_fn(|oc| v[oc])
                    })
                    .collect();
                let mut acc_nat = init.clone();
                let mut acc_prt = init.clone();
                let mut acc_str = init;

                gemm_f32_fma_multi_16oc_ic_panels(
                    &w_blocks,
                    oc_blocks,
                    w_stride,
                    &panels,
                    panel_frames,
                    frame_offset,
                    in_c,
                    frames,
                    &mut acc_nat,
                    acc_stride,
                );
                gemm_f32_fma_multi_16oc_ic_panels_portable(
                    &w_blocks,
                    oc_blocks,
                    w_stride,
                    &panels,
                    panel_frames,
                    frame_offset,
                    in_c,
                    frames,
                    &mut acc_prt,
                    acc_stride,
                );
                for b in 0..oc_blocks {
                    gemm_f32_fma_16oc_strided_portable(
                        &w_blocks[b * w_stride..b * w_stride + in_c * 16],
                        &x_src[frame_offset * x_stride..],
                        x_stride,
                        in_c,
                        frames,
                        &mut acc_str[b * acc_stride..b * acc_stride + frames],
                    );
                }
                for b in 0..oc_blocks {
                    for f in 0..frames {
                        let idx = b * acc_stride + f;
                        assert_eq!(
                            acc_nat[idx].map(f32::to_bits),
                            acc_prt[idx].map(f32::to_bits),
                            "multi_ic_panels vs portable 0-ULP mismatch in_c={in_c} oc_blocks={oc_blocks} frames={frames} b={b} f={f}"
                        );
                        assert_eq!(
                            acc_nat[idx].map(f32::to_bits),
                            acc_str[idx].map(f32::to_bits),
                            "multi_ic_panels vs strided 0-ULP mismatch in_c={in_c} oc_blocks={oc_blocks} frames={frames} b={b} f={f}"
                        );
                    }
                }
            }
        }

        // Invalid / overflow bounds must no-op safely.
        let w = make_edge_f32(2 * 128 * 16, 17);
        let panel_len = ic_panel_total_len(5, 128).ok_or("panel len")?;
        let panels = vec![1.0_f32; panel_len];
        let mut guard = [[7.25_f32; 16]; 6];
        gemm_f32_fma_multi_16oc_ic_panels(&w, 0, 128 * 16, &panels, 5, 0, 128, 3, &mut guard, 3);
        gemm_f32_fma_multi_16oc_ic_panels(
            &w,
            2,
            128 * 16 - 1,
            &panels,
            5,
            0,
            128,
            3,
            &mut guard,
            3,
        );
        gemm_f32_fma_multi_16oc_ic_panels(&w, 2, 128 * 16, &panels, 5, 0, 128, 3, &mut guard, 2);
        gemm_f32_fma_multi_16oc_ic_panels(&w, 2, 128 * 16, &panels, 5, 3, 128, 3, &mut guard, 3);
        gemm_f32_fma_multi_16oc_ic_panels(
            &w,
            2,
            128 * 16,
            &panels[..panel_len - 1],
            5,
            0,
            128,
            3,
            &mut guard,
            3,
        );
        gemm_f32_fma_multi_16oc_ic_panels(
            &w[..w.len() - 1],
            2,
            128 * 16,
            &panels,
            5,
            0,
            128,
            3,
            &mut guard,
            3,
        );
        gemm_f32_fma_multi_16oc_ic_panels(&w, 2, 128 * 16, &panels, 5, 0, 128, 0, &mut guard, 3);
        gemm_f32_fma_multi_16oc_ic_panels(&w, 2, 128 * 16, &panels, 5, 0, 0, 3, &mut guard, 3);
        assert_eq!(
            guard.map(|r| r.map(f32::to_bits)),
            [[7.25_f32.to_bits(); 16]; 6]
        );
        Ok(())
    }

    #[test]
    fn hoisted_shared_panel_conv1d_matches_portable_bit_exact() {
        const IN_CS: [usize; 4] = [96, 192, 384, 768];
        const KERNELS: [usize; 3] = [1, 3, 7];
        const DILATIONS: [usize; 3] = [1, 3, 9];
        const FRAMES_LIST: [usize; 6] = [1, 2, 5, 13, 20, 25];

        for (c_idx, &in_c) in IN_CS.iter().enumerate() {
            for &kernel in &KERNELS {
                for &dilation in &DILATIONS {
                    if kernel == 1 && dilation != 1 {
                        continue;
                    }
                    let oc_blocks = if in_c <= 192 { 6 } else { 4 };
                    for &frames in &FRAMES_LIST {
                        let seed = c_idx * 313 + kernel * 43 + dilation * 19 + frames * 7;
                        let k_in_c = kernel * in_c;
                        let w_stride = k_in_c * 16 + if frames % 2 == 1 { 16 } else { 0 };
                        let w_blocks =
                            make_edge_f32((oc_blocks - 1) * w_stride + k_in_c * 16, seed + 1);
                        let ext_frames = (frames - 1) + (kernel - 1) * dilation + 1;
                        let ext = make_edge_f32(ext_frames * in_c, seed + 17);
                        let acc_stride = frames + (frames % 3);
                        let acc_total = (oc_blocks - 1) * acc_stride + frames;
                        let init: Vec<[f32; 16]> = (0..acc_total)
                            .map(|i| {
                                let v = make_edge_f32(16, seed + 200 + i);
                                std::array::from_fn(|oc| v[oc])
                            })
                            .collect();
                        let mut acc_nat = init.clone();
                        let mut acc_prt = init;
                        conv1d_f32_fma_multi_16oc_strided(
                            &w_blocks,
                            oc_blocks,
                            w_stride,
                            &ext,
                            in_c,
                            kernel,
                            1,
                            dilation,
                            frames,
                            &mut acc_nat,
                            acc_stride,
                        );
                        conv1d_f32_fma_multi_16oc_strided_portable(
                            &w_blocks,
                            oc_blocks,
                            w_stride,
                            &ext,
                            in_c,
                            kernel,
                            1,
                            dilation,
                            frames,
                            &mut acc_prt,
                            acc_stride,
                        );
                        for b in 0..oc_blocks {
                            for f in 0..frames {
                                let idx = b * acc_stride + f;
                                assert_eq!(
                                    acc_nat[idx].map(f32::to_bits),
                                    acc_prt[idx].map(f32::to_bits),
                                    "hoisted panel 0-ULP mismatch in_c={in_c} oc_blocks={oc_blocks} k={kernel} d={dilation} frames={frames} b={b} f={f}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
