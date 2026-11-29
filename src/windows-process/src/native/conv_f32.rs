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

#[cfg(target_arch = "aarch64")]
pub(crate) fn gemm_f32_fma_16oc<const F: usize>(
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

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn gemm_f32_fma_16oc<const F: usize>(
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

#[cfg(target_arch = "aarch64")]
pub(crate) fn gemm_f32_fma_8oc_8f(
    w_ic_8: &[f32],
    x_rows: [&[f32]; 8],
    in_c: usize,
    acc: &mut [[f32; 8]; 8],
) {
    gemm_f32_fma_8oc_8f_strided::<8, 32, 0, 8, 0>(w_ic_8, x_rows, in_c, acc);
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn gemm_f32_fma_8oc_8f(
    w_ic_8: &[f32],
    x_rows: [&[f32]; 8],
    in_c: usize,
    acc: &mut [[f32; 8]; 8],
) {
    gemm_f32_fma_8oc_8f_portable(w_ic_8, x_rows, in_c, acc);
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn gemm_f32_fma_16oc_frames(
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

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn gemm_f32_fma_16oc_frames(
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
const STRIDED_IC_TILE: usize = 256;
#[cfg(target_arch = "aarch64")]
const STRIDED_F_PANEL: usize = 20;
#[cfg(target_arch = "aarch64")]
const STRIDED_PANEL_STRIDE: usize = STRIDED_IC_TILE + 16;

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
const fn panel_stride_for_ic(ic_len: usize) -> usize {
    // Avoid 4KB VIPT cache-set aliasing across 5 active rows when ic_len is 128 or 256.
    if ic_len.is_multiple_of(128) {
        ic_len + 16
    } else {
        ic_len
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
const fn should_pack_strided(frames: usize, x_frame_stride: usize, ic_len: usize) -> bool {
    frames >= 2 && (x_frame_stride >= 256 || (x_frame_stride > ic_len && x_frame_stride >= 128))
}

#[cfg(target_arch = "aarch64")]
fn gemm_f32_fma_16oc_strided_packed_pass(
    w_sub: &[f32],
    x_sub: &[f32],
    x_frame_stride: usize,
    ic_len: usize,
    acc_used: &mut [[f32; 16]],
    panel: &mut [f32],
) {
    let panel_stride = panel_stride_for_ic(ic_len);
    let max_f = panel.len() / panel_stride;
    let step_f = ((max_f / 5) * 5).max(1);
    for f_start in (0..acc_used.len()).step_by(step_f) {
        let f_len = (acc_used.len() - f_start).min(step_f);
        for df in 0..f_len {
            let src_off = (f_start + df) * x_frame_stride;
            let dst_off = df * panel_stride;
            panel[dst_off..dst_off + ic_len].copy_from_slice(&x_sub[src_off..src_off + ic_len]);
        }
        gemm_f32_fma_16oc_strided_pass(
            w_sub,
            &panel[..f_len * panel_stride],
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
fn gemm_f32_fma_16oc_strided_ic_tiled(
    w_used: &[f32],
    x_base: &[f32],
    x_frame_stride: usize,
    in_c: usize,
    acc_used: &mut [[f32; 16]],
    panel: &mut [f32],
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
pub(crate) fn gemm_f32_fma_16oc_strided(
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
            let mut small_panel = [0.0_f32; 5 * STRIDED_PANEL_STRIDE];
            gemm_f32_fma_16oc_strided_ic_tiled(
                w_used,
                x_base,
                x_frame_stride,
                in_c,
                acc_used,
                &mut small_panel,
            );
        } else {
            let mut panel = [0.0_f32; STRIDED_F_PANEL * STRIDED_PANEL_STRIDE];
            gemm_f32_fma_16oc_strided_ic_tiled(
                w_used,
                x_base,
                x_frame_stride,
                in_c,
                acc_used,
                &mut panel,
            );
        }
    } else {
        gemm_f32_fma_16oc_strided_pass(w_used, x_base, x_frame_stride, in_c, acc_used);
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn gemm_f32_fma_16oc_strided(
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
#[expect(
    clippy::too_many_arguments,
    reason = "Strided 1D convolution micro-kernel mirrors public safe entry point signature."
)]
pub(crate) fn conv1d_f32_fma_16oc_strided(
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
    let pack_strided = should_pack_strided(frames, frame_step, first_ic_len);
    if frames >= 2 && ((frames > 5 && k_in_c > STRIDED_IC_TILE) || pack_strided) {
        let w_k_stride = in_c * 16;
        if frames <= 5 {
            let mut small_panel = [0.0_f32; 5 * STRIDED_PANEL_STRIDE];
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
        } else {
            let mut panel = [0.0_f32; STRIDED_F_PANEL * STRIDED_PANEL_STRIDE];
            for k in 0..kernel {
                let w_k = &w_used[k * w_k_stride..(k + 1) * w_k_stride];
                let ext_k = &ext[k * dilation * in_c..];
                gemm_f32_fma_16oc_strided_ic_tiled(
                    w_k, ext_k, frame_step, in_c, acc_used, &mut panel,
                );
            }
        }
        return;
    }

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

#[cfg(not(target_arch = "aarch64"))]
#[expect(
    clippy::too_many_arguments,
    reason = "Strided 1D convolution micro-kernel mirrors public safe entry point signature."
)]
pub(crate) fn conv1d_f32_fma_16oc_strided(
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

pub(crate) fn split_time_first_bands(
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

pub(crate) fn split_phase_time_first_bands(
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

#[cfg(target_arch = "aarch64")]
pub(crate) fn scatter_16oc_time_first(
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

#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn scatter_16oc_time_first(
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
}
