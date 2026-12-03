//! Audited ARM64 `Q8_0` / `Q4_K` / `Q6_K` `SDOT` decode and `I8MM` (`SMMLA`) GEMM kernels.
//!
//! Every public-to-crate entry point validates slice bounds and runtime CPU capability flags
//! before executing optional ARM64 instructions, preserving exact `0-ULP` bit parity with
//! [`bonsai_neon_dot::kquants::dot_q8_0_row`], [`bonsai_neon_dot::kquants::dot_q4_k_row`], and
//! [`bonsai_neon_dot::kquants::dot_q6_k_row`].

use bonsai_neon_dot::kquants::{
    Arm64QuantCaps, Q4_K_REPACK8_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_0ActBlock,
    Q8_KActBlock, QK_K, dot_q6_k_4rows, dot_q6_k_row, dot_q8_0_4rows, dot_q8_0_row,
    gemm_q4_k_repacked8_8x2,
};

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::{
    float32x4_t, float64x2_t, int8x8_t, int8x16_t, int16x8_t, int32x4_t, uint8x8_t, uint8x16_t,
    uint16x8_t, uint32x4_t, vabsq_f32, vaddq_f32, vaddq_f64, vand_u16, vandq_u8, vandq_u16,
    vandq_u32, vcltq_f32, vcombine_f32, vcombine_s8, vcombine_s16, vcombine_u16, vcreate_u16,
    vcvt_f32_f16, vcvt_f32_f64, vcvt_f64_f32, vcvt_high_f32_f16, vcvt_high_f64_f32, vcvtq_f32_s32,
    vcvtq_f64_s64, vdivq_f32, vdotq_s32, vdup_n_s16, vdup_n_u16, vdupq_n_f32, vdupq_n_f64,
    vdupq_n_s8, vdupq_n_s32, vdupq_n_u8, vdupq_n_u16, vdupq_n_u32, vfmaq_f32, vfmaq_laneq_f32,
    vget_high_s8, vget_high_s16, vget_high_u16, vget_low_f16, vget_low_f32, vget_low_s8,
    vget_low_s16, vget_low_s32, vget_low_u16, vld1_s8, vld1_u8, vld1_u16, vld1q_f32, vld1q_f64,
    vld1q_s8, vld1q_s16, vld1q_s32, vld1q_u8, vld1q_u16, vmaxv_u16, vmaxvq_u16, vminvq_u32,
    vmlal_high_s16, vmlal_laneq_s16, vmlal_s16, vmlaq_laneq_s32, vmlaq_s32, vmovl_high_s16,
    vmovl_high_s32, vmovl_s8, vmovl_s16, vmovl_s32, vmovl_u8, vmovl_u16, vmulq_f32, vmulq_f64,
    vmulq_laneq_f32, vorrq_u8, vpaddq_f32, vpaddq_s32, vreinterpret_f16_u16, vreinterpretq_f16_u16,
    vreinterpretq_f32_u64, vreinterpretq_s8_u8, vreinterpretq_s16_u16, vreinterpretq_s32_u32,
    vreinterpretq_u64_f32, vshlq_n_u8, vshrq_n_u8, vst1q_f32, vst1q_f64, vst1q_s8, vst1q_s32,
    vsubq_f64, vsubq_s8, vuzp1q_f32, vuzp2q_f32, vzip1q_f32, vzip1q_s32, vzip1q_u64, vzip2q_f32,
    vzip2q_s32, vzip2q_u64,
};

/// Byte size of one 8-row repacked `Q8_0` block (`[d_f16: [u8; 16], qs: [[u8; 32]; 8]]`).
pub const REPACKED_Q8_0_8_BLOCK_BYTES: usize = 272;

/// Byte size of one 8-row repacked `Q6_K` block
/// (`[d_f16: [u8; 16], scales: [i8; 128], qs_qh: [u8; 1536]]`).
pub const REPACKED_Q6_K_8_BLOCK_BYTES: usize = 1680;

#[inline]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Superblock f64 scale product narrows once per dot output matching K-quant reference."
)]
const fn f64_to_f32(value: f64) -> f32 {
    value as f32
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_u8x8(bytes: &[u8; 8]) -> uint8x8_t {
    // SAFETY: `bytes` is a valid 8-byte array reference and `vld1_u8` requires no alignment.
    unsafe { vld1_u8(bytes.as_ptr()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_s8x8(bytes: &[u8; 8]) -> int8x8_t {
    // SAFETY: `bytes` is a valid 8-byte array reference and `vld1_s8` requires no alignment.
    unsafe { vld1_s8(bytes.as_ptr().cast::<i8>()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_u8x16(bytes: &[u8; 16]) -> uint8x16_t {
    // SAFETY: `bytes` is a valid 16-byte array reference and `vld1q_u8` requires no alignment.
    unsafe { vld1q_u8(bytes.as_ptr()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_s8x16(bytes: &[i8; 16]) -> int8x16_t {
    // SAFETY: `bytes` is a valid 16-byte array reference and `vld1q_s8` requires no alignment.
    unsafe { vld1q_s8(bytes.as_ptr()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn store_s8x16(vec: int8x16_t, out: &mut [i8; 16]) {
    // SAFETY: `out` is a valid mutable 16-byte array reference and `vst1q_s8` requires no alignment.
    unsafe { vst1q_s8(out.as_mut_ptr(), vec) };
}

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
fn store_f32x4_uninit(vec: float32x4_t, out: &mut [core::mem::MaybeUninit<f32>; 4]) {
    // SAFETY: `out` is a valid mutable 4-element `MaybeUninit<f32>` array and `vst1q_f32` writes all 4 elements.
    unsafe { vst1q_f32(out.as_mut_ptr().cast::<f32>(), vec) };
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn store_s8x16_uninit(vec: int8x16_t, out: &mut [core::mem::MaybeUninit<i8>; 16]) {
    // SAFETY: `out` is a valid mutable 16-element `MaybeUninit<i8>` array and `vst1q_s8` writes all 16 bytes.
    unsafe { vst1q_s8(out.as_mut_ptr().cast::<i8>(), vec) };
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn assume_init_slice<T>(slice: &[core::mem::MaybeUninit<T>]) -> &[T] {
    // SAFETY: Callers pass slices whose elements were all initialized prior to calling this helper.
    unsafe { core::slice::from_raw_parts(slice.as_ptr().cast::<T>(), slice.len()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn assume_init_slice_mut<T>(slice: &mut [core::mem::MaybeUninit<T>]) -> &mut [T] {
    // SAFETY: Callers pass slices whose elements were all initialized prior to calling this helper.
    unsafe { core::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<T>(), slice.len()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn write_u8x8_uninit(dst: &mut [core::mem::MaybeUninit<u8>; 8], src: &[u8]) {
    for (slot, &byte) in dst.iter_mut().zip(src.iter()) {
        slot.write(byte);
    }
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

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn smmla_s32(mut acc: int32x4_t, w: int8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: Caller verified `neon,i8mm` support; `smmla` operates strictly on vector registers.
    unsafe {
        core::arch::asm!(
            "smmla {acc:v}.4s, {w:v}.16b, {a:v}.16b",
            acc = inout(vreg) acc,
            w = in(vreg) w,
            a = in(vreg) a,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn sdot_q8_block(blk: &[u8; 34], a0: int8x16_t, a1: int8x16_t, zero: int32x4_t) -> int32x4_t {
    let halves = blk[2..34].as_chunks::<16>().0;
    let w0 = vreinterpretq_s8_u8(load_u8x16(&halves[0]));
    let w1 = vreinterpretq_s8_u8(load_u8x16(&halves[1]));
    vdotq_s32(vdotq_s32(zero, w0, a0), w1, a1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_q8_0_8rows_dotprod(rows: [&[u8]; 8], act: &[Q8_0ActBlock]) -> [f32; 8] {
    let r_chunks: [&[[u8; 34]]; 8] = rows.map(|r| r.as_chunks::<34>().0);
    let blocks = act.len();
    let mut acc_lo = vdupq_n_f32(0.0_f32);
    let mut acc_hi = vdupq_n_f32(0.0_f32);
    let zero_i32 = vdupq_n_s32(0);

    for (idx, ab) in act.iter().enumerate() {
        if idx + 2 < blocks {
            for r in &r_chunks {
                prefetch_l1(r[idx + 2].as_ptr());
            }
        }
        let b0 = &r_chunks[0][idx];
        let b1 = &r_chunks[1][idx];
        let b2 = &r_chunks[2][idx];
        let b3 = &r_chunks[3][idx];
        let b4 = &r_chunks[4][idx];
        let b5 = &r_chunks[5][idx];
        let b6 = &r_chunks[6][idx];
        let b7 = &r_chunks[7][idx];

        let d_bits: [u16; 8] = [
            u16::from_le_bytes([b0[0], b0[1]]),
            u16::from_le_bytes([b1[0], b1[1]]),
            u16::from_le_bytes([b2[0], b2[1]]),
            u16::from_le_bytes([b3[0], b3[1]]),
            u16::from_le_bytes([b4[0], b4[1]]),
            u16::from_le_bytes([b5[0], b5[1]]),
            u16::from_le_bytes([b6[0], b6[1]]),
            u16::from_le_bytes([b7[0], b7[1]]),
        ];
        let [w_lo_arr, w_hi_arr] = bonsai_neon_dot::widen_f16_eight(&d_bits);
        let w_scale_lo = load_f32x4(&w_lo_arr);
        let w_scale_hi = load_f32x4(&w_hi_arr);
        let act_scale = vdupq_n_f32(ab.d);

        let a_halves = ab.qs.as_chunks::<16>().0;
        let a0 = load_s8x16(&a_halves[0]);
        let a1 = load_s8x16(&a_halves[1]);

        let d0 = sdot_q8_block(b0, a0, a1, zero_i32);
        let d1 = sdot_q8_block(b1, a0, a1, zero_i32);
        let d2 = sdot_q8_block(b2, a0, a1, zero_i32);
        let d3 = sdot_q8_block(b3, a0, a1, zero_i32);
        let dots_lo = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));

        let d4 = sdot_q8_block(b4, a0, a1, zero_i32);
        let d5 = sdot_q8_block(b5, a0, a1, zero_i32);
        let d6 = sdot_q8_block(b6, a0, a1, zero_i32);
        let d7 = sdot_q8_block(b7, a0, a1, zero_i32);
        let dots_hi = vpaddq_s32(vpaddq_s32(d4, d5), vpaddq_s32(d6, d7));

        let dot_f32_lo = vcvtq_f32_s32(dots_lo);
        let dot_f32_hi = vcvtq_f32_s32(dots_hi);

        let prod_lo = vmulq_f32(w_scale_lo, vmulq_f32(act_scale, dot_f32_lo));
        let prod_hi = vmulq_f32(w_scale_hi, vmulq_f32(act_scale, dot_f32_hi));
        acc_lo = vaddq_f32(acc_lo, prod_lo);
        acc_hi = vaddq_f32(acc_hi, prod_hi);
    }

    let mut out_lo = [0.0_f32; 4];
    let mut out_hi = [0.0_f32; 4];
    store_f32x4(acc_lo, &mut out_lo);
    store_f32x4(acc_hi, &mut out_hi);
    [
        out_lo[0], out_lo[1], out_lo[2], out_lo[3], out_hi[0], out_hi[1], out_hi[2], out_hi[3],
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q8_0_8x_i8mm<const FINITE_SCALES: bool, const TOKENS: usize, const COL_PAIRS: usize>(
    rows: [&[u8]; 8],
    acts: [&[Q8_0ActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    let r_chunks: [&[[u8; 34]]; 8] = rows.map(|r| r.as_chunks::<34>().0);
    let blocks = acts[0].len();
    let mut acc = [[vdupq_n_f32(0.0_f32); COL_PAIRS]; 4];

    for idx in 0..blocks {
        if idx + 2 < blocks {
            for r in &r_chunks {
                prefetch_l1(r[idx + 2].as_ptr());
            }
        }
        let b0 = &r_chunks[0][idx];
        let b1 = &r_chunks[1][idx];
        let b2 = &r_chunks[2][idx];
        let b3 = &r_chunks[3][idx];
        let b4 = &r_chunks[4][idx];
        let b5 = &r_chunks[5][idx];
        let b6 = &r_chunks[6][idx];
        let b7 = &r_chunks[7][idx];

        let (ws_lo, ws_hi) = if FINITE_SCALES {
            let d_half =
                vreinterpretq_f16_u16(pack_8_f16_bytes_to_vec([b0, b1, b2, b3, b4, b5, b6, b7]));
            (
                vcvt_f32_f16(vget_low_f16(d_half)),
                vcvt_high_f32_f16(d_half),
            )
        } else {
            let d_bits: [u16; 8] = [
                u16::from_le_bytes([b0[0], b0[1]]),
                u16::from_le_bytes([b1[0], b1[1]]),
                u16::from_le_bytes([b2[0], b2[1]]),
                u16::from_le_bytes([b3[0], b3[1]]),
                u16::from_le_bytes([b4[0], b4[1]]),
                u16::from_le_bytes([b5[0], b5[1]]),
                u16::from_le_bytes([b6[0], b6[1]]),
                u16::from_le_bytes([b7[0], b7[1]]),
            ];
            let [ws_lo_arr, ws_hi_arr] = bonsai_neon_dot::widen_f16_eight(&d_bits);
            (load_f32x4(&ws_lo_arr), load_f32x4(&ws_hi_arr))
        };
        let d_w_pairs = [
            vzip1q_f32(ws_lo, ws_lo),
            vzip2q_f32(ws_lo, ws_lo),
            vzip1q_f32(ws_hi, ws_hi),
            vzip2q_f32(ws_hi, ws_hi),
        ];

        let d_act_arr: [[f32; 4]; COL_PAIRS] = std::array::from_fn(|cp| {
            let d0 = acts[cp * 2][idx].d;
            let d1 = acts[cp * 2 + 1][idx].d;
            [d0, d1, d0, d1]
        });

        let mut packed_a = [[[vdupq_n_s8(0); 2]; COL_PAIRS]; 2];
        for (half, half_a) in packed_a.iter_mut().enumerate() {
            for (cp, pair_a) in half_a.iter_mut().enumerate() {
                let a_even = load_s8x16(&acts[cp * 2][idx].qs.as_chunks::<16>().0[half]);
                let a_odd = load_s8x16(&acts[cp * 2 + 1][idx].qs.as_chunks::<16>().0[half]);
                *pair_a = [
                    vcombine_s8(vget_low_s8(a_even), vget_low_s8(a_odd)),
                    vcombine_s8(vget_high_s8(a_even), vget_high_s8(a_odd)),
                ];
            }
        }

        let blks = [b0, b1, b2, b3, b4, b5, b6, b7];
        for rp in 0..4 {
            let mut c_rp = [vdupq_n_s32(0); COL_PAIRS];
            let halves0 = blks[rp * 2][2..34].as_chunks::<16>().0;
            let halves1 = blks[rp * 2 + 1][2..34].as_chunks::<16>().0;
            for (half, half_a) in packed_a.iter().enumerate() {
                let w_even = vreinterpretq_s8_u8(load_u8x16(&halves0[half]));
                let w_odd = vreinterpretq_s8_u8(load_u8x16(&halves1[half]));
                let w_lo = vcombine_s8(vget_low_s8(w_even), vget_low_s8(w_odd));
                let w_hi = vcombine_s8(vget_high_s8(w_even), vget_high_s8(w_odd));
                for (cp, &[a_lo, a_hi]) in half_a.iter().enumerate() {
                    c_rp[cp] = smmla_s32(smmla_s32(c_rp[cp], w_lo, a_lo), w_hi, a_hi);
                }
            }
            for (cp, &c_vec) in c_rp.iter().enumerate() {
                let dot_f32 = vcvtq_f32_s32(c_vec);
                let d_act_v = load_f32x4(&d_act_arr[cp]);
                let prod = vmulq_f32(d_w_pairs[rp], vmulq_f32(d_act_v, dot_f32));
                acc[rp][cp] = vaddq_f32(acc[rp][cp], prod);
            }
        }
    }

    let mut out = [[0.0_f32; TOKENS]; 8];
    for (rp, pair_acc) in acc.iter().enumerate() {
        for (cp, &tile_v) in pair_acc.iter().enumerate() {
            let mut tile = [0.0_f32; 4];
            store_f32x4(tile_v, &mut tile);
            out[rp * 2][cp * 2] = tile[0];
            out[rp * 2][cp * 2 + 1] = tile[1];
            out[rp * 2 + 1][cp * 2] = tile[2];
            out[rp * 2 + 1][cp * 2 + 1] = tile[3];
        }
    }
    out
}

fn valid_q8_rows(rows: &[&[u8]; 8], act_blocks: usize) -> bool {
    let Some(expected) = act_blocks.checked_mul(Q8_0_BLOCK_BYTES) else {
        return false;
    };
    rows.iter().all(|row| row.len() == expected)
}

/// Computes eight `Q8_0` row dot products while sharing activations per block (`0-ULP` vs `dot_q8_0_row`).
#[must_use]
pub fn dot_q8_0_8rows(caps: Arm64QuantCaps, rows: [&[u8]; 8], act: &[Q8_0ActBlock]) -> [f32; 8] {
    if !valid_q8_rows(&rows, act.len()) {
        return [0.0; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`.
        return unsafe { dot_q8_0_8rows_dotprod(rows, act) };
    }
    if caps.dotprod {
        let lo = dot_q8_0_4rows(caps, [rows[0], rows[1], rows[2], rows[3]], act);
        let hi = dot_q8_0_4rows(caps, [rows[4], rows[5], rows[6], rows[7]], act);
        return [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
    }
    rows.map(|row| dot_q8_0_row(caps, row, act))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn pack_8_f16_bytes_to_vec(b: [&[u8; 34]; 8]) -> uint16x8_t {
    let lo_u64 = u64::from(u16::from_le_bytes([b[0][0], b[0][1]]))
        | (u64::from(u16::from_le_bytes([b[1][0], b[1][1]])) << 16)
        | (u64::from(u16::from_le_bytes([b[2][0], b[2][1]])) << 32)
        | (u64::from(u16::from_le_bytes([b[3][0], b[3][1]])) << 48);
    let hi_u64 = u64::from(u16::from_le_bytes([b[4][0], b[4][1]]))
        | (u64::from(u16::from_le_bytes([b[5][0], b[5][1]])) << 16)
        | (u64::from(u16::from_le_bytes([b[6][0], b[6][1]])) << 32)
        | (u64::from(u16::from_le_bytes([b[7][0], b[7][1]])) << 48);
    vcombine_u16(vcreate_u16(lo_u64), vcreate_u16(hi_u64))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q8_0_8rows_finite_scales_block_prod_loaded(
    b: [&[u8; 34]; 8],
    a0: int8x16_t,
    a1: int8x16_t,
    act_scale: float32x4_t,
    zero_i32: int32x4_t,
) -> (float32x4_t, float32x4_t) {
    let d_half = vreinterpretq_f16_u16(pack_8_f16_bytes_to_vec(b));
    let w_scale_lo = vcvt_f32_f16(vget_low_f16(d_half));
    let w_scale_hi = vcvt_high_f32_f16(d_half);

    let d0 = sdot_q8_block(b[0], a0, a1, zero_i32);
    let d1 = sdot_q8_block(b[1], a0, a1, zero_i32);
    let d2 = sdot_q8_block(b[2], a0, a1, zero_i32);
    let d3 = sdot_q8_block(b[3], a0, a1, zero_i32);
    let dots_lo = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));

    let d4 = sdot_q8_block(b[4], a0, a1, zero_i32);
    let d5 = sdot_q8_block(b[5], a0, a1, zero_i32);
    let d6 = sdot_q8_block(b[6], a0, a1, zero_i32);
    let d7 = sdot_q8_block(b[7], a0, a1, zero_i32);
    let dots_hi = vpaddq_s32(vpaddq_s32(d4, d5), vpaddq_s32(d6, d7));

    let dot_f32_lo = vcvtq_f32_s32(dots_lo);
    let dot_f32_hi = vcvtq_f32_s32(dots_hi);

    let prod_lo = vmulq_f32(w_scale_lo, vmulq_f32(act_scale, dot_f32_lo));
    let prod_hi = vmulq_f32(w_scale_hi, vmulq_f32(act_scale, dot_f32_hi));
    (prod_lo, prod_hi)
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q8_0_8rows_finite_scales_block_prod(
    b: [&[u8; 34]; 8],
    ab: &Q8_0ActBlock,
    zero_i32: int32x4_t,
) -> (float32x4_t, float32x4_t) {
    let act_scale = vdupq_n_f32(ab.d);
    let a_halves = ab.qs.as_chunks::<16>().0;
    let a0 = load_s8x16(&a_halves[0]);
    let a1 = load_s8x16(&a_halves[1]);
    q8_0_8rows_finite_scales_block_prod_loaded(b, a0, a1, act_scale, zero_i32)
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dot_q8_0_8rows_finite_scales_inner(
    r_chunks: [&[[u8; 34]]; 8],
    next_r_chunks: Option<[&[[u8; 34]]; 8]>,
    act: &[Q8_0ActBlock],
) -> [f32; 8] {
    let blocks = act.len();
    let mut acc_lo = vdupq_n_f32(0.0_f32);
    let mut acc_hi = vdupq_n_f32(0.0_f32);
    let zero_i32 = vdupq_n_s32(0);

    let mut idx = 0_usize;
    while idx + 1 < blocks {
        if idx + 8 < blocks {
            for r in &r_chunks {
                prefetch_l1(r[idx + 8].as_ptr());
            }
        } else if let Some(next) = next_r_chunks {
            let next_idx = if blocks < 8 { 0 } else { idx + 8 - blocks };
            if next_idx < blocks {
                for r in &next {
                    prefetch_l1(r[next_idx].as_ptr());
                }
            }
        }
        let b_even: [&[u8; 34]; 8] = std::array::from_fn(|r| &r_chunks[r][idx]);
        let b_odd: [&[u8; 34]; 8] = std::array::from_fn(|r| &r_chunks[r][idx + 1]);
        let (p0_lo, p0_hi) = q8_0_8rows_finite_scales_block_prod(b_even, &act[idx], zero_i32);
        let (p1_lo, p1_hi) = q8_0_8rows_finite_scales_block_prod(b_odd, &act[idx + 1], zero_i32);
        acc_lo = vaddq_f32(acc_lo, p0_lo);
        acc_hi = vaddq_f32(acc_hi, p0_hi);
        acc_lo = vaddq_f32(acc_lo, p1_lo);
        acc_hi = vaddq_f32(acc_hi, p1_hi);
        idx += 2;
    }
    if idx < blocks {
        if let Some(next) = next_r_chunks
            && blocks <= 8
        {
            for r in &next {
                prefetch_l1(r[0].as_ptr());
            }
        }
        let b_last: [&[u8; 34]; 8] = std::array::from_fn(|r| &r_chunks[r][idx]);
        let (p_lo, p_hi) = q8_0_8rows_finite_scales_block_prod(b_last, &act[idx], zero_i32);
        acc_lo = vaddq_f32(acc_lo, p_lo);
        acc_hi = vaddq_f32(acc_hi, p_hi);
    }

    let mut out_lo = [0.0_f32; 4];
    let mut out_hi = [0.0_f32; 4];
    store_f32x4(acc_lo, &mut out_lo);
    store_f32x4(acc_hi, &mut out_hi);
    [
        out_lo[0], out_lo[1], out_lo[2], out_lo[3], out_hi[0], out_hi[1], out_hi[2], out_hi[3],
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_q8_0_8rows_finite_scales_dotprod(rows: [&[u8]; 8], act: &[Q8_0ActBlock]) -> [f32; 8] {
    let r_chunks: [&[[u8; 34]]; 8] = rows.map(|r| r.as_chunks::<34>().0);
    dot_q8_0_8rows_finite_scales_inner(r_chunks, None, act)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_q8_0_8rows_finite_scales_strips_dotprod(
    data: &[u8],
    start_row: usize,
    strip_count: usize,
    act: &[Q8_0ActBlock],
    out: &mut [f32],
) {
    let row_bytes = act.len() * Q8_0_BLOCK_BYTES;
    for strip_idx in 0..strip_count {
        let base_row = start_row + strip_idx * 8;
        let r_chunks: [&[[u8; 34]]; 8] = std::array::from_fn(|r| {
            let off = (base_row + r) * row_bytes;
            data[off..off + row_bytes].as_chunks::<34>().0
        });
        let next_r_chunks = (strip_idx + 1 < strip_count).then(|| {
            std::array::from_fn(|r| {
                let off = (base_row + 8 + r) * row_bytes;
                data[off..off + row_bytes].as_chunks::<34>().0
            })
        });
        let vals = dot_q8_0_8rows_finite_scales_inner(r_chunks, next_r_chunks, act);
        out[strip_idx * 8..(strip_idx + 1) * 8].copy_from_slice(&vals);
    }
}

/// Computes eight load-validated finite-scale `Q8_0` row dot products using 2-block unrolling
/// and direct `vld1q_lane_u16` + `vcvt_f32_f16` (`0-ULP` vs `dot_q8_0_row`).
///
/// Callers must only invoke this on `Q8_0` rows whose `f16` scales were proven finite at load time;
/// arbitrary unvalidated `f16` inputs should use [`dot_q8_0_8rows`].
#[must_use]
pub fn dot_q8_0_8rows_finite_scales(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    act: &[Q8_0ActBlock],
) -> [f32; 8] {
    if !valid_q8_rows(&rows, act.len()) {
        return [0.0; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`.
        return unsafe { dot_q8_0_8rows_finite_scales_dotprod(rows, act) };
    }
    dot_q8_0_8rows(caps, rows, act)
}

/// Computes `strip_count` contiguous 8-row strips (`strip_count * 8` rows starting at `start_row`)
/// of load-validated finite-scale `Q8_0` dot products with cross-strip prefetching (`0-ULP` vs `dot_q8_0_row`).
pub fn dot_q8_0_8rows_finite_scales_strips(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_row: usize,
    strip_count: usize,
    act: &[Q8_0ActBlock],
    out: &mut [f32],
) {
    if strip_count == 0 {
        return;
    }
    let Some(total_rows) = strip_count.checked_mul(8) else {
        return;
    };
    let Some(end_row) = start_row.checked_add(total_rows) else {
        return;
    };
    let Some(row_bytes) = act.len().checked_mul(Q8_0_BLOCK_BYTES) else {
        return;
    };
    let Some(required_bytes) = end_row.checked_mul(row_bytes) else {
        return;
    };
    if out.len() < total_rows || data.len() < required_bytes {
        return;
    }
    if act.is_empty() {
        out[..total_rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and all row/byte/output bounds were validated above.
        unsafe {
            dot_q8_0_8rows_finite_scales_strips_dotprod(data, start_row, strip_count, act, out);
        }
        return;
    }
    for strip_idx in 0..strip_count {
        let base_row = start_row + strip_idx * 8;
        let rows: [&[u8]; 8] = std::array::from_fn(|r| {
            let off = (base_row + r) * row_bytes;
            &data[off..off + row_bytes]
        });
        let vals = dot_q8_0_8rows(caps, rows, act);
        out[strip_idx * 8..(strip_idx + 1) * 8].copy_from_slice(&vals);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn q8_block_ref<'a>(ptr: *const u8, byte_off: usize) -> &'a [u8; 34] {
    // SAFETY: Caller guarantees `ptr.add(byte_off)` stays within the validated row slice.
    let blk_ptr = unsafe { ptr.add(byte_off) }.cast::<[u8; 34]>();
    // SAFETY: Caller guarantees 34 readable initialized bytes at `blk_ptr`.
    unsafe { &*blk_ptr }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::too_many_arguments,
    reason = "Passes hoisted row pointers and four SIMD accumulator registers by reference to share block step."
)]
unsafe fn q8_0_16rows_step_block(
    row_ptrs: &[*const u8; 16],
    byte_off: usize,
    ab: &Q8_0ActBlock,
    zero_i32: int32x4_t,
    acc0: &mut float32x4_t,
    acc1: &mut float32x4_t,
    acc2: &mut float32x4_t,
    acc3: &mut float32x4_t,
) {
    let a_halves = ab.qs.as_chunks::<16>().0;
    let a0 = load_s8x16(&a_halves[0]);
    let a1 = load_s8x16(&a_halves[1]);
    let act_scale = vdupq_n_f32(ab.d);

    let b_lo: [&[u8; 34]; 8] = std::array::from_fn(|r| {
        // SAFETY: Caller guarantees `byte_off + 34 <= row_bytes` for every row in `row_ptrs`.
        unsafe { q8_block_ref(row_ptrs[r], byte_off) }
    });
    let (p0, p1) = q8_0_8rows_finite_scales_block_prod_loaded(b_lo, a0, a1, act_scale, zero_i32);
    *acc0 = vaddq_f32(*acc0, p0);
    *acc1 = vaddq_f32(*acc1, p1);

    let b_hi: [&[u8; 34]; 8] = std::array::from_fn(|r| {
        // SAFETY: Caller guarantees `byte_off + 34 <= row_bytes` for every row in `row_ptrs`.
        unsafe { q8_block_ref(row_ptrs[r + 8], byte_off) }
    });
    let (p2, p3) = q8_0_8rows_finite_scales_block_prod_loaded(b_hi, a0, a1, act_scale, zero_i32);
    *acc2 = vaddq_f32(*acc2, p2);
    *acc3 = vaddq_f32(*acc3, p3);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_q8_0_16rows_finite_scales_strips_dotprod(
    data: &[u8],
    start_row: usize,
    strip_count: usize,
    act: &[Q8_0ActBlock],
    out: &mut [f32],
) {
    let blocks = act.len();
    let row_bytes = blocks * Q8_0_BLOCK_BYTES;
    let pairs = strip_count / 2;
    let has_tail = (strip_count & 1) != 0;
    let zero_i32 = vdupq_n_s32(0);

    for pair_idx in 0..pairs {
        let base_row = start_row + pair_idx * 16;
        let pair_off = base_row * row_bytes;
        let pair_data = &data[pair_off..pair_off + 16 * row_bytes];
        let base_ptr = pair_data.as_ptr();
        let row_ptrs: [*const u8; 16] = std::array::from_fn(|r| {
            // SAFETY: `pair_data` spans `16 * row_bytes` bytes, so `r * row_bytes` is in bounds for `r < 16`.
            unsafe { base_ptr.add(r * row_bytes) }
        });
        let next_rows = if pair_idx + 1 < pairs {
            16
        } else if has_tail {
            8
        } else {
            0
        };
        let next_base = (next_rows > 0).then(|| {
            let off = (base_row + 16) * row_bytes;
            data[off..off + next_rows * row_bytes].as_ptr()
        });

        let mut acc0 = vdupq_n_f32(0.0_f32);
        let mut acc1 = vdupq_n_f32(0.0_f32);
        let mut acc2 = vdupq_n_f32(0.0_f32);
        let mut acc3 = vdupq_n_f32(0.0_f32);

        let mut idx = 0_usize;
        while idx + 1 < blocks {
            if idx + 8 < blocks {
                let pf_off = (idx + 8) * Q8_0_BLOCK_BYTES;
                for &ptr in &row_ptrs {
                    // SAFETY: `idx + 8 < blocks`, so `pf_off < row_bytes` for every row pointer.
                    let pf_ptr = unsafe { ptr.add(pf_off) };
                    prefetch_l1(pf_ptr);
                }
            } else if let Some(next_ptr) = next_base {
                let next_idx = if blocks < 8 { 0 } else { idx + 8 - blocks };
                if (blocks >= 8 || idx == 0) && next_idx < blocks {
                    let next_off = next_idx * Q8_0_BLOCK_BYTES;
                    for r in 0..next_rows {
                        // SAFETY: `next_ptr` spans `next_rows * row_bytes` and `next_off < row_bytes`.
                        let pf_ptr = unsafe { next_ptr.add(r * row_bytes + next_off) };
                        prefetch_l1(pf_ptr);
                    }
                }
            }

            let off0 = idx * Q8_0_BLOCK_BYTES;
            // SAFETY: `idx + 1 < blocks` implies `off0 + 34 <= row_bytes` for all 16 rows.
            unsafe {
                q8_0_16rows_step_block(
                    &row_ptrs, off0, &act[idx], zero_i32, &mut acc0, &mut acc1, &mut acc2,
                    &mut acc3,
                );
            }
            let off1 = off0 + Q8_0_BLOCK_BYTES;
            // SAFETY: `idx + 1 < blocks` implies `off1 + 34 <= row_bytes` for all 16 rows.
            unsafe {
                q8_0_16rows_step_block(
                    &row_ptrs,
                    off1,
                    &act[idx + 1],
                    zero_i32,
                    &mut acc0,
                    &mut acc1,
                    &mut acc2,
                    &mut acc3,
                );
            }
            idx += 2;
        }
        if idx < blocks {
            if let Some(next_ptr) = next_base
                && blocks <= 8
            {
                for r in 0..next_rows {
                    // SAFETY: `next_ptr` spans `next_rows * row_bytes` bytes and `blocks >= 1`.
                    let pf_ptr = unsafe { next_ptr.add(r * row_bytes) };
                    prefetch_l1(pf_ptr);
                }
            }
            let off = idx * Q8_0_BLOCK_BYTES;
            // SAFETY: `idx < blocks` implies `off + 34 <= row_bytes` for all 16 rows.
            unsafe {
                q8_0_16rows_step_block(
                    &row_ptrs, off, &act[idx], zero_i32, &mut acc0, &mut acc1, &mut acc2, &mut acc3,
                );
            }
        }

        let dst = out[pair_idx * 16..(pair_idx + 1) * 16]
            .as_chunks_mut::<4>()
            .0;
        store_f32x4(acc0, &mut dst[0]);
        store_f32x4(acc1, &mut dst[1]);
        store_f32x4(acc2, &mut dst[2]);
        store_f32x4(acc3, &mut dst[3]);
    }

    if has_tail {
        dot_q8_0_8rows_finite_scales_strips_dotprod(
            data,
            start_row + pairs * 16,
            1,
            act,
            &mut out[pairs * 16..pairs * 16 + 8],
        );
    }
}

/// Computes `strip_count` contiguous 8-row strips (`strip_count * 8` rows starting at `start_row`)
/// of load-validated finite-scale `Q8_0` dot products in 16-row `SDOT` pairs (falling back to
/// 8-row for an odd trailing strip) using direct `vld1q_lane_u16` + `vcvt_f32_f16` and
/// cross-strip prefetching (`0-ULP` vs `dot_q8_0_row`).
pub fn dot_q8_0_16rows_finite_scales_strips(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_row: usize,
    strip_count: usize,
    act: &[Q8_0ActBlock],
    out: &mut [f32],
) {
    if strip_count == 0 {
        return;
    }
    let Some(total_rows) = strip_count.checked_mul(8) else {
        return;
    };
    let Some(end_row) = start_row.checked_add(total_rows) else {
        return;
    };
    let Some(row_bytes) = act.len().checked_mul(Q8_0_BLOCK_BYTES) else {
        return;
    };
    let Some(required_bytes) = end_row.checked_mul(row_bytes) else {
        return;
    };
    if out.len() < total_rows || data.len() < required_bytes {
        return;
    }
    if act.is_empty() {
        out[..total_rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and all row/byte/output bounds were validated above.
        unsafe {
            dot_q8_0_16rows_finite_scales_strips_dotprod(data, start_row, strip_count, act, out);
        }
        return;
    }
    dot_q8_0_8rows_finite_scales_strips(caps, data, start_row, strip_count, act, out);
}

/// Exclusive disjoint column-band view into a row-major `[batch, output]` `f32` matrix.
///
/// Created by `split_row_major_bands` over non-overlapping column ranges, allowing parallel
/// workers to scatter `[8]` contiguous output floats per token directly into `[batch, output]`
/// in one barrier without intermediate `transposed_scratch` buffers or locks.
pub struct RowMajorBand<'a> {
    ptr: *mut f32,
    col_start: usize,
    col_len: usize,
    batch: usize,
    stride: usize,
    _marker: core::marker::PhantomData<&'a mut [f32]>,
}

// SAFETY: Each `RowMajorBand` owns an exclusive non-overlapping column range `[col_start..col_start + col_len)`
// across `0..batch` validated by `split_row_major_bands`, so sending distinct bands to distinct threads
// introduces no data race or aliasing.
unsafe impl Send for RowMajorBand<'_> {}

impl<'a> RowMajorBand<'a> {
    /// Starting output column index owned by this band.
    #[must_use]
    pub const fn col_start(&self) -> usize {
        self.col_start
    }

    /// Number of contiguous output columns owned by this band.
    #[must_use]
    pub const fn col_len(&self) -> usize {
        self.col_len
    }

    /// Number of token rows in the backing `[batch, stride]` matrix.
    #[must_use]
    pub const fn batch(&self) -> usize {
        self.batch
    }

    /// Writes `vals` (plus optional `bias`) into row `token` at `col_start + local_col`,
    /// returning `false` if any written value is non-finite or bounds are invalid.
    pub fn write_token_slice_biased(
        &mut self,
        token: usize,
        local_col: usize,
        vals: &[f32],
        bias: Option<&[f32]>,
    ) -> bool {
        let Some(end_col) = local_col.checked_add(vals.len()) else {
            return false;
        };
        if token >= self.batch
            || end_col > self.col_len
            || bias.is_some_and(|b| b.len() < vals.len())
        {
            return false;
        }
        let Some(offset) = token
            .checked_mul(self.stride)
            .and_then(|base| base.checked_add(self.col_start + local_col))
        else {
            return false;
        };
        // SAFETY: `offset + vals.len()` lies strictly within this band's exclusive
        // `[col_start..col_start + col_len)` slice of row `token < self.batch`.
        let dst_ptr = unsafe { self.ptr.add(offset) };
        // SAFETY: `dst_ptr..dst_ptr + vals.len()` is exclusively owned by `&mut self` for `'a`.
        let dst = unsafe { core::slice::from_raw_parts_mut(dst_ptr, vals.len()) };
        let mut all_finite = true;
        if let Some(b_slice) = bias {
            for ((slot, &v), &b) in dst.iter_mut().zip(vals).zip(&b_slice[..vals.len()]) {
                let sum = v + b;
                if !sum.is_finite() {
                    all_finite = false;
                }
                *slot = sum;
            }
        } else {
            for (slot, &v) in dst.iter_mut().zip(vals) {
                if !v.is_finite() {
                    all_finite = false;
                }
                *slot = v;
            }
        }
        all_finite
    }

    fn scatter_ptr_mut(&mut self, local_col: usize, tokens: usize) -> Option<(*mut f32, usize)> {
        let end_col = local_col.checked_add(8)?;
        if end_col > self.col_len || tokens > self.batch {
            return None;
        }
        let col_off = self.col_start.checked_add(local_col)?;
        // SAFETY: `col_off + 8 <= self.col_start + self.col_len <= self.stride` for all `0..tokens`.
        let ptr = unsafe { self.ptr.add(col_off) };
        Some((ptr, self.stride))
    }
}

/// Partitions a `[batch, output]` row-major output slice into disjoint mutable column bands.
///
/// Returns `None` if `out.len() != batch * output` or `band_cols.iter().sum() != output`.
#[must_use]
pub fn split_row_major_bands<'a>(
    out: &'a mut [f32],
    batch: usize,
    output: usize,
    band_cols: &[usize],
) -> Option<Vec<RowMajorBand<'a>>> {
    let expected = batch.checked_mul(output)?;
    if out.len() != expected {
        return None;
    }
    let mut sum = 0_usize;
    for &width in band_cols {
        sum = sum.checked_add(width)?;
    }
    if sum != output {
        return None;
    }
    let ptr = out.as_mut_ptr();
    let mut bands = Vec::with_capacity(band_cols.len());
    let mut col_start = 0_usize;
    for &col_len in band_cols {
        bands.push(RowMajorBand {
            ptr,
            col_start,
            col_len,
            batch,
            stride: output,
            _marker: core::marker::PhantomData,
        });
        col_start += col_len;
    }
    Some(bands)
}

pub(crate) enum ScatterTarget<'a, 'b> {
    Rows {
        out_rows: &'a mut [f32],
        row_stride: usize,
    },
    Scatter {
        out_tokens: &'a mut [f32],
        out_stride: usize,
        bias: Option<[f32; 8]>,
    },
    Band {
        band: &'a mut RowMajorBand<'b>,
        local_col: usize,
        bias: Option<[f32; 8]>,
    },
}

impl ScatterTarget<'_, '_> {
    fn validate(&self, tokens: usize) -> bool {
        if tokens == 0 {
            return false;
        }
        match self {
            Self::Rows {
                out_rows,
                row_stride,
            } => {
                let Some(min_out) = row_stride
                    .checked_mul(7)
                    .and_then(|v| v.checked_add(tokens))
                else {
                    return false;
                };
                *row_stride >= tokens && out_rows.len() >= min_out
            }
            Self::Scatter {
                out_tokens,
                out_stride,
                ..
            } => {
                let Some(min_out) = (tokens - 1)
                    .checked_mul(*out_stride)
                    .and_then(|v| v.checked_add(8))
                else {
                    return false;
                };
                *out_stride >= 8 && out_tokens.len() >= min_out
            }
            Self::Band {
                band, local_col, ..
            } => {
                local_col.checked_add(8).is_some_and(|e| e <= band.col_len) && tokens <= band.batch
            }
        }
    }

    fn fill_zero(&mut self, tokens: usize) -> bool {
        match self {
            Self::Rows {
                out_rows,
                row_stride,
            } => {
                for r in 0..8 {
                    out_rows[r * *row_stride..r * *row_stride + tokens].fill(0.0);
                }
                true
            }
            Self::Scatter {
                out_tokens,
                out_stride,
                bias,
            } => {
                let b = bias.unwrap_or([0.0; 8]);
                for t in 0..tokens {
                    let off = t * *out_stride;
                    out_tokens[off..off + 8].copy_from_slice(&b);
                }
                tokens == 0 || b.iter().all(|v| v.is_finite())
            }
            Self::Band {
                band,
                local_col,
                bias,
            } => {
                let mut all_finite = true;
                let zeros = [0.0_f32; 8];
                let b_ref = bias.as_ref().map(|arr| &arr[..]);
                for t in 0..tokens {
                    if !band.write_token_slice_biased(t, *local_col, &zeros, b_ref) {
                        all_finite = false;
                    }
                }
                all_finite
            }
        }
    }

    fn write_fallback_panel(&mut self, t_off: usize, cols: &[[f32; 8]; 8]) -> bool {
        match self {
            Self::Rows {
                out_rows,
                row_stride,
            } => {
                for (t, col) in cols.iter().enumerate() {
                    for (r, &val) in col.iter().enumerate() {
                        out_rows[r * *row_stride + t_off + t] = val;
                    }
                }
                true
            }
            Self::Scatter {
                out_tokens,
                out_stride,
                bias,
            } => {
                let mut all_finite = true;
                for (t, col) in cols.iter().enumerate() {
                    let dst = &mut out_tokens[(t_off + t) * *out_stride..][..8];
                    if let Some(b) = bias {
                        for ((slot, &val), &bv) in dst.iter_mut().zip(col).zip(b.iter()) {
                            let sum = val + bv;
                            if !sum.is_finite() {
                                all_finite = false;
                            }
                            *slot = sum;
                        }
                    } else {
                        for (slot, &val) in dst.iter_mut().zip(col) {
                            if !val.is_finite() {
                                all_finite = false;
                            }
                            *slot = val;
                        }
                    }
                }
                all_finite
            }
            Self::Band {
                band,
                local_col,
                bias,
            } => {
                let mut all_finite = true;
                let b_ref = bias.as_ref().map(|arr| &arr[..]);
                for (t, col) in cols.iter().enumerate() {
                    if !band.write_token_slice_biased(t_off + t, *local_col, col, b_ref) {
                        all_finite = false;
                    }
                }
                all_finite
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn scatter_ptr_and_bias(
        &mut self,
        tokens: usize,
    ) -> Option<(*mut f32, usize, Option<[f32; 8]>)> {
        match self {
            Self::Rows { .. } => None,
            Self::Scatter {
                out_tokens,
                out_stride,
                bias,
            } => Some((out_tokens.as_mut_ptr(), *out_stride, *bias)),
            Self::Band {
                band,
                local_col,
                bias,
            } => {
                let (ptr, stride) = band.scatter_ptr_mut(*local_col, tokens)?;
                Some((ptr, stride, *bias))
            }
        }
    }
}

#[inline]
fn strip_bias_at(bias: Option<&[f32]>, strip_idx: usize) -> Option<[f32; 8]> {
    bias.map(|b| {
        let off = strip_idx * 8;
        [
            b[off],
            b[off + 1],
            b[off + 2],
            b[off + 3],
            b[off + 4],
            b[off + 5],
            b[off + 6],
            b[off + 7],
        ]
    })
}

fn validate_strips_band(
    strip_count: usize,
    panel_count: usize,
    blocks: usize,
    panels_len: usize,
    band: &RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
) -> Option<(usize, usize)> {
    let tokens = panel_count.checked_mul(8)?;
    let expected_panels = panel_count.checked_mul(blocks)?;
    let total_rows = strip_count.checked_mul(8)?;
    let end_col = local_col.checked_add(total_rows)?;
    if end_col > band.col_len()
        || tokens > band.batch()
        || panels_len != expected_panels
        || bias.is_some_and(|b| b.len() < total_rows)
    {
        return None;
    }
    Some((tokens, total_rows))
}

fn fill_zero_strips_into_band(
    strip_count: usize,
    tokens: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
) -> bool {
    let mut all_finite = true;
    for strip_idx in 0..strip_count {
        let mut target = ScatterTarget::Band {
            band,
            local_col: local_col + strip_idx * 8,
            bias: strip_bias_at(bias, strip_idx),
        };
        if !target.fill_zero(tokens) {
            all_finite = false;
        }
    }
    all_finite
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_scatter_token8(
    base_ptr: *mut f32,
    stride: usize,
    token: usize,
    mut lo: float32x4_t,
    mut hi: float32x4_t,
    bias: Option<(float32x4_t, float32x4_t)>,
    inf_v: float32x4_t,
    finite_mask: &mut uint32x4_t,
) {
    if let Some((b_lo, b_hi)) = bias {
        lo = vaddq_f32(lo, b_lo);
        hi = vaddq_f32(hi, b_hi);
    }
    *finite_mask = vandq_u32(*finite_mask, vcltq_f32(vabsq_f32(lo), inf_v));
    *finite_mask = vandq_u32(*finite_mask, vcltq_f32(vabsq_f32(hi), inf_v));
    // SAFETY: Caller verified `token * stride + 8` lies within the exclusively owned slice.
    let row_ptr = unsafe { base_ptr.add(token * stride) };
    // SAFETY: `row_ptr..row_ptr + 4` is valid and exclusively owned for 4 `f32` writes.
    unsafe { vst1q_f32(row_ptr, lo) };
    // SAFETY: `row_ptr + 4` lies within the exclusively owned 8-element token slice.
    let hi_ptr = unsafe { row_ptr.add(4) };
    // SAFETY: `hi_ptr..hi_ptr + 4` is valid and exclusively owned for 4 `f32` writes.
    unsafe { vst1q_f32(hi_ptr, hi) };
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn transpose_4x4_f32(rows: [float32x4_t; 4]) -> [float32x4_t; 4] {
    let t0 = vzip1q_f32(rows[0], rows[1]);
    let t1 = vzip2q_f32(rows[0], rows[1]);
    let t2 = vzip1q_f32(rows[2], rows[3]);
    let t3 = vzip2q_f32(rows[2], rows[3]);
    let u0 = vreinterpretq_f32_u64(vzip1q_u64(
        vreinterpretq_u64_f32(t0),
        vreinterpretq_u64_f32(t2),
    ));
    let u1 = vreinterpretq_f32_u64(vzip2q_u64(
        vreinterpretq_u64_f32(t0),
        vreinterpretq_u64_f32(t2),
    ));
    let u2 = vreinterpretq_f32_u64(vzip1q_u64(
        vreinterpretq_u64_f32(t1),
        vreinterpretq_u64_f32(t3),
    ));
    let u3 = vreinterpretq_f32_u64(vzip2q_u64(
        vreinterpretq_u64_f32(t1),
        vreinterpretq_u64_f32(t3),
    ));
    [u0, u1, u2, u3]
}

/// Repacks an 8-row-aligned `Q8_0` weight matrix (`out_dim % 8 == 0`, `in_dim % 32 == 0`)
/// into contiguous 8-row strip blocks (`REPACKED_Q8_0_8_BLOCK_BYTES = 272` bytes each).
///
/// Returns `None` if dimensions are unaligned, `src.len()` mismatches, or any `binary16`
/// block scale is non-finite.
///
/// Each 8x32 block stores `[d_f16: [u8; 16], qs: [[u8; 32]; 8]]`.
#[must_use]
pub fn repack_q8_0_8rows(src: &[u8], in_dim: usize, out_dim: usize) -> Option<Vec<u8>> {
    let blocks = q8_0_repack_blocks(src, in_dim, out_dim)?;
    // Eight raw Q8_0 blocks have the same size as one repacked block.
    let mut out = Vec::new();
    out.try_reserve_exact(src.len()).ok()?;
    out.resize(src.len(), 0);
    repack_q8_0_blocks(src, blocks, &mut out).then_some(out)
}

/// Repacks aligned `Q8_0` rows into an equally sized caller-owned destination.
///
/// Returns `false` for invalid dimensions, lengths or non-finite scales. The
/// destination may be partially written on a scale failure.
#[must_use]
pub fn repack_q8_0_8rows_into(src: &[u8], in_dim: usize, out_dim: usize, out: &mut [u8]) -> bool {
    if out.len() != src.len() {
        return false;
    }
    let Some(blocks) = q8_0_repack_blocks(src, in_dim, out_dim) else {
        return false;
    };
    repack_q8_0_blocks(src, blocks, out)
}

fn q8_0_repack_blocks(src: &[u8], in_dim: usize, out_dim: usize) -> Option<usize> {
    if in_dim == 0 || out_dim == 0 || !in_dim.is_multiple_of(32) || !out_dim.is_multiple_of(8) {
        return None;
    }
    let blocks = in_dim / 32;
    let row_bytes = blocks.checked_mul(Q8_0_BLOCK_BYTES)?;
    let expected_src = out_dim.checked_mul(row_bytes)?;
    (src.len() == expected_src).then_some(blocks)
}

fn repack_q8_0_blocks(src: &[u8], blocks: usize, out: &mut [u8]) -> bool {
    let src_blocks = src.as_chunks::<Q8_0_BLOCK_BYTES>().0;
    let (out_blocks, _) = out.as_chunks_mut::<REPACKED_Q8_0_8_BLOCK_BYTES>();
    for (strip_idx, strip) in out_blocks.chunks_exact_mut(blocks).enumerate() {
        let base_row = strip_idx * 8;
        for (blk_idx, dst) in strip.iter_mut().enumerate() {
            for r in 0..8 {
                let blk = &src_blocks[(base_row + r) * blocks + blk_idx];
                let scale_bits = u16::from_le_bytes([blk[0], blk[1]]);
                if (scale_bits & 0x7c00) == 0x7c00 {
                    return false;
                }
                dst[r * 2] = blk[0];
                dst[r * 2 + 1] = blk[1];
                let qs_off = 16 + r * 32;
                dst[qs_off..qs_off + 32].copy_from_slice(&blk[2..34]);
            }
        }
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn prefetch_repacked_q8_0_8_block(block: &[u8; 272]) {
    let ptr = block.as_ptr();
    for off in [0_usize, 64, 128, 192, 256] {
        prefetch_l1(ptr.wrapping_add(off));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn repacked_q8_0_8_finite_scales_block_prod_loaded(
    block: &[u8; 272],
    a0: int8x16_t,
    a1: int8x16_t,
    act_scale: float32x4_t,
    zero_i32: int32x4_t,
) -> (float32x4_t, float32x4_t) {
    let d_half = vreinterpretq_f16_u16(load_u16x8(&block[0..16].as_chunks::<16>().0[0]));
    let w_scale_lo = vcvt_f32_f16(vget_low_f16(d_half));
    let w_scale_hi = vcvt_high_f32_f16(d_half);

    let qs_halves = block[16..272].as_chunks::<16>().0;
    let mut dots_lo_arr = [zero_i32; 4];
    for r in 0..4 {
        let w0 = vreinterpretq_s8_u8(load_u8x16(&qs_halves[r * 2]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&qs_halves[r * 2 + 1]));
        dots_lo_arr[r] = vdotq_s32(vdotq_s32(zero_i32, w0, a0), w1, a1);
    }
    let dots_lo = vpaddq_s32(
        vpaddq_s32(dots_lo_arr[0], dots_lo_arr[1]),
        vpaddq_s32(dots_lo_arr[2], dots_lo_arr[3]),
    );

    let mut dots_hi_arr = [zero_i32; 4];
    for r in 0..4 {
        let w0 = vreinterpretq_s8_u8(load_u8x16(&qs_halves[(r + 4) * 2]));
        let w1 = vreinterpretq_s8_u8(load_u8x16(&qs_halves[(r + 4) * 2 + 1]));
        dots_hi_arr[r] = vdotq_s32(vdotq_s32(zero_i32, w0, a0), w1, a1);
    }
    let dots_hi = vpaddq_s32(
        vpaddq_s32(dots_hi_arr[0], dots_hi_arr[1]),
        vpaddq_s32(dots_hi_arr[2], dots_hi_arr[3]),
    );

    let prod_lo = vmulq_f32(w_scale_lo, vmulq_f32(act_scale, vcvtq_f32_s32(dots_lo)));
    let prod_hi = vmulq_f32(w_scale_hi, vmulq_f32(act_scale, vcvtq_f32_s32(dots_hi)));
    (prod_lo, prod_hi)
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn repacked_q8_0_8_finite_scales_block_prod(
    block: &[u8; 272],
    ab: &Q8_0ActBlock,
    zero_i32: int32x4_t,
) -> (float32x4_t, float32x4_t) {
    let act_scale = vdupq_n_f32(ab.d);
    let a_halves = ab.qs.as_chunks::<16>().0;
    let a0 = load_s8x16(&a_halves[0]);
    let a1 = load_s8x16(&a_halves[1]);
    repacked_q8_0_8_finite_scales_block_prod_loaded(block, a0, a1, act_scale, zero_i32)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_repacked_q8_0_8_finite_scales_strips_dotprod(
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_0ActBlock],
    out: &mut [f32],
) {
    let total_blocks = act.len();
    let strip_bytes = total_blocks * REPACKED_Q8_0_8_BLOCK_BYTES;
    let zero_i32 = vdupq_n_s32(0);

    for strip_idx in 0..strip_count {
        let strip_off = (start_strip + strip_idx) * strip_bytes;
        let blocks = data[strip_off..strip_off + strip_bytes]
            .as_chunks::<272>()
            .0;
        let next_blocks = (strip_idx + 1 < strip_count).then(|| {
            data[strip_off + strip_bytes..strip_off + 2 * strip_bytes]
                .as_chunks::<272>()
                .0
        });

        let mut acc_lo = vdupq_n_f32(0.0_f32);
        let mut acc_hi = vdupq_n_f32(0.0_f32);
        let mut idx = 0_usize;
        while idx + 1 < total_blocks {
            if idx + 4 < total_blocks {
                prefetch_repacked_q8_0_8_block(&blocks[idx + 4]);
            } else if let Some(next) = next_blocks {
                let next_idx = if total_blocks < 4 {
                    0
                } else {
                    idx + 4 - total_blocks
                };
                if next_idx < total_blocks {
                    prefetch_repacked_q8_0_8_block(&next[next_idx]);
                }
            }
            let (p0_lo, p0_hi) =
                repacked_q8_0_8_finite_scales_block_prod(&blocks[idx], &act[idx], zero_i32);
            let (p1_lo, p1_hi) =
                repacked_q8_0_8_finite_scales_block_prod(&blocks[idx + 1], &act[idx + 1], zero_i32);
            acc_lo = vaddq_f32(acc_lo, p0_lo);
            acc_hi = vaddq_f32(acc_hi, p0_hi);
            acc_lo = vaddq_f32(acc_lo, p1_lo);
            acc_hi = vaddq_f32(acc_hi, p1_hi);
            idx += 2;
        }
        if idx < total_blocks {
            if let Some(next) = next_blocks
                && total_blocks <= 4
            {
                prefetch_repacked_q8_0_8_block(&next[0]);
            }
            let (p_lo, p_hi) =
                repacked_q8_0_8_finite_scales_block_prod(&blocks[idx], &act[idx], zero_i32);
            acc_lo = vaddq_f32(acc_lo, p_lo);
            acc_hi = vaddq_f32(acc_hi, p_hi);
        }

        let dst = out[strip_idx * 8..(strip_idx + 1) * 8]
            .as_chunks_mut::<4>()
            .0;
        store_f32x4(acc_lo, &mut dst[0]);
        store_f32x4(acc_hi, &mut dst[1]);
    }
}

fn dot_repacked_q8_0_8_portable(strip: &[u8], act: &[Q8_0ActBlock]) -> [f32; 8] {
    let mut acc = [0.0_f32; 8];
    for (block, ab) in strip.as_chunks::<272>().0.iter().zip(act.iter()) {
        let d_bits: [u16; 8] =
            std::array::from_fn(|r| u16::from_le_bytes([block[r * 2], block[r * 2 + 1]]));
        let d_w = bonsai_neon_dot::widen_f16_eight(&d_bits);
        let d_act = ab.d;
        for r in 0..8 {
            let qs = &block[16 + r * 32..16 + (r + 1) * 32];
            let mut sumi = 0_i32;
            for (&w, &a) in qs.iter().zip(ab.qs.iter()) {
                sumi += i32::from(w.cast_signed()) * i32::from(a);
            }
            #[expect(
                clippy::cast_precision_loss,
                clippy::as_conversions,
                reason = "i32 block sum converts identically to ARM64 SCVTF matching dot_q8_0_row."
            )]
            let dot_f32 = sumi as f32;
            let dw = d_w[r / 4][r % 4];
            acc[r] += dw * (d_act * dot_f32);
        }
    }
    acc
}

/// Computes an 8-row repacked finite-scale `Q8_0` strip dot product (`0-ULP` vs `dot_q8_0_row`).
#[must_use]
pub fn dot_repacked_q8_0_8_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    act: &[Q8_0ActBlock],
) -> [f32; 8] {
    if strip.len() != act.len().saturating_mul(REPACKED_Q8_0_8_BLOCK_BYTES) {
        return [0.0; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        let mut out = [0.0_f32; 8];
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and `strip.len()` was validated above.
        unsafe {
            dot_repacked_q8_0_8_finite_scales_strips_dotprod(strip, 0, 1, act, &mut out);
        }
        return out;
    }
    let _ = caps;
    dot_repacked_q8_0_8_portable(strip, act)
}

/// Computes `strip_count` contiguous 8-row repacked finite-scale `Q8_0` strips starting at
/// `start_strip` with cross-strip linear prefetching (`0-ULP` vs `dot_q8_0_row`).
pub fn dot_repacked_q8_0_8_finite_scales_strips(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_0ActBlock],
    out: &mut [f32],
) {
    if strip_count == 0 {
        return;
    }
    let Some(total_rows) = strip_count.checked_mul(8) else {
        return;
    };
    let Some(end_strip) = start_strip.checked_add(strip_count) else {
        return;
    };
    let Some(strip_bytes) = act.len().checked_mul(REPACKED_Q8_0_8_BLOCK_BYTES) else {
        return;
    };
    let Some(required_bytes) = end_strip.checked_mul(strip_bytes) else {
        return;
    };
    if out.len() < total_rows || data.len() < required_bytes {
        return;
    }
    if act.is_empty() {
        out[..total_rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and all strip/byte/output bounds were validated above.
        unsafe {
            dot_repacked_q8_0_8_finite_scales_strips_dotprod(
                data,
                start_strip,
                strip_count,
                act,
                out,
            );
        }
        return;
    }
    let _ = caps;
    for strip_idx in 0..strip_count {
        let strip_off = (start_strip + strip_idx) * strip_bytes;
        let strip = &data[strip_off..strip_off + strip_bytes];
        let vals = dot_repacked_q8_0_8_portable(strip, act);
        out[strip_idx * 8..(strip_idx + 1) * 8].copy_from_slice(&vals);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_repacked_q8_0_16_finite_scales_strips_dotprod(
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_0ActBlock],
    out: &mut [f32],
) {
    let total_blocks = act.len();
    let strip_bytes = total_blocks * REPACKED_Q8_0_8_BLOCK_BYTES;
    let pairs = strip_count / 2;
    let has_tail = (strip_count & 1) != 0;
    let zero_i32 = vdupq_n_s32(0);

    for pair_idx in 0..pairs {
        let s0_off = (start_strip + pair_idx * 2) * strip_bytes;
        let s1_off = s0_off + strip_bytes;
        let strip0 = data[s0_off..s0_off + strip_bytes].as_chunks::<272>().0;
        let strip1 = data[s1_off..s1_off + strip_bytes].as_chunks::<272>().0;
        let has_next0 = pair_idx + 1 < pairs || has_tail;
        let has_next1 = pair_idx + 1 < pairs;
        let next0 = has_next0.then(|| {
            data[s1_off + strip_bytes..s1_off + 2 * strip_bytes]
                .as_chunks::<272>()
                .0
        });
        let next1 = has_next1.then(|| {
            data[s1_off + 2 * strip_bytes..s1_off + 3 * strip_bytes]
                .as_chunks::<272>()
                .0
        });

        let mut acc0 = vdupq_n_f32(0.0_f32);
        let mut acc1 = vdupq_n_f32(0.0_f32);
        let mut acc2 = vdupq_n_f32(0.0_f32);
        let mut acc3 = vdupq_n_f32(0.0_f32);

        for (idx, ab) in act.iter().enumerate() {
            if idx + 4 < total_blocks {
                prefetch_repacked_q8_0_8_block(&strip0[idx + 4]);
                prefetch_repacked_q8_0_8_block(&strip1[idx + 4]);
            } else if let Some(n0) = next0 {
                let next_idx = if total_blocks < 4 {
                    0
                } else {
                    idx + 4 - total_blocks
                };
                if (total_blocks >= 4 || idx == 0) && next_idx < total_blocks {
                    prefetch_repacked_q8_0_8_block(&n0[next_idx]);
                    if let Some(n1) = next1 {
                        prefetch_repacked_q8_0_8_block(&n1[next_idx]);
                    }
                }
            }

            let a_halves = ab.qs.as_chunks::<16>().0;
            let a0 = load_s8x16(&a_halves[0]);
            let a1 = load_s8x16(&a_halves[1]);
            let act_scale = vdupq_n_f32(ab.d);

            let (p0, p1) = repacked_q8_0_8_finite_scales_block_prod_loaded(
                &strip0[idx],
                a0,
                a1,
                act_scale,
                zero_i32,
            );
            acc0 = vaddq_f32(acc0, p0);
            acc1 = vaddq_f32(acc1, p1);

            let (p2, p3) = repacked_q8_0_8_finite_scales_block_prod_loaded(
                &strip1[idx],
                a0,
                a1,
                act_scale,
                zero_i32,
            );
            acc2 = vaddq_f32(acc2, p2);
            acc3 = vaddq_f32(acc3, p3);
        }

        let dst = out[pair_idx * 16..(pair_idx + 1) * 16]
            .as_chunks_mut::<4>()
            .0;
        store_f32x4(acc0, &mut dst[0]);
        store_f32x4(acc1, &mut dst[1]);
        store_f32x4(acc2, &mut dst[2]);
        store_f32x4(acc3, &mut dst[3]);
    }

    if has_tail {
        dot_repacked_q8_0_8_finite_scales_strips_dotprod(
            data,
            start_strip + pairs * 2,
            1,
            act,
            &mut out[pairs * 16..pairs * 16 + 8],
        );
    }
}

/// Computes `strip_count` contiguous 8-row repacked finite-scale `Q8_0` strips starting at
/// `start_strip` in 16-row `SDOT` pairs (reading two adjacent 8-row strips per iteration and
/// falling back to 8-row for an odd trailing strip) (`0-ULP` vs `dot_q8_0_row`).
pub fn dot_repacked_q8_0_16_finite_scales_strips(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_0ActBlock],
    out: &mut [f32],
) {
    if strip_count == 0 {
        return;
    }
    let Some(total_rows) = strip_count.checked_mul(8) else {
        return;
    };
    let Some(end_strip) = start_strip.checked_add(strip_count) else {
        return;
    };
    let Some(strip_bytes) = act.len().checked_mul(REPACKED_Q8_0_8_BLOCK_BYTES) else {
        return;
    };
    let Some(required_bytes) = end_strip.checked_mul(strip_bytes) else {
        return;
    };
    if out.len() < total_rows || data.len() < required_bytes {
        return;
    }
    if act.is_empty() {
        out[..total_rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and all strip/byte/output bounds were validated above.
        unsafe {
            dot_repacked_q8_0_16_finite_scales_strips_dotprod(
                data,
                start_strip,
                strip_count,
                act,
                out,
            );
        }
        return;
    }
    dot_repacked_q8_0_8_finite_scales_strips(caps, data, start_strip, strip_count, act, out);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_repacked_q8_0_8_finite_scales_i8mm<const TOKENS: usize, const COL_PAIRS: usize>(
    strip: &[u8],
    acts: [&[Q8_0ActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    let strip_blocks = strip.as_chunks::<272>().0;
    let total_blocks = strip_blocks.len();
    let mut acc = [[vdupq_n_f32(0.0_f32); COL_PAIRS]; 4];

    for (idx, block) in strip_blocks.iter().enumerate() {
        if idx + 2 < total_blocks {
            prefetch_repacked_q8_0_8_block(&strip_blocks[idx + 2]);
        }
        let d_half = vreinterpretq_f16_u16(load_u16x8(&block[0..16].as_chunks::<16>().0[0]));
        let ws_lo = vcvt_f32_f16(vget_low_f16(d_half));
        let ws_hi = vcvt_high_f32_f16(d_half);
        let d_w_pairs = [
            vzip1q_f32(ws_lo, ws_lo),
            vzip2q_f32(ws_lo, ws_lo),
            vzip1q_f32(ws_hi, ws_hi),
            vzip2q_f32(ws_hi, ws_hi),
        ];

        let d_act_arr: [[f32; 4]; COL_PAIRS] = std::array::from_fn(|cp| {
            let d0 = acts[cp * 2][idx].d;
            let d1 = acts[cp * 2 + 1][idx].d;
            [d0, d1, d0, d1]
        });

        let mut packed_a = [[[vdupq_n_s8(0); 2]; COL_PAIRS]; 2];
        for (half, half_a) in packed_a.iter_mut().enumerate() {
            for (cp, pair_a) in half_a.iter_mut().enumerate() {
                let a_even = load_s8x16(&acts[cp * 2][idx].qs.as_chunks::<16>().0[half]);
                let a_odd = load_s8x16(&acts[cp * 2 + 1][idx].qs.as_chunks::<16>().0[half]);
                *pair_a = [
                    vcombine_s8(vget_low_s8(a_even), vget_low_s8(a_odd)),
                    vcombine_s8(vget_high_s8(a_even), vget_high_s8(a_odd)),
                ];
            }
        }

        let qs_halves = block[16..272].as_chunks::<16>().0;
        for rp in 0..4 {
            let mut c_rp = [vdupq_n_s32(0); COL_PAIRS];
            let base_half = rp * 4;
            for (half, half_a) in packed_a.iter().enumerate() {
                let w_even = vreinterpretq_s8_u8(load_u8x16(&qs_halves[base_half + half]));
                let w_odd = vreinterpretq_s8_u8(load_u8x16(&qs_halves[base_half + 2 + half]));
                let w_lo = vcombine_s8(vget_low_s8(w_even), vget_low_s8(w_odd));
                let w_hi = vcombine_s8(vget_high_s8(w_even), vget_high_s8(w_odd));
                for (cp, &[a_lo, a_hi]) in half_a.iter().enumerate() {
                    c_rp[cp] = smmla_s32(smmla_s32(c_rp[cp], w_lo, a_lo), w_hi, a_hi);
                }
            }
            for (cp, &c_vec) in c_rp.iter().enumerate() {
                let dot_f32 = vcvtq_f32_s32(c_vec);
                let d_act_v = load_f32x4(&d_act_arr[cp]);
                let prod = vmulq_f32(d_w_pairs[rp], vmulq_f32(d_act_v, dot_f32));
                acc[rp][cp] = vaddq_f32(acc[rp][cp], prod);
            }
        }
    }

    let mut out = [[0.0_f32; TOKENS]; 8];
    for (rp, pair_acc) in acc.iter().enumerate() {
        for (cp, &tile_v) in pair_acc.iter().enumerate() {
            let mut tile = [0.0_f32; 4];
            store_f32x4(tile_v, &mut tile);
            out[rp * 2][cp * 2] = tile[0];
            out[rp * 2][cp * 2 + 1] = tile[1];
            out[rp * 2 + 1][cp * 2] = tile[2];
            out[rp * 2 + 1][cp * 2 + 1] = tile[3];
        }
    }
    out
}

fn gemm_repacked_q8_0_8_8x_dispatch<const TOKENS: usize, const COL_PAIRS: usize>(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_0ActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    let blocks = acts[0].len();
    let Some(expected) = blocks.checked_mul(REPACKED_Q8_0_8_BLOCK_BYTES) else {
        return [[0.0; TOKENS]; 8];
    };
    if acts.iter().any(|act| act.len() != blocks) || strip.len() != expected {
        return [[0.0; TOKENS]; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`.
        return unsafe {
            gemm_repacked_q8_0_8_finite_scales_i8mm::<TOKENS, COL_PAIRS>(strip, acts)
        };
    }
    let cols: [[f32; 8]; TOKENS] =
        std::array::from_fn(|t| dot_repacked_q8_0_8_finite_scales(caps, strip, acts[t]));
    std::array::from_fn(|r| std::array::from_fn(|t| cols[t][r]))
}

/// Computes an 8-row by 8-token repacked `Q8_0` strip tile (`I8MM` `SMMLA` or exact fallback).
#[must_use]
pub fn gemm_repacked_q8_0_8_8x8(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_0ActBlock]; 8],
) -> [[f32; 8]; 8] {
    gemm_repacked_q8_0_8_8x_dispatch::<8, 4>(caps, strip, acts)
}

/// Computes an 8-row by 4-token repacked `Q8_0` strip tile (`I8MM` `SMMLA` or exact fallback).
#[must_use]
pub fn gemm_repacked_q8_0_8_8x4(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_0ActBlock]; 4],
) -> [[f32; 4]; 8] {
    gemm_repacked_q8_0_8_8x_dispatch::<4, 2>(caps, strip, acts)
}

/// Computes an 8-row by 2-token repacked `Q8_0` strip tile (`I8MM` `SMMLA` or exact fallback).
#[must_use]
pub fn gemm_repacked_q8_0_8_8x2(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_0ActBlock]; 2],
) -> [[f32; 2]; 8] {
    gemm_repacked_q8_0_8_8x_dispatch::<2, 1>(caps, strip, acts)
}

fn gemm_q8_0_8x_dispatch<const FINITE_SCALES: bool, const TOKENS: usize, const COL_PAIRS: usize>(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_0ActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    let blocks = acts[0].len();
    if acts.iter().any(|act| act.len() != blocks) || !valid_q8_rows(&rows, blocks) {
        return [[0.0; TOKENS]; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`.
        return unsafe { gemm_q8_0_8x_i8mm::<FINITE_SCALES, TOKENS, COL_PAIRS>(rows, acts) };
    }
    let cols: [[f32; 8]; TOKENS] = std::array::from_fn(|t| {
        if FINITE_SCALES {
            dot_q8_0_8rows_finite_scales(caps, rows, acts[t])
        } else {
            dot_q8_0_8rows(caps, rows, acts[t])
        }
    });
    std::array::from_fn(|r| std::array::from_fn(|t| cols[t][r]))
}

/// Computes an 8-row by 8-token `Q8_0` tile using `I8MM` (`SMMLA`) or exact `SDOT`/portable fallback.
#[must_use]
pub fn gemm_q8_0_8x8(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_0ActBlock]; 8],
) -> [[f32; 8]; 8] {
    gemm_q8_0_8x_dispatch::<false, 8, 4>(caps, rows, acts)
}

/// Computes an 8-row by 4-token `Q8_0` tile using `I8MM` (`SMMLA`) or exact `SDOT`/portable fallback.
#[must_use]
pub fn gemm_q8_0_8x4(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_0ActBlock]; 4],
) -> [[f32; 4]; 8] {
    gemm_q8_0_8x_dispatch::<false, 4, 2>(caps, rows, acts)
}

/// Computes an 8-row by 2-token `Q8_0` tile using `I8MM` (`SMMLA`) or exact `SDOT`/portable fallback.
#[must_use]
pub fn gemm_q8_0_8x2(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_0ActBlock]; 2],
) -> [[f32; 2]; 8] {
    gemm_q8_0_8x_dispatch::<false, 2, 1>(caps, rows, acts)
}

/// Computes an 8-row by 8-token finite-scale `Q8_0` tile using `I8MM` (`SMMLA`) + `vld1q_lane_u16`
/// or exact `SDOT`/portable fallback (`0-ULP` vs `dot_q8_0_row`).
#[must_use]
pub fn gemm_q8_0_8x8_finite_scales(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_0ActBlock]; 8],
) -> [[f32; 8]; 8] {
    gemm_q8_0_8x_dispatch::<true, 8, 4>(caps, rows, acts)
}

/// Computes an 8-row by 4-token finite-scale `Q8_0` tile using `I8MM` (`SMMLA`) + `vld1q_lane_u16`
/// or exact `SDOT`/portable fallback (`0-ULP` vs `dot_q8_0_row`).
#[must_use]
pub fn gemm_q8_0_8x4_finite_scales(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_0ActBlock]; 4],
) -> [[f32; 4]; 8] {
    gemm_q8_0_8x_dispatch::<true, 4, 2>(caps, rows, acts)
}

/// Computes an 8-row by 2-token finite-scale `Q8_0` tile using `I8MM` (`SMMLA`) + `vld1q_lane_u16`
/// or exact `SDOT`/portable fallback (`0-ULP` vs `dot_q8_0_row`).
#[must_use]
pub fn gemm_q8_0_8x2_finite_scales(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_0ActBlock]; 2],
) -> [[f32; 2]; 8] {
    gemm_q8_0_8x_dispatch::<true, 2, 1>(caps, rows, acts)
}

/// Pre-interleaved 8-token `Q8_0` activation panel for `I8MM` (`SMMLA`) GEMM.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct Q8_0ActPanel8 {
    /// Paired token activation scales `[d0, d1, d0, d1]` for each column pair `0..4`.
    pub d_pairs: [[f32; 4]; 4],
    /// Pre-interleaved signed activation bytes `[half][col_pair][lo_hi][16]` for `SMMLA`.
    pub qs: [[[[i8; 16]; 2]; 4]; 2],
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
fn pack_q8_0_act_panels8_neon(
    acts: &[Q8_0ActBlock],
    blocks: usize,
    panel_count: usize,
    panels: &mut [Q8_0ActPanel8],
) {
    for p in 0..panel_count {
        let panel_dst = &mut panels[p * blocks..(p + 1) * blocks];
        let tok_base = p * 8;
        for (k, dst) in panel_dst.iter_mut().enumerate() {
            for cp in 0..4 {
                let a_even = &acts[(tok_base + cp * 2) * blocks + k];
                let a_odd = &acts[(tok_base + cp * 2 + 1) * blocks + k];
                dst.d_pairs[cp] = [a_even.d, a_odd.d, a_even.d, a_odd.d];
                let e_halves = a_even.qs.as_chunks::<16>().0;
                let o_halves = a_odd.qs.as_chunks::<16>().0;
                for half in 0..2 {
                    let e = load_s8x16(&e_halves[half]);
                    let o = load_s8x16(&o_halves[half]);
                    store_s8x16(
                        vcombine_s8(vget_low_s8(e), vget_low_s8(o)),
                        &mut dst.qs[half][cp][0],
                    );
                    store_s8x16(
                        vcombine_s8(vget_high_s8(e), vget_high_s8(o)),
                        &mut dst.qs[half][cp][1],
                    );
                }
            }
        }
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn pack_q8_0_act_panels8_portable(
    acts: &[Q8_0ActBlock],
    blocks: usize,
    panel_count: usize,
    panels: &mut [Q8_0ActPanel8],
) {
    for p in 0..panel_count {
        let panel_dst = &mut panels[p * blocks..(p + 1) * blocks];
        let tok_base = p * 8;
        for (k, dst) in panel_dst.iter_mut().enumerate() {
            for cp in 0..4 {
                let a_even = &acts[(tok_base + cp * 2) * blocks + k];
                let a_odd = &acts[(tok_base + cp * 2 + 1) * blocks + k];
                dst.d_pairs[cp] = [a_even.d, a_odd.d, a_even.d, a_odd.d];
                for half in 0..2 {
                    let h = half * 16;
                    dst.qs[half][cp][0][0..8].copy_from_slice(&a_even.qs[h..h + 8]);
                    dst.qs[half][cp][0][8..16].copy_from_slice(&a_odd.qs[h..h + 8]);
                    dst.qs[half][cp][1][0..8].copy_from_slice(&a_even.qs[h + 8..h + 16]);
                    dst.qs[half][cp][1][8..16].copy_from_slice(&a_odd.qs[h + 8..h + 16]);
                }
            }
        }
    }
}

/// Pre-packs `panel_count * 8` tokens of `Q8_0ActBlock`s (`acts`) into `Q8_0ActPanel8`s
/// laid out as `[panel_idx * blocks + k]`.
pub fn pack_q8_0_act_panels8(
    acts: &[Q8_0ActBlock],
    blocks: usize,
    panel_count: usize,
    panels: &mut [Q8_0ActPanel8],
) {
    if blocks == 0 || panel_count == 0 {
        return;
    }
    let Some(min_acts) = panel_count
        .checked_mul(8)
        .and_then(|t| t.checked_mul(blocks))
    else {
        return;
    };
    let Some(needed_panels) = panel_count.checked_mul(blocks) else {
        return;
    };
    if acts.len() < min_acts || panels.len() < needed_panels {
        return;
    }
    let panels = &mut panels[..needed_panels];
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Baseline NEON is enabled by target configuration and slice bounds were checked above.
        unsafe { pack_q8_0_act_panels8_neon(acts, blocks, panel_count, panels) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        pack_q8_0_act_panels8_portable(acts, blocks, panel_count, panels);
    }
}

#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct UnpackedQ8WeightBlock {
    d_w_pairs: [[f32; 4]; 4],
    qs: [[[[i8; 16]; 2]; 2]; 4],
}

#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
struct UnpackedQ8WeightBlockSlots {
    d_w_pairs: [[core::mem::MaybeUninit<f32>; 4]; 4],
    qs: [[[[core::mem::MaybeUninit<i8>; 16]; 2]; 2]; 4],
}

#[cfg(target_arch = "aarch64")]
const _: () = {
    assert!(size_of::<UnpackedQ8WeightBlock>() == size_of::<UnpackedQ8WeightBlockSlots>());
    assert!(align_of::<UnpackedQ8WeightBlock>() == align_of::<UnpackedQ8WeightBlockSlots>());
};

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn unpack_q8_0_tile<const FINITE_SCALES: bool>(
    r_chunks: [&[[u8; 34]]; 8],
    k_base: usize,
    blocks: usize,
    w_tile: &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>],
) {
    for (k_local, wb_slot) in w_tile.iter_mut().enumerate() {
        let slots_ptr = wb_slot.as_mut_ptr().cast::<UnpackedQ8WeightBlockSlots>();
        // SAFETY: `UnpackedQ8WeightBlockSlots` has identical size, alignment, and field layout to
        // `UnpackedQ8WeightBlock`, and every field is `MaybeUninit`, so uninitialized backing bytes are valid.
        let wb = unsafe { &mut *slots_ptr };
        let idx = k_base + k_local;
        if idx + 4 < blocks {
            for r in &r_chunks {
                prefetch_l1(r[idx + 4].as_ptr());
            }
        }
        let blks: [&[u8; 34]; 8] = std::array::from_fn(|r| &r_chunks[r][idx]);
        let (ws_lo, ws_hi) = if FINITE_SCALES {
            let d_half = vreinterpretq_f16_u16(pack_8_f16_bytes_to_vec(blks));
            (
                vcvt_f32_f16(vget_low_f16(d_half)),
                vcvt_high_f32_f16(d_half),
            )
        } else {
            let d_bits: [u16; 8] = blks.map(|b| u16::from_le_bytes([b[0], b[1]]));
            widen_f16x8_neon(&d_bits)
        };
        store_f32x4_uninit(vzip1q_f32(ws_lo, ws_lo), &mut wb.d_w_pairs[0]);
        store_f32x4_uninit(vzip2q_f32(ws_lo, ws_lo), &mut wb.d_w_pairs[1]);
        store_f32x4_uninit(vzip1q_f32(ws_hi, ws_hi), &mut wb.d_w_pairs[2]);
        store_f32x4_uninit(vzip2q_f32(ws_hi, ws_hi), &mut wb.d_w_pairs[3]);

        for rp in 0..4 {
            let halves0 = blks[rp * 2][2..34].as_chunks::<16>().0;
            let halves1 = blks[rp * 2 + 1][2..34].as_chunks::<16>().0;
            for half in 0..2 {
                let w_even = vreinterpretq_s8_u8(load_u8x16(&halves0[half]));
                let w_odd = vreinterpretq_s8_u8(load_u8x16(&halves1[half]));
                store_s8x16_uninit(
                    vcombine_s8(vget_low_s8(w_even), vget_low_s8(w_odd)),
                    &mut wb.qs[rp][half][0],
                );
                store_s8x16_uninit(
                    vcombine_s8(vget_high_s8(w_even), vget_high_s8(w_odd)),
                    &mut wb.qs[rp][half][1],
                );
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn unpack_repacked_q8_0_8_tile(
    strip_blocks: &[[u8; 272]],
    k_base: usize,
    blocks: usize,
    w_tile: &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>],
) {
    for (k_local, wb_slot) in w_tile.iter_mut().enumerate() {
        let slots_ptr = wb_slot.as_mut_ptr().cast::<UnpackedQ8WeightBlockSlots>();
        // SAFETY: `UnpackedQ8WeightBlockSlots` has identical size, alignment, and field layout to
        // `UnpackedQ8WeightBlock`, and every field is `MaybeUninit`, so uninitialized backing bytes are valid.
        let wb = unsafe { &mut *slots_ptr };
        let idx = k_base + k_local;
        if idx + 2 < blocks {
            prefetch_repacked_q8_0_8_block(&strip_blocks[idx + 2]);
        }
        let block = &strip_blocks[idx];
        let d_half = vreinterpretq_f16_u16(load_u16x8(&block[0..16].as_chunks::<16>().0[0]));
        let ws_lo = vcvt_f32_f16(vget_low_f16(d_half));
        let ws_hi = vcvt_high_f32_f16(d_half);
        store_f32x4_uninit(vzip1q_f32(ws_lo, ws_lo), &mut wb.d_w_pairs[0]);
        store_f32x4_uninit(vzip2q_f32(ws_lo, ws_lo), &mut wb.d_w_pairs[1]);
        store_f32x4_uninit(vzip1q_f32(ws_hi, ws_hi), &mut wb.d_w_pairs[2]);
        store_f32x4_uninit(vzip2q_f32(ws_hi, ws_hi), &mut wb.d_w_pairs[3]);

        let qs_halves = block[16..272].as_chunks::<16>().0;
        for rp in 0..4 {
            let base_half = rp * 4;
            for half in 0..2 {
                let w_even = vreinterpretq_s8_u8(load_u8x16(&qs_halves[base_half + half]));
                let w_odd = vreinterpretq_s8_u8(load_u8x16(&qs_halves[base_half + 2 + half]));
                store_s8x16_uninit(
                    vcombine_s8(vget_low_s8(w_even), vget_low_s8(w_odd)),
                    &mut wb.qs[rp][half][0],
                );
                store_s8x16_uninit(
                    vcombine_s8(vget_high_s8(w_even), vget_high_s8(w_odd)),
                    &mut wb.qs[rp][half][1],
                );
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,i8mm")]
#[expect(
    clippy::too_many_arguments,
    reason = "Shares the tiled Q8_0 I8MM pass between single-strip and multi-strip callers."
)]
fn gemm_q8_0_8x_panels_i8mm_pass(
    w_tile: &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>],
    acc_buf: &mut [core::mem::MaybeUninit<[[[f32; 4]; 4]; 4]>],
    panels: &[Q8_0ActPanel8],
    p_base: usize,
    total_tokens: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
    unpack_tile: &mut (impl FnMut(usize, &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>]) + ?Sized),
) -> bool {
    for slot in acc_buf.iter_mut() {
        slot.write([[[0.0_f32; 4]; 4]; 4]);
    }
    let acc_init = assume_init_slice_mut(acc_buf);
    let k_tile = w_tile.len();
    for k_base in (0..blocks).step_by(k_tile) {
        let k_len = (blocks - k_base).min(k_tile);
        unpack_tile(k_base, &mut w_tile[..k_len]);
        let w_init = assume_init_slice(&w_tile[..k_len]);

        for (p_local, p_acc) in acc_init.iter_mut().enumerate() {
            let p_idx = p_base + p_local;
            let p_panels = &panels[p_idx * blocks + k_base..p_idx * blocks + k_base + k_len];
            for cp_half in 0..2 {
                let cp0 = cp_half * 2;
                let cp1 = cp0 + 1;
                let mut acc00 = load_f32x4(&p_acc[0][cp0]);
                let mut acc01 = load_f32x4(&p_acc[0][cp1]);
                let mut acc10 = load_f32x4(&p_acc[1][cp0]);
                let mut acc11 = load_f32x4(&p_acc[1][cp1]);
                let mut acc20 = load_f32x4(&p_acc[2][cp0]);
                let mut acc21 = load_f32x4(&p_acc[2][cp1]);
                let mut acc30 = load_f32x4(&p_acc[3][cp0]);
                let mut acc31 = load_f32x4(&p_acc[3][cp1]);

                for (wb, ap) in w_init.iter().zip(p_panels.iter()) {
                    let a0_lo = load_s8x16(&ap.qs[0][cp0][0]);
                    let a0_hi = load_s8x16(&ap.qs[0][cp0][1]);
                    let a1_lo = load_s8x16(&ap.qs[0][cp1][0]);
                    let a1_hi = load_s8x16(&ap.qs[0][cp1][1]);

                    let w00_lo = load_s8x16(&wb.qs[0][0][0]);
                    let w00_hi = load_s8x16(&wb.qs[0][0][1]);
                    let mut c00 =
                        smmla_s32(smmla_s32(vdupq_n_s32(0), w00_lo, a0_lo), w00_hi, a0_hi);
                    let mut c01 =
                        smmla_s32(smmla_s32(vdupq_n_s32(0), w00_lo, a1_lo), w00_hi, a1_hi);

                    let w10_lo = load_s8x16(&wb.qs[1][0][0]);
                    let w10_hi = load_s8x16(&wb.qs[1][0][1]);
                    let mut c10 =
                        smmla_s32(smmla_s32(vdupq_n_s32(0), w10_lo, a0_lo), w10_hi, a0_hi);
                    let mut c11 =
                        smmla_s32(smmla_s32(vdupq_n_s32(0), w10_lo, a1_lo), w10_hi, a1_hi);

                    let w20_lo = load_s8x16(&wb.qs[2][0][0]);
                    let w20_hi = load_s8x16(&wb.qs[2][0][1]);
                    let mut c20 =
                        smmla_s32(smmla_s32(vdupq_n_s32(0), w20_lo, a0_lo), w20_hi, a0_hi);
                    let mut c21 =
                        smmla_s32(smmla_s32(vdupq_n_s32(0), w20_lo, a1_lo), w20_hi, a1_hi);

                    let w30_lo = load_s8x16(&wb.qs[3][0][0]);
                    let w30_hi = load_s8x16(&wb.qs[3][0][1]);
                    let mut c30 =
                        smmla_s32(smmla_s32(vdupq_n_s32(0), w30_lo, a0_lo), w30_hi, a0_hi);
                    let mut c31 =
                        smmla_s32(smmla_s32(vdupq_n_s32(0), w30_lo, a1_lo), w30_hi, a1_hi);

                    let b0_lo = load_s8x16(&ap.qs[1][cp0][0]);
                    let b0_hi = load_s8x16(&ap.qs[1][cp0][1]);
                    let b1_lo = load_s8x16(&ap.qs[1][cp1][0]);
                    let b1_hi = load_s8x16(&ap.qs[1][cp1][1]);

                    let w01_lo = load_s8x16(&wb.qs[0][1][0]);
                    let w01_hi = load_s8x16(&wb.qs[0][1][1]);
                    c00 = smmla_s32(smmla_s32(c00, w01_lo, b0_lo), w01_hi, b0_hi);
                    c01 = smmla_s32(smmla_s32(c01, w01_lo, b1_lo), w01_hi, b1_hi);

                    let w11_lo = load_s8x16(&wb.qs[1][1][0]);
                    let w11_hi = load_s8x16(&wb.qs[1][1][1]);
                    c10 = smmla_s32(smmla_s32(c10, w11_lo, b0_lo), w11_hi, b0_hi);
                    c11 = smmla_s32(smmla_s32(c11, w11_lo, b1_lo), w11_hi, b1_hi);

                    let w21_lo = load_s8x16(&wb.qs[2][1][0]);
                    let w21_hi = load_s8x16(&wb.qs[2][1][1]);
                    c20 = smmla_s32(smmla_s32(c20, w21_lo, b0_lo), w21_hi, b0_hi);
                    c21 = smmla_s32(smmla_s32(c21, w21_lo, b1_lo), w21_hi, b1_hi);

                    let w31_lo = load_s8x16(&wb.qs[3][1][0]);
                    let w31_hi = load_s8x16(&wb.qs[3][1][1]);
                    c30 = smmla_s32(smmla_s32(c30, w31_lo, b0_lo), w31_hi, b0_hi);
                    c31 = smmla_s32(smmla_s32(c31, w31_lo, b1_lo), w31_hi, b1_hi);

                    let d_act0 = load_f32x4(&ap.d_pairs[cp0]);
                    let d_act1 = load_f32x4(&ap.d_pairs[cp1]);

                    let dw0 = load_f32x4(&wb.d_w_pairs[0]);
                    acc00 = vaddq_f32(acc00, vmulq_f32(dw0, vmulq_f32(d_act0, vcvtq_f32_s32(c00))));
                    acc01 = vaddq_f32(acc01, vmulq_f32(dw0, vmulq_f32(d_act1, vcvtq_f32_s32(c01))));

                    let dw1 = load_f32x4(&wb.d_w_pairs[1]);
                    acc10 = vaddq_f32(acc10, vmulq_f32(dw1, vmulq_f32(d_act0, vcvtq_f32_s32(c10))));
                    acc11 = vaddq_f32(acc11, vmulq_f32(dw1, vmulq_f32(d_act1, vcvtq_f32_s32(c11))));

                    let dw2 = load_f32x4(&wb.d_w_pairs[2]);
                    acc20 = vaddq_f32(acc20, vmulq_f32(dw2, vmulq_f32(d_act0, vcvtq_f32_s32(c20))));
                    acc21 = vaddq_f32(acc21, vmulq_f32(dw2, vmulq_f32(d_act1, vcvtq_f32_s32(c21))));

                    let dw3 = load_f32x4(&wb.d_w_pairs[3]);
                    acc30 = vaddq_f32(acc30, vmulq_f32(dw3, vmulq_f32(d_act0, vcvtq_f32_s32(c30))));
                    acc31 = vaddq_f32(acc31, vmulq_f32(dw3, vmulq_f32(d_act1, vcvtq_f32_s32(c31))));
                }

                store_f32x4(acc00, &mut p_acc[0][cp0]);
                store_f32x4(acc01, &mut p_acc[0][cp1]);
                store_f32x4(acc10, &mut p_acc[1][cp0]);
                store_f32x4(acc11, &mut p_acc[1][cp1]);
                store_f32x4(acc20, &mut p_acc[2][cp0]);
                store_f32x4(acc21, &mut p_acc[2][cp1]);
                store_f32x4(acc30, &mut p_acc[3][cp0]);
                store_f32x4(acc31, &mut p_acc[3][cp1]);
            }
        }
    }

    if let Some((dst_ptr, dst_stride, bias)) = target.scatter_ptr_and_bias(total_tokens) {
        let bias_pair = bias.map(|b| {
            let quads = b.as_chunks::<4>().0;
            (load_f32x4(&quads[0]), load_f32x4(&quads[1]))
        });
        let inf_v = vdupq_n_f32(f32::INFINITY);
        let mut finite_mask = vdupq_n_u32(u32::MAX);
        for (p_local, p_acc) in acc_init.iter().enumerate() {
            let t_off = (p_base + p_local) * 8;
            for cp in 0..4 {
                let a = load_f32x4(&p_acc[0][cp]);
                let b = load_f32x4(&p_acc[1][cp]);
                let c = load_f32x4(&p_acc[2][cp]);
                let d = load_f32x4(&p_acc[3][cp]);
                let t0_lo = vuzp1q_f32(a, b);
                let t0_hi = vuzp1q_f32(c, d);
                let t1_lo = vuzp2q_f32(a, b);
                let t1_hi = vuzp2q_f32(c, d);
                // SAFETY: `total_tokens` and `dst_stride` were validated by `scatter_ptr_and_bias`.
                unsafe {
                    store_scatter_token8(
                        dst_ptr,
                        dst_stride,
                        t_off + cp * 2,
                        t0_lo,
                        t0_hi,
                        bias_pair,
                        inf_v,
                        &mut finite_mask,
                    );
                }
                // SAFETY: `total_tokens` and `dst_stride` were validated by `scatter_ptr_and_bias`.
                unsafe {
                    store_scatter_token8(
                        dst_ptr,
                        dst_stride,
                        t_off + cp * 2 + 1,
                        t1_lo,
                        t1_hi,
                        bias_pair,
                        inf_v,
                        &mut finite_mask,
                    );
                }
            }
        }
        return vminvq_u32(finite_mask) == u32::MAX;
    }
    if let ScatterTarget::Rows {
        out_rows,
        row_stride,
    } = target
    {
        for (p_local, p_acc) in acc_init.iter().enumerate() {
            let t_off = (p_base + p_local) * 8;
            for (rp, pair_acc) in p_acc.iter().enumerate() {
                let r0 = rp * 2;
                let r1 = rp * 2 + 1;
                for (cp, tile) in pair_acc.iter().enumerate() {
                    let c0 = cp * 2;
                    let c1 = cp * 2 + 1;
                    out_rows[r0 * *row_stride + t_off + c0] = tile[0];
                    out_rows[r0 * *row_stride + t_off + c1] = tile[1];
                    out_rows[r1 * *row_stride + t_off + c0] = tile[2];
                    out_rows[r1 * *row_stride + t_off + c1] = tile[3];
                }
            }
        }
    }
    true
}

#[cfg(target_arch = "aarch64")]
const Q8_0_K_TILE_SMALL: usize = 4;
#[cfg(target_arch = "aarch64")]
const Q8_0_T_PANEL_SMALL: usize = 8;
#[cfg(target_arch = "aarch64")]
const Q8_0_K_TILE: usize = 12;
#[cfg(target_arch = "aarch64")]
const Q8_0_T_PANEL: usize = 12;

#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q8_0_8x_panels_i8mm_inner_tiled<const K_TILE: usize, const T_PANEL: usize>(
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
    mut unpack_tile: impl FnMut(usize, &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>]),
) -> bool {
    let mut w_tile = [const { core::mem::MaybeUninit::<UnpackedQ8WeightBlock>::uninit() }; K_TILE];
    let mut acc_buf = [const { core::mem::MaybeUninit::<[[[f32; 4]; 4]; 4]>::uninit() }; T_PANEL];
    let mut all_finite = true;
    let total_tokens = panel_count * 8;

    for p_base in (0..panel_count).step_by(T_PANEL) {
        let p_len = (panel_count - p_base).min(T_PANEL);
        if !gemm_q8_0_8x_panels_i8mm_pass(
            &mut w_tile,
            &mut acc_buf[..p_len],
            panels,
            p_base,
            total_tokens,
            blocks,
            target,
            &mut unpack_tile,
        ) {
            all_finite = false;
        }
    }
    all_finite
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q8_0_8x_panels_i8mm_inner(
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
    unpack_tile: impl FnMut(usize, &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>]),
) -> bool {
    if panel_count <= Q8_0_T_PANEL_SMALL {
        gemm_q8_0_8x_panels_i8mm_inner_tiled::<Q8_0_K_TILE_SMALL, Q8_0_T_PANEL_SMALL>(
            panels,
            panel_count,
            blocks,
            target,
            unpack_tile,
        )
    } else {
        gemm_q8_0_8x_panels_i8mm_inner_tiled::<Q8_0_K_TILE, Q8_0_T_PANEL>(
            panels,
            panel_count,
            blocks,
            target,
            unpack_tile,
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon,i8mm")]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-strip Q8_0 I8MM tiled kernel binds band target, dimensions, and strip unpack closure."
)]
fn gemm_q8_0_8x_panels_strips_i8mm_tiled<const K_TILE: usize, const T_PANEL: usize>(
    strip_count: usize,
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
    mut unpack_strip_tile: impl FnMut(
        usize,
        usize,
        &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>],
    ),
) -> bool {
    let mut w_tile = [const { core::mem::MaybeUninit::<UnpackedQ8WeightBlock>::uninit() }; K_TILE];
    let mut acc_buf = [const { core::mem::MaybeUninit::<[[[f32; 4]; 4]; 4]>::uninit() }; T_PANEL];
    let mut all_finite = true;
    let total_tokens = panel_count * 8;

    for p_base in (0..panel_count).step_by(T_PANEL) {
        let p_len = (panel_count - p_base).min(T_PANEL);
        for strip_idx in 0..strip_count {
            let mut target = ScatterTarget::Band {
                band,
                local_col: local_col + strip_idx * 8,
                bias: strip_bias_at(bias, strip_idx),
            };
            let mut unpack_tile =
                |k_base: usize, dst: &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>]| {
                    unpack_strip_tile(strip_idx, k_base, dst);
                };
            if !gemm_q8_0_8x_panels_i8mm_pass(
                &mut w_tile,
                &mut acc_buf[..p_len],
                panels,
                p_base,
                total_tokens,
                blocks,
                &mut target,
                &mut unpack_tile,
            ) {
                all_finite = false;
            }
        }
    }
    all_finite
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_repacked_q8_0_8_8x_panels_i8mm(
    strip_blocks: &[[u8; 272]],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    gemm_q8_0_8x_panels_i8mm_inner(panels, panel_count, blocks, target, |k_base, w_tile| {
        unpack_repacked_q8_0_8_tile(strip_blocks, k_base, blocks, w_tile);
    })
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q8_0_8x_panels_i8mm<const FINITE_SCALES: bool>(
    rows: [&[u8]; 8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    let r_chunks: [&[[u8; 34]]; 8] = rows.map(|r| r.as_chunks::<34>().0);
    gemm_q8_0_8x_panels_i8mm_inner(panels, panel_count, blocks, target, |k_base, w_tile| {
        unpack_q8_0_tile::<FINITE_SCALES>(r_chunks, k_base, blocks, w_tile);
    })
}

fn unpack_q8_0_panel8(panel: &[Q8_0ActPanel8], blocks: usize, unpacked: &mut [Q8_0ActBlock]) {
    for (k, ap) in panel.iter().enumerate() {
        for cp in 0..4 {
            let t_even = cp * 2;
            let t_odd = cp * 2 + 1;
            {
                let dst_even = &mut unpacked[t_even * blocks + k];
                dst_even.d = ap.d_pairs[cp][0];
                for half in 0..2 {
                    let h = half * 16;
                    dst_even.qs[h..h + 8].copy_from_slice(&ap.qs[half][cp][0][0..8]);
                    dst_even.qs[h + 8..h + 16].copy_from_slice(&ap.qs[half][cp][1][0..8]);
                }
            }
            let dst_odd = &mut unpacked[t_odd * blocks + k];
            dst_odd.d = ap.d_pairs[cp][1];
            for half in 0..2 {
                let h = half * 16;
                dst_odd.qs[h..h + 8].copy_from_slice(&ap.qs[half][cp][0][8..16]);
                dst_odd.qs[h + 8..h + 16].copy_from_slice(&ap.qs[half][cp][1][8..16]);
            }
        }
    }
}

fn gemm_q8_0_8x_panels_dispatch<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    if panel_count == 0 {
        return true;
    }
    let Some(tokens) = panel_count.checked_mul(8) else {
        return false;
    };
    let Some(expected_panels) = panel_count.checked_mul(blocks) else {
        return false;
    };
    if !target.validate(tokens) || panels.len() != expected_panels || !valid_q8_rows(&rows, blocks)
    {
        return false;
    }
    if blocks == 0 {
        return target.fill_zero(tokens);
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
        // and all slice lengths, strides, and target bounds were validated above.
        return unsafe {
            gemm_q8_0_8x_panels_i8mm::<FINITE_SCALES>(rows, panels, panel_count, blocks, target)
        };
    }

    let mut unpacked = vec![Q8_0ActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_0_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
            let act = &unpacked[t * blocks..(t + 1) * blocks];
            if FINITE_SCALES {
                dot_q8_0_8rows_finite_scales(caps, rows, act)
            } else {
                dot_q8_0_8rows(caps, rows, act)
            }
        });
        if !target.write_fallback_panel(p * 8, &cols) {
            all_finite = false;
        }
    }
    all_finite
}

/// Computes an 8-row by `(panel_count * 8)`-token `Q8_0` GEMM over pre-packed `Q8_0ActPanel8`s
/// with K-blocked L1D weight tiles (`I8MM` `SMMLA`, or exact `SDOT`/portable fallback).
pub fn gemm_q8_0_8x_panels(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    out_rows: &mut [f32],
    row_stride: usize,
) {
    let mut target = ScatterTarget::Rows {
        out_rows,
        row_stride,
    };
    let _ =
        gemm_q8_0_8x_panels_dispatch::<false>(caps, rows, panels, panel_count, blocks, &mut target);
}

/// Computes an 8-row by `(panel_count * 8)`-token finite-scale `Q8_0` GEMM over pre-packed
/// `Q8_0ActPanel8`s (`0-ULP` vs `dot_q8_0_row`).
pub fn gemm_q8_0_8x_panels_finite_scales(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    out_rows: &mut [f32],
    row_stride: usize,
) {
    let mut target = ScatterTarget::Rows {
        out_rows,
        row_stride,
    };
    let _ =
        gemm_q8_0_8x_panels_dispatch::<true>(caps, rows, panels, panel_count, blocks, &mut target);
}

/// Computes an 8-row by `(panel_count * 8)`-token `Q8_0` panel GEMM, scattering directly
/// into `[token * out_stride .. token * out_stride + 8]` with optional bias addition.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_q8_0_8x_panels_scatter_biased<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    out_tokens: &mut [f32],
    out_stride: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Scatter {
        out_tokens,
        out_stride,
        bias,
    };
    gemm_q8_0_8x_panels_dispatch::<FINITE_SCALES>(
        caps,
        rows,
        panels,
        panel_count,
        blocks,
        &mut target,
    )
}

/// Computes an 8-row by `(panel_count * 8)`-token `Q8_0` panel GEMM into a disjoint
/// `RowMajorBand` slice at `local_col` with optional bias addition.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_q8_0_8x_panels_into_band<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Band {
        band,
        local_col,
        bias,
    };
    gemm_q8_0_8x_panels_dispatch::<FINITE_SCALES>(
        caps,
        rows,
        panels,
        panel_count,
        blocks,
        &mut target,
    )
}

/// Computes `strip_count` contiguous 8-row `Q8_0` strips (`strip_count * 8` rows starting at
/// `start_row`) by `(panel_count * 8)`-token GEMMs into a disjoint `RowMajorBand` slice at
/// `local_col`, tiling `T_PANEL` across strips so activation panels stay L1D/L2-hot.
///
/// Returns `true` when every written output element is finite.
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-strip band GEMM binds raw weights, row range, pre-packed panels, band target, and bias."
)]
pub fn gemm_q8_0_8x_panels_strips_into_band<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_row: usize,
    strip_count: usize,
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
) -> bool {
    if strip_count == 0 || panel_count == 0 {
        return true;
    }
    let Some((tokens, total_rows)) = validate_strips_band(
        strip_count,
        panel_count,
        blocks,
        panels.len(),
        band,
        local_col,
        bias,
    ) else {
        return false;
    };
    let Some(end_row) = start_row.checked_add(total_rows) else {
        return false;
    };
    let Some(row_bytes) = blocks.checked_mul(Q8_0_BLOCK_BYTES) else {
        return false;
    };
    let Some(required_bytes) = end_row.checked_mul(row_bytes) else {
        return false;
    };
    if data.len() < required_bytes {
        return false;
    }
    if blocks == 0 {
        return fill_zero_strips_into_band(strip_count, tokens, band, local_col, bias);
    }

    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        let unpack_strip =
            |strip_idx: usize,
             k_base: usize,
             dst: &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>]| {
                let base_row = start_row + strip_idx * 8;
                let r_chunks: [&[[u8; 34]]; 8] = std::array::from_fn(|r| {
                    let off = (base_row + r) * row_bytes;
                    data[off..off + row_bytes].as_chunks::<34>().0
                });
                // SAFETY: `caps.i8mm` verified CPU support for `neon`.
                unsafe { unpack_q8_0_tile::<FINITE_SCALES>(r_chunks, k_base, blocks, dst) };
            };
        return if panel_count <= Q8_0_T_PANEL_SMALL {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q8_0_8x_panels_strips_i8mm_tiled::<Q8_0_K_TILE_SMALL, Q8_0_T_PANEL_SMALL>(
                    strip_count,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                    unpack_strip,
                )
            }
        } else {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q8_0_8x_panels_strips_i8mm_tiled::<Q8_0_K_TILE, Q8_0_T_PANEL>(
                    strip_count,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                    unpack_strip,
                )
            }
        };
    }

    let mut unpacked = vec![Q8_0ActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_0_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        for strip_idx in 0..strip_count {
            let base_row = start_row + strip_idx * 8;
            let rows: [&[u8]; 8] = std::array::from_fn(|r| {
                let off = (base_row + r) * row_bytes;
                &data[off..off + row_bytes]
            });
            let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
                let act = &unpacked[t * blocks..(t + 1) * blocks];
                if FINITE_SCALES {
                    dot_q8_0_8rows_finite_scales(caps, rows, act)
                } else {
                    dot_q8_0_8rows(caps, rows, act)
                }
            });
            let mut target = ScatterTarget::Band {
                band,
                local_col: local_col + strip_idx * 8,
                bias: strip_bias_at(bias, strip_idx),
            };
            if !target.write_fallback_panel(p * 8, &cols) {
                all_finite = false;
            }
        }
    }
    all_finite
}

fn gemm_repacked_q8_0_8_8x_panels_dispatch(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    if panel_count == 0 {
        return true;
    }
    let Some(tokens) = panel_count.checked_mul(8) else {
        return false;
    };
    let Some(expected_panels) = panel_count.checked_mul(blocks) else {
        return false;
    };
    let Some(expected_strip) = blocks.checked_mul(REPACKED_Q8_0_8_BLOCK_BYTES) else {
        return false;
    };
    if !target.validate(tokens) || panels.len() != expected_panels || strip.len() != expected_strip
    {
        return false;
    }
    if blocks == 0 {
        return target.fill_zero(tokens);
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        let strip_blocks = strip.as_chunks::<272>().0;
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
        // and all slice lengths, strides, and target bounds were validated above.
        return unsafe {
            gemm_repacked_q8_0_8_8x_panels_i8mm(strip_blocks, panels, panel_count, blocks, target)
        };
    }

    let mut unpacked = vec![Q8_0ActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_0_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
            dot_repacked_q8_0_8_finite_scales(caps, strip, &unpacked[t * blocks..(t + 1) * blocks])
        });
        if !target.write_fallback_panel(p * 8, &cols) {
            all_finite = false;
        }
    }
    all_finite
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked finite-scale `Q8_0` GEMM
/// over pre-packed `Q8_0ActPanel8`s (`0-ULP` vs `dot_q8_0_row`).
pub fn gemm_repacked_q8_0_8_8x_panels_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    out_rows: &mut [f32],
    row_stride: usize,
) {
    let mut target = ScatterTarget::Rows {
        out_rows,
        row_stride,
    };
    let _ = gemm_repacked_q8_0_8_8x_panels_dispatch(
        caps,
        strip,
        panels,
        panel_count,
        blocks,
        &mut target,
    );
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked finite-scale `Q8_0` GEMM,
/// scattering directly into `[token * out_stride .. token * out_stride + 8]` with optional bias.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_repacked_q8_0_8_8x_panels_finite_scales_scatter_biased(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    out_tokens: &mut [f32],
    out_stride: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Scatter {
        out_tokens,
        out_stride,
        bias,
    };
    gemm_repacked_q8_0_8_8x_panels_dispatch(caps, strip, panels, panel_count, blocks, &mut target)
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked finite-scale `Q8_0` GEMM
/// into a disjoint `RowMajorBand` slice at `local_col` with optional bias.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_repacked_q8_0_8_8x_panels_finite_scales_into_band(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Band {
        band,
        local_col,
        bias,
    };
    gemm_repacked_q8_0_8_8x_panels_dispatch(caps, strip, panels, panel_count, blocks, &mut target)
}

/// Computes `strip_count` contiguous 8-row repacked finite-scale `Q8_0` strips starting at
/// `start_strip` by `(panel_count * 8)`-token GEMMs into a disjoint `RowMajorBand` slice at
/// `local_col`, tiling `T_PANEL` across strips so activation panels stay L1D/L2-hot.
///
/// Returns `true` when every written output element is finite.
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-strip band GEMM binds repacked strips, range, pre-packed panels, band target, and bias."
)]
pub fn gemm_repacked_q8_0_8_8x_panels_finite_scales_strips_into_band(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    panels: &[Q8_0ActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
) -> bool {
    if strip_count == 0 || panel_count == 0 {
        return true;
    }
    let Some((tokens, _total_rows)) = validate_strips_band(
        strip_count,
        panel_count,
        blocks,
        panels.len(),
        band,
        local_col,
        bias,
    ) else {
        return false;
    };
    let Some(end_strip) = start_strip.checked_add(strip_count) else {
        return false;
    };
    let Some(strip_bytes) = blocks.checked_mul(REPACKED_Q8_0_8_BLOCK_BYTES) else {
        return false;
    };
    let Some(required_bytes) = end_strip.checked_mul(strip_bytes) else {
        return false;
    };
    if data.len() < required_bytes {
        return false;
    }
    if blocks == 0 {
        return fill_zero_strips_into_band(strip_count, tokens, band, local_col, bias);
    }

    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        let unpack_strip =
            |strip_idx: usize,
             k_base: usize,
             dst: &mut [core::mem::MaybeUninit<UnpackedQ8WeightBlock>]| {
                let off = (start_strip + strip_idx) * strip_bytes;
                let strip_blocks = data[off..off + strip_bytes].as_chunks::<272>().0;
                // SAFETY: `caps.i8mm` verified CPU support for `neon`.
                unsafe { unpack_repacked_q8_0_8_tile(strip_blocks, k_base, blocks, dst) };
            };
        return if panel_count <= Q8_0_T_PANEL_SMALL {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q8_0_8x_panels_strips_i8mm_tiled::<Q8_0_K_TILE_SMALL, Q8_0_T_PANEL_SMALL>(
                    strip_count,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                    unpack_strip,
                )
            }
        } else {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q8_0_8x_panels_strips_i8mm_tiled::<Q8_0_K_TILE, Q8_0_T_PANEL>(
                    strip_count,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                    unpack_strip,
                )
            }
        };
    }

    let mut unpacked = vec![Q8_0ActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_0_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        for strip_idx in 0..strip_count {
            let off = (start_strip + strip_idx) * strip_bytes;
            let strip = &data[off..off + strip_bytes];
            let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
                dot_repacked_q8_0_8_finite_scales(
                    caps,
                    strip,
                    &unpacked[t * blocks..(t + 1) * blocks],
                )
            });
            let mut target = ScatterTarget::Band {
                band,
                local_col: local_col + strip_idx * 8,
                bias: strip_bias_at(bias, strip_idx),
            };
            if !target.write_fallback_panel(p * 8, &cols) {
                all_finite = false;
            }
        }
    }
    all_finite
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_s16x8(values: &[i16; 8]) -> int16x8_t {
    // SAFETY: `values` is a valid 8-element `i16` array reference and `vld1q_s16` requires no alignment.
    unsafe { vld1q_s16(values.as_ptr()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_s32x4(values: &[i32; 4]) -> int32x4_t {
    // SAFETY: `values` is a valid 4-element `i32` array reference and `vld1q_s32` requires no alignment.
    unsafe { vld1q_s32(values.as_ptr()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn store_s32x4(vec: int32x4_t, out: &mut [i32; 4]) {
    // SAFETY: `out` is a valid mutable 4-element `i32` array reference and `vst1q_s32` requires no alignment.
    unsafe { vst1q_s32(out.as_mut_ptr(), vec) };
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn store_s32x4_uninit(vec: int32x4_t, out: &mut [core::mem::MaybeUninit<i32>; 4]) {
    // SAFETY: `out` is a valid mutable 4-element `MaybeUninit<i32>` array and `vst1q_s32` writes all 4 elements.
    unsafe { vst1q_s32(out.as_mut_ptr().cast::<i32>(), vec) };
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_f64x2(values: &[f64; 2]) -> float64x2_t {
    // SAFETY: `values` is a valid 2-element `f64` array reference and `vld1q_f64` requires no alignment.
    unsafe { vld1q_f64(values.as_ptr()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn store_f64x2(vec: float64x2_t, out: &mut [f64; 2]) {
    // SAFETY: `out` is a valid mutable 2-element `f64` array reference and `vst1q_f64` requires no alignment.
    unsafe { vst1q_f64(out.as_mut_ptr(), vec) };
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn store_f64x2_uninit(vec: float64x2_t, out: &mut [core::mem::MaybeUninit<f64>; 2]) {
    // SAFETY: `out` is a valid mutable 2-element `MaybeUninit<f64>` array and `vst1q_f64` writes both elements.
    unsafe { vst1q_f64(out.as_mut_ptr().cast::<f64>(), vec) };
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn load_u16x8(bytes: &[u8; 16]) -> uint16x8_t {
    // SAFETY: `bytes` is a valid 16-byte array reference and `vld1q_u16` requires no alignment.
    unsafe { vld1q_u16(bytes.as_ptr().cast::<u16>()) }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn s32x4_to_f64x2_pair(vec: int32x4_t) -> (float64x2_t, float64x2_t) {
    (
        vcvtq_f64_s64(vmovl_s32(vget_low_s32(vec))),
        vcvtq_f64_s64(vmovl_high_s32(vec)),
    )
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn store_f64x2_pairs_as_f32x8(
    acc: &[[float64x2_t; 4]; 8],
    out_rows: &mut [f32],
    row_stride: usize,
    t_off: usize,
) {
    for (r, row_acc) in acc.iter().enumerate() {
        let base = r * row_stride + t_off;
        let lo = vcombine_f32(vcvt_f32_f64(row_acc[0]), vcvt_f32_f64(row_acc[1]));
        let hi = vcombine_f32(vcvt_f32_f64(row_acc[2]), vcvt_f32_f64(row_acc[3]));
        let dst = out_rows[base..base + 8].as_chunks_mut::<4>().0;
        store_f32x4(lo, &mut dst[0]);
        store_f32x4(hi, &mut dst[1]);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn widen_u8x8_to_s32x4_pair(bytes: &[u8; 8]) -> (int32x4_t, int32x4_t) {
    let v_u16 = vmovl_u8(load_u8x8(bytes));
    (
        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(v_u16))),
        vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(v_u16))),
    )
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn accumulate_q4_k_mint_step(
    m_bytes: &[u8; 64],
    g: usize,
    b_pair_i32: i32,
    b_pair_i16: Option<i16>,
    mint_lo: int32x4_t,
    mint_hi: int32x4_t,
) -> (int32x4_t, int32x4_t) {
    let m_u8 = load_u8x8(&m_bytes[g * 8..(g + 1) * 8].as_chunks::<8>().0[0]);
    let m_u16 = vmovl_u8(m_u8);
    if let Some(b_pair) = b_pair_i16 {
        let m_s16 = vreinterpretq_s16_u16(m_u16);
        let b_half = vdup_n_s16(b_pair);
        let b_full = vcombine_s16(b_half, b_half);
        (
            vmlal_s16(mint_lo, vget_low_s16(m_s16), b_half),
            vmlal_high_s16(mint_hi, m_s16, b_full),
        )
    } else {
        let m_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(m_u16)));
        let m_hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(m_u16)));
        let b_vec = vdupq_n_s32(b_pair_i32);
        (
            vmlaq_s32(mint_lo, m_lo, b_vec),
            vmlaq_s32(mint_hi, m_hi, b_vec),
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn accumulate_q4_k_mint_vec(m_bytes: &[u8; 64], bsums: &[i16; 16]) -> (int32x4_t, int32x4_t) {
    let mut mint_lo = vdupq_n_s32(0);
    let mut mint_hi = vdupq_n_s32(0);
    for g in 0..8 {
        let b_pair_i32 = i32::from(bsums[2 * g]) + i32::from(bsums[2 * g + 1]);
        let b_pair_i16 = i16::try_from(b_pair_i32).ok();
        (mint_lo, mint_hi) =
            accumulate_q4_k_mint_step(m_bytes, g, b_pair_i32, b_pair_i16, mint_lo, mint_hi);
    }
    (mint_lo, mint_hi)
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn accumulate_q4_k_mint_vec_pair2(
    m0: &[u8; 64],
    m1: &[u8; 64],
    bsums: &[i16; 16],
) -> ((int32x4_t, int32x4_t), (int32x4_t, int32x4_t)) {
    let mut mint0_lo = vdupq_n_s32(0);
    let mut mint0_hi = vdupq_n_s32(0);
    let mut mint1_lo = vdupq_n_s32(0);
    let mut mint1_hi = vdupq_n_s32(0);
    for g in 0..8 {
        let b_pair_i32 = i32::from(bsums[2 * g]) + i32::from(bsums[2 * g + 1]);
        let b_pair_i16 = i16::try_from(b_pair_i32).ok();
        (mint0_lo, mint0_hi) =
            accumulate_q4_k_mint_step(m0, g, b_pair_i32, b_pair_i16, mint0_lo, mint0_hi);
        (mint1_lo, mint1_hi) =
            accumulate_q4_k_mint_step(m1, g, b_pair_i32, b_pair_i16, mint1_lo, mint1_hi);
    }
    ((mint0_lo, mint0_hi), (mint1_lo, mint1_hi))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn accumulate_q4_k_mint(m_bytes: &[u8; 64], bsums: &[i16; 16]) -> ([i32; 4], [i32; 4]) {
    let (mint_lo, mint_hi) = accumulate_q4_k_mint_vec(m_bytes, bsums);
    let mut out_lo = [0_i32; 4];
    let mut out_hi = [0_i32; 4];
    store_s32x4(mint_lo, &mut out_lo);
    store_s32x4(mint_hi, &mut out_hi);
    (out_lo, out_hi)
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::too_many_arguments,
    reason = "Passes shared chunk activations and constants into 8-row Q4_K SDOT accumulation."
)]
fn q4_k_repacked8_chunk_sumi_dotprod(
    block: &[u8; 1184],
    chunk: usize,
    a_lo0: int8x16_t,
    a_lo1: int8x16_t,
    a_hi0: int8x16_t,
    a_hi1: int8x16_t,
    mask_0f: uint8x16_t,
    zero: int32x4_t,
    sumi_lo: &mut int32x4_t,
    sumi_hi: &mut int32x4_t,
) {
    let sc_bytes = &block[32..96];
    let qs_base = 160 + chunk * 256;
    let (sc_lo_03, sc_lo_47) = widen_u8x8_to_s32x4_pair(
        &sc_bytes[(chunk * 2) * 8..(chunk * 2 + 1) * 8]
            .as_chunks::<8>()
            .0[0],
    );
    let (sc_hi_03, sc_hi_47) = widen_u8x8_to_s32x4_pair(
        &sc_bytes[(chunk * 2 + 1) * 8..(chunk * 2 + 2) * 8]
            .as_chunks::<8>()
            .0[0],
    );

    let mut d_lo = [zero; 4];
    let mut d_hi = [zero; 4];
    for r in 0..4 {
        let row_qs = qs_base + r * 32;
        let raw0 = load_u8x16(&block[row_qs..row_qs + 16].as_chunks::<16>().0[0]);
        let raw1 = load_u8x16(&block[row_qs + 16..row_qs + 32].as_chunks::<16>().0[0]);
        let lo0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f));
        let lo1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f));
        let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
        let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
        d_lo[r] = vdotq_s32(vdotq_s32(zero, lo0, a_lo0), lo1, a_lo1);
        d_hi[r] = vdotq_s32(vdotq_s32(zero, hi0, a_hi0), hi1, a_hi1);
    }
    let dots_lo_03 = vpaddq_s32(vpaddq_s32(d_lo[0], d_lo[1]), vpaddq_s32(d_lo[2], d_lo[3]));
    let dots_hi_03 = vpaddq_s32(vpaddq_s32(d_hi[0], d_hi[1]), vpaddq_s32(d_hi[2], d_hi[3]));
    *sumi_lo = vmlaq_s32(*sumi_lo, dots_lo_03, sc_lo_03);
    *sumi_lo = vmlaq_s32(*sumi_lo, dots_hi_03, sc_hi_03);

    for r in 0..4 {
        let row_qs = qs_base + (r + 4) * 32;
        let raw0 = load_u8x16(&block[row_qs..row_qs + 16].as_chunks::<16>().0[0]);
        let raw1 = load_u8x16(&block[row_qs + 16..row_qs + 32].as_chunks::<16>().0[0]);
        let lo0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f));
        let lo1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f));
        let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
        let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
        d_lo[r] = vdotq_s32(vdotq_s32(zero, lo0, a_lo0), lo1, a_lo1);
        d_hi[r] = vdotq_s32(vdotq_s32(zero, hi0, a_hi0), hi1, a_hi1);
    }
    let dots_lo_47 = vpaddq_s32(vpaddq_s32(d_lo[0], d_lo[1]), vpaddq_s32(d_lo[2], d_lo[3]));
    let dots_hi_47 = vpaddq_s32(vpaddq_s32(d_hi[0], d_hi[1]), vpaddq_s32(d_hi[2], d_hi[3]));
    *sumi_hi = vmlaq_s32(*sumi_hi, dots_lo_47, sc_lo_47);
    *sumi_hi = vmlaq_s32(*sumi_hi, dots_hi_47, sc_hi_47);
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn q4_k_repacked8_block_sumi_dotprod(
    block: &[u8; 1184],
    ab: &Q8_KActBlock,
    mask_0f: uint8x16_t,
    zero: int32x4_t,
) -> (int32x4_t, int32x4_t) {
    let a_groups = ab.qs.as_chunks::<16>().0;
    let mut sumi_lo = zero;
    let mut sumi_hi = zero;
    for chunk in 0..4 {
        let a_lo0 = load_s8x16(&a_groups[chunk * 4]);
        let a_lo1 = load_s8x16(&a_groups[chunk * 4 + 1]);
        let a_hi0 = load_s8x16(&a_groups[chunk * 4 + 2]);
        let a_hi1 = load_s8x16(&a_groups[chunk * 4 + 3]);
        q4_k_repacked8_chunk_sumi_dotprod(
            block,
            chunk,
            a_lo0,
            a_lo1,
            a_hi0,
            a_hi1,
            mask_0f,
            zero,
            &mut sumi_lo,
            &mut sumi_hi,
        );
    }
    (sumi_lo, sumi_hi)
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn prefetch_q4_k_repacked8_block(block: &[u8; 1184]) {
    let ptr = block.as_ptr();
    let mut off = 0_usize;
    while off < 1184 {
        prefetch_l1(ptr.wrapping_add(off));
        off += 64;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
#[expect(
    clippy::too_many_arguments,
    reason = "Accumulates one 8-row Q4_K block into four float64x2_t vectors."
)]
fn accumulate_q4_k_8rows_f64(
    block: &[u8; 1184],
    sumi_lo: int32x4_t,
    sumi_hi: int32x4_t,
    mint_lo: int32x4_t,
    mint_hi: int32x4_t,
    d_act_v: float64x2_t,
    acc01: &mut float64x2_t,
    acc23: &mut float64x2_t,
    acc45: &mut float64x2_t,
    acc67: &mut float64x2_t,
) {
    let d_half = vreinterpretq_f16_u16(load_u16x8(&block[0..16].as_chunks::<16>().0[0]));
    let dmin_half = vreinterpretq_f16_u16(load_u16x8(&block[16..32].as_chunks::<16>().0[0]));
    let d_f32_lo = vcvt_f32_f16(vget_low_f16(d_half));
    let d_f32_hi = vcvt_high_f32_f16(d_half);
    let dmin_f32_lo = vcvt_f32_f16(vget_low_f16(dmin_half));
    let dmin_f32_hi = vcvt_high_f32_f16(dmin_half);

    let (sum_01, sum_23) = s32x4_to_f64x2_pair(sumi_lo);
    let (sum_45, sum_67) = s32x4_to_f64x2_pair(sumi_hi);
    let (mint_01, mint_23) = s32x4_to_f64x2_pair(mint_lo);
    let (mint_45, mint_67) = s32x4_to_f64x2_pair(mint_hi);

    let dw_01 = vmulq_f64(vcvt_f64_f32(vget_low_f32(d_f32_lo)), d_act_v);
    let dm_01 = vmulq_f64(vcvt_f64_f32(vget_low_f32(dmin_f32_lo)), d_act_v);
    *acc01 = vaddq_f64(
        *acc01,
        vsubq_f64(vmulq_f64(dw_01, sum_01), vmulq_f64(dm_01, mint_01)),
    );

    let dw_23 = vmulq_f64(vcvt_high_f64_f32(d_f32_lo), d_act_v);
    let dm_23 = vmulq_f64(vcvt_high_f64_f32(dmin_f32_lo), d_act_v);
    *acc23 = vaddq_f64(
        *acc23,
        vsubq_f64(vmulq_f64(dw_23, sum_23), vmulq_f64(dm_23, mint_23)),
    );

    let dw_45 = vmulq_f64(vcvt_f64_f32(vget_low_f32(d_f32_hi)), d_act_v);
    let dm_45 = vmulq_f64(vcvt_f64_f32(vget_low_f32(dmin_f32_hi)), d_act_v);
    *acc45 = vaddq_f64(
        *acc45,
        vsubq_f64(vmulq_f64(dw_45, sum_45), vmulq_f64(dm_45, mint_45)),
    );

    let dw_67 = vmulq_f64(vcvt_high_f64_f32(d_f32_hi), d_act_v);
    let dm_67 = vmulq_f64(vcvt_high_f64_f32(dmin_f32_hi), d_act_v);
    *acc67 = vaddq_f64(
        *acc67,
        vsubq_f64(vmulq_f64(dw_67, sum_67), vmulq_f64(dm_67, mint_67)),
    );
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn store_f64x2_quad_as_f32x8(
    acc01: float64x2_t,
    acc23: float64x2_t,
    acc45: float64x2_t,
    acc67: float64x2_t,
    out: &mut [f32],
) {
    let dst_lo = vcombine_f32(vcvt_f32_f64(acc01), vcvt_f32_f64(acc23));
    let dst_hi = vcombine_f32(vcvt_f32_f64(acc45), vcvt_f32_f64(acc67));
    let out_chunks = out[..8].as_chunks_mut::<4>().0;
    store_f32x4(dst_lo, &mut out_chunks[0]);
    store_f32x4(dst_hi, &mut out_chunks[1]);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_q4_k_repacked8_dotprod(strip: &[u8], act: &[Q8_KActBlock]) -> [f32; 8] {
    let blocks = strip.as_chunks::<1184>().0;
    let total_blocks = blocks.len();
    let mut acc = [0.0_f64; 8];
    let mask_0f = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);

    for (blk_idx, (block, ab)) in blocks.iter().zip(act.iter()).enumerate() {
        if blk_idx + 1 < total_blocks {
            prefetch_q4_k_repacked8_block(&blocks[blk_idx + 1]);
        }
        let d_f16: [u16; 8] =
            std::array::from_fn(|r| u16::from_le_bytes([block[r * 2], block[r * 2 + 1]]));
        let dmin_f16: [u16; 8] =
            std::array::from_fn(|r| u16::from_le_bytes([block[16 + r * 2], block[16 + r * 2 + 1]]));
        let m_bytes: &[u8; 64] = &block[96..160].as_chunks::<64>().0[0];
        let (mint_lo_arr, mint_hi_arr) = accumulate_q4_k_mint(m_bytes, &ab.bsums);
        let mint = [
            mint_lo_arr[0],
            mint_lo_arr[1],
            mint_lo_arr[2],
            mint_lo_arr[3],
            mint_hi_arr[0],
            mint_hi_arr[1],
            mint_hi_arr[2],
            mint_hi_arr[3],
        ];
        let (sumi_lo, sumi_hi) = q4_k_repacked8_block_sumi_dotprod(block, ab, mask_0f, zero);

        let mut s_lo = [0_i32; 4];
        let mut s_hi = [0_i32; 4];
        store_s32x4(sumi_lo, &mut s_lo);
        store_s32x4(sumi_hi, &mut s_hi);
        let sumi = [
            s_lo[0], s_lo[1], s_lo[2], s_lo[3], s_hi[0], s_hi[1], s_hi[2], s_hi[3],
        ];

        let d_act = f64::from(ab.d);
        let d_w = bonsai_neon_dot::widen_f16_eight(&d_f16);
        let dmin_w = bonsai_neon_dot::widen_f16_eight(&dmin_f16);
        for r in 0..8 {
            let dw = f64::from(d_w[r / 4][r % 4]) * d_act;
            let dm = f64::from(dmin_w[r / 4][r % 4]) * d_act;
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA repacked Q4_K block accumulation order."
            )]
            {
                acc[r] += dw * f64::from(sumi[r]) - dm * f64::from(mint[r]);
            }
        }
    }
    acc.map(f64_to_f32)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_q4_k_repacked8_finite_scales_strips_dotprod(
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    let total_blocks = act.len();
    let strip_bytes = total_blocks * Q4_K_REPACK8_BLOCK_BYTES;
    let mask_0f = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);

    for strip_idx in 0..strip_count {
        let strip_off = (start_strip + strip_idx) * strip_bytes;
        let blocks = data[strip_off..strip_off + strip_bytes]
            .as_chunks::<1184>()
            .0;
        let next_blocks = (strip_idx + 1 < strip_count).then(|| {
            data[strip_off + strip_bytes..strip_off + 2 * strip_bytes]
                .as_chunks::<1184>()
                .0
        });

        let mut acc01 = vdupq_n_f64(0.0_f64);
        let mut acc23 = vdupq_n_f64(0.0_f64);
        let mut acc45 = vdupq_n_f64(0.0_f64);
        let mut acc67 = vdupq_n_f64(0.0_f64);

        for (blk_idx, (block, ab)) in blocks.iter().zip(act.iter()).enumerate() {
            if blk_idx + 1 < total_blocks {
                prefetch_q4_k_repacked8_block(&blocks[blk_idx + 1]);
            } else if let Some(next) = next_blocks {
                prefetch_q4_k_repacked8_block(&next[0]);
            }

            let m_bytes: &[u8; 64] = &block[96..160].as_chunks::<64>().0[0];
            let (mint_lo, mint_hi) = accumulate_q4_k_mint_vec(m_bytes, &ab.bsums);
            let (sumi_lo, sumi_hi) = q4_k_repacked8_block_sumi_dotprod(block, ab, mask_0f, zero);
            let d_act_v = vdupq_n_f64(f64::from(ab.d));

            accumulate_q4_k_8rows_f64(
                block, sumi_lo, sumi_hi, mint_lo, mint_hi, d_act_v, &mut acc01, &mut acc23,
                &mut acc45, &mut acc67,
            );
        }

        store_f64x2_quad_as_f32x8(
            acc01,
            acc23,
            acc45,
            acc67,
            &mut out[strip_idx * 8..(strip_idx + 1) * 8],
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_q4_k_repacked16_finite_scales_strips_dotprod(
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    let total_blocks = act.len();
    let strip_bytes = total_blocks * Q4_K_REPACK8_BLOCK_BYTES;
    let pairs = strip_count / 2;
    let has_tail = (strip_count & 1) != 0;
    let mask_0f = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);

    for pair_idx in 0..pairs {
        let s0_off = (start_strip + pair_idx * 2) * strip_bytes;
        let s1_off = s0_off + strip_bytes;
        let strip0 = data[s0_off..s0_off + strip_bytes].as_chunks::<1184>().0;
        let strip1 = data[s1_off..s1_off + strip_bytes].as_chunks::<1184>().0;
        let has_next0 = pair_idx + 1 < pairs || has_tail;
        let has_next1 = pair_idx + 1 < pairs;
        let next0 = has_next0.then(|| {
            data[s1_off + strip_bytes..s1_off + 2 * strip_bytes]
                .as_chunks::<1184>()
                .0
        });
        let next1 = has_next1.then(|| {
            data[s1_off + 2 * strip_bytes..s1_off + 3 * strip_bytes]
                .as_chunks::<1184>()
                .0
        });

        let mut acc01_0 = vdupq_n_f64(0.0_f64);
        let mut acc23_0 = vdupq_n_f64(0.0_f64);
        let mut acc45_0 = vdupq_n_f64(0.0_f64);
        let mut acc67_0 = vdupq_n_f64(0.0_f64);
        let mut acc01_1 = vdupq_n_f64(0.0_f64);
        let mut acc23_1 = vdupq_n_f64(0.0_f64);
        let mut acc45_1 = vdupq_n_f64(0.0_f64);
        let mut acc67_1 = vdupq_n_f64(0.0_f64);

        for (blk_idx, ab) in act.iter().enumerate() {
            if blk_idx + 1 < total_blocks {
                prefetch_q4_k_repacked8_block(&strip0[blk_idx + 1]);
                prefetch_q4_k_repacked8_block(&strip1[blk_idx + 1]);
            } else if let Some(n0) = next0 {
                prefetch_q4_k_repacked8_block(&n0[0]);
                if let Some(n1) = next1 {
                    prefetch_q4_k_repacked8_block(&n1[0]);
                }
            }

            let b0 = &strip0[blk_idx];
            let b1 = &strip1[blk_idx];
            let m0: &[u8; 64] = &b0[96..160].as_chunks::<64>().0[0];
            let m1: &[u8; 64] = &b1[96..160].as_chunks::<64>().0[0];
            let ((mint0_lo, mint0_hi), (mint1_lo, mint1_hi)) =
                accumulate_q4_k_mint_vec_pair2(m0, m1, &ab.bsums);

            let a_groups = ab.qs.as_chunks::<16>().0;
            let mut sumi0_lo = zero;
            let mut sumi0_hi = zero;
            let mut sumi1_lo = zero;
            let mut sumi1_hi = zero;
            for chunk in 0..4 {
                let a_lo0 = load_s8x16(&a_groups[chunk * 4]);
                let a_lo1 = load_s8x16(&a_groups[chunk * 4 + 1]);
                let a_hi0 = load_s8x16(&a_groups[chunk * 4 + 2]);
                let a_hi1 = load_s8x16(&a_groups[chunk * 4 + 3]);
                q4_k_repacked8_chunk_sumi_dotprod(
                    b0,
                    chunk,
                    a_lo0,
                    a_lo1,
                    a_hi0,
                    a_hi1,
                    mask_0f,
                    zero,
                    &mut sumi0_lo,
                    &mut sumi0_hi,
                );
                q4_k_repacked8_chunk_sumi_dotprod(
                    b1,
                    chunk,
                    a_lo0,
                    a_lo1,
                    a_hi0,
                    a_hi1,
                    mask_0f,
                    zero,
                    &mut sumi1_lo,
                    &mut sumi1_hi,
                );
            }

            let d_act_v = vdupq_n_f64(f64::from(ab.d));
            accumulate_q4_k_8rows_f64(
                b0,
                sumi0_lo,
                sumi0_hi,
                mint0_lo,
                mint0_hi,
                d_act_v,
                &mut acc01_0,
                &mut acc23_0,
                &mut acc45_0,
                &mut acc67_0,
            );
            accumulate_q4_k_8rows_f64(
                b1,
                sumi1_lo,
                sumi1_hi,
                mint1_lo,
                mint1_hi,
                d_act_v,
                &mut acc01_1,
                &mut acc23_1,
                &mut acc45_1,
                &mut acc67_1,
            );
        }

        let base_out = pair_idx * 16;
        store_f64x2_quad_as_f32x8(
            acc01_0,
            acc23_0,
            acc45_0,
            acc67_0,
            &mut out[base_out..base_out + 8],
        );
        store_f64x2_quad_as_f32x8(
            acc01_1,
            acc23_1,
            acc45_1,
            acc67_1,
            &mut out[base_out + 8..base_out + 16],
        );
    }

    if has_tail {
        dot_q4_k_repacked8_finite_scales_strips_dotprod(
            data,
            start_strip + pairs * 2,
            1,
            act,
            &mut out[pairs * 16..pairs * 16 + 8],
        );
    }
}

/// Computes an 8-row repacked `Q4_K` strip dot product (`0-ULP` vs `dot_q4_k_row`).
#[must_use]
pub fn dot_q4_k_repacked8(caps: Arm64QuantCaps, strip: &[u8], act: &[Q8_KActBlock]) -> [f32; 8] {
    if strip.len() != act.len().saturating_mul(Q4_K_REPACK8_BLOCK_BYTES) {
        return [0.0; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`.
        return unsafe { dot_q4_k_repacked8_dotprod(strip, act) };
    }
    bonsai_neon_dot::kquants::dot_q4_k_repacked8(caps, strip, act)
}

/// Computes an 8-row repacked finite-scale `Q4_K` strip dot product (`0-ULP` vs `dot_q4_k_row`).
#[must_use]
pub fn dot_q4_k_repacked8_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    act: &[Q8_KActBlock],
) -> [f32; 8] {
    if strip.len() != act.len().saturating_mul(Q4_K_REPACK8_BLOCK_BYTES) || act.is_empty() {
        return [0.0; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        let mut out = [0.0_f32; 8];
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and `strip.len()` was validated above.
        unsafe {
            dot_q4_k_repacked8_finite_scales_strips_dotprod(strip, 0, 1, act, &mut out);
        }
        return out;
    }
    dot_q4_k_repacked8(caps, strip, act)
}

/// Computes `strip_count` contiguous 8-row repacked `Q4_K` strips starting at `start_strip`
/// for load-validated finite scales with cross-strip prefetching (`0-ULP` vs `dot_q4_k_row`).
pub fn dot_q4_k_repacked8_finite_scales_strips(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    if strip_count == 0 {
        return;
    }
    let Some(total_rows) = strip_count.checked_mul(8) else {
        return;
    };
    let Some(end_strip) = start_strip.checked_add(strip_count) else {
        return;
    };
    let Some(strip_bytes) = act.len().checked_mul(Q4_K_REPACK8_BLOCK_BYTES) else {
        return;
    };
    let Some(required_bytes) = end_strip.checked_mul(strip_bytes) else {
        return;
    };
    if out.len() < total_rows || data.len() < required_bytes {
        return;
    }
    if act.is_empty() {
        out[..total_rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and all strip/byte/output bounds were validated above.
        unsafe {
            dot_q4_k_repacked8_finite_scales_strips_dotprod(
                data,
                start_strip,
                strip_count,
                act,
                out,
            );
        }
        return;
    }
    for strip_idx in 0..strip_count {
        let strip_off = (start_strip + strip_idx) * strip_bytes;
        let strip = &data[strip_off..strip_off + strip_bytes];
        let vals = dot_q4_k_repacked8(caps, strip, act);
        out[strip_idx * 8..(strip_idx + 1) * 8].copy_from_slice(&vals);
    }
}

/// Computes `strip_count` contiguous 8-row repacked `Q4_K` strips starting at `start_strip`
/// in 16-row `SDOT` pairs (sharing activations and `bsum` pairs across 16 rows and falling
/// back to 8-row for an odd trailing strip) (`0-ULP` vs `dot_q4_k_row`).
pub fn dot_q4_k_repacked16_finite_scales_strips(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    if strip_count == 0 {
        return;
    }
    let Some(total_rows) = strip_count.checked_mul(8) else {
        return;
    };
    let Some(end_strip) = start_strip.checked_add(strip_count) else {
        return;
    };
    let Some(strip_bytes) = act.len().checked_mul(Q4_K_REPACK8_BLOCK_BYTES) else {
        return;
    };
    let Some(required_bytes) = end_strip.checked_mul(strip_bytes) else {
        return;
    };
    if out.len() < total_rows || data.len() < required_bytes {
        return;
    }
    if act.is_empty() {
        out[..total_rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and all strip/byte/output bounds were validated above.
        unsafe {
            dot_q4_k_repacked16_finite_scales_strips_dotprod(
                data,
                start_strip,
                strip_count,
                act,
                out,
            );
        }
        return;
    }
    dot_q4_k_repacked8_finite_scales_strips(caps, data, start_strip, strip_count, act, out);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q4_k_repacked8_8x_i8mm<
    const FINITE_SCALES: bool,
    const TOKENS: usize,
    const COL_PAIRS: usize,
>(
    strip: &[u8],
    acts: [&[Q8_KActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    let blocks = strip.as_chunks::<1184>().0;
    let total_blocks = blocks.len();
    let mut acc = [[0.0_f64; TOKENS]; 8];
    let mask_0f = vdupq_n_u8(0x0f);

    for (blk_idx, block) in blocks.iter().enumerate() {
        if blk_idx + 1 < total_blocks {
            prefetch_q4_k_repacked8_block(&blocks[blk_idx + 1]);
        }
        let sc_bytes = &block[32..96];
        let m_bytes = &block[96..160];

        let mut mint_lo = [vdupq_n_s32(0); TOKENS];
        let mut mint_hi = [vdupq_n_s32(0); TOKENS];
        for g in 0..8 {
            let m_u8 = load_u8x8(&m_bytes[g * 8..(g + 1) * 8].as_chunks::<8>().0[0]);
            let m_u16 = vmovl_u8(m_u8);
            let m_s16 = vreinterpretq_s16_u16(m_u16);
            for t in 0..TOKENS {
                let ab = &acts[t][blk_idx];
                let b_pair_i32 = i32::from(ab.bsums[2 * g]) + i32::from(ab.bsums[2 * g + 1]);
                if let Ok(b_pair) = i16::try_from(b_pair_i32) {
                    let b_half = vdup_n_s16(b_pair);
                    let b_full = vcombine_s16(b_half, b_half);
                    mint_lo[t] = vmlal_s16(mint_lo[t], vget_low_s16(m_s16), b_half);
                    mint_hi[t] = vmlal_high_s16(mint_hi[t], m_s16, b_full);
                } else {
                    let m_lo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(m_u16)));
                    let m_hi = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(m_u16)));
                    let b_vec = vdupq_n_s32(b_pair_i32);
                    mint_lo[t] = vmlaq_s32(mint_lo[t], m_lo, b_vec);
                    mint_hi[t] = vmlaq_s32(mint_hi[t], m_hi, b_vec);
                }
            }
        }
        let mut mint = [[0_i32; TOKENS]; 8];
        for t in 0..TOKENS {
            let mut m_lo = [0_i32; 4];
            let mut m_hi = [0_i32; 4];
            store_s32x4(mint_lo[t], &mut m_lo);
            store_s32x4(mint_hi[t], &mut m_hi);
            for r in 0..4 {
                mint[r][t] = m_lo[r];
                mint[r + 4][t] = m_hi[r];
            }
        }

        let a_groups: [&[[i8; 16]]; TOKENS] =
            std::array::from_fn(|t| acts[t][blk_idx].qs.as_chunks::<16>().0);
        let mut packed_a = [[[vdupq_n_s8(0); 2]; COL_PAIRS]; 16];
        for (a_sub, sub_slots) in packed_a.iter_mut().enumerate() {
            for (cp, slot) in sub_slots.iter_mut().enumerate() {
                let a_even = load_s8x16(&a_groups[cp * 2][a_sub]);
                let a_odd = load_s8x16(&a_groups[cp * 2 + 1][a_sub]);
                *slot = [
                    vcombine_s8(vget_low_s8(a_even), vget_low_s8(a_odd)),
                    vcombine_s8(vget_high_s8(a_even), vget_high_s8(a_odd)),
                ];
            }
        }

        let (d_w_f64, dmin_w_f64) = if FINITE_SCALES {
            let d_half = vreinterpretq_f16_u16(load_u16x8(&block[0..16].as_chunks::<16>().0[0]));
            let dmin_half =
                vreinterpretq_f16_u16(load_u16x8(&block[16..32].as_chunks::<16>().0[0]));
            let d_lo = vcvt_f32_f16(vget_low_f16(d_half));
            let d_hi = vcvt_high_f32_f16(d_half);
            let dmin_lo = vcvt_f32_f16(vget_low_f16(dmin_half));
            let dmin_hi = vcvt_high_f32_f16(dmin_half);
            let mut dw = [0.0_f64; 8];
            let mut dmw = [0.0_f64; 8];
            let dw_pairs = dw.as_chunks_mut::<2>().0;
            store_f64x2(vcvt_f64_f32(vget_low_f32(d_lo)), &mut dw_pairs[0]);
            store_f64x2(vcvt_high_f64_f32(d_lo), &mut dw_pairs[1]);
            store_f64x2(vcvt_f64_f32(vget_low_f32(d_hi)), &mut dw_pairs[2]);
            store_f64x2(vcvt_high_f64_f32(d_hi), &mut dw_pairs[3]);
            let dmw_pairs = dmw.as_chunks_mut::<2>().0;
            store_f64x2(vcvt_f64_f32(vget_low_f32(dmin_lo)), &mut dmw_pairs[0]);
            store_f64x2(vcvt_high_f64_f32(dmin_lo), &mut dmw_pairs[1]);
            store_f64x2(vcvt_f64_f32(vget_low_f32(dmin_hi)), &mut dmw_pairs[2]);
            store_f64x2(vcvt_high_f64_f32(dmin_hi), &mut dmw_pairs[3]);
            (dw, dmw)
        } else {
            let d_f16: [u16; 8] =
                std::array::from_fn(|r| u16::from_le_bytes([block[r * 2], block[r * 2 + 1]]));
            let dmin_f16: [u16; 8] = std::array::from_fn(|r| {
                u16::from_le_bytes([block[16 + r * 2], block[16 + r * 2 + 1]])
            });
            let d_w = bonsai_neon_dot::widen_f16_eight(&d_f16);
            let dmin_w = bonsai_neon_dot::widen_f16_eight(&dmin_f16);
            (
                std::array::from_fn(|r| f64::from(d_w[r / 4][r % 4])),
                std::array::from_fn(|r| f64::from(dmin_w[r / 4][r % 4])),
            )
        };
        let d_act: [f64; TOKENS] = std::array::from_fn(|t| f64::from(acts[t][blk_idx].d));

        for pair in 0..4 {
            let mut sum_pair = [vdupq_n_s32(0); COL_PAIRS];
            for chunk in 0..4 {
                let qs_base = 160 + chunk * 256;
                let mut lo_acc = [vdupq_n_s32(0); COL_PAIRS];
                let mut hi_acc = [vdupq_n_s32(0); COL_PAIRS];
                for sub in 0..2 {
                    let o0 = qs_base + (pair * 2) * 32 + sub * 16;
                    let o1 = qs_base + (pair * 2 + 1) * 32 + sub * 16;
                    let raw0 = load_u8x16(&block[o0..o0 + 16].as_chunks::<16>().0[0]);
                    let raw1 = load_u8x16(&block[o1..o1 + 16].as_chunks::<16>().0[0]);

                    let l0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f));
                    let l1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f));
                    let w_lo0 = vcombine_s8(vget_low_s8(l0), vget_low_s8(l1));
                    let w_lo1 = vcombine_s8(vget_high_s8(l0), vget_high_s8(l1));
                    let a_lo_sub = chunk * 4 + sub;
                    for (cp, &[a0, a1]) in packed_a[a_lo_sub].iter().enumerate() {
                        lo_acc[cp] = smmla_s32(smmla_s32(lo_acc[cp], w_lo0, a0), w_lo1, a1);
                    }

                    let h0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                    let h1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                    let w_hi0 = vcombine_s8(vget_low_s8(h0), vget_low_s8(h1));
                    let w_hi1 = vcombine_s8(vget_high_s8(h0), vget_high_s8(h1));
                    let a_hi_sub = chunk * 4 + 2 + sub;
                    for (cp, &[a0, a1]) in packed_a[a_hi_sub].iter().enumerate() {
                        hi_acc[cp] = smmla_s32(smmla_s32(hi_acc[cp], w_hi0, a0), w_hi1, a1);
                    }
                }
                let sc_lo = &sc_bytes[(chunk * 2) * 8..(chunk * 2 + 1) * 8];
                let sc_hi = &sc_bytes[(chunk * 2 + 1) * 8..(chunk * 2 + 2) * 8];
                let s_lo0 = i32::from(sc_lo[pair * 2]);
                let s_lo1 = i32::from(sc_lo[pair * 2 + 1]);
                let s_hi0 = i32::from(sc_hi[pair * 2]);
                let s_hi1 = i32::from(sc_hi[pair * 2 + 1]);
                let scale_lo = load_s32x4(&[s_lo0, s_lo0, s_lo1, s_lo1]);
                let scale_hi = load_s32x4(&[s_hi0, s_hi0, s_hi1, s_hi1]);
                for cp in 0..COL_PAIRS {
                    sum_pair[cp] = vmlaq_s32(sum_pair[cp], lo_acc[cp], scale_lo);
                    sum_pair[cp] = vmlaq_s32(sum_pair[cp], hi_acc[cp], scale_hi);
                }
            }

            let r0 = pair * 2;
            let r1 = pair * 2 + 1;
            let dw0 = d_w_f64[r0];
            let dm0 = dmin_w_f64[r0];
            let dw1 = d_w_f64[r1];
            let dm1 = dmin_w_f64[r1];
            for (cp, &vec) in sum_pair.iter().enumerate() {
                let mut vals = [0_i32; 4];
                store_s32x4(vec, &mut vals);
                let c0 = cp * 2;
                let c1 = cp * 2 + 1;
                let da0 = d_act[c0];
                let da1 = d_act[c1];
                #[expect(
                    clippy::suboptimal_flops,
                    reason = "Matches non-FMA repacked Q4_K block accumulation order."
                )]
                {
                    acc[r0][c0] +=
                        (dw0 * da0) * f64::from(vals[0]) - (dm0 * da0) * f64::from(mint[r0][c0]);
                    acc[r0][c1] +=
                        (dw0 * da1) * f64::from(vals[1]) - (dm0 * da1) * f64::from(mint[r0][c1]);
                    acc[r1][c0] +=
                        (dw1 * da0) * f64::from(vals[2]) - (dm1 * da0) * f64::from(mint[r1][c0]);
                    acc[r1][c1] +=
                        (dw1 * da1) * f64::from(vals[3]) - (dm1 * da1) * f64::from(mint[r1][c1]);
                }
            }
        }
    }

    acc.map(|row| row.map(f64_to_f32))
}

fn valid_repacked_q4_k_strip<const TOKENS: usize>(
    strip: &[u8],
    acts: &[&[Q8_KActBlock]; TOKENS],
) -> bool {
    let blocks = acts[0].len();
    let Some(expected) = blocks.checked_mul(Q4_K_REPACK8_BLOCK_BYTES) else {
        return false;
    };
    acts.iter().all(|act| act.len() == blocks) && strip.len() == expected
}

fn gemm_q4_k_repacked8_8x_dispatch<
    const FINITE_SCALES: bool,
    const TOKENS: usize,
    const COL_PAIRS: usize,
>(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    if !valid_repacked_q4_k_strip(strip, &acts) {
        return [[0.0; TOKENS]; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`.
        return unsafe {
            gemm_q4_k_repacked8_8x_i8mm::<FINITE_SCALES, TOKENS, COL_PAIRS>(strip, acts)
        };
    }
    if FINITE_SCALES {
        let cols: [[f32; 8]; TOKENS] =
            std::array::from_fn(|t| dot_q4_k_repacked8_finite_scales(caps, strip, acts[t]));
        return std::array::from_fn(|r| std::array::from_fn(|t| cols[t][r]));
    }
    let mut out = [[0.0_f32; TOKENS]; 8];
    for cp in 0..COL_PAIRS {
        let tile = gemm_q4_k_repacked8_8x2(caps, strip, acts[cp * 2], acts[cp * 2 + 1]);
        for (dst_row, src_pair) in out.iter_mut().zip(tile) {
            dst_row[cp * 2] = src_pair[0];
            dst_row[cp * 2 + 1] = src_pair[1];
        }
    }
    out
}

/// Computes an 8-row by 8-token repacked `Q4_K` strip GEMM tile using `I8MM` (`SMMLA`) or exact fallback.
#[must_use]
pub fn gemm_q4_k_repacked8_8x8(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; 8],
) -> [[f32; 8]; 8] {
    gemm_q4_k_repacked8_8x_dispatch::<false, 8, 4>(caps, strip, acts)
}

/// Computes an 8-row by 4-token repacked `Q4_K` strip GEMM tile using `I8MM` (`SMMLA`) or exact fallback.
#[must_use]
pub fn gemm_q4_k_repacked8_8x4(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; 4],
) -> [[f32; 4]; 8] {
    gemm_q4_k_repacked8_8x_dispatch::<false, 4, 2>(caps, strip, acts)
}

/// Computes an 8-row by 8-token finite-scale repacked `Q4_K` strip GEMM tile using `I8MM` (`SMMLA`)
/// + `vcvt_f32_f16` or exact fallback.
#[must_use]
pub fn gemm_q4_k_repacked8_8x8_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; 8],
) -> [[f32; 8]; 8] {
    gemm_q4_k_repacked8_8x_dispatch::<true, 8, 4>(caps, strip, acts)
}

/// Computes an 8-row by 4-token finite-scale repacked `Q4_K` strip GEMM tile using `I8MM` (`SMMLA`)
/// + `vcvt_f32_f16` or exact fallback.
#[must_use]
pub fn gemm_q4_k_repacked8_8x4_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; 4],
) -> [[f32; 4]; 8] {
    gemm_q4_k_repacked8_8x_dispatch::<true, 4, 2>(caps, strip, acts)
}

/// Computes an 8-row by 2-token finite-scale repacked `Q4_K` strip GEMM tile using `I8MM` (`SMMLA`)
/// + `vcvt_f32_f16` or exact fallback.
#[must_use]
pub fn gemm_q4_k_repacked8_8x2_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; 2],
) -> [[f32; 2]; 8] {
    gemm_q4_k_repacked8_8x_dispatch::<true, 2, 1>(caps, strip, acts)
}

/// Pre-interleaved 8-token `Q8_K` activation panel for `I8MM` (`SMMLA`) `Q4_K` / `Q6_K` GEMM.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct Q8_KActPanel8 {
    /// Per-token superblock scales `f64::from(d)` for tokens `0..8`.
    pub d: [f64; 8],
    /// Pre-summed `bsums[2 * g] + bsums[2 * g + 1]` indexed as `[group][token]`.
    pub bsum_pairs: [[i32; 8]; 8],
    /// Narrowed `bsum_pairs` indexed as `[group][token]` when `bsums_fit_i16` is `true`.
    pub bsum_pairs_i16: [[i16; 8]; 8],
    /// Pre-interleaved signed activation bytes `[sub16][col_pair][lo_hi][16]` for `SMMLA`.
    pub qs: [[[[i8; 16]; 2]; 4]; 16],
    /// `true` when every entry in `bsum_pairs` fits in `i16`.
    pub bsums_fit_i16: bool,
}

impl Default for Q8_KActPanel8 {
    fn default() -> Self {
        Self {
            d: [0.0; 8],
            bsum_pairs: [[0; 8]; 8],
            bsum_pairs_i16: [[0; 8]; 8],
            qs: [[[[0; 16]; 2]; 4]; 16],
            bsums_fit_i16: true,
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
fn pack_q8_k_act_panels8_neon(
    acts: &[Q8_KActBlock],
    blocks: usize,
    panel_count: usize,
    panels: &mut [Q8_KActPanel8],
) {
    for p in 0..panel_count {
        let panel_dst = &mut panels[p * blocks..(p + 1) * blocks];
        let tok_base = p * 8;
        for (k, dst) in panel_dst.iter_mut().enumerate() {
            let mut all_fit_i16 = true;
            for t in 0..8 {
                let ab = &acts[(tok_base + t) * blocks + k];
                dst.d[t] = f64::from(ab.d);
                for g in 0..8 {
                    let sum = i32::from(ab.bsums[2 * g]) + i32::from(ab.bsums[2 * g + 1]);
                    dst.bsum_pairs[g][t] = sum;
                    if let Ok(sum_i16) = i16::try_from(sum) {
                        dst.bsum_pairs_i16[g][t] = sum_i16;
                    } else {
                        dst.bsum_pairs_i16[g][t] = 0;
                        all_fit_i16 = false;
                    }
                }
            }
            dst.bsums_fit_i16 = all_fit_i16;
            for cp in 0..4 {
                let a_even = &acts[(tok_base + cp * 2) * blocks + k];
                let a_odd = &acts[(tok_base + cp * 2 + 1) * blocks + k];
                let e_groups = a_even.qs.as_chunks::<16>().0;
                let o_groups = a_odd.qs.as_chunks::<16>().0;
                for a_sub in 0..16 {
                    let e = load_s8x16(&e_groups[a_sub]);
                    let o = load_s8x16(&o_groups[a_sub]);
                    store_s8x16(
                        vcombine_s8(vget_low_s8(e), vget_low_s8(o)),
                        &mut dst.qs[a_sub][cp][0],
                    );
                    store_s8x16(
                        vcombine_s8(vget_high_s8(e), vget_high_s8(o)),
                        &mut dst.qs[a_sub][cp][1],
                    );
                }
            }
        }
    }
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
fn pack_q8_k_act_panels8_portable(
    acts: &[Q8_KActBlock],
    blocks: usize,
    panel_count: usize,
    panels: &mut [Q8_KActPanel8],
) {
    for p in 0..panel_count {
        let panel_dst = &mut panels[p * blocks..(p + 1) * blocks];
        let tok_base = p * 8;
        for (k, dst) in panel_dst.iter_mut().enumerate() {
            let mut all_fit_i16 = true;
            for t in 0..8 {
                let ab = &acts[(tok_base + t) * blocks + k];
                dst.d[t] = f64::from(ab.d);
                for g in 0..8 {
                    let sum = i32::from(ab.bsums[2 * g]) + i32::from(ab.bsums[2 * g + 1]);
                    dst.bsum_pairs[g][t] = sum;
                    if let Ok(sum_i16) = i16::try_from(sum) {
                        dst.bsum_pairs_i16[g][t] = sum_i16;
                    } else {
                        dst.bsum_pairs_i16[g][t] = 0;
                        all_fit_i16 = false;
                    }
                }
            }
            dst.bsums_fit_i16 = all_fit_i16;
            for cp in 0..4 {
                let a_even = &acts[(tok_base + cp * 2) * blocks + k];
                let a_odd = &acts[(tok_base + cp * 2 + 1) * blocks + k];
                for a_sub in 0..16 {
                    let off = a_sub * 16;
                    dst.qs[a_sub][cp][0][0..8].copy_from_slice(&a_even.qs[off..off + 8]);
                    dst.qs[a_sub][cp][0][8..16].copy_from_slice(&a_odd.qs[off..off + 8]);
                    dst.qs[a_sub][cp][1][0..8].copy_from_slice(&a_even.qs[off + 8..off + 16]);
                    dst.qs[a_sub][cp][1][8..16].copy_from_slice(&a_odd.qs[off + 8..off + 16]);
                }
            }
        }
    }
}

/// Pre-packs `panel_count * 8` tokens of `Q8_KActBlock`s (`acts`) into `Q8_KActPanel8`s
/// laid out as `[panel_idx * blocks + k]`.
pub fn pack_q8_k_act_panels8(
    acts: &[Q8_KActBlock],
    blocks: usize,
    panel_count: usize,
    panels: &mut [Q8_KActPanel8],
) {
    if blocks == 0 || panel_count == 0 {
        return;
    }
    let Some(min_acts) = panel_count
        .checked_mul(8)
        .and_then(|t| t.checked_mul(blocks))
    else {
        return;
    };
    let Some(needed_panels) = panel_count.checked_mul(blocks) else {
        return;
    };
    if acts.len() < min_acts || panels.len() < needed_panels {
        return;
    }
    let panels = &mut panels[..needed_panels];
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Baseline NEON is enabled by target configuration and slice bounds were checked above.
        unsafe { pack_q8_k_act_panels8_neon(acts, blocks, panel_count, panels) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        pack_q8_k_act_panels8_portable(acts, blocks, panel_count, panels);
    }
}

fn unpack_q8_k_panel8(panel: &[Q8_KActPanel8], blocks: usize, unpacked: &mut [Q8_KActBlock]) {
    for (k, ap) in panel.iter().enumerate() {
        for cp in 0..4 {
            let t_even = cp * 2;
            let t_odd = cp * 2 + 1;
            {
                let dst_even = &mut unpacked[t_even * blocks + k];
                dst_even.d = f64_to_f32(ap.d[t_even]);
                for a_sub in 0..16 {
                    let off = a_sub * 16;
                    dst_even.qs[off..off + 8].copy_from_slice(&ap.qs[a_sub][cp][0][0..8]);
                    dst_even.qs[off + 8..off + 16].copy_from_slice(&ap.qs[a_sub][cp][1][0..8]);
                }
                for g in 0..8 {
                    let pair = ap.bsum_pairs[g][t_even];
                    let half = pair / 2;
                    dst_even.bsums[2 * g] = i16::try_from(half).unwrap_or(0);
                    dst_even.bsums[2 * g + 1] = i16::try_from(pair - half).unwrap_or(0);
                }
            }
            let dst_odd = &mut unpacked[t_odd * blocks + k];
            dst_odd.d = f64_to_f32(ap.d[t_odd]);
            for a_sub in 0..16 {
                let off = a_sub * 16;
                dst_odd.qs[off..off + 8].copy_from_slice(&ap.qs[a_sub][cp][0][8..16]);
                dst_odd.qs[off + 8..off + 16].copy_from_slice(&ap.qs[a_sub][cp][1][8..16]);
            }
            for g in 0..8 {
                let pair = ap.bsum_pairs[g][t_odd];
                let half = pair / 2;
                dst_odd.bsums[2 * g] = i16::try_from(half).unwrap_or(0);
                dst_odd.bsums[2 * g + 1] = i16::try_from(pair - half).unwrap_or(0);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct UnpackedQ4KWeightBlock {
    d_w: [f64; 8],
    dmin_w: [f64; 8],
    m_bytes: [[u8; 8]; 8],
    sc_pairs: [[[[i32; 4]; 2]; 4]; 4],
    qs: [[[[[[i8; 16]; 2]; 2]; 2]; 4]; 4],
}

#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
struct UnpackedQ4KWeightBlockSlots {
    d_w: [core::mem::MaybeUninit<f64>; 8],
    dmin_w: [core::mem::MaybeUninit<f64>; 8],
    m_bytes: [[core::mem::MaybeUninit<u8>; 8]; 8],
    sc_pairs: [[[[core::mem::MaybeUninit<i32>; 4]; 2]; 4]; 4],
    qs: [[[[[[core::mem::MaybeUninit<i8>; 16]; 2]; 2]; 2]; 4]; 4],
}

#[cfg(target_arch = "aarch64")]
const _: () = {
    assert!(size_of::<UnpackedQ4KWeightBlock>() == size_of::<UnpackedQ4KWeightBlockSlots>());
    assert!(align_of::<UnpackedQ4KWeightBlock>() == align_of::<UnpackedQ4KWeightBlockSlots>());
};

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn epilogue_f64x2_panels(
    acc_buf: &[[[[f64; 2]; 4]; 8]],
    p_base: usize,
    total_tokens: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    if let Some((dst_ptr, dst_stride, bias)) = target.scatter_ptr_and_bias(total_tokens) {
        let bias_pair = bias.map(|b| {
            let quads = b.as_chunks::<4>().0;
            (load_f32x4(&quads[0]), load_f32x4(&quads[1]))
        });
        let inf_v = vdupq_n_f32(f32::INFINITY);
        let mut finite_mask = vdupq_n_u32(u32::MAX);
        for (p_local, p_acc) in acc_buf.iter().enumerate() {
            let t_off = (p_base + p_local) * 8;
            let rows_lo: [float32x4_t; 8] = std::array::from_fn(|r| {
                vcombine_f32(
                    vcvt_f32_f64(load_f64x2(&p_acc[r][0])),
                    vcvt_f32_f64(load_f64x2(&p_acc[r][1])),
                )
            });
            let rows_hi: [float32x4_t; 8] = std::array::from_fn(|r| {
                vcombine_f32(
                    vcvt_f32_f64(load_f64x2(&p_acc[r][2])),
                    vcvt_f32_f64(load_f64x2(&p_acc[r][3])),
                )
            });
            let top_lo = transpose_4x4_f32([rows_lo[0], rows_lo[1], rows_lo[2], rows_lo[3]]);
            let bot_lo = transpose_4x4_f32([rows_lo[4], rows_lo[5], rows_lo[6], rows_lo[7]]);
            let top_hi = transpose_4x4_f32([rows_hi[0], rows_hi[1], rows_hi[2], rows_hi[3]]);
            let bot_hi = transpose_4x4_f32([rows_hi[4], rows_hi[5], rows_hi[6], rows_hi[7]]);
            for t in 0..4 {
                // SAFETY: `total_tokens` and `dst_stride` were validated by `scatter_ptr_and_bias`.
                unsafe {
                    store_scatter_token8(
                        dst_ptr,
                        dst_stride,
                        t_off + t,
                        top_lo[t],
                        bot_lo[t],
                        bias_pair,
                        inf_v,
                        &mut finite_mask,
                    );
                }
                // SAFETY: `total_tokens` and `dst_stride` were validated by `scatter_ptr_and_bias`.
                unsafe {
                    store_scatter_token8(
                        dst_ptr,
                        dst_stride,
                        t_off + 4 + t,
                        top_hi[t],
                        bot_hi[t],
                        bias_pair,
                        inf_v,
                        &mut finite_mask,
                    );
                }
            }
        }
        return vminvq_u32(finite_mask) == u32::MAX;
    }
    if let ScatterTarget::Rows {
        out_rows,
        row_stride,
    } = target
    {
        for (p_local, p_acc) in acc_buf.iter().enumerate() {
            let acc: [[float64x2_t; 4]; 8] =
                std::array::from_fn(|r| std::array::from_fn(|cp| load_f64x2(&p_acc[r][cp])));
            store_f64x2_pairs_as_f32x8(&acc, out_rows, *row_stride, (p_base + p_local) * 8);
        }
    }
    true
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn q4_k_panel_tile<const CP_HALF: usize, const RP_HALF: usize>(
    w_tile: &[UnpackedQ4KWeightBlock],
    p_panels: &[Q8_KActPanel8],
    p_acc: &mut [[[f64; 2]; 4]; 8],
) {
    let cp0 = CP_HALF * 2;
    let cp1 = cp0 + 1;
    let pair0 = RP_HALF * 2;
    let pair1 = pair0 + 1;
    let r0 = pair0 * 2;
    let r1 = r0 + 1;
    let r2 = pair1 * 2;
    let r3 = r2 + 1;

    let mut acc00 = load_f64x2(&p_acc[r0][cp0]);
    let mut acc01 = load_f64x2(&p_acc[r0][cp1]);
    let mut acc10 = load_f64x2(&p_acc[r1][cp0]);
    let mut acc11 = load_f64x2(&p_acc[r1][cp1]);
    let mut acc20 = load_f64x2(&p_acc[r2][cp0]);
    let mut acc21 = load_f64x2(&p_acc[r2][cp1]);
    let mut acc30 = load_f64x2(&p_acc[r3][cp0]);
    let mut acc31 = load_f64x2(&p_acc[r3][cp1]);

    for (wb, ap) in w_tile.iter().zip(p_panels.iter()) {
        let mut sp00 = vdupq_n_s32(0);
        let mut sp01 = vdupq_n_s32(0);
        let mut sp10 = vdupq_n_s32(0);
        let mut sp11 = vdupq_n_s32(0);
        for chunk in 0..4 {
            let mut lo00 = vdupq_n_s32(0);
            let mut lo01 = vdupq_n_s32(0);
            let mut lo10 = vdupq_n_s32(0);
            let mut lo11 = vdupq_n_s32(0);
            let mut hi00 = vdupq_n_s32(0);
            let mut hi01 = vdupq_n_s32(0);
            let mut hi10 = vdupq_n_s32(0);
            let mut hi11 = vdupq_n_s32(0);
            for sub in 0..2 {
                let a_lo_sub = chunk * 4 + sub;
                let a0_0 = load_s8x16(&ap.qs[a_lo_sub][cp0][0]);
                let a0_1 = load_s8x16(&ap.qs[a_lo_sub][cp0][1]);
                let a1_0 = load_s8x16(&ap.qs[a_lo_sub][cp1][0]);
                let a1_1 = load_s8x16(&ap.qs[a_lo_sub][cp1][1]);

                let w0_lo0 = load_s8x16(&wb.qs[pair0][chunk][sub][0][0]);
                let w0_lo1 = load_s8x16(&wb.qs[pair0][chunk][sub][0][1]);
                lo00 = smmla_s32(smmla_s32(lo00, w0_lo0, a0_0), w0_lo1, a0_1);
                lo01 = smmla_s32(smmla_s32(lo01, w0_lo0, a1_0), w0_lo1, a1_1);

                let w1_lo0 = load_s8x16(&wb.qs[pair1][chunk][sub][0][0]);
                let w1_lo1 = load_s8x16(&wb.qs[pair1][chunk][sub][0][1]);
                lo10 = smmla_s32(smmla_s32(lo10, w1_lo0, a0_0), w1_lo1, a0_1);
                lo11 = smmla_s32(smmla_s32(lo11, w1_lo0, a1_0), w1_lo1, a1_1);

                let a_hi_sub = chunk * 4 + 2 + sub;
                let b0_0 = load_s8x16(&ap.qs[a_hi_sub][cp0][0]);
                let b0_1 = load_s8x16(&ap.qs[a_hi_sub][cp0][1]);
                let b1_0 = load_s8x16(&ap.qs[a_hi_sub][cp1][0]);
                let b1_1 = load_s8x16(&ap.qs[a_hi_sub][cp1][1]);

                let w0_hi0 = load_s8x16(&wb.qs[pair0][chunk][sub][1][0]);
                let w0_hi1 = load_s8x16(&wb.qs[pair0][chunk][sub][1][1]);
                hi00 = smmla_s32(smmla_s32(hi00, w0_hi0, b0_0), w0_hi1, b0_1);
                hi01 = smmla_s32(smmla_s32(hi01, w0_hi0, b1_0), w0_hi1, b1_1);

                let w1_hi0 = load_s8x16(&wb.qs[pair1][chunk][sub][1][0]);
                let w1_hi1 = load_s8x16(&wb.qs[pair1][chunk][sub][1][1]);
                hi10 = smmla_s32(smmla_s32(hi10, w1_hi0, b0_0), w1_hi1, b0_1);
                hi11 = smmla_s32(smmla_s32(hi11, w1_hi0, b1_0), w1_hi1, b1_1);
            }
            let scale0_lo = load_s32x4(&wb.sc_pairs[pair0][chunk][0]);
            let scale0_hi = load_s32x4(&wb.sc_pairs[pair0][chunk][1]);
            let scale1_lo = load_s32x4(&wb.sc_pairs[pair1][chunk][0]);
            let scale1_hi = load_s32x4(&wb.sc_pairs[pair1][chunk][1]);
            sp00 = vmlaq_s32(sp00, lo00, scale0_lo);
            sp00 = vmlaq_s32(sp00, hi00, scale0_hi);
            sp01 = vmlaq_s32(sp01, lo01, scale0_lo);
            sp01 = vmlaq_s32(sp01, hi01, scale0_hi);
            sp10 = vmlaq_s32(sp10, lo10, scale1_lo);
            sp10 = vmlaq_s32(sp10, hi10, scale1_hi);
            sp11 = vmlaq_s32(sp11, lo11, scale1_lo);
            sp11 = vmlaq_s32(sp11, hi11, scale1_hi);
        }

        let mut mint_0 = vdupq_n_s32(0);
        let mut mint_1 = vdupq_n_s32(0);
        let mut mint_2 = vdupq_n_s32(0);
        let mut mint_3 = vdupq_n_s32(0);
        if ap.bsums_fit_i16 {
            for g in 0..8 {
                let m_s16 = vreinterpretq_s16_u16(vmovl_u8(load_u8x8(&wb.m_bytes[g])));
                let m_half = if RP_HALF == 0 {
                    vget_low_s16(m_s16)
                } else {
                    vget_high_s16(m_s16)
                };
                let b_vec = load_s16x8(&ap.bsum_pairs_i16[g]);
                if CP_HALF == 0 {
                    mint_0 = vmlal_laneq_s16::<0>(mint_0, m_half, b_vec);
                    mint_1 = vmlal_laneq_s16::<1>(mint_1, m_half, b_vec);
                    mint_2 = vmlal_laneq_s16::<2>(mint_2, m_half, b_vec);
                    mint_3 = vmlal_laneq_s16::<3>(mint_3, m_half, b_vec);
                } else {
                    mint_0 = vmlal_laneq_s16::<4>(mint_0, m_half, b_vec);
                    mint_1 = vmlal_laneq_s16::<5>(mint_1, m_half, b_vec);
                    mint_2 = vmlal_laneq_s16::<6>(mint_2, m_half, b_vec);
                    mint_3 = vmlal_laneq_s16::<7>(mint_3, m_half, b_vec);
                }
            }
        } else {
            let t_base = CP_HALF * 4;
            for g in 0..8 {
                let m_u16 = vmovl_u8(load_u8x8(&wb.m_bytes[g]));
                let m_s32 = vreinterpretq_s32_u32(if RP_HALF == 0 {
                    vmovl_u16(vget_low_u16(m_u16))
                } else {
                    vmovl_u16(vget_high_u16(m_u16))
                });
                let b_s32 = load_s32x4(&[
                    ap.bsum_pairs[g][t_base],
                    ap.bsum_pairs[g][t_base + 1],
                    ap.bsum_pairs[g][t_base + 2],
                    ap.bsum_pairs[g][t_base + 3],
                ]);
                mint_0 = vmlaq_laneq_s32::<0>(mint_0, m_s32, b_s32);
                mint_1 = vmlaq_laneq_s32::<1>(mint_1, m_s32, b_s32);
                mint_2 = vmlaq_laneq_s32::<2>(mint_2, m_s32, b_s32);
                mint_3 = vmlaq_laneq_s32::<3>(mint_3, m_s32, b_s32);
            }
        }
        let mint_p0c0 = vzip1q_s32(mint_0, mint_1);
        let mint_p1c0 = vzip2q_s32(mint_0, mint_1);
        let mint_p0c1 = vzip1q_s32(mint_2, mint_3);
        let mint_p1c1 = vzip2q_s32(mint_2, mint_3);

        let da0 = load_f64x2(&[ap.d[cp0 * 2], ap.d[cp0 * 2 + 1]]);
        let da1 = load_f64x2(&[ap.d[cp1 * 2], ap.d[cp1 * 2 + 1]]);
        let dw0 = vdupq_n_f64(wb.d_w[r0]);
        let dm0 = vdupq_n_f64(wb.dmin_w[r0]);
        let dw1 = vdupq_n_f64(wb.d_w[r1]);
        let dm1 = vdupq_n_f64(wb.dmin_w[r1]);
        let dw2 = vdupq_n_f64(wb.d_w[r2]);
        let dm2 = vdupq_n_f64(wb.dmin_w[r2]);
        let dw3 = vdupq_n_f64(wb.d_w[r3]);
        let dm3 = vdupq_n_f64(wb.dmin_w[r3]);

        let (sum00, sum10) = s32x4_to_f64x2_pair(sp00);
        let (mint00, mint10) = s32x4_to_f64x2_pair(mint_p0c0);
        acc00 = vaddq_f64(
            acc00,
            vsubq_f64(
                vmulq_f64(vmulq_f64(dw0, da0), sum00),
                vmulq_f64(vmulq_f64(dm0, da0), mint00),
            ),
        );
        acc10 = vaddq_f64(
            acc10,
            vsubq_f64(
                vmulq_f64(vmulq_f64(dw1, da0), sum10),
                vmulq_f64(vmulq_f64(dm1, da0), mint10),
            ),
        );

        let (sum01, sum11) = s32x4_to_f64x2_pair(sp01);
        let (mint01, mint11) = s32x4_to_f64x2_pair(mint_p0c1);
        acc01 = vaddq_f64(
            acc01,
            vsubq_f64(
                vmulq_f64(vmulq_f64(dw0, da1), sum01),
                vmulq_f64(vmulq_f64(dm0, da1), mint01),
            ),
        );
        acc11 = vaddq_f64(
            acc11,
            vsubq_f64(
                vmulq_f64(vmulq_f64(dw1, da1), sum11),
                vmulq_f64(vmulq_f64(dm1, da1), mint11),
            ),
        );

        let (sum20, sum30) = s32x4_to_f64x2_pair(sp10);
        let (mint20, mint30) = s32x4_to_f64x2_pair(mint_p1c0);
        acc20 = vaddq_f64(
            acc20,
            vsubq_f64(
                vmulq_f64(vmulq_f64(dw2, da0), sum20),
                vmulq_f64(vmulq_f64(dm2, da0), mint20),
            ),
        );
        acc30 = vaddq_f64(
            acc30,
            vsubq_f64(
                vmulq_f64(vmulq_f64(dw3, da0), sum30),
                vmulq_f64(vmulq_f64(dm3, da0), mint30),
            ),
        );

        let (sum21, sum31) = s32x4_to_f64x2_pair(sp11);
        let (mint21, mint31) = s32x4_to_f64x2_pair(mint_p1c1);
        acc21 = vaddq_f64(
            acc21,
            vsubq_f64(
                vmulq_f64(vmulq_f64(dw2, da1), sum21),
                vmulq_f64(vmulq_f64(dm2, da1), mint21),
            ),
        );
        acc31 = vaddq_f64(
            acc31,
            vsubq_f64(
                vmulq_f64(vmulq_f64(dw3, da1), sum31),
                vmulq_f64(vmulq_f64(dm3, da1), mint31),
            ),
        );
    }

    store_f64x2(acc00, &mut p_acc[r0][cp0]);
    store_f64x2(acc01, &mut p_acc[r0][cp1]);
    store_f64x2(acc10, &mut p_acc[r1][cp0]);
    store_f64x2(acc11, &mut p_acc[r1][cp1]);
    store_f64x2(acc20, &mut p_acc[r2][cp0]);
    store_f64x2(acc21, &mut p_acc[r2][cp1]);
    store_f64x2(acc30, &mut p_acc[r3][cp0]);
    store_f64x2(acc31, &mut p_acc[r3][cp1]);
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn unpack_q4_k_repacked8_tile<const FINITE_SCALES: bool>(
    strip_blocks: &[[u8; 1184]],
    k_base: usize,
    blocks: usize,
    w_tile: &mut [core::mem::MaybeUninit<UnpackedQ4KWeightBlock>],
) {
    let mask_0f = vdupq_n_u8(0x0f);
    for (k_local, wb_slot) in w_tile.iter_mut().enumerate() {
        let slots_ptr = wb_slot.as_mut_ptr().cast::<UnpackedQ4KWeightBlockSlots>();
        // SAFETY: `UnpackedQ4KWeightBlockSlots` has identical size, alignment, and field layout to
        // `UnpackedQ4KWeightBlock`, and every field is `MaybeUninit`, so uninitialized backing bytes are valid.
        let wb = unsafe { &mut *slots_ptr };
        let idx = k_base + k_local;
        if idx + 1 < blocks {
            prefetch_q4_k_repacked8_block(&strip_blocks[idx + 1]);
        }
        let block = &strip_blocks[idx];
        let (d_lo, d_hi, dmin_lo, dmin_hi) = if FINITE_SCALES {
            let d_half = vreinterpretq_f16_u16(load_u16x8(&block[0..16].as_chunks::<16>().0[0]));
            let dmin_half =
                vreinterpretq_f16_u16(load_u16x8(&block[16..32].as_chunks::<16>().0[0]));
            (
                vcvt_f32_f16(vget_low_f16(d_half)),
                vcvt_high_f32_f16(d_half),
                vcvt_f32_f16(vget_low_f16(dmin_half)),
                vcvt_high_f32_f16(dmin_half),
            )
        } else {
            let d_f16: [u16; 8] =
                std::array::from_fn(|r| u16::from_le_bytes([block[r * 2], block[r * 2 + 1]]));
            let dmin_f16: [u16; 8] = std::array::from_fn(|r| {
                u16::from_le_bytes([block[16 + r * 2], block[16 + r * 2 + 1]])
            });
            let (dl, dh) = widen_f16x8_neon(&d_f16);
            let (ml, mh) = widen_f16x8_neon(&dmin_f16);
            (dl, dh, ml, mh)
        };
        let d_pairs = wb.d_w.as_chunks_mut::<2>().0;
        store_f64x2_uninit(vcvt_f64_f32(vget_low_f32(d_lo)), &mut d_pairs[0]);
        store_f64x2_uninit(vcvt_high_f64_f32(d_lo), &mut d_pairs[1]);
        store_f64x2_uninit(vcvt_f64_f32(vget_low_f32(d_hi)), &mut d_pairs[2]);
        store_f64x2_uninit(vcvt_high_f64_f32(d_hi), &mut d_pairs[3]);

        let dmin_pairs = wb.dmin_w.as_chunks_mut::<2>().0;
        store_f64x2_uninit(vcvt_f64_f32(vget_low_f32(dmin_lo)), &mut dmin_pairs[0]);
        store_f64x2_uninit(vcvt_high_f64_f32(dmin_lo), &mut dmin_pairs[1]);
        store_f64x2_uninit(vcvt_f64_f32(vget_low_f32(dmin_hi)), &mut dmin_pairs[2]);
        store_f64x2_uninit(vcvt_high_f64_f32(dmin_hi), &mut dmin_pairs[3]);

        let sc_bytes = &block[32..96];
        let m_bytes = &block[96..160];
        for g in 0..8 {
            write_u8x8_uninit(&mut wb.m_bytes[g], &m_bytes[g * 8..(g + 1) * 8]);
        }
        for pair in 0..4 {
            for chunk in 0..4 {
                let qs_base = 160 + chunk * 256;
                for sub in 0..2 {
                    let o0 = qs_base + (pair * 2) * 32 + sub * 16;
                    let o1 = qs_base + (pair * 2 + 1) * 32 + sub * 16;
                    let raw0 = load_u8x16(&block[o0..o0 + 16].as_chunks::<16>().0[0]);
                    let raw1 = load_u8x16(&block[o1..o1 + 16].as_chunks::<16>().0[0]);

                    let l0 = vreinterpretq_s8_u8(vandq_u8(raw0, mask_0f));
                    let l1 = vreinterpretq_s8_u8(vandq_u8(raw1, mask_0f));
                    store_s8x16_uninit(
                        vcombine_s8(vget_low_s8(l0), vget_low_s8(l1)),
                        &mut wb.qs[pair][chunk][sub][0][0],
                    );
                    store_s8x16_uninit(
                        vcombine_s8(vget_high_s8(l0), vget_high_s8(l1)),
                        &mut wb.qs[pair][chunk][sub][0][1],
                    );

                    let h0 = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                    let h1 = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                    store_s8x16_uninit(
                        vcombine_s8(vget_low_s8(h0), vget_low_s8(h1)),
                        &mut wb.qs[pair][chunk][sub][1][0],
                    );
                    store_s8x16_uninit(
                        vcombine_s8(vget_high_s8(h0), vget_high_s8(h1)),
                        &mut wb.qs[pair][chunk][sub][1][1],
                    );
                }
                let sc_lo = &sc_bytes[(chunk * 2) * 8..(chunk * 2 + 1) * 8];
                let sc_hi = &sc_bytes[(chunk * 2 + 1) * 8..(chunk * 2 + 2) * 8];
                let s_lo0 = i32::from(sc_lo[pair * 2]);
                let s_lo1 = i32::from(sc_lo[pair * 2 + 1]);
                let s_hi0 = i32::from(sc_hi[pair * 2]);
                let s_hi1 = i32::from(sc_hi[pair * 2 + 1]);
                wb.sc_pairs[pair][chunk][0] =
                    [s_lo0, s_lo0, s_lo1, s_lo1].map(core::mem::MaybeUninit::new);
                wb.sc_pairs[pair][chunk][1] =
                    [s_hi0, s_hi0, s_hi1, s_hi1].map(core::mem::MaybeUninit::new);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,i8mm")]
#[expect(
    clippy::too_many_arguments,
    reason = "Shares the tiled Q4_K I8MM pass between single-strip and multi-strip callers."
)]
fn gemm_q4_k_repacked8_8x_panels_i8mm_pass<const FINITE_SCALES: bool>(
    strip_blocks: &[[u8; 1184]],
    w_tile: &mut [core::mem::MaybeUninit<UnpackedQ4KWeightBlock>],
    acc_buf: &mut [core::mem::MaybeUninit<[[[f64; 2]; 4]; 8]>],
    panels: &[Q8_KActPanel8],
    p_base: usize,
    total_tokens: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    for slot in acc_buf.iter_mut() {
        slot.write([[[0.0_f64; 2]; 4]; 8]);
    }
    let acc_init = assume_init_slice_mut(acc_buf);
    let k_tile = w_tile.len();
    for k_base in (0..blocks).step_by(k_tile) {
        let k_len = (blocks - k_base).min(k_tile);
        unpack_q4_k_repacked8_tile::<FINITE_SCALES>(
            strip_blocks,
            k_base,
            blocks,
            &mut w_tile[..k_len],
        );
        let w_init = assume_init_slice(&w_tile[..k_len]);

        for (p_local, p_acc) in acc_init.iter_mut().enumerate() {
            let p_idx = p_base + p_local;
            let p_panels = &panels[p_idx * blocks + k_base..p_idx * blocks + k_base + k_len];
            q4_k_panel_tile::<0, 0>(w_init, p_panels, p_acc);
            q4_k_panel_tile::<0, 1>(w_init, p_panels, p_acc);
            q4_k_panel_tile::<1, 0>(w_init, p_panels, p_acc);
            q4_k_panel_tile::<1, 1>(w_init, p_panels, p_acc);
        }
    }

    epilogue_f64x2_panels(acc_init, p_base, total_tokens, target)
}

#[cfg(target_arch = "aarch64")]
const Q4_K_K_TILE_SMALL: usize = 1;
#[cfg(target_arch = "aarch64")]
const Q4_K_T_PANEL_SMALL: usize = 8;
#[cfg(target_arch = "aarch64")]
const Q4_K_K_TILE: usize = 2;
#[cfg(target_arch = "aarch64")]
const Q4_K_T_PANEL: usize = 8;

#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q4_k_repacked8_8x_panels_i8mm_tiled<
    const FINITE_SCALES: bool,
    const K_TILE: usize,
    const T_PANEL: usize,
>(
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    let strip_blocks = strip.as_chunks::<1184>().0;
    let mut w_tile = [const { core::mem::MaybeUninit::<UnpackedQ4KWeightBlock>::uninit() }; K_TILE];
    let mut acc_buf = [const { core::mem::MaybeUninit::<[[[f64; 2]; 4]; 8]>::uninit() }; T_PANEL];
    let mut all_finite = true;
    let total_tokens = panel_count * 8;

    for p_base in (0..panel_count).step_by(T_PANEL) {
        let p_len = (panel_count - p_base).min(T_PANEL);
        if !gemm_q4_k_repacked8_8x_panels_i8mm_pass::<FINITE_SCALES>(
            strip_blocks,
            &mut w_tile,
            &mut acc_buf[..p_len],
            panels,
            p_base,
            total_tokens,
            blocks,
            target,
        ) {
            all_finite = false;
        }
    }
    all_finite
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q4_k_repacked8_8x_panels_i8mm<const FINITE_SCALES: bool>(
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    if panel_count <= Q4_K_T_PANEL_SMALL {
        gemm_q4_k_repacked8_8x_panels_i8mm_tiled::<
            FINITE_SCALES,
            Q4_K_K_TILE_SMALL,
            Q4_K_T_PANEL_SMALL,
        >(strip, panels, panel_count, blocks, target)
    } else {
        gemm_q4_k_repacked8_8x_panels_i8mm_tiled::<FINITE_SCALES, Q4_K_K_TILE, Q4_K_T_PANEL>(
            strip,
            panels,
            panel_count,
            blocks,
            target,
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon,i8mm")]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-strip repacked Q4_K I8MM kernel binds strip data, range, panels, band target, and bias."
)]
fn gemm_q4_k_repacked8_8x_panels_strips_i8mm_tiled<
    const FINITE_SCALES: bool,
    const K_TILE: usize,
    const T_PANEL: usize,
>(
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    strip_bytes: usize,
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
) -> bool {
    let mut w_tile = [const { core::mem::MaybeUninit::<UnpackedQ4KWeightBlock>::uninit() }; K_TILE];
    let mut acc_buf = [const { core::mem::MaybeUninit::<[[[f64; 2]; 4]; 8]>::uninit() }; T_PANEL];
    let mut all_finite = true;
    let total_tokens = panel_count * 8;

    for p_base in (0..panel_count).step_by(T_PANEL) {
        let p_len = (panel_count - p_base).min(T_PANEL);
        for strip_idx in 0..strip_count {
            let off = (start_strip + strip_idx) * strip_bytes;
            let strip_blocks = data[off..off + strip_bytes].as_chunks::<1184>().0;
            let mut target = ScatterTarget::Band {
                band,
                local_col: local_col + strip_idx * 8,
                bias: strip_bias_at(bias, strip_idx),
            };
            if !gemm_q4_k_repacked8_8x_panels_i8mm_pass::<FINITE_SCALES>(
                strip_blocks,
                &mut w_tile,
                &mut acc_buf[..p_len],
                panels,
                p_base,
                total_tokens,
                blocks,
                &mut target,
            ) {
                all_finite = false;
            }
        }
    }
    all_finite
}

fn gemm_q4_k_repacked8_8x_panels_dispatch<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    if panel_count == 0 {
        return true;
    }
    let Some(tokens) = panel_count.checked_mul(8) else {
        return false;
    };
    let Some(expected_panels) = panel_count.checked_mul(blocks) else {
        return false;
    };
    let Some(expected_strip) = blocks.checked_mul(Q4_K_REPACK8_BLOCK_BYTES) else {
        return false;
    };
    if !target.validate(tokens) || panels.len() != expected_panels || strip.len() != expected_strip
    {
        return false;
    }
    if blocks == 0 {
        return target.fill_zero(tokens);
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
        // and all slice lengths, strides, and target bounds were validated above.
        return unsafe {
            gemm_q4_k_repacked8_8x_panels_i8mm::<FINITE_SCALES>(
                strip,
                panels,
                panel_count,
                blocks,
                target,
            )
        };
    }

    let mut unpacked = vec![Q8_KActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_k_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
            dot_q4_k_repacked8(caps, strip, &unpacked[t * blocks..(t + 1) * blocks])
        });
        if !target.write_fallback_panel(p * 8, &cols) {
            all_finite = false;
        }
    }
    all_finite
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked `Q4_K` strip GEMM over pre-packed
/// `Q8_KActPanel8`s with K-blocked L1D weight tiles (`I8MM` `SMMLA`, or exact `SDOT`/portable fallback).
pub fn gemm_q4_k_repacked8_8x_panels(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    out_rows: &mut [f32],
    row_stride: usize,
) {
    let mut target = ScatterTarget::Rows {
        out_rows,
        row_stride,
    };
    let _ = gemm_q4_k_repacked8_8x_panels_dispatch::<false>(
        caps,
        strip,
        panels,
        panel_count,
        blocks,
        &mut target,
    );
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked finite-scale `Q4_K` strip GEMM
/// over pre-packed `Q8_KActPanel8`s (`0-ULP` vs `dot_q4_k_row`).
pub fn gemm_q4_k_repacked8_8x_panels_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    out_rows: &mut [f32],
    row_stride: usize,
) {
    let mut target = ScatterTarget::Rows {
        out_rows,
        row_stride,
    };
    let _ = gemm_q4_k_repacked8_8x_panels_dispatch::<true>(
        caps,
        strip,
        panels,
        panel_count,
        blocks,
        &mut target,
    );
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked `Q4_K` strip GEMM, scattering directly
/// into `[token * out_stride .. token * out_stride + 8]` with optional bias addition.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_q4_k_repacked8_8x_panels_scatter_biased<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    out_tokens: &mut [f32],
    out_stride: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Scatter {
        out_tokens,
        out_stride,
        bias,
    };
    gemm_q4_k_repacked8_8x_panels_dispatch::<FINITE_SCALES>(
        caps,
        strip,
        panels,
        panel_count,
        blocks,
        &mut target,
    )
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked `Q4_K` strip GEMM into a disjoint
/// `RowMajorBand` slice at `local_col` with optional bias addition.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_q4_k_repacked8_8x_panels_into_band<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Band {
        band,
        local_col,
        bias,
    };
    gemm_q4_k_repacked8_8x_panels_dispatch::<FINITE_SCALES>(
        caps,
        strip,
        panels,
        panel_count,
        blocks,
        &mut target,
    )
}

/// Computes `strip_count` contiguous 8-row repacked `Q4_K` strips starting at `start_strip` by
/// `(panel_count * 8)`-token GEMMs into a disjoint `RowMajorBand` slice at `local_col`, tiling
/// `T_PANEL` across strips so activation panels stay L1D/L2-hot.
///
/// Returns `true` when every written output element is finite.
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-strip band GEMM binds repacked strips, range, pre-packed panels, band target, and bias."
)]
pub fn gemm_q4_k_repacked8_8x_panels_strips_into_band<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
) -> bool {
    if strip_count == 0 || panel_count == 0 {
        return true;
    }
    let Some((tokens, _total_rows)) = validate_strips_band(
        strip_count,
        panel_count,
        blocks,
        panels.len(),
        band,
        local_col,
        bias,
    ) else {
        return false;
    };
    let Some(end_strip) = start_strip.checked_add(strip_count) else {
        return false;
    };
    let Some(strip_bytes) = blocks.checked_mul(Q4_K_REPACK8_BLOCK_BYTES) else {
        return false;
    };
    let Some(required_bytes) = end_strip.checked_mul(strip_bytes) else {
        return false;
    };
    if data.len() < required_bytes {
        return false;
    }
    if blocks == 0 {
        return fill_zero_strips_into_band(strip_count, tokens, band, local_col, bias);
    }

    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        return if panel_count <= Q4_K_T_PANEL_SMALL {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q4_k_repacked8_8x_panels_strips_i8mm_tiled::<
                    FINITE_SCALES,
                    Q4_K_K_TILE_SMALL,
                    Q4_K_T_PANEL_SMALL,
                >(
                    data,
                    start_strip,
                    strip_count,
                    strip_bytes,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                )
            }
        } else {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q4_k_repacked8_8x_panels_strips_i8mm_tiled::<
                    FINITE_SCALES,
                    Q4_K_K_TILE,
                    Q4_K_T_PANEL,
                >(
                    data,
                    start_strip,
                    strip_count,
                    strip_bytes,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                )
            }
        };
    }

    let mut unpacked = vec![Q8_KActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_k_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        for strip_idx in 0..strip_count {
            let off = (start_strip + strip_idx) * strip_bytes;
            let strip = &data[off..off + strip_bytes];
            let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
                dot_q4_k_repacked8(caps, strip, &unpacked[t * blocks..(t + 1) * blocks])
            });
            let mut target = ScatterTarget::Band {
                band,
                local_col: local_col + strip_idx * 8,
                bias: strip_bias_at(bias, strip_idx),
            };
            if !target.write_fallback_panel(p * 8, &cols) {
                all_finite = false;
            }
        }
    }
    all_finite
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn unpack_q6_k_4quarters_16(
    block: &[u8; 210],
    half_idx: usize,
    sub: usize,
) -> ([int8x16_t; 4], [i32; 4]) {
    let low_off0 = half_idx * 64 + sub * 16;
    let low_off1 = low_off0 + 32;
    let high_off = 128 + half_idx * 32 + sub * 16;
    let ql0 = load_u8x16(&block[low_off0..low_off0 + 16].as_chunks::<16>().0[0]);
    let ql1 = load_u8x16(&block[low_off1..low_off1 + 16].as_chunks::<16>().0[0]);
    let qh = load_u8x16(&block[high_off..high_off + 16].as_chunks::<16>().0[0]);

    let mask_0f = vdupq_n_u8(0x0f);
    let mask_30 = vdupq_n_u8(0x30);
    let bias_32 = vdupq_n_s8(32);

    let lo0 = vandq_u8(ql0, mask_0f);
    let lo1 = vandq_u8(ql1, mask_0f);
    let lo2 = vshrq_n_u8(ql0, 4);
    let lo3 = vshrq_n_u8(ql1, 4);

    let hi0 = vandq_u8(vshlq_n_u8(qh, 4), mask_30);
    let hi1 = vandq_u8(vshlq_n_u8(qh, 2), mask_30);
    let hi2 = vandq_u8(qh, mask_30);
    let hi3 = vandq_u8(vshrq_n_u8(qh, 2), mask_30);

    let w = [
        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo0, hi0)), bias_32),
        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo1, hi1)), bias_32),
        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo2, hi2)), bias_32),
        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo3, hi3)), bias_32),
    ];
    let sc_base = 192 + half_idx * 8 + sub;
    let s = [
        i32::from(block[sc_base].cast_signed()),
        i32::from(block[sc_base + 2].cast_signed()),
        i32::from(block[sc_base + 4].cast_signed()),
        i32::from(block[sc_base + 6].cast_signed()),
    ];
    (w, s)
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn prefetch_q6_k_block(ptr: *const u8) {
    prefetch_l1(ptr);
    prefetch_l1(ptr.wrapping_add(64));
    prefetch_l1(ptr.wrapping_add(128));
    prefetch_l1(ptr.wrapping_add(192));
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
fn dot_q6_k_8rows_inner<const FINITE_SCALES: bool>(
    r_chunks: [&[[u8; 210]]; 8],
    next_r_chunks: Option<[&[[u8; 210]]; 8]>,
    act: &[Q8_KActBlock],
) -> [f32; 8] {
    let total_blocks = act.len();
    let mut acc01 = vdupq_n_f64(0.0_f64);
    let mut acc23 = vdupq_n_f64(0.0_f64);
    let mut acc45 = vdupq_n_f64(0.0_f64);
    let mut acc67 = vdupq_n_f64(0.0_f64);
    let zero = vdupq_n_s32(0);

    for (blk_idx, ab) in act.iter().enumerate() {
        if blk_idx + 2 < total_blocks {
            for r in &r_chunks {
                prefetch_q6_k_block(r[blk_idx + 2].as_ptr());
            }
        } else if let Some(next) = next_r_chunks {
            let next_idx = if total_blocks < 2 {
                0
            } else {
                blk_idx + 2 - total_blocks
            };
            if next_idx < total_blocks {
                for r in &next {
                    prefetch_q6_k_block(r[next_idx].as_ptr());
                }
            }
        }
        let blocks: [&[u8; 210]; 8] = std::array::from_fn(|r| &r_chunks[r][blk_idx]);
        let a_groups = ab.qs.as_chunks::<16>().0;

        let mut row_acc = [zero; 8];
        for half_idx in 0..2 {
            let h_base = half_idx * 8;
            for sub in 0..2 {
                let a0 = load_s8x16(&a_groups[h_base + sub]);
                let a1 = load_s8x16(&a_groups[h_base + 2 + sub]);
                let a2 = load_s8x16(&a_groups[h_base + 4 + sub]);
                let a3 = load_s8x16(&a_groups[h_base + 6 + sub]);
                for (r, block) in blocks.iter().enumerate() {
                    let (w_q, s_q) = unpack_q6_k_4quarters_16(block, half_idx, sub);
                    let d0 = vdotq_s32(zero, w_q[0], a0);
                    let d1 = vdotq_s32(zero, w_q[1], a1);
                    let d2 = vdotq_s32(zero, w_q[2], a2);
                    let d3 = vdotq_s32(zero, w_q[3], a3);
                    let q_dots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    row_acc[r] = vmlaq_s32(row_acc[r], q_dots, load_s32x4(&s_q));
                }
            }
        }

        let sum_03 = vpaddq_s32(
            vpaddq_s32(row_acc[0], row_acc[1]),
            vpaddq_s32(row_acc[2], row_acc[3]),
        );
        let sum_47 = vpaddq_s32(
            vpaddq_s32(row_acc[4], row_acc[5]),
            vpaddq_s32(row_acc[6], row_acc[7]),
        );
        let (sum_01, sum_23) = s32x4_to_f64x2_pair(sum_03);
        let (sum_45, sum_67) = s32x4_to_f64x2_pair(sum_47);

        let (w_lo, w_hi) = if FINITE_SCALES {
            let lo_u64 = u64::from(u16::from_le_bytes([blocks[0][208], blocks[0][209]]))
                | (u64::from(u16::from_le_bytes([blocks[1][208], blocks[1][209]])) << 16)
                | (u64::from(u16::from_le_bytes([blocks[2][208], blocks[2][209]])) << 32)
                | (u64::from(u16::from_le_bytes([blocks[3][208], blocks[3][209]])) << 48);
            let hi_u64 = u64::from(u16::from_le_bytes([blocks[4][208], blocks[4][209]]))
                | (u64::from(u16::from_le_bytes([blocks[5][208], blocks[5][209]])) << 16)
                | (u64::from(u16::from_le_bytes([blocks[6][208], blocks[6][209]])) << 32)
                | (u64::from(u16::from_le_bytes([blocks[7][208], blocks[7][209]])) << 48);
            let d_half =
                vreinterpretq_f16_u16(vcombine_u16(vcreate_u16(lo_u64), vcreate_u16(hi_u64)));
            (
                vcvt_f32_f16(vget_low_f16(d_half)),
                vcvt_high_f32_f16(d_half),
            )
        } else {
            let d_bits: [u16; 8] = blocks.map(|b| u16::from_le_bytes([b[208], b[209]]));
            widen_f16x8_neon(&d_bits)
        };

        let d_act_v = vdupq_n_f64(f64::from(ab.d));
        let dw_01 = vcvt_f64_f32(vget_low_f32(w_lo));
        let dw_23 = vcvt_high_f64_f32(w_lo);
        let dw_45 = vcvt_f64_f32(vget_low_f32(w_hi));
        let dw_67 = vcvt_high_f64_f32(w_hi);

        acc01 = vaddq_f64(acc01, vmulq_f64(vmulq_f64(dw_01, d_act_v), sum_01));
        acc23 = vaddq_f64(acc23, vmulq_f64(vmulq_f64(dw_23, d_act_v), sum_23));
        acc45 = vaddq_f64(acc45, vmulq_f64(vmulq_f64(dw_45, d_act_v), sum_45));
        acc67 = vaddq_f64(acc67, vmulq_f64(vmulq_f64(dw_67, d_act_v), sum_67));
    }

    let mut out_lo = [0.0_f32; 4];
    let mut out_hi = [0.0_f32; 4];
    store_f32x4(
        vcombine_f32(vcvt_f32_f64(acc01), vcvt_f32_f64(acc23)),
        &mut out_lo,
    );
    store_f32x4(
        vcombine_f32(vcvt_f32_f64(acc45), vcvt_f32_f64(acc67)),
        &mut out_hi,
    );
    [
        out_lo[0], out_lo[1], out_lo[2], out_lo[3], out_hi[0], out_hi[1], out_hi[2], out_hi[3],
    ]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_q6_k_8rows_dotprod(rows: [&[u8]; 8], act: &[Q8_KActBlock]) -> [f32; 8] {
    let r_chunks: [&[[u8; 210]]; 8] = rows.map(|r| r.as_chunks::<210>().0);
    dot_q6_k_8rows_inner::<false>(r_chunks, None, act)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_q6_k_8rows_finite_scales_strips_dotprod(
    data: &[u8],
    start_row: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    let row_bytes = act.len() * Q6_K_BLOCK_BYTES;
    for strip_idx in 0..strip_count {
        let base_row = start_row + strip_idx * 8;
        let r_chunks: [&[[u8; 210]]; 8] = std::array::from_fn(|r| {
            let off = (base_row + r) * row_bytes;
            data[off..off + row_bytes].as_chunks::<210>().0
        });
        let next_r_chunks = (strip_idx + 1 < strip_count).then(|| {
            std::array::from_fn(|r| {
                let off = (base_row + 8 + r) * row_bytes;
                data[off..off + row_bytes].as_chunks::<210>().0
            })
        });
        let vals = dot_q6_k_8rows_inner::<true>(r_chunks, next_r_chunks, act);
        out[strip_idx * 8..(strip_idx + 1) * 8].copy_from_slice(&vals);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q6_k_8x_i8mm<const TOKENS: usize, const COL_PAIRS: usize>(
    rows: [&[u8]; 8],
    acts: [&[Q8_KActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    let r_chunks: [&[[u8; 210]]; 8] = rows.map(|r| r.as_chunks::<210>().0);
    let total_blocks = acts[0].len();
    let mut acc = [[0.0_f64; TOKENS]; 8];

    for blk_idx in 0..total_blocks {
        if blk_idx + 2 < total_blocks {
            for r in &r_chunks {
                let ptr = r[blk_idx + 2].as_ptr();
                prefetch_l1(ptr);
                prefetch_l1(ptr.wrapping_add(64));
                prefetch_l1(ptr.wrapping_add(128));
            }
        }
        let blocks: [&[u8; 210]; 8] = std::array::from_fn(|r| &r_chunks[r][blk_idx]);
        let d_bits: [u16; 8] = blocks.map(|b| u16::from_le_bytes([b[208], b[209]]));
        let d_weights = bonsai_neon_dot::widen_f16_eight(&d_bits);
        let a_groups: [&[[i8; 16]]; TOKENS] =
            std::array::from_fn(|t| acts[t][blk_idx].qs.as_chunks::<16>().0);

        let mut packed_a = [[[[vdupq_n_s8(0); 2]; COL_PAIRS]; 4]; 4];
        for half_idx in 0..2 {
            for sub in 0..2 {
                let hs = half_idx * 2 + sub;
                for quarter in 0..4 {
                    let a_sub = half_idx * 8 + quarter * 2 + sub;
                    for cp in 0..COL_PAIRS {
                        let a_even = load_s8x16(&a_groups[cp * 2][a_sub]);
                        let a_odd = load_s8x16(&a_groups[cp * 2 + 1][a_sub]);
                        packed_a[hs][quarter][cp] = [
                            vcombine_s8(vget_low_s8(a_even), vget_low_s8(a_odd)),
                            vcombine_s8(vget_high_s8(a_even), vget_high_s8(a_odd)),
                        ];
                    }
                }
            }
        }

        let d_act: [f64; TOKENS] = std::array::from_fn(|t| f64::from(acts[t][blk_idx].d));
        for pair in 0..4 {
            let mut pair_acc = [vdupq_n_s32(0); COL_PAIRS];
            for half_idx in 0..2 {
                for sub in 0..2 {
                    let hs = half_idx * 2 + sub;
                    let (w_even, s_even) =
                        unpack_q6_k_4quarters_16(blocks[pair * 2], half_idx, sub);
                    let (w_odd, s_odd) =
                        unpack_q6_k_4quarters_16(blocks[pair * 2 + 1], half_idx, sub);
                    for q in 0..4 {
                        let w_0 = vcombine_s8(vget_low_s8(w_even[q]), vget_low_s8(w_odd[q]));
                        let w_1 = vcombine_s8(vget_high_s8(w_even[q]), vget_high_s8(w_odd[q]));
                        let s_vec = load_s32x4(&[s_even[q], s_even[q], s_odd[q], s_odd[q]]);
                        for (cp, &[a_0, a_1]) in packed_a[hs][q].iter().enumerate() {
                            let g = smmla_s32(smmla_s32(vdupq_n_s32(0), w_0, a_0), w_1, a_1);
                            pair_acc[cp] = vmlaq_s32(pair_acc[cp], g, s_vec);
                        }
                    }
                }
            }

            let r0 = pair * 2;
            let r1 = pair * 2 + 1;
            let dw0 = f64::from(d_weights[r0 / 4][r0 % 4]);
            let dw1 = f64::from(d_weights[r1 / 4][r1 % 4]);
            for (cp, &vec) in pair_acc.iter().enumerate() {
                let mut vals = [0_i32; 4];
                store_s32x4(vec, &mut vals);
                let c0 = cp * 2;
                let c1 = cp * 2 + 1;
                let da0 = d_act[c0];
                let da1 = d_act[c1];
                #[expect(
                    clippy::suboptimal_flops,
                    reason = "Matches non-FMA Q6_K block accumulation order."
                )]
                {
                    acc[r0][c0] += (dw0 * da0) * f64::from(vals[0]);
                    acc[r0][c1] += (dw0 * da1) * f64::from(vals[1]);
                    acc[r1][c0] += (dw1 * da0) * f64::from(vals[2]);
                    acc[r1][c1] += (dw1 * da1) * f64::from(vals[3]);
                }
            }
        }
    }
    acc.map(|row| row.map(f64_to_f32))
}

fn valid_q6_k_rows(rows: &[&[u8]; 8], act_blocks: usize) -> bool {
    let Some(expected) = act_blocks.checked_mul(Q6_K_BLOCK_BYTES) else {
        return false;
    };
    rows.iter().all(|row| row.len() == expected)
}

/// Computes eight `Q6_K` row dot products while sharing activations per superblock (`0-ULP` vs `dot_q6_k_row`).
#[must_use]
pub fn dot_q6_k_8rows(caps: Arm64QuantCaps, rows: [&[u8]; 8], act: &[Q8_KActBlock]) -> [f32; 8] {
    if !valid_q6_k_rows(&rows, act.len()) {
        return [0.0; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`.
        return unsafe { dot_q6_k_8rows_dotprod(rows, act) };
    }
    if caps.dotprod {
        let lo = dot_q6_k_4rows(caps, [rows[0], rows[1], rows[2], rows[3]], act);
        let hi = dot_q6_k_4rows(caps, [rows[4], rows[5], rows[6], rows[7]], act);
        return [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
    }
    rows.map(|row| dot_q6_k_row(caps, row, act))
}

/// Computes eight load-validated finite-scale `Q6_K` row dot products using native `FCVTL`/`FCVTL2`
/// (`0-ULP` vs `dot_q6_k_row`).
#[must_use]
pub fn dot_q6_k_8rows_finite_scales(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    act: &[Q8_KActBlock],
) -> [f32; 8] {
    if !valid_q6_k_rows(&rows, act.len()) {
        return [0.0; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        let r_chunks: [&[[u8; 210]]; 8] = rows.map(|r| r.as_chunks::<210>().0);
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`.
        return unsafe { dot_q6_k_8rows_inner::<true>(r_chunks, None, act) };
    }
    dot_q6_k_8rows(caps, rows, act)
}

/// Computes `strip_count` contiguous 8-row strips (`strip_count * 8` rows starting at `start_row`)
/// of load-validated finite-scale `Q6_K` dot products with cross-strip prefetching (`0-ULP` vs `dot_q6_k_row`).
pub fn dot_q6_k_8rows_finite_scales_strips(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_row: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    if strip_count == 0 {
        return;
    }
    let Some(total_rows) = strip_count.checked_mul(8) else {
        return;
    };
    let Some(end_row) = start_row.checked_add(total_rows) else {
        return;
    };
    let Some(row_bytes) = act.len().checked_mul(Q6_K_BLOCK_BYTES) else {
        return;
    };
    let Some(required_bytes) = end_row.checked_mul(row_bytes) else {
        return;
    };
    if out.len() < total_rows || data.len() < required_bytes {
        return;
    }
    if act.is_empty() {
        out[..total_rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and all row/byte/output bounds were validated above.
        unsafe {
            dot_q6_k_8rows_finite_scales_strips_dotprod(data, start_row, strip_count, act, out);
        }
        return;
    }
    for strip_idx in 0..strip_count {
        let base_row = start_row + strip_idx * 8;
        let rows: [&[u8]; 8] = std::array::from_fn(|r| {
            let off = (base_row + r) * row_bytes;
            &data[off..off + row_bytes]
        });
        let vals = dot_q6_k_8rows(caps, rows, act);
        out[strip_idx * 8..(strip_idx + 1) * 8].copy_from_slice(&vals);
    }
}

fn gemm_q6_k_8x_dispatch<const TOKENS: usize, const COL_PAIRS: usize>(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_KActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    let blocks = acts[0].len();
    if acts.iter().any(|act| act.len() != blocks) || !valid_q6_k_rows(&rows, blocks) {
        return [[0.0; TOKENS]; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`.
        return unsafe { gemm_q6_k_8x_i8mm::<TOKENS, COL_PAIRS>(rows, acts) };
    }
    let cols: [[f32; 8]; TOKENS] = std::array::from_fn(|t| dot_q6_k_8rows(caps, rows, acts[t]));
    std::array::from_fn(|r| std::array::from_fn(|t| cols[t][r]))
}

/// Computes an 8-row by 8-token `Q6_K` tile using `I8MM` (`SMMLA`) or exact `SDOT`/portable fallback.
#[must_use]
pub fn gemm_q6_k_8x8(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_KActBlock]; 8],
) -> [[f32; 8]; 8] {
    gemm_q6_k_8x_dispatch::<8, 4>(caps, rows, acts)
}

/// Computes an 8-row by 4-token `Q6_K` tile using `I8MM` (`SMMLA`) or exact `SDOT`/portable fallback.
#[must_use]
pub fn gemm_q6_k_8x4(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_KActBlock]; 4],
) -> [[f32; 4]; 8] {
    gemm_q6_k_8x_dispatch::<4, 2>(caps, rows, acts)
}

/// Computes an 8-row by 2-token `Q6_K` tile using `I8MM` (`SMMLA`) or exact `SDOT`/portable fallback.
#[must_use]
pub fn gemm_q6_k_8x2(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    acts: [&[Q8_KActBlock]; 2],
) -> [[f32; 2]; 8] {
    gemm_q6_k_8x_dispatch::<2, 1>(caps, rows, acts)
}

#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct UnpackedQ6KWeightBlock {
    d_w: [f64; 8],
    scales: [[[[i32; 4]; 4]; 4]; 4],
    qs: [[[[[i8; 16]; 2]; 4]; 4]; 4],
}

#[cfg(target_arch = "aarch64")]
#[repr(C, align(16))]
struct UnpackedQ6KWeightBlockSlots {
    d_w: [core::mem::MaybeUninit<f64>; 8],
    scales: [[[[core::mem::MaybeUninit<i32>; 4]; 4]; 4]; 4],
    qs: [[[[[core::mem::MaybeUninit<i8>; 16]; 2]; 4]; 4]; 4],
}

#[cfg(target_arch = "aarch64")]
const _: () = {
    assert!(size_of::<UnpackedQ6KWeightBlock>() == size_of::<UnpackedQ6KWeightBlockSlots>());
    assert!(align_of::<UnpackedQ6KWeightBlock>() == align_of::<UnpackedQ6KWeightBlockSlots>());
};

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn q6_k_panel_tile<const CP_HALF: usize, const RP_HALF: usize>(
    w_tile: &[UnpackedQ6KWeightBlock],
    p_panels: &[Q8_KActPanel8],
    p_acc: &mut [[[f64; 2]; 4]; 8],
) {
    let cp0 = CP_HALF * 2;
    let cp1 = cp0 + 1;
    let pair0 = RP_HALF * 2;
    let pair1 = pair0 + 1;
    let r0 = pair0 * 2;
    let r1 = r0 + 1;
    let r2 = pair1 * 2;
    let r3 = r2 + 1;

    let mut acc00 = load_f64x2(&p_acc[r0][cp0]);
    let mut acc01 = load_f64x2(&p_acc[r0][cp1]);
    let mut acc10 = load_f64x2(&p_acc[r1][cp0]);
    let mut acc11 = load_f64x2(&p_acc[r1][cp1]);
    let mut acc20 = load_f64x2(&p_acc[r2][cp0]);
    let mut acc21 = load_f64x2(&p_acc[r2][cp1]);
    let mut acc30 = load_f64x2(&p_acc[r3][cp0]);
    let mut acc31 = load_f64x2(&p_acc[r3][cp1]);

    for (wb, ap) in w_tile.iter().zip(p_panels.iter()) {
        let mut p0_c0 = vdupq_n_s32(0);
        let mut p0_c1 = vdupq_n_s32(0);
        let mut p1_c0 = vdupq_n_s32(0);
        let mut p1_c1 = vdupq_n_s32(0);
        for half_idx in 0..2 {
            for sub in 0..2 {
                let hs = half_idx * 2 + sub;
                for q in 0..4 {
                    let a_sub = half_idx * 8 + q * 2 + sub;
                    let a0_0 = load_s8x16(&ap.qs[a_sub][cp0][0]);
                    let a0_1 = load_s8x16(&ap.qs[a_sub][cp0][1]);
                    let a1_0 = load_s8x16(&ap.qs[a_sub][cp1][0]);
                    let a1_1 = load_s8x16(&ap.qs[a_sub][cp1][1]);

                    let w0_0 = load_s8x16(&wb.qs[pair0][hs][q][0]);
                    let w0_1 = load_s8x16(&wb.qs[pair0][hs][q][1]);
                    let s0 = load_s32x4(&wb.scales[pair0][hs][q]);
                    let g00 = smmla_s32(smmla_s32(vdupq_n_s32(0), w0_0, a0_0), w0_1, a0_1);
                    let g01 = smmla_s32(smmla_s32(vdupq_n_s32(0), w0_0, a1_0), w0_1, a1_1);
                    p0_c0 = vmlaq_s32(p0_c0, g00, s0);
                    p0_c1 = vmlaq_s32(p0_c1, g01, s0);

                    let w1_0 = load_s8x16(&wb.qs[pair1][hs][q][0]);
                    let w1_1 = load_s8x16(&wb.qs[pair1][hs][q][1]);
                    let s1 = load_s32x4(&wb.scales[pair1][hs][q]);
                    let g10 = smmla_s32(smmla_s32(vdupq_n_s32(0), w1_0, a0_0), w1_1, a0_1);
                    let g11 = smmla_s32(smmla_s32(vdupq_n_s32(0), w1_0, a1_0), w1_1, a1_1);
                    p1_c0 = vmlaq_s32(p1_c0, g10, s1);
                    p1_c1 = vmlaq_s32(p1_c1, g11, s1);
                }
            }
        }

        let da0 = load_f64x2(&[ap.d[cp0 * 2], ap.d[cp0 * 2 + 1]]);
        let da1 = load_f64x2(&[ap.d[cp1 * 2], ap.d[cp1 * 2 + 1]]);
        let dw0 = vdupq_n_f64(wb.d_w[r0]);
        let dw1 = vdupq_n_f64(wb.d_w[r1]);
        let dw2 = vdupq_n_f64(wb.d_w[r2]);
        let dw3 = vdupq_n_f64(wb.d_w[r3]);

        let (v00, v10) = s32x4_to_f64x2_pair(p0_c0);
        let (v01, v11) = s32x4_to_f64x2_pair(p0_c1);
        let (v20, v30) = s32x4_to_f64x2_pair(p1_c0);
        let (v21, v31) = s32x4_to_f64x2_pair(p1_c1);

        acc00 = vaddq_f64(acc00, vmulq_f64(vmulq_f64(dw0, da0), v00));
        acc01 = vaddq_f64(acc01, vmulq_f64(vmulq_f64(dw0, da1), v01));
        acc10 = vaddq_f64(acc10, vmulq_f64(vmulq_f64(dw1, da0), v10));
        acc11 = vaddq_f64(acc11, vmulq_f64(vmulq_f64(dw1, da1), v11));
        acc20 = vaddq_f64(acc20, vmulq_f64(vmulq_f64(dw2, da0), v20));
        acc21 = vaddq_f64(acc21, vmulq_f64(vmulq_f64(dw2, da1), v21));
        acc30 = vaddq_f64(acc30, vmulq_f64(vmulq_f64(dw3, da0), v30));
        acc31 = vaddq_f64(acc31, vmulq_f64(vmulq_f64(dw3, da1), v31));
    }

    store_f64x2(acc00, &mut p_acc[r0][cp0]);
    store_f64x2(acc01, &mut p_acc[r0][cp1]);
    store_f64x2(acc10, &mut p_acc[r1][cp0]);
    store_f64x2(acc11, &mut p_acc[r1][cp1]);
    store_f64x2(acc20, &mut p_acc[r2][cp0]);
    store_f64x2(acc21, &mut p_acc[r2][cp1]);
    store_f64x2(acc30, &mut p_acc[r3][cp0]);
    store_f64x2(acc31, &mut p_acc[r3][cp1]);
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn unpack_q6_k_tile<const FINITE_SCALES: bool>(
    r_chunks: [&[[u8; 210]]; 8],
    k_base: usize,
    blocks: usize,
    w_tile: &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>],
) {
    for (k_local, wb_slot) in w_tile.iter_mut().enumerate() {
        let slots_ptr = wb_slot.as_mut_ptr().cast::<UnpackedQ6KWeightBlockSlots>();
        // SAFETY: `UnpackedQ6KWeightBlockSlots` has identical size, alignment, and field layout to
        // `UnpackedQ6KWeightBlock`, and every field is `MaybeUninit`, so uninitialized backing bytes are valid.
        let wb = unsafe { &mut *slots_ptr };
        let idx = k_base + k_local;
        if idx + 2 < blocks {
            for r in &r_chunks {
                prefetch_q6_k_block(r[idx + 2].as_ptr());
            }
        }
        let blks: [&[u8; 210]; 8] = std::array::from_fn(|r| &r_chunks[r][idx]);
        let (ws_lo, ws_hi) = if FINITE_SCALES {
            let lo_u64 = u64::from(u16::from_le_bytes([blks[0][208], blks[0][209]]))
                | (u64::from(u16::from_le_bytes([blks[1][208], blks[1][209]])) << 16)
                | (u64::from(u16::from_le_bytes([blks[2][208], blks[2][209]])) << 32)
                | (u64::from(u16::from_le_bytes([blks[3][208], blks[3][209]])) << 48);
            let hi_u64 = u64::from(u16::from_le_bytes([blks[4][208], blks[4][209]]))
                | (u64::from(u16::from_le_bytes([blks[5][208], blks[5][209]])) << 16)
                | (u64::from(u16::from_le_bytes([blks[6][208], blks[6][209]])) << 32)
                | (u64::from(u16::from_le_bytes([blks[7][208], blks[7][209]])) << 48);
            let d_half =
                vreinterpretq_f16_u16(vcombine_u16(vcreate_u16(lo_u64), vcreate_u16(hi_u64)));
            (
                vcvt_f32_f16(vget_low_f16(d_half)),
                vcvt_high_f32_f16(d_half),
            )
        } else {
            let d_bits: [u16; 8] = blks.map(|b| u16::from_le_bytes([b[208], b[209]]));
            widen_f16x8_neon(&d_bits)
        };
        let d_pairs = wb.d_w.as_chunks_mut::<2>().0;
        store_f64x2_uninit(vcvt_f64_f32(vget_low_f32(ws_lo)), &mut d_pairs[0]);
        store_f64x2_uninit(vcvt_high_f64_f32(ws_lo), &mut d_pairs[1]);
        store_f64x2_uninit(vcvt_f64_f32(vget_low_f32(ws_hi)), &mut d_pairs[2]);
        store_f64x2_uninit(vcvt_high_f64_f32(ws_hi), &mut d_pairs[3]);
        for pair in 0..4 {
            for half_idx in 0..2 {
                for sub in 0..2 {
                    let hs = half_idx * 2 + sub;
                    let (w_even, s_even) = unpack_q6_k_4quarters_16(blks[pair * 2], half_idx, sub);
                    let (w_odd, s_odd) =
                        unpack_q6_k_4quarters_16(blks[pair * 2 + 1], half_idx, sub);
                    for q in 0..4 {
                        store_s8x16_uninit(
                            vcombine_s8(vget_low_s8(w_even[q]), vget_low_s8(w_odd[q])),
                            &mut wb.qs[pair][hs][q][0],
                        );
                        store_s8x16_uninit(
                            vcombine_s8(vget_high_s8(w_even[q]), vget_high_s8(w_odd[q])),
                            &mut wb.qs[pair][hs][q][1],
                        );
                        wb.scales[pair][hs][q] = [s_even[q], s_even[q], s_odd[q], s_odd[q]]
                            .map(core::mem::MaybeUninit::new);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn unpack_repacked_q6_k_8_tile(
    strip_blocks: &[[u8; 1680]],
    k_base: usize,
    blocks: usize,
    w_tile: &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>],
) {
    let mask_0f = vdupq_n_u8(0x0f);
    let mask_30 = vdupq_n_u8(0x30);
    let bias_32 = vdupq_n_s8(32);
    for (k_local, wb_slot) in w_tile.iter_mut().enumerate() {
        let slots_ptr = wb_slot.as_mut_ptr().cast::<UnpackedQ6KWeightBlockSlots>();
        // SAFETY: `UnpackedQ6KWeightBlockSlots` has identical size, alignment, and field layout to
        // `UnpackedQ6KWeightBlock`, and every field is `MaybeUninit`, so uninitialized backing bytes are valid.
        let wb = unsafe { &mut *slots_ptr };
        let idx = k_base + k_local;
        if idx + 1 < blocks {
            prefetch_repacked_q6_k_8_block(&strip_blocks[idx + 1]);
        }
        let block = &strip_blocks[idx];
        let d_half = vreinterpretq_f16_u16(load_u16x8(&block[0..16].as_chunks::<16>().0[0]));
        let ws_lo = vcvt_f32_f16(vget_low_f16(d_half));
        let ws_hi = vcvt_high_f32_f16(d_half);
        let d_pairs = wb.d_w.as_chunks_mut::<2>().0;
        store_f64x2_uninit(vcvt_f64_f32(vget_low_f32(ws_lo)), &mut d_pairs[0]);
        store_f64x2_uninit(vcvt_high_f64_f32(ws_lo), &mut d_pairs[1]);
        store_f64x2_uninit(vcvt_f64_f32(vget_low_f32(ws_hi)), &mut d_pairs[2]);
        store_f64x2_uninit(vcvt_high_f64_f32(ws_hi), &mut d_pairs[3]);

        for half_idx in 0..2 {
            for sub in 0..2 {
                let hs = half_idx * 2 + sub;
                let sc_base = 16 + hs * 32;
                let tuple_base = 144 + hs * 8 * 48;
                let mut s_vecs = [[vdupq_n_s32(0); 4]; 4];
                for q in 0..4 {
                    let sc_s16 = vmovl_s8(load_s8x8(
                        &block[sc_base + q * 8..sc_base + (q + 1) * 8]
                            .as_chunks::<8>()
                            .0[0],
                    ));
                    let sc_lo = vmovl_s16(vget_low_s16(sc_s16));
                    let sc_hi = vmovl_high_s16(sc_s16);
                    s_vecs[q] = [
                        vzip1q_s32(sc_lo, sc_lo),
                        vzip2q_s32(sc_lo, sc_lo),
                        vzip1q_s32(sc_hi, sc_hi),
                        vzip2q_s32(sc_hi, sc_hi),
                    ];
                }
                for pair in 0..4 {
                    let t_even = &block
                        [tuple_base + (pair * 2) * 48..tuple_base + (pair * 2 + 1) * 48]
                        .as_chunks::<48>()
                        .0[0];
                    let t_odd = &block
                        [tuple_base + (pair * 2 + 1) * 48..tuple_base + (pair * 2 + 2) * 48]
                        .as_chunks::<48>()
                        .0[0];
                    let w_even = unpack_repacked_q6_k_tuple(t_even, mask_0f, mask_30, bias_32);
                    let w_odd = unpack_repacked_q6_k_tuple(t_odd, mask_0f, mask_30, bias_32);
                    for q in 0..4 {
                        store_s8x16_uninit(
                            vcombine_s8(vget_low_s8(w_even[q]), vget_low_s8(w_odd[q])),
                            &mut wb.qs[pair][hs][q][0],
                        );
                        store_s8x16_uninit(
                            vcombine_s8(vget_high_s8(w_even[q]), vget_high_s8(w_odd[q])),
                            &mut wb.qs[pair][hs][q][1],
                        );
                        store_s32x4_uninit(s_vecs[q][pair], &mut wb.scales[pair][hs][q]);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,i8mm")]
#[expect(
    clippy::too_many_arguments,
    reason = "Shares the tiled Q6_K I8MM pass across raw/repacked and single-strip/multi-strip callers."
)]
fn gemm_q6_k_8x_panels_i8mm_pass(
    w_tile: &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>],
    acc_buf: &mut [core::mem::MaybeUninit<[[[f64; 2]; 4]; 8]>],
    panels: &[Q8_KActPanel8],
    p_base: usize,
    total_tokens: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
    unpack_tile: &mut (
             impl FnMut(usize, &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>]) + ?Sized
         ),
) -> bool {
    for slot in acc_buf.iter_mut() {
        slot.write([[[0.0_f64; 2]; 4]; 8]);
    }
    let acc_init = assume_init_slice_mut(acc_buf);
    let k_tile = w_tile.len();
    for k_base in (0..blocks).step_by(k_tile) {
        let k_len = (blocks - k_base).min(k_tile);
        unpack_tile(k_base, &mut w_tile[..k_len]);
        let w_init = assume_init_slice(&w_tile[..k_len]);

        for (p_local, p_acc) in acc_init.iter_mut().enumerate() {
            let p_idx = p_base + p_local;
            let p_panels = &panels[p_idx * blocks + k_base..p_idx * blocks + k_base + k_len];
            q6_k_panel_tile::<0, 0>(w_init, p_panels, p_acc);
            q6_k_panel_tile::<0, 1>(w_init, p_panels, p_acc);
            q6_k_panel_tile::<1, 0>(w_init, p_panels, p_acc);
            q6_k_panel_tile::<1, 1>(w_init, p_panels, p_acc);
        }
    }

    epilogue_f64x2_panels(acc_init, p_base, total_tokens, target)
}

#[cfg(target_arch = "aarch64")]
const Q6_K_K_TILE_SMALL: usize = 1;
#[cfg(target_arch = "aarch64")]
const Q6_K_T_PANEL_SMALL: usize = 8;
#[cfg(target_arch = "aarch64")]
const Q6_K_K_TILE: usize = 2;
#[cfg(target_arch = "aarch64")]
const Q6_K_T_PANEL: usize = 8;

#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q6_k_8x_panels_i8mm_inner_tiled<const K_TILE: usize, const T_PANEL: usize>(
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
    mut unpack_tile: impl FnMut(usize, &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>]),
) -> bool {
    let mut w_tile = [const { core::mem::MaybeUninit::<UnpackedQ6KWeightBlock>::uninit() }; K_TILE];
    let mut acc_buf = [const { core::mem::MaybeUninit::<[[[f64; 2]; 4]; 8]>::uninit() }; T_PANEL];
    let mut all_finite = true;
    let total_tokens = panel_count * 8;

    for p_base in (0..panel_count).step_by(T_PANEL) {
        let p_len = (panel_count - p_base).min(T_PANEL);
        if !gemm_q6_k_8x_panels_i8mm_pass(
            &mut w_tile,
            &mut acc_buf[..p_len],
            panels,
            p_base,
            total_tokens,
            blocks,
            target,
            &mut unpack_tile,
        ) {
            all_finite = false;
        }
    }
    all_finite
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q6_k_8x_panels_i8mm_inner(
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
    unpack_tile: impl FnMut(usize, &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>]),
) -> bool {
    if panel_count <= Q6_K_T_PANEL_SMALL {
        gemm_q6_k_8x_panels_i8mm_inner_tiled::<Q6_K_K_TILE_SMALL, Q6_K_T_PANEL_SMALL>(
            panels,
            panel_count,
            blocks,
            target,
            unpack_tile,
        )
    } else {
        gemm_q6_k_8x_panels_i8mm_inner_tiled::<Q6_K_K_TILE, Q6_K_T_PANEL>(
            panels,
            panel_count,
            blocks,
            target,
            unpack_tile,
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[target_feature(enable = "neon,i8mm")]
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-strip Q6_K I8MM kernel binds strip count, panels, band target, bias, and unpacker."
)]
fn gemm_q6_k_8x_panels_strips_i8mm_tiled<const K_TILE: usize, const T_PANEL: usize>(
    strip_count: usize,
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
    mut unpack_strip_tile: impl FnMut(
        usize,
        usize,
        &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>],
    ),
) -> bool {
    let mut w_tile = [const { core::mem::MaybeUninit::<UnpackedQ6KWeightBlock>::uninit() }; K_TILE];
    let mut acc_buf = [const { core::mem::MaybeUninit::<[[[f64; 2]; 4]; 8]>::uninit() }; T_PANEL];
    let mut all_finite = true;
    let total_tokens = panel_count * 8;

    for p_base in (0..panel_count).step_by(T_PANEL) {
        let p_len = (panel_count - p_base).min(T_PANEL);
        for strip_idx in 0..strip_count {
            let mut target = ScatterTarget::Band {
                band,
                local_col: local_col + strip_idx * 8,
                bias: strip_bias_at(bias, strip_idx),
            };
            let mut unpack_tile =
                |k_base: usize, dst: &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>]| {
                    unpack_strip_tile(strip_idx, k_base, dst);
                };
            if !gemm_q6_k_8x_panels_i8mm_pass(
                &mut w_tile,
                &mut acc_buf[..p_len],
                panels,
                p_base,
                total_tokens,
                blocks,
                &mut target,
                &mut unpack_tile,
            ) {
                all_finite = false;
            }
        }
    }
    all_finite
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_q6_k_8x_panels_i8mm<const FINITE_SCALES: bool>(
    rows: [&[u8]; 8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    let r_chunks: [&[[u8; 210]]; 8] = rows.map(|r| r.as_chunks::<210>().0);
    gemm_q6_k_8x_panels_i8mm_inner(panels, panel_count, blocks, target, |k_base, w_tile| {
        unpack_q6_k_tile::<FINITE_SCALES>(r_chunks, k_base, blocks, w_tile);
    })
}

fn gemm_q6_k_8x_panels_dispatch<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    if panel_count == 0 {
        return true;
    }
    let Some(tokens) = panel_count.checked_mul(8) else {
        return false;
    };
    let Some(expected_panels) = panel_count.checked_mul(blocks) else {
        return false;
    };
    if !target.validate(tokens)
        || panels.len() != expected_panels
        || !valid_q6_k_rows(&rows, blocks)
    {
        return false;
    }
    if blocks == 0 {
        return target.fill_zero(tokens);
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
        // and all slice lengths, strides, and target bounds were validated above.
        return unsafe {
            gemm_q6_k_8x_panels_i8mm::<FINITE_SCALES>(rows, panels, panel_count, blocks, target)
        };
    }

    let mut unpacked = vec![Q8_KActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_k_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
            dot_q6_k_8rows(caps, rows, &unpacked[t * blocks..(t + 1) * blocks])
        });
        if !target.write_fallback_panel(p * 8, &cols) {
            all_finite = false;
        }
    }
    all_finite
}

/// Computes an 8-row by `(panel_count * 8)`-token `Q6_K` GEMM over pre-packed `Q8_KActPanel8`s
/// with K-blocked L1D weight tiles (`I8MM` `SMMLA`, or exact `SDOT`/portable fallback).
pub fn gemm_q6_k_8x_panels(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    out_rows: &mut [f32],
    row_stride: usize,
) {
    let mut target = ScatterTarget::Rows {
        out_rows,
        row_stride,
    };
    let _ =
        gemm_q6_k_8x_panels_dispatch::<false>(caps, rows, panels, panel_count, blocks, &mut target);
}

/// Computes an 8-row by `(panel_count * 8)`-token finite-scale `Q6_K` GEMM over pre-packed
/// `Q8_KActPanel8`s (`0-ULP` vs `dot_q6_k_row`).
pub fn gemm_q6_k_8x_panels_finite_scales(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    out_rows: &mut [f32],
    row_stride: usize,
) {
    let mut target = ScatterTarget::Rows {
        out_rows,
        row_stride,
    };
    let _ =
        gemm_q6_k_8x_panels_dispatch::<true>(caps, rows, panels, panel_count, blocks, &mut target);
}

/// Computes an 8-row by `(panel_count * 8)`-token `Q6_K` panel GEMM, scattering directly
/// into `[token * out_stride .. token * out_stride + 8]` with optional bias addition.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_q6_k_8x_panels_scatter_biased<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    out_tokens: &mut [f32],
    out_stride: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Scatter {
        out_tokens,
        out_stride,
        bias,
    };
    gemm_q6_k_8x_panels_dispatch::<FINITE_SCALES>(
        caps,
        rows,
        panels,
        panel_count,
        blocks,
        &mut target,
    )
}

/// Computes an 8-row by `(panel_count * 8)`-token `Q6_K` panel GEMM into a disjoint
/// `RowMajorBand` slice at `local_col` with optional bias addition.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_q6_k_8x_panels_into_band<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    rows: [&[u8]; 8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Band {
        band,
        local_col,
        bias,
    };
    gemm_q6_k_8x_panels_dispatch::<FINITE_SCALES>(
        caps,
        rows,
        panels,
        panel_count,
        blocks,
        &mut target,
    )
}

/// Computes `strip_count` contiguous 8-row `Q6_K` strips (`strip_count * 8` rows starting at
/// `start_row`) by `(panel_count * 8)`-token GEMMs into a disjoint `RowMajorBand` slice at
/// `local_col`, tiling `T_PANEL` across strips so activation panels stay L1D/L2-hot.
///
/// Returns `true` when every written output element is finite.
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-strip band GEMM binds raw weights, row range, pre-packed panels, band target, and bias."
)]
pub fn gemm_q6_k_8x_panels_strips_into_band<const FINITE_SCALES: bool>(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_row: usize,
    strip_count: usize,
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
) -> bool {
    if strip_count == 0 || panel_count == 0 {
        return true;
    }
    let Some((tokens, total_rows)) = validate_strips_band(
        strip_count,
        panel_count,
        blocks,
        panels.len(),
        band,
        local_col,
        bias,
    ) else {
        return false;
    };
    let Some(end_row) = start_row.checked_add(total_rows) else {
        return false;
    };
    let Some(row_bytes) = blocks.checked_mul(Q6_K_BLOCK_BYTES) else {
        return false;
    };
    let Some(required_bytes) = end_row.checked_mul(row_bytes) else {
        return false;
    };
    if data.len() < required_bytes {
        return false;
    }
    if blocks == 0 {
        return fill_zero_strips_into_band(strip_count, tokens, band, local_col, bias);
    }

    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        let unpack_strip =
            |strip_idx: usize,
             k_base: usize,
             dst: &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>]| {
                let base_row = start_row + strip_idx * 8;
                let r_chunks: [&[[u8; 210]]; 8] = std::array::from_fn(|r| {
                    let off = (base_row + r) * row_bytes;
                    data[off..off + row_bytes].as_chunks::<210>().0
                });
                // SAFETY: `caps.i8mm` verified CPU support for `neon`.
                unsafe { unpack_q6_k_tile::<FINITE_SCALES>(r_chunks, k_base, blocks, dst) };
            };
        return if panel_count <= Q6_K_T_PANEL_SMALL {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q6_k_8x_panels_strips_i8mm_tiled::<Q6_K_K_TILE_SMALL, Q6_K_T_PANEL_SMALL>(
                    strip_count,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                    unpack_strip,
                )
            }
        } else {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q6_k_8x_panels_strips_i8mm_tiled::<Q6_K_K_TILE, Q6_K_T_PANEL>(
                    strip_count,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                    unpack_strip,
                )
            }
        };
    }

    let mut unpacked = vec![Q8_KActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_k_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        for strip_idx in 0..strip_count {
            let base_row = start_row + strip_idx * 8;
            let rows: [&[u8]; 8] = std::array::from_fn(|r| {
                let off = (base_row + r) * row_bytes;
                &data[off..off + row_bytes]
            });
            let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
                dot_q6_k_8rows(caps, rows, &unpacked[t * blocks..(t + 1) * blocks])
            });
            let mut target = ScatterTarget::Band {
                band,
                local_col: local_col + strip_idx * 8,
                bias: strip_bias_at(bias, strip_idx),
            };
            if !target.write_fallback_panel(p * 8, &cols) {
                all_finite = false;
            }
        }
    }
    all_finite
}

/// Repacks an 8-row-aligned `Q6_K` weight matrix (`out_dim % 8 == 0`, `in_dim % 256 == 0`)
/// into contiguous 8-row strip blocks (`REPACKED_Q6_K_8_BLOCK_BYTES = 1680` bytes each).
///
/// Returns `None` if dimensions are unaligned, `src.len()` mismatches, or any `binary16`
/// superblock `d` scale is non-finite.
///
/// Layout per 1680-byte tile:
/// - `[0..16]`: contiguous `d[8]` little-endian `binary16` superblock scales
/// - `[16..144]`: transposed `i8` sub-block scales `[half(2)][sub(2)][q(4)][row(8)]`
/// - `[144..1680]`: contiguous `[half(2)][sub(2)][row(8)]` 48-byte `(ql0[16], ql1[16], qh[16])` tuples
#[must_use]
pub fn repack_q6_k_8rows(src: &[u8], in_dim: usize, out_dim: usize) -> Option<Vec<u8>> {
    if in_dim == 0 || out_dim == 0 || !in_dim.is_multiple_of(QK_K) || !out_dim.is_multiple_of(8) {
        return None;
    }
    let blocks_per_row = in_dim / QK_K;
    let src_row_bytes = blocks_per_row.checked_mul(Q6_K_BLOCK_BYTES)?;
    if src.len() != out_dim.checked_mul(src_row_bytes)? {
        return None;
    }
    let strips = out_dim / 8;
    let strip_bytes = blocks_per_row.checked_mul(REPACKED_Q6_K_8_BLOCK_BYTES)?;
    let out_bytes = strips.checked_mul(strip_bytes)?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_bytes).ok()?;
    out.resize(out_bytes, 0);
    let (out_blocks, _) = out.as_chunks_mut::<REPACKED_Q6_K_8_BLOCK_BYTES>();

    for strip in 0..strips {
        let base_row = strip * 8;
        for blk in 0..blocks_per_row {
            let dst = &mut out_blocks[strip * blocks_per_row + blk];
            for r in 0..8 {
                let src_off = (base_row + r) * src_row_bytes + blk * Q6_K_BLOCK_BYTES;
                let sb = &src[src_off..src_off + Q6_K_BLOCK_BYTES];
                let d_bits = u16::from_le_bytes([sb[208], sb[209]]);
                if (d_bits & 0x7c00) == 0x7c00 {
                    return None;
                }
                dst[r * 2] = sb[208];
                dst[r * 2 + 1] = sb[209];
                for half_idx in 0..2 {
                    for sub in 0..2 {
                        let hs = half_idx * 2 + sub;
                        let sc_dst_base = 16 + hs * 32;
                        for q in 0..4 {
                            dst[sc_dst_base + q * 8 + r] = sb[192 + half_idx * 8 + q * 2 + sub];
                        }
                        let tuple_off = 144 + (hs * 8 + r) * 48;
                        let ql0_src = half_idx * 64 + sub * 16;
                        let ql1_src = ql0_src + 32;
                        let qh_src = 128 + half_idx * 32 + sub * 16;
                        dst[tuple_off..tuple_off + 16].copy_from_slice(&sb[ql0_src..ql0_src + 16]);
                        dst[tuple_off + 16..tuple_off + 32]
                            .copy_from_slice(&sb[ql1_src..ql1_src + 16]);
                        dst[tuple_off + 32..tuple_off + 48]
                            .copy_from_slice(&sb[qh_src..qh_src + 16]);
                    }
                }
            }
        }
    }
    Some(out)
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn prefetch_repacked_q6_k_8_block(block: &[u8; 1680]) {
    let ptr = block.as_ptr();
    let mut off = 0_usize;
    while off < 1680 {
        prefetch_l1(ptr.wrapping_add(off));
        off += 64;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn unpack_repacked_q6_k_tuple(
    tuple: &[u8; 48],
    mask_0f: uint8x16_t,
    mask_30: uint8x16_t,
    bias_32: int8x16_t,
) -> [int8x16_t; 4] {
    let ql0 = load_u8x16(&tuple[0..16].as_chunks::<16>().0[0]);
    let ql1 = load_u8x16(&tuple[16..32].as_chunks::<16>().0[0]);
    let qh = load_u8x16(&tuple[32..48].as_chunks::<16>().0[0]);

    let lo0 = vandq_u8(ql0, mask_0f);
    let lo1 = vandq_u8(ql1, mask_0f);
    let lo2 = vshrq_n_u8(ql0, 4);
    let lo3 = vshrq_n_u8(ql1, 4);

    let hi0 = vandq_u8(vshlq_n_u8(qh, 4), mask_30);
    let hi1 = vandq_u8(vshlq_n_u8(qh, 2), mask_30);
    let hi2 = vandq_u8(qh, mask_30);
    let hi3 = vandq_u8(vshrq_n_u8(qh, 2), mask_30);

    [
        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo0, hi0)), bias_32),
        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo1, hi1)), bias_32),
        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo2, hi2)), bias_32),
        vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo3, hi3)), bias_32),
    ]
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon,dotprod")]
#[expect(
    clippy::too_many_arguments,
    reason = "Accumulates one (half, sub) quarter-group across 8 repacked Q6_K rows using shared activations."
)]
fn q6_k_repacked8_hs_sumi_dotprod(
    block: &[u8; 1680],
    hs: usize,
    a0: int8x16_t,
    a1: int8x16_t,
    a2: int8x16_t,
    a3: int8x16_t,
    mask_0f: uint8x16_t,
    mask_30: uint8x16_t,
    bias_32: int8x16_t,
    zero: int32x4_t,
    sumi_03: &mut int32x4_t,
    sumi_47: &mut int32x4_t,
) {
    let sc_base = 16 + hs * 32;
    let tuple_base = 144 + hs * 8 * 48;

    let mut d0 = [zero; 4];
    let mut d1 = [zero; 4];
    let mut d2 = [zero; 4];
    let mut d3 = [zero; 4];
    for r in 0..4 {
        let tuple = &block[tuple_base + r * 48..tuple_base + (r + 1) * 48]
            .as_chunks::<48>()
            .0[0];
        let w = unpack_repacked_q6_k_tuple(tuple, mask_0f, mask_30, bias_32);
        d0[r] = vdotq_s32(zero, w[0], a0);
        d1[r] = vdotq_s32(zero, w[1], a1);
        d2[r] = vdotq_s32(zero, w[2], a2);
        d3[r] = vdotq_s32(zero, w[3], a3);
    }
    let dots_03 = [
        vpaddq_s32(vpaddq_s32(d0[0], d0[1]), vpaddq_s32(d0[2], d0[3])),
        vpaddq_s32(vpaddq_s32(d1[0], d1[1]), vpaddq_s32(d1[2], d1[3])),
        vpaddq_s32(vpaddq_s32(d2[0], d2[1]), vpaddq_s32(d2[2], d2[3])),
        vpaddq_s32(vpaddq_s32(d3[0], d3[1]), vpaddq_s32(d3[2], d3[3])),
    ];

    for r in 0..4 {
        let tuple = &block[tuple_base + (r + 4) * 48..tuple_base + (r + 5) * 48]
            .as_chunks::<48>()
            .0[0];
        let w = unpack_repacked_q6_k_tuple(tuple, mask_0f, mask_30, bias_32);
        d0[r] = vdotq_s32(zero, w[0], a0);
        d1[r] = vdotq_s32(zero, w[1], a1);
        d2[r] = vdotq_s32(zero, w[2], a2);
        d3[r] = vdotq_s32(zero, w[3], a3);
    }
    let dots_47 = [
        vpaddq_s32(vpaddq_s32(d0[0], d0[1]), vpaddq_s32(d0[2], d0[3])),
        vpaddq_s32(vpaddq_s32(d1[0], d1[1]), vpaddq_s32(d1[2], d1[3])),
        vpaddq_s32(vpaddq_s32(d2[0], d2[1]), vpaddq_s32(d2[2], d2[3])),
        vpaddq_s32(vpaddq_s32(d3[0], d3[1]), vpaddq_s32(d3[2], d3[3])),
    ];

    for q in 0..4 {
        let sc_s16 = vmovl_s8(load_s8x8(
            &block[sc_base + q * 8..sc_base + (q + 1) * 8]
                .as_chunks::<8>()
                .0[0],
        ));
        let sc_03 = vmovl_s16(vget_low_s16(sc_s16));
        let sc_47 = vmovl_high_s16(sc_s16);
        *sumi_03 = vmlaq_s32(*sumi_03, dots_03[q], sc_03);
        *sumi_47 = vmlaq_s32(*sumi_47, dots_47[q], sc_47);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
#[expect(
    clippy::too_many_arguments,
    reason = "Accumulates one 8-row repacked Q6_K block into four float64x2_t vectors."
)]
fn accumulate_repacked_q6_k_8rows_f64(
    block: &[u8; 1680],
    sumi_03: int32x4_t,
    sumi_47: int32x4_t,
    d_act_v: float64x2_t,
    acc01: &mut float64x2_t,
    acc23: &mut float64x2_t,
    acc45: &mut float64x2_t,
    acc67: &mut float64x2_t,
) {
    let d_half = vreinterpretq_f16_u16(load_u16x8(&block[0..16].as_chunks::<16>().0[0]));
    let w_lo = vcvt_f32_f16(vget_low_f16(d_half));
    let w_hi = vcvt_high_f32_f16(d_half);
    let (sum_01, sum_23) = s32x4_to_f64x2_pair(sumi_03);
    let (sum_45, sum_67) = s32x4_to_f64x2_pair(sumi_47);
    let dw_01 = vcvt_f64_f32(vget_low_f32(w_lo));
    let dw_23 = vcvt_high_f64_f32(w_lo);
    let dw_45 = vcvt_f64_f32(vget_low_f32(w_hi));
    let dw_67 = vcvt_high_f64_f32(w_hi);
    *acc01 = vaddq_f64(*acc01, vmulq_f64(vmulq_f64(dw_01, d_act_v), sum_01));
    *acc23 = vaddq_f64(*acc23, vmulq_f64(vmulq_f64(dw_23, d_act_v), sum_23));
    *acc45 = vaddq_f64(*acc45, vmulq_f64(vmulq_f64(dw_45, d_act_v), sum_45));
    *acc67 = vaddq_f64(*acc67, vmulq_f64(vmulq_f64(dw_67, d_act_v), sum_67));
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_repacked_q6_k_8_finite_scales_strips_dotprod(
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    let total_blocks = act.len();
    let strip_bytes = total_blocks * REPACKED_Q6_K_8_BLOCK_BYTES;
    let mask_0f = vdupq_n_u8(0x0f);
    let mask_30 = vdupq_n_u8(0x30);
    let bias_32 = vdupq_n_s8(32);
    let zero = vdupq_n_s32(0);

    for strip_idx in 0..strip_count {
        let strip_off = (start_strip + strip_idx) * strip_bytes;
        let blocks = data[strip_off..strip_off + strip_bytes]
            .as_chunks::<1680>()
            .0;
        let next_blocks = (strip_idx + 1 < strip_count).then(|| {
            data[strip_off + strip_bytes..strip_off + 2 * strip_bytes]
                .as_chunks::<1680>()
                .0
        });

        let mut acc01 = vdupq_n_f64(0.0_f64);
        let mut acc23 = vdupq_n_f64(0.0_f64);
        let mut acc45 = vdupq_n_f64(0.0_f64);
        let mut acc67 = vdupq_n_f64(0.0_f64);

        for (blk_idx, (block, ab)) in blocks.iter().zip(act.iter()).enumerate() {
            if blk_idx + 1 < total_blocks {
                prefetch_repacked_q6_k_8_block(&blocks[blk_idx + 1]);
            } else if let Some(next) = next_blocks {
                prefetch_repacked_q6_k_8_block(&next[0]);
            }

            let a_groups = ab.qs.as_chunks::<16>().0;
            let mut sumi_03 = zero;
            let mut sumi_47 = zero;
            for half_idx in 0..2 {
                let h_base = half_idx * 8;
                for sub in 0..2 {
                    let hs = half_idx * 2 + sub;
                    let a0 = load_s8x16(&a_groups[h_base + sub]);
                    let a1 = load_s8x16(&a_groups[h_base + 2 + sub]);
                    let a2 = load_s8x16(&a_groups[h_base + 4 + sub]);
                    let a3 = load_s8x16(&a_groups[h_base + 6 + sub]);
                    q6_k_repacked8_hs_sumi_dotprod(
                        block,
                        hs,
                        a0,
                        a1,
                        a2,
                        a3,
                        mask_0f,
                        mask_30,
                        bias_32,
                        zero,
                        &mut sumi_03,
                        &mut sumi_47,
                    );
                }
            }

            let d_act_v = vdupq_n_f64(f64::from(ab.d));
            accumulate_repacked_q6_k_8rows_f64(
                block, sumi_03, sumi_47, d_act_v, &mut acc01, &mut acc23, &mut acc45, &mut acc67,
            );
        }

        store_f64x2_quad_as_f32x8(
            acc01,
            acc23,
            acc45,
            acc67,
            &mut out[strip_idx * 8..(strip_idx + 1) * 8],
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
fn dot_repacked_q6_k_16_finite_scales_strips_dotprod(
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    let total_blocks = act.len();
    let strip_bytes = total_blocks * REPACKED_Q6_K_8_BLOCK_BYTES;
    let pairs = strip_count / 2;
    let has_tail = (strip_count & 1) != 0;
    let mask_0f = vdupq_n_u8(0x0f);
    let mask_30 = vdupq_n_u8(0x30);
    let bias_32 = vdupq_n_s8(32);
    let zero = vdupq_n_s32(0);

    for pair_idx in 0..pairs {
        let s0_off = (start_strip + pair_idx * 2) * strip_bytes;
        let s1_off = s0_off + strip_bytes;
        let strip0 = data[s0_off..s0_off + strip_bytes].as_chunks::<1680>().0;
        let strip1 = data[s1_off..s1_off + strip_bytes].as_chunks::<1680>().0;
        let has_next0 = pair_idx + 1 < pairs || has_tail;
        let has_next1 = pair_idx + 1 < pairs;
        let next0 = has_next0.then(|| {
            data[s1_off + strip_bytes..s1_off + 2 * strip_bytes]
                .as_chunks::<1680>()
                .0
        });
        let next1 = has_next1.then(|| {
            data[s1_off + 2 * strip_bytes..s1_off + 3 * strip_bytes]
                .as_chunks::<1680>()
                .0
        });

        let mut acc01_0 = vdupq_n_f64(0.0_f64);
        let mut acc23_0 = vdupq_n_f64(0.0_f64);
        let mut acc45_0 = vdupq_n_f64(0.0_f64);
        let mut acc67_0 = vdupq_n_f64(0.0_f64);
        let mut acc01_1 = vdupq_n_f64(0.0_f64);
        let mut acc23_1 = vdupq_n_f64(0.0_f64);
        let mut acc45_1 = vdupq_n_f64(0.0_f64);
        let mut acc67_1 = vdupq_n_f64(0.0_f64);

        for (blk_idx, ab) in act.iter().enumerate() {
            if blk_idx + 1 < total_blocks {
                prefetch_repacked_q6_k_8_block(&strip0[blk_idx + 1]);
                prefetch_repacked_q6_k_8_block(&strip1[blk_idx + 1]);
            } else if let Some(n0) = next0 {
                prefetch_repacked_q6_k_8_block(&n0[0]);
                if let Some(n1) = next1 {
                    prefetch_repacked_q6_k_8_block(&n1[0]);
                }
            }

            let b0 = &strip0[blk_idx];
            let b1 = &strip1[blk_idx];
            let a_groups = ab.qs.as_chunks::<16>().0;
            let mut sumi0_03 = zero;
            let mut sumi0_47 = zero;
            let mut sumi1_03 = zero;
            let mut sumi1_47 = zero;

            for half_idx in 0..2 {
                let h_base = half_idx * 8;
                for sub in 0..2 {
                    let hs = half_idx * 2 + sub;
                    let a0 = load_s8x16(&a_groups[h_base + sub]);
                    let a1 = load_s8x16(&a_groups[h_base + 2 + sub]);
                    let a2 = load_s8x16(&a_groups[h_base + 4 + sub]);
                    let a3 = load_s8x16(&a_groups[h_base + 6 + sub]);
                    q6_k_repacked8_hs_sumi_dotprod(
                        b0,
                        hs,
                        a0,
                        a1,
                        a2,
                        a3,
                        mask_0f,
                        mask_30,
                        bias_32,
                        zero,
                        &mut sumi0_03,
                        &mut sumi0_47,
                    );
                    q6_k_repacked8_hs_sumi_dotprod(
                        b1,
                        hs,
                        a0,
                        a1,
                        a2,
                        a3,
                        mask_0f,
                        mask_30,
                        bias_32,
                        zero,
                        &mut sumi1_03,
                        &mut sumi1_47,
                    );
                }
            }

            let d_act_v = vdupq_n_f64(f64::from(ab.d));
            accumulate_repacked_q6_k_8rows_f64(
                b0,
                sumi0_03,
                sumi0_47,
                d_act_v,
                &mut acc01_0,
                &mut acc23_0,
                &mut acc45_0,
                &mut acc67_0,
            );
            accumulate_repacked_q6_k_8rows_f64(
                b1,
                sumi1_03,
                sumi1_47,
                d_act_v,
                &mut acc01_1,
                &mut acc23_1,
                &mut acc45_1,
                &mut acc67_1,
            );
        }

        let base_out = pair_idx * 16;
        store_f64x2_quad_as_f32x8(
            acc01_0,
            acc23_0,
            acc45_0,
            acc67_0,
            &mut out[base_out..base_out + 8],
        );
        store_f64x2_quad_as_f32x8(
            acc01_1,
            acc23_1,
            acc45_1,
            acc67_1,
            &mut out[base_out + 8..base_out + 16],
        );
    }

    if has_tail {
        dot_repacked_q6_k_8_finite_scales_strips_dotprod(
            data,
            start_strip + pairs * 2,
            1,
            act,
            &mut out[pairs * 16..pairs * 16 + 8],
        );
    }
}

fn dot_repacked_q6_k_8_portable(strip: &[u8], act: &[Q8_KActBlock]) -> [f32; 8] {
    let mut acc = [0.0_f64; 8];
    for (block, ab) in strip.as_chunks::<1680>().0.iter().zip(act.iter()) {
        let d_bits: [u16; 8] =
            std::array::from_fn(|r| u16::from_le_bytes([block[r * 2], block[r * 2 + 1]]));
        let d_w = bonsai_neon_dot::widen_f16_eight(&d_bits);
        let d_act = f64::from(ab.d);
        let mut sumi = [0_i32; 8];
        for half_idx in 0..2 {
            for sub in 0..2 {
                let hs = half_idx * 2 + sub;
                let sc_base = 16 + hs * 32;
                let tuple_base = 144 + hs * 8 * 48;
                for r in 0..8 {
                    let tuple = &block[tuple_base + r * 48..tuple_base + (r + 1) * 48];
                    let ql0 = &tuple[0..16];
                    let ql1 = &tuple[16..32];
                    let qh = &tuple[32..48];
                    let a0 = &ab.qs[half_idx * 128 + sub * 16..];
                    let a1 = &ab.qs[half_idx * 128 + 32 + sub * 16..];
                    let a2 = &ab.qs[half_idx * 128 + 64 + sub * 16..];
                    let a3 = &ab.qs[half_idx * 128 + 96 + sub * 16..];
                    let mut d0 = 0_i32;
                    let mut d1 = 0_i32;
                    let mut d2 = 0_i32;
                    let mut d3 = 0_i32;
                    for elem in 0..16 {
                        let h = qh[elem];
                        let q0 = i32::from((ql0[elem] & 0x0f) | ((h & 0x03) << 4)) - 32;
                        let q1 = i32::from((ql1[elem] & 0x0f) | (((h >> 2) & 0x03) << 4)) - 32;
                        let q2 = i32::from((ql0[elem] >> 4) | (((h >> 4) & 0x03) << 4)) - 32;
                        let q3 = i32::from((ql1[elem] >> 4) | (((h >> 6) & 0x03) << 4)) - 32;
                        d0 += q0 * i32::from(a0[elem]);
                        d1 += q1 * i32::from(a1[elem]);
                        d2 += q2 * i32::from(a2[elem]);
                        d3 += q3 * i32::from(a3[elem]);
                    }
                    let s0 = i32::from(block[sc_base + r].cast_signed());
                    let s1 = i32::from(block[sc_base + 8 + r].cast_signed());
                    let s2 = i32::from(block[sc_base + 16 + r].cast_signed());
                    let s3 = i32::from(block[sc_base + 24 + r].cast_signed());
                    sumi[r] += d0 * s0 + d1 * s1 + d2 * s2 + d3 * s3;
                }
            }
        }
        for r in 0..8 {
            let dw = f64::from(d_w[r / 4][r % 4]);
            #[expect(
                clippy::suboptimal_flops,
                reason = "Matches non-FMA Q6_K block accumulation order."
            )]
            {
                acc[r] += (dw * d_act) * f64::from(sumi[r]);
            }
        }
    }
    acc.map(f64_to_f32)
}

/// Computes an 8-row repacked finite-scale `Q6_K` strip dot product (`0-ULP` vs `dot_q6_k_row`).
#[must_use]
pub fn dot_repacked_q6_k_8_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    act: &[Q8_KActBlock],
) -> [f32; 8] {
    if strip.len() != act.len().saturating_mul(REPACKED_Q6_K_8_BLOCK_BYTES) || act.is_empty() {
        return [0.0; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        let mut out = [0.0_f32; 8];
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and `strip.len()` was validated above.
        unsafe {
            dot_repacked_q6_k_8_finite_scales_strips_dotprod(strip, 0, 1, act, &mut out);
        }
        return out;
    }
    let _ = caps;
    dot_repacked_q6_k_8_portable(strip, act)
}

/// Computes `strip_count` contiguous 8-row repacked finite-scale `Q6_K` strips starting at
/// `start_strip` with cross-strip prefetching (`0-ULP` vs `dot_q6_k_row`).
pub fn dot_repacked_q6_k_8_finite_scales_strips(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    if strip_count == 0 {
        return;
    }
    let Some(total_rows) = strip_count.checked_mul(8) else {
        return;
    };
    let Some(end_strip) = start_strip.checked_add(strip_count) else {
        return;
    };
    let Some(strip_bytes) = act.len().checked_mul(REPACKED_Q6_K_8_BLOCK_BYTES) else {
        return;
    };
    let Some(required_bytes) = end_strip.checked_mul(strip_bytes) else {
        return;
    };
    if out.len() < total_rows || data.len() < required_bytes {
        return;
    }
    if act.is_empty() {
        out[..total_rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and all strip/byte/output bounds were validated above.
        unsafe {
            dot_repacked_q6_k_8_finite_scales_strips_dotprod(
                data,
                start_strip,
                strip_count,
                act,
                out,
            );
        }
        return;
    }
    let _ = caps;
    for strip_idx in 0..strip_count {
        let strip_off = (start_strip + strip_idx) * strip_bytes;
        let strip = &data[strip_off..strip_off + strip_bytes];
        let vals = dot_repacked_q6_k_8_portable(strip, act);
        out[strip_idx * 8..(strip_idx + 1) * 8].copy_from_slice(&vals);
    }
}

/// Computes `strip_count` contiguous 8-row repacked finite-scale `Q6_K` strips starting at
/// `start_strip` in 16-row `SDOT` pairs (sharing `ab.qs` across 16 rows and falling back to
/// 8-row for an odd trailing strip) (`0-ULP` vs `dot_q6_k_row`).
pub fn dot_repacked_q6_k_16_finite_scales_strips(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    act: &[Q8_KActBlock],
    out: &mut [f32],
) {
    if strip_count == 0 {
        return;
    }
    let Some(total_rows) = strip_count.checked_mul(8) else {
        return;
    };
    let Some(end_strip) = start_strip.checked_add(strip_count) else {
        return;
    };
    let Some(strip_bytes) = act.len().checked_mul(REPACKED_Q6_K_8_BLOCK_BYTES) else {
        return;
    };
    let Some(required_bytes) = end_strip.checked_mul(strip_bytes) else {
        return;
    };
    if out.len() < total_rows || data.len() < required_bytes {
        return;
    }
    if act.is_empty() {
        out[..total_rows].fill(0.0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if caps.dotprod && bonsai_neon_dot::has_dotprod() {
        // SAFETY: `caps.dotprod` and `bonsai_neon_dot::has_dotprod()` verified CPU support for `neon,dotprod`,
        // and all strip/byte/output bounds were validated above.
        unsafe {
            dot_repacked_q6_k_16_finite_scales_strips_dotprod(
                data,
                start_strip,
                strip_count,
                act,
                out,
            );
        }
        return;
    }
    dot_repacked_q6_k_8_finite_scales_strips(caps, data, start_strip, strip_count, act, out);
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_repacked_q6_k_8_8x_i8mm<const TOKENS: usize, const COL_PAIRS: usize>(
    strip: &[u8],
    acts: [&[Q8_KActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    let blocks = strip.as_chunks::<1680>().0;
    let total_blocks = blocks.len();
    let mut acc = [[0.0_f64; TOKENS]; 8];
    let mask_0f = vdupq_n_u8(0x0f);
    let mask_30 = vdupq_n_u8(0x30);
    let bias_32 = vdupq_n_s8(32);

    for (blk_idx, block) in blocks.iter().enumerate() {
        if blk_idx + 1 < total_blocks {
            prefetch_repacked_q6_k_8_block(&blocks[blk_idx + 1]);
        }
        let d_half = vreinterpretq_f16_u16(load_u16x8(&block[0..16].as_chunks::<16>().0[0]));
        let d_lo = vcvt_f32_f16(vget_low_f16(d_half));
        let d_hi = vcvt_high_f32_f16(d_half);
        let mut d_w_f64 = [0.0_f64; 8];
        let d_pairs = d_w_f64.as_chunks_mut::<2>().0;
        store_f64x2(vcvt_f64_f32(vget_low_f32(d_lo)), &mut d_pairs[0]);
        store_f64x2(vcvt_high_f64_f32(d_lo), &mut d_pairs[1]);
        store_f64x2(vcvt_f64_f32(vget_low_f32(d_hi)), &mut d_pairs[2]);
        store_f64x2(vcvt_high_f64_f32(d_hi), &mut d_pairs[3]);

        let a_groups: [&[[i8; 16]]; TOKENS] =
            std::array::from_fn(|t| acts[t][blk_idx].qs.as_chunks::<16>().0);
        let mut packed_a = [[[[vdupq_n_s8(0); 2]; COL_PAIRS]; 4]; 4];
        for half_idx in 0..2 {
            for sub in 0..2 {
                let hs = half_idx * 2 + sub;
                for quarter in 0..4 {
                    let a_sub = half_idx * 8 + quarter * 2 + sub;
                    for cp in 0..COL_PAIRS {
                        let a_even = load_s8x16(&a_groups[cp * 2][a_sub]);
                        let a_odd = load_s8x16(&a_groups[cp * 2 + 1][a_sub]);
                        packed_a[hs][quarter][cp] = [
                            vcombine_s8(vget_low_s8(a_even), vget_low_s8(a_odd)),
                            vcombine_s8(vget_high_s8(a_even), vget_high_s8(a_odd)),
                        ];
                    }
                }
            }
        }

        let mut pair_acc = [[vdupq_n_s32(0); COL_PAIRS]; 4];
        for half_idx in 0..2 {
            for sub in 0..2 {
                let hs = half_idx * 2 + sub;
                let sc_base = 16 + hs * 32;
                let tuple_base = 144 + hs * 8 * 48;
                let mut s_vecs = [[vdupq_n_s32(0); 4]; 4];
                for q in 0..4 {
                    let sc_s16 = vmovl_s8(load_s8x8(
                        &block[sc_base + q * 8..sc_base + (q + 1) * 8]
                            .as_chunks::<8>()
                            .0[0],
                    ));
                    let sc_lo = vmovl_s16(vget_low_s16(sc_s16));
                    let sc_hi = vmovl_high_s16(sc_s16);
                    s_vecs[q] = [
                        vzip1q_s32(sc_lo, sc_lo),
                        vzip2q_s32(sc_lo, sc_lo),
                        vzip1q_s32(sc_hi, sc_hi),
                        vzip2q_s32(sc_hi, sc_hi),
                    ];
                }
                for pair in 0..4 {
                    let t_even = &block
                        [tuple_base + (pair * 2) * 48..tuple_base + (pair * 2 + 1) * 48]
                        .as_chunks::<48>()
                        .0[0];
                    let t_odd = &block
                        [tuple_base + (pair * 2 + 1) * 48..tuple_base + (pair * 2 + 2) * 48]
                        .as_chunks::<48>()
                        .0[0];
                    let w_even = unpack_repacked_q6_k_tuple(t_even, mask_0f, mask_30, bias_32);
                    let w_odd = unpack_repacked_q6_k_tuple(t_odd, mask_0f, mask_30, bias_32);
                    for q in 0..4 {
                        let w_0 = vcombine_s8(vget_low_s8(w_even[q]), vget_low_s8(w_odd[q]));
                        let w_1 = vcombine_s8(vget_high_s8(w_even[q]), vget_high_s8(w_odd[q]));
                        let s_vec = s_vecs[q][pair];
                        for (cp, &[a_0, a_1]) in packed_a[hs][q].iter().enumerate() {
                            let g = smmla_s32(smmla_s32(vdupq_n_s32(0), w_0, a_0), w_1, a_1);
                            pair_acc[pair][cp] = vmlaq_s32(pair_acc[pair][cp], g, s_vec);
                        }
                    }
                }
            }
        }

        let d_act: [f64; TOKENS] = std::array::from_fn(|t| f64::from(acts[t][blk_idx].d));
        for (pair, cp_vecs) in pair_acc.iter().enumerate() {
            let r0 = pair * 2;
            let r1 = pair * 2 + 1;
            let dw0 = d_w_f64[r0];
            let dw1 = d_w_f64[r1];
            for (cp, &vec) in cp_vecs.iter().enumerate() {
                let mut vals = [0_i32; 4];
                store_s32x4(vec, &mut vals);
                let c0 = cp * 2;
                let c1 = cp * 2 + 1;
                let da0 = d_act[c0];
                let da1 = d_act[c1];
                #[expect(
                    clippy::suboptimal_flops,
                    reason = "Matches non-FMA Q6_K block accumulation order."
                )]
                {
                    acc[r0][c0] += (dw0 * da0) * f64::from(vals[0]);
                    acc[r0][c1] += (dw0 * da1) * f64::from(vals[1]);
                    acc[r1][c0] += (dw1 * da0) * f64::from(vals[2]);
                    acc[r1][c1] += (dw1 * da1) * f64::from(vals[3]);
                }
            }
        }
    }
    acc.map(|row| row.map(f64_to_f32))
}

fn valid_repacked_q6_k_strip<const TOKENS: usize>(
    strip: &[u8],
    acts: &[&[Q8_KActBlock]; TOKENS],
) -> bool {
    let blocks = acts[0].len();
    let Some(expected) = blocks.checked_mul(REPACKED_Q6_K_8_BLOCK_BYTES) else {
        return false;
    };
    acts.iter().all(|act| act.len() == blocks) && strip.len() == expected
}

fn gemm_repacked_q6_k_8_8x_dispatch<const TOKENS: usize, const COL_PAIRS: usize>(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; TOKENS],
) -> [[f32; TOKENS]; 8] {
    if !valid_repacked_q6_k_strip(strip, &acts) {
        return [[0.0; TOKENS]; 8];
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`.
        return unsafe { gemm_repacked_q6_k_8_8x_i8mm::<TOKENS, COL_PAIRS>(strip, acts) };
    }
    let cols: [[f32; 8]; TOKENS] =
        std::array::from_fn(|t| dot_repacked_q6_k_8_finite_scales(caps, strip, acts[t]));
    std::array::from_fn(|r| std::array::from_fn(|t| cols[t][r]))
}

/// Computes an 8-row by 8-token finite-scale repacked `Q6_K` strip tile (`I8MM` `SMMLA` or exact fallback).
#[must_use]
pub fn gemm_repacked_q6_k_8_8x8_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; 8],
) -> [[f32; 8]; 8] {
    gemm_repacked_q6_k_8_8x_dispatch::<8, 4>(caps, strip, acts)
}

/// Computes an 8-row by 4-token finite-scale repacked `Q6_K` strip tile (`I8MM` `SMMLA` or exact fallback).
#[must_use]
pub fn gemm_repacked_q6_k_8_8x4_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; 4],
) -> [[f32; 4]; 8] {
    gemm_repacked_q6_k_8_8x_dispatch::<4, 2>(caps, strip, acts)
}

/// Computes an 8-row by 2-token finite-scale repacked `Q6_K` strip tile (`I8MM` `SMMLA` or exact fallback).
#[must_use]
pub fn gemm_repacked_q6_k_8_8x2_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    acts: [&[Q8_KActBlock]; 2],
) -> [[f32; 2]; 8] {
    gemm_repacked_q6_k_8_8x_dispatch::<2, 1>(caps, strip, acts)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,i8mm")]
fn gemm_repacked_q6_k_8_8x_panels_i8mm(
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    let strip_blocks = strip.as_chunks::<1680>().0;
    gemm_q6_k_8x_panels_i8mm_inner(panels, panel_count, blocks, target, |k_base, w_tile| {
        unpack_repacked_q6_k_8_tile(strip_blocks, k_base, blocks, w_tile);
    })
}

fn gemm_repacked_q6_k_8_8x_panels_dispatch(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    target: &mut ScatterTarget<'_, '_>,
) -> bool {
    if panel_count == 0 {
        return true;
    }
    let Some(tokens) = panel_count.checked_mul(8) else {
        return false;
    };
    let Some(expected_panels) = panel_count.checked_mul(blocks) else {
        return false;
    };
    let Some(expected_strip) = blocks.checked_mul(REPACKED_Q6_K_8_BLOCK_BYTES) else {
        return false;
    };
    if !target.validate(tokens) || panels.len() != expected_panels || strip.len() != expected_strip
    {
        return false;
    }
    if blocks == 0 {
        return target.fill_zero(tokens);
    }
    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
        // and all slice lengths, strides, and target bounds were validated above.
        return unsafe {
            gemm_repacked_q6_k_8_8x_panels_i8mm(strip, panels, panel_count, blocks, target)
        };
    }

    let mut unpacked = vec![Q8_KActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_k_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
            dot_repacked_q6_k_8_finite_scales(caps, strip, &unpacked[t * blocks..(t + 1) * blocks])
        });
        if !target.write_fallback_panel(p * 8, &cols) {
            all_finite = false;
        }
    }
    all_finite
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked finite-scale `Q6_K` GEMM
/// over pre-packed `Q8_KActPanel8`s (`0-ULP` vs `dot_q6_k_row`).
pub fn gemm_repacked_q6_k_8_8x_panels_finite_scales(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    out_rows: &mut [f32],
    row_stride: usize,
) {
    let mut target = ScatterTarget::Rows {
        out_rows,
        row_stride,
    };
    let _ = gemm_repacked_q6_k_8_8x_panels_dispatch(
        caps,
        strip,
        panels,
        panel_count,
        blocks,
        &mut target,
    );
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked finite-scale `Q6_K` GEMM,
/// scattering directly into `[token * out_stride .. token * out_stride + 8]` with optional bias.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_repacked_q6_k_8_8x_panels_finite_scales_scatter_biased(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    out_tokens: &mut [f32],
    out_stride: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Scatter {
        out_tokens,
        out_stride,
        bias,
    };
    gemm_repacked_q6_k_8_8x_panels_dispatch(caps, strip, panels, panel_count, blocks, &mut target)
}

/// Computes an 8-row by `(panel_count * 8)`-token repacked finite-scale `Q6_K` GEMM
/// into a disjoint `RowMajorBand` slice at `local_col` with optional bias.
///
/// Returns `true` when every written output element is finite.
pub fn gemm_repacked_q6_k_8_8x_panels_finite_scales_into_band(
    caps: Arm64QuantCaps,
    strip: &[u8],
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<[f32; 8]>,
) -> bool {
    let mut target = ScatterTarget::Band {
        band,
        local_col,
        bias,
    };
    gemm_repacked_q6_k_8_8x_panels_dispatch(caps, strip, panels, panel_count, blocks, &mut target)
}

/// Computes `strip_count` contiguous 8-row repacked finite-scale `Q6_K` strips starting at
/// `start_strip` by `(panel_count * 8)`-token GEMMs into a disjoint `RowMajorBand` slice at
/// `local_col`, tiling `T_PANEL` across strips so activation panels stay L1D/L2-hot.
///
/// Returns `true` when every written output element is finite.
#[expect(
    clippy::too_many_arguments,
    reason = "Multi-strip band GEMM binds repacked strips, range, pre-packed panels, band target, and bias."
)]
pub fn gemm_repacked_q6_k_8_8x_panels_finite_scales_strips_into_band(
    caps: Arm64QuantCaps,
    data: &[u8],
    start_strip: usize,
    strip_count: usize,
    panels: &[Q8_KActPanel8],
    panel_count: usize,
    blocks: usize,
    band: &mut RowMajorBand<'_>,
    local_col: usize,
    bias: Option<&[f32]>,
) -> bool {
    if strip_count == 0 || panel_count == 0 {
        return true;
    }
    let Some((tokens, _total_rows)) = validate_strips_band(
        strip_count,
        panel_count,
        blocks,
        panels.len(),
        band,
        local_col,
        bias,
    ) else {
        return false;
    };
    let Some(end_strip) = start_strip.checked_add(strip_count) else {
        return false;
    };
    let Some(strip_bytes) = blocks.checked_mul(REPACKED_Q6_K_8_BLOCK_BYTES) else {
        return false;
    };
    let Some(required_bytes) = end_strip.checked_mul(strip_bytes) else {
        return false;
    };
    if data.len() < required_bytes {
        return false;
    }
    if blocks == 0 {
        return fill_zero_strips_into_band(strip_count, tokens, band, local_col, bias);
    }

    #[cfg(target_arch = "aarch64")]
    if caps.i8mm && bonsai_neon_dot::has_i8mm() {
        let unpack_strip =
            |strip_idx: usize,
             k_base: usize,
             dst: &mut [core::mem::MaybeUninit<UnpackedQ6KWeightBlock>]| {
                let off = (start_strip + strip_idx) * strip_bytes;
                let strip_blocks = data[off..off + strip_bytes].as_chunks::<1680>().0;
                // SAFETY: `caps.i8mm` verified CPU support for `neon`.
                unsafe { unpack_repacked_q6_k_8_tile(strip_blocks, k_base, blocks, dst) };
            };
        return if panel_count <= Q6_K_T_PANEL_SMALL {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q6_k_8x_panels_strips_i8mm_tiled::<Q6_K_K_TILE_SMALL, Q6_K_T_PANEL_SMALL>(
                    strip_count,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                    unpack_strip,
                )
            }
        } else {
            // SAFETY: `caps.i8mm` and `bonsai_neon_dot::has_i8mm()` verified CPU support for `neon,i8mm`,
            // and all slice lengths, strides, and target bounds were validated above.
            unsafe {
                gemm_q6_k_8x_panels_strips_i8mm_tiled::<Q6_K_K_TILE, Q6_K_T_PANEL>(
                    strip_count,
                    panels,
                    panel_count,
                    blocks,
                    band,
                    local_col,
                    bias,
                    unpack_strip,
                )
            }
        };
    }

    let mut unpacked = vec![Q8_KActBlock::default(); 8 * blocks];
    let mut all_finite = true;
    for p in 0..panel_count {
        unpack_q8_k_panel8(&panels[p * blocks..(p + 1) * blocks], blocks, &mut unpacked);
        for strip_idx in 0..strip_count {
            let off = (start_strip + strip_idx) * strip_bytes;
            let strip = &data[off..off + strip_bytes];
            let cols: [[f32; 8]; 8] = std::array::from_fn(|t| {
                dot_repacked_q6_k_8_finite_scales(
                    caps,
                    strip,
                    &unpacked[t * blocks..(t + 1) * blocks],
                )
            });
            let mut target = ScatterTarget::Band {
                band,
                local_col: local_col + strip_idx * 8,
                bias: strip_bias_at(bias, strip_idx),
            };
            if !target.write_fallback_panel(p * 8, &cols) {
                all_finite = false;
            }
        }
    }
    all_finite
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn widen_f16x8_neon_ptr<const FINITE_ONLY: bool>(bits: &[u16; 8]) -> (float32x4_t, float32x4_t) {
    // SAFETY: `bits` is a valid 8-element `u16` array reference and `vld1q_u16` requires no alignment.
    let raw = unsafe { vld1q_u16(bits.as_ptr()) };
    if !FINITE_ONLY && vmaxvq_u16(vandq_u16(raw, vdupq_n_u16(0x7fff))) >= 0x7c00 {
        let [lo, hi] = bonsai_neon_dot::widen_f16_eight(bits);
        return (load_f32x4(&lo), load_f32x4(&hi));
    }
    let half = vreinterpretq_f16_u16(raw);
    (vcvt_f32_f16(vget_low_f16(half)), vcvt_high_f32_f16(half))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn widen_f16x8_neon(bits: &[u16; 8]) -> (float32x4_t, float32x4_t) {
    widen_f16x8_neon_ptr::<false>(bits)
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn widen_f16x4_neon_mode<const FINITE_ONLY: bool>(bits: &[u16; 4]) -> float32x4_t {
    // SAFETY: `bits` is a valid 4-element `u16` array reference and `vld1_u16` requires no alignment.
    let raw = unsafe { vld1_u16(bits.as_ptr()) };
    if !FINITE_ONLY && vmaxv_u16(vand_u16(raw, vdup_n_u16(0x7fff))) >= 0x7c00 {
        return load_f32x4(&bonsai_neon_dot::widen_f16_four(bits));
    }
    vcvt_f32_f16(vreinterpret_f16_u16(raw))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn reduce_f16_pair_neon(
    acc0_lo: float32x4_t,
    acc0_hi: float32x4_t,
    acc1_lo: float32x4_t,
    acc1_hi: float32x4_t,
) -> (f32, f32) {
    let sum0 = vaddq_f32(acc0_lo, acc0_hi);
    let sum1 = vaddq_f32(acc1_lo, acc1_hi);
    let pair = vpaddq_f32(sum0, sum1);
    let reduced = vpaddq_f32(pair, pair);
    let mut lanes = [0.0_f32; 4];
    store_f32x4(reduced, &mut lanes);
    (lanes[0], lanes[1])
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn dot_f16_pair_f32_neon<const FINITE_ONLY: bool>(
    q0: &[f32],
    q1: &[f32],
    k_f16: &[u16],
) -> (f32, f32) {
    let (k_chunks, k_tail) = k_f16.as_chunks::<4>();
    let (q0_chunks, q0_tail) = q0.as_chunks::<4>();
    let (q1_chunks, q1_tail) = q1.as_chunks::<4>();
    let (k_pairs, k_rem) = k_chunks.as_chunks::<2>();
    let (q0_pairs, q0_rem) = q0_chunks.as_chunks::<2>();
    let (q1_pairs, q1_rem) = q1_chunks.as_chunks::<2>();

    let mut acc0_0 = vdupq_n_f32(0.0_f32);
    let mut acc0_1 = vdupq_n_f32(0.0_f32);
    let mut acc1_0 = vdupq_n_f32(0.0_f32);
    let mut acc1_1 = vdupq_n_f32(0.0_f32);

    for ((kp, q0p), q1p) in k_pairs.iter().zip(q0_pairs.iter()).zip(q1_pairs.iter()) {
        // SAFETY: `kp` is `&[[u16; 4]; 2]` (8 contiguous `u16`s) and `vld1q_u16` requires no alignment.
        let raw = unsafe { vld1q_u16(kp.as_ptr().cast::<u16>()) };
        let (k0, k1) = if FINITE_ONLY {
            let half = vreinterpretq_f16_u16(raw);
            (vcvt_f32_f16(vget_low_f16(half)), vcvt_high_f32_f16(half))
        } else if vmaxvq_u16(vandq_u16(raw, vdupq_n_u16(0x7fff))) >= 0x7c00 {
            let k_eight = [
                kp[0][0], kp[0][1], kp[0][2], kp[0][3], kp[1][0], kp[1][1], kp[1][2], kp[1][3],
            ];
            let [lo, hi] = bonsai_neon_dot::widen_f16_eight(&k_eight);
            (load_f32x4(&lo), load_f32x4(&hi))
        } else {
            let half = vreinterpretq_f16_u16(raw);
            (vcvt_f32_f16(vget_low_f16(half)), vcvt_high_f32_f16(half))
        };
        acc0_0 = vfmaq_f32(acc0_0, load_f32x4(&q0p[0]), k0);
        acc0_1 = vfmaq_f32(acc0_1, load_f32x4(&q0p[1]), k1);
        acc1_0 = vfmaq_f32(acc1_0, load_f32x4(&q1p[0]), k0);
        acc1_1 = vfmaq_f32(acc1_1, load_f32x4(&q1p[1]), k1);
    }
    for ((kc, q0c), q1c) in k_rem.iter().zip(q0_rem.iter()).zip(q1_rem.iter()) {
        let kv = widen_f16x4_neon_mode::<FINITE_ONLY>(kc);
        acc0_0 = vfmaq_f32(acc0_0, load_f32x4(q0c), kv);
        acc1_0 = vfmaq_f32(acc1_0, load_f32x4(q1c), kv);
    }

    let (mut total0, mut total1) = reduce_f16_pair_neon(acc0_0, acc0_1, acc1_0, acc1_1);
    for ((&k_bits, &q0_v), &q1_v) in k_tail.iter().zip(q0_tail.iter()).zip(q1_tail.iter()) {
        let kv = bonsai_ternary::half_to_float(k_bits);
        total0 = q0_v.mul_add(kv, total0);
        total1 = q1_v.mul_add(kv, total1);
    }
    (total0, total1)
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
pub(crate) fn dot_f16_pair_f32_portable(q0: &[f32], q1: &[f32], k_f16: &[u16]) -> (f32, f32) {
    if q0.len() != k_f16.len() || q1.len() != k_f16.len() {
        return (0.0, 0.0);
    }
    let (k_chunks, k_tail) = k_f16.as_chunks::<4>();
    let (q0_chunks, q0_tail) = q0.as_chunks::<4>();
    let (q1_chunks, q1_tail) = q1.as_chunks::<4>();
    let (k_pairs, k_rem) = k_chunks.as_chunks::<2>();
    let (q0_pairs, q0_rem) = q0_chunks.as_chunks::<2>();
    let (q1_pairs, q1_rem) = q1_chunks.as_chunks::<2>();

    let mut acc0_0 = [0.0_f32; 4];
    let mut acc0_1 = [0.0_f32; 4];
    let mut acc1_0 = [0.0_f32; 4];
    let mut acc1_1 = [0.0_f32; 4];

    for ((kp, q0p), q1p) in k_pairs.iter().zip(q0_pairs.iter()).zip(q1_pairs.iter()) {
        let k0 = kp[0].map(bonsai_ternary::half_to_float);
        let k1 = kp[1].map(bonsai_ternary::half_to_float);
        for lane in 0..4 {
            acc0_0[lane] = q0p[0][lane].mul_add(k0[lane], acc0_0[lane]);
            acc0_1[lane] = q0p[1][lane].mul_add(k1[lane], acc0_1[lane]);
            acc1_0[lane] = q1p[0][lane].mul_add(k0[lane], acc1_0[lane]);
            acc1_1[lane] = q1p[1][lane].mul_add(k1[lane], acc1_1[lane]);
        }
    }
    for ((kc, q0c), q1c) in k_rem.iter().zip(q0_rem.iter()).zip(q1_rem.iter()) {
        let kv = kc.map(bonsai_ternary::half_to_float);
        for lane in 0..4 {
            acc0_0[lane] = q0c[lane].mul_add(kv[lane], acc0_0[lane]);
            acc1_0[lane] = q1c[lane].mul_add(kv[lane], acc1_0[lane]);
        }
    }
    let sum0 = [
        acc0_0[0] + acc0_1[0],
        acc0_0[1] + acc0_1[1],
        acc0_0[2] + acc0_1[2],
        acc0_0[3] + acc0_1[3],
    ];
    let sum1 = [
        acc1_0[0] + acc1_1[0],
        acc1_0[1] + acc1_1[1],
        acc1_0[2] + acc1_1[2],
        acc1_0[3] + acc1_1[3],
    ];
    let mut total0 = (sum0[0] + sum0[1]) + (sum0[2] + sum0[3]);
    let mut total1 = (sum1[0] + sum1[1]) + (sum1[2] + sum1[3]);
    for ((&k_bits, &q0_v), &q1_v) in k_tail.iter().zip(q0_tail.iter()).zip(q1_tail.iter()) {
        let kv = bonsai_ternary::half_to_float(k_bits);
        total0 = q0_v.mul_add(kv, total0);
        total1 = q1_v.mul_add(kv, total1);
    }
    (total0, total1)
}

fn dot_f16_pair_f32_dispatch<const FINITE_ONLY: bool>(
    q0: &[f32],
    q1: &[f32],
    k_f16: &[u16],
) -> (f32, f32) {
    if q0.len() != k_f16.len() || q1.len() != k_f16.len() {
        return (0.0, 0.0);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Baseline NEON is enabled by target configuration and slice lengths match.
        unsafe { dot_f16_pair_f32_neon::<FINITE_ONLY>(q0, q1, k_f16) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        dot_f16_pair_f32_portable(q0, q1, k_f16)
    }
}

/// Computes `(dot(q0, k), dot(q1, k))` from a shared `binary16` key vector `k_f16`
/// using baseline ARM64 `FCVTL`/`FCVTL2` widening and the exact 2-accumulator FMA +
/// pair-lane reduction order of `speech-tts/src/numerics.rs`.
///
/// Returns `(0.0, 0.0)` when slice lengths do not match.
#[must_use]
pub fn dot_f16_pair_f32(q0: &[f32], q1: &[f32], k_f16: &[u16]) -> (f32, f32) {
    dot_f16_pair_f32_dispatch::<false>(q0, q1, k_f16)
}

/// Computes `(dot(q0, k), dot(q1, k))` from a shared load-validated finite `binary16` key
/// vector `k_f16`, skipping per-iteration non-finite lane guards (`0-ULP` vs `dot_f16_pair_f32`).
#[must_use]
pub fn dot_f16_pair_f32_finite(q0: &[f32], q1: &[f32], k_f16: &[u16]) -> (f32, f32) {
    dot_f16_pair_f32_dispatch::<true>(q0, q1, k_f16)
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
fn dot_f16_pair_two_rows_neon(
    queries: [&[[[f32; 4]; 2]]; 2],
    keys: [&[u16]; 2],
) -> [(f32, f32); 2] {
    let mut first = [vdupq_n_f32(0.0); 4];
    let mut second = first;
    let query_chunks = queries[0].iter().zip(queries[1]);
    let key_chunks = keys[0]
        .as_chunks::<8>()
        .0
        .iter()
        .zip(keys[1].as_chunks::<8>().0);
    for (([q0_lo, q0_hi], [q1_lo, q1_hi]), (first_key, second_key)) in query_chunks.zip(key_chunks)
    {
        let q0_lo = load_f32x4(q0_lo);
        let q0_hi = load_f32x4(q0_hi);
        let q1_lo = load_f32x4(q1_lo);
        let q1_hi = load_f32x4(q1_hi);
        let (first_lo, first_hi) = widen_f16x8_neon_ptr::<true>(first_key);
        let (second_lo, second_hi) = widen_f16x8_neon_ptr::<true>(second_key);
        // Two adjacent key rows reuse the same queries. Each key keeps
        // the single-row kernel's two accumulators per query and FMA order.
        first[0] = vfmaq_f32(first[0], q0_lo, first_lo);
        first[1] = vfmaq_f32(first[1], q0_hi, first_hi);
        first[2] = vfmaq_f32(first[2], q1_lo, first_lo);
        first[3] = vfmaq_f32(first[3], q1_hi, first_hi);
        second[0] = vfmaq_f32(second[0], q0_lo, second_lo);
        second[1] = vfmaq_f32(second[1], q0_hi, second_hi);
        second[2] = vfmaq_f32(second[2], q1_lo, second_lo);
        second[3] = vfmaq_f32(second[3], q1_hi, second_hi);
    }
    [
        reduce_f16_pair_neon(first[0], first[1], first[2], first[3]),
        reduce_f16_pair_neon(second[0], second[1], second[2], second[3]),
    ]
}

#[inline]
fn score_f16_pair_f32_rows_finite_with(
    queries: [&[f32]; 2],
    keys: &[u16],
    stride: usize,
    scores: [&mut [f32]; 2],
    map_dot: impl Fn(f32) -> f32,
) -> [f32; 2] {
    let [q0, q1] = queries;
    let [scores0, scores1] = scores;
    let width = q0.len();
    let rows = scores0.len();
    let mut maxima = [f32::NEG_INFINITY; 2];
    if rows == 0
        || width == 0
        || q1.len() != width
        || scores1.len() != rows
        || stride < width
        || (rows - 1)
            .checked_mul(stride)
            .and_then(|last| last.checked_add(width))
            .is_none_or(|extent| extent > keys.len())
    {
        return maxima;
    }

    let mut record = |out0: &mut f32, out1: &mut f32, (d0, d1): (f32, f32)| {
        let scores = [map_dot(d0), map_dot(d1)];
        *out0 = scores[0];
        *out1 = scores[1];
        for (maximum, score) in maxima.iter_mut().zip(scores) {
            if score > *maximum {
                *maximum = score;
            }
        }
    };
    let rows = keys.chunks(stride).zip(scores0).zip(scores1);

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let mut rows = rows;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if width.is_multiple_of(8) {
        let queries = [q0, q1].map(|q| q.as_chunks::<4>().0.as_chunks::<2>().0);
        while let Some(((key0, first0), first1)) = rows.next() {
            let Some(((key1, second0), second1)) = rows.next() else {
                record(
                    first0,
                    first1,
                    dot_f16_pair_f32_finite(q0, q1, &key0[..width]),
                );
                break;
            };
            // SAFETY: Baseline NEON is enabled. The validated extent covers
            // both key rows, and their width is a whole number of tiles.
            let [first, second] =
                unsafe { dot_f16_pair_two_rows_neon(queries, [&key0[..width], &key1[..width]]) };
            record(first0, first1, first);
            record(second0, second1, second);
        }
    }

    for ((key, out0), out1) in rows {
        record(out0, out1, dot_f16_pair_f32_finite(q0, q1, &key[..width]));
    }
    maxima
}

/// Scores two queries against strided, validated finite binary16 key rows
/// and returns the maximum score per query. Each row uses the same reduction
/// as [`dot_f16_pair_f32_finite`] before scaling (`dot * scale`). The first key row starts at
/// offset zero and both score slices define the row count. Invalid geometry
/// leaves scores untouched and returns two negative infinities.
#[must_use]
pub fn score_f16_pair_f32_rows_finite(
    queries: [&[f32]; 2],
    keys: &[u16],
    stride: usize,
    scale: f32,
    scores: [&mut [f32]; 2],
) -> [f32; 2] {
    score_f16_pair_f32_rows_finite_with(queries, keys, stride, scores, |d| d * scale)
}

/// Scores two queries against strided, validated finite binary16 key rows
/// and returns the maximum score per query. Each row uses the same reduction
/// as [`dot_f16_pair_f32_finite`] followed by exact division (`dot / divisor`, `0-ULP`).
/// The first key row starts at offset zero and both score slices define the row count.
/// Invalid geometry leaves scores untouched and returns two negative infinities.
#[must_use]
pub fn score_f16_pair_f32_rows_div_finite(
    queries: [&[f32]; 2],
    keys: &[u16],
    stride: usize,
    divisor: f32,
    scores: [&mut [f32]; 2],
) -> [f32; 2] {
    score_f16_pair_f32_rows_finite_with(queries, keys, stride, scores, |d| d / divisor)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn axpy_f16_pair_f32_neon<const FINITE_ONLY: bool>(
    w0: f32,
    w1: f32,
    v_f16: &[u16],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let w0_v = vdupq_n_f32(w0);
    let w1_v = vdupq_n_f32(w1);

    let (v8, v_rem8) = v_f16.as_chunks::<8>();
    let (o0_8, o0_rem8) = out0.as_chunks_mut::<8>();
    let (o1_8, o1_rem8) = out1.as_chunks_mut::<8>();
    for ((vc, d0c), d1c) in v8.iter().zip(o0_8.iter_mut()).zip(o1_8.iter_mut()) {
        let (v_lo, v_hi) = widen_f16x8_neon_ptr::<FINITE_ONLY>(vc);
        if let [d0_lo, d0_hi] = d0c.as_chunks_mut::<4>().0 {
            let r0 = vfmaq_f32(load_f32x4(d0_lo), w0_v, v_lo);
            let r1 = vfmaq_f32(load_f32x4(d0_hi), w0_v, v_hi);
            store_f32x4(r0, d0_lo);
            store_f32x4(r1, d0_hi);
        }
        if let [d1_lo, d1_hi] = d1c.as_chunks_mut::<4>().0 {
            let r0 = vfmaq_f32(load_f32x4(d1_lo), w1_v, v_lo);
            let r1 = vfmaq_f32(load_f32x4(d1_hi), w1_v, v_hi);
            store_f32x4(r0, d1_lo);
            store_f32x4(r1, d1_hi);
        }
    }

    let (v4, v_tail) = v_rem8.as_chunks::<4>();
    let (o0_4, o0_tail) = o0_rem8.as_chunks_mut::<4>();
    let (o1_4, o1_tail) = o1_rem8.as_chunks_mut::<4>();
    if let (Some(vc), Some(d0c), Some(d1c)) = (v4.first(), o0_4.first_mut(), o1_4.first_mut()) {
        let vv = widen_f16x4_neon_mode::<FINITE_ONLY>(vc);
        let r0 = vfmaq_f32(load_f32x4(d0c), w0_v, vv);
        let r1 = vfmaq_f32(load_f32x4(d1c), w1_v, vv);
        store_f32x4(r0, d0c);
        store_f32x4(r1, d1c);
    }

    for ((&v_bits, d0), d1) in v_tail
        .iter()
        .zip(o0_tail.iter_mut())
        .zip(o1_tail.iter_mut())
    {
        let vv = bonsai_ternary::half_to_float(v_bits);
        *d0 = w0.mul_add(vv, *d0);
        *d1 = w1.mul_add(vv, *d1);
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
pub(crate) fn axpy_f16_pair_f32_portable(
    w0: f32,
    w1: f32,
    v_f16: &[u16],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    if out0.len() != v_f16.len() || out1.len() != v_f16.len() {
        return;
    }
    for ((&v_bits, d0), d1) in v_f16.iter().zip(out0.iter_mut()).zip(out1.iter_mut()) {
        let vv = bonsai_ternary::half_to_float(v_bits);
        *d0 = w0.mul_add(vv, *d0);
        *d1 = w1.mul_add(vv, *d1);
    }
}

fn axpy_f16_pair_f32_dispatch<const FINITE_ONLY: bool>(
    w0: f32,
    w1: f32,
    v_f16: &[u16],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    if out0.len() != v_f16.len() || out1.len() != v_f16.len() {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Baseline NEON is enabled by target configuration and slice lengths match.
        unsafe { axpy_f16_pair_f32_neon::<FINITE_ONLY>(w0, w1, v_f16, out0, out1) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        axpy_f16_pair_f32_portable(w0, w1, v_f16, out0, out1);
    }
}

/// Accumulates `out0 += w0 * v` and `out1 += w1 * v` from a shared `binary16` value vector `v_f16`
/// using baseline ARM64 `FCVTL`/`FCVTL2` widening and exact per-lane/tail `fma` rounding.
///
/// No-ops when slice lengths do not match.
pub fn axpy_f16_pair_f32(w0: f32, w1: f32, v_f16: &[u16], out0: &mut [f32], out1: &mut [f32]) {
    axpy_f16_pair_f32_dispatch::<false>(w0, w1, v_f16, out0, out1);
}

/// Accumulates `out0 += w0 * v` and `out1 += w1 * v` from a shared load-validated finite `binary16`
/// value vector `v_f16`, skipping per-iteration non-finite lane guards (`0-ULP` vs `axpy_f16_pair_f32`).
pub fn axpy_f16_pair_f32_finite(
    w0: f32,
    w1: f32,
    v_f16: &[u16],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    axpy_f16_pair_f32_dispatch::<true>(w0, w1, v_f16, out0, out1);
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
fn axpy_f16_pair_f32_rows_neon(
    values: &[u16],
    stride: usize,
    scores: [&[f32]; 2],
    inverse_sums: [f32; 2],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    const ROW_TILE: usize = 8;
    let (out0_tiles, _) = out0.as_chunks_mut::<8>();
    let (out1_tiles, _) = out1.as_chunks_mut::<8>();
    for (block, (score0, score1)) in scores[0]
        .chunks(ROW_TILE)
        .zip(scores[1].chunks(ROW_TILE))
        .enumerate()
    {
        let mut weights = [[0.0; 2]; ROW_TILE];
        for ((weight, &s0), &s1) in weights.iter_mut().zip(score0).zip(score1) {
            *weight = [s0 * inverse_sums[0], s1 * inverse_sums[1]];
        }
        let rows = &values[block * ROW_TILE * stride..];
        for (tile, (dst0, dst1)) in out0_tiles.iter_mut().zip(out1_tiles.iter_mut()).enumerate() {
            let [lo0, hi0] = dst0.as_chunks_mut::<4>().0 else {
                unreachable!("Eight-channel tile has two vector accumulators.");
            };
            let [lo1, hi1] = dst1.as_chunks_mut::<4>().0 else {
                unreachable!("Eight-channel tile has two vector accumulators.");
            };
            let mut acc0_lo = load_f32x4(lo0);
            let mut acc0_hi = load_f32x4(hi0);
            let mut acc1_lo = load_f32x4(lo1);
            let mut acc1_hi = load_f32x4(hi1);
            let column = tile * 8;
            // Preserve value-row order independently for each output lane.
            // Keeping both heads' accumulators live avoids reloading them for
            // every row, while this small row tile bounds the active footprint.
            for (row, &[w0, w1]) in rows.chunks(stride).zip(&weights[..score0.len()]) {
                let bits = &row[column..column + 8].as_chunks::<8>().0[0];
                let (v_lo, v_hi) = widen_f16x8_neon_ptr::<true>(bits);
                let w0 = vdupq_n_f32(w0);
                let w1 = vdupq_n_f32(w1);
                acc0_lo = vfmaq_f32(acc0_lo, w0, v_lo);
                acc0_hi = vfmaq_f32(acc0_hi, w0, v_hi);
                acc1_lo = vfmaq_f32(acc1_lo, w1, v_lo);
                acc1_hi = vfmaq_f32(acc1_hi, w1, v_hi);
            }
            store_f32x4(acc0_lo, lo0);
            store_f32x4(acc0_hi, hi0);
            store_f32x4(acc1_lo, lo1);
            store_f32x4(acc1_hi, hi1);
        }
    }
}

/// Accumulates a pair of query heads against strided, validated finite binary16
/// value rows. Each score is multiplied by its head's inverse sum and then
/// applied with the same FMA order as repeated [`axpy_f16_pair_f32_finite`] calls.
/// The first row starts at offset zero and both output slices define the row
/// width. An invalid extent leaves both outputs untouched.
pub fn axpy_f16_pair_f32_rows_finite(
    values: &[u16],
    stride: usize,
    scores: [&[f32]; 2],
    inverse_sums: [f32; 2],
    out0: &mut [f32],
    out1: &mut [f32],
) {
    let width = out0.len();
    let rows = scores[0].len();
    if width == 0
        || rows == 0
        || out1.len() != width
        || scores[1].len() != rows
        || stride < width
        || (rows - 1)
            .checked_mul(stride)
            .and_then(|last| last.checked_add(width))
            .is_none_or(|extent| extent > values.len())
    {
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    if rows >= 4 && width.is_multiple_of(8) {
        // SAFETY: Baseline NEON is enabled and the validated extent covers
        // every score row, including the last row when padding is absent.
        unsafe { axpy_f16_pair_f32_rows_neon(values, stride, scores, inverse_sums, out0, out1) };
        return;
    }

    for ((row, &s0), &s1) in values.chunks(stride).zip(scores[0]).zip(scores[1]) {
        axpy_f16_pair_f32_finite(
            s0 * inverse_sums[0],
            s1 * inverse_sums[1],
            &row[..width],
            out0,
            out1,
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn dot_4x4_f32_fma_neon(q: [&[f32]; 4], k: [&[f32]; 4], divisor: f32) -> [[f32; 4]; 4] {
    let q0_c = q[0].as_chunks::<4>().0;
    let q1_c = q[1].as_chunks::<4>().0;
    let q2_c = q[2].as_chunks::<4>().0;
    let q3_c = q[3].as_chunks::<4>().0;
    let k0_c = k[0].as_chunks::<4>().0;
    let k1_c = k[1].as_chunks::<4>().0;
    let k2_c = k[2].as_chunks::<4>().0;
    let k3_c = k[3].as_chunks::<4>().0;

    let mut acc = [vdupq_n_f32(0.0_f32); 4];
    for idx in 0..q0_c.len() {
        let cols = transpose_4x4_f32([
            load_f32x4(&k0_c[idx]),
            load_f32x4(&k1_c[idx]),
            load_f32x4(&k2_c[idx]),
            load_f32x4(&k3_c[idx]),
        ]);
        let qv = [
            load_f32x4(&q0_c[idx]),
            load_f32x4(&q1_c[idx]),
            load_f32x4(&q2_c[idx]),
            load_f32x4(&q3_c[idx]),
        ];
        for g in 0..4 {
            acc[g] = vfmaq_laneq_f32::<0>(acc[g], cols[0], qv[g]);
            acc[g] = vfmaq_laneq_f32::<1>(acc[g], cols[1], qv[g]);
            acc[g] = vfmaq_laneq_f32::<2>(acc[g], cols[2], qv[g]);
            acc[g] = vfmaq_laneq_f32::<3>(acc[g], cols[3], qv[g]);
        }
    }

    for d in (q0_c.len() * 4)..q[0].len() {
        let kv = load_f32x4(&[k[0][d], k[1][d], k[2][d], k[3][d]]);
        for g in 0..4 {
            acc[g] = vfmaq_f32(acc[g], vdupq_n_f32(q[g][d]), kv);
        }
    }

    let div_v = vdupq_n_f32(divisor);
    let mut out = [[0.0_f32; 4]; 4];
    for g in 0..4 {
        store_f32x4(vdivq_f32(acc[g], div_v), &mut out[g]);
    }
    out
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
pub(crate) fn dot_4x4_f32_fma_portable(
    q: [&[f32]; 4],
    k: [&[f32]; 4],
    divisor: f32,
) -> [[f32; 4]; 4] {
    let len = q[0].len();
    if q.iter().any(|s| s.len() != len) || k.iter().any(|s| s.len() != len) {
        return [[0.0; 4]; 4];
    }
    let mut acc = [[0.0_f32; 4]; 4];
    for d in 0..len {
        for g in 0..4 {
            let qv = q[g][d];
            for j in 0..4 {
                acc[g][j] = qv.mul_add(k[j][d], acc[g][j]);
            }
        }
    }
    for row in &mut acc {
        for slot in row.iter_mut() {
            *slot /= divisor;
        }
    }
    acc
}

/// Computes a 4-query by 4-key scaled dot-product tile `scores[qi][ki] = dot(q[qi], k[ki]) / divisor`
/// using ARM64 NEON FMA (`0-ULP` vs scalar FMA).
#[must_use]
pub fn dot_4x4_f32_fma(q: [&[f32]; 4], k: [&[f32]; 4], divisor: f32) -> [[f32; 4]; 4] {
    let len = q[0].len();
    if q.iter().any(|s| s.len() != len) || k.iter().any(|s| s.len() != len) {
        return [[0.0; 4]; 4];
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Baseline NEON is enabled by target configuration and all 8 slice lengths match.
        unsafe { dot_4x4_f32_fma_neon(q, k, divisor) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        dot_4x4_f32_fma_portable(q, k, divisor)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn axpy_4x4_f32_fma_neon(out: &mut [&mut [f32]; 4], v: [&[f32]; 4], weights: [[f32; 4]; 4]) {
    let len = v[0].len();
    let chunks = len / 4;
    let w_vecs: [float32x4_t; 4] = std::array::from_fn(|g| load_f32x4(&weights[g]));
    let v0_c = v[0].as_chunks::<4>().0;
    let v1_c = v[1].as_chunks::<4>().0;
    let v2_c = v[2].as_chunks::<4>().0;
    let v3_c = v[3].as_chunks::<4>().0;

    for idx in 0..chunks {
        let base = idx * 4;
        let vv0 = load_f32x4(&v0_c[idx]);
        let vv1 = load_f32x4(&v1_c[idx]);
        let vv2 = load_f32x4(&v2_c[idx]);
        let vv3 = load_f32x4(&v3_c[idx]);
        for (dst_row, &wv) in out.iter_mut().zip(w_vecs.iter()) {
            let quad = &mut dst_row[base..base + 4].as_chunks_mut::<4>().0[0];
            let mut ov = load_f32x4(quad);
            ov = vfmaq_laneq_f32::<0>(ov, vv0, wv);
            ov = vfmaq_laneq_f32::<1>(ov, vv1, wv);
            ov = vfmaq_laneq_f32::<2>(ov, vv2, wv);
            ov = vfmaq_laneq_f32::<3>(ov, vv3, wv);
            store_f32x4(ov, quad);
        }
    }

    for d in (chunks * 4)..len {
        for g in 0..4 {
            let mut acc = out[g][d];
            for j in 0..4 {
                acc = weights[g][j].mul_add(v[j][d], acc);
            }
            out[g][d] = acc;
        }
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
pub(crate) fn axpy_4x4_f32_fma_portable(
    out: &mut [&mut [f32]; 4],
    v: [&[f32]; 4],
    weights: [[f32; 4]; 4],
) {
    let len = v[0].len();
    if out.iter().any(|s| s.len() != len) || v.iter().any(|s| s.len() != len) {
        return;
    }
    for d in 0..len {
        for g in 0..4 {
            let mut acc = out[g][d];
            for j in 0..4 {
                acc = weights[g][j].mul_add(v[j][d], acc);
            }
            out[g][d] = acc;
        }
    }
}

/// Accumulates a 4-group by 4-value AXPY tile `out[g] += sum_t weights[g][t] * v[t]`
/// using ARM64 NEON FMA (`0-ULP` vs scalar FMA).
pub fn axpy_4x4_f32_fma(out: &mut [&mut [f32]; 4], v: [&[f32]; 4], weights: [[f32; 4]; 4]) {
    let len = v[0].len();
    if out.iter().any(|s| s.len() != len) || v.iter().any(|s| s.len() != len) {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Baseline NEON is enabled by target configuration and all 8 slice lengths match.
        unsafe { axpy_4x4_f32_fma_neon(out, v, weights) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        axpy_4x4_f32_fma_portable(out, v, weights);
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[target_feature(enable = "neon")]
fn axpy_4x_rows_f32_fma_neon(
    out: &mut [&mut [f32]; 4],
    values: &[f32],
    stride: usize,
    weights: [&[f32]; 4],
) {
    let width = out[0].len();
    let rows = weights[0].len();
    let strips8 = width / 8;
    for s8 in 0..strips8 {
        let d = s8 * 8;
        let mut acc_lo = [vdupq_n_f32(0.0_f32); 4];
        let mut acc_hi = [vdupq_n_f32(0.0_f32); 4];
        for g in 0..4 {
            let [lo, hi] = out[g][d..d + 8].as_chunks::<4>().0 else {
                unreachable!("Eight-element output strip has two 4-element chunks.");
            };
            acc_lo[g] = load_f32x4(lo);
            acc_hi[g] = load_f32x4(hi);
        }
        for t in 0..rows {
            let v_strip = &values[t * stride + d..t * stride + d + 8];
            let [v_lo_arr, v_hi_arr] = v_strip.as_chunks::<4>().0 else {
                unreachable!("Eight-element value strip has two 4-element chunks.");
            };
            let v_lo = load_f32x4(v_lo_arr);
            let v_hi = load_f32x4(v_hi_arr);
            for g in 0..4 {
                let w = vdupq_n_f32(weights[g][t]);
                acc_lo[g] = vfmaq_f32(acc_lo[g], w, v_lo);
                acc_hi[g] = vfmaq_f32(acc_hi[g], w, v_hi);
            }
        }
        for g in 0..4 {
            let [lo, hi] = out[g][d..d + 8].as_chunks_mut::<4>().0 else {
                unreachable!("Eight-element output strip has two 4-element chunks.");
            };
            store_f32x4(acc_lo[g], lo);
            store_f32x4(acc_hi[g], hi);
        }
    }

    let d4 = strips8 * 8;
    if d4 + 4 <= width {
        let mut acc = [vdupq_n_f32(0.0_f32); 4];
        for g in 0..4 {
            let Some(quad) = out[g][d4..d4 + 4].as_chunks::<4>().0.first() else {
                unreachable!("Four-element output tail has one 4-element chunk.");
            };
            acc[g] = load_f32x4(quad);
        }
        for t in 0..rows {
            let Some(v_arr) = values[t * stride + d4..t * stride + d4 + 4]
                .as_chunks::<4>()
                .0
                .first()
            else {
                unreachable!("Four-element value tail has one 4-element chunk.");
            };
            let vv = load_f32x4(v_arr);
            for g in 0..4 {
                let w = vdupq_n_f32(weights[g][t]);
                acc[g] = vfmaq_f32(acc[g], w, vv);
            }
        }
        for g in 0..4 {
            let Some(quad) = out[g][d4..d4 + 4].as_chunks_mut::<4>().0.first_mut() else {
                unreachable!("Four-element output tail has one 4-element chunk.");
            };
            store_f32x4(acc[g], quad);
        }
    }

    let tail_start = (width / 4) * 4;
    for d in tail_start..width {
        for g in 0..4 {
            let mut acc = out[g][d];
            for t in 0..rows {
                acc = weights[g][t].mul_add(values[t * stride + d], acc);
            }
            out[g][d] = acc;
        }
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
pub(crate) fn axpy_4x_rows_f32_fma_portable(
    out: &mut [&mut [f32]; 4],
    values: &[f32],
    stride: usize,
    weights: [&[f32]; 4],
) {
    let width = out[0].len();
    let rows = weights[0].len();
    if width == 0
        || rows == 0
        || out.iter().any(|s| s.len() != width)
        || weights.iter().any(|w| w.len() != rows)
        || stride < width
        || (rows - 1)
            .checked_mul(stride)
            .and_then(|last| last.checked_add(width))
            .is_none_or(|extent| extent > values.len())
    {
        return;
    }
    for d in 0..width {
        for g in 0..4 {
            let mut acc = out[g][d];
            for t in 0..rows {
                acc = weights[g][t].mul_add(values[t * stride + d], acc);
            }
            out[g][d] = acc;
        }
    }
}

/// Accumulates 4 output rows `out[g][d] += sum_{t=0..rows} weights[g][t] * values[t * stride + d]`
/// using an outer 8-float channel strip with 8 NEON accumulators and exact sequential `t` FMA
/// order (`0-ULP` vs repeated per-row scalar FMA), writing each output strip once.
///
/// No-ops if `width == 0`, `rows == 0`, or any slice/extent validation fails.
pub fn axpy_4x_rows_f32_fma(
    out: &mut [&mut [f32]; 4],
    values: &[f32],
    stride: usize,
    weights: [&[f32]; 4],
) {
    let width = out[0].len();
    let rows = weights[0].len();
    if width == 0
        || rows == 0
        || out.iter().any(|s| s.len() != width)
        || weights.iter().any(|w| w.len() != rows)
        || stride < width
        || (rows - 1)
            .checked_mul(stride)
            .and_then(|last| last.checked_add(width))
            .is_none_or(|extent| extent > values.len())
    {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Baseline NEON is enabled and the validated extent covers all `rows` strided rows.
        unsafe { axpy_4x_rows_f32_fma_neon(out, values, stride, weights) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        axpy_4x_rows_f32_fma_portable(out, values, stride, weights);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn gemm_f32_nonfma_4x16_neon(rows: [&[f32]; 4], act_panel: &[[f32; 16]], acc: &mut [[f32; 16]; 4]) {
    let k_len = act_panel.len();
    let mut a_acc: [[float32x4_t; 4]; 4] = std::array::from_fn(|r| {
        let quads = acc[r].as_chunks::<4>().0;
        [
            load_f32x4(&quads[0]),
            load_f32x4(&quads[1]),
            load_f32x4(&quads[2]),
            load_f32x4(&quads[3]),
        ]
    });

    #[inline]
    #[target_feature(enable = "neon")]
    fn step_lane<const LANE: i32>(
        a_acc: &mut [[float32x4_t; 4]; 4],
        w: [float32x4_t; 4],
        panel_k: &[f32; 16],
    ) {
        let a_quads = panel_k.as_chunks::<4>().0;
        let a0 = load_f32x4(&a_quads[0]);
        let a1 = load_f32x4(&a_quads[1]);
        let a2 = load_f32x4(&a_quads[2]);
        let a3 = load_f32x4(&a_quads[3]);
        for (acc_row, &wr) in a_acc.iter_mut().zip(w.iter()) {
            acc_row[0] = vaddq_f32(acc_row[0], vmulq_laneq_f32::<LANE>(a0, wr));
            acc_row[1] = vaddq_f32(acc_row[1], vmulq_laneq_f32::<LANE>(a1, wr));
            acc_row[2] = vaddq_f32(acc_row[2], vmulq_laneq_f32::<LANE>(a2, wr));
            acc_row[3] = vaddq_f32(acc_row[3], vmulq_laneq_f32::<LANE>(a3, wr));
        }
    }

    let (w0_chunks, _) = rows[0].as_chunks::<4>();
    let (w1_chunks, _) = rows[1].as_chunks::<4>();
    let (w2_chunks, _) = rows[2].as_chunks::<4>();
    let (w3_chunks, _) = rows[3].as_chunks::<4>();
    let chunk_count = w0_chunks.len();
    for c_idx in 0..chunk_count {
        let k = c_idx * 4;
        let w = [
            load_f32x4(&w0_chunks[c_idx]),
            load_f32x4(&w1_chunks[c_idx]),
            load_f32x4(&w2_chunks[c_idx]),
            load_f32x4(&w3_chunks[c_idx]),
        ];
        step_lane::<0>(&mut a_acc, w, &act_panel[k]);
        step_lane::<1>(&mut a_acc, w, &act_panel[k + 1]);
        step_lane::<2>(&mut a_acc, w, &act_panel[k + 2]);
        step_lane::<3>(&mut a_acc, w, &act_panel[k + 3]);
    }
    for (k, panel_k) in act_panel.iter().enumerate().skip(chunk_count * 4) {
        let a_quads = panel_k.as_chunks::<4>().0;
        let a0 = load_f32x4(&a_quads[0]);
        let a1 = load_f32x4(&a_quads[1]);
        let a2 = load_f32x4(&a_quads[2]);
        let a3 = load_f32x4(&a_quads[3]);
        for (r, acc_row) in a_acc.iter_mut().enumerate() {
            let wv = vdupq_n_f32(rows[r][k]);
            acc_row[0] = vaddq_f32(acc_row[0], vmulq_f32(a0, wv));
            acc_row[1] = vaddq_f32(acc_row[1], vmulq_f32(a1, wv));
            acc_row[2] = vaddq_f32(acc_row[2], vmulq_f32(a2, wv));
            acc_row[3] = vaddq_f32(acc_row[3], vmulq_f32(a3, wv));
        }
    }
    let _ = k_len;

    for (dst_row, src_row) in acc.iter_mut().zip(a_acc.iter()) {
        for (dst_quad, &src_quad) in dst_row.as_chunks_mut::<4>().0.iter_mut().zip(src_row) {
            store_f32x4(src_quad, dst_quad);
        }
    }
}

/// Exact portable non-FMA 4x16 `f32` GEMM accumulation matching scalar `acc[r][c] += w * a`.
#[cfg(any(test, not(all(target_arch = "aarch64", target_feature = "neon"))))]
pub(crate) fn gemm_f32_nonfma_4x16_portable(
    rows: [&[f32]; 4],
    act_panel: &[[f32; 16]],
    acc: &mut [[f32; 16]; 4],
) {
    let k_len = act_panel.len();
    if rows.iter().any(|r| r.len() != k_len) {
        return;
    }
    for (k, panel_k) in act_panel.iter().enumerate() {
        for r in 0..4 {
            let w = rows[r][k];
            for (dst, &a) in acc[r].iter_mut().zip(panel_k.iter()) {
                *dst += w * a;
            }
        }
    }
}

/// Accumulates a 4-row by 16-column strictly non-FMA `f32` GEMM tile
/// (`acc[r][c] += sum_k rows[r][k] * act_panel[k][c]`) in exact left-to-right `k` order
/// using ARM64 NEON `vmulq_laneq_f32` + `vaddq_f32` (`0-ULP` vs scalar).
pub fn gemm_f32_nonfma_4x16(rows: [&[f32]; 4], act_panel: &[[f32; 16]], acc: &mut [[f32; 16]; 4]) {
    let k_len = act_panel.len();
    if rows.iter().any(|r| r.len() != k_len) {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Baseline NEON is enabled by target configuration and slice lengths match `k_len`.
        unsafe { gemm_f32_nonfma_4x16_neon(rows, act_panel, acc) };
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        gemm_f32_nonfma_4x16_portable(rows, act_panel, acc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scatter_target_fill_zero_reports_bias_finiteness() {
        let mut out_finite = [0.0_f32; 16];
        let mut target_finite = ScatterTarget::Scatter {
            out_tokens: &mut out_finite,
            out_stride: 8,
            bias: Some([1.0; 8]),
        };
        assert!(target_finite.fill_zero(2));

        let mut out_nan = [0.0_f32; 16];
        let mut target_nan = ScatterTarget::Scatter {
            out_tokens: &mut out_nan,
            out_stride: 8,
            bias: Some([1.0, 2.0, f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]),
        };
        assert!(!target_nan.fill_zero(2));

        let mut band_buf = [0.0_f32; 16];
        let mut bands = split_row_major_bands(&mut band_buf, 2, 8, &[8]);
        assert!(bands.is_some());
        if let Some(band) = bands.as_deref_mut().and_then(|list| list.first_mut()) {
            let mut band_target = ScatterTarget::Band {
                band,
                local_col: 0,
                bias: Some([0.0, f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            };
            assert!(!band_target.fill_zero(2));

            let mut band_finite = ScatterTarget::Band {
                band,
                local_col: 0,
                bias: Some([1.0; 8]),
            };
            assert!(band_finite.fill_zero(2));
            assert!(band_finite.fill_zero(0));
        }

        let mut rows = [9.0_f32; 16];
        let mut rows_target = ScatterTarget::Rows {
            out_rows: &mut rows,
            row_stride: 2,
        };
        assert!(rows_target.fill_zero(2));
        assert!(rows.iter().all(|&v| v == 0.0));

        let mut scatter_zero_tok = [0.0_f32; 16];
        let mut s_zero = ScatterTarget::Scatter {
            out_tokens: &mut scatter_zero_tok,
            out_stride: 8,
            bias: Some([f32::NAN; 8]),
        };
        assert!(s_zero.fill_zero(0));
        let mut s_none = ScatterTarget::Scatter {
            out_tokens: &mut scatter_zero_tok,
            out_stride: 8,
            bias: None,
        };
        assert!(s_none.fill_zero(2));
        let mut s_neginf = ScatterTarget::Scatter {
            out_tokens: &mut scatter_zero_tok,
            out_stride: 8,
            bias: Some([f32::NEG_INFINITY; 8]),
        };
        assert!(!s_neginf.fill_zero(1));

        // blocks == 0 propagation through all 4 GEMM dispatchers
        let mut out_gemm = [0.0_f32; 64];
        let caps = Arm64QuantCaps::portable();
        let empty_rows: [&[u8]; 8] = [&[]; 8];
        let mut nan_target = ScatterTarget::Scatter {
            out_tokens: &mut out_gemm,
            out_stride: 8,
            bias: Some([f32::NAN; 8]),
        };
        assert!(!gemm_q8_0_8x_panels_dispatch::<false>(
            caps,
            empty_rows,
            &[],
            1,
            0,
            &mut nan_target,
        ));
        assert!(!gemm_repacked_q8_0_8_8x_panels_dispatch(
            caps,
            &[],
            &[],
            1,
            0,
            &mut nan_target,
        ));
        assert!(!gemm_q4_k_repacked8_8x_panels_dispatch::<false>(
            caps,
            &[],
            &[],
            1,
            0,
            &mut nan_target,
        ));
        assert!(!gemm_q6_k_8x_panels_dispatch::<false>(
            caps,
            empty_rows,
            &[],
            1,
            0,
            &mut nan_target,
        ));
        assert!(!gemm_repacked_q6_k_8_8x_panels_dispatch(
            caps,
            &[],
            &[],
            1,
            0,
            &mut nan_target,
        ));

        let mut finite_target = ScatterTarget::Scatter {
            out_tokens: &mut out_gemm,
            out_stride: 8,
            bias: Some([1.0_f32; 8]),
        };
        assert!(gemm_q8_0_8x_panels_dispatch::<false>(
            caps,
            empty_rows,
            &[],
            1,
            0,
            &mut finite_target,
        ));
        assert!(gemm_repacked_q8_0_8_8x_panels_dispatch(
            caps,
            &[],
            &[],
            1,
            0,
            &mut finite_target,
        ));
        assert!(gemm_q4_k_repacked8_8x_panels_dispatch::<false>(
            caps,
            &[],
            &[],
            1,
            0,
            &mut finite_target,
        ));
        assert!(gemm_q6_k_8x_panels_dispatch::<false>(
            caps,
            empty_rows,
            &[],
            1,
            0,
            &mut finite_target,
        ));
        assert!(gemm_repacked_q6_k_8_8x_panels_dispatch(
            caps,
            &[],
            &[],
            1,
            0,
            &mut finite_target,
        ));
    }

    #[test]
    fn q8_0_16row_raw_and_repacked_sdot_match_8row_and_scalar_bit_exact() {
        let caps = Arm64QuantCaps::detect();
        let port = Arm64QuantCaps::portable();
        // Edge finite binary16 scales: subnormal, -subnormal, +0.0, -0.0, 1.0, -1.0, max finite, -max finite, varied normals.
        let edge_scales: [u16; 12] = [
            0x0001, 0x8001, 0x0000, 0x8000, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x3555, 0xb666, 0x4200,
            0xc400,
        ];

        for &blocks in &[1_usize, 2, 3, 4, 5, 8, 9, 13, 17, 64, 65, 130] {
            let max_rows = 48_usize; // 6 x 8-row strips
            let in_dim = blocks * 32;
            let row_bytes = blocks * Q8_0_BLOCK_BYTES;
            let mut raw = vec![0_u8; max_rows * row_bytes];
            for r in 0..max_rows {
                for b in 0..blocks {
                    let off = (r * blocks + b) * Q8_0_BLOCK_BYTES;
                    let scale_bits = edge_scales[(r * 7 + b * 3) % edge_scales.len()];
                    raw[off..off + 2].copy_from_slice(&scale_bits.to_le_bytes());
                    for j in 0..32 {
                        let rem = u8::try_from((r * 17 + b * 11 + j * 19) % 255).unwrap_or(0);
                        let val = i8::try_from(i16::from(rem) - 127).unwrap_or(0);
                        raw[off + 2 + j] = val.cast_unsigned();
                    }
                }
            }
            let Some(repacked) = repack_q8_0_8rows(&raw, in_dim, max_rows) else {
                assert!(false, "repack_q8_0_8rows should accept finite scales");
                return;
            };

            let act: Vec<Q8_0ActBlock> = (0..blocks)
                .map(|b| {
                    let mut qs = [0_i8; 32];
                    for (j, slot) in qs.iter_mut().enumerate() {
                        let rem = u8::try_from((b * 23 + j * 13) % 253).unwrap_or(0);
                        *slot = i8::try_from(i16::from(rem) - 126).unwrap_or(0);
                    }
                    let b_f32 = f32::from(u8::try_from(b + 1).unwrap_or(1));
                    Q8_0ActBlock {
                        d: if b % 5 == 0 {
                            -0.031_25_f32
                        } else {
                            0.015_625_f32 * b_f32
                        },
                        qs,
                    }
                })
                .collect();

            // Strip windows overlap but use the same activation and raw rows.
            let scalar_bits: Vec<_> = raw
                .chunks_exact(row_bytes)
                .map(|row| dot_q8_0_row(port, row, &act).to_bits())
                .collect();
            for &(start_strip, strip_count) in &[
                (0_usize, 1_usize),
                (0, 2),
                (0, 3),
                (0, 4),
                (0, 5),
                (1, 3),
                (1, 4),
                (2, 2),
            ] {
                let start_row = start_strip * 8;
                let total_rows = strip_count * 8;
                let mut out_raw16 = vec![f32::NAN; total_rows];
                let mut out_raw8 = vec![f32::NAN; total_rows];
                let mut out_rep16 = vec![f32::NAN; total_rows];
                let mut out_rep8 = vec![f32::NAN; total_rows];

                dot_q8_0_16rows_finite_scales_strips(
                    caps,
                    &raw,
                    start_row,
                    strip_count,
                    &act,
                    &mut out_raw16,
                );
                dot_q8_0_8rows_finite_scales_strips(
                    caps,
                    &raw,
                    start_row,
                    strip_count,
                    &act,
                    &mut out_raw8,
                );
                dot_repacked_q8_0_16_finite_scales_strips(
                    caps,
                    &repacked,
                    start_strip,
                    strip_count,
                    &act,
                    &mut out_rep16,
                );
                dot_repacked_q8_0_8_finite_scales_strips(
                    caps,
                    &repacked,
                    start_strip,
                    strip_count,
                    &act,
                    &mut out_rep8,
                );

                for r in 0..total_rows {
                    let want = scalar_bits[start_row + r];
                    assert_eq!(
                        out_raw16[r].to_bits(),
                        want,
                        "raw16 vs scalar blocks={blocks} start={start_row} strips={strip_count} r={r}"
                    );
                    assert_eq!(
                        out_raw8[r].to_bits(),
                        want,
                        "raw8 vs scalar blocks={blocks} start={start_row} strips={strip_count} r={r}"
                    );
                    assert_eq!(
                        out_rep16[r].to_bits(),
                        want,
                        "rep16 vs scalar blocks={blocks} start={start_row} strips={strip_count} r={r}"
                    );
                    assert_eq!(
                        out_rep8[r].to_bits(),
                        want,
                        "rep8 vs scalar blocks={blocks} start={start_row} strips={strip_count} r={r}"
                    );
                }
            }

            // Also verify gemm_q8_0_8x{8,4,2}_finite_scales bit-exact parity.
            let rows8: [&[u8]; 8] =
                std::array::from_fn(|r| &raw[r * row_bytes..(r + 1) * row_bytes]);
            let acts8: Vec<Vec<Q8_0ActBlock>> = (0..8)
                .map(|t| {
                    let t_f32 = f32::from(u8::try_from(t).unwrap_or(0));
                    act.iter()
                        .enumerate()
                        .map(|(b, ab)| Q8_0ActBlock {
                            d: ab.d * (t_f32 * 0.25 + 0.5) * if t % 2 == 0 { 1.0 } else { -1.0 },
                            qs: std::array::from_fn(|j| ab.qs[(j + b + t) % 32]),
                        })
                        .collect()
                })
                .collect();
            let refs8: [&[Q8_0ActBlock]; 8] = std::array::from_fn(|t| acts8[t].as_slice());
            let refs4: [&[Q8_0ActBlock]; 4] = std::array::from_fn(|t| acts8[t].as_slice());
            let refs2: [&[Q8_0ActBlock]; 2] = std::array::from_fn(|t| acts8[t].as_slice());

            let got8 = gemm_q8_0_8x8_finite_scales(caps, rows8, refs8);
            let got4 = gemm_q8_0_8x4_finite_scales(caps, rows8, refs4);
            let got2 = gemm_q8_0_8x2_finite_scales(caps, rows8, refs2);
            for r in 0..8 {
                for t in 0..8 {
                    let want = dot_q8_0_row(port, rows8[r], refs8[t]).to_bits();
                    assert_eq!(got8[r][t].to_bits(), want);
                    if t < 4 {
                        assert_eq!(got4[r][t].to_bits(), want);
                    }
                    if t < 2 {
                        assert_eq!(got2[r][t].to_bits(), want);
                    }
                }
            }
        }

        // Boundary lengths for dot_q8_0_16rows_finite_scales_strips:
        let mut untouched = [7.0_f32; 16];
        let valid_q8 = vec![0_u8; 16 * 2 * Q8_0_BLOCK_BYTES];
        let act2 = vec![Q8_0ActBlock::default(); 2];
        dot_q8_0_16rows_finite_scales_strips(caps, &valid_q8, 0, 0, &act2, &mut untouched);
        assert_eq!(untouched.map(f32::to_bits), [7.0_f32.to_bits(); 16]);
        dot_q8_0_16rows_finite_scales_strips(
            caps,
            &valid_q8[..valid_q8.len() - 1],
            0,
            2,
            &act2,
            &mut untouched,
        );
        assert_eq!(untouched.map(f32::to_bits), [7.0_f32.to_bits(); 16]);
        dot_q8_0_16rows_finite_scales_strips(caps, &valid_q8, 0, 2, &act2, &mut untouched[..15]);
        assert_eq!(untouched.map(f32::to_bits), [7.0_f32.to_bits(); 16]);
        let mut zero_out = [9.0_f32; 16];
        dot_q8_0_16rows_finite_scales_strips(caps, &[], 0, 2, &[], &mut zero_out);
        assert_eq!(zero_out.map(f32::to_bits), [0.0_f32.to_bits(); 16]);
    }

    #[test]
    fn repacked_q6_k_8_matches_scalar_and_raw_across_all_kernels_bit_exact_and_rejects_nonfinite() {
        let caps = Arm64QuantCaps::detect();
        let no_i8mm = Arm64QuantCaps {
            dotprod: caps.dotprod,
            i8mm: false,
        };
        let port = Arm64QuantCaps::portable();

        // Dimension & non-finite scale rejection checks.
        assert!(repack_q6_k_8rows(&[], 0, 8).is_none());
        assert!(repack_q6_k_8rows(&[], 256, 0).is_none());
        assert!(repack_q6_k_8rows(&[0_u8; 8 * Q6_K_BLOCK_BYTES], 128, 8).is_none());
        assert!(repack_q6_k_8rows(&[0_u8; 4 * Q6_K_BLOCK_BYTES], 256, 4).is_none());
        assert!(repack_q6_k_8rows(&[0_u8; 8 * Q6_K_BLOCK_BYTES - 1], 256, 8).is_none());
        for bad_bits in [0x7c00_u16, 0xfc00_u16, 0x7e00_u16, 0xffff_u16] {
            let mut bad_src = vec![0_u8; 8 * Q6_K_BLOCK_BYTES];
            let blk_off = 5 * Q6_K_BLOCK_BYTES + 208;
            bad_src[blk_off..blk_off + 2].copy_from_slice(&bad_bits.to_le_bytes());
            assert!(
                repack_q6_k_8rows(&bad_src, 256, 8).is_none(),
                "non-finite d_bits={bad_bits:#06x} must be rejected"
            );
        }

        let edge_scales: [u16; 12] = [
            0x0001, 0x8001, 0x0000, 0x8000, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x3555, 0xb666, 0x4200,
            0xc400,
        ];

        for &blocks in &[1_usize, 2, 3, 5] {
            let max_rows = 48_usize; // 6 x 8-row strips
            let in_dim = blocks * QK_K;
            let row_bytes = blocks * Q6_K_BLOCK_BYTES;
            let mut raw = vec![0_u8; max_rows * row_bytes];
            for r in 0..max_rows {
                for b in 0..blocks {
                    let off = (r * blocks + b) * Q6_K_BLOCK_BYTES;
                    for j in 0..128 {
                        raw[off + j] = u8::try_from((r * 37 + b * 19 + j * 13) % 256).unwrap_or(0);
                    }
                    for j in 0..64 {
                        raw[off + 128 + j] =
                            u8::try_from((r * 29 + b * 41 + j * 17) % 256).unwrap_or(0);
                    }
                    for j in 0..16 {
                        let s = i8::try_from(
                            i16::try_from((r * 43 + b * 23 + j * 31) % 255).unwrap_or(0) - 127,
                        )
                        .unwrap_or(0);
                        raw[off + 192 + j] = s.cast_unsigned();
                    }
                    let d_bits = edge_scales[(r * 5 + b * 7) % edge_scales.len()];
                    raw[off + 208..off + 210].copy_from_slice(&d_bits.to_le_bytes());
                }
            }

            let Some(repacked) = repack_q6_k_8rows(&raw, in_dim, max_rows) else {
                assert!(false, "repack_q6_k_8rows should accept finite scales");
                return;
            };
            assert_eq!(
                repacked.len(),
                (max_rows / 8) * blocks * REPACKED_Q6_K_8_BLOCK_BYTES
            );

            let act: Vec<Q8_KActBlock> = (0..blocks)
                .map(|b| {
                    let mut qs = [0_i8; 256];
                    for (j, slot) in qs.iter_mut().enumerate() {
                        *slot =
                            i8::try_from(i16::try_from((b * 29 + j * 17) % 253).unwrap_or(0) - 126)
                                .unwrap_or(0);
                    }
                    let mut bsums = [0_i16; 16];
                    for (g, slot) in bsums.iter_mut().enumerate() {
                        let mut sum = 0_i16;
                        for &v in &qs[g * 16..(g + 1) * 16] {
                            sum += i16::from(v);
                        }
                        *slot = sum;
                    }
                    let b_f32 = f32::from(u8::try_from(b + 1).unwrap_or(1));
                    Q8_KActBlock {
                        d: if b % 3 == 0 {
                            -0.031_25_f32
                        } else {
                            0.015_625_f32 * b_f32
                        },
                        qs,
                        bsums,
                    }
                })
                .collect();

            // 1. 8-row and 16-row SDOT strip decode (+ odd trailing strip and portable fallback)
            let scalar_bits: Vec<_> = raw
                .chunks_exact(row_bytes)
                .map(|row| dot_q6_k_row(port, row, &act).to_bits())
                .collect();
            for &(start_strip, strip_count) in &[
                (0_usize, 1_usize),
                (0, 2),
                (0, 3),
                (0, 4),
                (0, 5),
                (1, 3),
                (1, 4),
                (2, 2),
            ] {
                let total_rows = strip_count * 8;
                let mut out8_hw = vec![f32::NAN; total_rows];
                let mut out16_hw = vec![f32::NAN; total_rows];
                let mut out8_port = vec![f32::NAN; total_rows];
                let mut out16_port = vec![f32::NAN; total_rows];

                dot_repacked_q6_k_8_finite_scales_strips(
                    caps,
                    &repacked,
                    start_strip,
                    strip_count,
                    &act,
                    &mut out8_hw,
                );
                dot_repacked_q6_k_16_finite_scales_strips(
                    caps,
                    &repacked,
                    start_strip,
                    strip_count,
                    &act,
                    &mut out16_hw,
                );
                dot_repacked_q6_k_8_finite_scales_strips(
                    port,
                    &repacked,
                    start_strip,
                    strip_count,
                    &act,
                    &mut out8_port,
                );
                dot_repacked_q6_k_16_finite_scales_strips(
                    port,
                    &repacked,
                    start_strip,
                    strip_count,
                    &act,
                    &mut out16_port,
                );

                for r in 0..total_rows {
                    let want = scalar_bits[start_strip * 8 + r];
                    assert_eq!(out8_hw[r].to_bits(), want);
                    assert_eq!(out16_hw[r].to_bits(), want);
                    assert_eq!(out8_port[r].to_bits(), want);
                    assert_eq!(out16_port[r].to_bits(), want);
                }
            }

            // 2. Single-strip 8x1, 8x2, 8x4, 8x8 tiles (I8MM + non-I8MM + portable)
            let strip_bytes = blocks * REPACKED_Q6_K_8_BLOCK_BYTES;
            let strip = &repacked[strip_bytes..2 * strip_bytes];
            let rows8: [&[u8]; 8] = std::array::from_fn(|r| {
                let row_idx = 8 + r;
                &raw[row_idx * row_bytes..(row_idx + 1) * row_bytes]
            });

            let acts24: Vec<Vec<Q8_KActBlock>> = (0..24)
                .map(|t| {
                    let t_f32 = f32::from(u8::try_from(t + 1).unwrap_or(1));
                    act.iter()
                        .enumerate()
                        .map(|(b, ab)| {
                            let qs: [i8; 256] =
                                std::array::from_fn(|j| ab.qs[(j + b * 7 + t * 11) % 256]);
                            let mut bsums = [0_i16; 16];
                            for (g, slot) in bsums.iter_mut().enumerate() {
                                let mut sum = 0_i16;
                                for &v in &qs[g * 16..(g + 1) * 16] {
                                    sum += i16::from(v);
                                }
                                *slot = sum;
                            }
                            Q8_KActBlock {
                                d: ab.d
                                    * (0.25 + 0.125 * t_f32)
                                    * if t % 2 == 0 { 1.0 } else { -1.0 },
                                qs,
                                bsums,
                            }
                        })
                        .collect()
                })
                .collect();

            let refs8: [&[Q8_KActBlock]; 8] = std::array::from_fn(|t| acts24[t].as_slice());
            let refs4: [&[Q8_KActBlock]; 4] = std::array::from_fn(|t| acts24[t].as_slice());
            let refs2: [&[Q8_KActBlock]; 2] = std::array::from_fn(|t| acts24[t].as_slice());
            let scalar_gemm: [[f32; 24]; 8] =
                rows8.map(|row| std::array::from_fn(|t| dot_q6_k_row(port, row, &acts24[t])));

            for check_caps in [caps, no_i8mm, port] {
                let dot1 = dot_repacked_q6_k_8_finite_scales(check_caps, strip, refs8[0]);
                let got8 = gemm_repacked_q6_k_8_8x8_finite_scales(check_caps, strip, refs8);
                let got4 = gemm_repacked_q6_k_8_8x4_finite_scales(check_caps, strip, refs4);
                let got2 = gemm_repacked_q6_k_8_8x2_finite_scales(check_caps, strip, refs2);
                for r in 0..8 {
                    assert_eq!(dot1[r].to_bits(), scalar_gemm[r][0].to_bits());
                    for t in 0..8 {
                        let want = scalar_gemm[r][t].to_bits();
                        assert_eq!(got8[r][t].to_bits(), want);
                        if t < 4 {
                            assert_eq!(got4[r][t].to_bits(), want);
                        }
                        if t < 2 {
                            assert_eq!(got2[r][t].to_bits(), want);
                        }
                    }
                }
            }

            // 3. Batched I8MM panel GEMM (Rows, Scatter, Band with bias) vs scalar
            for panel_count in [1_usize, 2, 3] {
                let tokens = panel_count * 8;
                let flat_acts: Vec<Q8_KActBlock> = (0..tokens)
                    .flat_map(|t| acts24[t].iter().copied())
                    .collect();
                let mut panels = vec![Q8_KActPanel8::default(); panel_count * blocks];
                pack_q8_k_act_panels8(&flat_acts, blocks, panel_count, &mut panels);

                let bias = [0.25_f32, -0.5, 1.0, -0.125, 0.0, 0.75, -1.5, 0.375];
                for check_caps in [caps, no_i8mm, port] {
                    let mut out_rows = vec![f32::NAN; 8 * tokens];
                    gemm_repacked_q6_k_8_8x_panels_finite_scales(
                        check_caps,
                        strip,
                        &panels,
                        panel_count,
                        blocks,
                        &mut out_rows,
                        tokens,
                    );

                    let mut out_scatter = vec![f32::NAN; tokens * 12];
                    assert!(gemm_repacked_q6_k_8_8x_panels_finite_scales_scatter_biased(
                        check_caps,
                        strip,
                        &panels,
                        panel_count,
                        blocks,
                        &mut out_scatter,
                        12,
                        Some(bias),
                    ));

                    let mut band_buf = vec![f32::NAN; tokens * 16];
                    let Some(mut bands) =
                        split_row_major_bands(&mut band_buf, tokens, 16, &[4, 12])
                    else {
                        assert!(false, "split_row_major_bands should succeed");
                        return;
                    };
                    assert!(gemm_repacked_q6_k_8_8x_panels_finite_scales_into_band(
                        check_caps,
                        strip,
                        &panels,
                        panel_count,
                        blocks,
                        &mut bands[1],
                        2,
                        Some(bias),
                    ));

                    for t in 0..tokens {
                        for r in 0..8 {
                            let want = scalar_gemm[r][t];
                            assert_eq!(out_rows[r * tokens + t].to_bits(), want.to_bits());
                            let want_biased = (want + bias[r]).to_bits();
                            assert_eq!(out_scatter[t * 12 + r].to_bits(), want_biased);
                            assert_eq!(band_buf[t * 16 + 4 + 2 + r].to_bits(), want_biased);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q4_k_repacked16_and_finite_tails_match_scalar_bit_exact() {
        use bonsai_neon_dot::kquants::{Q4_K_BLOCK_BYTES, dot_q4_k_row, repack_q4_k_8rows};

        let caps = Arm64QuantCaps::detect();
        let no_i8mm = Arm64QuantCaps {
            dotprod: caps.dotprod,
            i8mm: false,
        };
        let port = Arm64QuantCaps::portable();
        let edge_scales: [u16; 12] = [
            0x0001, 0x8001, 0x0000, 0x8000, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x3555, 0xb666, 0x4200,
            0xc400,
        ];

        for &blocks in &[1_usize, 2, 3, 5] {
            let max_rows = 48_usize; // 6 x 8-row strips
            let in_dim = blocks * QK_K;
            let row_bytes = blocks * Q4_K_BLOCK_BYTES;
            let mut raw = vec![0_u8; max_rows * row_bytes];
            for r in 0..max_rows {
                for b in 0..blocks {
                    let off = (r * blocks + b) * Q4_K_BLOCK_BYTES;
                    let d_bits = edge_scales[(r * 5 + b * 3) % edge_scales.len()];
                    let dmin_bits = edge_scales[(r * 7 + b * 11 + 1) % edge_scales.len()];
                    raw[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                    raw[off + 2..off + 4].copy_from_slice(&dmin_bits.to_le_bytes());
                    for j in 0..12 {
                        raw[off + 4 + j] =
                            u8::try_from((r * 23 + b * 17 + j * 13) % 251).unwrap_or(0);
                    }
                    for j in 0..128 {
                        raw[off + 16 + j] =
                            u8::try_from((r * 31 + b * 19 + j * 37) % 256).unwrap_or(0);
                    }
                }
            }
            let Some(repacked) = repack_q4_k_8rows(&raw, in_dim, max_rows) else {
                assert!(false, "repack_q4_k_8rows should accept finite scales");
                return;
            };

            let act: Vec<Q8_KActBlock> = (0..blocks)
                .map(|b| {
                    let mut qs = [0_i8; 256];
                    for (j, slot) in qs.iter_mut().enumerate() {
                        *slot =
                            i8::try_from(i16::try_from((b * 19 + j * 23) % 253).unwrap_or(0) - 126)
                                .unwrap_or(0);
                    }
                    let mut bsums = [0_i16; 16];
                    for (g, slot) in bsums.iter_mut().enumerate() {
                        // Force occasional large bsum pairs so both i16 and i32 mint paths execute.
                        *slot = if b == 0 && g == 2 {
                            20_000
                        } else {
                            let mut sum = 0_i16;
                            for &v in &qs[g * 16..(g + 1) * 16] {
                                sum += i16::from(v);
                            }
                            sum
                        };
                    }
                    let b_f32 = f32::from(u8::try_from(b + 1).unwrap_or(1));
                    Q8_KActBlock {
                        d: if b % 2 == 0 {
                            -0.031_25_f32
                        } else {
                            0.015_625_f32 * b_f32
                        },
                        qs,
                        bsums,
                    }
                })
                .collect();

            let scalar_bits: Vec<_> = raw
                .chunks_exact(row_bytes)
                .map(|row| dot_q4_k_row(port, row, &act).to_bits())
                .collect();
            for &(start_strip, strip_count) in &[
                (0_usize, 1_usize),
                (0, 2),
                (0, 3),
                (0, 4),
                (0, 5),
                (1, 3),
                (1, 4),
                (2, 2),
            ] {
                let total_rows = strip_count * 8;
                let mut out16_hw = vec![f32::NAN; total_rows];
                let mut out8_hw = vec![f32::NAN; total_rows];
                let mut out16_port = vec![f32::NAN; total_rows];

                dot_q4_k_repacked16_finite_scales_strips(
                    caps,
                    &repacked,
                    start_strip,
                    strip_count,
                    &act,
                    &mut out16_hw,
                );
                dot_q4_k_repacked8_finite_scales_strips(
                    caps,
                    &repacked,
                    start_strip,
                    strip_count,
                    &act,
                    &mut out8_hw,
                );
                dot_q4_k_repacked16_finite_scales_strips(
                    port,
                    &repacked,
                    start_strip,
                    strip_count,
                    &act,
                    &mut out16_port,
                );

                for r in 0..total_rows {
                    let want = scalar_bits[start_strip * 8 + r];
                    assert_eq!(out16_hw[r].to_bits(), want);
                    assert_eq!(out8_hw[r].to_bits(), want);
                    assert_eq!(out16_port[r].to_bits(), want);
                }
            }

            let strip_bytes = blocks * Q4_K_REPACK8_BLOCK_BYTES;
            let strip = &repacked[strip_bytes..2 * strip_bytes];
            let rows8: [&[u8]; 8] = std::array::from_fn(|r| {
                let row_idx = 8 + r;
                &raw[row_idx * row_bytes..(row_idx + 1) * row_bytes]
            });
            let acts8: Vec<Vec<Q8_KActBlock>> = (0..8)
                .map(|t| {
                    let t_f32 = f32::from(u8::try_from(t + 1).unwrap_or(1));
                    act.iter()
                        .enumerate()
                        .map(|(b, ab)| Q8_KActBlock {
                            d: ab.d * (0.25 + 0.125 * t_f32) * if t % 2 == 0 { 1.0 } else { -1.0 },
                            qs: std::array::from_fn(|j| ab.qs[(j + b * 5 + t * 9) % 256]),
                            bsums: ab.bsums,
                        })
                        .collect()
                })
                .collect();
            let refs8: [&[Q8_KActBlock]; 8] = std::array::from_fn(|t| acts8[t].as_slice());
            let refs4: [&[Q8_KActBlock]; 4] = std::array::from_fn(|t| acts8[t].as_slice());
            let refs2: [&[Q8_KActBlock]; 2] = std::array::from_fn(|t| acts8[t].as_slice());
            let scalar_gemm =
                rows8.map(|row| refs8.map(|act| dot_q4_k_row(port, row, act).to_bits()));

            for check_caps in [caps, no_i8mm, port] {
                let dot1 = dot_q4_k_repacked8_finite_scales(check_caps, strip, refs8[0]);
                let got8 = gemm_q4_k_repacked8_8x8_finite_scales(check_caps, strip, refs8);
                let got4 = gemm_q4_k_repacked8_8x4_finite_scales(check_caps, strip, refs4);
                let got2 = gemm_q4_k_repacked8_8x2_finite_scales(check_caps, strip, refs2);
                for r in 0..8 {
                    assert_eq!(dot1[r].to_bits(), scalar_gemm[r][0]);
                    for t in 0..8 {
                        let want = scalar_gemm[r][t];
                        assert_eq!(got8[r][t].to_bits(), want);
                        if t < 4 {
                            assert_eq!(got4[r][t].to_bits(), want);
                        }
                        if t < 2 {
                            assert_eq!(got2[r][t].to_bits(), want);
                        }
                    }
                }
            }
        }
    }
}
