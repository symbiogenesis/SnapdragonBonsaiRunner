//! Shared production primitives with the pinned speech arithmetic order.
//!
//! Codec dot products retain their separate reduction order in `codec`.
#![expect(
    clippy::redundant_pub_crate,
    reason = "Numerical helpers are shared only within this private speech crate module."
)]

use fearless_simd::{f32x4, prelude::*};

#[inline]
pub(super) fn usize_to_f32(n: usize) -> f32 {
    u16::try_from(n).map_or_else(
        |_| {
            let hi = u16::try_from(n >> 16).unwrap_or(u16::MAX);
            let lo = u16::try_from(n & 0xFFFF).unwrap_or(0);
            f32::from(hi).mul_add(65_536.0_f32, f32::from(lo))
        },
        f32::from,
    )
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
pub(super) fn f32_dot_simd<S: Simd>(simd: S, a: &[f32], b: &[f32]) -> f32 {
    let (a_chunks, a_tail) = a.as_chunks::<4>();
    let (b_chunks, b_tail) = b.as_chunks::<4>();
    let mut acc0 = f32x4::splat(simd, 0.0_f32);
    let mut acc1 = f32x4::splat(simd, 0.0_f32);
    let (a_pairs, a_rem) = a_chunks.as_chunks::<2>();
    let (b_pairs, b_rem) = b_chunks.as_chunks::<2>();
    for (ap, bp) in a_pairs.iter().zip(b_pairs.iter()) {
        let a0 = f32x4::from_slice(simd, &ap[0]);
        let b0 = f32x4::from_slice(simd, &bp[0]);
        let a1 = f32x4::from_slice(simd, &ap[1]);
        let b1 = f32x4::from_slice(simd, &bp[1]);
        acc0 = a0.mul_add(b0, acc0);
        acc1 = a1.mul_add(b1, acc1);
    }
    for (ac, bc) in a_rem.iter().zip(b_rem.iter()) {
        let av = f32x4::from_slice(simd, ac);
        let bv = f32x4::from_slice(simd, bc);
        acc0 = av.mul_add(bv, acc0);
    }
    let mut total = reduce_dot_lanes(acc0 + acc1);
    for (&av, &bv) in a_tail.iter().zip(b_tail.iter()) {
        total = av.mul_add(bv, total);
    }
    total
}

#[inline]
fn reduce_dot_lanes<S: Simd>(sum: f32x4<S>) -> f32 {
    let mut lanes = [0.0_f32; 4];
    sum.store_slice(&mut lanes);
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

#[expect(
    clippy::inline_always,
    reason = "The attention dispatch supplies the SIMD target features."
)]
#[inline(always)]
pub(super) fn f32_dot_pair_simd<S: Simd>(simd: S, q: [&[f32]; 2], k: &[f32]) -> [f32; 2] {
    let (q0_chunks, q0_tail) = q[0].as_chunks::<8>();
    let (q1_chunks, q1_tail) = q[1].as_chunks::<8>();
    let (k_chunks, k_tail) = k.as_chunks::<8>();
    let zero = f32x4::splat(simd, 0.0);
    let mut first = [zero; 2];
    let mut second = [zero; 2];
    for ((q0, q1), key) in q0_chunks.iter().zip(q1_chunks).zip(k_chunks) {
        let k0 = f32x4::from_slice(simd, &key[..4]);
        let k1 = f32x4::from_slice(simd, &key[4..]);
        first[0] = f32x4::from_slice(simd, &q0[..4]).mul_add(k0, first[0]);
        first[1] = f32x4::from_slice(simd, &q1[..4]).mul_add(k0, first[1]);
        second[0] = f32x4::from_slice(simd, &q0[4..]).mul_add(k1, second[0]);
        second[1] = f32x4::from_slice(simd, &q1[4..]).mul_add(k1, second[1]);
    }
    let (q0_vector, q0_tail) = q0_tail.as_chunks::<4>();
    let (q1_vector, q1_tail) = q1_tail.as_chunks::<4>();
    let (k_vector, k_tail) = k_tail.as_chunks::<4>();
    if let (Some(q0), Some(q1), Some(key)) =
        (q0_vector.first(), q1_vector.first(), k_vector.first())
    {
        let key = f32x4::from_slice(simd, key);
        first[0] = f32x4::from_slice(simd, q0).mul_add(key, first[0]);
        first[1] = f32x4::from_slice(simd, q1).mul_add(key, first[1]);
    }
    let mut totals = [
        reduce_dot_lanes(first[0] + second[0]),
        reduce_dot_lanes(first[1] + second[1]),
    ];
    for ((&q0, &q1), &key) in q0_tail.iter().zip(q1_tail).zip(k_tail) {
        totals[0] = q0.mul_add(key, totals[0]);
        totals[1] = q1.mul_add(key, totals[1]);
    }
    totals
}

#[expect(
    clippy::inline_always,
    reason = "fearless_simd dispatch! requires inline(always) to inherit target_feature attributes."
)]
#[inline(always)]
pub(super) fn axpy_simd<S: Simd>(simd: S, scale: f32, x: &[f32], dst: &mut [f32]) {
    let w_v = f32x4::splat(simd, scale);
    let (x_chunks, x_tail) = x.as_chunks::<4>();
    let (dst_chunks, dst_tail) = dst.as_chunks_mut::<4>();
    for (xc, dc) in x_chunks.iter().zip(dst_chunks.iter_mut()) {
        let xv = f32x4::from_slice(simd, xc);
        let dv = f32x4::from_slice(simd, dc);
        w_v.mul_add(xv, dv).store_slice(dc);
    }
    for (&xi, di) in x_tail.iter().zip(dst_tail.iter_mut()) {
        *di = scale.mul_add(xi, *di);
    }
}

#[expect(
    clippy::inline_always,
    reason = "The attention dispatch supplies the SIMD target features."
)]
#[inline(always)]
pub(super) fn axpy_pair_simd<S: Simd>(simd: S, scales: [f32; 2], x: &[f32], dst: [&mut [f32]; 2]) {
    let [dst0, dst1] = dst;
    let [w0, w1] = scales.map(|w| f32x4::splat(simd, w));
    let (x_chunks, x_tail) = x.as_chunks::<4>();
    let (dst0_chunks, dst0_tail) = dst0.as_chunks_mut::<4>();
    let (dst1_chunks, dst1_tail) = dst1.as_chunks_mut::<4>();
    for ((x, dst0), dst1) in x_chunks.iter().zip(dst0_chunks).zip(dst1_chunks) {
        let x = f32x4::from_slice(simd, x);
        w0.mul_add(x, f32x4::from_slice(simd, dst0))
            .store_slice(dst0);
        w1.mul_add(x, f32x4::from_slice(simd, dst1))
            .store_slice(dst1);
    }
    for ((&x, dst0), dst1) in x_tail.iter().zip(dst0_tail).zip(dst1_tail) {
        *dst0 = scales[0].mul_add(x, *dst0);
        *dst1 = scales[1].mul_add(x, *dst1);
    }
}

#[cfg(test)]
mod tests {
    use super::{axpy_pair_simd, axpy_simd, f32_dot_pair_simd, f32_dot_simd};
    use fearless_simd::{Level, dispatch};

    #[test]
    fn shared_dot_preserves_two_accumulators_lane_reduction_and_fused_tail() {
        let level = Level::new();
        // 2^24 + 1 rounds down before the independent -2^24 accumulator
        // joins it. A single accumulator would retain the final 1 instead.
        let rows: &[(&[f32], &[f32], f32)] = &[
            (&[], &[], 0.0),
            (
                &[
                    16_777_216.0,
                    0.0,
                    0.0,
                    0.0,
                    -16_777_216.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    0.25,
                ],
                &[1.0; 13],
                0.25,
            ),
            // Adjacent lane pairs round separately before their sums join.
            (&[16_777_216.0, 1.0, -16_777_216.0, 1.0], &[1.0; 4], 1.0),
            // (1+2^-23)*(1-2^-23)-1 is exactly -2^-46 with FMA.
            (
                &[1.0, 0.0, 0.0, 0.0, f32::from_bits(0x3f80_0001)],
                &[-1.0, 0.0, 0.0, 0.0, f32::from_bits(0x3f7f_fffe)],
                f32::from_bits(0xa880_0000),
            ),
        ];
        for &(left, right, expected) in rows {
            let actual = dispatch!(level, simd => f32_dot_simd(simd, left, right));
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn shared_axpy_preserves_fused_rounding_in_vector_lanes_and_scalar_tail() {
        let level = Level::new();
        let scale = f32::from_bits(0x3f80_0001);
        let input = [f32::from_bits(0x3f7f_fffe); 5];
        let mut output = [-1.0; 5];
        dispatch!(level, simd => axpy_simd(simd, scale, &input, &mut output));
        assert_eq!(output.map(f32::to_bits), [0xa880_0000; 5]);
    }

    #[test]
    fn paired_attention_keeps_independent_dot_and_value_bits() {
        let level = Level::new();
        let q0 = std::array::from_fn::<_, 129, _>(|i| {
            [16_777_216.0, -0.0, 1.0, -1.0, -16_777_216.0][i % 5]
        });
        let q1 = std::array::from_fn::<_, 129, _>(|i| {
            [0.25, f32::from_bits(0x3f80_0001), -2.0, 4.0][i % 4]
        });
        let key =
            std::array::from_fn::<_, 129, _>(|i| [1.0, -2.0, f32::from_bits(0x3f7f_fffe)][i % 3]);
        dispatch!(level, simd => {
            for width in [0, 1, 3, 4, 5, 7, 8, 9, 12, 13, 128, 129] {
                let queries = [&q0[..width], &q1[..width]];
                let key = &key[..width];
                let want = queries.map(|q| f32_dot_simd(simd, q, key).to_bits());
                assert_eq!(f32_dot_pair_simd(simd, queries, key).map(f32::to_bits), want);

                let weights = [f32::from_bits(0x3f80_0001), -0.75];
                let mut want0 = [-1.0; 129];
                let mut want1 = [0.25; 129];
                let mut got0 = want0;
                let mut got1 = want1;
                axpy_simd(simd, weights[0], key, &mut want0[..width]);
                axpy_simd(simd, weights[1], key, &mut want1[..width]);
                axpy_pair_simd(simd, weights, key, [&mut got0[..width], &mut got1[..width]]);
                assert_eq!(got0.map(f32::to_bits), want0.map(f32::to_bits));
                assert_eq!(got1.map(f32::to_bits), want1.map(f32::to_bits));
            }
        });
    }
}
