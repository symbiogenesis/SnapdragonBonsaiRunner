//! GGML weight block decoding shared by offline speech editing and native ASR.

use bonsai_ternary::unpack_q4_k_scale_min;

fn half_scale(bytes: &[u8]) -> f32 {
    bonsai_ternary::half_to_float(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Decodes one GGML `Q4_K` block in canonical coordinate order.
pub fn decode_q4_k_block(block: &[u8; 144], dst_block: &mut [f32; 256]) {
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
        let dst_lo = &mut dst_block[chunk_idx * 64..chunk_idx * 64 + 32];
        for (dst, &q) in dst_lo.iter_mut().zip(q_chunk) {
            *dst = sc_lo * f32::from(q & 0x0f) - min_lo;
        }
        let dst_hi = &mut dst_block[chunk_idx * 64 + 32..chunk_idx * 64 + 64];
        for (dst, &q) in dst_hi.iter_mut().zip(q_chunk) {
            *dst = sc_hi * f32::from(q >> 4) - min_hi;
        }
    }
}

/// Decodes one GGML `Q6_K` block in canonical coordinate order.
pub fn decode_q6_k_block(block: &[u8; 210], dst_block: &mut [f32; 256]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = half_scale(&block[208..210]);
    for n128 in 0..2 {
        let ql_s = &ql[n128 * 64..];
        let qh_s = &qh[n128 * 32..];
        let sc_s = &scales[n128 * 8..];
        let dst_s = &mut dst_block[n128 * 128..];
        for l in 0..32 {
            let is = l / 16;
            let ql0 = ql_s[l];
            let ql1 = ql_s[l + 32];
            let qh_v = qh_s[l];
            let q1 = i16::from((ql0 & 0x0f) | ((qh_v & 3) << 4)) - 32;
            let q2 = i16::from((ql1 & 0x0f) | (((qh_v >> 2) & 3) << 4)) - 32;
            let q3 = i16::from((ql0 >> 4) | (((qh_v >> 4) & 3) << 4)) - 32;
            let q4 = i16::from((ql1 >> 4) | (((qh_v >> 6) & 3) << 4)) - 32;
            dst_s[l] = (d * f32::from(sc_s[is].cast_signed())) * f32::from(q1);
            dst_s[l + 32] = (d * f32::from(sc_s[is + 2].cast_signed())) * f32::from(q2);
            dst_s[l + 64] = (d * f32::from(sc_s[is + 4].cast_signed())) * f32::from(q3);
            dst_s[l + 96] = (d * f32::from(sc_s[is + 6].cast_signed())) * f32::from(q4);
        }
    }
}
