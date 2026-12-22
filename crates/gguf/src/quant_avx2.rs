//! AVX2/FMA 量化行点积加速（支持 `Q8_0`、`Q4_K`、`Q5_K`）。

#![allow(unsafe_code, reason = "使用 AVX2 与 FMA 内建函数加速矩阵向量点积")]
#![allow(
    unsafe_op_in_unsafe_fn,
    reason = "函数均限定在 AVX2/FMA target_feature 内由上层统一封装调用"
)]

use crate::format::TensorType;
use half::f16;
use std::arch::x86_64::{
    __m256, __m256i, _mm_add_ps, _mm_cvtsi64_si128, _mm_cvtss_f32, _mm_hadd_ps, _mm_srli_si128,
    _mm256_add_epi8, _mm256_and_si256, _mm256_castps256_ps128, _mm256_castsi256_si128,
    _mm256_cmpeq_epi8, _mm256_cvtepi8_epi32, _mm256_cvtepi32_ps, _mm256_cvtepu8_epi32,
    _mm256_extractf128_ps, _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_fmsub_ps,
    _mm256_loadu_ps, _mm256_loadu_si256, _mm256_mul_ps, _mm256_or_si256, _mm256_set1_epi8,
    _mm256_set1_ps, _mm256_setzero_ps, _mm256_slli_epi16, _mm256_srli_epi16, _mm256_sub_ps,
};

#[inline]
fn f16_at(b: &[u8]) -> f32 {
    let bits = u16::from_le_bytes([b[0], b[1]]);
    f16::from_bits(bits).to_f32()
}

#[inline]
const fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

#[inline(always)]
unsafe fn vec32_u8_to_ps(v: __m256i) -> [__m256; 4] {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let b0 = _mm256_cvtepu8_epi32(lo);
    let b1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo));
    let b2 = _mm256_cvtepu8_epi32(hi);
    let b3 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi));
    [
        _mm256_cvtepi32_ps(b0),
        _mm256_cvtepi32_ps(b1),
        _mm256_cvtepi32_ps(b2),
        _mm256_cvtepi32_ps(b3),
    ]
}

#[inline(always)]
unsafe fn hsum256(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let s2 = _mm_hadd_ps(s, s);
    let s3 = _mm_hadd_ps(s2, s2);
    _mm_cvtss_f32(s3)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q8_0_row_dot(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / 32;
    let mut acc = _mm256_setzero_ps();
    for b in 0..n_blocks {
        let bb = row.as_ptr().add(b * 34);
        let d = _mm256_set1_ps(f16_at(std::slice::from_raw_parts(bb, 2)));
        let q0 = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(
            bb.add(2) as *const i64
        )));
        let q1 = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(
            bb.add(10) as *const i64
        )));
        let q2 = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(
            bb.add(18) as *const i64
        )));
        let q3 = _mm256_cvtepi8_epi32(_mm_cvtsi64_si128(std::ptr::read_unaligned(
            bb.add(26) as *const i64
        )));
        let x0 = _mm256_loadu_ps(x.as_ptr().add(b * 32));
        let x1 = _mm256_loadu_ps(x.as_ptr().add(b * 32 + 8));
        let x2 = _mm256_loadu_ps(x.as_ptr().add(b * 32 + 16));
        let x3 = _mm256_loadu_ps(x.as_ptr().add(b * 32 + 24));
        acc = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(q0)), x0, acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(q1)), x1, acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(q2)), x2, acc);
        acc = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_cvtepi32_ps(q3)), x3, acc);
    }
    hsum256(acc)
}

#[inline(always)]
unsafe fn qk_sub32_fma(
    qv: __m256i,
    qh_or_zero: Option<__m256i>,
    qh_mask_byte: u8,
    dsc: f32,
    mm: f32,
    xp: *const f32,
    acc: &mut __m256,
) {
    let base_q = if let Some(qhv) = qh_or_zero {
        let bit = _mm256_set1_epi8(qh_mask_byte as i8);
        let sel = _mm256_cmpeq_epi8(_mm256_and_si256(qhv, bit), bit);
        let hi = _mm256_and_si256(sel, _mm256_set1_epi8(16));
        _mm256_add_epi8(qv, hi)
    } else {
        qv
    };
    let qs = vec32_u8_to_ps(base_q);
    let dsv = _mm256_set1_ps(dsc);
    let mmv = _mm256_set1_ps(mm);
    let x0 = _mm256_loadu_ps(xp);
    let x1 = _mm256_loadu_ps(xp.add(8));
    let x2 = _mm256_loadu_ps(xp.add(16));
    let x3 = _mm256_loadu_ps(xp.add(24));
    *acc = _mm256_fmadd_ps(_mm256_fmsub_ps(qs[0], dsv, mmv), x0, *acc);
    *acc = _mm256_fmadd_ps(_mm256_fmsub_ps(qs[1], dsv, mmv), x1, *acc);
    *acc = _mm256_fmadd_ps(_mm256_fmsub_ps(qs[2], dsv, mmv), x2, *acc);
    *acc = _mm256_fmadd_ps(_mm256_fmsub_ps(qs[3], dsv, mmv), x3, *acc);
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q4k_row_dot(row: &[u8], x: &[f32]) -> f32 {
    let n_super = x.len() / 256;
    let mask0f = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    for s in 0..n_super {
        let bb = row.as_ptr().add(s * 144);
        let d = f16_at(std::slice::from_raw_parts(bb, 2));
        let dmin = f16_at(std::slice::from_raw_parts(bb.add(2), 2));
        let sc_ptr = bb.add(4);
        let scales = std::slice::from_raw_parts(sc_ptr, 12);
        for g in 0..4usize {
            let qlv = _mm256_loadu_si256(bb.add(16 + g * 32) as *const __m256i);
            let lo = _mm256_and_si256(qlv, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qlv), mask0f);
            let (s1, m1) = scale_min_k4(2 * g, scales);
            let (s2, m2) = scale_min_k4(2 * g + 1, scales);
            let xbase = x.as_ptr().add(s * 256 + g * 64);
            qk_sub32_fma(
                lo,
                None,
                0,
                d * f32::from(s1),
                dmin * f32::from(m1),
                xbase,
                &mut acc,
            );
            qk_sub32_fma(
                hi,
                None,
                0,
                d * f32::from(s2),
                dmin * f32::from(m2),
                xbase.add(32),
                &mut acc,
            );
        }
    }
    hsum256(acc)
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q5k_row_dot(row: &[u8], x: &[f32]) -> f32 {
    let n_super = x.len() / 256;
    let mask0f = _mm256_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    for s in 0..n_super {
        let bb = row.as_ptr().add(s * 176);
        let d = f16_at(std::slice::from_raw_parts(bb, 2));
        let dmin = f16_at(std::slice::from_raw_parts(bb.add(2), 2));
        let scales = std::slice::from_raw_parts(bb.add(4), 12);
        let qhv = _mm256_loadu_si256(bb.add(16) as *const __m256i);
        for g in 0..4usize {
            let qlv = _mm256_loadu_si256(bb.add(48 + g * 32) as *const __m256i);
            let lo = _mm256_and_si256(qlv, mask0f);
            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(qlv), mask0f);
            let (s1, m1) = scale_min_k4(2 * g, scales);
            let (s2, m2) = scale_min_k4(2 * g + 1, scales);
            let xbase = x.as_ptr().add(s * 256 + g * 64);
            let b1 = 1u8 << (2 * g);
            let b2 = 1u8 << (2 * g + 1);
            qk_sub32_fma(
                lo,
                Some(qhv),
                b1,
                d * f32::from(s1),
                dmin * f32::from(m1),
                xbase,
                &mut acc,
            );
            qk_sub32_fma(
                hi,
                Some(qhv),
                b2,
                d * f32::from(s2),
                dmin * f32::from(m2),
                xbase.add(32),
                &mut acc,
            );
        }
    }
    hsum256(acc)
}

fn row_dot_dispatch(dtype: TensorType, row: &[u8], x: &[f32]) -> f32 {
    unsafe {
        match dtype {
            TensorType::Q8_0 => q8_0_row_dot(row, x),
            TensorType::Q4K => q4k_row_dot(row, x),
            TensorType::Q5K => q5k_row_dot(row, x),
            TensorType::Q6K => q6k_row_dot_avx(row, x),
            _ => 0.0,
        }
    }
}

/// 使用 AVX2/FMA 计算矩阵向量乘；不支持的格式或无指令集时返回 `false`。
pub fn matmul_vec(
    dtype: TensorType,
    weight: &[u8],
    ne0: usize,
    rows: usize,
    row_bytes: usize,
    x: &[f32],
    out: &mut [f32],
) -> bool {
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return false;
    }
    if !matches!(
        dtype,
        TensorType::Q8_0 | TensorType::Q4K | TensorType::Q5K | TensorType::Q6K
    ) {
        return false;
    }
    if weight.len() < row_bytes * rows || x.len() < ne0 || out.len() < rows {
        return false;
    }
    for (r, o) in out[..rows].iter_mut().enumerate() {
        let row = &weight[r * row_bytes..(r + 1) * row_bytes];
        *o = row_dot_dispatch(dtype, row, x);
    }
    true
}

#[inline(always)]
unsafe fn q6k_sub32_w(bb: *const u8, sub: usize) -> [__m256; 4] {
    let half = sub >> 2;
    let quarter = sub & 3;
    let ql_idx = half * 64 + (quarter & 1) * 32;
    let h_off = half * 32;
    let qlv = _mm256_loadu_si256(bb.add(ql_idx) as *const __m256i);
    let mask0f = _mm256_set1_epi8(0x0F);
    let low4 = if quarter >= 2 {
        _mm256_and_si256(_mm256_srli_epi16::<4>(qlv), mask0f)
    } else {
        _mm256_and_si256(qlv, mask0f)
    };
    let qhv = _mm256_loadu_si256(bb.add(128 + h_off) as *const __m256i);
    let m3 = _mm256_set1_epi8(3);
    let hi2 = match quarter {
        0 => _mm256_and_si256(qhv, m3),
        1 => _mm256_and_si256(_mm256_srli_epi16::<2>(qhv), m3),
        2 => _mm256_and_si256(_mm256_srli_epi16::<4>(qhv), m3),
        _ => _mm256_and_si256(_mm256_srli_epi16::<6>(qhv), m3),
    };
    let hi4 = _mm256_slli_epi16::<4>(hi2);
    let q_comb = _mm256_or_si256(low4, hi4);
    let qs = vec32_u8_to_ps(q_comb);
    let d = f16_at(std::slice::from_raw_parts(bb.add(208), 2));
    let sc_base = bb.add(192 + half * 8 + 2 * quarter);
    let s0 = f32::from(i8::from_le_bytes([*sc_base]));
    let s1 = f32::from(i8::from_le_bytes([*sc_base.add(1)]));
    let dv0 = _mm256_set1_ps(d * s0);
    let dv1 = _mm256_set1_ps(d * s1);
    let c32 = _mm256_set1_ps(32.0);
    [
        _mm256_mul_ps(_mm256_sub_ps(qs[0], c32), dv0),
        _mm256_mul_ps(_mm256_sub_ps(qs[1], c32), dv0),
        _mm256_mul_ps(_mm256_sub_ps(qs[2], c32), dv1),
        _mm256_mul_ps(_mm256_sub_ps(qs[3], c32), dv1),
    ]
}

#[inline(always)]
unsafe fn qk_sub32_w(row_ptr: *const u8, sub: usize, dtype: TensorType) -> [__m256; 4] {
    if dtype == TensorType::Q6K {
        let bb = row_ptr.add((sub >> 3) * 210);
        return q6k_sub32_w(bb, sub & 7);
    }
    let is_q5 = dtype == TensorType::Q5K;
    let blk = sub >> 3;
    let sb = sub & 7;
    let g = sb >> 1;
    let high_run = (sb & 1) != 0;
    let mut bb = row_ptr.add(blk * 176);
    let mut ql_off = 48;
    if !is_q5 {
        bb = row_ptr.add(blk * 144);
        ql_off = 16;
    }
    let d = f16_at(std::slice::from_raw_parts(bb, 2));
    let dmin = f16_at(std::slice::from_raw_parts(bb.add(2), 2));
    let scales = std::slice::from_raw_parts(bb.add(4), 12);
    let (sc, mn) = scale_min_k4(sb, scales);
    let dsv = _mm256_set1_ps(d * f32::from(sc));
    let mmv = _mm256_set1_ps(dmin * f32::from(mn));
    let ql = bb.add(ql_off + g * 32);
    let qlv = _mm256_loadu_si256(ql as *const __m256i);
    let mask0f = _mm256_set1_epi8(0x0F);
    let nib = if high_run {
        _mm256_and_si256(_mm256_srli_epi16::<4>(qlv), mask0f)
    } else {
        _mm256_and_si256(qlv, mask0f)
    };
    let qv = if is_q5 {
        let qhv = _mm256_loadu_si256(bb.add(16) as *const __m256i);
        let bit = _mm256_set1_epi8(i8::from_le_bytes([1u8 << sb]));
        let sel = _mm256_cmpeq_epi8(_mm256_and_si256(qhv, bit), bit);
        let hi = _mm256_and_si256(sel, _mm256_set1_epi8(16));
        _mm256_add_epi8(nib, hi)
    } else {
        nib
    };
    let qs = vec32_u8_to_ps(qv);
    [
        _mm256_fmsub_ps(qs[0], dsv, mmv),
        _mm256_fmsub_ps(qs[1], dsv, mmv),
        _mm256_fmsub_ps(qs[2], dsv, mmv),
        _mm256_fmsub_ps(qs[3], dsv, mmv),
    ]
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments, reason = "行内矩阵乘参数")]
unsafe fn mm_row_into(
    row_ptr: *const u8,
    ne0: usize,
    x_pad: *const f32,
    n_tok: usize,
    out_base: *mut f32,
    r: usize,
    rows: usize,
    dtype: TensorType,
) {
    let n_sub = ne0 / 32;
    let mut tt = 0;
    while tt < n_tok {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut a4 = _mm256_setzero_ps();
        let mut a5 = _mm256_setzero_ps();
        let mut a6 = _mm256_setzero_ps();
        let mut a7 = _mm256_setzero_ps();
        for sub in 0..n_sub {
            let w = qk_sub32_w(row_ptr, sub, dtype);
            let xb = x_pad.add(tt * ne0 + sub * 32);
            a0 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xb), a0);
            a0 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xb.add(8)), a0);
            a0 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xb.add(16)), a0);
            a0 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xb.add(24)), a0);
            a1 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xb.add(ne0)), a1);
            a1 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xb.add(ne0 + 8)), a1);
            a1 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xb.add(ne0 + 16)), a1);
            a1 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xb.add(ne0 + 24)), a1);
            a2 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xb.add(2 * ne0)), a2);
            a2 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xb.add(2 * ne0 + 8)), a2);
            a2 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xb.add(2 * ne0 + 16)), a2);
            a2 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xb.add(2 * ne0 + 24)), a2);
            a3 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xb.add(3 * ne0)), a3);
            a3 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xb.add(3 * ne0 + 8)), a3);
            a3 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xb.add(3 * ne0 + 16)), a3);
            a3 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xb.add(3 * ne0 + 24)), a3);
            a4 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xb.add(4 * ne0)), a4);
            a4 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xb.add(4 * ne0 + 8)), a4);
            a4 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xb.add(4 * ne0 + 16)), a4);
            a4 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xb.add(4 * ne0 + 24)), a4);
            a5 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xb.add(5 * ne0)), a5);
            a5 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xb.add(5 * ne0 + 8)), a5);
            a5 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xb.add(5 * ne0 + 16)), a5);
            a5 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xb.add(5 * ne0 + 24)), a5);
            a6 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xb.add(6 * ne0)), a6);
            a6 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xb.add(6 * ne0 + 8)), a6);
            a6 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xb.add(6 * ne0 + 16)), a6);
            a6 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xb.add(6 * ne0 + 24)), a6);
            a7 = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xb.add(7 * ne0)), a7);
            a7 = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xb.add(7 * ne0 + 8)), a7);
            a7 = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xb.add(7 * ne0 + 16)), a7);
            a7 = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xb.add(7 * ne0 + 24)), a7);
        }
        let vals = [a0, a1, a2, a3, a4, a5, a6, a7];
        let rem = (n_tok - tt).min(8);
        for (u, v) in vals.iter().take(rem).enumerate() {
            out_base.add((tt + u) * rows + r).write(hsum256(*v));
        }
        tt += 8;
    }
}

/// 多 token 矩阵乘（8 token 块权重驻留），不支持时返回 `false`。
#[allow(clippy::too_many_arguments, reason = "矩阵乘形状与缓冲参数")]
pub fn matmul_multi(
    dtype: TensorType,
    weight: &[u8],
    ne0: usize,
    rows: usize,
    row_bytes: usize,
    x: &[f32],
    n_tok: usize,
    out: &mut [f32],
) -> bool {
    if !matches!(dtype, TensorType::Q4K | TensorType::Q5K | TensorType::Q6K)
        || !ne0.is_multiple_of(256)
    {
        return false;
    }
    if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
        return false;
    }
    if weight.len() < row_bytes * rows || x.len() < n_tok * ne0 || out.len() < n_tok * rows {
        return false;
    }
    let n_pad = n_tok.div_ceil(8) * 8;
    let mut xp = vec![0.0f32; n_pad * ne0];
    xp[..n_tok * ne0].copy_from_slice(&x[..n_tok * ne0]);
    for r in 0..rows {
        let row = &weight[r * row_bytes..(r + 1) * row_bytes];
        unsafe {
            mm_row_into(
                row.as_ptr(),
                ne0,
                xp.as_ptr(),
                n_tok,
                out.as_mut_ptr(),
                r,
                rows,
                dtype,
            );
        }
    }
    true
}

#[target_feature(enable = "avx2,fma")]
unsafe fn q6k_row_dot_avx(row: &[u8], x: &[f32]) -> f32 {
    let n_sub = x.len() / 32;
    let mut acc = _mm256_setzero_ps();
    for sub in 0..n_sub {
        let bb = row.as_ptr().add((sub >> 3) * 210);
        let w = q6k_sub32_w(bb, sub & 7);
        let xp = x.as_ptr().add(sub * 32);
        acc = _mm256_fmadd_ps(w[0], _mm256_loadu_ps(xp), acc);
        acc = _mm256_fmadd_ps(w[1], _mm256_loadu_ps(xp.add(8)), acc);
        acc = _mm256_fmadd_ps(w[2], _mm256_loadu_ps(xp.add(16)), acc);
        acc = _mm256_fmadd_ps(w[3], _mm256_loadu_ps(xp.add(24)), acc);
    }
    hsum256(acc)
}
