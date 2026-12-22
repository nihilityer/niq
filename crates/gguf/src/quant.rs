//! 量化块反量化与点积。

use crate::error::GgufError;
use crate::format::TensorType;
use half::f16;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// BF16 位模式转浮点。
#[inline]
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
const fn u16_at(b: &[u8], idx: usize) -> u16 {
    u16::from_le_bytes([b[idx], b[idx + 1]])
}

#[inline]
fn f16_at(b: &[u8], idx: usize) -> f32 {
    f16::from_bits(u16_at(b, idx)).to_f32()
}

#[inline]
fn sign_f32(b: u8) -> f32 {
    if b >= 128 {
        f32::from(b) - 256.0
    } else {
        f32::from(b)
    }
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

/// 反量化一段连续数据为 f32。
///
/// # Errors
/// 数据长度与元素数不匹配时返回错误。
pub fn dequantize(
    dtype: TensorType,
    data: &[u8],
    n_elems: usize,
    out: &mut [f32],
) -> Result<(), GgufError> {
    if out.len() < n_elems {
        return Err(GgufError::new("输出缓冲区长度不足"));
    }
    let block_elems = dtype.block_elems();
    if !n_elems.is_multiple_of(block_elems) {
        return Err(GgufError::new("元素数不能被量化块整除"));
    }
    let n_blocks = n_elems / block_elems;
    let block_bytes = dtype.block_bytes();
    if data.len() < n_blocks * block_bytes {
        return Err(GgufError::new("输入字节数不足"));
    }
    for b in 0..n_blocks {
        let src = &data[b * block_bytes..(b + 1) * block_bytes];
        let dst = &mut out[b * block_elems..(b + 1) * block_elems];
        dequantize_block(dtype, src, dst);
    }
    Ok(())
}

/// 反量化单块。
///
/// # Panics
/// 切片长度小于该格式块长时越界。
#[inline]
#[allow(clippy::missing_panics_doc, reason = "内部调用已校验长度")]
pub fn dequantize_block(dtype: TensorType, block: &[u8], out: &mut [f32]) {
    match dtype {
        TensorType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes([
                    block[i * 4],
                    block[i * 4 + 1],
                    block[i * 4 + 2],
                    block[i * 4 + 3],
                ]);
            }
        }
        TensorType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f16_at(block, i * 2);
            }
        }
        TensorType::Bf16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16_to_f32(u16_at(block, i * 2));
            }
        }
        TensorType::Q8_0 => {
            let d = f16_at(block, 0);
            for j in 0..32 {
                out[j] = d * f32::from(i8::from_le_bytes([block[2 + j]]));
            }
        }
        TensorType::Iq4Nl => {
            let d = f16_at(block, 0);
            for j in 0..16 {
                let q = block[2 + j];
                out[j] = d * f32::from(KVALUES_IQ4NL[usize::from(q & 0xF)]);
                out[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
            }
        }
        TensorType::Q4K => dequant_q4k(block, out),
        TensorType::Q5K => dequant_q5k(block, out),
        TensorType::Q6K => dequant_q6k(block, out),
    }
}

#[inline]
fn dequant_q4k(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let dmin = f16_at(block, 2);
    let scales = &block[4..16];
    let qs = &block[16..144];
    let mut y = 0usize;
    for j in (0..256).step_by(64) {
        let (sc1, m1) = scale_min_k4(j / 32, scales);
        let (sc2, m2) = scale_min_k4(j / 32 + 1, scales);
        let d1 = d * f32::from(sc1);
        let mm1 = dmin * f32::from(m1);
        let d2 = d * f32::from(sc2);
        let mm2 = dmin * f32::from(m2);
        let base = (j / 64) * 32;
        for l in 0..32 {
            out[y] = d1 * f32::from(qs[base + l] & 0xF) - mm1;
            y += 1;
        }
        for l in 0..32 {
            out[y] = d2 * f32::from(qs[base + l] >> 4) - mm2;
            y += 1;
        }
    }
}

#[inline]
fn dequant_q5k(block: &[u8], out: &mut [f32]) {
    let d = f16_at(block, 0);
    let dmin = f16_at(block, 2);
    let scales = &block[4..16];
    let qh = &block[16..48];
    let ql = &block[48..176];
    let mut y = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for j in (0..256).step_by(64) {
        let (sc1, m1) = scale_min_k4(j / 32, scales);
        let (sc2, m2) = scale_min_k4(j / 32 + 1, scales);
        let d1 = d * f32::from(sc1);
        let mm1 = dmin * f32::from(m1);
        let d2 = d * f32::from(sc2);
        let mm2 = dmin * f32::from(m2);
        let base = (j / 64) * 32;
        for l in 0..32 {
            let hi = if qh[l] & u1 != 0 { 16u8 } else { 0u8 };
            out[y] = d1 * f32::from((ql[base + l] & 0xF) + hi) - mm1;
            y += 1;
        }
        for l in 0..32 {
            let hi = if qh[l] & u2 != 0 { 16u8 } else { 0u8 };
            out[y] = d2 * f32::from((ql[base + l] >> 4) + hi) - mm2;
            y += 1;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

#[inline]
fn dequant_q6k(block: &[u8], out: &mut [f32]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let sc = &block[192..208];
    let d = f16_at(block, 208);
    for n in (0..256).step_by(128) {
        let off = n / 2;
        let hoff = n / 4;
        let soff = n / 16;
        for l in 0..32 {
            let is = l / 16;
            let b1 = (ql[off + l] & 0xF) | ((qh[hoff + l] & 3) << 4);
            let b2 = (ql[off + l + 32] & 0xF) | (((qh[hoff + l] >> 2) & 3) << 4);
            let b3 = (ql[off + l] >> 4) | (((qh[hoff + l] >> 4) & 3) << 4);
            let b4 = (ql[off + l + 32] >> 4) | (((qh[hoff + l] >> 6) & 3) << 4);
            let s1 = sign_f32(sc[soff + is]);
            let s2 = sign_f32(sc[soff + is + 2]);
            let s3 = sign_f32(sc[soff + is + 4]);
            let s4 = sign_f32(sc[soff + is + 6]);
            let q1 = f32::from(b1) - 32.0;
            let q2 = f32::from(b2) - 32.0;
            let q3 = f32::from(b3) - 32.0;
            let q4 = f32::from(b4) - 32.0;
            out[n + l] = d * s1 * q1;
            out[n + l + 32] = d * s2 * q2;
            out[n + l + 64] = d * s3 * q3;
            out[n + l + 96] = d * s4 * q4;
        }
    }
}

/// 单行量化权重与 f32 向量的点积。
///
/// # Errors
/// 权重长度与 `ne0` 不匹配时返回错误。
pub fn dot_row(dtype: TensorType, row: &[u8], ne0: usize, x: &[f32]) -> Result<f32, GgufError> {
    if x.len() < ne0 {
        return Err(GgufError::new("点积输入长度不足"));
    }
    let block_bytes = dtype.block_bytes();
    let block_elems = dtype.block_elems();
    let n_blocks = ne0 / block_elems;
    if !ne0.is_multiple_of(block_elems) || row.len() < n_blocks * block_bytes {
        return Err(GgufError::new("点积行字节数不匹配"));
    }
    let mut acc8 = [0.0f32; 8];
    let group_elems = if block_elems >= 256 { 256 } else { 32 };
    let n_groups = ne0 / group_elems;
    let mut tmp = [0.0f32; 256];
    for g in 0..n_groups {
        let e0 = g * group_elems;
        let b0 = e0 / block_elems * block_bytes;
        let nb = group_elems / block_elems;
        for b in 0..nb {
            let blk = &row[b0 + b * block_bytes..b0 + (b + 1) * block_bytes];
            let dst = &mut tmp[b * block_elems..(b + 1) * block_elems];
            dequantize_block(dtype, blk, dst);
        }
        let xs = &x[e0..e0 + group_elems];
        let ds = &tmp[..group_elems];
        for c in 0..(group_elems / 8) {
            let base = c * 8;
            for lane in 0..8 {
                acc8[lane] += ds[base + lane] * xs[base + lane];
            }
        }
    }
    Ok(acc8.iter().sum())
}

/// CPU 矩阵向量乘 `y = W * x`。
///
/// # Errors
/// 形状或长度不匹配时返回错误。
pub fn matmul_vec(
    dtype: TensorType,
    weight: &[u8],
    ne0: usize,
    rows: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), GgufError> {
    if out.len() < rows {
        return Err(GgufError::new("输出向量长度不足"));
    }
    let row_bytes =
        dtype.row_bytes(u64::try_from(ne0).map_err(|_| GgufError::new("ne0 转换失败"))?)?;
    let row_bytes = usize::try_from(row_bytes).map_err(|_| GgufError::new("行字节数转换失败"))?;
    if weight.len() < row_bytes * rows {
        return Err(GgufError::new("权重矩阵字节数不足"));
    }
    if crate::quant_avx2::matmul_vec(dtype, weight, ne0, rows, row_bytes, x, out) {
        return Ok(());
    }
    for r in 0..rows {
        let row = &weight[r * row_bytes..(r + 1) * row_bytes];
        out[r] = dot_row(dtype, row, ne0, x)?;
    }
    Ok(())
}

/// 多 token 矩阵乘 `Y = X @ W^T`（`x` 为 `n_tok * ne0`，`out` 为 `n_tok * rows`）。
///
/// # Errors
/// 形状或长度不匹配时返回错误。
pub fn matmul_multi(
    dtype: TensorType,
    weight: &[u8],
    ne0: usize,
    rows: usize,
    x: &[f32],
    n_tok: usize,
    out: &mut [f32],
) -> Result<(), GgufError> {
    let row_bytes = usize::try_from(
        dtype.row_bytes(u64::try_from(ne0).map_err(|_| GgufError::new("ne0 转换失败"))?)?,
    )
    .map_err(|_| GgufError::new("行字节数转换失败"))?;
    if weight.len() < row_bytes * rows || x.len() < n_tok * ne0 || out.len() < n_tok * rows {
        return Err(GgufError::new("多 token 矩阵乘缓冲长度不足"));
    }
    if crate::quant_avx2::matmul_multi(dtype, weight, ne0, rows, row_bytes, x, n_tok, out) {
        return Ok(());
    }
    for t in 0..n_tok {
        let xt = &x[t * ne0..(t + 1) * ne0];
        let yt = &mut out[t * rows..(t + 1) * rows];
        for r in 0..rows {
            let row = &weight[r * row_bytes..(r + 1) * row_bytes];
            yt[r] = dot_row(dtype, row, ne0, xt)?;
        }
    }
    Ok(())
}
