//! Qwen4 L0 基础算子封装（参数序与 Aurex/自定义内核 ABI 一致）。

use super::KernelTable;
use nihility_iq_ze::ZeError;
use nihility_iq_ze::{KArg, ZeList};

#[must_use]
pub(crate) const fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

fn to_i32(v: usize) -> Result<i32, ZeError> {
    i32::try_from(v).map_err(|_| ZeError::new(format!("值 {v} 超出 i32 范围")))
}

const fn swizzle_128x256(grid_m: usize, grid_n: usize, k: usize) -> i32 {
    if grid_m * grid_n <= 64 || grid_n < 8 {
        1
    } else if grid_m.is_multiple_of(8) {
        if k >= 4096 && grid_n.is_multiple_of(4) {
            -8
        } else {
            8
        }
    } else if grid_m.is_multiple_of(4) {
        4
    } else if grid_m.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// 追加 `BF16` GEMV 计算（支持 1..4 行权重分块）。
///
/// # Errors
/// 维度不对齐或驱动调用失败时返回错误。
#[allow(clippy::too_many_arguments, reason = "GEMV 矩阵与维度参数")]
pub fn gemv(
    list: &ZeList,
    kt: &KernelTable,
    w: usize,
    x: usize,
    y: usize,
    n: usize,
    k: usize,
    rows: usize,
) -> Result<(), ZeError> {
    if !(1..=4).contains(&rows) {
        return Err(ZeError::new(format!("gemv 行数需为 1..4，实际 {rows}")));
    }
    let key = format!("gemv_bf16_r{rows}");
    list.barrier()?;
    kt.launch(
        list,
        &key,
        u32::try_from(ceil_div(n, 16)).map_err(|_| ZeError::new("GEMV grid 溢出"))?,
        &[
            KArg::Ptr(w),
            KArg::Ptr(x),
            KArg::Ptr(y),
            KArg::I32(to_i32(n)?),
            KArg::I32(to_i32(k)?),
            KArg::I32(to_i32(rows)?),
        ],
    )?;
    list.barrier()
}

/// 追加 `BF16` XMX 矩阵乘（`C = A * B^T`）。
///
/// # Errors
/// 维度不满足对齐要求或驱动调用失败时返回错误。
#[allow(clippy::too_many_arguments, reason = "GEMM 矩阵与维度参数")]
pub fn gemm_nt(
    list: &ZeList,
    kt: &KernelTable,
    a: usize,
    w: usize,
    c: usize,
    m_pad: usize,
    n: usize,
    k: usize,
) -> Result<(), ZeError> {
    if !m_pad.is_multiple_of(128) || !n.is_multiple_of(256) || !k.is_multiple_of(64) || m_pad == 0 {
        return Err(ZeError::new(format!(
            "XMX NT GEMM 对齐不满足: M={m_pad} N={n} K={k}"
        )));
    }
    let grid_m = m_pad / 128;
    let grid_n = n / 256;
    let swz = swizzle_128x256(grid_m, grid_n, k);
    list.barrier()?;
    kt.launch(
        list,
        "gemm_nt_cab4",
        u32::try_from(grid_m * grid_n).map_err(|_| ZeError::new("GEMM grid 溢出"))?,
        &[
            KArg::Ptr(a),
            KArg::Ptr(w),
            KArg::Ptr(c),
            KArg::I32(to_i32(n)?),
            KArg::I32(to_i32(k)?),
            KArg::I32(to_i32(grid_n)?),
            KArg::I32(swz),
            KArg::F32(1.0),
        ],
    )?;
    list.barrier()
}

#[allow(clippy::too_many_arguments, reason = "分组 GEMM 矩阵与维度参数")]
const fn use_grouped_large(total_tokens: usize, num_experts: usize, n: usize, k: usize) -> bool {
    if total_tokens < num_experts * 96 || n < 256 || !k.is_multiple_of(32) {
        return false;
    }
    if num_experts > 0
        && total_tokens.is_multiple_of(num_experts * 64)
        && !total_tokens.is_multiple_of(num_experts * 128)
    {
        return false;
    }
    true
}

/// 追加分组专家矩阵乘（自动选择大/小分组内核）。
///
/// # Errors
/// 维度非法或驱动调用失败时返回错误。
#[allow(clippy::too_many_arguments, reason = "分组 GEMM 张量与形状参数")]
pub fn grouped_gemm(
    list: &ZeList,
    kt: &KernelTable,
    a: usize,
    w: usize,
    offsets: usize,
    c: usize,
    num_experts: usize,
    total_tokens: usize,
    n: usize,
    k: usize,
) -> Result<(), ZeError> {
    if total_tokens == 0 || num_experts == 0 {
        return Ok(());
    }
    let large = use_grouped_large(total_tokens, num_experts, n, k);
    let (key, grid_n, max_m_tiles) = if large {
        (
            "grouped_gemm_l_nt_bf16",
            ceil_div(n, 256),
            total_tokens / 128 + num_experts,
        )
    } else {
        (
            "grouped_gemm_s_nt_bf16",
            ceil_div(n, 128),
            total_tokens / 64 + num_experts,
        )
    };
    list.barrier()?;
    kt.launch(
        list,
        key,
        u32::try_from(max_m_tiles * grid_n).map_err(|_| ZeError::new("分组 GEMM grid 溢出"))?,
        &[
            KArg::Ptr(a),
            KArg::Ptr(w),
            KArg::Ptr(offsets),
            KArg::Ptr(c),
            KArg::I32(to_i32(num_experts)?),
            KArg::I32(to_i32(total_tokens)?),
            KArg::I32(to_i32(n)?),
            KArg::I32(to_i32(k)?),
        ],
    )?;
    list.barrier()
}

/// 追加分组专家 `SwiGLU` 矩阵乘。
///
/// # Errors
/// 维度非法或驱动调用失败时返回错误。
#[allow(clippy::too_many_arguments, reason = "分组 SwiGLU GEMM 张量与形状参数")]
pub fn grouped_swiglu_gemm(
    list: &ZeList,
    kt: &KernelTable,
    a: usize,
    w: usize,
    offsets: usize,
    out: usize,
    num_experts: usize,
    total_tokens: usize,
    inter: usize,
    k: usize,
) -> Result<(), ZeError> {
    if total_tokens == 0 || num_experts == 0 {
        return Ok(());
    }
    let large = total_tokens >= num_experts * 96
        && inter >= 128
        && inter.is_multiple_of(128)
        && k.is_multiple_of(32);
    let (key, grid_n, max_m_tiles) = if large {
        (
            "grouped_swiglu_l_nt",
            inter / 128,
            total_tokens / 128 + num_experts,
        )
    } else {
        (
            "grouped_swiglu_s_nt",
            ceil_div(inter, 64),
            total_tokens / 64 + num_experts,
        )
    };
    list.barrier()?;
    kt.launch(
        list,
        key,
        u32::try_from(max_m_tiles * grid_n).map_err(|_| ZeError::new("SwiGLU GEMM grid 溢出"))?,
        &[
            KArg::Ptr(a),
            KArg::Ptr(w),
            KArg::Ptr(offsets),
            KArg::Ptr(out),
            KArg::I32(to_i32(num_experts)?),
            KArg::I32(to_i32(total_tokens)?),
            KArg::I32(to_i32(inter)?),
            KArg::I32(to_i32(k)?),
        ],
    )?;
    list.barrier()
}

/// 追加超连接分组归一化算子。
///
/// # Errors
/// 参数溢出或驱动调用失败时返回错误。
#[allow(clippy::too_many_arguments, reason = "HC 归一化融合算子参数")]
pub fn hc_norm(
    list: &ZeList,
    kt: &KernelTable,
    h: usize,
    y: usize,
    inj: usize,
    norm_w: usize,
    out_n: usize,
    rows: usize,
    hidden: usize,
    hc_groups: usize,
    eps: f32,
    plus_one: bool,
) -> Result<(), ZeError> {
    kt.launch(
        list,
        "hc_norm",
        u32::try_from(rows * hc_groups).map_err(|_| ZeError::new("HC grid 溢出"))?,
        &[
            KArg::Ptr(h),
            KArg::Ptr(y),
            KArg::Ptr(inj),
            KArg::Ptr(norm_w),
            KArg::Ptr(out_n),
            KArg::F32(eps),
            KArg::I32(to_i32(hc_groups)?),
            KArg::I32(to_i32(hidden)?),
            KArg::I32(i32::from(plus_one)),
        ],
    )?;
    list.barrier()
}

/// 追加专家输出按路由权重归约与共享专家合并。
///
/// # Errors
/// 参数溢出或驱动调用失败时返回错误。
#[allow(clippy::too_many_arguments, reason = "MoE 归约缓冲参数")]
pub fn moe_reduce_gather(
    list: &ZeList,
    kt: &KernelTable,
    down: usize,
    row_map: usize,
    weights: usize,
    out: usize,
    tokens: usize,
    sg_stride: usize,
    shared_out: usize,
    shared_gate: usize,
    hidden: usize,
    top_k: usize,
) -> Result<(), ZeError> {
    kt.launch(
        list,
        "niq_moe_red",
        u32::try_from(ceil_div(tokens * hidden, 64))
            .map_err(|_| ZeError::new("MoE 归约 grid 溢出"))?,
        &[
            KArg::Ptr(down),
            KArg::Ptr(row_map),
            KArg::Ptr(weights),
            KArg::Ptr(out),
            KArg::I32(to_i32(tokens)?),
            KArg::I32(to_i32(top_k)?),
            KArg::I32(to_i32(hidden)?),
            KArg::I32(to_i32(sg_stride)?),
            KArg::Ptr(shared_out),
            KArg::Ptr(shared_gate),
        ],
    )?;
    list.barrier()
}
