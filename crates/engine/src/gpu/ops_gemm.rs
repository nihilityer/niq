//! 批量量化矩阵乘（GEMM）算子封装。

use super::ops::{DEQ_WGSL, Ops, PRELUDE, bits, ceil_div, u32_usize};
use super::ops_model::{cd, u32v};
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use nihility_iq_gguf::format::TensorType;
use std::sync::Arc;

impl Ops {
    fn gemm_specialized(&self, code: u32) -> Result<Arc<wgpu::ComputePipeline>, EngineError> {
        let id = 0x3000 + u64::from(code);
        let body = include_str!("../../shaders/gemm.wgsl");
        let src = format!("{PRELUDE}\nconst DTYPE: u32 = {code}u;\n{DEQ_WGSL}\n{body}");
        self.custom_pipe(id, &format!("gemm_dt_{code}"), &src, "main")
    }

    /// 批量量化矩阵乘 `Y[T, N] = X[T, K] @ W[N, K]^T`（可选输入门控与输出尾端激活）。
    ///
    /// `in_mode`：0 普通，1 `x*sigmoid(aux)`，2 `silu(x)*aux`；`epi_mode` 为 1 时乘 `epi_s` 并对前 `epi_n` 列做 `SiLU`。
    ///
    /// # Errors
    /// 维度转换或 GPU 分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量 GEMM 参数")]
    pub fn gemm(
        &self,
        batch: &mut GpuBatch,
        dtype: TensorType,
        weight: &wgpu::Buffer,
        w_byte_off: usize,
        x: &wgpu::Buffer,
        x_off: usize,
        x_token_stride: usize,
        y: &wgpu::Buffer,
        y_off: usize,
        ne0: usize,
        n_rows: usize,
        n_tokens: usize,
        aux: &wgpu::Buffer,
        aux_off: usize,
        aux_token_stride: usize,
        in_mode: u32,
        epi_mode: u32,
        epi_s: f32,
        epi_n: usize,
    ) -> Result<(), EngineError> {
        if !ne0.is_multiple_of(32) {
            return Err(EngineError::new("批量 GEMM 的 ne0 必须是 32 的倍数"));
        }
        let code = match dtype {
            TensorType::F32 => 0u32,
            TensorType::F16 => 1,
            TensorType::Q8_0 => 8,
            TensorType::Q4K => 12,
            TensorType::Q5K => 13,
            TensorType::Q6K => 14,
            TensorType::Iq4Nl => 20,
            TensorType::Bf16 => 30,
        };
        let pipe = self.gemm_specialized(code)?;
        let params = [
            u32_usize(ne0)?,
            u32_usize(n_rows)?,
            u32_usize(n_tokens)?,
            u32_usize(epi_n)?,
            u32_usize(w_byte_off)?,
            u32_usize(x_off)?,
            u32_usize(y_off)?,
            u32_usize(aux_off)?,
            bits(epi_s),
            0,
            0,
            0,
            in_mode,
            epi_mode,
            u32_usize(x_token_stride)?,
            u32_usize(aux_token_stride)?,
        ];
        batch.add(
            &pipe,
            &[(0, weight), (1, x), (2, y), (3, aux)],
            &params,
            (
                ceil_div(u32_usize(n_rows)?, 64),
                ceil_div(u32_usize(n_tokens)?, 64),
                1,
            ),
        )
    }
}

impl Ops {
    /// 按槽位偏移表批量计算多个热专家的矩阵乘（`Q4_K`/`Q5_K` 专用）。
    ///
    /// # Errors
    /// 格式不支持或 GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量专家矩阵参数")]
    pub fn moe_gemv(
        &self,
        batch: &mut GpuBatch,
        dtype: nihility_iq_gguf::format::TensorType,
        pools: &[&wgpu::Buffer],
        x: &wgpu::Buffer,
        y: &wgpu::Buffer,
        slots_buf: &wgpu::Buffer,
        rows_per_exp: usize,
        n_hits: usize,
        row_stride: usize,
        ne0: usize,
        x_stride: usize,
        mat_off: usize,
        x_off: usize,
        y_off: usize,
        slots_off: usize,
    ) -> Result<(), EngineError> {
        if n_hits == 0 {
            return Ok(());
        }
        if pools.len() > 4
            || (dtype != nihility_iq_gguf::format::TensorType::Q4K
                && dtype != nihility_iq_gguf::format::TensorType::Q5K)
        {
            return Err(EngineError::new("moe_gemv 参数超出范围"));
        }
        let dt_code = match dtype {
            nihility_iq_gguf::format::TensorType::Q4K => 12u32,
            nihility_iq_gguf::format::TensorType::Q5K => 13u32,
            _ => 0,
        };
        let extra = dt_code.to_string();
        let pipe = self.pipe("moe", "moe_gemv", Some(&extra))?;
        let mut params = [0u32; 16];
        params[0] = u32v(rows_per_exp)?;
        params[1] = u32v(n_hits)?;
        params[2] = u32v(row_stride)?;
        params[3] = u32v(x_stride)?;
        params[4] = u32v(x_off)?;
        params[5] = u32v(y_off)?;
        params[6] = u32v(mat_off)?;
        params[12] = u32v(ne0)?;
        params[14] = u32v(slots_off)?;
        let dummy: &wgpu::Buffer = &self.ctx.dummy_buf;
        let p0 = pools.first().copied().unwrap_or(dummy);
        let p1 = pools.get(1).copied().unwrap_or(dummy);
        let p2 = pools.get(2).copied().unwrap_or(dummy);
        let p3 = pools.get(3).copied().unwrap_or(dummy);
        batch.add(
            &pipe,
            &[
                (0, p0),
                (1, x),
                (2, y),
                (3, slots_buf),
                (4, p1),
                (5, p2),
                (6, p3),
            ],
            &params,
            (cd(n_hits * rows_per_exp, 16), 1, 1),
        )
    }

    /// 三路 `MoE` 结果合并并直接完成残差回注。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "三路合并参数")]
    pub fn sum3_combine(
        &self,
        batch: &mut GpuBatch,
        res_hc: &wgpu::Buffer,
        shared: &wgpu::Buffer,
        hot: &wgpu::Buffer,
        cold: &wgpu::Buffer,
        inject: &wgpu::Buffer,
        hidden: usize,
        hc: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("moe", "sum3_combine", None)?;
        let params = Self::p_simple(&[
            u32v(hidden)?,
            u32v(hc)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]);
        batch.add(
            &pipe,
            &[(1, res_hc), (2, shared), (3, hot), (4, cold), (5, inject)],
            &params,
            (cd(hidden * hc, 256), 1, 1),
        )
    }
}
