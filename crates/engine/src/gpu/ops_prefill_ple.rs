//! 批量预填充的 PLE 算子封装。

use super::ops::{Ops, bits, ceil_div, u32_usize};
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;

fn wgs(n: usize) -> Result<(u32, u32, u32), EngineError> {
    Ok((ceil_div(u32_usize(n)?, 256), 1, 1))
}

impl Ops {
    /// PLE 批量解包。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "PLE 批量算子参数")]
    pub fn ple_unpack_b(
        &self,
        batch: &mut GpuBatch,
        packed: &wgpu::Buffer,
        out: &wgpu::Buffer,
        emb_per_tok: usize,
        t_len: usize,
        row_bytes: usize,
        row_dim: usize,
        bytes_per_tok: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_ple", "ple_unpack_b", None)?;
        let params = [
            u32_usize(emb_per_tok)?,
            u32_usize(t_len)?,
            0,
            u32_usize(bytes_per_tok)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            u32_usize(row_bytes)?,
            u32_usize(row_dim)?,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(0, packed), (1, out)],
            &params,
            wgs(emb_per_tok * t_len)?,
        )
    }
    /// PLE 批量门控。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "PLE 批量算子参数")]
    pub fn ple_gate_b(
        &self,
        batch: &mut GpuBatch,
        key_n: &wgpu::Buffer,
        q_n: &wgpu::Buffer,
        value: &wgpu::Buffer,
        gated: &wgpu::Buffer,
        hidden: usize,
        hc: usize,
        t_len: usize,
        scale: f32,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_ple", "ple_gate_b", None)?;
        let params = [
            u32_usize(hidden)?,
            u32_usize(hc)?,
            u32_usize(t_len)?,
            0,
            0,
            0,
            0,
            0,
            bits(scale),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, key_n), (2, q_n), (3, value), (4, gated)],
            &params,
            (u32_usize(t_len * hc)?, 1, 1),
        )
    }
    /// PLE 批量膨胀卷积输出。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "PLE 批量算子参数")]
    pub fn ple_conv_b(
        &self,
        batch: &mut GpuBatch,
        gn: &wgpu::Buffer,
        conv_w: &wgpu::Buffer,
        state: &wgpu::Buffer,
        out: &wgpu::Buffer,
        channels: usize,
        t_len: usize,
        hist_slots: usize,
        dilation: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_ple", "ple_conv_b", None)?;
        let params = [
            u32_usize(channels)?,
            u32_usize(t_len)?,
            0,
            u32_usize(hist_slots)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            u32_usize(dilation)?,
            0,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, gn), (2, conv_w), (3, state), (4, out)],
            &params,
            wgs(channels * t_len)?,
        )
    }
    /// PLE 卷积状态平移。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "PLE 批量算子参数")]
    pub fn ple_conv_state_b(
        &self,
        batch: &mut GpuBatch,
        gn: &wgpu::Buffer,
        state: &wgpu::Buffer,
        channels: usize,
        t_len: usize,
        hist_slots: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_ple", "ple_conv_state_b", None)?;
        let params = [
            u32_usize(channels)?,
            u32_usize(t_len)?,
            0,
            u32_usize(hist_slots)?,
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
        ];
        batch.add(&pipe, &[(1, gn), (3, state)], &params, wgs(channels)?)
    }
    /// 三路向量相加到第一路。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "PLE 批量算子参数")]
    pub fn add3_b(
        &self,
        batch: &mut GpuBatch,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        c: &wgpu::Buffer,
        total: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_ple", "add3_b", None)?;
        let params = [
            u32_usize(total)?,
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
            0,
        ];
        batch.add(&pipe, &[(1, a), (2, b), (3, c)], &params, wgs(total)?)
    }
}
