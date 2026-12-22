//! 批量预填充核心算子封装（HC 归一化/混合/合并与 GDN 批量递推）。

use super::ops::{Ops, bits, ceil_div, u32_usize};
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;

fn wgs(n: usize) -> Result<(u32, u32, u32), EngineError> {
    Ok((ceil_div(u32_usize(n)?, 256), 1, 1))
}

impl Ops {
    /// 批量分组 RMSNorm（每组一个 workgroup）。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量归一化参数")]
    pub fn rmsnorm_b(
        &self,
        batch: &mut GpuBatch,
        x: &wgpu::Buffer,
        x_off: usize,
        gamma: &wgpu::Buffer,
        g_off: usize,
        g_stride: usize,
        y: &wgpu::Buffer,
        y_off: usize,
        group_size: usize,
        groups_per_tok: usize,
        t_len: usize,
        eps: f32,
        l2_sum: bool,
        use_w: bool,
        x_stride: usize,
        y_stride: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "rmsnorm_b", None)?;
        let params = [
            u32_usize(group_size)?,
            u32_usize(groups_per_tok)?,
            u32_usize(t_len)?,
            u32_usize(g_stride)?,
            u32_usize(x_off)?,
            u32_usize(y_off)?,
            u32_usize(g_off)?,
            0,
            bits(eps),
            0,
            0,
            0,
            u32::from(l2_sum),
            u32::from(use_w),
            u32_usize(x_stride)?,
            u32_usize(y_stride)?,
        ];
        batch.add(
            &pipe,
            &[(1, x), (2, gamma), (3, y)],
            &params,
            (u32_usize(groups_per_tok * t_len)?, 1, 1),
        )
    }

    /// HC 批量混合与注入系数提取。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "HC 混合参数")]
    pub fn hc_mix_b(
        &self,
        batch: &mut GpuBatch,
        xn: &wgpu::Buffer,
        gate: &wgpu::Buffer,
        mixed: &wgpu::Buffer,
        inject: &wgpu::Buffer,
        lo_inj: &wgpu::Buffer,
        hidden: usize,
        hc: usize,
        t_len: usize,
        low_rank: usize,
        has_inject: bool,
        lo_stride: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "hc_mix_b", None)?;
        let params = [
            u32_usize(hidden)?,
            u32_usize(hc)?,
            u32_usize(t_len)?,
            u32_usize(low_rank)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            u32::from(has_inject),
            u32_usize(lo_stride)?,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, xn), (2, gate), (3, mixed), (4, inject), (5, lo_inj)],
            &params,
            wgs(hidden * t_len)?,
        )
    }

    /// HC 残差回注合并（单路注意力输出）。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量算子封装参数")]
    pub fn hc_combine_b(
        &self,
        batch: &mut GpuBatch,
        res_hc: &wgpu::Buffer,
        block_out: &wgpu::Buffer,
        inject: &wgpu::Buffer,
        hidden: usize,
        hc: usize,
        t_len: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "hc_combine_b", None)?;
        let params = [
            u32_usize(hidden)?,
            u32_usize(hc)?,
            u32_usize(t_len)?,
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
        batch.add(
            &pipe,
            &[(1, res_hc), (2, block_out), (3, inject)],
            &params,
            wgs(hidden * hc * t_len)?,
        )
    }

    /// HC 残差回注合并（共享加路由专家两路）。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量算子封装参数")]
    pub fn moe_combine_b(
        &self,
        batch: &mut GpuBatch,
        res_hc: &wgpu::Buffer,
        shared: &wgpu::Buffer,
        routed: &wgpu::Buffer,
        inject: &wgpu::Buffer,
        hidden: usize,
        hc: usize,
        t_len: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "moe_combine_b", None)?;
        let params = [
            u32_usize(hidden)?,
            u32_usize(hc)?,
            u32_usize(t_len)?,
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
        batch.add(
            &pipe,
            &[(1, res_hc), (2, shared), (3, routed), (4, inject)],
            &params,
            wgs(hidden * hc * t_len)?,
        )
    }

    /// 批量按 token 行拷贝。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量拷贝参数")]
    pub fn copy_rows_b(
        &self,
        batch: &mut GpuBatch,
        src: &wgpu::Buffer,
        src_off: usize,
        dst: &wgpu::Buffer,
        dst_off: usize,
        count: usize,
        t_len: usize,
        src_stride: usize,
        dst_stride: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "copy_rows_b", None)?;
        let params = [
            u32_usize(count)?,
            u32_usize(t_len)?,
            0,
            0,
            u32_usize(src_off)?,
            u32_usize(dst_off)?,
            0,
            0,
            0,
            0,
            0,
            0,
            u32_usize(src_stride)?,
            u32_usize(dst_stride)?,
            0,
            0,
        ];
        batch.add(&pipe, &[(1, src), (2, dst)], &params, wgs(count * t_len)?)
    }

    /// 批量原地 RoPE（位置按 token 递增）。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量 RoPE 参数")]
    pub fn rope_b(
        &self,
        batch: &mut GpuBatch,
        x: &wgpu::Buffer,
        x_off: usize,
        head_dim: usize,
        heads_per_tok: usize,
        t_len: usize,
        base_pos: u32,
        rope_dim: usize,
        pos_step: u32,
        theta: f32,
        x_stride: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "rope_b", None)?;
        let params = [
            u32_usize(head_dim)?,
            u32_usize(heads_per_tok)?,
            u32_usize(t_len)?,
            base_pos,
            u32_usize(x_off)?,
            0,
            0,
            0,
            bits(theta),
            0,
            0,
            0,
            u32_usize(rope_dim)?,
            u32_usize(x_stride)?,
            pos_step,
            0,
        ];
        let total = heads_per_tok * t_len * (rope_dim / 2);
        batch.add(
            &pipe,
            &[(1, x)],
            &params,
            (ceil_div(u32_usize(total)?, 64), 1, 1),
        )
    }

    /// GDN 批量因果卷积输出（不更新状态）。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量算子封装参数")]
    pub fn gdn_conv_b(
        &self,
        batch: &mut GpuBatch,
        qkv: &wgpu::Buffer,
        conv_w: &wgpu::Buffer,
        state: &wgpu::Buffer,
        out: &wgpu::Buffer,
        channels: usize,
        t_len: usize,
        in_stride: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "gdn_conv_b", None)?;
        let params = [
            u32_usize(channels)?,
            u32_usize(t_len)?,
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
            u32_usize(in_stride)?,
            0,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, qkv), (2, conv_w), (3, state), (4, out)],
            &params,
            wgs(channels * t_len)?,
        )
    }

    /// GDN 卷积状态更新到块尾。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量算子封装参数")]
    pub fn gdn_conv_state_b(
        &self,
        batch: &mut GpuBatch,
        qkv: &wgpu::Buffer,
        state: &wgpu::Buffer,
        channels: usize,
        t_len: usize,
        in_stride: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "gdn_conv_state_b", None)?;
        let params = [
            u32_usize(channels)?,
            u32_usize(t_len)?,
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
            u32_usize(in_stride)?,
            0,
            0,
            0,
        ];
        batch.add(&pipe, &[(1, qkv), (3, state)], &params, wgs(channels)?)
    }

    /// GDN 批量 beta 与衰减系数。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量算子封装参数")]
    pub fn gdn_bg_b(
        &self,
        batch: &mut GpuBatch,
        ba: &wgpu::Buffer,
        ssm_a: &wgpu::Buffer,
        dt_bias: &wgpu::Buffer,
        bg_out: &wgpu::Buffer,
        t_len: usize,
        ba_stride: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "gdn_bg_b", None)?;
        let params = [
            u32_usize(t_len)?,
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
            u32_usize(ba_stride)?,
            0,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, ba), (2, ssm_a), (3, dt_bias), (4, bg_out)],
            &params,
            (u32_usize(t_len)?, 1, 1),
        )
    }

    /// GDN 块内持久状态递推扫描。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "递推扫描参数")]
    pub fn gdn_delta_b(
        &self,
        batch: &mut GpuBatch,
        state: &wgpu::Buffer,
        q_l2: &wgpu::Buffer,
        k_l2: &wgpu::Buffer,
        conv_out: &wgpu::Buffer,
        bg: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_v_heads: usize,
        n_k_heads: usize,
        t_len: usize,
        qk_stride: usize,
        v_off_in_tok: usize,
        conv_stride: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_core", "gdn_delta_b", None)?;
        let params = [
            u32_usize(n_v_heads)?,
            u32_usize(t_len)?,
            0,
            0,
            0,
            0,
            0,
            0,
            bits(1.0 / (128.0f32).sqrt()),
            0,
            0,
            0,
            u32_usize(n_k_heads)?,
            u32_usize(qk_stride)?,
            u32_usize(v_off_in_tok)?,
            u32_usize(conv_stride)?,
        ];
        batch.add(
            &pipe,
            &[
                (1, state),
                (2, q_l2),
                (3, k_l2),
                (4, conv_out),
                (5, bg),
                (6, out),
            ],
            &params,
            (u32_usize(n_v_heads)?, 1, 1),
        )
    }
}
