//! 模型专用算子封装（HC、GDN、PLE 与专家归约）。

use super::ops::Ops;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;

pub(super) fn u32v(v: usize) -> Result<u32, EngineError> {
    u32::try_from(v).map_err(|_| EngineError::new("算子参数超出 u32"))
}

pub(super) fn cd(n: usize, d: usize) -> u32 {
    u32::try_from(n.div_ceil(d)).unwrap_or(u32::MAX)
}

pub(super) const fn bits_f(v: f32) -> u32 {
    v.to_bits()
}

impl Ops {
    pub(super) fn p_simple(vals: &[u32]) -> [u32; 16] {
        let mut p = [0u32; 16];
        for (i, v) in vals.iter().enumerate().take(16) {
            p[i] = *v;
        }
        p
    }

    /// HC 混合：输出均值混合向量与原始注入系数。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "HC 参数")]
    pub fn hc_mix(
        &self,
        batch: &mut GpuBatch,
        xn: &wgpu::Buffer,
        gate: &wgpu::Buffer,
        lo_inj: &wgpu::Buffer,
        mixed: &wgpu::Buffer,
        inject: &wgpu::Buffer,
        hidden: usize,
        hc: usize,
        low_rank: usize,
        has_inject: bool,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("vec", "hc_mix", None)?;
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
            u32::from(has_inject),
            u32v(low_rank)?,
            0,
            0,
        ]);
        let bufs: [(u32, &wgpu::Buffer); 5] =
            [(1, xn), (2, gate), (3, mixed), (4, lo_inj), (5, inject)];
        batch.add(&pipe, &bufs, &params, (cd(hidden, 256), 1, 1))
    }

    /// HC 残差合并。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn hc_combine(
        &self,
        batch: &mut GpuBatch,
        res_hc: &wgpu::Buffer,
        block_out: &wgpu::Buffer,
        inject: &wgpu::Buffer,
        hidden: usize,
        hc: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("vec", "hc_combine", None)?;
        let params = Self::p_simple(&[u32v(hidden)?, u32v(hc)?, 0, 0, 0, 0, 0, 0]);
        batch.add(
            &pipe,
            &[(1, res_hc), (2, block_out), (3, inject)],
            &params,
            (cd(hidden * hc, 256), 1, 1),
        )
    }

    /// 拆分按头交错存储的查询与门控。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn unpack_qg(
        &self,
        batch: &mut GpuBatch,
        src: &wgpu::Buffer,
        q_out: &wgpu::Buffer,
        g_out: &wgpu::Buffer,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("vec", "unpack_qg", None)?;
        let params = Self::p_simple(&[
            u32v(n_heads * head_dim)?,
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
            u32v(head_dim)?,
            0,
            0,
        ]);
        batch.add(
            &pipe,
            &[(1, src), (2, q_out), (3, g_out)],
            &params,
            (cd(n_heads * head_dim, 256), 1, 1),
        )
    }

    /// GDN 因果深度卷积单步。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn gdn_conv(
        &self,
        batch: &mut GpuBatch,
        qkv_in: &wgpu::Buffer,
        conv_w: &wgpu::Buffer,
        state: &wgpu::Buffer,
        out: &wgpu::Buffer,
        channels: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("gdn", "conv_step", None)?;
        let params = Self::p_simple(&[u32v(channels)?, 0, 0, 0, 0, 0, 0, 0]);
        batch.add(
            &pipe,
            &[(1, qkv_in), (2, conv_w), (3, state), (4, out)],
            &params,
            (cd(channels, 256), 1, 1),
        )
    }

    /// GDN 门控衰减系数计算。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn gdn_bg(
        &self,
        batch: &mut GpuBatch,
        ba: &wgpu::Buffer,
        ssm_a: &wgpu::Buffer,
        dt_bias: &wgpu::Buffer,
        bg_out: &wgpu::Buffer,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("gdn", "bg_step", None)?;
        let mut params = [0u32; 16];
        params[5] = 32;
        batch.add(
            &pipe,
            &[(1, ba), (2, ssm_a), (3, dt_bias), (4, bg_out)],
            &params,
            (1, 1, 1),
        )
    }

    /// GDN 状态递推单步。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "递推参数")]
    pub fn gdn_delta(
        &self,
        batch: &mut GpuBatch,
        state: &wgpu::Buffer,
        q: &wgpu::Buffer,
        k: &wgpu::Buffer,
        v: &wgpu::Buffer,
        bg: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_v_heads: usize,
        n_k_heads: usize,
        v_off: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("gdn", "delta_step", None)?;
        let params = Self::p_simple(&[
            u32v(n_v_heads)?,
            0,
            0,
            0,
            0,
            0,
            0,
            u32v(v_off)?,
            bits_f(1.0 / (128.0f32).sqrt()),
            0,
            0,
            0,
            0,
            u32v(n_k_heads)?,
            0,
            0,
        ]);
        batch.add(
            &pipe,
            &[(1, state), (2, q), (3, k), (4, v), (5, bg), (6, out)],
            &params,
            (u32v(n_v_heads)?, 1, 1),
        )
    }

    /// PLE 打包行解包为浮点向量。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "解包参数")]
    pub fn ple_unpack(
        &self,
        batch: &mut GpuBatch,
        packed: &wgpu::Buffer,
        out: &wgpu::Buffer,
        out_off: usize,
        total_elems: usize,
        row_bytes: usize,
        row_dim: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("ple", "unpack", None)?;
        let params = Self::p_simple(&[
            u32v(total_elems)?,
            0,
            0,
            0,
            0,
            u32v(out_off)?,
            0,
            0,
            0,
            0,
            0,
            0,
            u32v(row_bytes)?,
            u32v(row_dim)?,
            0,
            0,
        ]);
        batch.add(
            &pipe,
            &[(0, packed), (1, out)],
            &params,
            (cd(total_elems, 256), 1, 1),
        )
    }

    /// PLE 门控系数与值广播计算。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "门控参数")]
    pub fn ple_gate(
        &self,
        batch: &mut GpuBatch,
        key_n: &wgpu::Buffer,
        q_n: &wgpu::Buffer,
        value: &wgpu::Buffer,
        gated: &wgpu::Buffer,
        hidden: usize,
        hc: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("ple", "gate", None)?;
        let params = Self::p_simple(&[
            u32v(hidden)?,
            u32v(hc)?,
            0,
            0,
            0,
            0,
            0,
            0,
            bits_f(1.0 / (hidden as f32).sqrt()),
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
            &[(1, key_n), (2, q_n), (3, value), (4, gated)],
            &params,
            (u32v(hc)?, 1, 1),
        )
    }

    /// PLE 膨胀深度卷积单步。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "卷积参数")]
    pub fn ple_conv(
        &self,
        batch: &mut GpuBatch,
        g_norm: &wgpu::Buffer,
        conv_w: &wgpu::Buffer,
        state: &wgpu::Buffer,
        out: &wgpu::Buffer,
        channels: usize,
        hist_slots: usize,
        dilation: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("ple", "conv_step", None)?;
        let params = Self::p_simple(&[
            u32v(channels)?,
            u32v(hist_slots)?,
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
            u32v(dilation)?,
            0,
            0,
            0,
        ]);
        batch.add(
            &pipe,
            &[(1, g_norm), (2, conv_w), (3, state), (4, out)],
            &params,
            (cd(channels, 256), 1, 1),
        )
    }

    /// PLE 残差合并回残差流。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn ple_add_back(
        &self,
        batch: &mut GpuBatch,
        res_hc: &wgpu::Buffer,
        gated: &wgpu::Buffer,
        conv_out: &wgpu::Buffer,
        total: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("ple", "add_back", None)?;
        let params = Self::p_simple(&[u32v(total)?, 0, 0, 0, 0, 0, 0, 0]);
        batch.add(
            &pipe,
            &[(1, res_hc), (2, gated), (3, conv_out)],
            &params,
            (cd(total, 256), 1, 1),
        )
    }

    /// 批量计算专家激活。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn moe_swiglu(
        &self,
        batch: &mut GpuBatch,
        gate: &wgpu::Buffer,
        up: &wgpu::Buffer,
        out: &wgpu::Buffer,
        count: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("moe", "swiglu_mul", None)?;
        let params = Self::p_simple(&[u32v(count)?, 0, 0, 0, 0, 0, 0, 0]);
        batch.add(
            &pipe,
            &[(1, gate), (2, up), (3, out)],
            &params,
            (cd(count, 256), 1, 1),
        )
    }

    /// 按路由权重加权累加专家输出。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn moe_sum_w(
        &self,
        batch: &mut GpuBatch,
        expert_outs: &wgpu::Buffer,
        weights: &wgpu::Buffer,
        out: &wgpu::Buffer,
        n_experts: usize,
        hidden: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("moe", "sum_w", None)?;
        let params = Self::p_simple(&[u32v(n_experts)?, u32v(hidden)?, 0, 0, 0, 0, 0, 0]);
        batch.add(
            &pipe,
            &[(1, expert_outs), (2, weights), (3, out)],
            &params,
            (cd(hidden, 256), 1, 1),
        )
    }
}
