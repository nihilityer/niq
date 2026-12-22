//! 批量预填充的 QSA、路由与 PLE 算子封装。

use super::ops::{Ops, bits, ceil_div, u32_usize};
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;

fn wgs(n: usize) -> Result<(u32, u32, u32), EngineError> {
    Ok((ceil_div(u32_usize(n)?, 256), 1, 1))
}

impl Ops {
    /// 批量拆分 QSA 的 Q 与门控投影。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量算子封装参数")]
    pub fn unpack_qg_b(
        &self,
        batch: &mut GpuBatch,
        src: &wgpu::Buffer,
        q_out: &wgpu::Buffer,
        g_out: &wgpu::Buffer,
        q_elems: usize,
        t_len: usize,
        head_dim: usize,
        src_stride: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_attn", "unpack_qg_b", None)?;
        let params = [
            u32_usize(q_elems)?,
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
            u32_usize(head_dim)?,
            u32_usize(src_stride)?,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, src), (2, q_out), (3, g_out)],
            &params,
            wgs(q_elems * t_len)?,
        )
    }

    /// 索引键池批量均值（从 `raw_off` 开始的连续池行）。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量算子封装参数")]
    pub fn pool_mean_b(
        &self,
        batch: &mut GpuBatch,
        raw_k: &wgpu::Buffer,
        raw_off: usize,
        out: &wgpu::Buffer,
        n_pools: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_attn", "pool_mean_b", None)?;
        let params = [
            u32_usize(n_pools)?,
            0,
            0,
            0,
            u32_usize(raw_off)?,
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
            &[(1, raw_k), (2, out)],
            &params,
            (u32_usize(n_pools)?, 1, 1),
        )
    }

    /// 批量索引池打分（仅计算超过稀疏阈值的 token 行）。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "索引打分参数")]
    pub fn idx_score_b(
        &self,
        batch: &mut GpuBatch,
        iq: &wgpu::Buffer,
        iq_stride: usize,
        pool_k: &wgpu::Buffer,
        scores: &wgpu::Buffer,
        t_len: usize,
        ik_heads: usize,
        ik_dim: usize,
        budget_pools: usize,
        base_pos: u32,
        score_stride: usize,
    ) -> Result<(), EngineError> {
        if ik_heads * ik_dim > 512 || !ik_dim.is_multiple_of(4) {
            return Err(EngineError::new("批量索引打分维度超出支持范围"));
        }
        let pipe = self.pipe("pf_attn", "idx_score_b", None)?;
        let params = [
            u32_usize(t_len)?,
            u32_usize(ik_heads)?,
            0,
            base_pos,
            0,
            0,
            0,
            0,
            bits(1.0 / (ik_dim as f32).sqrt()),
            0,
            0,
            0,
            u32_usize(ik_dim)?,
            u32_usize(iq_stride)?,
            u32_usize(budget_pools)?,
            u32_usize(score_stride)?,
        ];
        batch.add(
            &pipe,
            &[(1, iq), (2, pool_k), (3, scores)],
            &params,
            (u32_usize(t_len)?, 1, 1),
        )
    }

    /// GPU 端精确基数选择索引池并展开为位置列表。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "池选择参数")]
    pub fn topk_pools_b(
        &self,
        batch: &mut GpuBatch,
        scores: &wgpu::Buffer,
        sel_buf: &wgpu::Buffer,
        flags_buf: &wgpu::Buffer,
        t_len: usize,
        budget_pools: usize,
        base_pos: u32,
        sel_stride: usize,
        row_stride: usize,
        meta_u32_off: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_attn", "topk_pools_b", None)?;
        let params = [
            u32_usize(t_len)?,
            u32_usize(budget_pools)?,
            base_pos,
            u32_usize(sel_stride)?,
            0,
            u32_usize(meta_u32_off)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            u32_usize(row_stride)?,
        ];
        batch.add(
            &pipe,
            &[(0, sel_buf), (1, scores), (4, flags_buf)],
            &params,
            (u32_usize(t_len)?, 1, 1),
        )
    }

    /// 批量因果/稀疏 QSA 注意力。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "注意力参数")]
    pub fn qsa_attn_b(
        &self,
        batch: &mut GpuBatch,
        sel_buf: &wgpu::Buffer,
        q_n: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
        out: &wgpu::Buffer,
        head_dim: usize,
        n_head: usize,
        kv_ratio: usize,
        kv_stride: usize,
        t_len: usize,
        q_stride: usize,
        sel_stride: usize,
        meta_u32_off: usize,
    ) -> Result<(), EngineError> {
        if kv_ratio == 0 || kv_ratio > 8 || head_dim > 256 || !n_head.is_multiple_of(kv_ratio) {
            return Err(EngineError::new("批量 GQA 注意力维度超出支持范围"));
        }
        let pipe = self.pipe("pf_attn", "qsa_attn_b", None)?;
        let params = [
            u32_usize(head_dim)?,
            u32_usize(n_head)?,
            u32_usize(t_len)?,
            u32_usize(sel_stride)?,
            0,
            0,
            0,
            0,
            bits(1.0 / (head_dim as f32).sqrt()),
            0, // params[9] = f1 = 0 -> sel 位置区在 u32_a 的偏移为 0
            0,
            0,
            u32_usize(kv_ratio)?,
            u32_usize(kv_stride)?,
            u32_usize(q_stride)?,
            u32_usize(meta_u32_off)?,
        ];
        batch.add(
            &pipe,
            &[(0, sel_buf), (1, q_n), (2, k_cache), (3, v_cache), (4, out)],
            &params,
            (u32_usize(t_len * n_head)?, 1, 1),
        )
    }

    /// GPU 端批量 router softmax + top-k，输出打包权重位与索引。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量算子封装参数")]
    pub fn router_topk(
        &self,
        batch: &mut GpuBatch,
        logits: &wgpu::Buffer,
        pack_u32: &wgpu::Buffer,
        t_len: usize,
        n_expert: usize,
        top_k: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_attn", "router_topk", None)?;
        let params = [
            u32_usize(n_expert)?,
            u32_usize(t_len)?,
            u32_usize(top_k)?,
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
            &[(0, pack_u32), (1, logits)],
            &params,
            (u32_usize(t_len)?, 1, 1),
        )
    }

    /// 共享专家按单标量 logit 缩放。
    ///
    /// # Errors
    /// 参数转换或分派失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "批量算子封装参数")]
    pub fn scale_sig_b(
        &self,
        batch: &mut GpuBatch,
        src: &wgpu::Buffer,
        logits: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        hidden: usize,
        t_len: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("pf_attn", "scale_sig_b", None)?;
        let params = [
            u32_usize(hidden)?,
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
            0,
        ];
        batch.add(
            &pipe,
            &[(1, src), (2, logits), (3, dst)],
            &params,
            wgs(hidden * t_len)?,
        )
    }
}
