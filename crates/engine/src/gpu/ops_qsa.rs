//! QSA 索引器与稀疏注意力算子封装。

use super::ops::Ops;
use super::ops_model::{bits_f, cd, u32v};
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;

impl Ops {
    /// 索引器块均值池化。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn idx_pool_mean(
        &self,
        batch: &mut GpuBatch,
        raw_k: &wgpu::Buffer,
        raw_off: usize,
        out: &wgpu::Buffer,
        out_off: usize,
        pos: u32,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("qsa", "pool_mean", None)?;
        let params = Self::p_simple(&[0, 0, pos, 0, u32v(raw_off)?, u32v(out_off)?, 0, 0]);
        batch.add(&pipe, &[(1, raw_k), (2, out)], &params, (1, 1, 1))
    }

    /// 索引器池化打分。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "打分参数")]
    pub fn idx_score(
        &self,
        batch: &mut GpuBatch,
        iq: &wgpu::Buffer,
        iq_off: usize,
        pool_k: &wgpu::Buffer,
        pool_off: usize,
        scores: &wgpu::Buffer,
        scores_off: usize,
        n_pools: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("qsa", "idx_score", None)?;
        let params = Self::p_simple(&[
            u32v(n_pools)?,
            u32v(n_heads)?,
            0,
            0,
            u32v(pool_off)?,
            u32v(iq_off)?,
            u32v(scores_off)?,
            0,
            bits_f(1.0 / (head_dim as f32).sqrt()),
            0,
            0,
            0,
            u32v(head_dim)?,
            0,
            0,
            0,
        ]);
        batch.add(
            &pipe,
            &[(1, iq), (2, pool_k), (3, scores)],
            &params,
            (cd(n_pools, 256), 1, 1),
        )
    }

    /// QSA 稀疏或密集注意力。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "注意力参数")]
    pub fn qsa_attn(
        &self,
        batch: &mut GpuBatch,
        q: &wgpu::Buffer,
        k_cache: &wgpu::Buffer,
        v_cache: &wgpu::Buffer,
        sel_idx: &wgpu::Buffer,
        out: &wgpu::Buffer,
        head_dim: usize,
        n_heads: usize,
        kv_ratio: usize,
        kv_stride: usize,
        pos_count: usize,
        dense: bool,
    ) -> Result<(), EngineError> {
        if pos_count > 4096 {
            return Err(EngineError::new("注意力位置列表超过 4096 上限"));
        }
        let pipe = self.pipe("qsa", "attn", None)?;
        let params = Self::p_simple(&[
            u32v(head_dim)?,
            u32v(n_heads)?,
            u32v(pos_count)?,
            0,
            0,
            0,
            0,
            0,
            bits_f(1.0 / (head_dim as f32).sqrt()),
            0,
            0,
            0,
            u32::from(dense),
            u32v(kv_ratio)?,
            0,
            u32v(kv_stride)?,
        ]);
        batch.add(
            &pipe,
            &[(0, sel_idx), (1, q), (2, k_cache), (3, v_cache), (4, out)],
            &params,
            (u32v(n_heads)?, 1, 1),
        )
    }
}
