//! 线性注意力（GDN）与稀疏注意力（QSA）层前向。

use super::ForwardModel;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use crate::model::weights::{GdnWeights, QsaWeights};

impl ForwardModel {
    pub(super) fn run_gdn(
        &self,
        batch: &mut GpuBatch,
        il: usize,
        w: &GdnWeights,
    ) -> Result<(), EngineError> {
        let st = self.gdn_states[il]
            .as_ref()
            .ok_or_else(|| EngineError::new("缺少 GDN 状态缓冲"))?;
        let kv_key_dim = self.cfg.ssm_k_heads * self.cfg.ssm_state_size;
        let val_dim = self.cfg.ssm_v_heads * self.cfg.ssm_state_size;

        w.qkvz.gemv(
            &self.ops,
            batch,
            &self.sc.cur,
            0,
            &self.sc.qkvz,
            0,
            0,
            w.qkvz.rows,
        )?;
        w.ba.gemv(
            &self.ops,
            batch,
            &self.sc.cur,
            0,
            &self.sc.ba,
            0,
            0,
            w.ba.rows,
        )?;
        self.ops.gdn_conv(
            batch,
            &self.sc.qkvz,
            &w.conv_w,
            &st.conv,
            &self.sc.conv_out,
            kv_key_dim * 2 + val_dim,
        )?;
        self.ops
            .gdn_bg(batch, &self.sc.ba, &w.ssm_a, &w.dt_bias, &self.sc.bg)?;
        self.ops.rmsnorm(
            batch,
            &self.sc.conv_out,
            0,
            &w.ssm_norm,
            0,
            0,
            &self.sc.q_l2,
            0,
            self.cfg.ssm_state_size,
            self.cfg.ssm_k_heads,
            self.cfg.rms_eps,
            true,
        )?;
        self.ops.rmsnorm(
            batch,
            &self.sc.conv_out,
            kv_key_dim,
            &w.ssm_norm,
            0,
            0,
            &self.sc.k_l2,
            0,
            self.cfg.ssm_state_size,
            self.cfg.ssm_k_heads,
            self.cfg.rms_eps,
            true,
        )?;
        self.ops.gdn_delta(
            batch,
            &st.ssm,
            &self.sc.q_l2,
            &self.sc.k_l2,
            &self.sc.conv_out,
            &self.sc.bg,
            &self.sc.core_out,
            self.cfg.ssm_v_heads,
            self.cfg.ssm_k_heads,
            kv_key_dim * 2,
        )?;
        self.ops.rmsnorm(
            batch,
            &self.sc.core_out,
            0,
            &w.ssm_norm,
            0,
            0,
            &self.sc.normed_core,
            0,
            self.cfg.ssm_state_size,
            self.cfg.ssm_v_heads,
            self.cfg.rms_eps,
            false,
        )?;
        self.ops.sigmoid_mul(
            batch,
            &self.sc.normed_core,
            0,
            &self.sc.qkvz,
            kv_key_dim * 2 + val_dim,
            &self.sc.gated_core,
            0,
            val_dim,
        )?;
        w.out.gemv(
            &self.ops,
            batch,
            &self.sc.gated_core,
            0,
            &self.sc.block_out,
            0,
            0,
            w.out.rows,
        )?;
        Ok(())
    }

    pub(super) fn run_qsa_index_prep(
        &self,
        batch: &mut GpuBatch,
        il: usize,
        pos: u32,
        w: &QsaWeights,
    ) -> Result<(), EngineError> {
        let st = self.qsa_states[il]
            .as_ref()
            .ok_or_else(|| EngineError::new("缺少 QSA 状态缓冲"))?;
        let ik_dim = self.cfg.indexer_head_dim;
        let ik_heads = self.cfg.indexer_n_head;
        let pos_usize = usize::try_from(pos).map_err(|_| EngineError::new("pos 溢出"))?;

        w.ik.gemv(
            &self.ops,
            batch,
            &self.sc.cur,
            0,
            &self.sc.idx_ik,
            0,
            0,
            w.ik.rows,
        )?;
        self.ops.copy_f32(
            batch,
            &self.sc.idx_ik,
            0,
            &st.raw_k,
            pos_usize * ik_dim,
            ik_dim,
        )?;

        if (pos_usize + 1) % 4 == 0 {
            self.ops
                .idx_pool_mean(batch, &st.raw_k, 0, &self.sc.pool_tmp, 0, pos)?;
            self.ops.rmsnorm(
                batch,
                &self.sc.pool_tmp,
                0,
                &w.ik_norm,
                0,
                0,
                &self.sc.pool_n,
                0,
                ik_dim,
                1,
                self.cfg.rms_eps,
                false,
            )?;
            let first_pos = to_u32_sub(pos, 3)?;
            self.ops.rope(
                batch,
                &self.sc.pool_n,
                0,
                ik_dim,
                1,
                first_pos,
                self.cfg.rope_dim,
                self.cfg.rope_theta,
            )?;
            let pool_idx = pos_usize / 4;
            self.ops.copy_f32(
                batch,
                &self.sc.pool_n,
                0,
                &st.pool_k,
                pool_idx * ik_dim,
                ik_dim,
            )?;
        }

        w.iq.gemv(
            &self.ops,
            batch,
            &self.sc.cur,
            0,
            &self.sc.idx_iq,
            0,
            0,
            w.iq.rows,
        )?;
        self.ops.rmsnorm(
            batch,
            &self.sc.idx_iq,
            0,
            &w.iq_norm,
            0,
            0,
            &self.sc.idx_iqn,
            0,
            ik_dim,
            ik_heads,
            self.cfg.rms_eps,
            false,
        )?;
        self.ops.rope(
            batch,
            &self.sc.idx_iqn,
            0,
            ik_dim,
            ik_heads,
            pos,
            self.cfg.rope_dim,
            self.cfg.rope_theta,
        )?;

        let n_complete = (pos_usize + 1) / 4;
        let budget = usize::try_from(self.cfg.indexer_top_k)
            .map_err(|_| EngineError::new("预算转换失败"))?
            / 4;
        if n_complete > budget {
            self.ops.idx_score(
                batch,
                &self.sc.idx_iqn,
                0,
                &st.pool_k,
                0,
                &self.sc.idx_scores,
                0,
                n_complete,
                ik_heads,
                ik_dim,
            )?;
        }
        Ok(())
    }

    pub(super) fn compute_qsa_selection(
        &self,
        pos: u32,
        budget_pools: usize,
    ) -> Result<Vec<u32>, EngineError> {
        let pos_usize = usize::try_from(pos).map_err(|_| EngineError::new("pos 溢出"))?;
        let n_complete = (pos_usize + 1) / 4;
        let scores = self.ctx.read_f32(&self.sc.idx_scores, 0, n_complete)?;
        let mut order: Vec<usize> = (0..n_complete).collect();
        order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let mut pools: Vec<usize> = order.into_iter().take(budget_pools).collect();
        pools.sort_unstable();
        let mut sel = Vec::with_capacity(budget_pools * 4 + 4);
        for b in pools {
            for j in 0..4u32 {
                let cell =
                    u64::try_from(b).map_err(|_| EngineError::new("块号溢出"))? * 4 + u64::from(j);
                sel.push(u32::try_from(cell).map_err(|_| EngineError::new("位置编号溢出"))?);
            }
        }
        let tail_start = n_complete * 4;
        for t in tail_start..=pos_usize {
            sel.push(u32::try_from(t).map_err(|_| EngineError::new("尾部位置溢出"))?);
        }
        sel.sort_unstable();
        sel.dedup();
        if sel.len() > 4096 {
            return Err(EngineError::new("选中位置数超出 4096 上限"));
        }
        Ok(sel)
    }

    pub(super) fn run_qsa_kv_attn(
        &self,
        batch: &mut GpuBatch,
        il: usize,
        pos: u32,
        w: &QsaWeights,
        dense: bool,
        sel_len: usize,
    ) -> Result<(), EngineError> {
        let st = self.qsa_states[il]
            .as_ref()
            .ok_or_else(|| EngineError::new("缺少 QSA 状态缓冲"))?;
        let hd = self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_head * hd;
        let pos_usize = usize::try_from(pos).map_err(|_| EngineError::new("pos 溢出"))?;

        w.q.gemv(
            &self.ops,
            batch,
            &self.sc.cur,
            0,
            &self.sc.q_full,
            0,
            0,
            w.q.rows,
        )?;
        w.k.gemv(
            &self.ops,
            batch,
            &self.sc.cur,
            0,
            &self.sc.k_buf,
            0,
            0,
            w.k.rows,
        )?;
        w.v.gemv(
            &self.ops,
            batch,
            &self.sc.cur,
            0,
            &self.sc.v_buf,
            0,
            0,
            w.v.rows,
        )?;
        self.ops.unpack_qg(
            batch,
            &self.sc.q_full,
            &self.sc.q_buf,
            &self.sc.gate_buf,
            self.cfg.n_head,
            hd,
        )?;

        self.ops.rmsnorm(
            batch,
            &self.sc.q_buf,
            0,
            &w.q_norm,
            0,
            0,
            &self.sc.q_n,
            0,
            hd,
            self.cfg.n_head,
            self.cfg.rms_eps,
            false,
        )?;
        self.ops.rmsnorm(
            batch,
            &self.sc.k_buf,
            0,
            &w.k_norm,
            0,
            0,
            &self.sc.k_n,
            0,
            hd,
            self.cfg.n_kv_head,
            self.cfg.rms_eps,
            false,
        )?;
        self.ops.rope(
            batch,
            &self.sc.q_n,
            0,
            hd,
            self.cfg.n_head,
            pos,
            self.cfg.rope_dim,
            self.cfg.rope_theta,
        )?;
        self.ops.rope(
            batch,
            &self.sc.k_n,
            0,
            hd,
            self.cfg.n_kv_head,
            pos,
            self.cfg.rope_dim,
            self.cfg.rope_theta,
        )?;

        self.ops
            .copy_f32(batch, &self.sc.k_n, 0, &st.k, pos_usize * kv_dim, kv_dim)?;
        self.ops
            .copy_f32(batch, &self.sc.v_buf, 0, &st.v, pos_usize * kv_dim, kv_dim)?;

        let count = if dense { pos_usize + 1 } else { sel_len };
        self.ops.qsa_attn(
            batch,
            &self.sc.q_n,
            &st.k,
            &st.v,
            &self.sc.sel_idx,
            &self.sc.attn_out,
            hd,
            self.cfg.n_head,
            self.cfg.n_head / self.cfg.n_kv_head,
            kv_dim,
            count,
            dense,
        )?;
        self.ops.sigmoid_mul(
            batch,
            &self.sc.attn_out,
            0,
            &self.sc.gate_buf,
            0,
            &self.sc.attn_gated,
            0,
            self.cfg.n_head * hd,
        )?;
        w.out.gemv(
            &self.ops,
            batch,
            &self.sc.attn_gated,
            0,
            &self.sc.block_out,
            0,
            0,
            w.out.rows,
        )?;
        Ok(())
    }
}

fn to_u32_sub(v: u32, sub: u32) -> Result<u32, EngineError> {
    v.checked_sub(sub)
        .ok_or_else(|| EngineError::new("位置减法下溢"))
}
