//! 单层批量预填充各子模块的 GPU 分派序列。

use super::{ForwardModel, PrefillWorkspace, SEL_STRIDE};
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use crate::model::weights::GpuWeight;

mod gdn;
mod ple;

fn u32p(v: usize) -> Result<u32, EngineError> {
    u32::try_from(v).map_err(|_| EngineError::new("参数超出 u32"))
}

#[allow(clippy::too_many_arguments, reason = "投影矩阵乘参数")]
fn gemm_w(
    m: &ForwardModel,
    b: &mut GpuBatch,
    w: &GpuWeight,
    x: &wgpu::Buffer,
    x_stride: usize,
    y: &wgpu::Buffer,
    t_len: usize,
    aux: &wgpu::Buffer,
    aux_off: usize,
    aux_stride: usize,
    in_mode: u32,
) -> Result<(), EngineError> {
    m.ops.gemm(
        b, w.dtype, &w.buf, 0, x, 0, x_stride, y, 0, w.ne0, w.rows, t_len, aux, aux_off,
        aux_stride, in_mode, 0, 1.0, 0,
    )
}

impl ForwardModel {
    pub(super) fn append_hc_pre_b(
        &self,
        ws: &PrefillWorkspace,
        norm: &wgpu::Buffer,
        down: &GpuWeight,
        up: &GpuWeight,
        t_len: usize,
        b: &mut GpuBatch,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden;
        let hc = self.cfg.hc_count;
        self.ops.rmsnorm_b(
            b,
            &ws.res_hc,
            0,
            norm,
            0,
            hidden,
            &ws.xn,
            0,
            hidden,
            hc,
            t_len,
            self.cfg.rms_eps,
            false,
            true,
            hc * hidden,
            hc * hidden,
        )?;
        let epi_s = 1.0 / hc as f32;
        self.ops.gemm(
            b,
            down.dtype,
            &down.buf,
            0,
            &ws.xn,
            0,
            hc * hidden,
            &ws.lo_inj,
            0,
            down.ne0,
            down.rows,
            t_len,
            &ws.xn,
            0,
            hc * hidden,
            0,
            1,
            epi_s,
            self.cfg.hc_low_rank,
        )?;
        gemm_w(
            self, b, up, &ws.lo_inj, down.rows, &ws.gate, t_len, &ws.lo_inj, 0, down.rows, 0,
        )?;
        self.ops.hc_mix_b(
            b,
            &ws.xn,
            &ws.gate,
            &ws.cur,
            &ws.inject,
            &ws.lo_inj,
            hidden,
            hc,
            t_len,
            self.cfg.hc_low_rank,
            true,
            down.rows,
        )
    }

    pub(super) fn append_attn_b(
        &self,
        il: usize,
        base_pos: usize,
        t_len: usize,
        ws: &PrefillWorkspace,
        b: &mut GpuBatch,
    ) -> Result<(), EngineError> {
        let l = &self.layers[il];
        if let Some(g) = &l.gdn {
            return self.append_gdn_b(il, g, t_len, ws, b);
        }
        let Some(qw) = &l.qsa else {
            return Err(EngineError::new("层既非 GDN 也非 QSA"));
        };
        let st = self.qsa_states[il]
            .as_ref()
            .ok_or_else(|| EngineError::new("缺少 QSA 状态"))?;
        let hd = self.cfg.head_dim;
        let n_head = self.cfg.n_head;
        let n_kv = self.cfg.n_kv_head;
        let kv_dim = self.cfg.n_kv_head * hd;
        let q_elems = n_head * hd;
        let q_rows = qw.q.rows;
        let k_rows = qw.k.rows;
        let v_rows = qw.v.rows;
        let base_pos_u = u32p(base_pos)?;
        let eps = self.cfg.rms_eps;

        gemm_w(
            self,
            b,
            &qw.q,
            &ws.cur,
            self.cfg.hidden,
            &ws.q_full,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        gemm_w(
            self,
            b,
            &qw.k,
            &ws.cur,
            self.cfg.hidden,
            &ws.k_buf,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        gemm_w(
            self,
            b,
            &qw.v,
            &ws.cur,
            self.cfg.hidden,
            &ws.v_buf,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        self.ops
            .unpack_qg_b(b, &ws.q_full, &ws.q, &ws.gate_q, q_elems, t_len, hd, q_rows)?;
        self.ops.rmsnorm_b(
            b, &ws.q, 0, &qw.q_norm, 0, 0, &ws.q_n, 0, hd, n_head, t_len, eps, false, true,
            q_elems, q_elems,
        )?;
        self.ops.rmsnorm_b(
            b, &ws.k_buf, 0, &qw.k_norm, 0, 0, &ws.k_n, 0, hd, n_kv, t_len, eps, false, true,
            k_rows, kv_dim,
        )?;
        self.ops.rope_b(
            b,
            &ws.q_n,
            0,
            hd,
            n_head,
            t_len,
            base_pos_u,
            self.cfg.rope_dim,
            1,
            self.cfg.rope_theta,
            q_elems,
        )?;
        self.ops.rope_b(
            b,
            &ws.k_n,
            0,
            hd,
            n_kv,
            t_len,
            base_pos_u,
            self.cfg.rope_dim,
            1,
            self.cfg.rope_theta,
            kv_dim,
        )?;
        self.ops.copy_rows_b(
            b,
            &ws.k_n,
            0,
            &st.k,
            base_pos * kv_dim,
            kv_dim,
            t_len,
            kv_dim,
            kv_dim,
        )?;
        self.ops.copy_rows_b(
            b,
            &ws.v_buf,
            0,
            &st.v,
            base_pos * kv_dim,
            v_rows,
            t_len,
            v_rows,
            kv_dim,
        )?;

        let ik_dim = self.cfg.indexer_head_dim;
        let ik_heads = self.cfg.indexer_n_head;
        gemm_w(
            self,
            b,
            &qw.ik,
            &ws.cur,
            self.cfg.hidden,
            &ws.ik,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        self.ops.copy_rows_b(
            b,
            &ws.ik,
            0,
            &st.raw_k,
            base_pos * ik_dim,
            ik_dim,
            t_len,
            qw.ik.rows,
            ik_dim,
        )?;
        let b_start = base_pos.saturating_sub(3).div_ceil(4);
        let b_end = (base_pos + t_len) / 4;
        if b_end > b_start {
            let n_new = b_end - b_start;
            self.ops
                .pool_mean_b(b, &st.raw_k, b_start * 4 * ik_dim, &ws.pool_tmp, n_new)?;
            self.ops.rmsnorm_b(
                b,
                &ws.pool_tmp,
                0,
                &qw.ik_norm,
                0,
                0,
                &st.pool_k,
                b_start * ik_dim,
                ik_dim,
                1,
                n_new,
                eps,
                false,
                true,
                ik_dim,
                ik_dim,
            )?;
            self.ops.rope_b(
                b,
                &st.pool_k,
                b_start * ik_dim,
                ik_dim,
                1,
                n_new,
                u32p(b_start * 4)?,
                self.cfg.rope_dim,
                4,
                self.cfg.rope_theta,
                ik_dim,
            )?;
        }
        gemm_w(
            self,
            b,
            &qw.iq,
            &ws.cur,
            self.cfg.hidden,
            &ws.iq,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        self.ops.rmsnorm_b(
            b,
            &ws.iq,
            0,
            &qw.iq_norm,
            0,
            0,
            &ws.iq_n,
            0,
            ik_dim,
            ik_heads,
            t_len,
            eps,
            false,
            true,
            qw.iq.rows,
            qw.iq.rows,
        )?;
        self.ops.rope_b(
            b,
            &ws.iq_n,
            0,
            ik_dim,
            ik_heads,
            t_len,
            base_pos_u,
            self.cfg.rope_dim,
            1,
            self.cfg.rope_theta,
            qw.iq.rows,
        )?;
        let budget_pools =
            usize::try_from(self.cfg.indexer_top_k).map_err(|_| EngineError::new("预算溢出"))? / 4;
        self.ops.idx_score_b(
            b,
            &ws.iq_n,
            qw.iq.rows,
            &st.pool_k,
            &ws.scores,
            t_len,
            ik_heads,
            ik_dim,
            budget_pools,
            base_pos_u,
            ws.max_pools,
        )?;
        self.ops.topk_pools_b(
            b,
            &ws.scores,
            &ws.sel_buf,
            &ws.flags,
            t_len,
            budget_pools,
            base_pos_u,
            SEL_STRIDE,
            ws.max_pools,
            t_len * SEL_STRIDE,
        )?;
        self.ops.qsa_attn_b(
            b,
            &ws.sel_buf,
            &ws.q_n,
            &st.k,
            &st.v,
            &ws.attn_out,
            hd,
            n_head,
            n_head / n_kv,
            kv_dim,
            t_len,
            q_elems,
            SEL_STRIDE,
            t_len * SEL_STRIDE,
        )?;
        gemm_w(
            self,
            b,
            &qw.out,
            &ws.attn_out,
            q_elems,
            &ws.block_out,
            t_len,
            &ws.gate_q,
            0,
            q_elems,
            1,
        )
    }

    pub(super) fn append_moe_prep_b(
        &self,
        il: usize,
        t_len: usize,
        ws: &PrefillWorkspace,
        b: &mut GpuBatch,
    ) -> Result<(), EngineError> {
        let l = &self.layers[il];
        let nff = l.s_gate.rows;
        gemm_w(
            self,
            b,
            &l.router,
            &ws.cur,
            self.cfg.hidden,
            &ws.router_logits,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        self.ops.router_topk(
            b,
            &ws.router_logits,
            &ws.topk_pack,
            t_len,
            l.router.rows,
            self.cfg.n_expert_used,
        )?;
        gemm_w(
            self,
            b,
            &l.s_gate,
            &ws.cur,
            self.cfg.hidden,
            &ws.s_gate,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        gemm_w(
            self,
            b,
            &l.s_up,
            &ws.cur,
            self.cfg.hidden,
            &ws.s_up,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        self.ops.gemm(
            b,
            l.s_down.dtype,
            &l.s_down.buf,
            0,
            &ws.s_gate,
            0,
            nff,
            &ws.s_down_raw,
            0,
            l.s_down.ne0,
            l.s_down.rows,
            t_len,
            &ws.s_up,
            0,
            nff,
            2,
            0,
            1.0,
            0,
        )?;
        gemm_w(
            self,
            b,
            &l.s_logit,
            &ws.cur,
            self.cfg.hidden,
            &ws.s_logit,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        self.ops.scale_sig_b(
            b,
            &ws.s_down_raw,
            &ws.s_logit,
            &ws.shared_out,
            l.s_down.rows,
            t_len,
        )
    }
}
