//! PLE 批量预填充分派。

use super::{PrefillWorkspace, gemm_w};
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use crate::model::forward::ForwardModel;

impl ForwardModel {
    pub(in crate::model::forward) fn append_ple_b(
        &self,
        t_len: usize,
        ws: &PrefillWorkspace,
        b: &mut GpuBatch,
    ) -> Result<(), EngineError> {
        let Some(pw) = &self.ple_w else {
            return Ok(());
        };
        let Some(state_buf) = &self.ple_state else {
            return Ok(());
        };
        let hidden = self.cfg.hidden;
        let hc = self.cfg.hc_count;
        let hc_dim = hidden * hc;
        let hist_slots = (self.cfg.ple_conv_kernel - 1) * self.cfg.ple_ngram_size;
        let dil = self.cfg.ple_ngram_size;
        self.ops.ple_unpack_b(
            b,
            &ws.ple_packed,
            &ws.ple_emb,
            ws.ple_emb_tok,
            t_len,
            self.ple_row_bytes,
            self.cfg.ple_head_dim,
            ws.ple_bytes_tok,
        )?;
        gemm_w(
            self,
            b,
            &pw.key,
            &ws.ple_emb,
            ws.ple_emb_tok,
            &ws.ple_k,
            t_len,
            &ws.ple_emb,
            0,
            ws.ple_emb_tok,
            0,
        )?;
        gemm_w(
            self,
            b,
            &pw.value,
            &ws.ple_emb,
            ws.ple_emb_tok,
            &ws.ple_v,
            t_len,
            &ws.ple_emb,
            0,
            ws.ple_emb_tok,
            0,
        )?;
        self.ops.rmsnorm_b(
            b,
            &ws.ple_k,
            0,
            &pw.norm_key,
            0,
            hidden,
            &ws.ple_kn,
            0,
            hidden,
            hc,
            t_len,
            self.cfg.rms_eps,
            false,
            true,
            pw.key.rows,
            pw.key.rows,
        )?;
        self.ops.rmsnorm_b(
            b,
            &ws.res_hc,
            0,
            &pw.norm_query,
            0,
            hidden,
            &ws.ple_qn,
            0,
            hidden,
            hc,
            t_len,
            self.cfg.rms_eps,
            false,
            true,
            hc_dim,
            hc_dim,
        )?;
        let scale = 1.0 / (hidden as f32).sqrt();
        self.ops.ple_gate_b(
            b,
            &ws.ple_kn,
            &ws.ple_qn,
            &ws.ple_v,
            &ws.ple_gated,
            hidden,
            hc,
            t_len,
            scale,
        )?;
        self.ops.rmsnorm_b(
            b,
            &ws.ple_gated,
            0,
            &pw.norm_conv,
            0,
            hidden,
            &ws.ple_gn,
            0,
            hidden,
            hc,
            t_len,
            self.cfg.rms_eps,
            false,
            true,
            pw.key.rows,
            pw.key.rows,
        )?;
        self.ops.ple_conv_b(
            b, &ws.ple_gn, &pw.conv_w, state_buf, &ws.ple_co, hc_dim, t_len, hist_slots, dil,
        )?;
        self.ops
            .ple_conv_state_b(b, &ws.ple_gn, state_buf, hc_dim, t_len, hist_slots)?;
        self.ops
            .add3_b(b, &ws.res_hc, &ws.ple_gated, &ws.ple_co, t_len * hc_dim)
    }
}
