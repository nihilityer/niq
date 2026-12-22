//! GDN 批量预填充分派。

use super::{PrefillWorkspace, gemm_w};
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use crate::model::forward::ForwardModel;
use crate::model::weights::GdnWeights;

impl ForwardModel {
    pub(super) fn append_gdn_b(
        &self,
        il: usize,
        w: &GdnWeights,
        t_len: usize,
        ws: &PrefillWorkspace,
        b: &mut GpuBatch,
    ) -> Result<(), EngineError> {
        let st = self.gdn_states[il]
            .as_ref()
            .ok_or_else(|| EngineError::new("缺少 GDN 状态"))?;
        let kv_key_dim = self.cfg.ssm_k_heads * self.cfg.ssm_state_size;
        let val_dim = self.cfg.ssm_v_heads * self.cfg.ssm_state_size;
        let conv_ch = kv_key_dim * 2 + val_dim;
        let qkv_rows = w.qkvz.rows;
        gemm_w(
            self,
            b,
            &w.qkvz,
            &ws.cur,
            self.cfg.hidden,
            &ws.qkvz,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        gemm_w(
            self,
            b,
            &w.ba,
            &ws.cur,
            self.cfg.hidden,
            &ws.ba,
            t_len,
            &ws.cur,
            0,
            self.cfg.hidden,
            0,
        )?;
        self.ops.gdn_conv_b(
            b,
            &ws.qkvz,
            &w.conv_w,
            &st.conv,
            &ws.conv_out,
            conv_ch,
            t_len,
            qkv_rows,
        )?;
        self.ops
            .gdn_conv_state_b(b, &ws.qkvz, &st.conv, conv_ch, t_len, qkv_rows)?;
        self.ops
            .gdn_bg_b(b, &ws.ba, &w.ssm_a, &w.dt_bias, &ws.bg, t_len, w.ba.rows)?;
        self.ops.rmsnorm_b(
            b,
            &ws.conv_out,
            0,
            &w.ssm_norm,
            0,
            0,
            &ws.q_l2,
            0,
            self.cfg.ssm_state_size,
            self.cfg.ssm_k_heads,
            t_len,
            self.cfg.rms_eps,
            true,
            false,
            conv_ch,
            kv_key_dim,
        )?;
        self.ops.rmsnorm_b(
            b,
            &ws.conv_out,
            kv_key_dim,
            &w.ssm_norm,
            0,
            0,
            &ws.k_l2,
            0,
            self.cfg.ssm_state_size,
            self.cfg.ssm_k_heads,
            t_len,
            self.cfg.rms_eps,
            true,
            false,
            conv_ch,
            kv_key_dim,
        )?;
        self.ops.gdn_delta_b(
            b,
            &st.ssm,
            &ws.q_l2,
            &ws.k_l2,
            &ws.conv_out,
            &ws.bg,
            &ws.core,
            self.cfg.ssm_v_heads,
            self.cfg.ssm_k_heads,
            t_len,
            kv_key_dim,
            kv_key_dim * 2,
            conv_ch,
        )?;
        self.ops.rmsnorm_b(
            b,
            &ws.core,
            0,
            &w.ssm_norm,
            0,
            0,
            &ws.ncore,
            0,
            self.cfg.ssm_state_size,
            self.cfg.ssm_v_heads,
            t_len,
            self.cfg.rms_eps,
            false,
            true,
            val_dim,
            val_dim,
        )?;
        self.ops.gemm(
            b,
            w.out.dtype,
            &w.out.buf,
            0,
            &ws.ncore,
            0,
            val_dim,
            &ws.block_out,
            0,
            w.out.ne0,
            w.out.rows,
            t_len,
            &ws.qkvz,
            kv_key_dim * 2 + val_dim,
            qkv_rows,
            1,
            0,
            1.0,
            0,
        )
    }
}
