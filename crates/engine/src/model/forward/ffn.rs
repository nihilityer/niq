//! 混合专家前馈层与 CPU 专家收尾。

use super::ForwardModel;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;

impl ForwardModel {
    pub(super) fn ffn_prep(&self, il: usize, batch: &mut GpuBatch) -> Result<(), EngineError> {
        let layer = &self.layers[il];
        let hidden = self.cfg.hidden;
        let hc = self.cfg.hc_count;
        let nff = self.cfg.moe_inter;

        self.hc_pre(
            batch,
            &self.sc.res_hc,
            &layer.hc_ffn_norm,
            &layer.hc_ffn_down,
            &layer.hc_ffn_up,
            &self.sc.cur,
        )?;

        self.ops
            .copy_f32(batch, &self.sc.cur, 0, &self.sc.router_io, 0, hidden)?;
        layer.router.gemv(
            &self.ops,
            batch,
            &self.sc.cur,
            0,
            &self.sc.router_io,
            2048,
            0,
            layer.router.rows,
        )?;

        layer.s_gate.gemv(
            &self.ops,
            batch,
            &self.sc.cur,
            0,
            &self.sc.s_gate,
            0,
            0,
            nff,
        )?;
        layer
            .s_up
            .gemv(&self.ops, batch, &self.sc.cur, 0, &self.sc.s_up, 0, 0, nff)?;
        self.ops.silu_f32(batch, &self.sc.s_gate, 0, nff)?;
        self.ops.mul_f32(
            batch,
            &self.sc.s_gate,
            &self.sc.s_up,
            &self.sc.s_act,
            0,
            nff,
        )?;
        layer.s_down.gemv(
            &self.ops,
            batch,
            &self.sc.s_act,
            0,
            &self.sc.block_out,
            0,
            0,
            hidden,
        )?;
        layer
            .s_logit
            .gemv(&self.ops, batch, &self.sc.cur, 0, &self.sc.s_logit, 0, 0, 1)?;
        self.ops.scale_sigmoid_to(
            batch,
            &self.sc.block_out,
            &self.sc.moe_shared,
            &self.sc.s_logit,
            hidden,
        )?;
        let _ = hc;
        Ok(())
    }
}
