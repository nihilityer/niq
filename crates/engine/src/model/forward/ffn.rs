//! 混合专家前馈层与 CPU 专家收尾。

use super::ForwardModel;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use crate::model::weights::GpuWeight;

impl ForwardModel {
    pub(super) fn ffn_prep(&self, il: usize, batch: &mut GpuBatch) -> Result<(), EngineError> {
        let layer = &self.layers[il];
        let hidden = self.cfg.hidden;
        let nff = self.cfg.moe_inter;

        self.hc_pre(
            batch,
            &self.sc.res_hc,
            &layer.hc_ffn_norm,
            &layer.hc_ffn_down,
            &layer.hc_ffn_up,
            &self.sc.cur,
        )?;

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
        self.ops.gemv_mode(
            batch,
            layer.s_down.dtype,
            &layer.s_down.buf,
            0,
            layer.s_down.row_stride,
            &self.sc.s_gate,
            0,
            &self.sc.block_out,
            0,
            nff,
            hidden,
            &self.sc.s_up,
            0,
            2,
            0,
            1.0,
            0,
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
        Ok(())
    }
}

impl ForwardModel {
    pub(super) fn hc_pre(
        &self,
        batch: &mut GpuBatch,
        res_hc: &wgpu::Buffer,
        norm: &wgpu::Buffer,
        down: &GpuWeight,
        up: &GpuWeight,
        mixed_out: &wgpu::Buffer,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden;
        let hc = self.cfg.hc_count;
        self.ops.rmsnorm(
            batch,
            res_hc,
            0,
            norm,
            0,
            hidden,
            &self.sc.xn,
            0,
            hidden,
            hc,
            self.cfg.rms_eps,
            false,
        )?;
        self.ops.gemv_mode(
            batch,
            down.dtype,
            &down.buf,
            0,
            down.row_stride,
            &self.sc.xn,
            0,
            &self.sc.lo_inj,
            0,
            down.ne0,
            down.rows,
            &self.sc.xn,
            0,
            0,
            1,
            1.0 / hc as f32,
            self.cfg.hc_low_rank,
        )?;
        up.gemv(
            &self.ops,
            batch,
            &self.sc.lo_inj,
            0,
            &self.sc.gate,
            0,
            0,
            up.rows,
        )?;
        let has_inject = down.rows > self.cfg.hc_low_rank;
        self.ops.hc_mix(
            batch,
            &self.sc.xn,
            &self.sc.gate,
            &self.sc.lo_inj,
            mixed_out,
            &self.sc.inject,
            hidden,
            hc,
            self.cfg.hc_low_rank,
            has_inject,
        )
    }
}
