//! 主干单层调度与专家路由收尾。

use super::ForwardModel;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use std::time::Instant;

impl ForwardModel {
    pub(super) fn layer_step(
        &mut self,
        il: usize,
        pos: u32,
        token: u32,
        expert_ms: &mut f64,
    ) -> Result<(), EngineError> {
        let budget_pools = usize::try_from(self.cfg.indexer_top_k)
            .map_err(|_| EngineError::new("预算转换失败"))?
            / 4;
        let n_complete = (usize::try_from(pos).map_err(|_| EngineError::new("pos 溢出"))? + 1) / 4;
        let sparse_qsa = self.layers[il].qsa.is_some() && n_complete > budget_pools;

        if sparse_qsa {
            let mut pre = GpuBatch::new(&self.ctx);
            if il > 0 {
                self.append_hot_ops(&mut pre)?;
                self.append_moe_combine(&mut pre)?;
            }
            if self.cfg.ple_layer == Some(il) {
                self.ple_ops(&mut pre, token)?;
            }
            {
                let layer = &self.layers[il];
                self.hc_pre(
                    &mut pre,
                    &self.sc.res_hc,
                    &layer.hc_attn_norm,
                    &layer.hc_attn_down,
                    &layer.hc_attn_up,
                    &self.sc.cur,
                )?;
                if let Some(qsa) = &layer.qsa {
                    self.run_qsa_index_prep(&mut pre, il, pos, qsa)?;
                }
            }
            pre.submit()?;
            let sel = self.compute_qsa_selection(pos, budget_pools)?;
            self.ctx
                .write_bytes(&self.sc.sel_idx, 0, bytemuck::cast_slice(&sel));
            let mut batch = GpuBatch::new(&self.ctx);
            {
                let layer = &self.layers[il];
                if let Some(qsa) = &layer.qsa {
                    self.run_qsa_kv_attn(&mut batch, il, pos, qsa, false, sel.len())?;
                }
                self.ops.hc_combine(
                    &mut batch,
                    &self.sc.res_hc,
                    &self.sc.block_out,
                    &self.sc.inject,
                    self.cfg.hidden,
                    self.cfg.hc_count,
                )?;
            }
            self.ffn_prep(il, &mut batch)?;
            self.route_and_run(il, batch, expert_ms)
        } else {
            let mut batch = GpuBatch::new(&self.ctx);
            if il > 0 {
                self.append_hot_ops(&mut batch)?;
                self.append_moe_combine(&mut batch)?;
            }
            if self.cfg.ple_layer == Some(il) {
                self.ple_ops(&mut batch, token)?;
            }
            {
                let layer = &self.layers[il];
                self.hc_pre(
                    &mut batch,
                    &self.sc.res_hc,
                    &layer.hc_attn_norm,
                    &layer.hc_attn_down,
                    &layer.hc_attn_up,
                    &self.sc.cur,
                )?;
                if let Some(gdn) = &layer.gdn {
                    self.run_gdn(&mut batch, il, gdn)?;
                } else if let Some(qsa) = &layer.qsa {
                    self.run_qsa_index_prep(&mut batch, il, pos, qsa)?;
                    let p1 = usize::try_from(pos).map_err(|_| EngineError::new("pos 溢出"))? + 1;
                    self.run_qsa_kv_attn(&mut batch, il, pos, qsa, true, p1)?;
                }
                self.ops.hc_combine(
                    &mut batch,
                    &self.sc.res_hc,
                    &self.sc.block_out,
                    &self.sc.inject,
                    self.cfg.hidden,
                    self.cfg.hc_count,
                )?;
            }
            self.ffn_prep(il, &mut batch)?;
            self.route_and_run(il, batch, expert_ms)
        }
    }

    fn route_and_run(
        &mut self,
        il: usize,
        batch: GpuBatch,
        expert_ms: &mut f64,
    ) -> Result<(), EngineError> {
        let t_g = Instant::now();
        let router_bytes = batch.submit_read2(
            &self.sc.cur,
            0,
            8192,
            &self.sc.router_io,
            8192,
            1024,
            &self.read_staging,
        )?;
        self.acc_gpu_ms += t_g.elapsed().as_secs_f64() * 1000.0;
        let vals: Vec<f32> = router_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let selected = Self::topk_softmax(&vals[2048..2304], self.cfg.n_expert_used);

        if let Some(cache) = &mut self.expert_cache {
            let t_p = Instant::now();
            let plan = cache.plan(
                il,
                &selected,
                &self.gguf,
                &self.ctx,
                &self.layers[il].experts,
            )?;
            self.acc_plan_ms += t_p.elapsed().as_secs_f64() * 1000.0;
            let t_cpu = Instant::now();
            let cold_out = if plan.cold.is_empty() {
                vec![0.0f32; self.cfg.hidden]
            } else {
                self.layers[il]
                    .experts
                    .compute_cpu(&self.gguf, &vals[0..2048], &plan.cold)?
            };
            *expert_ms += t_cpu.elapsed().as_secs_f64() * 1000.0;
            self.ctx.write_f32(&self.sc.moe_cold, 0, &cold_out);
            self.last_hit_rate = cache.hit_rate();
            self.last_stats.cached_experts = plan.hits.len();
            if plan.hits.is_empty() {
                self.ctx.write_f32(&self.sc.moe_hot, 0, &[0.0f32; 2048]);
            }
            self.pending_hot = plan.hits;
            self.pending_layer = il;
        } else {
            let t_cpu = Instant::now();
            let exp_out =
                self.layers[il]
                    .experts
                    .compute_cpu(&self.gguf, &vals[0..2048], &selected)?;
            *expert_ms += t_cpu.elapsed().as_secs_f64() * 1000.0;
            self.ctx.write_f32(&self.sc.moe_cold, 0, &exp_out);
            let zeros = [0.0f32; 2048];
            self.ctx.write_f32(&self.sc.moe_hot, 0, &zeros);
            self.last_stats.cached_experts = 0;
            self.last_hit_rate = 0.0;
            self.pending_hot.clear();
        }
        Ok(())
    }

    pub(super) fn append_hot_ops(&mut self, batch: &mut GpuBatch) -> Result<(), EngineError> {
        if self.pending_hot.is_empty() {
            return Ok(());
        }
        let Some(cache) = &self.expert_cache else {
            return Ok(());
        };
        let ex = &self.layers[self.pending_layer].experts;
        let nh = self.pending_hot.len();
        let pool_refs: Vec<&wgpu::Buffer> = cache.pool_buffers().iter().collect();
        use nihility_iq_gguf::format::TensorType;
        let can_batch = matches!(ex.gate.info.dtype, TensorType::Q4K | TensorType::Q5K)
            && matches!(ex.up.info.dtype, TensorType::Q4K | TensorType::Q5K)
            && matches!(ex.down.info.dtype, TensorType::Q4K | TensorType::Q5K);
        if can_batch {
            let (_, go0, uo0, do0) = cache.slot_parts(self.pending_hot[0].slot);
            let up_mo = usize::try_from(uo0 - go0).map_err(|_| EngineError::new("偏移溢出"))?;
            let down_mo = usize::try_from(do0 - go0).map_err(|_| EngineError::new("偏移溢出"))?;
            let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
            for (k, h) in self.pending_hot.iter().enumerate() {
                let sh = cache.packed_loc(h.slot).0;
                let sh_u = usize::try_from(sh).map_err(|_| EngineError::new("分片号溢出"))?;
                if let Some(g) = groups.iter_mut().find(|g| g.0 == sh_u) {
                    g.1.push(k);
                } else {
                    groups.push((sh_u, vec![k]));
                }
            }
            let mut tokens_by_group: Vec<u32> = Vec::with_capacity(nh);
            let mut group_slots_off = Vec::with_capacity(groups.len());
            for g in &groups {
                group_slots_off.push(tokens_by_group.len());
                for &k in &g.1 {
                    let (_, base) = cache.packed_loc(self.pending_hot[k].slot);
                    tokens_by_group.push(
                        u32::try_from(base >> 4).map_err(|_| EngineError::new("槽偏移溢出"))?,
                    );
                }
            }
            self.ctx.write_u32s(&self.sc.moe_slots, &tokens_by_group);

            for (gi, (sh_u, idxs)) in groups.iter().enumerate() {
                let pool_one = [pool_refs[*sh_u]];
                let slots_off = group_slots_off[gi];
                let gn = idxs.len();
                let base_row = slots_off;
                self.ops.moe_gemv(
                    batch,
                    ex.gate.info.dtype,
                    &pool_one,
                    &self.sc.cur,
                    &self.sc.eg_buf,
                    &self.sc.moe_slots,
                    ex.gate.rows,
                    gn,
                    ex.gate.row_stride,
                    ex.gate.ne0,
                    0,
                    0,
                    0,
                    base_row * 512,
                    slots_off,
                )?;
                self.ops.moe_gemv(
                    batch,
                    ex.up.info.dtype,
                    &pool_one,
                    &self.sc.cur,
                    &self.sc.eu_buf,
                    &self.sc.moe_slots,
                    ex.up.rows,
                    gn,
                    ex.up.row_stride,
                    ex.up.ne0,
                    0,
                    up_mo,
                    0,
                    base_row * 512,
                    slots_off,
                )?;
            }
            self.ops.moe_swiglu(
                batch,
                &self.sc.eg_buf,
                &self.sc.eu_buf,
                &self.sc.eact_buf,
                nh * 512,
            )?;
            for (gi, (sh_u, idxs)) in groups.iter().enumerate() {
                let pool_one = [pool_refs[*sh_u]];
                let slots_off = group_slots_off[gi];
                let gn = idxs.len();
                let base_row = slots_off;
                self.ops.moe_gemv(
                    batch,
                    ex.down.info.dtype,
                    &pool_one,
                    &self.sc.eact_buf,
                    &self.sc.eout_buf,
                    &self.sc.moe_slots,
                    ex.down.rows,
                    gn,
                    ex.down.row_stride,
                    ex.down.ne0,
                    512,
                    down_mo,
                    base_row * 512,
                    base_row * 2048,
                    slots_off,
                )?;
            }
            let mut ordered_w = Vec::with_capacity(nh);
            for (_, idxs) in &groups {
                for &k in idxs {
                    ordered_w.push(self.pending_hot[k].weight);
                }
            }
            self.ctx.write_f32(&self.sc.moe_weights, 0, &ordered_w);
            return self.ops.moe_sum_w(
                batch,
                &self.sc.eout_buf,
                &self.sc.moe_weights,
                &self.sc.moe_hot,
                nh,
                self.cfg.hidden,
            );
        }

        let weights: Vec<f32> = self.pending_hot.iter().map(|h| h.weight).collect();
        self.ctx.write_f32(&self.sc.moe_weights, 0, &weights);
        for (k, hit) in self.pending_hot.iter().enumerate() {
            let (pool, go, uo, _) = cache.slot_parts(hit.slot);
            let go = usize::try_from(go).map_err(|_| EngineError::new("偏移溢出"))?;
            let uo = usize::try_from(uo).map_err(|_| EngineError::new("偏移溢出"))?;
            self.ops.gemv(
                batch,
                ex.gate.info.dtype,
                pool,
                go,
                ex.gate.row_stride,
                &self.sc.cur,
                0,
                &self.sc.eg_buf,
                k * 512,
                ex.gate.ne0,
                ex.gate.rows,
            )?;
            self.ops.gemv(
                batch,
                ex.up.info.dtype,
                pool,
                uo,
                ex.up.row_stride,
                &self.sc.cur,
                0,
                &self.sc.eu_buf,
                k * 512,
                ex.up.ne0,
                ex.up.rows,
            )?;
        }
        self.ops.moe_swiglu(
            batch,
            &self.sc.eg_buf,
            &self.sc.eu_buf,
            &self.sc.eact_buf,
            nh * 512,
        )?;
        for (k, hit) in self.pending_hot.iter().enumerate() {
            let (pool, _, _, doff) = cache.slot_parts(hit.slot);
            let doff = usize::try_from(doff).map_err(|_| EngineError::new("偏移溢出"))?;
            self.ops.gemv(
                batch,
                ex.down.info.dtype,
                pool,
                doff,
                ex.down.row_stride,
                &self.sc.eact_buf,
                k * 512,
                &self.sc.eout_buf,
                k * 2048,
                ex.down.ne0,
                ex.down.rows,
            )?;
        }
        self.ops.moe_sum_w(
            batch,
            &self.sc.eout_buf,
            &self.sc.moe_weights,
            &self.sc.moe_hot,
            nh,
            self.cfg.hidden,
        )
    }

    pub(super) fn append_moe_combine(&self, batch: &mut GpuBatch) -> Result<(), EngineError> {
        self.ops.sum3_combine(
            batch,
            &self.sc.res_hc,
            &self.sc.moe_shared,
            &self.sc.moe_hot,
            &self.sc.moe_cold,
            &self.sc.inject,
            self.cfg.hidden,
            self.cfg.hc_count,
        )
    }

    fn topk_softmax(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
        let max_l = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let probs: Vec<f32> = logits.iter().map(|v| (v - max_l).exp()).collect();
        let sum_p: f32 = probs.iter().sum();
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let mut out: Vec<(usize, f32)> = idx
            .into_iter()
            .take(k)
            .map(|i| (i, probs[i] / sum_p))
            .collect();
        let wsum: f32 = out.iter().map(|(_, w)| *w).sum();
        for (_, w) in &mut out {
            *w /= wsum;
        }
        out
    }
}
