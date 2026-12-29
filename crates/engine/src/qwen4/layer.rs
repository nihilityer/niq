//! 层内基础读取与批解码顶层入口。

use crate::error::EngineError;
use nihility_iq_ze::read_at_exact;
use std::time::Instant;

use super::types::*;
use super::{Qwen4Model, StepStats};

impl Qwen4Model {
    pub(crate) fn read_embed_row(&self, token: u32, out: &mut [u8]) -> Result<(), EngineError> {
        let row_bytes = HIDDEN * 2;
        if out.len() != row_bytes {
            return Err(EngineError::new("嵌入行缓冲长度错误"));
        }
        let rel_u64 = u64::from(token)
            .checked_mul(u64::try_from(row_bytes).map_err(|_| EngineError::new("行宽溢出"))?)
            .ok_or_else(|| EngineError::new("嵌入偏移溢出"))?;
        let size_u64 =
            u64::try_from(self.weights.embed.size).map_err(|_| EngineError::new("嵌入大小溢出"))?;
        if rel_u64
            .checked_add(u64::try_from(row_bytes).map_err(|_| EngineError::new("行宽溢出"))?)
            .is_none_or(|end| end > size_u64)
        {
            return Err(EngineError::new("token ID 超出嵌入表"));
        }
        let abs = self
            .weights
            .embed
            .offset
            .checked_add(rel_u64)
            .ok_or_else(|| EngineError::new("嵌入绝对偏移溢出"))?;
        read_at_exact(&self.weights.embed.file, out, abs)?;
        Ok(())
    }

    pub(crate) fn logits_row_to_f32(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        let raw = self.h_logits.slice::<u8>()?;
        let mut out = vec![0.0f32; VOCAB];
        let base = row * VOCAB * 2;
        for (i, v) in out.iter_mut().enumerate() {
            let o = base + i * 2;
            let u = u16::from_le_bytes([raw[o], raw[o + 1]]);
            *v = f32::from_bits(u32::from(u) << 16);
        }
        Ok(out)
    }

    pub(crate) fn decode_batch_step(
        &mut self,
        tokens: &[u32],
        all_greedy: bool,
    ) -> Result<(), EngineError> {
        let b = tokens.len();
        if b == 0 || b > self.max_batch {
            return Err(EngineError::new("批解码行数超出范围"));
        }
        {
            let kv_pool = &mut self.kv_pool;
            let slot_meta = &mut self.slot_meta;
            let imm = &self.imm;
            let max_ctx = self.max_ctx;
            for m in slot_meta.iter_mut().take(b) {
                let pos = m.history.len();
                if pos >= max_ctx {
                    return Err(EngineError::new("批解码位置达到上下文上限"));
                }
                kv_pool.prepare_pages_for_range(m, pos, 1, true, imm)?;
            }
        }
        self.kv_pool.write_ptable_host(&self.slot_meta)?;

        let mut positions = Vec::with_capacity(b);
        let mut all_emb = vec![0u8; b * HC_WIDTH * 2];
        let mut row_emb = [0u8; HIDDEN * 2];
        let mut heads = vec![0i32; b * GDN_LAYERS];
        for r in 0..b {
            let pos = self.slot_meta[r].history.len();
            positions.push(pos);
            self.write_slot_ctrl(r, pos, pos + 1, self.slot_meta[r].rope_delta)?;
            self.read_embed_row(tokens[r], &mut row_emb)?;
            for g in 0..HC_GROUPS {
                let off = r * HC_WIDTH * 2 + g * HIDDEN * 2;
                all_emb[off..off + HIDDEN * 2].copy_from_slice(&row_emb);
            }
            let hv = i32::try_from(pos % 3).map_err(|_| EngineError::new("卷积头位置溢出"))?;
            for gi in 0..GDN_LAYERS {
                heads[r * GDN_LAYERS + gi] = hv;
            }
        }
        self.h_embed.write_bytes(&all_emb)?;
        self.h_gdn_heads.write_bytes(bytemuck::cast_slice(&heads))?;

        for r in 0..b {
            let pos = self.slot_meta[r].history.len();
            let p = i32::try_from(pos).map_err(|_| EngineError::new("位置超出 i32"))?;
            let rd = self.slot_meta[r].rope_delta;
            self.slot_meta[r].history.push(tokens[r]);
            let rp = p
                .checked_add(rd)
                .ok_or_else(|| EngineError::new("mRoPE 位置溢出"))?;
            self.slot_meta[r].pos3_hist.push([rp, rp, rp]);
            self.slot_meta[r]
                .fdig_hist
                .push(super::kv_hash::ZERO_DIGEST);
        }
        {
            let stage_buf = &mut self.bs.ple_stage;
            let stage = stage_buf.slice_mut::<u8>()?;
            let ple = &self.ple;
            let metas = &self.slot_meta;
            for r in 0..b {
                let s = &mut stage[r * HIDDEN * 2..(r + 1) * HIDDEN * 2];
                ple.dequant_range(&metas[r].history, positions[r], 1, s)?;
            }
        }

        let bgraph = self
            .bgraph
            .as_ref()
            .ok_or_else(|| EngineError::new("批解码图未初始化"))?;
        let t0 = Instant::now();
        bgraph.begin_token_reset()?;
        let handles =
            bgraph.token_handles(&positions, self.block_topk, all_greedy, &self.phys_slot);
        self.queue.execute_handles(&handles)?;

        let mut total_hits = 0usize;
        let mut total_uniq = 0usize;
        for l in 0..self.cfg.n_layer {
            bgraph.route_ev[l].spin_sync()?;
            let rids = self.h_rids.slice::<i32>()?;
            let off = l * self.max_batch * TOP_K;
            let ids = rids
                .get(off..off + b * TOP_K)
                .ok_or_else(|| EngineError::new("路由 ID 缓冲越界"))?;
            let mut seen = [false; N_EXPERTS];
            let mut uniq = 0usize;
            let mut u_k = [[-1i32; MAX_BATCH_LIMIT]; MAX_BATCH_LIMIT * TOP_K];
            let mut u_exp = [0i32; MAX_BATCH_LIMIT * TOP_K];
            for r in 0..b {
                for k in 0..TOP_K {
                    let id = ids[r * TOP_K + k];
                    if let Ok(e) = usize::try_from(id)
                        && e < N_EXPERTS
                    {
                        let slot_pos = if seen[e] {
                            u_exp[..uniq]
                                .iter()
                                .position(|&x| usize::try_from(x).ok() == Some(e))
                                .unwrap_or(uniq)
                        } else {
                            let u = uniq;
                            u_exp[u] = id;
                            seen[e] = true;
                            uniq += 1;
                            u
                        };
                        if slot_pos < MAX_BATCH_LIMIT * TOP_K {
                            u_k[slot_pos][r] = i32::try_from(k).unwrap_or(-1);
                        }
                    }
                }
            }
            {
                let plan = self.bs.moe_bplan.slice_mut::<i32>()?;
                let lbase = l * MOE_BPLAN_WORDS;
                plan[lbase] =
                    i32::try_from(uniq).map_err(|_| EngineError::new("专家并集数溢出"))?;
                for (u, &exp) in u_exp[..uniq].iter().enumerate() {
                    let entry = plan
                        .get_mut(lbase + 8 + u * 8..lbase + 8 + (u + 1) * 8)
                        .ok_or_else(|| EngineError::new("专家计划写入越界"))?;
                    entry.copy_from_slice(&[
                        exp, u_k[u][0], u_k[u][1], u_k[u][2], u_k[u][3], 0, 0, 0,
                    ]);
                }
            }
            let hits = self.ecache.prepare_slots_stage(
                l,
                ids,
                &self.estore,
                &bgraph.stage_cls[l],
                &bgraph.slots_ev[l],
            )?;
            total_hits += hits;
            total_uniq += uniq;
        }
        bgraph.head_ev.spin_sync()?;

        if all_greedy {
            let ids = self.bs.argmax_ids.slice::<i32>()?;
            let flags = self.bs.argmax_flags.slice::<i32>()?;
            for r in 0..b {
                let id = ids.get(r).copied().unwrap_or(-1);
                let fl = flags.get(r).copied().unwrap_or(1);
                self.last_greedy[r] = (u32::try_from(id).unwrap_or(0), fl != 0 || id < 0);
                self.slot_meta[r].logits_fresh = false;
            }
        } else {
            let raw = self.h_logits.slice::<u8>()?;
            let metas = &mut self.slot_meta;
            for (r, m) in metas.iter_mut().enumerate().take(b) {
                let buf = m.last_logits.get_or_insert_with(|| vec![0.0f32; VOCAB]);
                let base = r * VOCAB * 2;
                let row_raw = raw
                    .get(base..base + VOCAB * 2)
                    .ok_or_else(|| EngineError::new("logits 行切片越界"))?;
                let words: &[u16] = bytemuck::try_cast_slice(row_raw)
                    .map_err(|_| EngineError::new("logits 字节对齐失败"))?;
                for (v, &u) in buf.iter_mut().zip(words.iter()) {
                    *v = f32::from_bits(u32::from(u16::from_le(u)) << 16);
                }
                m.logits_fresh = true;
            }
        }
        for m in self.slot_meta.iter_mut().take(b) {
            m.update_chain_digests();
            self.kv_pool.register_full_pages(m)?;
        }
        self.last_hit_rate = if total_uniq > 0 {
            total_hits as f64 / total_uniq as f64
        } else {
            0.0
        };
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_stats = StepStats {
            gpu_wait_ms: dt,
            plan_ms: 0.0,
            cpu_expert_ms: 0.0,
            step_ms: dt,
        };
        Ok(())
    }

    pub(crate) fn slot_pos(&self, slot: usize) -> usize {
        self.slot_meta[slot].history.len()
    }

    pub(crate) fn slot_last_logits(&self, slot: usize) -> Option<&[f32]> {
        let m = self.slot_meta.get(slot)?;
        if m.logits_fresh {
            m.last_logits.as_deref()
        } else {
            None
        }
    }

    pub(crate) fn ensure_last_logits(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.slot_meta.len() {
            return Err(EngineError::new("槽位索引越界"));
        }
        if self.slot_meta[slot].logits_fresh && self.slot_meta[slot].last_logits.is_some() {
            return Ok(());
        }
        let v = self.logits_row_to_f32(slot)?;
        self.slot_meta[slot].last_logits = Some(v);
        self.slot_meta[slot].logits_fresh = true;
        Ok(())
    }

    #[must_use]
    pub(crate) fn greedy_step_result(&self, row: usize) -> (u32, bool) {
        self.last_greedy.get(row).copied().unwrap_or((0, true))
    }

    pub(crate) fn slot_last_hidden(&self, slot: usize) -> Option<&[f32]> {
        self.slot_meta[slot].last_hidden.as_deref()
    }

    pub(crate) fn swap_slots(&mut self, a: usize, b: usize) -> Result<(), EngineError> {
        if a >= self.slot_meta.len() || b >= self.slot_meta.len() {
            return Err(EngineError::new("交换槽位索引越界"));
        }
        self.slot_meta.swap(a, b);
        self.phys_slot.swap(a, b);
        self.slot_meta[a].logits_fresh = false;
        self.slot_meta[b].logits_fresh = false;
        Ok(())
    }

    pub(crate) fn release_and_clear_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.kv_pool.release_slot_pages(&mut self.slot_meta[slot])?;
        self.slot_meta[slot].clear_runtime();
        self.slot_meta[slot].page_ids.clear();
        self.slots_buf.clear_slot(self.phys_slot[slot], &self.imm)?;
        self.kv_pool.upload_ptable(&self.slot_meta, &self.imm)?;
        Ok(())
    }

    pub(crate) fn pool_available(&self, emergency: bool) -> usize {
        self.kv_pool.available_pages(emergency)
    }

    pub(crate) const fn model_max_ctx(&self) -> usize {
        self.max_ctx_limit()
    }

    pub(crate) const fn prefill_scratch_cap(&self) -> usize {
        self.ps.cap
    }
}
