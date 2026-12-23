//! 层间调度、prefill 与 decode 顶层入口。

use crate::error::EngineError;
use nihility_iq_ze::read_at_exact;
use std::time::Instant;

use super::hc::HcBufs;
use super::types::*;
use super::{MmPrefillData, Qwen4Model, StepStats};
use nihility_iq_kernels::qwen4::ops;

impl Qwen4Model {
    pub(crate) fn hc_bufs_d(&self) -> HcBufs {
        HcBufs {
            h: self.ds.h.addr(),
            n: self.ds.n.addr(),
            act: self.ds.act.addr(),
            inj: self.ds.inj.addr(),
            x: self.ds.x.addr(),
            down_raw: self.ds.down_raw.addr(),
            mix_up: self.ds.mix_up.addr(),
        }
    }

    fn hc_bufs_p(&self) -> HcBufs {
        HcBufs {
            h: self.ps.h.addr(),
            n: self.ps.n.addr(),
            act: self.ps.act.addr(),
            inj: self.ps.inj.addr(),
            x: self.ps.x.addr(),
            down_raw: self.ps.down_raw.addr(),
            mix_up: self.ps.mix_up.addr(),
        }
    }

    fn read_embed_row(&self, token: u32, out: &mut [u8]) -> Result<(), EngineError> {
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

    fn fill_broadcast_h_prefill(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        mm: Option<&MmPrefillData<'_>>,
    ) -> Result<(), EngineError> {
        let mut bytes = Vec::with_capacity(tokens.len() * HC_WIDTH * 2);
        let mut row = [0u8; HIDDEN * 2];
        for &t in tokens {
            self.read_embed_row(t, &mut row)?;
            for _ in 0..HC_GROUPS {
                bytes.extend_from_slice(&row);
            }
        }
        if let Some(m) = mm {
            for (i, _) in tokens.iter().enumerate() {
                let gi = start_pos + i;
                let frow = m.feat_row_at.get(gi).copied().unwrap_or(-1);
                if frow < 0 {
                    continue;
                }
                let fr = usize::try_from(frow).map_err(|_| EngineError::new("特征行号转换失败"))?;
                let fs = fr * HIDDEN;
                let fbytes: &[u8] = bytemuck::cast_slice(&m.features[fs..fs + HIDDEN]);
                let base_b = i * HC_WIDTH * 2;
                for g in 0..HC_GROUPS {
                    bytes[base_b + g * HIDDEN * 2..base_b + (g + 1) * HIDDEN * 2]
                        .copy_from_slice(fbytes);
                }
            }
        }
        self.up.upload_to(&self.ps.h, &bytes)
    }

    fn logits_f32_from_host(&self) -> Result<Vec<f32>, EngineError> {
        let raw = self.h_logits.slice::<u8>()?;
        if raw.len() < VOCAB * 2 {
            return Err(EngineError::new("logits 缓冲大小不足"));
        }
        Ok(raw[..VOCAB * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect())
    }

    /// 分块预填充并返回最后一个 token 的 FP32 logits。
    ///
    /// # Errors
    /// 上下文超限或 GPU 前向失败时返回错误。
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, EngineError> {
        self.prefill_mm(tokens, None)
    }

    pub fn prefill_mm(
        &mut self,
        tokens: &[u32],
        mm: Option<&MmPrefillData<'_>>,
    ) -> Result<Vec<f32>, EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::new("prefill 输入不能为空"));
        }
        if self.history.len() + tokens.len() > self.max_ctx {
            return Err(EngineError::new(format!(
                "上下文超过最大长度 {}",
                self.max_ctx
            )));
        }
        let t0 = Instant::now();
        let base_pos = self.history.len();
        self.history.extend_from_slice(tokens);
        self.prefill_wait_ms = 0.0;
        self.prefill_plan_ms = 0.0;

        let mut off = 0usize;
        while off < tokens.len() {
            let count = (tokens.len() - off).min(self.ps.cap);
            let m_pad = ceil_div(count, 128) * 128;
            let start_pos = base_pos + off;
            self.fill_broadcast_h_prefill(&tokens[off..off + count], start_pos, mm)?;
            self.prefill_layers_chunk(start_pos, count, m_pad, mm)?;
            off += count;
        }

        let last_count = tokens.len() % self.ps.cap;
        let last_count = if last_count == 0 {
            self.ps.cap.min(tokens.len())
        } else {
            last_count
        };
        let last_x_addr = self.ps.x.offset_addr((last_count - 1) * HIDDEN * 2);
        ops::gemv(
            &self.imm,
            &self.kt,
            self.weights.lm_head.addr(),
            last_x_addr,
            self.ds.logits.addr(),
            VOCAB,
            HIDDEN,
            1,
        )?;
        self.imm
            .copy(self.h_logits.addr(), self.ds.logits.addr(), VOCAB * 2)?;
        self.imm.exec_sync()?;

        let next_pos = self.history.len();
        let head_val =
            i32::try_from(next_pos % 3).map_err(|_| EngineError::new("conv head 转换溢出"))?;
        let n_gdn = self.cfg.n_layer - self.cfg.n_layer / 4;
        let heads: Vec<i32> = vec![head_val; n_gdn];
        self.up
            .upload_to(&self.gdn_heads, bytemuck::cast_slice(&heads))?;
        self.rope_delta = mm.map_or(0, |m| m.rope_delta);
        self.mrope_present = mm.is_some();
        self.prefill_wait_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.logits_f32_from_host()
    }

    fn prefill_layers_chunk(
        &mut self,
        start_pos: usize,
        count: usize,
        m_pad: usize,
        mm: Option<&MmPrefillData<'_>>,
    ) -> Result<(), EngineError> {
        let pos3_ptr = if let Some(m) = mm {
            {
                let dst = self.mrope_host.slice_mut::<i32>()?;
                let sub = dst
                    .get_mut(..count * 3)
                    .ok_or_else(|| EngineError::new("mrope_host 长度不足"))?;
                let pslice = m
                    .pos3
                    .get(start_pos..start_pos + count)
                    .ok_or_else(|| EngineError::new("pos3 切片越界"))?;
                for (i, p) in pslice.iter().enumerate() {
                    sub[i * 3] = p[0];
                    sub[i * 3 + 1] = p[1];
                    sub[i * 3 + 2] = p[2];
                }
            }
            self.imm.copy(
                self.mrope_dev.offset_addr(start_pos * 12),
                self.mrope_host.addr(),
                count * 12,
            )?;
            self.imm.barrier()?;
            self.mrope_dev.addr()
        } else {
            0
        };
        let ple_layer = self.cfg.ple_layer.unwrap_or(1);
        for l in 0..self.cfg.n_layer {
            if l == ple_layer {
                let byte_len = count * HIDDEN * 2;
                {
                    let stage = self.ps.ple_stage.slice_mut::<u8>()?;
                    let slice = stage
                        .get_mut(..byte_len)
                        .ok_or_else(|| EngineError::new("PLE stage 长度不足"))?;
                    self.ple
                        .dequant_range(&self.history, start_pos, count, slice)?;
                }
                self.imm
                    .copy(self.ps.ple_emb_addr(), self.ps.ple_stage.addr(), byte_len)?;
                self.ple_block(&self.imm, self.ps.h.addr(), start_pos, count, m_pad)?;
            }
            let y_prev = if l == 0 { 0 } else { self.ps.moe_out.addr() };
            let inj_prev = if l == 0 { 0 } else { self.ps.inj.addr() };
            self.hc_pre(
                &self.imm,
                &self.weights.layers[l].hc_attn,
                self.hc_bufs_p(),
                count,
                true,
                (y_prev, inj_prev),
            )?;
            if self.weights.layers[l].qsa.is_some() {
                self.qsa_prefill(&self.imm, l, start_pos, count, m_pad, pos3_ptr)?;
            } else {
                self.gdn_prefill(&self.imm, l, start_pos, count, m_pad)?;
            }
            self.hc_pre(
                &self.imm,
                &self.weights.layers[l].hc_mlp,
                self.hc_bufs_p(),
                count,
                true,
                (self.ps.block_out.addr(), self.ps.inj.addr()),
            )?;
            self.moe_prefill(l, count, m_pad)?;
        }
        self.hc_pre(
            &self.imm,
            &self.weights.mixer,
            self.hc_bufs_p(),
            count,
            false,
            (self.ps.moe_out.addr(), self.ps.inj.addr()),
        )?;
        self.imm.exec_sync()?;
        Ok(())
    }

    /// 单 token 步进并返回 FP32 logits。
    ///
    /// # Errors
    /// 上下文超限或 GPU 前向失败时返回错误。
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, EngineError> {
        let t0 = self.step_common(token)?;
        let logits = self.logits_f32_from_host()?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_stats = StepStats {
            gpu_wait_ms: dt,
            plan_ms: 0.0,
            cpu_expert_ms: 0.0,
            step_ms: dt,
        };
        Ok(logits)
    }

    fn step_common(&mut self, token: u32) -> Result<Instant, EngineError> {
        let pos = self.history.len();
        if pos >= self.max_ctx {
            return Err(EngineError::new(format!(
                "解码位置超过最大上下文 {}",
                self.max_ctx
            )));
        }
        self.write_ctrl(pos)?;
        self.history.push(token);
        let mut row = [0u8; HIDDEN * 2];
        self.read_embed_row(token, &mut row)?;
        for g in 0..HC_GROUPS {
            self.h_embed.write_at_bytes(g * HIDDEN * 2, &row)?;
        }
        {
            let stage = self.ps.ple_stage.slice_mut::<u8>()?;
            let slice = stage
                .get_mut(..HIDDEN * 2)
                .ok_or_else(|| EngineError::new("PLE stage 长度不足"))?;
            self.ple.dequant_range(&self.history, pos, 1, slice)?;
        }

        let t0 = Instant::now();
        let handles = self
            .dgraph
            .as_ref()
            .ok_or_else(|| EngineError::new("解码图未初始化"))?
            .token_handles(pos, self.block_topk);
        self.dgraph
            .as_ref()
            .ok_or_else(|| EngineError::new("解码图未初始化"))?
            .begin_token_reset()?;
        self.queue.execute_handles(&handles)?;

        let mut total_hits = 0usize;
        for l in 0..self.cfg.n_layer {
            let hits = {
                let dg = self
                    .dgraph
                    .as_ref()
                    .ok_or_else(|| EngineError::new("解码图未初始化"))?;
                dg.route_ev[l].spin_sync()?;
                let rids = self.h_rids.slice::<i32>()?;
                let mut ids = [0i32; TOP_K];
                ids.copy_from_slice(&rids[l * TOP_K..(l + 1) * TOP_K]);
                self.ecache.prepare_slots_stage(
                    l,
                    &ids,
                    &self.estore,
                    &dg.stage_cls[l],
                    &dg.slots_ev[l],
                )?
            };
            total_hits += hits;
        }
        self.dgraph
            .as_ref()
            .ok_or_else(|| EngineError::new("解码图未初始化"))?
            .head_ev
            .spin_sync()?;
        self.last_hit_rate = f64::from(u32::try_from(total_hits).unwrap_or(0)) / 320.0;
        Ok(t0)
    }

    /// 贪心单 token 步进并返回下一个 token。
    ///
    /// # Errors
    /// 上下文超限或 GPU 前向失败时返回错误。
    pub fn step_greedy(&mut self, token: u32) -> Result<u32, EngineError> {
        let t0 = self.step_common(token)?;
        let next = self
            .dgraph
            .as_ref()
            .ok_or_else(|| EngineError::new("解码图未初始化"))?
            .read_greedy_token()?;
        let dt = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_stats = StepStats {
            gpu_wait_ms: dt,
            plan_ms: 0.0,
            cpu_expert_ms: 0.0,
            step_ms: dt,
        };
        Ok(next)
    }
}
