//! 按槽位的分页分块 Prefill。

use crate::error::EngineError;
use std::time::Instant;

use super::hc::HcBufs;
use super::ple_fwd::PleBufs;
use super::types::*;
use super::{MmPrefillData, Qwen4Model};
use nihility_iq_kernels::qwen4::ops;

impl Qwen4Model {
    pub(crate) fn hc_bufs_p(&self) -> HcBufs {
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

    pub(crate) fn prefill_slot_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        mm: Option<&MmPrefillData<'_>>,
        emergency_pages: bool,
        want_logits: bool,
    ) -> Result<(), EngineError> {
        if tokens.is_empty() || slot >= self.max_batch {
            return Err(EngineError::new("prefill 槽位或输入非法"));
        }
        if count_exceeds(tokens.len(), self.ps.cap) {
            return Err(EngineError::new("单块 prefill 长度超出 scratch 容量"));
        }
        let start_pos = self.slot_meta[slot].history.len();
        if start_pos + tokens.len() > self.max_ctx {
            return Err(EngineError::new(format!(
                "上下文超过最大长度 {}",
                self.max_ctx
            )));
        }
        let t0 = Instant::now();
        self.kv_pool.prepare_pages_for_range(
            &mut self.slot_meta[slot],
            start_pos,
            tokens.len(),
            emergency_pages,
            &self.imm,
        )?;
        self.kv_pool.upload_ptable(&self.slot_meta, &self.imm)?;
        self.slot_meta[slot].history.extend_from_slice(tokens);
        let mm_hash = mm.map(|m| super::kv_hash::MmHashRef {
            pos3: m.pos3,
            feat_row_at: m.feat_row_at,
            row_digests: m.row_digests,
        });
        let rd = mm.map_or(0, |m| m.rope_delta);
        for i in 0..tokens.len() {
            let (p3, fd) = super::kv_hash::token_pos3_fig(start_pos + i, rd, mm_hash.as_ref())?;
            self.slot_meta[slot].pos3_hist.push(p3);
            self.slot_meta[slot].fdig_hist.push(fd);
        }

        let count = tokens.len();
        let m_pad = ceil_div(count, 128) * 128;
        self.fill_broadcast_h_prefill(tokens, start_pos, mm)?;
        self.prefill_layers_chunk(slot, start_pos, count, m_pad, mm)?;

        let last_x_addr = self.ps.x.offset_addr((count - 1) * HIDDEN * 2);
        self.imm
            .copy(self.h_hidden.addr(), last_x_addr, HIDDEN * 2)?;
        if want_logits {
            ops::gemv(
                &self.imm,
                &self.kt,
                self.weights.lm_head.addr(),
                last_x_addr,
                self.bs.logits.addr(),
                VOCAB,
                HIDDEN,
                1,
            )?;
            self.imm
                .copy(self.h_logits.addr(), self.bs.logits.addr(), VOCAB * 2)?;
        }
        self.imm.exec_sync()?;

        let raw_h = self.h_hidden.slice::<u8>()?;
        let mut last_h = vec![0.0f32; HIDDEN];
        for (i, v) in last_h.iter_mut().enumerate() {
            let o = i * 2;
            let u = u16::from_le_bytes([raw_h[o], raw_h[o + 1]]);
            *v = f32::from_bits(u32::from(u) << 16);
        }
        self.slot_meta[slot].last_hidden = Some(last_h);

        self.slot_meta[slot].mrope_present = mm.is_some();
        self.slot_meta[slot].rope_delta = rd;
        self.slot_meta[slot].update_chain_digests();
        self.kv_pool.register_full_pages(&self.slot_meta[slot])?;
        self.prefill_wait_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if want_logits {
            let logits = self.logits_row_to_f32(0)?;
            self.slot_meta[slot].last_logits = Some(logits);
            self.slot_meta[slot].logits_fresh = true;
        } else {
            self.slot_meta[slot].last_logits = None;
            self.slot_meta[slot].logits_fresh = false;
        }
        Ok(())
    }

    fn prefill_layers_chunk(
        &mut self,
        slot: usize,
        start_pos: usize,
        count: usize,
        m_pad: usize,
        mm: Option<&MmPrefillData<'_>>,
    ) -> Result<(), EngineError> {
        let rope_delta = self.slot_meta[slot].rope_delta;
        self.write_slot_ctrl(slot, start_pos, start_pos + count, rope_delta)?;
        let ctrl_dev = self.d_ctrl.offset_addr(slot * 64);
        self.imm
            .copy(ctrl_dev, self.h_ctrl.offset_addr(slot * 64), 64)?;
        self.imm.barrier()?;

        let pos3_ptr = if let Some(m) = mm {
            let pos3_base = start_pos & !3usize;
            let n_pos3 = start_pos + count - pos3_base;
            {
                let dst = self.mrope_host.slice_mut::<i32>()?;
                let sub = dst
                    .get_mut(..n_pos3 * 3)
                    .ok_or_else(|| EngineError::new("mrope_host 长度不足"))?;
                let pslice = m
                    .pos3
                    .get(pos3_base..pos3_base + n_pos3)
                    .ok_or_else(|| EngineError::new("pos3 切片越界"))?;
                for (i, p) in pslice.iter().enumerate() {
                    sub[i * 3] = p[0];
                    sub[i * 3 + 1] = p[1];
                    sub[i * 3 + 2] = p[2];
                }
            }
            self.imm.copy(
                self.mrope_dev.offset_addr(pos3_base * 12),
                self.mrope_host.addr(),
                n_pos3 * 12,
            )?;
            self.imm.barrier()?;
            self.mrope_dev.addr()
        } else {
            0
        };

        let ple_layer = self.cfg.ple_layer.unwrap_or(1);
        let ptable_addr = self.kv_pool.ptable_row_addr(slot);
        let gdn_s_base = self.slots_buf.gdn_s_slot_addr(self.phys_slot[slot]);
        let gdn_cs_base = self.slots_buf.gdn_cs_slot_addr(self.phys_slot[slot]);
        let ple_conv_slot = self.slots_buf.ple_conv_addr(self.phys_slot[slot]);

        for l in 0..self.cfg.n_layer {
            if l == ple_layer {
                let byte_len = count * HIDDEN * 2;
                {
                    let stage = self.ps.ple_stage.slice_mut::<u8>()?;
                    let slice = stage
                        .get_mut(..byte_len)
                        .ok_or_else(|| EngineError::new("PLE stage 长度不足"))?;
                    self.ple.dequant_range(
                        &self.slot_meta[slot].history,
                        start_pos,
                        count,
                        slice,
                    )?;
                }
                self.imm
                    .copy(self.ps.ple_emb_addr(), self.ps.ple_stage.addr(), byte_len)?;
                self.ple_block(
                    &self.imm,
                    self.ps.h.addr(),
                    start_pos,
                    count,
                    m_pad,
                    PleBufs {
                        emb: self.ps.ple_emb_addr(),
                        key: self.ps.ple_key_addr(),
                        val: self.ps.ple_val_addr(),
                        kn: self.ps.n.addr(),
                        qn: self.ps.mix_up.addr(),
                        conv: ple_conv_slot,
                    },
                )?;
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
                self.qsa_prefill(
                    &self.imm,
                    l,
                    start_pos,
                    count,
                    m_pad,
                    ctrl_dev,
                    ptable_addr,
                    pos3_ptr,
                )?;
            } else {
                self.gdn_prefill(
                    &self.imm,
                    l,
                    start_pos,
                    count,
                    m_pad,
                    gdn_s_base,
                    gdn_cs_base,
                )?;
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
}

const fn count_exceeds(a: usize, b: usize) -> bool {
    a > b
}
