//! 执行槽位的循环/卷积状态存储与槽位元数据。

use nihility_iq_ze::{DevBuf, ZeContext, ZeList};

use super::types::*;
use crate::error::EngineError;

#[derive(Debug, Default)]
pub struct SlotMeta {
    /// token 历史
    pub history: Vec<u32>,
    /// mRoPE 偏移
    pub rope_delta: i32,
    /// 是否三维位置
    pub mrope_present: bool,
    /// 逻辑页表
    pub page_ids: Vec<u32>,
    /// 满页链哈希
    pub chain_digests: Vec<[u8; 32]>,
    /// 每 token 三维位置
    pub pos3_hist: Vec<[i32; 3]>,
    /// 每 token 特征行摘要
    pub fdig_hist: Vec<[u8; 32]>,
    /// 对齐末尾 logits
    pub last_logits: Option<Vec<f32>>,
    /// logits 新鲜标记
    pub logits_fresh: bool,
    /// 对齐末尾 hidden
    pub last_hidden: Option<Vec<f32>>,
}

impl SlotMeta {
    pub fn update_chain_digests(&mut self) {
        while (self.chain_digests.len() + 1) * KV_PAGE_TOKENS <= self.history.len() {
            let pi = self.chain_digests.len();
            let start = pi * KV_PAGE_TOKENS;
            let end = start + KV_PAGE_TOKENS;
            let prev = self.chain_digests.last();
            let d = super::kv_hash::hist_range_digest(
                prev,
                &self.history[start..end],
                &self.pos3_hist[start..end],
                &self.fdig_hist[start..end],
            );
            self.chain_digests.push(d);
        }
    }

    pub fn tail_digest(&self) -> [u8; 32] {
        let full_pages = self.chain_digests.len();
        let start = full_pages * KV_PAGE_TOKENS;
        if start >= self.history.len() {
            return self
                .chain_digests
                .last()
                .copied()
                .unwrap_or(super::kv_hash::ZERO_DIGEST);
        }
        super::kv_hash::hist_range_digest(
            self.chain_digests.last(),
            &self.history[start..],
            &self.pos3_hist[start..],
            &self.fdig_hist[start..],
        )
    }

    pub fn fill_hash_hist_fallback(&mut self) {
        let target = self.history.len();
        while self.pos3_hist.len() < target {
            let p = i32::try_from(self.pos3_hist.len()).unwrap_or(i32::MAX);
            let r = p.saturating_add(self.rope_delta);
            self.pos3_hist.push([r, r, r]);
            self.fdig_hist.push(super::kv_hash::ZERO_DIGEST);
        }
        self.pos3_hist.truncate(target);
        self.fdig_hist.truncate(target);
    }

    pub fn clear_runtime(&mut self) {
        self.history.clear();
        self.rope_delta = 0;
        self.mrope_present = false;
        self.chain_digests.clear();
        self.pos3_hist.clear();
        self.fdig_hist.clear();
        self.last_logits = None;
        self.logits_fresh = false;
        self.last_hidden = None;
    }
}

#[derive(Debug)]
pub struct SlotStorage {
    gdn_s: DevBuf,
    gdn_cs: DevBuf,
    ple_conv: DevBuf,
    swap_tmp: DevBuf,
    gdn_s_slot_bytes: usize,
    gdn_cs_slot_bytes: usize,
    max_batch: usize,
}

impl SlotStorage {
    pub fn new(ctx: &ZeContext, max_batch: usize) -> Result<Self, EngineError> {
        let gdn_s_slot_bytes = GDN_LAYERS * GDN_S_LAYER_BYTES;
        let gdn_cs_slot_bytes = GDN_LAYERS * GDN_CS_LAYER_BYTES;
        let gdn_s = ctx.alloc_device(max_batch * gdn_s_slot_bytes)?;
        let gdn_cs = ctx.alloc_device(max_batch * gdn_cs_slot_bytes)?;
        let ple_conv = ctx.alloc_device(max_batch * PLE_CONV_BYTES)?;
        let tmp_bytes = gdn_s_slot_bytes.max(gdn_cs_slot_bytes).max(PLE_CONV_BYTES);
        let swap_tmp = ctx.alloc_device(tmp_bytes)?;
        Ok(Self {
            gdn_s,
            gdn_cs,
            ple_conv,
            swap_tmp,
            gdn_s_slot_bytes,
            gdn_cs_slot_bytes,
            max_batch,
        })
    }

    pub fn gdn_s_slot_addr(&self, slot: usize) -> usize {
        self.gdn_s.offset_addr(slot * self.gdn_s_slot_bytes)
    }

    pub fn gdn_cs_slot_addr(&self, slot: usize) -> usize {
        self.gdn_cs.offset_addr(slot * self.gdn_cs_slot_bytes)
    }

    pub fn ple_conv_addr(&self, slot: usize) -> usize {
        self.ple_conv.offset_addr(slot * PLE_CONV_BYTES)
    }

    pub fn clear_all(&self, imm: &ZeList) -> Result<(), EngineError> {
        imm.zero(self.gdn_s.addr(), self.gdn_s.size())?;
        imm.zero(self.gdn_cs.addr(), self.gdn_cs.size())?;
        imm.zero(self.ple_conv.addr(), self.ple_conv.size())?;
        imm.exec_sync()?;
        Ok(())
    }

    pub fn clear_slot(&self, slot: usize, imm: &ZeList) -> Result<(), EngineError> {
        if slot >= self.max_batch {
            return Err(EngineError::new("槽位索引越界"));
        }
        imm.zero(self.gdn_s_slot_addr(slot), self.gdn_s_slot_bytes)?;
        imm.zero(self.gdn_cs_slot_addr(slot), self.gdn_cs_slot_bytes)?;
        imm.zero(self.ple_conv_addr(slot), PLE_CONV_BYTES)?;
        imm.exec_sync()?;
        Ok(())
    }

    pub fn swap_slots(&self, a: usize, b: usize, imm: &ZeList) -> Result<(), EngineError> {
        if a == b {
            return Ok(());
        }
        if a >= self.max_batch || b >= self.max_batch {
            return Err(EngineError::new("交换槽位索引越界"));
        }
        for (base, stride) in [
            (self.gdn_s.addr(), self.gdn_s_slot_bytes),
            (self.gdn_cs.addr(), self.gdn_cs_slot_bytes),
            (self.ple_conv.addr(), PLE_CONV_BYTES),
        ] {
            let aa = base + a * stride;
            let bb = base + b * stride;
            imm.copy(self.swap_tmp.addr(), aa, stride)?;
            imm.copy(aa, bb, stride)?;
            imm.copy(bb, self.swap_tmp.addr(), stride)?;
        }
        imm.exec_sync()?;
        Ok(())
    }
}
