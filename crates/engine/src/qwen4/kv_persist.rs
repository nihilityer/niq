//! Qwen4 模型槽位的 KV+GDN 快照保存与分页恢复。

use std::fs::File;
use std::sync::Arc;

use nihility_iq_ze::read_at_exact;

use super::Qwen4Model;
use super::kv_pool::KvTensorKind;
use super::kv_snap_fmt::*;
use super::snap_store::{KvSnapshotStore, SnapMatch};
use super::types::*;
use crate::error::EngineError;

#[derive(Debug, Clone, Copy)]
pub struct RestoreItem {
    pub qi: usize,
    pub kind: KvTensorKind,
    pub start_unit: usize,
    pub count_units: usize,
}

pub struct RestorePlan {
    pub id: u64,
    pub snapshot_id: u64,
    pub token_len: usize,
    pub tokens: Arc<[u32]>,
    pub file: Arc<File>,
    pub header_bytes: usize,
    pub rope_delta: i32,
    pub remaining: usize,
    pub received: Vec<bool>,
    pub items: Vec<RestoreItem>,
    pub pages_to_cache: Vec<(u32, [u8; 32])>,
    pub gpu_cached_pages: usize,
}

impl std::fmt::Debug for RestorePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RestorePlan")
            .field("token_len", &self.token_len)
            .field("remaining", &self.remaining)
            .finish_non_exhaustive()
    }
}

impl Qwen4Model {
    fn snap_ref(&self) -> Result<&KvSnapshotStore, EngineError> {
        self.snapshots
            .as_ref()
            .ok_or_else(|| EngineError::new("SSD 快照缓存未启用"))
    }

    pub const fn snap_enabled(&self) -> bool {
        self.snapshots.is_some()
    }

    pub fn snap_entry_count(&self) -> usize {
        self.snapshots
            .as_ref()
            .map_or(0, KvSnapshotStore::entry_count)
    }

    pub fn poll_snap_acks(&mut self) -> Result<(), EngineError> {
        if let Some(st) = self.snapshots.as_mut() {
            st.poll_acks()?;
        }
        Ok(())
    }

    pub fn shutdown_snapshots(&mut self) {
        if let Some(mut st) = self.snapshots.take() {
            st.shutdown();
        }
    }

    fn send_dev_section(
        &self,
        store: &KvSnapshotStore,
        dev_addr: usize,
        total_bytes: usize,
    ) -> Result<(), EngineError> {
        let cap = self.kv_pool.staging_host.size();
        let mut off = 0usize;
        while off < total_bytes {
            let n = (total_bytes - off).min(cap);
            self.imm
                .copy(self.kv_pool.staging_host.addr(), dev_addr + off, n)?;
            self.imm.exec_sync()?;
            let s = self.kv_pool.staging_host.slice::<u8>()?;
            let view = s.get(..n).ok_or_else(|| EngineError::new("暂存切片越界"))?;
            store.write_chunk(view.to_vec())?;
            off += n;
        }
        Ok(())
    }

    pub fn save_slot_snapshot(&mut self, slot: usize) -> Result<bool, EngineError> {
        if self.snapshots.is_none() {
            return Ok(false);
        }
        if slot >= self.max_batch {
            return Err(EngineError::new("保存快照槽位越界"));
        }
        self.slot_meta[slot].update_chain_digests();
        let logits = self.slot_meta[slot]
            .last_logits
            .clone()
            .ok_or_else(|| EngineError::new("保存快照缺少对齐 logits"))?;
        let history = self.slot_meta[slot].history.clone();
        if history.is_empty() || logits.len() != VOCAB {
            return Err(EngineError::new("保存快照状态不完整"));
        }
        self.kv_pool.upload_ptable(&self.slot_meta, &self.imm)?;
        let chain_digests = self.slot_meta[slot].chain_digests.clone();
        let rope_delta = self.slot_meta[slot].rope_delta;
        let key_opt = {
            let st = self
                .snapshots
                .as_mut()
                .ok_or_else(|| EngineError::new("快照存储缺失"))?;
            st.prepare_save(&history, chain_digests, rope_delta)?
        };
        let Some(key_hex) = key_opt else {
            return Ok(false);
        };

        let res = self.stream_snapshot_sections(slot, &history, &logits);
        match res {
            Ok(()) => {
                self.snap_ref()?.end_save()?;
                Ok(true)
            }
            Err(e) => {
                if let Some(st) = self.snapshots.as_mut() {
                    st.cancel_save(&key_hex);
                }
                Err(e)
            }
        }
    }

    fn stream_snapshot_sections(
        &self,
        slot: usize,
        history: &[u32],
        logits: &[f32],
    ) -> Result<(), EngineError> {
        let store = self.snap_ref()?;
        let l = history.len();
        let ptable = self.kv_pool.ptable_row_addr(slot);
        store.write_chunk(bytemuck::cast_slice(history).to_vec())?;
        self.send_dev_section(
            store,
            self.slots_buf.gdn_s_slot_addr(slot),
            GDN_LAYERS * GDN_S_LAYER_BYTES,
        )?;
        self.send_dev_section(
            store,
            self.slots_buf.gdn_cs_slot_addr(slot),
            GDN_LAYERS * GDN_CS_LAYER_BYTES,
        )?;
        self.send_dev_section(store, self.slots_buf.ple_conv_addr(slot), PLE_CONV_BYTES)?;
        store.write_chunk(bytemuck::cast_slice(logits).to_vec())?;

        for qi in 0..self.kv_pool.n_qsa {
            for kind in [KvTensorKind::K, KvTensorKind::V, KvTensorKind::Ik] {
                let mut u = 0usize;
                while u < l {
                    let cu = (l - u).min(KV_XFER_TOKENS);
                    let bytes = self
                        .kv_pool
                        .gather_to_vec(&self.imm, &self.kt, qi, kind, u, cu, ptable)?;
                    store.write_chunk(bytes)?;
                    u += cu;
                }
            }
            let cb_total = l / BLOCK_SIZE;
            let mut b = 0usize;
            while b < cb_total {
                let bc = (cb_total - b).min(KV_XFER_TOKENS);
                let bytes = self.kv_pool.gather_to_vec(
                    &self.imm,
                    &self.kt,
                    qi,
                    KvTensorKind::Ck,
                    b,
                    bc,
                    ptable,
                )?;
                store.write_chunk(bytes)?;
                b += bc;
            }
        }
        Ok(())
    }

    pub fn find_snapshot_for_prompt(
        &mut self,
        prompt: &[u32],
    ) -> Result<Option<SnapMatch>, EngineError> {
        let Some(st) = self.snapshots.as_mut() else {
            return Ok(None);
        };
        st.poll_acks()?;
        Ok(st.find_prefix(prompt))
    }

    pub fn release_snap_ref(&mut self, snapshot_id: u64) -> Result<(), EngineError> {
        if let Some(st) = self.snapshots.as_mut() {
            st.release_ref(snapshot_id)?;
        }
        Ok(())
    }

    pub fn start_slot_restore(
        &mut self,
        slot: usize,
        m: &SnapMatch,
    ) -> Result<RestorePlan, EngineError> {
        self.release_and_clear_slot(slot)?;
        let l = m.token_len;
        if l == 0 || l > self.max_ctx || m.chain_digests.len() < l / KV_PAGE_TOKENS {
            return Err(EngineError::new("恢复快照长度或页摘要异常"));
        }
        let layout = SnapLayout::new(l, m.header_bytes);
        let full_pages = l / KV_PAGE_TOKENS;
        let num_pages = ceil_div(l, KV_PAGE_TOKENS);
        let mut page_ids = Vec::with_capacity(num_pages);
        let mut need_ssd = Vec::with_capacity(num_pages);
        let mut pages_to_cache: Vec<(u32, [u8; 32])> = Vec::new();
        let mut gpu_cached_pages = 0usize;

        for pi in 0..num_pages {
            if pi < full_pages {
                if let Some(d) = m.chain_digests.get(pi).copied() {
                    if let Some(pgpu) = self.kv_pool.cached_page(&d) {
                        self.kv_pool.retain_page(pgpu)?;
                        page_ids.push(pgpu);
                        need_ssd.push(false);
                        gpu_cached_pages += 1;
                        continue;
                    }
                    let pnew = self.kv_pool.alloc_private(false)?;
                    page_ids.push(pnew);
                    pages_to_cache.push((pnew, d));
                    need_ssd.push(true);
                    continue;
                }
                return Err(EngineError::new("快照满页缺少摘要"));
            }
            let ptail = self.kv_pool.alloc_private(false)?;
            page_ids.push(ptail);
            need_ssd.push(true);
        }

        let mut intervals: Vec<(usize, usize)> = Vec::new();
        let mut pi = 0usize;
        while pi < num_pages {
            if !need_ssd[pi] {
                pi += 1;
                continue;
            }
            let start_pi = pi;
            while pi < num_pages && need_ssd[pi] {
                pi += 1;
            }
            let u0 = start_pi * KV_PAGE_TOKENS;
            let u1 = (pi * KV_PAGE_TOKENS).min(l);
            let mut u = u0;
            while u < u1 {
                let e = (u + KV_XFER_TOKENS).min(u1);
                intervals.push((u, e));
                u = e;
            }
        }

        let mut items = Vec::new();
        for qi in 0..self.kv_pool.n_qsa {
            for &(u0, u1) in &intervals {
                let cu = u1 - u0;
                items.push(RestoreItem {
                    qi,
                    kind: KvTensorKind::K,
                    start_unit: u0,
                    count_units: cu,
                });
                items.push(RestoreItem {
                    qi,
                    kind: KvTensorKind::V,
                    start_unit: u0,
                    count_units: cu,
                });
                items.push(RestoreItem {
                    qi,
                    kind: KvTensorKind::Ik,
                    start_unit: u0,
                    count_units: cu,
                });
                let b0 = u0 / BLOCK_SIZE;
                let b1 = u1.min(l - l % BLOCK_SIZE) / BLOCK_SIZE;
                if b1 > b0 {
                    items.push(RestoreItem {
                        qi,
                        kind: KvTensorKind::Ck,
                        start_unit: b0,
                        count_units: b1 - b0,
                    });
                }
            }
        }

        let mut ranges = Vec::with_capacity(items.len());
        for (tag, it) in items.iter().enumerate() {
            let (off, bytes) = match it.kind {
                KvTensorKind::K => (
                    layout.part_off(it.qi, 0) + it.start_unit * K_BPT,
                    it.count_units * K_BPT,
                ),
                KvTensorKind::V => (
                    layout.part_off(it.qi, 1) + it.start_unit * K_BPT,
                    it.count_units * K_BPT,
                ),
                KvTensorKind::Ik => (
                    layout.part_off(it.qi, 2) + it.start_unit * IK_BPT,
                    it.count_units * IK_BPT,
                ),
                KvTensorKind::Ck => (
                    layout.part_off(it.qi, 3) + it.start_unit * CK_BPB,
                    it.count_units * CK_BPB,
                ),
            };
            ranges.push((
                tag,
                u64::try_from(off).map_err(|_| EngineError::new("偏移溢出"))?,
                bytes,
            ));
        }

        self.slot_meta[slot].page_ids = page_ids;
        self.kv_pool.upload_ptable(&self.slot_meta, &self.imm)?;
        let restore_id = self.next_restore_id;
        self.next_restore_id = self.next_restore_id.wrapping_add(1);
        if let Err(e) = self
            .snap_ref()?
            .submit_reads(restore_id, Arc::clone(&m.file), ranges)
        {
            self.kv_pool.release_slot_pages(&mut self.slot_meta[slot])?;
            self.slot_meta[slot].page_ids.clear();
            drop(self.kv_pool.upload_ptable(&self.slot_meta, &self.imm));
            return Err(e);
        }

        Ok(RestorePlan {
            id: restore_id,
            snapshot_id: m.id,
            token_len: l,
            tokens: Arc::clone(&m.tokens),
            file: Arc::clone(&m.file),
            header_bytes: m.header_bytes,
            rope_delta: m.rope_delta,
            remaining: items.len(),
            received: vec![false; items.len()],
            items,
            pages_to_cache,
            gpu_cached_pages,
        })
    }

    pub fn recv_restore_chunk(&self) -> Result<Option<(u64, usize, Vec<u8>)>, EngineError> {
        let Some(store) = self.snapshots.as_ref() else {
            return Ok(None);
        };
        Ok(store.recv_chunk()?.map(|c| (c.restore_id, c.tag, c.data)))
    }

    pub fn scatter_restore_chunk(
        &mut self,
        slot: usize,
        plan: &mut RestorePlan,
        tag: usize,
        data: &[u8],
    ) -> Result<(), EngineError> {
        if tag >= plan.items.len() || plan.received[tag] {
            return Err(EngineError::new("恢复快照块编号非法或重复"));
        }
        let it = plan.items[tag];
        let ptable = self.kv_pool.ptable_row_addr(slot);
        self.kv_pool.scatter_from_vec(
            &self.imm,
            &self.kt,
            it.qi,
            it.kind,
            it.start_unit,
            it.count_units,
            ptable,
            data,
        )?;
        plan.received[tag] = true;
        plan.remaining = plan
            .remaining
            .checked_sub(1)
            .ok_or_else(|| EngineError::new("恢复快照计数下溢"))?;
        Ok(())
    }

    fn read_into_dev(
        &mut self,
        file: &File,
        off: usize,
        len: usize,
        dst_dev: usize,
    ) -> Result<(), EngineError> {
        let mut buf = vec![0u8; len];
        let uoff = u64::try_from(off).map_err(|_| EngineError::new("偏移溢出"))?;
        read_at_exact(file, &mut buf, uoff)?;
        self.up.upload_addr(dst_dev, &buf)?;
        Ok(())
    }

    pub fn finish_slot_restore(
        &mut self,
        slot: usize,
        plan: &RestorePlan,
    ) -> Result<(), EngineError> {
        if plan.remaining != 0 {
            return Err(EngineError::new("快照数据未收齐不能完成恢复"));
        }
        let layout = SnapLayout::new(plan.token_len, plan.header_bytes);
        self.read_into_dev(
            &plan.file,
            layout.gdn_s_off,
            GDN_LAYERS * GDN_S_LAYER_BYTES,
            self.slots_buf.gdn_s_slot_addr(slot),
        )?;
        self.read_into_dev(
            &plan.file,
            layout.gdn_cs_off,
            GDN_LAYERS * GDN_CS_LAYER_BYTES,
            self.slots_buf.gdn_cs_slot_addr(slot),
        )?;
        self.read_into_dev(
            &plan.file,
            layout.ple_conv_off,
            PLE_CONV_BYTES,
            self.slots_buf.ple_conv_addr(slot),
        )?;
        let mut lbuf = vec![0u8; VOCAB * 4];
        read_at_exact(
            &plan.file,
            &mut lbuf,
            u64::try_from(layout.logits_off).map_err(|_| EngineError::new("偏移溢出"))?,
        )?;
        let logits: Vec<f32> = lbuf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();

        for (p, d) in &plan.pages_to_cache {
            self.kv_pool.register_cached(*d, *p)?;
        }
        {
            let m = &mut self.slot_meta[slot];
            m.history = plan.tokens.as_ref().to_vec();
            m.rope_delta = plan.rope_delta;
            m.mrope_present = false;
            m.last_logits = Some(logits);
            m.chain_digests.clear();
            m.update_chain_digests();
        }
        self.kv_pool.upload_ptable(&self.slot_meta, &self.imm)?;
        Ok(())
    }

    pub fn abort_slot_restore(
        &mut self,
        slot: usize,
        plan: &RestorePlan,
    ) -> Result<(), EngineError> {
        let sid = plan.snapshot_id;
        self.release_and_clear_slot(slot)?;
        self.release_snap_ref(sid)?;
        Ok(())
    }
}
