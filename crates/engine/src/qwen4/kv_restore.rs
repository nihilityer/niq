//! Qwen4 槽位从 SSD/GPU 缓存恢复前缀状态（全量异步与轻量同步）。

use std::fs::File;
use std::sync::Arc;

use nihility_iq_ze::read_at_exact;

use super::Qwen4Model;
use super::kv_pool::KvTensorKind;
use super::kv_snap_fmt::*;
use super::snap_store::SnapMatch;
use super::types::*;
use crate::error::EngineError;

#[derive(Debug, Clone, Copy)]
pub struct RestoreItem {
    pub qi: usize,
    pub kind: KvTensorKind,
    pub start_unit: usize,
    pub count_units: usize,
    /// 单头序号
    pub kv_head: Option<usize>,
}

pub struct RestorePlan {
    pub id: u64,
    pub snapshot_id: u64,
    pub token_len: usize,
    pub tokens: Arc<[u32]>,
    pub chain_digests: Vec<[u8; 32]>,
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

        let head_bytes = QSA_HEAD_DIM * 2;
        let mut pending: Vec<(RestoreItem, usize, usize)> = Vec::new();
        let mut push_item = |it: RestoreItem, off: usize, bytes: usize| {
            pending.push((it, off, bytes));
        };
        for qi in 0..self.kv_pool.n_qsa {
            for &(u0, u1) in &intervals {
                let mut s = u0;
                while s < u1 {
                    let c0 = (s / KV_XFER_TOKENS) * KV_XFER_TOKENS;
                    let fc_len = (c0 + KV_XFER_TOKENS).min(l) - c0;
                    let e = (c0 + KV_XFER_TOKENS).min(u1);
                    let cu = e - s;
                    for (part, kind) in [(0usize, KvTensorKind::K), (1, KvTensorKind::V)] {
                        for h in 0..QSA_KV_HEADS {
                            let off = layout.part_off(qi, part)
                                + c0 * K_BPT
                                + h * (fc_len * head_bytes)
                                + (s - c0) * head_bytes;
                            push_item(
                                RestoreItem {
                                    qi,
                                    kind,
                                    start_unit: s,
                                    count_units: cu,
                                    kv_head: Some(h),
                                },
                                off,
                                cu * head_bytes,
                            );
                        }
                    }
                    push_item(
                        RestoreItem {
                            qi,
                            kind: KvTensorKind::Ik,
                            start_unit: s,
                            count_units: cu,
                            kv_head: None,
                        },
                        layout.part_off(qi, 2) + s * IK_BPT,
                        cu * IK_BPT,
                    );
                    let b0 = s / BLOCK_SIZE;
                    let b1 = e.min(l - l % BLOCK_SIZE) / BLOCK_SIZE;
                    if b1 > b0 {
                        push_item(
                            RestoreItem {
                                qi,
                                kind: KvTensorKind::Ck,
                                start_unit: b0,
                                count_units: b1 - b0,
                                kv_head: None,
                            },
                            layout.part_off(qi, 3) + b0 * CK_BPB,
                            (b1 - b0) * CK_BPB,
                        );
                    }
                    s = e;
                }
            }
        }

        let mut items = Vec::with_capacity(pending.len());
        let mut ranges = Vec::with_capacity(pending.len());
        for (tag, (it, off, bytes)) in pending.into_iter().enumerate() {
            items.push(it);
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
            chain_digests: m.chain_digests.iter().take(full_pages).copied().collect(),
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
        if let Some(h) = it.kv_head {
            let (pool_base, head_dim, _, _, _, pool_tokens) =
                self.kv_pool.kind_params(it.qi, it.kind);
            let head_bytes = head_dim * 2;
            if data.len() != it.count_units * head_bytes {
                return Err(EngineError::new("单头恢复块字节长度不符"));
            }
            self.kv_pool.staging_host.write_bytes(data)?;
            let end_tok = it.start_unit + it.count_units;
            let mut seg = it.start_unit;
            while seg < end_tok {
                let pi = seg / KV_PAGE_TOKENS;
                let seg_end = ((pi + 1) * KV_PAGE_TOKENS).min(end_tok);
                let pid = *self.slot_meta[slot]
                    .page_ids
                    .get(pi)
                    .ok_or_else(|| EngineError::new("恢复物理页缺失"))?;
                let pid_us =
                    usize::try_from(pid).map_err(|_| EngineError::new("物理页号转换失败"))?;
                let phys_t = pid_us * KV_PAGE_TOKENS + (seg - pi * KV_PAGE_TOKENS);
                let dst = pool_base + (h * pool_tokens + phys_t) * head_bytes;
                let src = self.kv_pool.staging_host.addr() + (seg - it.start_unit) * head_bytes;
                self.imm.copy(dst, src, (seg_end - seg) * head_bytes)?;
                seg = seg_end;
            }
            self.imm.exec_sync()?;
        } else {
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
        }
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
            self.slots_buf.gdn_s_slot_addr(self.phys_slot[slot]),
        )?;
        self.read_into_dev(
            &plan.file,
            layout.gdn_cs_off,
            GDN_LAYERS * GDN_CS_LAYER_BYTES,
            self.slots_buf.gdn_cs_slot_addr(self.phys_slot[slot]),
        )?;
        self.read_into_dev(
            &plan.file,
            layout.ple_conv_off,
            PLE_CONV_BYTES,
            self.slots_buf.ple_conv_addr(self.phys_slot[slot]),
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
            m.mrope_present = plan.rope_delta != 0;
            m.last_logits = Some(logits);
            m.logits_fresh = true;
            m.last_hidden = None;
            m.chain_digests = plan.chain_digests.clone();
            m.fill_hash_hist_fallback();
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

    pub fn restore_light_checkpoint(
        &mut self,
        slot: usize,
        m: &SnapMatch,
    ) -> Result<(), EngineError> {
        if m.kind != 1
            || m.token_len == 0
            || !m.token_len.is_multiple_of(KV_PAGE_TOKENS)
            || m.token_len > self.max_ctx
        {
            return Err(EngineError::new("轻量前缀检查点参数非法"));
        }
        self.release_and_clear_slot(slot)?;
        let l = m.token_len;
        let num_pages = l / KV_PAGE_TOKENS;
        if m.chain_digests.len() < num_pages {
            return Err(EngineError::new("轻量检查点页摘要数量不足"));
        }
        let mut page_ids = Vec::with_capacity(num_pages);
        for d in m.chain_digests.iter().take(num_pages) {
            let pid = self
                .kv_pool
                .cached_page(d)
                .ok_or_else(|| EngineError::new("轻量检查点的 KV 页已不在显存缓存中"))?;
            self.kv_pool.retain_page(pid)?;
            page_ids.push(pid);
        }
        self.slot_meta[slot].page_ids = page_ids;
        self.kv_pool.upload_ptable(&self.slot_meta, &self.imm)?;

        let layout = SnapLayout::with_kind(l, m.header_bytes, 1);
        self.read_into_dev(
            &m.file,
            layout.gdn_s_off,
            GDN_LAYERS * GDN_S_LAYER_BYTES,
            self.slots_buf.gdn_s_slot_addr(self.phys_slot[slot]),
        )?;
        self.read_into_dev(
            &m.file,
            layout.gdn_cs_off,
            GDN_LAYERS * GDN_CS_LAYER_BYTES,
            self.slots_buf.gdn_cs_slot_addr(self.phys_slot[slot]),
        )?;
        self.read_into_dev(
            &m.file,
            layout.ple_conv_off,
            PLE_CONV_BYTES,
            self.slots_buf.ple_conv_addr(self.phys_slot[slot]),
        )?;
        let mut lbuf = vec![0u8; VOCAB * 4];
        read_at_exact(
            &m.file,
            &mut lbuf,
            u64::try_from(layout.logits_off).map_err(|_| EngineError::new("偏移溢出"))?,
        )?;
        let logits: Vec<f32> = lbuf
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        {
            let sm = &mut self.slot_meta[slot];
            sm.history = m.tokens.as_ref().to_vec();
            sm.rope_delta = m.rope_delta;
            sm.mrope_present = m.rope_delta != 0;
            sm.last_logits = Some(logits);
            sm.logits_fresh = true;
            sm.last_hidden = None;
            sm.chain_digests = m.chain_digests.iter().take(num_pages).copied().collect();
            sm.fill_hash_hist_fallback();
        }
        Ok(())
    }
}
