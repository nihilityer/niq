//! Qwen4 模型槽位的 KV+GDN 快照保存与分页恢复。

use super::Qwen4Model;
use super::kv_pool::KvTensorKind;
use super::snap_store::{KvSnapshotStore, SnapMatch};
use super::types::*;
use crate::error::EngineError;

impl Qwen4Model {
    pub(super) fn snap_ref(&self) -> Result<&KvSnapshotStore, EngineError> {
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

    pub fn save_full_snapshot(&mut self, slot: usize) -> Result<bool, EngineError> {
        self.save_slot_snapshot_kind(slot, 0)
    }

    pub fn save_light_checkpoint(&mut self, slot: usize) -> Result<bool, EngineError> {
        self.save_slot_snapshot_kind(slot, 1)
    }

    fn save_slot_snapshot_kind(&mut self, slot: usize, kind: u32) -> Result<bool, EngineError> {
        if self.snapshots.is_none() {
            return Ok(false);
        }
        if slot >= self.max_batch {
            return Err(EngineError::new("保存快照槽位越界"));
        }
        self.ensure_last_logits(slot)?;
        self.slot_meta[slot].update_chain_digests();
        let tail_digest = self.slot_meta[slot].tail_digest();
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
            st.prepare_save(&history, chain_digests, tail_digest, rope_delta, kind)?
        };
        let Some(key_hex) = key_opt else {
            return Ok(false);
        };

        let res = self.stream_snapshot_sections(slot, &history, &logits, kind);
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
        kind: u32,
    ) -> Result<(), EngineError> {
        let store = self.snap_ref()?;
        let l = history.len();
        let ptable = self.kv_pool.ptable_row_addr(slot);
        store.write_chunk(bytemuck::cast_slice(history).to_vec())?;
        self.send_dev_section(
            store,
            self.slots_buf.gdn_s_slot_addr(self.phys_slot[slot]),
            GDN_LAYERS * GDN_S_LAYER_BYTES,
        )?;
        self.send_dev_section(
            store,
            self.slots_buf.gdn_cs_slot_addr(self.phys_slot[slot]),
            GDN_LAYERS * GDN_CS_LAYER_BYTES,
        )?;
        self.send_dev_section(
            store,
            self.slots_buf.ple_conv_addr(self.phys_slot[slot]),
            PLE_CONV_BYTES,
        )?;
        store.write_chunk(bytemuck::cast_slice(logits).to_vec())?;

        if kind != 0 {
            return Ok(());
        }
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
        mm: Option<super::kv_hash::MmHashRef<'_>>,
    ) -> Result<Option<SnapMatch>, EngineError> {
        if self.snapshots.is_none() {
            return Ok(None);
        }
        if let Some(st) = self.snapshots.as_mut() {
            st.poll_acks()?;
        }
        let pool = &self.kv_pool;
        let st = self
            .snapshots
            .as_mut()
            .ok_or_else(|| EngineError::new("快照存储缺失"))?;
        st.find_prefix(prompt, mm, pool)
    }

    pub fn release_snap_ref(&mut self, snapshot_id: u64) -> Result<(), EngineError> {
        if let Some(st) = self.snapshots.as_mut() {
            st.release_ref(snapshot_id)?;
        }
        Ok(())
    }
}
