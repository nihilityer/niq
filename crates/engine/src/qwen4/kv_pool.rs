//! 共享分页 KV 池、物理页引用计数、COW 与 GPU 热页缓存。

use std::collections::HashMap;

use nihility_iq_ze::{DevBuf, HostBuf, ZeContext, ZeList};

use super::slots::SlotMeta;
use super::types::*;
use crate::error::EngineError;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvTensorKind {
    K,
    V,
    Ik,
    Ck,
}

const fn bytes_per_pool_page(n_qsa: usize) -> usize {
    n_qsa
        * (QSA_KV_HEADS * KV_PAGE_TOKENS * QSA_HEAD_DIM * 2 * 2
            + KV_PAGE_TOKENS * 128 * 2
            + CK_UNITS_PER_PAGE * 128 * 2)
}

pub struct PagedKvPool {
    k: Vec<DevBuf>,
    v: Vec<DevBuf>,
    ik: Vec<DevBuf>,
    ck: Vec<DevBuf>,
    pub total_pages: usize,
    pub pool_tokens: usize,
    pub ptable_stride: usize,
    pub n_qsa: usize,
    d_ptable: DevBuf,
    h_ptable: HostBuf,
    pub staging_host: HostBuf,
    refcount: Vec<u32>,
    free_list: Vec<u32>,
    cache_of_digest: HashMap<[u8; 32], u32>,
    digest_of_page: Vec<Option<[u8; 32]>>,
    emergency_pages: usize,
}

impl std::fmt::Debug for PagedKvPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PagedKvPool")
            .field("total_pages", &self.total_pages)
            .field("pool_tokens", &self.pool_tokens)
            .finish_non_exhaustive()
    }
}

impl PagedKvPool {
    pub fn new(
        ctx: &ZeContext,
        max_ctx: usize,
        max_batch: usize,
        n_qsa: usize,
        kv_pool_gb: f64,
    ) -> Result<Self, EngineError> {
        let max_pages_per_seq = ceil_div(max_ctx, KV_PAGE_TOKENS);
        let min_pages = max_pages_per_seq + max_batch;
        let bpp = bytes_per_pool_page(n_qsa).max(1);
        let total_pages = if kv_pool_gb > 0.0 {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "KV池预算换算页数"
            )]
            let p = (kv_pool_gb.max(0.01) * 1_000_000_000.0 / bpp as f64) as usize;
            if p < min_pages {
                return Err(EngineError::new(format!(
                    "KV 池过小（{p} 页），至少需要 {min_pages} 页以容纳单序列 {max_ctx} 上下文"
                )));
            }
            p
        } else if max_batch <= 1 {
            min_pages
        } else {
            let auto_pages = 2_500_000_000usize.div_ceil(bpp);
            min_pages.max(auto_pages)
        };
        let pool_tokens = total_pages * KV_PAGE_TOKENS;
        let mut k = Vec::with_capacity(n_qsa);
        let mut v = Vec::with_capacity(n_qsa);
        let mut ik = Vec::with_capacity(n_qsa);
        let mut ck = Vec::with_capacity(n_qsa);
        for _ in 0..n_qsa {
            k.push(ctx.alloc_device(QSA_KV_HEADS * pool_tokens * QSA_HEAD_DIM * 2)?);
            v.push(ctx.alloc_device(QSA_KV_HEADS * pool_tokens * QSA_HEAD_DIM * 2)?);
            ik.push(ctx.alloc_device(pool_tokens * 128 * 2)?);
            ck.push(ctx.alloc_device(total_pages * CK_UNITS_PER_PAGE * 128 * 2)?);
        }
        let ptable_bytes = max_batch * max_pages_per_seq * 4;
        let d_ptable = ctx.alloc_device(ptable_bytes)?;
        let mut h_ptable = ctx.alloc_host(ptable_bytes)?;
        h_ptable.slice_mut::<i32>()?.fill(0);
        let staging_host = ctx.alloc_host(KV_XFER_TOKENS * 1024)?;
        Ok(Self {
            k,
            v,
            ik,
            ck,
            total_pages,
            pool_tokens,
            ptable_stride: max_pages_per_seq,
            n_qsa,
            d_ptable,
            h_ptable,
            staging_host,
            refcount: vec![0; total_pages],
            free_list: (0..total_pages)
                .rev()
                .map(|p| u32::try_from(p).map_err(|_| EngineError::new("页数超 u32")))
                .collect::<Result<Vec<_>, _>>()?,
            cache_of_digest: HashMap::new(),
            digest_of_page: vec![None; total_pages],
            emergency_pages: max_batch,
        })
    }

    pub fn k_addr(&self, qi: usize) -> usize {
        self.k[qi].addr()
    }

    pub fn v_addr(&self, qi: usize) -> usize {
        self.v[qi].addr()
    }

    pub fn ik_addr(&self, qi: usize) -> usize {
        self.ik[qi].addr()
    }

    pub fn ck_addr(&self, qi: usize) -> usize {
        self.ck[qi].addr()
    }

    pub fn ptable_row_addr(&self, row: usize) -> usize {
        self.d_ptable.offset_addr(row * self.ptable_stride * 4)
    }

    pub const fn free_page_count(&self) -> usize {
        self.free_list.len()
    }

    pub fn cached_page_count(&self) -> usize {
        self.cache_of_digest.len()
    }

    fn evictable_cached(&self) -> usize {
        self.digest_of_page
            .iter()
            .enumerate()
            .filter(|(p, d)| d.is_some() && self.refcount[*p] == 1)
            .count()
    }

    pub fn available_pages(&self, emergency: bool) -> usize {
        let total = self.free_list.len() + self.evictable_cached();
        if emergency {
            total
        } else {
            total.saturating_sub(self.emergency_pages)
        }
    }

    fn reclaim_cached(&mut self, target_free: usize) {
        if self.free_list.len() >= target_free {
            return;
        }
        let mut victims = Vec::new();
        for p in 0..self.total_pages {
            if self.digest_of_page[p].is_some() && self.refcount[p] == 1 {
                victims.push(p);
                if self.free_list.len() + victims.len() >= target_free {
                    break;
                }
            }
        }
        for p in victims {
            if let Some(d) = self.digest_of_page[p].take() {
                self.cache_of_digest.remove(&d);
            }
            self.refcount[p] = 0;
            self.free_list.push(u32::try_from(p).unwrap_or(u32::MAX));
        }
    }

    pub fn alloc_private(&mut self, emergency: bool) -> Result<u32, EngineError> {
        let reserve = if emergency {
            1
        } else {
            1 + self.emergency_pages
        };
        self.reclaim_cached(reserve);
        let p = self
            .free_list
            .pop()
            .ok_or_else(|| EngineError::new("KV 分页池可用物理页不足"))?;
        let pu = usize::try_from(p).map_err(|_| EngineError::new("页号转换失败"))?;
        self.refcount[pu] = 1;
        Ok(p)
    }

    pub fn retain_page(&mut self, page: u32) -> Result<(), EngineError> {
        let p = usize::try_from(page).map_err(|_| EngineError::new("页号转换失败"))?;
        let rc = self
            .refcount
            .get_mut(p)
            .ok_or_else(|| EngineError::new("物理页号越界"))?;
        *rc = rc
            .checked_add(1)
            .ok_or_else(|| EngineError::new("页引用计数溢出"))?;
        Ok(())
    }

    pub fn release_page(&mut self, page: u32) -> Result<(), EngineError> {
        let p = usize::try_from(page).map_err(|_| EngineError::new("页号转换失败"))?;
        if p >= self.total_pages || self.refcount[p] == 0 {
            return Err(EngineError::new("物理页引用计数异常"));
        }
        self.refcount[p] -= 1;
        if self.refcount[p] == 0 {
            self.free_list.push(page);
        }
        Ok(())
    }

    pub fn register_cached(&mut self, digest: [u8; 32], page: u32) -> Result<(), EngineError> {
        if self.cache_of_digest.contains_key(&digest) {
            return Ok(());
        }
        let p = usize::try_from(page).map_err(|_| EngineError::new("页号转换失败"))?;
        if self.digest_of_page.get(p).is_none_or(Option::is_some) {
            return Err(EngineError::new("物理页缓存登记冲突"));
        }
        self.retain_page(page)?;
        self.digest_of_page[p] = Some(digest);
        self.cache_of_digest.insert(digest, page);
        Ok(())
    }

    pub fn write_ptable_host(&mut self, metas: &[SlotMeta]) -> Result<(), EngineError> {
        let dst = self.h_ptable.slice_mut::<i32>()?;
        for d in dst.iter_mut() {
            *d = 0;
        }
        for (row, m) in metas.iter().enumerate() {
            let base = row * self.ptable_stride;
            if base >= dst.len() {
                break;
            }
            let n = m.page_ids.len().min(self.ptable_stride);
            for (i, &pid) in m.page_ids.iter().take(n).enumerate() {
                dst[base + i] =
                    i32::try_from(pid).map_err(|_| EngineError::new("物理页号超 i32"))?;
            }
        }
        Ok(())
    }

    pub fn d_ptable_addr(&self) -> usize {
        self.d_ptable.addr()
    }

    pub fn h_ptable_addr(&self) -> usize {
        self.h_ptable.addr()
    }

    pub const fn ptable_bytes(&self) -> usize {
        self.h_ptable.size()
    }

    pub fn upload_ptable(&mut self, metas: &[SlotMeta], imm: &ZeList) -> Result<(), EngineError> {
        self.write_ptable_host(metas)?;
        imm.copy(
            self.d_ptable.addr(),
            self.h_ptable.addr(),
            self.h_ptable.size(),
        )?;
        imm.exec_sync()?;
        Ok(())
    }

    fn cow_copy_page(
        &self,
        imm: &ZeList,
        old_pid: usize,
        new_pid: usize,
        old_pos_valid: usize,
    ) -> Result<(), EngineError> {
        if old_pos_valid > KV_PAGE_TOKENS {
            return Err(EngineError::new("COW 页内有效 token 数越界"));
        }
        let bytes_tok = old_pos_valid * QSA_HEAD_DIM * 2;
        let src_kv = old_pid * KV_PAGE_TOKENS * QSA_HEAD_DIM * 2;
        let dst_kv = new_pid * KV_PAGE_TOKENS * QSA_HEAD_DIM * 2;
        let head_stride_bytes = self.pool_tokens * QSA_HEAD_DIM * 2;
        for qi in 0..self.n_qsa {
            for h in 0..QSA_KV_HEADS {
                let hoff = h * head_stride_bytes;
                imm.copy(
                    self.k[qi].offset_addr(dst_kv + hoff),
                    self.k[qi].offset_addr(src_kv + hoff),
                    bytes_tok,
                )?;
                imm.copy(
                    self.v[qi].offset_addr(dst_kv + hoff),
                    self.v[qi].offset_addr(src_kv + hoff),
                    bytes_tok,
                )?;
            }
            imm.copy(
                self.ik[qi].offset_addr(new_pid * KV_PAGE_TOKENS * 128 * 2),
                self.ik[qi].offset_addr(old_pid * KV_PAGE_TOKENS * 128 * 2),
                old_pos_valid * 128 * 2,
            )?;
            imm.copy(
                self.ck[qi].offset_addr(new_pid * CK_UNITS_PER_PAGE * 128 * 2),
                self.ck[qi].offset_addr(old_pid * CK_UNITS_PER_PAGE * 128 * 2),
                CK_UNITS_PER_PAGE * 128 * 2,
            )?;
        }
        Ok(())
    }

    pub fn prepare_pages_for_range(
        &mut self,
        meta: &mut SlotMeta,
        start_pos: usize,
        count: usize,
        emergency: bool,
        imm: &ZeList,
    ) -> Result<(), EngineError> {
        if count == 0 {
            return Ok(());
        }
        let last_pi = (start_pos + count - 1) / KV_PAGE_TOKENS;
        while meta.page_ids.len() <= last_pi {
            let p = self.alloc_private(emergency)?;
            meta.page_ids.push(p);
        }
        let first_pi = start_pos / KV_PAGE_TOKENS;
        let mut cow_copies = false;
        #[allow(clippy::needless_range_loop, reason = "需同时读写页表并调用分配器")]
        for pi in first_pi..=last_pi {
            let pid_u = meta.page_ids[pi];
            let pid = usize::try_from(pid_u).map_err(|_| EngineError::new("页号转换失败"))?;
            if self.refcount[pid] <= 1 {
                continue;
            }
            let new_pid_u = self.alloc_private(emergency)?;
            let new_pid =
                usize::try_from(new_pid_u).map_err(|_| EngineError::new("页号转换失败"))?;
            let page_start = pi * KV_PAGE_TOKENS;
            let valid_before = start_pos.saturating_sub(page_start).min(KV_PAGE_TOKENS);
            self.cow_copy_page(imm, pid, new_pid, valid_before)?;
            cow_copies = true;
            self.release_page(pid_u)?;
            meta.page_ids[pi] = new_pid_u;
        }
        if cow_copies {
            imm.exec_sync()?;
        }
        Ok(())
    }

    pub fn register_full_pages(&mut self, meta: &SlotMeta) -> Result<(), EngineError> {
        for (pi, digest) in meta.chain_digests.iter().enumerate() {
            let Some(&pid) = meta.page_ids.get(pi) else {
                break;
            };
            self.register_cached(*digest, pid)?;
        }
        Ok(())
    }

    pub fn release_slot_pages(&mut self, meta: &mut SlotMeta) -> Result<(), EngineError> {
        for pid in meta.page_ids.drain(..) {
            self.release_page(pid)?;
        }
        meta.chain_digests.clear();
        Ok(())
    }
}
impl PagedKvPool {
    pub fn kind_params(
        &self,
        qi: usize,
        kind: KvTensorKind,
    ) -> (usize, usize, usize, usize, i32, usize) {
        match kind {
            KvTensorKind::K => (
                self.k_addr(qi),
                QSA_HEAD_DIM,
                QSA_KV_HEADS,
                KV_PAGE_TOKENS,
                KV_PAGE_SHIFT,
                self.pool_tokens,
            ),
            KvTensorKind::V => (
                self.v_addr(qi),
                QSA_HEAD_DIM,
                QSA_KV_HEADS,
                KV_PAGE_TOKENS,
                KV_PAGE_SHIFT,
                self.pool_tokens,
            ),
            KvTensorKind::Ik => (
                self.ik_addr(qi),
                128,
                1,
                KV_PAGE_TOKENS,
                KV_PAGE_SHIFT,
                self.pool_tokens,
            ),
            KvTensorKind::Ck => (
                self.ck_addr(qi),
                128,
                1,
                CK_UNITS_PER_PAGE,
                CK_PAGE_SHIFT,
                self.total_pages * CK_UNITS_PER_PAGE,
            ),
        }
    }
}

impl PagedKvPool {
    pub fn cached_page(&self, digest: &[u8; 32]) -> Option<u32> {
        self.cache_of_digest.get(digest).copied()
    }
}
