//! SSD 快照索引、目录扫描、去重与磁盘 LRU 预算。

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use nihility_iq_ze::read_at_exact;

use super::kv_pool::PagedKvPool;
use super::kv_snap_fmt::*;
use super::kv_snap_io::*;
use super::types::KV_PAGE_TOKENS;
use crate::error::EngineError;

pub struct SnapEntry {
    pub id: u64,
    pub key_hex: String,
    pub tokens: Arc<[u32]>,
    pub chain_digests: Vec<[u8; 32]>,
    pub file: Arc<File>,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub header_bytes: usize,
    pub rope_delta: i32,
    pub kind: u32,
    pub last_used: u64,
    pub active_refs: usize,
}

pub struct SnapMatch {
    pub id: u64,
    pub token_len: usize,
    pub tokens: Arc<[u32]>,
    pub chain_digests: Vec<[u8; 32]>,
    pub file: Arc<File>,
    pub header_bytes: usize,
    pub rope_delta: i32,
    pub kind: u32,
}

pub struct ReadChunk {
    pub restore_id: u64,
    pub tag: usize,
    pub data: Vec<u8>,
}

pub struct KvSnapshotStore {
    model_fp: String,
    dir: PathBuf,
    max_bytes: u64,
    total_bytes: u64,
    tick: u64,
    next_id: u64,
    entries: HashMap<u64, SnapEntry>,
    key_to_id: HashMap<String, u64>,
    inflight_keys: HashSet<String>,
    io: SnapIoThreads,
}

impl std::fmt::Debug for KvSnapshotStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvSnapshotStore")
            .field("dir", &self.dir)
            .field("entries", &self.entries.len())
            .finish_non_exhaustive()
    }
}

pub fn default_cache_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(d).join("nihility-iq").join("kv");
    }
    if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(h)
            .join(".cache")
            .join("nihility-iq")
            .join("kv");
    }
    if let Some(l) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(l).join("nihility-iq").join("kv");
    }
    std::env::temp_dir().join("nihility-iq-kv")
}

impl KvSnapshotStore {
    pub fn open(
        dir_opt: Option<PathBuf>,
        kv_cache_gb: f64,
        model_fp: String,
        max_ctx: usize,
    ) -> Result<Option<Self>, EngineError> {
        if kv_cache_gb <= 0.0 {
            return Ok(None);
        }
        let dir = dir_opt.unwrap_or_else(default_cache_dir);
        fs::create_dir_all(&dir)?;
        let io = SnapIoThreads::spawn()?;
        let mut store = Self {
            model_fp,
            dir,
            max_bytes: {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "磁盘预算浮点换算"
                )]
                let b = (kv_cache_gb * 1_000_000_000.0).max(0.0) as u64;
                b
            },
            total_bytes: 0,
            tick: 1,
            next_id: 1,
            entries: HashMap::new(),
            key_to_id: HashMap::new(),
            inflight_keys: HashSet::new(),
            io,
        };
        store.scan_existing(max_ctx)?;
        Ok(Some(store))
    }

    fn scan_existing(&mut self, max_ctx: usize) -> Result<(), EngineError> {
        for entry in fs::read_dir(&self.dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|e| e == "tmp") {
                fs::remove_file(&path)?;
            }
        }
        for entry in fs::read_dir(&self.dir)? {
            let path = entry?.path();
            if path.extension().is_none_or(|e| e != "snap") {
                continue;
            }
            if self.try_load_file(&path, max_ctx).is_err() {
                fs::remove_file(&path)?;
            }
        }
        Ok(())
    }

    fn try_load_file(&mut self, path: &Path, max_ctx: usize) -> Result<(), EngineError> {
        let f = File::open(path)?;
        let mut fixed = [0u8; 32];
        read_at_exact(&f, &mut fixed, 0)?;
        let json_len = usize::try_from(u32::from_le_bytes([
            fixed[12], fixed[13], fixed[14], fixed[15],
        ]))
        .map_err(|_| EngineError::new("头长度溢出"))?;
        let hbytes = align256(32 + json_len);
        let mut hbuf = vec![0u8; hbytes];
        read_at_exact(&f, &mut hbuf, 0)?;
        let parsed = parse_header_bytes(&hbuf)?;
        if parsed.meta.model_fp != self.model_fp
            || parsed.token_len > max_ctx
            || parsed.token_len == 0
        {
            return Err(EngineError::new("快照不属于当前模型或长度越界"));
        }
        let expected_payload = u64::try_from(SnapLayout::payload_only_kind(
            parsed.token_len,
            parsed.meta.kind,
        ))
        .map_err(|_| EngineError::new("负载长度溢出"))?;
        if parsed.meta.payload_bytes != expected_payload {
            return Err(EngineError::new("快照数据区长度不符"));
        }
        let payload_usize = usize::try_from(parsed.meta.payload_bytes)
            .map_err(|_| EngineError::new("负载长度溢出"))?;
        let file_size = u64::try_from(parsed.header_bytes + payload_usize)
            .map_err(|_| EngineError::new("文件长度溢出"))?;
        if f.metadata()?.len() != file_size {
            return Err(EngineError::new("快照文件总长度不符"));
        }
        let l = parsed.token_len;
        let mut tbytes = vec![0u8; l * 4];
        let toff = u64::try_from(SnapLayout::new(l, hbytes).tokens_off)
            .map_err(|_| EngineError::new("偏移溢出"))?;
        read_at_exact(&f, &mut tbytes, toff)?;
        let tokens: Vec<u32> = tbytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let chain_digests = compute_digests(&tokens);
        let key_hex = snapshot_key(&self.model_fp, &tokens, parsed.meta.kind);
        let id = self.next_id;
        self.next_id += 1;
        self.total_bytes += file_size;
        self.key_to_id.insert(key_hex.clone(), id);
        self.entries.insert(
            id,
            SnapEntry {
                id,
                key_hex,
                tokens: tokens.into(),
                chain_digests,
                file: Arc::new(f),
                path: path.to_path_buf(),
                size_bytes: file_size,
                header_bytes: parsed.header_bytes,
                rope_delta: parsed.rope_delta,
                kind: parsed.meta.kind,
                last_used: self.tick,
                active_refs: 0,
            },
        );
        self.tick += 1;
        Ok(())
    }

    pub fn shutdown(&mut self) {
        self.io.shutdown();
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    pub fn prepare_save(
        &mut self,
        tokens: &[u32],
        chain_digests: Vec<[u8; 32]>,
        rope_delta: i32,
        kind: u32,
    ) -> Result<Option<String>, EngineError> {
        let key_hex = snapshot_key(&self.model_fp, tokens, kind);
        if self.key_to_id.contains_key(&key_hex) || self.inflight_keys.contains(&key_hex) {
            return Ok(None);
        }
        let l = tokens.len();
        let meta_json = SnapHeaderMeta {
            model_fp: self.model_fp.clone(),
            payload_bytes: u64::try_from(SnapLayout::payload_only_kind(l, kind))
                .map_err(|_| EngineError::new("负载长度溢出"))?,
            kind,
        };
        let json_bytes = serde_json::to_vec(&meta_json)?;
        let header = encode_header_bytes(&json_bytes, l, rope_delta);
        let layout = SnapLayout::with_kind(l, header.len(), kind);
        let tmp_path = self.dir.join(format!("{key_hex}.snap.tmp"));
        let final_path = self.dir.join(format!("{key_hex}.snap"));
        if tmp_path.is_file() {
            fs::remove_file(&tmp_path)?;
        }
        let mut file = File::create(&tmp_path)?;
        file.write_all(&header)?;
        let payload =
            u64::try_from(layout.payload_bytes).map_err(|_| EngineError::new("负载长度溢出"))?;
        let fsize =
            u64::try_from(layout.file_size).map_err(|_| EngineError::new("文件长度溢出"))?;
        let id = self.next_id;
        self.next_id += 1;
        let meta = WriteMeta {
            id,
            key_hex: key_hex.clone(),
            tokens: tokens.to_vec().into(),
            chain_digests,
            path: final_path,
            file_size_bytes: fsize,
            payload_bytes: payload,
            header_bytes: layout.header_bytes,
            rope_delta,
            kind,
        };
        self.inflight_keys.insert(key_hex.clone());
        if let Err(msg) = self.io.send_start(WriteStart {
            meta,
            file,
            tmp_path,
        }) {
            self.inflight_keys.remove(&key_hex);
            return Err(EngineError::new(msg));
        }
        Ok(Some(key_hex))
    }

    pub fn cancel_save(&mut self, key_hex: &str) {
        self.inflight_keys.remove(key_hex);
    }

    pub fn write_chunk(&self, bytes: Vec<u8>) -> Result<(), EngineError> {
        self.io.send_data(bytes).map_err(EngineError::new)
    }

    pub fn end_save(&self) -> Result<(), EngineError> {
        self.io.send_finish().map_err(EngineError::new)
    }

    pub fn poll_acks(&mut self) -> Result<usize, EngineError> {
        let mut inserted = 0usize;
        while let Some(ack) = self.io.try_ack() {
            self.inflight_keys.remove(&ack.meta.key_hex);
            match ack.result {
                Ok(()) => {
                    let file = open_snapshot_ro(&ack.meta.path)?;
                    let id = ack.meta.id;
                    let fsize = ack.meta.file_size_bytes;
                    let key = ack.meta.key_hex.clone();
                    self.total_bytes += fsize;
                    self.key_to_id.insert(key.clone(), id);
                    self.entries.insert(
                        id,
                        SnapEntry {
                            id,
                            key_hex: key,
                            tokens: ack.meta.tokens,
                            chain_digests: ack.meta.chain_digests,
                            file,
                            path: ack.meta.path,
                            size_bytes: fsize,
                            header_bytes: ack.meta.header_bytes,
                            rope_delta: ack.meta.rope_delta,
                            kind: ack.meta.kind,
                            last_used: self.tick,
                            active_refs: 0,
                        },
                    );
                    self.tick += 1;
                    inserted += 1;
                }
                Err(msg) => return Err(EngineError::new(format!("SSD KV 快照写入失败: {msg}"))),
            }
        }
        if inserted > 0 {
            self.enforce_disk_budget()?;
        }
        Ok(inserted)
    }

    pub fn find_prefix(&mut self, prompt: &[u32], pool: &PagedKvPool) -> Option<SnapMatch> {
        let mut best_id: Option<u64> = None;
        let mut best_len = 0usize;
        for e in self.entries.values() {
            let l = e.tokens.len();
            if l <= best_len || l > prompt.len() {
                continue;
            }
            if !prompt.starts_with(&e.tokens) {
                continue;
            }
            if e.kind != 0 {
                if !l.is_multiple_of(KV_PAGE_TOKENS) {
                    continue;
                }
                let full = l / KV_PAGE_TOKENS;
                if e.chain_digests.len() < full {
                    continue;
                }
                let all_in_pool =
                    (0..full).all(|pi| pool.cached_page(&e.chain_digests[pi]).is_some());
                if !all_in_pool {
                    continue;
                }
            }
            best_id = Some(e.id);
            best_len = l;
        }
        let id = best_id?;
        let e = self.entries.get_mut(&id)?;
        e.last_used = self.tick;
        self.tick += 1;
        e.active_refs += 1;
        Some(SnapMatch {
            id,
            token_len: best_len,
            tokens: Arc::clone(&e.tokens),
            chain_digests: e.chain_digests.clone(),
            file: Arc::clone(&e.file),
            header_bytes: e.header_bytes,
            rope_delta: e.rope_delta,
            kind: e.kind,
        })
    }

    pub fn release_ref(&mut self, id: u64) -> Result<(), EngineError> {
        if let Some(e) = self.entries.get_mut(&id) {
            e.active_refs = e.active_refs.saturating_sub(1);
        }
        self.enforce_disk_budget()
    }

    fn enforce_disk_budget(&mut self) -> Result<(), EngineError> {
        while self.total_bytes > self.max_bytes {
            let victim = self
                .entries
                .values()
                .filter(|e| e.active_refs == 0)
                .min_by_key(|e| e.last_used)
                .map(|e| (e.id, e.key_hex.clone(), e.path.clone(), e.size_bytes));
            let Some((id, key, path, sz)) = victim else {
                break;
            };
            fs::remove_file(&path)?;
            self.entries.remove(&id);
            self.key_to_id.remove(&key);
            self.total_bytes = self.total_bytes.saturating_sub(sz);
        }
        Ok(())
    }

    pub fn submit_reads(
        &self,
        restore_id: u64,
        file: Arc<File>,
        ranges: Vec<(usize, u64, usize)>,
    ) -> Result<(), EngineError> {
        self.io
            .submit_read(ReadTask {
                restore_id,
                file,
                ranges,
            })
            .map_err(EngineError::new)
    }

    pub fn recv_chunk(&self) -> Result<Option<ReadChunk>, EngineError> {
        match self.io.try_read_out().map_err(EngineError::new)? {
            None => Ok(None),
            Some(out) => match out.result {
                Ok(data) => Ok(Some(ReadChunk {
                    restore_id: out.restore_id,
                    tag: out.tag,
                    data,
                })),
                Err(msg) => Err(EngineError::new(format!("SSD KV 快照读取失败: {msg}"))),
            },
        }
    }
}

fn compute_digests(tokens: &[u32]) -> Vec<[u8; 32]> {
    let full = tokens.len() / super::types::KV_PAGE_TOKENS;
    let mut out = Vec::with_capacity(full);
    for pi in 0..full {
        let end = (pi + 1) * super::types::KV_PAGE_TOKENS;
        let prev = out.last();
        out.push(super::kv_pool::chain_digest_of(
            prev,
            &tokens[pi * super::types::KV_PAGE_TOKENS..end],
        ));
    }
    out
}
