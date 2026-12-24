//! 图像 `ViT` 特征内存 `LRU` 缓存。

use std::collections::VecDeque;

#[derive(Debug)]
pub struct VitCacheEntry {
    pub key: [u8; 32],
    pub rel_pos: Vec<[i32; 3]>,
    pub max_rel: usize,
    pub features: Vec<u16>,
}

#[derive(Debug)]
pub struct VitFeatureCache {
    items: VecDeque<VitCacheEntry>,
    bytes: usize,
    max_bytes: usize,
    max_items: usize,
}

impl VitFeatureCache {
    pub const fn new(max_bytes: usize, max_items: usize) -> Self {
        Self {
            items: VecDeque::new(),
            bytes: 0,
            max_bytes,
            max_items,
        }
    }

    pub fn copy_into(
        &mut self,
        key: &[u8; 32],
        out_feat: &mut Vec<u16>,
    ) -> Option<(Vec<[i32; 3]>, usize)> {
        let pos = self.items.iter().position(|e| &e.key == key)?;
        let e = self.items.remove(pos)?;
        out_feat.extend_from_slice(&e.features);
        let rel = e.rel_pos.clone();
        let max_rel = e.max_rel;
        self.items.push_back(e);
        Some((rel, max_rel))
    }

    pub fn insert(&mut self, entry: VitCacheEntry) {
        if self.items.iter().any(|e| e.key == entry.key) {
            return;
        }
        let sz = entry_bytes(&entry);
        if sz > self.max_bytes || self.max_items == 0 {
            return;
        }
        while self.bytes + sz > self.max_bytes || self.items.len() >= self.max_items {
            let Some(old) = self.items.pop_front() else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(entry_bytes(&old));
        }
        self.bytes += sz;
        self.items.push_back(entry);
    }
}

const fn entry_bytes(e: &VitCacheEntry) -> usize {
    e.features.len() * 2 + e.rel_pos.len() * 12 + 64
}
