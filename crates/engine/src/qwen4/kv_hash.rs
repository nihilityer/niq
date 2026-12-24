//! KV 页内容链哈希（含 token、`mRoPE` 三维位置与视觉特征行摘要）。

use sha2::{Digest, Sha256};

use super::types::KV_PAGE_TOKENS;
use crate::error::EngineError;

pub const ZERO_DIGEST: [u8; 32] = [0u8; 32];

/// 多模态前缀哈希引用。
#[derive(Debug, Clone, Copy)]
pub struct MmHashRef<'a> {
    /// 每 token 三维位置
    pub pos3: &'a [[i32; 3]],
    /// 每 token 特征行号
    pub feat_row_at: &'a [i32],
    /// 特征行内容摘要
    pub row_digests: &'a [[u8; 32]],
}

fn text_pos3(pos: usize, rope_delta: i32) -> Result<[i32; 3], EngineError> {
    let p = i32::try_from(pos).map_err(|_| EngineError::new("位置超出 i32"))?;
    let r = p
        .checked_add(rope_delta)
        .ok_or_else(|| EngineError::new("mRoPE 位置溢出"))?;
    Ok([r, r, r])
}

pub fn token_pos3_fig(
    pos: usize,
    rope_delta: i32,
    mm: Option<&MmHashRef<'_>>,
) -> Result<([i32; 3], [u8; 32]), EngineError> {
    let p3 = match mm.and_then(|m| m.pos3.get(pos)).copied() {
        Some(p) => p,
        None => text_pos3(pos, rope_delta)?,
    };
    let mut fd = ZERO_DIGEST;
    if let Some(m) = mm
        && let Some(&fr) = m.feat_row_at.get(pos)
        && fr >= 0
        && let Ok(fu) = usize::try_from(fr)
        && let Some(d) = m.row_digests.get(fu)
    {
        fd = *d;
    }
    Ok((p3, fd))
}

fn update_item(h: &mut Sha256, tok: u32, p3: [i32; 3], fd: &[u8; 32]) {
    let mut buf = [0u8; 48];
    buf[0..4].copy_from_slice(&tok.to_le_bytes());
    buf[4..8].copy_from_slice(&p3[0].to_le_bytes());
    buf[8..12].copy_from_slice(&p3[1].to_le_bytes());
    buf[12..16].copy_from_slice(&p3[2].to_le_bytes());
    buf[16..48].copy_from_slice(fd);
    h.update(buf);
}

fn hash_iter(prev: Option<&[u8; 32]>, items: &[(u32, [i32; 3], [u8; 32])]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(prev.copied().unwrap_or(ZERO_DIGEST));
    for (t, p3, fd) in items {
        update_item(&mut h, *t, *p3, fd);
    }
    h.finalize().into()
}

pub fn hist_range_digest(
    prev: Option<&[u8; 32]>,
    tokens: &[u32],
    pos3: &[[i32; 3]],
    fdig: &[[u8; 32]],
) -> [u8; 32] {
    let items: Vec<(u32, [i32; 3], [u8; 32])> = tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let p3 = pos3.get(i).copied().unwrap_or(ZERO_POS3);
            let fd = fdig.get(i).copied().unwrap_or(ZERO_DIGEST);
            (t, p3, fd)
        })
        .collect();
    hash_iter(prev, &items)
}

const ZERO_POS3: [i32; 3] = [0; 3];

pub fn mm_range_digest(
    prev: Option<&[u8; 32]>,
    tokens: &[u32],
    base_pos: usize,
    mm: Option<&MmHashRef<'_>>,
) -> Result<[u8; 32], EngineError> {
    let mut items = Vec::with_capacity(tokens.len());
    for (i, &t) in tokens.iter().enumerate() {
        let (p3, fd) = token_pos3_fig(base_pos + i, 0, mm)?;
        items.push((t, p3, fd));
    }
    Ok(hash_iter(prev, &items))
}

pub fn candidate_full_digests(
    prompt: &[u32],
    mm: Option<&MmHashRef<'_>>,
) -> Result<Vec<[u8; 32]>, EngineError> {
    let full = prompt.len() / KV_PAGE_TOKENS;
    let mut out = Vec::with_capacity(full);
    for pi in 0..full {
        let s = pi * KV_PAGE_TOKENS;
        let end = s + KV_PAGE_TOKENS;
        let prev = out.last();
        out.push(mm_range_digest(prev, &prompt[s..end], s, mm)?);
    }
    Ok(out)
}

pub fn text_full_and_tail(tokens: &[u32]) -> (Vec<[u8; 32]>, [u8; 32]) {
    let full = tokens.len() / KV_PAGE_TOKENS;
    let mut out = Vec::with_capacity(full);
    for pi in 0..full {
        let s = pi * KV_PAGE_TOKENS;
        let e = s + KV_PAGE_TOKENS;
        let mut items = Vec::with_capacity(KV_PAGE_TOKENS);
        for (i, &t) in tokens[s..e].iter().enumerate() {
            let p = i32::try_from(s + i).unwrap_or(i32::MAX);
            items.push((t, [p, p, p], ZERO_DIGEST));
        }
        out.push(hash_iter(out.last(), &items));
    }
    let tail_start = full * KV_PAGE_TOKENS;
    let tail_digest = if tail_start >= tokens.len() {
        out.last().copied().unwrap_or(ZERO_DIGEST)
    } else {
        let mut items = Vec::with_capacity(tokens.len() - tail_start);
        for (i, &t) in tokens[tail_start..].iter().enumerate() {
            let p = i32::try_from(tail_start + i).unwrap_or(i32::MAX);
            items.push((t, [p, p, p], ZERO_DIGEST));
        }
        hash_iter(out.last(), &items)
    };
    (out, tail_digest)
}
