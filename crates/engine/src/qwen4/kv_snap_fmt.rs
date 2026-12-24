//! SSD KV 快照文件布局与编解码。

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

use super::types::*;
use crate::error::EngineError;

pub const SNAP_MAGIC: &[u8; 8] = b"NIQKV001";
pub const SNAP_VERSION: u32 = 1;
const FIXED_HDR: usize = 32;
const ALIGN_BYTES: usize = 256;

pub const K_BPT: usize = QSA_KV_HEADS * QSA_HEAD_DIM * 2;
pub const IK_BPT: usize = 128 * 2;
pub const CK_BPB: usize = 128 * 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapHeaderMeta {
    /// 模型指纹
    pub model_fp: String,
    /// 数据区字节数
    pub payload_bytes: u64,
    /// 快照类型：0 全量 KV+GDN，1 轻量 GDN 检查点
    #[serde(default)]
    pub kind: u32,
    /// 满页链摘要 hex 串
    #[serde(default)]
    pub chain_digests_hex: String,
    /// 尾页摘要 hex 串
    #[serde(default)]
    pub tail_digest_hex: String,
}

#[derive(Debug, Clone, Copy)]
pub struct SnapLayout {
    pub token_len: usize,
    pub header_bytes: usize,
    pub payload_bytes: usize,
    pub file_size: usize,
    pub tokens_off: usize,
    pub gdn_s_off: usize,
    pub gdn_cs_off: usize,
    pub ple_conv_off: usize,
    pub logits_off: usize,
    pub kv_base: [usize; 10],
}

impl SnapLayout {
    pub fn new(token_len: usize, header_bytes: usize) -> Self {
        Self::with_kind(token_len, header_bytes, 0)
    }

    pub fn with_kind(token_len: usize, header_bytes: usize, kind: u32) -> Self {
        let data_start = header_bytes;
        let tokens_off = data_start;
        let gdn_s_off = tokens_off + token_len * 4;
        let gdn_cs_off = gdn_s_off + GDN_LAYERS * GDN_S_LAYER_BYTES;
        let ple_conv_off = gdn_cs_off + GDN_LAYERS * GDN_CS_LAYER_BYTES;
        let logits_off = ple_conv_off + PLE_CONV_BYTES;
        let kv_start = logits_off + VOCAB * 4;
        let layer_span = token_len * (2 * K_BPT + IK_BPT) + (token_len / 4) * CK_BPB;
        let mut kv_base = [0usize; 10];
        if kind == 0 {
            for (qi, b) in kv_base.iter_mut().enumerate() {
                *b = kv_start + qi * layer_span;
            }
        }
        let payload_bytes = if kind == 0 {
            (kv_start - data_start) + 10 * layer_span
        } else {
            logits_off - data_start + VOCAB * 4
        };
        Self {
            token_len,
            header_bytes,
            payload_bytes,
            file_size: header_bytes + payload_bytes,
            tokens_off,
            gdn_s_off,
            gdn_cs_off,
            ple_conv_off,
            logits_off,
            kv_base,
        }
    }

    pub const fn payload_only_kind(l: usize, kind: u32) -> usize {
        let data_len = 4 * l
            + GDN_LAYERS * GDN_S_LAYER_BYTES
            + GDN_LAYERS * GDN_CS_LAYER_BYTES
            + PLE_CONV_BYTES
            + VOCAB * 4;
        if kind == 0 {
            data_len + 10 * (l * (2 * K_BPT + IK_BPT) + (l / 4) * CK_BPB)
        } else {
            data_len
        }
    }

    pub const fn part_off(&self, qi: usize, part: usize) -> usize {
        // part: 0=K, 1=V, 2=IK, 3=CK
        let l = self.token_len;
        let base = self.kv_base[qi];
        match part {
            0 => base,
            1 => base + l * K_BPT,
            2 => base + 2 * l * K_BPT,
            _ => base + 2 * l * K_BPT + l * IK_BPT,
        }
    }
}

pub const fn align256(v: usize) -> usize {
    v.div_ceil(ALIGN_BYTES) * ALIGN_BYTES
}

pub fn encode_header_bytes(json: &[u8], token_len: usize, rope_delta: i32) -> Vec<u8> {
    let hbytes = align256(FIXED_HDR + json.len());
    let mut out = vec![0u8; hbytes];
    out[0..8].copy_from_slice(SNAP_MAGIC);
    out[8..12].copy_from_slice(&SNAP_VERSION.to_le_bytes());
    out[12..16].copy_from_slice(&u32::try_from(json.len()).unwrap_or(u32::MAX).to_le_bytes());
    out[16..20].copy_from_slice(&u32::try_from(token_len).unwrap_or(u32::MAX).to_le_bytes());
    out[20..24].copy_from_slice(&rope_delta.to_le_bytes());
    out[32..32 + json.len()].copy_from_slice(json);
    out
}

pub struct ParsedHeader {
    pub meta: SnapHeaderMeta,
    pub header_bytes: usize,
    pub token_len: usize,
    pub rope_delta: i32,
}

pub fn parse_header_bytes(buf: &[u8]) -> Result<ParsedHeader, EngineError> {
    if buf.len() < FIXED_HDR || &buf[0..8] != SNAP_MAGIC {
        return Err(EngineError::new("快照 magic 不匹配"));
    }
    let u32at = |o: usize| -> Result<u32, EngineError> {
        let s = buf
            .get(o..o + 4)
            .ok_or_else(|| EngineError::new("快照头越界"))?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let ver = u32at(8)?;
    if ver != SNAP_VERSION {
        return Err(EngineError::new("快照版本不支持"));
    }
    let json_len = usize::try_from(u32at(12)?).map_err(|_| EngineError::new("头长度溢出"))?;
    let token_len = usize::try_from(u32at(16)?).map_err(|_| EngineError::new("token 长度溢出"))?;
    let rd_bytes = buf
        .get(20..24)
        .ok_or_else(|| EngineError::new("快照头缺少 rope_delta"))?;
    let rope_delta = i32::from_le_bytes([rd_bytes[0], rd_bytes[1], rd_bytes[2], rd_bytes[3]]);
    if json_len == 0 || json_len > 4 * 1024 * 1024 {
        return Err(EngineError::new("快照 JSON 头长度非法"));
    }
    let hbytes = align256(FIXED_HDR + json_len);
    if buf.len() < hbytes {
        return Err(EngineError::new("快照头缓冲不足"));
    }
    let meta: SnapHeaderMeta = serde_json::from_slice(&buf[32..32 + json_len])?;
    Ok(ParsedHeader {
        meta,
        header_bytes: hbytes,
        token_len,
        rope_delta,
    })
}

pub fn to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

pub fn model_fingerprint(dir: &Path) -> Result<String, EngineError> {
    let mut h = Sha256::new();
    for name in ["config.json", "model.safetensors.index.json"] {
        let p = dir.join(name);
        let bytes = std::fs::read(&p)?;
        h.update(name.as_bytes());
        h.update([0u8]);
        h.update(&bytes);
    }
    Ok(to_hex(&h.finalize()))
}

pub fn snapshot_key(model_fp: &str, tokens: &[u32], kind: u32, tail_digest: &[u8; 32]) -> String {
    let mut h = Sha256::new();
    h.update(model_fp.as_bytes());
    h.update(kind.to_le_bytes());
    h.update(bytemuck::cast_slice(tokens));
    h.update(tail_digest);
    to_hex(&h.finalize())
}

pub fn digests_to_hex(digests: &[[u8; 32]]) -> String {
    let mut s = String::with_capacity(digests.len() * 64);
    for d in digests {
        s.push_str(&to_hex(d));
    }
    s
}

pub fn digests_from_hex(s: &str) -> Result<Vec<[u8; 32]>, EngineError> {
    if !s.len().is_multiple_of(64) {
        return Err(EngineError::new("页摘要 hex 长度非法"));
    }
    let mut out = Vec::with_capacity(s.len() / 64);
    for chunk in s.as_bytes().as_chunks::<64>().0 {
        let text = std::str::from_utf8(chunk).map_err(|_| EngineError::new("摘要 hex 编码非法"))?;
        let mut d = [0u8; 32];
        for (i, b) in d.iter_mut().enumerate() {
            let pair = text
                .get(i * 2..i * 2 + 2)
                .ok_or_else(|| EngineError::new("摘要 hex 切片越界"))?;
            *b = u8::from_str_radix(pair, 16).map_err(|_| EngineError::new("摘要 hex 解析失败"))?;
        }
        out.push(d);
    }
    Ok(out)
}

pub fn tail_from_hex(s: &str) -> Result<[u8; 32], EngineError> {
    let v = digests_from_hex(s)?;
    if v.len() != 1 {
        return Err(EngineError::new("尾页摘要 hex 长度非法"));
    }
    v.first()
        .copied()
        .ok_or_else(|| EngineError::new("尾页摘要为空"))
}
