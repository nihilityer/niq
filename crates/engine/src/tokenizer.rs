//! 字节级 BPE 分词与流式解码。

use crate::error::EngineError;
use fancy_regex::Regex;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

const PRE_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// 分词器。
pub struct Tokenizer {
    vocab: Vec<String>,
    token_types: Vec<u32>,
    normal_ids: HashMap<String, u32>,
    byte_tokens: [u32; 256],
    byte_chars: [char; 256],
    byte_values: HashMap<char, u8>,
    merge_table: HashMap<(u32, u32), (u32, u32)>,
    regex: Regex,
    /// 文档结束 token
    pub eos_id: u32,
    /// 填充 token
    pub pad_id: u32,
}

impl std::fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.vocab.len())
            .field("eos_id", &self.eos_id)
            .field("pad_id", &self.pad_id)
            .finish_non_exhaustive()
    }
}

fn byte_unicode_table() -> Result<([char; 256], HashMap<char, u8>), EngineError> {
    let mut table = ['\0'; 256];
    let mut reverse = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for byte in 0u32..=255 {
        let printable = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        let code = if printable {
            byte
        } else {
            let c = 256 + extra;
            extra += 1;
            c
        };
        let ch = char::from_u32(code).ok_or_else(|| EngineError::new("字节映射字符无效"))?;
        let b = u8::try_from(byte).map_err(|_| EngineError::new("字节转换失败"))?;
        table[usize::from(b)] = ch;
        reverse.insert(ch, b);
    }
    Ok((table, reverse))
}

#[derive(Debug, Deserialize)]
struct HfTokenizerFile {
    model: HfBpeModel,
    #[serde(default)]
    added_tokens: Vec<HfAddedToken>,
}

#[derive(Debug, Deserialize)]
struct HfBpeModel {
    vocab: HashMap<String, u32>,
    merges: Vec<HfMergeItem>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum HfMergeItem {
    Text(String),
    Pair(Vec<String>),
}

#[derive(Debug, Deserialize)]
struct HfAddedToken {
    id: u32,
    content: String,
}

#[derive(Debug, Deserialize)]
struct HfTokenConfig {
    #[serde(default)]
    eos_token: Option<HfTokenValue>,
    #[serde(default)]
    pad_token: Option<HfTokenValue>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum HfTokenValue {
    Str(String),
    Obj { content: String },
}

impl HfTokenValue {
    const fn as_str(&self) -> &str {
        match self {
            Self::Str(s) => s.as_str(),
            Self::Obj { content } => content.as_str(),
        }
    }
}

impl Tokenizer {
    /// 从标准 `HuggingFace` `tokenizer.json` 与 `tokenizer_config.json` 构建。
    ///
    /// # Errors
    /// 文件缺失、JSON 非法、字节回退不全或特殊 token 缺失时返回错误。
    pub fn from_hf_dir(dir: &Path) -> Result<Self, EngineError> {
        let tj: HfTokenizerFile =
            serde_json::from_slice(&std::fs::read(dir.join("tokenizer.json"))?)?;
        let tc: HfTokenConfig =
            serde_json::from_slice(&std::fs::read(dir.join("tokenizer_config.json"))?)?;

        let mut max_id = tj.model.vocab.values().copied().max().unwrap_or(0);
        for at in &tj.added_tokens {
            max_id = max_id.max(at.id);
        }
        let cap = max_id
            .checked_add(1)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| EngineError::new("词表大小溢出"))?;
        let mut vocab = vec![String::new(); cap];
        let mut token_types = vec![3u32; cap];
        for (s, &id) in &tj.model.vocab {
            let idx = usize::try_from(id).map_err(|_| EngineError::new("词表 id 溢出"))?;
            if let Some(dst) = vocab.get_mut(idx) {
                *dst = s.clone();
            }
            if let Some(t) = token_types.get_mut(idx) {
                *t = 1;
            }
        }
        for at in &tj.added_tokens {
            let idx = usize::try_from(at.id).map_err(|_| EngineError::new("特殊 token id 溢出"))?;
            if let Some(dst) = vocab.get_mut(idx) {
                *dst = at.content.clone();
            }
            if let Some(t) = token_types.get_mut(idx) {
                *t = 3;
            }
        }

        let mut normal_ids = HashMap::with_capacity(cap);
        for (i, t) in vocab.iter().enumerate() {
            if token_types[i] == 1 {
                let id = u32::try_from(i).map_err(|_| EngineError::new("词表过大"))?;
                normal_ids.entry(t.clone()).or_insert(id);
            }
        }
        let (byte_chars, byte_values) = byte_unicode_table()?;
        let mut byte_tokens = [0u32; 256];
        for b in 0u32..=255 {
            let idx = usize::try_from(b).map_err(|_| EngineError::new("字节索引转换失败"))?;
            let key: String = std::iter::once(byte_chars[idx]).collect();
            byte_tokens[idx] = normal_ids
                .get(&key)
                .copied()
                .ok_or_else(|| EngineError::new(format!("缺少字节回退 token: 字节 {b}")))?;
        }

        let mut merge_table = HashMap::with_capacity(tj.model.merges.len());
        for (rank, item) in tj.model.merges.iter().enumerate() {
            let (a, b) = match item {
                HfMergeItem::Text(line) => {
                    let Some((a, b)) = line.split_once(' ') else {
                        continue;
                    };
                    (a, b)
                }
                HfMergeItem::Pair(v) => {
                    if v.len() != 2 {
                        continue;
                    }
                    (v[0].as_str(), v[1].as_str())
                }
            };
            let (Some(&ia), Some(&ib)) = (normal_ids.get(a), normal_ids.get(b)) else {
                continue;
            };
            let joined = format!("{a}{b}");
            let Some(&ic) = normal_ids.get(&joined) else {
                continue;
            };
            let rank_u32 = u32::try_from(rank).map_err(|_| EngineError::new("合并序溢出"))?;
            merge_table.insert((ia, ib), (rank_u32, ic));
        }

        let find_token = |s: &str| -> Result<u32, EngineError> {
            let pos = vocab
                .iter()
                .position(|t| t == s)
                .ok_or_else(|| EngineError::new(format!("词表中未找到 token {s}")))?;
            u32::try_from(pos).map_err(|_| EngineError::new("token 索引转换失败"))
        };
        let eos_t = tc
            .eos_token
            .as_ref()
            .map(HfTokenValue::as_str)
            .unwrap_or("<|im_end|>");
        let pad_t = tc
            .pad_token
            .as_ref()
            .map(HfTokenValue::as_str)
            .unwrap_or("<|endoftext|>");
        let eos_id = find_token(eos_t)?;
        let pad_id = find_token(pad_t)?;

        let regex = Regex::new(PRE_PATTERN)
            .map_err(|e| EngineError::with_source("预分词正则编译失败", e))?;

        Ok(Self {
            vocab,
            token_types,
            normal_ids,
            byte_tokens,
            byte_chars,
            byte_values,
            merge_table,
            regex,
            eos_id,
            pad_id,
        })
    }

    /// 编码控制标记。
    ///
    /// # Errors
    /// 标记缺失时报错。
    pub fn encode_special_aware(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        const NAMES: [&str; 10] = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
        ];
        let mut specials = Vec::with_capacity(NAMES.len());
        for n in NAMES {
            specials.push((n, self.special_id(n)?));
        }
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, u32, usize)> = None;
            for (s, id) in &specials {
                if let Some(pos) = rest.find(s)
                    && best.as_ref().is_none_or(|(bp, _, _)| pos < *bp)
                {
                    best = Some((pos, *id, s.len()));
                }
            }
            match best {
                None => {
                    out.extend(self.encode(rest)?);
                    break;
                }
                Some((pos, id, len)) => {
                    if pos > 0 {
                        out.extend(self.encode(&rest[..pos])?);
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
            }
        }
        Ok(out)
    }

    /// 特殊 token 的编号。
    ///
    /// # Errors
    /// 词表中不存在该特殊 token 时返回错误。
    pub fn special_id(&self, text: &str) -> Result<u32, EngineError> {
        let mut found = None;
        for (i, t) in self.vocab.iter().enumerate() {
            if t == text && self.token_types[i] != 1 {
                found = Some(i);
                break;
            }
        }
        let idx = found.ok_or_else(|| EngineError::new(format!("未找到特殊 token {text}")))?;
        u32::try_from(idx).map_err(|_| EngineError::new("token 索引转换失败"))
    }

    /// 词表大小。
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// 编码纯文本（不把控制 token 字符串当特殊 token）。
    ///
    /// # Errors
    /// 正则匹配失败时返回错误。
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, EngineError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        let mut last = 0usize;
        for m in self.regex.find_iter(text) {
            let m = m.map_err(|e| EngineError::with_source("预分词匹配失败", e))?;
            if m.start() > last {
                self.encode_piece(&text[last..m.start()], &mut out);
            }
            self.encode_piece(m.as_str(), &mut out);
            last = m.end();
        }
        if last < text.len() {
            self.encode_piece(&text[last..], &mut out);
        }
        Ok(out)
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let bytes = piece.as_bytes();
        let unicode_str: String = bytes
            .iter()
            .map(|b| self.byte_chars[usize::from(*b)])
            .collect();
        if let Some(&direct) = self.normal_ids.get(&unicode_str) {
            out.push(direct);
            return;
        }
        let mut syms: Vec<u32> = bytes
            .iter()
            .map(|b| self.byte_tokens[usize::from(*b)])
            .collect();
        loop {
            if syms.len() < 2 {
                break;
            }
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..syms.len() - 1 {
                if let Some(&(rank, merged)) = self.merge_table.get(&(syms[i], syms[i + 1])) {
                    let better = match &best {
                        None => true,
                        Some((br, _, _)) => rank < *br,
                    };
                    if better {
                        best = Some((rank, i, merged));
                    }
                }
            }
            let Some((_, pos, merged)) = best else {
                break;
            };
            syms[pos] = merged;
            syms.remove(pos + 1);
        }
        out.extend(syms);
    }

    /// 将 token id 还原为原始字节。
    #[must_use]
    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut out = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            let Ok(idx) = usize::try_from(id) else {
                continue;
            };
            if idx >= self.vocab.len() {
                continue;
            }
            let ty = self.token_types[idx];
            let s = &self.vocab[idx];
            if ty == 1 {
                for ch in s.chars() {
                    if let Some(&b) = self.byte_values.get(&ch) {
                        out.push(b);
                    }
                }
            } else if !skip_special {
                out.extend_from_slice(s.as_bytes());
            }
        }
        out
    }

    /// 解码为字符串（特殊 token 跳过）。
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, true)).into_owned()
    }
}

/// 流式 UTF-8 解码器。
#[derive(Debug, Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    /// 新建解码器。
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    /// 喂入一段文本字节并返回可安全输出的文本。
    #[must_use]
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_owned();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let consumed = match e.error_len() {
                    Some(len) => valid + len,
                    None => valid,
                };
                let prefix = String::from_utf8_lossy(&self.pending[..consumed]).into_owned();
                self.pending.drain(..consumed);
                prefix
            }
        }
    }

    /// 冲刷剩余字节。
    #[must_use]
    pub fn flush(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}
