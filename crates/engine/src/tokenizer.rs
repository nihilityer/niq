//! 字节级 BPE 分词与流式解码。

use crate::error::EngineError;
use fancy_regex::Regex;
use nihility_iq_gguf::format::{ModelGguf, Value};
use std::collections::HashMap;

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

fn str_array<'a>(gguf: &'a ModelGguf, key: &str) -> Result<Vec<&'a str>, EngineError> {
    let arr = gguf
        .meta(key)
        .and_then(Value::as_array)
        .ok_or_else(|| EngineError::new(format!("缺少字符串数组元数据 {key}")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        let s = v
            .as_str()
            .ok_or_else(|| EngineError::new(format!("元数据 {key} 含非字符串项")))?;
        out.push(s);
    }
    Ok(out)
}

fn u32_array(gguf: &ModelGguf, key: &str) -> Result<Vec<u32>, EngineError> {
    let arr = gguf
        .meta(key)
        .and_then(Value::as_array)
        .ok_or_else(|| EngineError::new(format!("缺少整数数组元数据 {key}")))?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(v.as_u32().ok_or_else(|| EngineError::new("数组项非 u32"))?);
    }
    Ok(out)
}

impl Tokenizer {
    /// 从 GGUF 元数据构建。
    ///
    /// # Errors
    /// 词表缺失、字节回退不全或正则编译失败时返回错误。
    pub fn from_gguf(gguf: &ModelGguf) -> Result<Self, EngineError> {
        let raw_tokens = str_array(gguf, "tokenizer.ggml.tokens")?;
        let token_types = u32_array(gguf, "tokenizer.ggml.token_type")?;
        if raw_tokens.len() != token_types.len() {
            return Err(EngineError::new("tokens 与 token_type 长度不一致"));
        }
        let vocab: Vec<String> = raw_tokens.iter().map(|s| (*s).to_owned()).collect();
        let mut normal_ids = HashMap::with_capacity(vocab.len());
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

        let merge_strs = str_array(gguf, "tokenizer.ggml.merges")?;
        let mut merge_table = HashMap::with_capacity(merge_strs.len());
        for (rank, line) in merge_strs.iter().enumerate() {
            let Some((a, b)) = line.split_once(' ') else {
                continue;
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

        let eos_id = gguf
            .meta_u32("tokenizer.ggml.eos_token_id")
            .ok_or_else(|| EngineError::new("缺少 eos_token_id 元数据"))?;
        let pad_id = gguf
            .meta_u32("tokenizer.ggml.padding_token_id")
            .unwrap_or(248044);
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
