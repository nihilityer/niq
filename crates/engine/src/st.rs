//! 标准 `safetensors` 分片与索引读取（纯定位读，不常驻 mmap）。

use crate::error::EngineError;
use half::bf16;
use nihility_iq_ze::read_at_exact;
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Debug, Deserialize)]
struct StIndexFile {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct TensorHeader {
    #[serde(default)]
    dtype: Option<String>,
    #[serde(default)]
    shape: Option<Vec<usize>>,
    #[serde(default)]
    data_offsets: Option<Vec<usize>>,
}

/// 单个张量在分片文件中的位置与元信息。
#[derive(Debug, Clone)]
pub struct StTensor {
    /// 所属分片文件句柄
    pub file: Arc<File>,
    /// 数据区绝对文件偏移
    pub offset: u64,
    /// 数据字节数
    pub size: usize,
    /// `safetensors` dtype 名称
    pub dtype: String,
    /// 张量形状
    pub shape: Vec<usize>,
}

impl StTensor {
    /// 精确读取该张量的全部原始字节。
    pub fn read_all(&self) -> Result<Vec<u8>, EngineError> {
        let mut buf = vec![0u8; self.size];
        read_at_exact(&self.file, &mut buf, self.offset).map_err(EngineError::from)?;
        Ok(buf)
    }
}

/// `safetensors` 权重存储索引。
#[derive(Debug)]
pub struct StStore {
    tensors: HashMap<String, StTensor>,
}

fn parse_shard(
    file: &Arc<File>,
    wanted: Option<&BTreeSet<String>>,
    out: &mut HashMap<String, StTensor>,
) -> Result<(), EngineError> {
    let mut len_buf = [0u8; 8];
    read_at_exact(file, &mut len_buf, 0)?;
    let hlen_u64 = u64::from_le_bytes(len_buf);
    if hlen_u64 == 0 || hlen_u64 > MAX_HEADER_BYTES {
        return Err(EngineError::new(format!(
            "非法 safetensors 头长度 {hlen_u64}"
        )));
    }
    let hlen = usize::try_from(hlen_u64).map_err(|_| EngineError::new("头长度溢出"))?;
    let mut hbuf = vec![0u8; hlen];
    read_at_exact(file, &mut hbuf, 8)?;
    let hdr: HashMap<String, TensorHeader> = serde_json::from_slice(&hbuf)?;
    let data_start = hlen_u64 + 8;
    let file_len = file.metadata()?.len();

    for (name, entry) in hdr {
        if name == "__metadata__" {
            continue;
        }
        if let Some(set) = wanted
            && !set.contains(&name)
        {
            continue;
        }
        let (Some(dtype), Some(shape), Some(doff)) = (entry.dtype, entry.shape, entry.data_offsets)
        else {
            return Err(EngineError::new(format!("张量 {name} 头字段不完整")));
        };
        if doff.len() != 2 || doff[1] < doff[0] {
            return Err(EngineError::new(format!("张量 {name} data_offsets 非法")));
        }
        let size = doff[1] - doff[0];
        let offset = data_start
            .checked_add(u64::try_from(doff[0]).map_err(|_| EngineError::new("偏移溢出"))?)
            .ok_or_else(|| EngineError::new("张量偏移溢出"))?;
        let end = offset
            .checked_add(u64::try_from(size).map_err(|_| EngineError::new("大小溢出"))?)
            .ok_or_else(|| EngineError::new("张量末尾溢出"))?;
        if end > file_len {
            return Err(EngineError::new(format!("张量 {name} 超出分片文件大小")));
        }
        out.insert(
            name,
            StTensor {
                file: Arc::clone(file),
                offset,
                size,
                dtype,
                shape,
            },
        );
    }
    Ok(())
}

impl StStore {
    /// 打开模型目录中的 `safetensors` 权重（优先使用标准 `model.safetensors.index.json`）。
    pub fn open(dir: &Path) -> Result<Self, EngineError> {
        let idx_path = dir.join("model.safetensors.index.json");
        let mut tensors = HashMap::new();
        if idx_path.is_file() {
            let idx: StIndexFile = serde_json::from_slice(&std::fs::read(&idx_path)?)?;
            let mut by_file: HashMap<String, BTreeSet<String>> = HashMap::new();
            for (name, fname) in &idx.weight_map {
                by_file
                    .entry(fname.clone())
                    .or_default()
                    .insert(name.clone());
            }
            let mut files: Vec<(String, BTreeSet<String>)> = by_file.into_iter().collect();
            files.sort_by(|a, b| a.0.cmp(&b.0));
            for (fname, wanted) in files {
                let file = Arc::new(File::open(dir.join(&fname))?);
                parse_shard(&file, Some(&wanted), &mut tensors)?;
            }
        } else {
            let mut shard_names: Vec<PathBuf> = Vec::new();
            for entry in std::fs::read_dir(dir)? {
                let p = entry?.path();
                if p.is_file() && p.extension().is_some_and(|e| e == "safetensors") {
                    shard_names.push(p);
                }
            }
            shard_names.sort();
            if shard_names.is_empty() {
                return Err(EngineError::new(format!(
                    "目录中未找到 safetensors 文件: {}",
                    dir.display()
                )));
            }
            for path in shard_names {
                let file = Arc::new(File::open(path)?);
                parse_shard(&file, None, &mut tensors)?;
            }
        }
        Ok(Self { tensors })
    }

    /// 是否包含指定张量名。
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// 收集去重后的底层分片文件句柄。
    pub fn unique_files(&self) -> Vec<Arc<File>> {
        let mut out: Vec<Arc<File>> = Vec::new();
        for t in self.tensors.values() {
            if !out.iter().any(|f| Arc::ptr_eq(f, &t.file)) {
                out.push(t.file.clone());
            }
        }
        out
    }

    /// 获取张量位置描述（含 `Arc<File>` 克隆，可安全跨线程读取）。
    pub fn tensor(&self, name: &str) -> Result<StTensor, EngineError> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| EngineError::new(format!("safetensors 缺少张量 {name}")))
    }

    /// 读取张量原始字节。
    pub fn bytes(&self, name: &str) -> Result<Vec<u8>, EngineError> {
        self.tensor(name)?.read_all()
    }

    /// 读取 `BF16` 张量为 `f32` 向量。
    pub fn bf16_f32(&self, name: &str) -> Result<Vec<f32>, EngineError> {
        let t = self.tensor(name)?;
        if t.dtype != "BF16" || !t.size.is_multiple_of(2) {
            return Err(EngineError::new(format!(
                "张量 {name} 不是 BF16 或长度为奇数"
            )));
        }
        let raw = t.read_all()?;
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect())
    }

    /// 读取 `I64` 张量为 `i64` 向量。
    pub fn bf16_i64(&self, name: &str) -> Result<Vec<i64>, EngineError> {
        let t = self.tensor(name)?;
        if t.dtype != "I64" || !t.size.is_multiple_of(8) {
            return Err(EngineError::new(format!("张量 {name} 不是 I64")));
        }
        let raw = t.read_all()?;
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect())
    }

    /// 读取 `BF16` 并逐项加 1 转回 `BF16` 小端字节。
    pub fn plus_one_bf16(&self, name: &str) -> Result<Vec<u8>, EngineError> {
        let vals = self.bf16_f32(name)?;
        let mut out = Vec::with_capacity(vals.len() * 2);
        for v in vals {
            out.extend_from_slice(&bf16::from_f32(v + 1.0).to_le_bytes());
        }
        Ok(out)
    }

    /// 按给定顺序拼接多个张量原始字节。
    pub fn concat_rows(&self, names: &[String]) -> Result<Vec<u8>, EngineError> {
        let mut out = Vec::new();
        for n in names {
            out.extend_from_slice(&self.bytes(n)?);
        }
        Ok(out)
    }

    /// 拼接多个张量并按指定行数零填充。
    pub fn concat_padded_rows(
        &self,
        names: &[String],
        n_pad: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let mut data = Vec::new();
        let mut rows_total = 0usize;
        for n in names {
            let t = self.tensor(n)?;
            let rows = t.shape.first().copied().unwrap_or(1);
            data.extend_from_slice(&t.read_all()?);
            rows_total += rows;
        }
        if rows_total == 0 || !data.len().is_multiple_of(rows_total) || n_pad < rows_total {
            return Err(EngineError::new("权重拼接行数不匹配"));
        }
        let row_bytes = data.len() / rows_total;
        let mut out = vec![0u8; n_pad * row_bytes];
        out[..data.len()].copy_from_slice(&data);
        Ok(out)
    }
}
