//! GGUF 二进制头部读取。

use super::{Shard, TensorInfo, TensorType, Value};
use crate::error::GgufError;
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

type HeaderOut = (HashMap<String, Value>, Vec<RawTensor>, u64);
type LoadOut = (
    HashMap<String, Value>,
    HashMap<String, TensorInfo>,
    Vec<Shard>,
);

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| GgufError::new("GGUF 读取偏移溢出"))?;
        if end > self.data.len() {
            return Err(GgufError::new("GGUF 文件在头部区域提前结束"));
        }
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, GgufError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn usize(&mut self) -> Result<usize, GgufError> {
        usize::try_from(self.u64()?).map_err(|_| GgufError::new("长度超出 usize 范围"))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.usize()?;
        let raw = self.take(len)?;
        String::from_utf8(raw.to_vec())
            .map_err(|e| GgufError::with_source("GGUF 字符串非 UTF-8", e))
    }

    fn value(&mut self, kind: u32) -> Result<Value, GgufError> {
        match kind {
            0 => Ok(Value::U8(self.u8()?)),
            1 => Ok(Value::I8(i8::from_le_bytes([self.u8()?]))),
            2 => Ok(Value::U16(self.u16()?)),
            3 => Ok(Value::I16(i16::from_le_bytes(self.u16()?.to_le_bytes()))),
            4 => Ok(Value::U32(self.u32()?)),
            5 => Ok(Value::I32(i32::from_le_bytes(self.u32()?.to_le_bytes()))),
            6 => Ok(Value::F32(f32::from_bits(self.u32()?))),
            7 => Ok(Value::Bool(self.u8()? != 0)),
            8 => Ok(Value::Str(self.string()?)),
            9 => {
                let elem_kind = self.u32()?;
                let n = self.usize()?;
                let mut items = Vec::with_capacity(n.min(1_000_000));
                for _ in 0..n {
                    items.push(self.value(elem_kind)?);
                }
                Ok(Value::Array(items))
            }
            10 => Ok(Value::U64(self.u64()?)),
            11 => Ok(Value::I64(i64::from_le_bytes(self.u64()?.to_le_bytes()))),
            12 => Ok(Value::F64(f64::from_bits(self.u64()?))),
            other => Err(GgufError::new(format!("未知元数据类型 {other}"))),
        }
    }
}

pub struct RawTensor {
    /// 张量名
    pub name: String,
    /// 维度
    pub dims: Vec<u64>,
    /// 格式
    pub dtype: TensorType,
    /// 偏移
    pub offset: u64,
}

#[allow(unsafe_code, reason = "只读映射模型权重")]
fn map_readonly(file: &File) -> Result<Mmap, GgufError> {
    // SAFETY: 模型文件只读打开，映射只读
    unsafe { Mmap::map(file) }.map_err(GgufError::from)
}

pub fn load_shards(path: &Path) -> Result<LoadOut, GgufError> {
    let paths = find_shard_paths(path)?;
    let mut shards = Vec::with_capacity(paths.len());
    let mut all_tensors = Vec::new();
    let mut merged_meta: HashMap<String, Value> = HashMap::new();

    for (file_idx, file_path) in paths.iter().enumerate() {
        let file = File::open(file_path)?;
        let mmap = map_readonly(&file)?;
        let (meta, raw_tensors, data_start) = parse_header(&mmap)?;
        for (k, v) in meta {
            merged_meta.entry(k).or_insert(v);
        }
        for raw in raw_tensors {
            let ne0 = raw.dims.first().copied().unwrap_or(0);
            if ne0 == 0 {
                return Err(GgufError::new("张量首维不能为 0"));
            }
            let rows = raw
                .dims
                .iter()
                .skip(1)
                .try_fold(1u64, |acc, d| acc.checked_mul(*d))
                .ok_or_else(|| GgufError::new("张量行数溢出"))?;
            let byte_len_u64 = raw
                .dtype
                .row_bytes(ne0)?
                .checked_mul(rows)
                .ok_or_else(|| GgufError::new("张量字节数溢出"))?;
            let byte_len =
                usize::try_from(byte_len_u64).map_err(|_| GgufError::new("张量过大无法寻址"))?;
            let abs_offset = data_start
                .checked_add(raw.offset)
                .ok_or_else(|| GgufError::new("张量偏移溢出"))?;
            let abs_usize =
                usize::try_from(abs_offset).map_err(|_| GgufError::new("张量偏移超出 usize"))?;
            let end = abs_usize
                .checked_add(byte_len)
                .ok_or_else(|| GgufError::new("张量末尾偏移溢出"))?;
            if end > mmap.len() {
                return Err(GgufError::new(format!(
                    "张量 {} 超出分片 {} 大小",
                    raw.name,
                    file_path.display()
                )));
            }
            all_tensors.push(TensorInfo {
                name: raw.name,
                dims: raw.dims,
                dtype: raw.dtype,
                file_idx,
                abs_offset,
                byte_len,
            });
        }
        shards.push(Shard { mmap });
    }

    let mut tensors = HashMap::with_capacity(all_tensors.len());
    for t in all_tensors {
        tensors.insert(t.name.clone(), t);
    }
    Ok((merged_meta, tensors, shards))
}

fn parse_header(mmap: &[u8]) -> Result<HeaderOut, GgufError> {
    let mut cur = Cursor::new(mmap, 0);
    let magic = cur.take(4)?;
    if magic != b"GGUF" {
        return Err(GgufError::new("文件魔数不是 GGUF"));
    }
    let version = cur.u32()?;
    if version != 3 {
        return Err(GgufError::new(format!("仅支持第三版，当前版本 {version}")));
    }
    let tensor_count = cur.usize()?;
    let kv_count = cur.usize()?;
    let mut meta = HashMap::with_capacity(kv_count);
    for _ in 0..kv_count {
        let key = cur.string()?;
        let kind = cur.u32()?;
        let value = cur.value(kind)?;
        meta.insert(key, value);
    }
    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = cur.string()?;
        let n_dims_u32 = cur.u32()?;
        let n_dims = usize::try_from(n_dims_u32).map_err(|_| GgufError::new("张量维度数溢出"))?;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(cur.u64()?);
        }
        let code = cur.u32()?;
        let dtype = TensorType::from_code(code)?;
        let offset = cur.u64()?;
        tensors.push(RawTensor {
            name,
            dims,
            dtype,
            offset,
        });
    }
    let alignment = meta
        .get("general.alignment")
        .and_then(Value::as_u64)
        .unwrap_or(32);
    if alignment == 0 {
        return Err(GgufError::new("GGUF 对齐值不能为 0"));
    }
    let pos_u64 = u64::try_from(cur.pos).map_err(|_| GgufError::new("头部大小溢出"))?;
    let data_start = pos_u64
        .div_ceil(alignment)
        .checked_mul(alignment)
        .ok_or_else(|| GgufError::new("数据起始偏移溢出"))?;
    let data_usize =
        usize::try_from(data_start).map_err(|_| GgufError::new("数据起始偏移超出 usize"))?;
    if data_usize > mmap.len() {
        return Err(GgufError::new("数据区起点超出文件长度"));
    }
    Ok((meta, tensors, data_start))
}

fn find_shard_paths(first: &Path) -> Result<Vec<PathBuf>, GgufError> {
    let name = first
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| GgufError::new("模型文件名非 UTF-8"))?;
    let Some(stem) = name.strip_suffix(".gguf") else {
        return Err(GgufError::new("模型路径必须以 gguf 结尾"));
    };
    let Some((prefix, suffix)) = stem.rsplit_once("-00001-of-") else {
        return Ok(vec![first.to_path_buf()]);
    };
    let total: usize = suffix
        .parse()
        .map_err(|_| GgufError::new("分片总数解析失败"))?;
    let parent = first.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::with_capacity(total.max(1));
    for idx in 1..=total {
        let file_name = format!("{prefix}-{idx:05}-of-{total:05}.gguf");
        out.push(parent.join(file_name));
    }
    Ok(out)
}
