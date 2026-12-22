//! GGUF v3 文件索引与元数据访问。

mod header;

use crate::error::GgufError;
use memmap2::Mmap;
use std::collections::HashMap;
use std::path::Path;

use header::load_shards;

/// 张量元素格式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorType {
    /// 单精度浮点
    F32,
    /// 半精度浮点
    F16,
    /// 八位量化
    Q8_0,
    /// 四位分组量化
    Q4K,
    /// 五位分组量化
    Q5K,
    /// 六位分组量化
    Q6K,
    /// 四位非线性量化
    Iq4Nl,
    /// 脑浮点格式
    Bf16,
}

impl TensorType {
    /// 从 GGML 编号解析。
    ///
    /// # Errors
    /// 未知编号返回错误。
    pub fn from_code(code: u32) -> Result<Self, GgufError> {
        match code {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            20 => Ok(Self::Iq4Nl),
            30 => Ok(Self::Bf16),
            other => Err(GgufError::new(format!("不支持的张量类型编号 {other}"))),
        }
    }

    /// 块内元素数。
    #[must_use]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q8_0 | Self::Iq4Nl => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    /// 块字节数。
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq4Nl => 18,
        }
    }

    /// 行字节数。
    ///
    /// # Errors
    /// 长度不能被块整除时返回错误。
    pub fn row_bytes(self, ne0: u64) -> Result<u64, GgufError> {
        let be =
            u64::try_from(self.block_elems()).map_err(|_| GgufError::new("块元素数转换失败"))?;
        if !ne0.is_multiple_of(be) {
            return Err(GgufError::new("行长度不是量化块大小的整数倍"));
        }
        let bb =
            u64::try_from(self.block_bytes()).map_err(|_| GgufError::new("块字节数转换失败"))?;
        Ok((ne0 / be) * bb)
    }
}

/// GGUF 元数据值。
#[derive(Debug, Clone)]
#[allow(variant_size_differences, reason = "元数据类型异构")]
pub enum Value {
    /// 无符号八位
    U8(u8),
    /// 有符号八位
    I8(i8),
    /// 无符号十六位
    U16(u16),
    /// 有符号十六位
    I16(i16),
    /// 无符号卅二位
    U32(u32),
    /// 有符号卅二位
    I32(i32),
    /// 无符号六十四位
    U64(u64),
    /// 有符号六十四位
    I64(i64),
    /// 单精度值
    F32(f32),
    /// 双精度值
    F64(f64),
    /// 布尔值
    Bool(bool),
    /// 字符串
    Str(String),
    /// 数组
    Array(Vec<Self>),
}

impl Value {
    /// 取无符号六十四位值。
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(u64::from(*v)),
            Self::U16(v) => Some(u64::from(*v)),
            Self::U32(v) => Some(u64::from(*v)),
            Self::U64(v) => Some(*v),
            Self::I8(v) => u64::try_from(*v).ok(),
            Self::I16(v) => u64::try_from(*v).ok(),
            Self::I32(v) => u64::try_from(*v).ok(),
            Self::I64(v) => u64::try_from(*v).ok(),
            Self::F32(_) | Self::F64(_) | Self::Bool(_) | Self::Str(_) | Self::Array(_) => None,
        }
    }

    /// 取三十二位值。
    #[must_use]
    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    /// 取浮点值。
    #[must_use]
    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F32(v) => Some(*v as f64),
            Self::F64(v) => Some(*v),
            _ => None,
        }
    }

    /// 取字符串引用。
    #[must_use]
    pub const fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(v) => Some(v.as_str()),
            _ => None,
        }
    }

    /// 取数组引用。
    #[must_use]
    pub const fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// 取布尔值。
    #[must_use]
    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }
}

/// 单个张量目录项。
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// 张量名
    pub name: String,
    /// 维度表
    pub dims: Vec<u64>,
    /// 元素格式
    pub dtype: TensorType,
    /// 分片序号
    pub file_idx: usize,
    /// 绝对偏移
    pub abs_offset: u64,
    /// 字节长度
    pub byte_len: usize,
}

impl TensorInfo {
    /// 元素总数。
    #[must_use]
    pub fn element_count(&self) -> u64 {
        self.dims.iter().product()
    }

    /// 首维长度。
    #[must_use]
    pub fn ne0(&self) -> u64 {
        self.dims.first().copied().unwrap_or(0)
    }

    /// 行数（次维乘积）。
    #[must_use]
    pub fn row_count(&self) -> u64 {
        self.dims.iter().skip(1).product()
    }
}

#[derive(Debug)]
struct Shard {
    /// 映射
    pub mmap: Mmap,
}

/// 多文件 GGUF 模型。
#[derive(Debug)]
pub struct ModelGguf {
    /// 元数据表
    pub metadata: HashMap<String, Value>,
    /// 张量目录
    pub tensors: HashMap<String, TensorInfo>,
    shard_count: usize,
    shards: Vec<Shard>,
}

impl ModelGguf {
    /// 打开首分片并自动发现其余分片。
    ///
    /// # Errors
    /// 文件缺失、非 GGUF v3 或偏移越界时返回错误。
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let (metadata, tensors, shards) = load_shards(path)?;
        Ok(Self {
            metadata,
            tensors,
            shard_count: shards.len(),
            shards,
        })
    }

    /// 分片总数。
    #[must_use]
    pub const fn shard_count(&self) -> usize {
        self.shard_count
    }

    /// 查询元数据。
    #[must_use]
    pub fn meta(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    /// 查询张量信息。
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// 取张量只读字节切片。
    ///
    /// # Errors
    /// 张量不存在时返回错误。
    pub fn tensor_data(&self, name: &str) -> Result<&[u8], GgufError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::new(format!("缺少张量 {name}")))?;
        self.tensor_data_at(info.file_idx, info.abs_offset, info.byte_len)
    }

    /// 取任意分片内偏移切片。
    ///
    /// # Errors
    /// 越界或分片不存在时返回错误。
    pub fn tensor_data_at(
        &self,
        file_idx: usize,
        abs_offset: u64,
        byte_len: usize,
    ) -> Result<&[u8], GgufError> {
        let shard = self
            .shards
            .get(file_idx)
            .ok_or_else(|| GgufError::new("分片索引越界"))?;
        let start = usize::try_from(abs_offset).map_err(|_| GgufError::new("偏移超出 usize"))?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| GgufError::new("切片末尾偏移溢出"))?;
        if end > shard.mmap.len() {
            return Err(GgufError::new("切片超出分片文件大小"));
        }
        Ok(&shard.mmap[start..end])
    }

    /// 读取元数据六十四位值。
    #[must_use]
    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta(key).and_then(Value::as_u64)
    }

    /// 读取元数据三十二位值。
    #[must_use]
    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        self.meta(key).and_then(Value::as_u32)
    }

    /// 读取元数据浮点。
    #[must_use]
    pub fn meta_f64(&self, key: &str) -> Option<f64> {
        self.meta(key).and_then(Value::as_f64)
    }

    /// 读取元数据字符串。
    #[must_use]
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta(key).and_then(Value::as_str)
    }
}
