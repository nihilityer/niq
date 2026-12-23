//! `Qwen4` 预编译原生内核包加载与发射。

//! `qwen4` 模块提供 `Qwen4` 系列模型专用内核包与算子启动函数。

pub mod ops;

use nihility_iq_ze::{KArg, ZeContext, ZeError, ZeKernel, ZeList, ZeModule};
use serde::Deserialize;
use std::collections::HashMap;

const KERNELS_BIN: &[u8] = include_bytes!("../assets/qwen4/kernels.bin");
const MANIFEST_JSON: &str = include_str!("../assets/qwen4/manifest.json");

#[derive(Debug, Deserialize)]
struct ModMeta {
    offset: usize,
    size: usize,
}

#[derive(Debug, Deserialize)]
struct KernelMeta {
    symbol: String,
    module: usize,
    args: Vec<usize>,
    wg: u32,
}

#[derive(Debug, Deserialize)]
struct Manifest {
    modules: Vec<ModMeta>,
    kernels: HashMap<String, KernelMeta>,
}

#[derive(Debug)]
struct KernelEntry {
    kernel: ZeKernel,
    wg: u32,
    arg_sizes: Vec<usize>,
}

/// 内置内核表（模块与内核句柄常驻生命周期）。
#[derive(Debug)]
pub struct KernelTable {
    entries: HashMap<String, KernelEntry>,
    _modules: Vec<ZeModule>,
}

impl KernelTable {
    /// 加载内置 `Qwen4` 内核包。
    ///
    /// # Errors
    /// 清单解析、模块加载或内核创建失败时返回错误。
    pub fn load(ctx: &ZeContext) -> Result<Self, ZeError> {
        let manifest: Manifest = serde_json::from_str(MANIFEST_JSON)
            .map_err(|e| ZeError::with_source("内核清单 JSON 解析失败", e))?;
        let mut modules = Vec::with_capacity(manifest.modules.len());
        for m in &manifest.modules {
            let end = m
                .offset
                .checked_add(m.size)
                .ok_or_else(|| ZeError::new("内核模块偏移溢出"))?;
            let slice = KERNELS_BIN
                .get(m.offset..end)
                .ok_or_else(|| ZeError::new("内核模块切片越界"))?;
            modules.push(ZeModule::load(ctx, slice)?);
        }
        let mut entries = HashMap::with_capacity(manifest.kernels.len());
        for (key, meta) in manifest.kernels {
            let module = modules
                .get(meta.module)
                .ok_or_else(|| ZeError::new(format!("内核 {key} 模块索引越界")))?;
            let kernel = ZeKernel::create(module, &meta.symbol)?;
            entries.insert(
                key,
                KernelEntry {
                    kernel,
                    wg: meta.wg,
                    arg_sizes: meta.args,
                },
            );
        }
        Ok(Self {
            entries,
            _modules: modules,
        })
    }

    /// 向命令列表追加指定内核启动。
    ///
    /// # Errors
    /// 未知内核名、参数个数或字节数不匹配、驱动追加失败时返回错误。
    pub fn launch(&self, list: &ZeList, key: &str, gx: u32, args: &[KArg]) -> Result<(), ZeError> {
        let entry = self
            .entries
            .get(key)
            .ok_or_else(|| ZeError::new(format!("未知内置内核 {key}")))?;
        if entry.arg_sizes.len() != args.len() {
            return Err(ZeError::new(format!(
                "内核 {key} 参数个数不匹配: 期望 {} 实际 {}",
                entry.arg_sizes.len(),
                args.len()
            )));
        }
        for (i, a) in args.iter().enumerate() {
            if a.byte_size() != entry.arg_sizes[i] {
                return Err(ZeError::new(format!(
                    "内核 {key} 参数 {i} 字节数不匹配: 期望 {} 实际 {}",
                    entry.arg_sizes[i],
                    a.byte_size()
                )));
            }
        }
        list.launch(&entry.kernel, entry.wg, gx, args)
    }
}
