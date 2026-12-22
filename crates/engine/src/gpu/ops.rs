//! 模型基础算子的 WGSL 调用封装。

use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use crate::gpu::context::GpuContext;
use nihility_iq_gguf::format::TensorType;
use std::sync::Arc;

pub(super) const DEQ_WGSL: &str = include_str!("../../shaders/deq.wgsl");

pub(super) const PRELUDE: &str = r#"
struct Params {
    n0: u32, n1: u32, n2: u32, n3: u32,
    off0: u32, off1: u32, off2: u32, off3: u32,
    f0: u32, f1: u32, f2: u32, f3: u32,
    i0: u32, i1: u32, i2: u32, i3: u32,
};
var<push_constant> p: Params;
@group(0) @binding(0) var<storage, read_write> u32_a: array<u32>;
@group(0) @binding(1) var<storage, read_write> f_a: array<f32>;
@group(0) @binding(2) var<storage, read_write> f_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> f_c: array<f32>;
@group(0) @binding(4) var<storage, read_write> f_d: array<f32>;
@group(0) @binding(5) var<storage, read_write> f_e: array<f32>;
@group(0) @binding(6) var<storage, read_write> f_f: array<f32>;
fn sigmoid_f(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
fn silu_f(x: f32) -> f32 { return x * sigmoid_f(x); }
fn pf0() -> f32 { return bitcast<f32>(p.f0); }
fn pf1() -> f32 { return bitcast<f32>(p.f1); }
fn pf2() -> f32 { return bitcast<f32>(p.f2); }
"#;

#[inline]
pub(super) const fn bits(v: f32) -> u32 {
    v.to_bits()
}

#[inline]
pub(super) fn u32_usize(v: usize) -> Result<u32, EngineError> {
    u32::try_from(v).map_err(|_| EngineError::new("参数超出 u32 范围"))
}

#[inline]
pub(super) const fn ceil_div(n: u32, d: u32) -> u32 {
    n.div_ceil(d)
}

/// 算子库（缓存各管线句柄）。
#[derive(Debug)]
pub struct Ops {
    /// 上下文
    pub ctx: Arc<GpuContext>,
    pipe_ids: std::sync::Mutex<std::collections::HashMap<u64, Arc<wgpu::ComputePipeline>>>,
}

impl Ops {
    /// 新建算子库。
    #[must_use]
    pub fn new(ctx: Arc<GpuContext>) -> Self {
        Self {
            ctx,
            pipe_ids: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    pub(super) fn pipe(
        &self,
        name: &str,
        entry: &str,
        extra: Option<&str>,
    ) -> Result<Arc<wgpu::ComputePipeline>, EngineError> {
        let id = hash_key(name, entry, extra);
        if let Ok(cache) = self.pipe_ids.lock()
            && let Some(p) = cache.get(&id)
        {
            return Ok(Arc::clone(p));
        }
        let key = match extra {
            Some(e) => format!("{name}_{e}_{entry}"),
            None => format!("{name}_{entry}"),
        };
        let body_raw = match name {
            "gemv" => include_str!("../../shaders/gemv.wgsl").to_owned(),
            "norm" => include_str!("../../shaders/norm_rope.wgsl").to_owned(),
            "vec" => include_str!("../../shaders/vec_ops.wgsl").to_owned(),
            "gdn" => include_str!("../../shaders/gdn.wgsl").to_owned(),
            "qsa" => include_str!("../../shaders/qsa.wgsl").to_owned(),
            "ple" => include_str!("../../shaders/ple.wgsl").to_owned(),
            "moe" => include_str!("../../shaders/moe.wgsl").to_owned(),
            "pf_core" => include_str!("../../shaders/pf_core.wgsl").to_owned(),
            "pf_attn" => include_str!("../../shaders/pf_attn.wgsl").to_owned(),
            "pf_ple" => include_str!("../../shaders/pf_ple.wgsl").to_owned(),
            other => return Err(EngineError::new(format!("未知内核文件 {other}"))),
        };
        let body = if name == "moe" && entry == "moe_gemv" {
            match extra {
                Some(code_str) => body_raw.replacen(
                    "const MOE_DT: u32 = 12u;",
                    &format!("const MOE_DT: u32 = {code_str}u;"),
                    1,
                ),
                None => return Err(EngineError::new("moe_gemv 缺少量化格式参数")),
            }
        } else {
            body_raw
        };
        let extra_src = if name == "moe" && entry == "moe_gemv" {
            ""
        } else {
            extra.unwrap_or("")
        };
        let src = format!("{PRELUDE}\n{extra_src}\n{body}");
        let pipe = self.ctx.pipeline(&key, &src, entry)?;
        if let Ok(mut cache) = self.pipe_ids.lock() {
            cache.insert(id, Arc::clone(&pipe));
        }
        Ok(pipe)
    }

    /// 量化矩阵向量乘（普通模式）。
    ///
    /// # Errors
    /// 维度转换或 GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "GEMV 参数")]
    pub fn gemv(
        &self,
        batch: &mut GpuBatch,
        dtype: TensorType,
        weight: &wgpu::Buffer,
        w_byte_off: usize,
        row_stride_bytes: usize,
        x: &wgpu::Buffer,
        x_off: usize,
        y: &wgpu::Buffer,
        y_off: usize,
        ne0: usize,
        ne1: usize,
    ) -> Result<(), EngineError> {
        self.gemv_mode(
            batch,
            dtype,
            weight,
            w_byte_off,
            row_stride_bytes,
            x,
            x_off,
            y,
            y_off,
            ne0,
            ne1,
            x,
            0,
            0,
            0,
            1.0,
            0,
        )
    }

    /// 带输入门控与输出尾端融合的矩阵向量乘。
    ///
    /// `in_mode`: 0 普通，1 `x*sigmoid(aux)`，2 `silu(x)*aux`；`epi_mode` 为 1 时乘 `epi_s` 并对前 `epi_n` 个输出做激活。
    ///
    /// # Errors
    /// 维度转换或 GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "融合 GEMV 参数")]
    pub fn gemv_mode(
        &self,
        batch: &mut GpuBatch,
        dtype: TensorType,
        weight: &wgpu::Buffer,
        w_byte_off: usize,
        row_stride_bytes: usize,
        x: &wgpu::Buffer,
        x_off: usize,
        y: &wgpu::Buffer,
        y_off: usize,
        ne0: usize,
        ne1: usize,
        aux: &wgpu::Buffer,
        aux_off: usize,
        in_mode: u32,
        epi_mode: u32,
        epi_s: f32,
        epi_n: usize,
    ) -> Result<(), EngineError> {
        let code = match dtype {
            TensorType::F32 => 0u32,
            TensorType::F16 => 1,
            TensorType::Q8_0 => 8,
            TensorType::Q4K => 12,
            TensorType::Q5K => 13,
            TensorType::Q6K => 14,
            TensorType::Iq4Nl => 20,
            TensorType::Bf16 => 30,
        };
        let pipe = self.gemv_specialized(code)?;
        let params = [
            u32_usize(ne0)?,
            u32_usize(ne1)?,
            u32_usize(row_stride_bytes)?,
            u32_usize(epi_n)?,
            u32_usize(w_byte_off)?,
            u32_usize(x_off)?,
            u32_usize(y_off)?,
            u32_usize(aux_off)?,
            bits(epi_s),
            0,
            0,
            0,
            in_mode,
            epi_mode,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(0, weight), (1, x), (2, y), (3, aux)],
            &params,
            (ceil_div(u32_usize(ne1)?, 16), 1, 1),
        )
    }

    pub(super) fn custom_pipe(
        &self,
        cache_id: u64,
        key: &str,
        src: &str,
        entry: &str,
    ) -> Result<Arc<wgpu::ComputePipeline>, EngineError> {
        if let Ok(cache) = self.pipe_ids.lock()
            && let Some(p) = cache.get(&cache_id)
        {
            return Ok(Arc::clone(p));
        }
        let pipe = self.ctx.pipeline(key, src, entry)?;
        if let Ok(mut cache) = self.pipe_ids.lock() {
            cache.insert(cache_id, Arc::clone(&pipe));
        }
        Ok(pipe)
    }

    fn gemv_specialized(&self, code: u32) -> Result<Arc<wgpu::ComputePipeline>, EngineError> {
        let id = 0x1000 + u64::from(code);
        if let Ok(cache) = self.pipe_ids.lock()
            && let Some(p) = cache.get(&id)
        {
            return Ok(Arc::clone(p));
        }
        let body = include_str!("../../shaders/gemv.wgsl")
            .replacen(
                "const DTYPE: u32 = 0u;",
                &format!("const DTYPE: u32 = {code}u;\n{DEQ_WGSL}"),
                1,
            )
            .replacen("const LANES: u32 = 32u;", "const LANES: u32 = 16u;", 1);
        let key = format!("gemv_dtype_{code}_l16");
        let src = format!("{PRELUDE}\n{body}");
        let pipe = self.ctx.pipeline(&key, &src, "main")?;
        if let Ok(mut cache) = self.pipe_ids.lock() {
            cache.insert(id, Arc::clone(&pipe));
        }
        Ok(pipe)
    }

    /// 分组归一化或向量二范数归一化。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "归一化参数")]
    pub fn rmsnorm(
        &self,
        batch: &mut GpuBatch,
        x: &wgpu::Buffer,
        x_off: usize,
        gamma: &wgpu::Buffer,
        g_off: usize,
        g_stride: usize,
        y: &wgpu::Buffer,
        y_off: usize,
        group_size: usize,
        n_groups: usize,
        eps: f32,
        l2_sum: bool,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("norm", "rmsnorm", None)?;
        let flag = u32::from(l2_sum);
        let params = [
            u32_usize(group_size)?,
            u32_usize(n_groups)?,
            0,
            0,
            u32_usize(x_off)?,
            u32_usize(y_off)?,
            u32_usize(g_off)?,
            0,
            bits(eps),
            0,
            0,
            0,
            u32_usize(g_stride)?,
            flag,
            flag,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, x), (2, gamma), (3, y)],
            &params,
            (u32_usize(n_groups)?, 1, 1),
        )
    }

    /// 原地旋转位置编码（半分配对）。
    ///
    /// # Errors
    /// 参数或 GPU 失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "旋转参数")]
    pub fn rope(
        &self,
        batch: &mut GpuBatch,
        x: &wgpu::Buffer,
        x_off: usize,
        head_dim: usize,
        n_heads: usize,
        pos: u32,
        rope_dim: usize,
        theta: f32,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("norm", "rope_inplace", None)?;
        let pos_f = pos as f32;
        let params = [
            u32_usize(head_dim)?,
            u32_usize(n_heads)?,
            pos,
            0,
            u32_usize(x_off)?,
            0,
            0,
            0,
            pos_f.to_bits(),
            bits(theta),
            0,
            0,
            u32_usize(rope_dim)?,
            0,
            0,
            0,
        ];
        let total = n_heads * (rope_dim / 2);
        let wgs = ceil_div(u32_usize(total)?, 64);
        batch.add(&pipe, &[(1, x)], &params, (wgs, 1, 1))
    }
}

fn hash_key(a: &str, b: &str, c: Option<&str>) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for part in [
        a.as_bytes(),
        b.as_bytes(),
        c.map_or(&[][..], |s| s.as_bytes()),
    ] {
        for &byte in part {
            h ^= u64::from(byte);
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
