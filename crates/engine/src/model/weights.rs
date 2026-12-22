//! 非专家权重上显存与专家主机侧索引。

use crate::config::ModelConfig;
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;
use crate::gpu::context::GpuContext;
use crate::gpu::ops::Ops;
use nihility_iq_gguf::format::{ModelGguf, TensorInfo, TensorType};
use nihility_iq_gguf::quant;
use rayon::prelude::*;

/// 已上传到显存的二维矩阵权重。
pub struct GpuWeight {
    /// 缓冲句柄
    pub buf: wgpu::Buffer,
    /// 数据格式
    pub dtype: TensorType,
    /// 输入维
    pub ne0: usize,
    /// 输出维
    pub rows: usize,
    /// 行字节步长
    pub row_stride: usize,
}

impl std::fmt::Debug for GpuWeight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuWeight")
            .field("dtype", &self.dtype)
            .field("ne0", &self.ne0)
            .field("rows", &self.rows)
            .finish()
    }
}

impl GpuWeight {
    /// 从 GGUF 加载矩阵权重到显存。
    ///
    /// # Errors
    /// 张量缺失或参数转换失败时返回错误。
    pub fn load(ctx: &GpuContext, gguf: &ModelGguf, name: &str) -> Result<Self, EngineError> {
        let info = gguf
            .tensor(name)
            .ok_or_else(|| EngineError::new(format!("缺少张量 {name}")))?;
        let bytes = gguf.tensor_data(name)?;
        let ne0 = usize::try_from(info.ne0()).map_err(|_| EngineError::new("维度溢出"))?;
        let rows = usize::try_from(info.row_count()).map_err(|_| EngineError::new("行数溢出"))?;
        let row_stride = usize::try_from(info.dtype.row_bytes(info.ne0())?)
            .map_err(|_| EngineError::new("行步长溢出"))?;
        let buf = ctx.storage_from_bytes(name, bytes);
        Ok(Self {
            buf,
            dtype: info.dtype,
            ne0,
            rows,
            row_stride,
        })
    }

    /// 执行矩阵乘（可指定起始行与行数）。
    ///
    /// # Errors
    /// 越界或 GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "矩阵乘参数")]
    pub fn gemv(
        &self,
        ops: &Ops,
        batch: &mut GpuBatch,
        x: &wgpu::Buffer,
        x_off: usize,
        y: &wgpu::Buffer,
        y_off: usize,
        row_start: usize,
        n_rows: usize,
    ) -> Result<(), EngineError> {
        if row_start + n_rows > self.rows {
            return Err(EngineError::new(format!(
                "行切片越界 {row_start}+{n_rows}>{}",
                self.rows
            )));
        }
        ops.gemv(
            batch,
            self.dtype,
            &self.buf,
            row_start * self.row_stride,
            self.row_stride,
            x,
            x_off,
            y,
            y_off,
            self.ne0,
            n_rows,
        )
    }
}

/// 上传任意格式张量并转为 F32 向量缓冲。
///
/// # Errors
/// 张量缺失或反量化失败时返回错误。
pub fn upload_f32_vec(
    ctx: &GpuContext,
    gguf: &ModelGguf,
    name: &str,
) -> Result<wgpu::Buffer, EngineError> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| EngineError::new(format!("缺少张量 {name}")))?;
    let n = usize::try_from(info.element_count()).map_err(|_| EngineError::new("元素数溢出"))?;
    let bytes = gguf.tensor_data(name)?;
    let mut vals = vec![0.0f32; n];
    quant::dequantize(info.dtype, bytes, n, &mut vals)?;
    Ok(ctx.storage_from_bytes(name, bytemuck::cast_slice(&vals)))
}

/// 单个专家矩阵在主机分片中的位置描述。
#[derive(Debug, Clone)]
pub struct HostMat {
    /// 张量位置
    pub info: TensorInfo,
    /// 输入元素数
    pub ne0: usize,
    /// 输出行数
    pub rows: usize,
    /// 行字节步长
    pub row_stride: usize,
    /// 单专家字节数
    pub expert_bytes: usize,
}

impl HostMat {
    fn from_info(info: &TensorInfo) -> Result<Self, EngineError> {
        let ne0 = usize::try_from(info.ne0()).map_err(|_| EngineError::new("维度溢出"))?;
        let rows = usize::try_from(info.dims.get(1).copied().unwrap_or(1))
            .map_err(|_| EngineError::new("维度溢出"))?;
        let row_stride = usize::try_from(info.dtype.row_bytes(info.ne0())?)
            .map_err(|_| EngineError::new("行字节溢出"))?;
        let per_exp = row_stride
            .checked_mul(rows)
            .ok_or_else(|| EngineError::new("单专家字节数溢出"))?;
        Ok(Self {
            info: info.clone(),
            ne0,
            rows,
            row_stride,
            expert_bytes: per_exp,
        })
    }

    fn slice<'a>(&self, gguf: &'a ModelGguf, expert: usize) -> Result<&'a [u8], EngineError> {
        let off = expert
            .checked_mul(self.expert_bytes)
            .ok_or_else(|| EngineError::new("专家偏移溢出"))?;
        gguf.tensor_data_at(
            self.info.file_idx,
            self.info.abs_offset
                + u64::try_from(off).map_err(|_| EngineError::new("专家偏移转换失败"))?,
            self.expert_bytes,
        )
        .map_err(EngineError::from)
    }
}

/// 一层路由专家的主机权重视图。
#[derive(Debug, Clone)]
pub struct ExpertHost {
    /// 门投影
    pub gate: HostMat,
    /// 上投影
    pub up: HostMat,
    /// 下投影
    pub down: HostMat,
}

impl ExpertHost {
    fn load(gguf: &ModelGguf, layer: usize) -> Result<Self, EngineError> {
        let prefix = format!("blk.{layer}");
        let g = gguf
            .tensor(&format!("{prefix}.ffn_gate_exps.weight"))
            .ok_or_else(|| EngineError::new("缺少专家门权重"))?;
        let u = gguf
            .tensor(&format!("{prefix}.ffn_up_exps.weight"))
            .ok_or_else(|| EngineError::new("缺少专家上权重"))?;
        let d = gguf
            .tensor(&format!("{prefix}.ffn_down_exps.weight"))
            .ok_or_else(|| EngineError::new("缺少专家下权重"))?;
        Ok(Self {
            gate: HostMat::from_info(g)?,
            up: HostMat::from_info(u)?,
            down: HostMat::from_info(d)?,
        })
    }

    /// 在 CPU 上并行计算选中的专家输出加权和。
    ///
    /// # Errors
    /// 专家索引越界或点积失败时返回错误。
    pub fn compute_cpu(
        &self,
        gguf: &ModelGguf,
        x: &[f32],
        selected: &[(usize, f32)],
    ) -> Result<Vec<f32>, EngineError> {
        let partials: Vec<Vec<f32>> = selected
            .par_iter()
            .map(|&(e, w)| {
                if e >= usize::try_from(self.gate.info.dims[2]).unwrap_or(usize::MAX) {
                    return Err(EngineError::new(format!("专家编号越界 {e}")));
                }
                let gbytes = self.gate.slice(gguf, e)?;
                let ubytes = self.up.slice(gguf, e)?;
                let dbytes = self.down.slice(gguf, e)?;
                let nff = self.gate.rows;
                let mut g = vec![0.0f32; nff];
                let mut u = vec![0.0f32; nff];
                let mut act = vec![0.0f32; nff];
                quant::matmul_vec(self.gate.info.dtype, gbytes, self.gate.ne0, nff, x, &mut g)
                    .map_err(EngineError::from)?;
                quant::matmul_vec(self.up.info.dtype, ubytes, self.up.ne0, nff, x, &mut u)
                    .map_err(EngineError::from)?;
                for i in 0..nff {
                    let gv = g[i];
                    act[i] = (gv / (1.0 + (-gv).exp())) * u[i] * w;
                }
                let hidden = self.down.rows;
                let mut out = vec![0.0f32; hidden];
                quant::matmul_vec(
                    self.down.info.dtype,
                    dbytes,
                    self.down.ne0,
                    hidden,
                    &act,
                    &mut out,
                )
                .map_err(EngineError::from)?;
                Ok(out)
            })
            .collect::<Result<Vec<_>, EngineError>>()?;

        let hidden = self.down.rows;
        let mut total = vec![0.0f32; hidden];
        for p in partials {
            for i in 0..hidden {
                total[i] += p[i];
            }
        }
        Ok(total)
    }
}

/// 一层主干所需的全部权重。
#[derive(Debug)]
pub struct LayerWeights {
    /// HC 注意力前归一化
    pub hc_attn_norm: wgpu::Buffer,
    /// HC 注意力下降与注入合并矩阵
    pub hc_attn_down: GpuWeight,
    /// HC 注意力上升矩阵
    pub hc_attn_up: GpuWeight,
    /// HC FFN 前归一化
    pub hc_ffn_norm: wgpu::Buffer,
    /// HC FFN 下降与注入合并矩阵
    pub hc_ffn_down: GpuWeight,
    /// HC FFN 上升矩阵
    pub hc_ffn_up: GpuWeight,
    /// 路由器权重
    pub router: GpuWeight,
    /// 共享专家门
    pub s_gate: GpuWeight,
    /// 共享专家上投影
    pub s_up: GpuWeight,
    /// 共享专家下投影
    pub s_down: GpuWeight,
    /// 共享专家标量门
    pub s_logit: GpuWeight,
    /// 主机路由专家
    pub experts: ExpertHost,
    /// GDN 矩阵（线性层）
    pub gdn: Option<GdnWeights>,
    /// QSA 矩阵（全注意力层）
    pub qsa: Option<QsaWeights>,
}

/// GDN 层权重。
#[derive(Debug)]
pub struct GdnWeights {
    /// QKVZ 投影
    pub qkvz: GpuWeight,
    /// BETA/ALPHA 投影
    pub ba: GpuWeight,
    /// 卷积权重（单精度）
    pub conv_w: wgpu::Buffer,
    /// A 衰减系数
    pub ssm_a: wgpu::Buffer,
    /// 步长偏置
    pub dt_bias: wgpu::Buffer,
    /// 输出归一化权重
    pub ssm_norm: wgpu::Buffer,
    /// 输出投影
    pub out: GpuWeight,
}

/// QSA 层权重。
#[derive(Debug)]
pub struct QsaWeights {
    /// Q 与门联合投影
    pub q: GpuWeight,
    /// K 投影
    pub k: GpuWeight,
    /// V 投影
    pub v: GpuWeight,
    /// 输出投影
    pub out: GpuWeight,
    /// Q 归一化
    pub q_norm: wgpu::Buffer,
    /// K 归一化
    pub k_norm: wgpu::Buffer,
    /// 索引 Q 投影
    pub iq: GpuWeight,
    /// 索引 K 投影
    pub ik: GpuWeight,
    /// 索引 Q 归一化
    pub iq_norm: wgpu::Buffer,
    /// 索引 K 归一化
    pub ik_norm: wgpu::Buffer,
}

/// PLE 层权重。
#[derive(Debug)]
pub struct PleWeights {
    /// 键投影
    pub key: GpuWeight,
    /// 值投影
    pub value: GpuWeight,
    /// 键归一化
    pub norm_key: wgpu::Buffer,
    /// 查询归一化
    pub norm_query: wgpu::Buffer,
    /// 卷积输入归一化
    pub norm_conv: wgpu::Buffer,
    /// 卷积核权重（单精度）
    pub conv_w: wgpu::Buffer,
}

/// 加载第 `il` 层权重。
///
/// # Errors
/// 张量缺失或维度错误时返回错误。
pub fn load_layer(
    ctx: &GpuContext,
    gguf: &ModelGguf,
    cfg: &ModelConfig,
    il: usize,
) -> Result<LayerWeights, EngineError> {
    let p = format!("blk.{il}");
    let gdn = if cfg.recurrent_layers[il] {
        Some(GdnWeights {
            qkvz: GpuWeight::load(ctx, gguf, &format!("{p}.attn_qkv_gate.weight"))?,
            ba: GpuWeight::load(ctx, gguf, &format!("{p}.ssm_beta_alpha.weight"))?,
            conv_w: upload_f32_vec(ctx, gguf, &format!("{p}.ssm_conv1d.weight"))?,
            ssm_a: upload_f32_vec(ctx, gguf, &format!("{p}.ssm_a"))?,
            dt_bias: upload_f32_vec(ctx, gguf, &format!("{p}.ssm_dt.bias"))?,
            ssm_norm: upload_f32_vec(ctx, gguf, &format!("{p}.ssm_norm.weight"))?,
            out: GpuWeight::load(ctx, gguf, &format!("{p}.ssm_out.weight"))?,
        })
    } else {
        None
    };
    let qsa = if cfg.recurrent_layers[il] {
        None
    } else {
        Some(QsaWeights {
            q: GpuWeight::load(ctx, gguf, &format!("{p}.attn_q.weight"))?,
            k: GpuWeight::load(ctx, gguf, &format!("{p}.attn_k.weight"))?,
            v: GpuWeight::load(ctx, gguf, &format!("{p}.attn_v.weight"))?,
            out: GpuWeight::load(ctx, gguf, &format!("{p}.attn_output.weight"))?,
            q_norm: upload_f32_vec(ctx, gguf, &format!("{p}.attn_q_norm.weight"))?,
            k_norm: upload_f32_vec(ctx, gguf, &format!("{p}.attn_k_norm.weight"))?,
            iq: GpuWeight::load(ctx, gguf, &format!("{p}.indexer.q_proj.weight"))?,
            ik: GpuWeight::load(ctx, gguf, &format!("{p}.indexer.k_proj.weight"))?,
            iq_norm: upload_f32_vec(ctx, gguf, &format!("{p}.indexer.q_norm.weight"))?,
            ik_norm: upload_f32_vec(ctx, gguf, &format!("{p}.indexer.k_norm.weight"))?,
        })
    };

    Ok(LayerWeights {
        hc_attn_norm: upload_f32_vec(ctx, gguf, &format!("{p}.hc_attn_norm.weight"))?,
        hc_attn_down: GpuWeight::load(ctx, gguf, &format!("{p}.hc_attn_down_inject.weight"))?,
        hc_attn_up: GpuWeight::load(ctx, gguf, &format!("{p}.hc_attn_up.weight"))?,
        hc_ffn_norm: upload_f32_vec(ctx, gguf, &format!("{p}.hc_ffn_norm.weight"))?,
        hc_ffn_down: GpuWeight::load(ctx, gguf, &format!("{p}.hc_ffn_down_inject.weight"))?,
        hc_ffn_up: GpuWeight::load(ctx, gguf, &format!("{p}.hc_ffn_up.weight"))?,
        router: GpuWeight::load(ctx, gguf, &format!("{p}.ffn_gate_inp.weight"))?,
        s_gate: GpuWeight::load(ctx, gguf, &format!("{p}.ffn_gate_shexp.weight"))?,
        s_up: GpuWeight::load(ctx, gguf, &format!("{p}.ffn_up_shexp.weight"))?,
        s_down: GpuWeight::load(ctx, gguf, &format!("{p}.ffn_down_shexp.weight"))?,
        s_logit: GpuWeight::load(ctx, gguf, &format!("{p}.ffn_gate_inp_shexp.weight"))?,
        experts: ExpertHost::load(gguf, il)?,
        gdn,
        qsa,
    })
}

/// 加载 PLE 层权重。
///
/// # Errors
/// 张量缺失时返回错误。
pub fn load_ple(
    ctx: &GpuContext,
    gguf: &ModelGguf,
    layer: usize,
) -> Result<PleWeights, EngineError> {
    let p = format!("blk.{layer}");
    Ok(PleWeights {
        key: GpuWeight::load(ctx, gguf, &format!("{p}.ple_key.weight"))?,
        value: GpuWeight::load(ctx, gguf, &format!("{p}.ple_value.weight"))?,
        norm_key: upload_f32_vec(ctx, gguf, &format!("{p}.ple_norm_key.weight"))?,
        norm_query: upload_f32_vec(ctx, gguf, &format!("{p}.ple_norm_query.weight"))?,
        norm_conv: upload_f32_vec(ctx, gguf, &format!("{p}.ple_norm_conv.weight"))?,
        conv_w: upload_f32_vec(ctx, gguf, &format!("{p}.ple_conv1d.weight"))?,
    })
}
