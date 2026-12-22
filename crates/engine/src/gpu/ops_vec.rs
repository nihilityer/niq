//! 基础逐元素向量算子封装。

use super::ops::{Ops, bits, ceil_div, u32_usize};
use crate::error::EngineError;
use crate::gpu::batch::GpuBatch;

impl Ops {
    fn run_vec1(
        &self,
        batch: &mut GpuBatch,
        entry: &str,
        count: usize,
        buf: &wgpu::Buffer,
        params: [u32; 16],
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("vec", entry, None)?;
        batch.add(
            &pipe,
            &[(1, buf)],
            &params,
            (ceil_div(u32_usize(count)?, 256), 1, 1),
        )
    }

    /// 复制浮点段。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn copy_f32(
        &self,
        batch: &mut GpuBatch,
        src: &wgpu::Buffer,
        src_off: usize,
        dst: &wgpu::Buffer,
        dst_off: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("vec", "copy_v", None)?;
        let params = [
            u32_usize(count)?,
            0,
            0,
            0,
            u32_usize(src_off)?,
            u32_usize(dst_off)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, src), (2, dst)],
            &params,
            (ceil_div(u32_usize(count)?, 256), 1, 1),
        )
    }

    /// 原地缩放。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn scale_f32(
        &self,
        batch: &mut GpuBatch,
        buf: &wgpu::Buffer,
        off: usize,
        count: usize,
        s: f32,
    ) -> Result<(), EngineError> {
        let params = [
            u32_usize(count)?,
            0,
            0,
            0,
            u32_usize(off)?,
            0,
            0,
            0,
            bits(s),
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        self.run_vec1(batch, "scale_inplace", count, buf, params)
    }

    /// 原地激活变换。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn silu_f32(
        &self,
        batch: &mut GpuBatch,
        buf: &wgpu::Buffer,
        off: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let params = [
            u32_usize(count)?,
            0,
            0,
            0,
            u32_usize(off)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        self.run_vec1(batch, "silu_inplace", count, buf, params)
    }

    /// 原地累加向量。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn add_f32(
        &self,
        batch: &mut GpuBatch,
        src: &wgpu::Buffer,
        src_off: usize,
        dst: &wgpu::Buffer,
        dst_off: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("vec", "add_into", None)?;
        let params = [
            u32_usize(count)?,
            0,
            0,
            0,
            u32_usize(src_off)?,
            u32_usize(dst_off)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, src), (2, dst)],
            &params,
            (ceil_div(u32_usize(count)?, 256), 1, 1),
        )
    }

    /// 门控相乘 `out = val * sigmoid(gate)`。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "门控参数")]
    pub fn sigmoid_mul(
        &self,
        batch: &mut GpuBatch,
        val: &wgpu::Buffer,
        val_off: usize,
        gate: &wgpu::Buffer,
        gate_off: usize,
        out: &wgpu::Buffer,
        out_off: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("vec", "sigmoid_mul", None)?;
        let params = [
            u32_usize(count)?,
            0,
            0,
            0,
            u32_usize(val_off)?,
            u32_usize(out_off)?,
            u32_usize(gate_off)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, val), (2, gate), (3, out)],
            &params,
            (ceil_div(u32_usize(count)?, 256), 1, 1),
        )
    }

    /// 向量逐元素相乘。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn mul_f32(
        &self,
        batch: &mut GpuBatch,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        out: &wgpu::Buffer,
        out_off: usize,
        count: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("vec", "mul_v", None)?;
        let params = [
            u32_usize(count)?,
            0,
            0,
            0,
            0,
            u32_usize(out_off)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, a), (2, b), (3, out)],
            &params,
            (ceil_div(u32_usize(count)?, 256), 1, 1),
        )
    }

    /// 向量乘以门控标量的 sigmoid。
    ///
    /// # Errors
    /// GPU 执行失败时返回错误。
    pub fn scale_sigmoid_to(
        &self,
        batch: &mut GpuBatch,
        src: &wgpu::Buffer,
        dst: &wgpu::Buffer,
        logit: &wgpu::Buffer,
        count: usize,
    ) -> Result<(), EngineError> {
        let pipe = self.pipe("vec", "scale_sigmoid", None)?;
        let params = [
            u32_usize(count)?,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        batch.add(
            &pipe,
            &[(1, src), (3, logit), (4, dst)],
            &params,
            (ceil_div(u32_usize(count)?, 256), 1, 1),
        )
    }
}
