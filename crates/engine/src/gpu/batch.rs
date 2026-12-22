//! 批量录制计算分派与拷贝，单次提交。

use crate::error::EngineError;
use crate::gpu::context::GpuContext;
use std::sync::Arc;
use std::sync::mpsc;

#[derive(Debug)]
#[allow(variant_size_differences, reason = "内联固定数组避免每次堆分配")]
#[allow(clippy::large_enum_variant, reason = "内联固定数组避免每次堆分配")]
enum BatchOp {
    Compute {
        pipe: Arc<wgpu::ComputePipeline>,
        full_bufs: [wgpu::Buffer; 7],
        push: [u32; 16],
        push_len: usize,
        wg: (u32, u32, u32),
    },
    Copy {
        src: wgpu::Buffer,
        src_off: u64,
        dst: wgpu::Buffer,
        dst_off: u64,
        size: u64,
    },
}

/// 命令录制批。
#[derive(Debug)]
pub struct GpuBatch {
    ctx: Arc<GpuContext>,
    ops: Vec<BatchOp>,
}

impl GpuBatch {
    /// 新建空批次。
    #[must_use]
    pub fn new(ctx: &Arc<GpuContext>) -> Self {
        Self {
            ctx: Arc::clone(ctx),
            ops: Vec::with_capacity(64),
        }
    }

    /// 追加一次计算分派。
    ///
    /// # Errors
    /// 参数超过 push constant 上限或绑定序号越界时返回错误。
    pub fn add(
        &mut self,
        pipe: &Arc<wgpu::ComputePipeline>,
        buffers: &[(u32, &wgpu::Buffer)],
        params: &[u32],
        wg: (u32, u32, u32),
    ) -> Result<(), EngineError> {
        if params.len() > 16 {
            return Err(EngineError::new("push constants 超过 16 个 u32 上限"));
        }
        if wg.0 > 65535 || wg.1 > 65535 || wg.2 > 65535 {
            return Err(EngineError::new(
                "compute workgroup 网格超过单维 65535 上限",
            ));
        }
        let mut full_bufs = [
            self.ctx.dummy_buf.clone(),
            self.ctx.dummy_buf.clone(),
            self.ctx.dummy_buf.clone(),
            self.ctx.dummy_buf.clone(),
            self.ctx.dummy_buf.clone(),
            self.ctx.dummy_buf.clone(),
            self.ctx.dummy_buf.clone(),
        ];
        for (idx, b) in buffers {
            let pos = usize::try_from(*idx).map_err(|_| EngineError::new("绑定序号转换失败"))?;
            let slot = full_bufs
                .get_mut(pos)
                .ok_or_else(|| EngineError::new("绑定序号超出 0..6 范围"))?;
            *slot = (*b).clone();
        }
        let mut push = [0u32; 16];
        push[..params.len()].copy_from_slice(params);
        self.ops.push(BatchOp::Compute {
            pipe: Arc::clone(pipe),
            full_bufs,
            push,
            push_len: params.len(),
            wg,
        });
        Ok(())
    }

    /// 追加 GPU 内缓冲拷贝。
    pub fn copy(
        &mut self,
        src: &wgpu::Buffer,
        src_off: u64,
        dst: &wgpu::Buffer,
        dst_off: u64,
        size: u64,
    ) {
        self.ops.push(BatchOp::Copy {
            src: src.clone(),
            src_off,
            dst: dst.clone(),
            dst_off,
            size,
        });
    }

    /// 提交整批。
    ///
    /// # Errors
    /// 提交或设备校验失败时返回错误。
    pub fn submit(self) -> Result<(), EngineError> {
        self.run(None).map(|_| ())
    }

    /// 提交整批并一次性读回指定区域。
    ///
    /// # Errors
    /// 提交或读回映射失败时返回错误。
    pub fn submit_read(
        self,
        src: &wgpu::Buffer,
        src_off: u64,
        size: u64,
    ) -> Result<Vec<u8>, EngineError> {
        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("niq-batch-read"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.submit_read_with_staging(src, src_off, size, &staging)
    }

    /// 使用调用方提供的常驻读回缓冲提交并读取。
    ///
    /// # Errors
    /// 提交或映射失败时返回错误。
    pub fn submit_read_into(
        self,
        src: &wgpu::Buffer,
        src_off: u64,
        size: u64,
        staging: &wgpu::Buffer,
    ) -> Result<Vec<u8>, EngineError> {
        self.submit_read_with_staging(src, src_off, size, staging)
    }

    fn submit_read_with_staging(
        self,
        src: &wgpu::Buffer,
        src_off: u64,
        size: u64,
        staging: &wgpu::Buffer,
    ) -> Result<Vec<u8>, EngineError> {
        let device = self.ctx.device.clone();
        self.run(Some((src, src_off, staging, 0, size)))?;
        let (tx, rx) = mpsc::channel();
        staging
            .slice(0..size)
            .map_async(wgpu::MapMode::Read, move |res| match tx.send(res) {
                Ok(()) | Err(_) => {}
            });
        loop {
            let done = device
                .poll(wgpu::PollType::Poll)
                .map_err(|e| EngineError::new(format!("读回轮询失败: {e}")))?;
            if done.wait_finished() {
                break;
            }
            std::hint::spin_loop();
        }
        rx.recv()
            .map_err(|_| EngineError::new("读回回调通道关闭"))?
            .map_err(|e| EngineError::new(format!("读回映射失败: {e}")))?;
        let view = staging.slice(0..size).get_mapped_range();
        let out = view.to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }

    /// 提交整批并把两段浮点区域拼接读回到常驻缓冲。
    ///
    /// # Errors
    /// 提交或映射失败时返回错误。
    #[allow(clippy::too_many_arguments, reason = "两段读回参数")]
    pub fn submit_read2(
        self,
        src1: &wgpu::Buffer,
        off1: u64,
        size1: u64,
        src2: &wgpu::Buffer,
        off2: u64,
        size2: u64,
        staging: &wgpu::Buffer,
    ) -> Result<Vec<u8>, EngineError> {
        let total = size1 + size2;
        let device = self.ctx.device.clone();
        self.run_multi(&[
            (src1, off1, staging, 0, size1),
            (src2, off2, staging, size1, size2),
        ])?;
        let (tx, rx) = mpsc::channel();
        staging
            .slice(0..total)
            .map_async(wgpu::MapMode::Read, move |res| match tx.send(res) {
                Ok(()) | Err(_) => {}
            });
        loop {
            let done = device
                .poll(wgpu::PollType::Poll)
                .map_err(|e| EngineError::new(format!("读回轮询失败: {e}")))?;
            if done.wait_finished() {
                break;
            }
            std::hint::spin_loop();
        }
        rx.recv()
            .map_err(|_| EngineError::new("读回回调通道关闭"))?
            .map_err(|e| EngineError::new(format!("读回映射失败: {e}")))?;
        let view = staging.slice(0..total).get_mapped_range();
        let out = view.to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }

    fn run(
        self,
        extra_copy: Option<(&wgpu::Buffer, u64, &wgpu::Buffer, u64, u64)>,
    ) -> Result<(), EngineError> {
        match extra_copy {
            Some(e) => self.run_multi(&[e]),
            None => self.run_multi(&[]),
        }
    }

    fn run_multi(
        self,
        extra_copies: &[(&wgpu::Buffer, u64, &wgpu::Buffer, u64, u64)],
    ) -> Result<(), EngineError> {
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("niq-batch"),
            });
        let mut all_bgs: Vec<wgpu::BindGroup> = Vec::with_capacity(self.ops.len());
        let mut idx = 0usize;
        while idx < self.ops.len() {
            match &self.ops[idx] {
                BatchOp::Compute { .. } => {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: None,
                        timestamp_writes: None,
                    });
                    while idx < self.ops.len() {
                        let BatchOp::Compute {
                            pipe,
                            full_bufs,
                            push,
                            push_len,
                            wg,
                        } = &self.ops[idx]
                        else {
                            break;
                        };
                        let bg = self.ctx.cached_bind_group(pipe, full_bufs)?;
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, &bg, &[]);
                        if *push_len > 0 {
                            pass.set_push_constants(0, bytemuck::cast_slice(&push[..*push_len]));
                        }
                        pass.dispatch_workgroups(wg.0, wg.1, wg.2);
                        all_bgs.push(bg);
                        idx += 1;
                    }
                }
                BatchOp::Copy {
                    src,
                    src_off,
                    dst,
                    dst_off,
                    size,
                } => {
                    encoder.copy_buffer_to_buffer(src, *src_off, dst, *dst_off, *size);
                    idx += 1;
                }
            }
        }
        for (src, src_off, dst, dst_off, size) in extra_copies {
            encoder.copy_buffer_to_buffer(src, *src_off, dst, *dst_off, *size);
        }
        self.ctx.queue.submit(Some(encoder.finish()));
        drop(all_bgs);
        Ok(())
    }
}
