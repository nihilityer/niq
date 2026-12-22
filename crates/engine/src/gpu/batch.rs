//! 批量录制计算分派与拷贝，单次提交。

use crate::error::EngineError;
use crate::gpu::context::GpuContext;
use std::sync::Arc;
use std::sync::mpsc;

#[derive(Debug)]
enum BatchOp {
    Compute {
        pipe: Arc<wgpu::ComputePipeline>,
        bindings: Vec<(u32, wgpu::Buffer)>,
        push: Vec<u8>,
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
    ctx: std::sync::Arc<GpuContext>,
    ops: Vec<BatchOp>,
}

impl GpuBatch {
    /// 新建空批次。
    #[must_use]
    pub fn new(ctx: &std::sync::Arc<GpuContext>) -> Self {
        Self {
            ctx: std::sync::Arc::clone(ctx),
            ops: Vec::new(),
        }
    }

    /// 追加一次计算分派。
    ///
    /// # Errors
    /// 绑定序号或缓冲列表非法时返回错误。
    pub fn add(
        &mut self,
        pipe: &Arc<wgpu::ComputePipeline>,
        buffers: &[(u32, &wgpu::Buffer)],
        params: &[u32],
        wg: (u32, u32, u32),
    ) -> Result<(), EngineError> {
        if params.len() * 4 > 256 {
            return Err(EngineError::new("push constants 超过 256 字节限制"));
        }
        let mut cloned = Vec::with_capacity(buffers.len());
        for (idx, b) in buffers {
            cloned.push((*idx, (*b).clone()));
        }
        self.ops.push(BatchOp::Compute {
            pipe: Arc::clone(pipe),
            bindings: cloned,
            push: bytemuck::cast_slice(params).to_vec(),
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

    /// 提交整批并可选地记录读回拷贝。
    ///
    /// # Errors
    /// 命令编码或设备校验失败时返回错误。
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
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| EngineError::new(format!("读回等待失败: {e}")))?;
        rx.recv()
            .map_err(|_| EngineError::new("读回回调通道关闭"))?
            .map_err(|e| EngineError::new(format!("读回映射失败: {e}")))?;
        let view = staging.slice(0..size).get_mapped_range();
        let out = view.to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }

    fn run(
        self,
        extra_copy: Option<(&wgpu::Buffer, u64, &wgpu::Buffer, u64, u64)>,
    ) -> Result<(), EngineError> {
        self.ctx
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("niq-batch"),
            });
        let mut all_bgs: Vec<wgpu::BindGroup> = Vec::new();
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
                            bindings,
                            push,
                            wg,
                        } = &self.ops[idx]
                        else {
                            break;
                        };
                        let mut full_bufs: Vec<wgpu::Buffer> = Vec::with_capacity(7);
                        for slot in 0..7u32 {
                            let found = bindings.iter().find(|(b_idx, _)| *b_idx == slot);
                            match found {
                                Some((_, b)) => full_bufs.push((*b).clone()),
                                None => full_bufs.push(self.ctx.dummy_buf.clone()),
                            }
                        }
                        let entries: Vec<wgpu::BindGroupEntry<'_>> = full_bufs
                            .iter()
                            .enumerate()
                            .map(|(slot, b)| wgpu::BindGroupEntry {
                                binding: u32::try_from(slot).unwrap_or(0),
                                resource: b.as_entire_binding(),
                            })
                            .collect();
                        let bg = self
                            .ctx
                            .device
                            .create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: &self.ctx.bgl,
                                entries: &entries,
                            });
                        pass.set_pipeline(pipe);
                        pass.set_bind_group(0, &bg, &[]);
                        if !push.is_empty() {
                            pass.set_push_constants(0, push);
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
        if let Some((src, src_off, dst, dst_off, size)) = extra_copy {
            encoder.copy_buffer_to_buffer(src, src_off, dst, dst_off, size);
        }
        self.ctx.queue.submit(Some(encoder.finish()));
        self.ctx
            .device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| EngineError::new(format!("批次等待失败: {e}")))?;
        drop(all_bgs);
        if let Some(err) = crate::sync::block_on(self.ctx.device.pop_error_scope()) {
            return Err(EngineError::new(format!("批次校验失败: {err}")));
        }
        Ok(())
    }
}
