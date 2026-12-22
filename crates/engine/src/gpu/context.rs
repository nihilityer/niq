//! wgpu 上下文、缓冲与管线封装。

use crate::error::EngineError;
use crate::sync::block_on;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Instant;
use wgpu::util::DeviceExt;

/// GPU 上下文。
pub struct GpuContext {
    /// 实例
    pub instance: wgpu::Instance,
    /// 适配器
    pub adapter: wgpu::Adapter,
    /// 设备
    pub device: wgpu::Device,
    /// 队列
    pub queue: wgpu::Queue,
    /// 设备信息
    pub adapter_info: wgpu::AdapterInfo,
    /// 限制
    pub limits: wgpu::Limits,
    pipeline_cache: std::sync::Mutex<HashMap<String, Arc<wgpu::ComputePipeline>>>,
    bg_cache:
        std::sync::Mutex<HashMap<(wgpu::ComputePipeline, [wgpu::Buffer; 7]), wgpu::BindGroup>>,
    /// 共享绑定布局
    pub bgl: Arc<wgpu::BindGroupLayout>,
    /// 共享管线布局
    pub pl: Arc<wgpu::PipelineLayout>,
    /// 占位缓冲
    pub dummy_buf: wgpu::Buffer,
}

impl std::fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuContext")
            .field("adapter_info", &self.adapter_info)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl GpuContext {
    /// 初始化 Vulkan 后端并选取 Arc 显卡。
    ///
    /// # Errors
    /// 无可用 Vulkan 设备或设备请求失败时返回错误。
    pub fn init() -> Result<Self, EngineError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        }))
        .map_err(|e| EngineError::new(format!("未找到 Vulkan 显卡: {e}")))?;
        let adapter_info = adapter.get_info();
        let supported_features = adapter.features();
        let supported_limits = adapter.limits();

        let mut required_features = wgpu::Features::empty();
        for f in [
            wgpu::Features::SHADER_F16,
            wgpu::Features::TIMESTAMP_QUERY,
            wgpu::Features::PUSH_CONSTANTS,
        ] {
            if supported_features.contains(f) {
                required_features |= f;
            }
        }

        let mut required_limits = supported_limits;
        required_limits.max_compute_workgroup_storage_size = required_limits
            .max_compute_workgroup_storage_size
            .min(32768);

        let descriptor = wgpu::DeviceDescriptor {
            label: Some("niq-device"),
            required_features,
            required_limits: required_limits.clone(),
            experimental_features: Default::default(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: Default::default(),
        };
        let (device, queue) = block_on(adapter.request_device(&descriptor))
            .map_err(|e| EngineError::new(format!("创建 GPU 设备失败: {e}")))?;
        device.on_uncaptured_error(Arc::new(|err: wgpu::Error| {
            tracing::error!(error = %err, "wgpu 未捕获错误");
        }));

        let mut bgl_entries = Vec::with_capacity(7);
        for binding in 0..7u32 {
            bgl_entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("niq-shared-bgl"),
            entries: &bgl_entries,
        });
        let pc_ranges = [wgpu::PushConstantRange {
            stages: wgpu::ShaderStages::COMPUTE,
            range: 0..64,
        }];
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("niq-shared-pl"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &pc_ranges,
        });
        let dummy_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("niq-dummy"),
            size: 65536,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            adapter_info,
            limits: required_limits,
            pipeline_cache: std::sync::Mutex::new(HashMap::new()),
            bg_cache: std::sync::Mutex::new(HashMap::new()),
            bgl: Arc::new(bgl),
            pl: Arc::new(pl),
            dummy_buf,
        })
    }

    /// 带初始数据创建只读/可写存储缓冲。
    #[must_use]
    pub fn storage_from_bytes(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        let padded_len = bytes.len().div_ceil(16) * 16;
        if padded_len == bytes.len() {
            return self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_DST
                        | wgpu::BufferUsages::COPY_SRC,
                });
        }
        let mut v = Vec::with_capacity(padded_len);
        v.extend_from_slice(bytes);
        v.resize(padded_len, 0u8);
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: &v,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
            })
    }

    /// 创建指定用途缓冲。
    #[must_use]
    pub fn buffer(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    /// 写入缓冲数据。
    pub fn write_bytes(&self, buffer: &wgpu::Buffer, offset: u64, bytes: &[u8]) {
        if !bytes.is_empty() {
            self.queue.write_buffer(buffer, offset, bytes);
        }
    }

    /// 写浮点切片。
    pub fn write_f32(&self, buffer: &wgpu::Buffer, offset: u64, data: &[f32]) {
        self.write_bytes(buffer, offset, bytemuck::cast_slice(data));
    }

    /// 从缓冲读回字节。
    ///
    /// # Errors
    /// GPU 执行或映射失败时返回错误。
    pub fn read_bytes(
        &self,
        buffer: &wgpu::Buffer,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, EngineError> {
        if size == 0 {
            return Ok(Vec::new());
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("niq-readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("niq-readback"),
            });
        encoder.copy_buffer_to_buffer(buffer, offset, &staging, 0, size);
        self.queue.submit(Some(encoder.finish()));

        let (tx, rx) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| match tx.send(res) {
                Ok(()) | Err(_) => {}
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| EngineError::new(format!("设备等待失败: {e}")))?;
        rx.recv()
            .map_err(|_| EngineError::new("映射回调通道关闭"))?
            .map_err(|e| EngineError::new(format!("缓冲映射失败: {e}")))?;
        let view = staging.slice(..).get_mapped_range();
        let out = view.to_vec();
        drop(view);
        staging.unmap();
        Ok(out)
    }

    /// 读回浮点向量。
    ///
    /// # Errors
    /// 读回失败或长度不齐时返回错误。
    pub fn read_f32(
        &self,
        buffer: &wgpu::Buffer,
        offset: u64,
        count: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let size = count
            .checked_mul(4)
            .ok_or_else(|| EngineError::new("读取字节数溢出"))?;
        let size = u64::try_from(size).map_err(|_| EngineError::new("大小转换失败"))?;
        let bytes = self.read_bytes(buffer, offset, size)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// 编译并缓存计算管线。
    ///
    /// # Errors
    /// WGSL 编译失败或管线验证失败时返回错误。
    pub fn pipeline(
        &self,
        key: &str,
        wgsl: &str,
        entry: &str,
    ) -> Result<Arc<wgpu::ComputePipeline>, EngineError> {
        {
            let guard = self
                .pipeline_cache
                .lock()
                .map_err(|_| EngineError::new("管线缓存锁中毒"))?;
            if let Some(p) = guard.get(key) {
                return Ok(Arc::clone(p));
            }
        }
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(key),
                source: wgpu::ShaderSource::Wgsl(wgsl.into()),
            });
        let info = block_on(module.get_compilation_info());
        let errors: Vec<String> = info
            .messages
            .iter()
            .filter(|m| m.message_type == wgpu::CompilationMessageType::Error)
            .map(|m| format!("{} ({:?})", m.message, m.location))
            .collect();
        if !errors.is_empty() {
            return Err(EngineError::new(format!(
                "着色器 {key} 编译失败:\n{}",
                errors.join("\n")
            )));
        }
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipe = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(key),
                layout: Some(&self.pl),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
        if let Some(err) = block_on(self.device.pop_error_scope()) {
            return Err(EngineError::new(format!("管线 {key} 创建失败: {err}")));
        }
        let arc = Arc::new(pipe);
        let mut guard = self
            .pipeline_cache
            .lock()
            .map_err(|_| EngineError::new("管线缓存锁中毒"))?;
        guard.insert(key.to_owned(), Arc::clone(&arc));
        Ok(arc)
    }

    /// 单次计算分派（绑定组 0 顺序绑定给定缓冲）。
    ///
    /// # Errors
    /// GPU 执行或校验失败时返回错误。
    pub fn dispatch(
        &self,
        pipe: &wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
        push_bytes: Option<&[u8]>,
        workgroups: (u32, u32, u32),
    ) -> Result<(), EngineError> {
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = Vec::with_capacity(buffers.len());
        for (i, b) in buffers.iter().enumerate() {
            let binding = u32::try_from(i).map_err(|_| EngineError::new("绑定序号溢出"))?;
            entries.push(wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            });
        }
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &entries,
        });
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("niq-dispatch"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            if let Some(bytes) = push_bytes {
                pass.set_push_constants(0, bytes);
            }
            pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| EngineError::new(format!("设备轮询失败: {e}")))?;
        if let Some(err) = block_on(self.device.pop_error_scope()) {
            return Err(EngineError::new(format!("GPU 分派校验失败: {err}")));
        }
        Ok(())
    }

    /// 测试主机到显存缓冲拷贝带宽。
    ///
    /// # Errors
    /// GPU 提交失败时返回错误。
    pub fn bench_h2d(&self, mb: usize) -> Result<f64, EngineError> {
        let size = u64::try_from(mb).map_err(|_| EngineError::new("块大小转换失败"))? * 1024 * 1024;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("niq-bench-staging"),
            size,
            usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        let dst = self.buffer("niq-bench-dst", size, wgpu::BufferUsages::COPY_DST);
        {
            let mut view = staging.slice(..).get_mapped_range_mut();
            view.fill(0x5a);
        }
        staging.unmap();
        let t0 = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("niq-bench-h2d"),
            });
        for _ in 0..8 {
            encoder.copy_buffer_to_buffer(&staging, 0, &dst, 0, size);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| EngineError::new(format!("带宽测试失败: {e}")))?;
        Ok((8 * size) as f64 / t0.elapsed().as_secs_f64() / 1e9)
    }
}

impl GpuContext {
    /// 用零值清空一组缓冲。
    ///
    /// # Errors
    /// 设备提交失败时返回错误。
    pub fn clear_buffers(&self, buffers: &[&wgpu::Buffer]) -> Result<(), EngineError> {
        if buffers.is_empty() {
            return Ok(());
        }
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("niq-clear"),
            });
        for b in buffers {
            encoder.clear_buffer(b, 0, None);
        }
        self.queue.submit(Some(encoder.finish()));
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| EngineError::new(format!("清零失败: {e}")))?;
        Ok(())
    }
}

impl GpuContext {
    /// 查询或创建共享布局绑定组（带句柄缓存）。
    ///
    /// # Errors
    /// 缓冲数量非法或锁中毒时返回错误。
    pub fn cached_bind_group(
        &self,
        pipe: &wgpu::ComputePipeline,
        full_bufs: &[wgpu::Buffer; 7],
    ) -> Result<wgpu::BindGroup, EngineError> {
        let key = (pipe.clone(), full_bufs.clone());
        if let Ok(guard) = self.bg_cache.lock()
            && let Some(bg) = guard.get(&key)
        {
            return Ok(bg.clone());
        }

        let mut entries = Vec::with_capacity(7);
        for (slot, b) in full_bufs.iter().enumerate() {
            let binding = u32::try_from(slot).map_err(|_| EngineError::new("绑定序号溢出"))?;
            entries.push(wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            });
        }
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("niq-cached-bg"),
            layout: &self.bgl,
            entries: &entries,
        });
        if let Ok(mut guard) = self.bg_cache.lock() {
            if guard.len() > 16384 {
                guard.clear();
            }
            guard.insert(key, bg.clone());
        }
        Ok(bg)
    }

    /// 写入 u32 数组。
    pub fn write_u32s(&self, buffer: &wgpu::Buffer, data: &[u32]) {
        if !data.is_empty() {
            self.queue
                .write_buffer(buffer, 0, bytemuck::cast_slice(data));
        }
    }
}
