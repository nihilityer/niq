//! `Level Zero` 上下文与命令队列 RAII 封装。

#![allow(unsafe_code, reason = "Level Zero 上下文、内存与队列 C API 调用")]

use super::buffers::{DevBuf, HostBuf};
use super::error::ZeError;
use super::ffi::{
    ContextDesc, DevAllocDesc, Handle, HostAllocDesc, QGroupProp, QueueDesc, ZE_INIT_FLAG_GPU_ONLY,
    ZE_STYPE_CTX_DESC, ZE_STYPE_DEV_ALLOC, ZE_STYPE_HOST_ALLOC, ZE_STYPE_QGROUP_PROP,
    ZE_STYPE_QUEUE_DESC, ZeApi, check,
};
use super::list::ZeList;
use std::rc::Rc;

const SYNC_TIMEOUT_NS: u64 = 120_000_000_000;

pub struct ZeInner {
    pub api: Rc<ZeApi>,
    pub ctx: Handle,
    pub dev: Handle,
    pub compute_ordinal: u32,
    pub copy_ordinal: u32,
    pub dev_bytes: std::cell::Cell<usize>,
}

impl std::fmt::Debug for ZeInner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeInner")
            .field("compute_ordinal", &self.compute_ordinal)
            .field("copy_ordinal", &self.copy_ordinal)
            .finish_non_exhaustive()
    }
}

impl Drop for ZeInner {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.ctx_destroy)(self.ctx);
        }
    }
}

/// `Level Zero` 设备上下文。
#[derive(Debug, Clone)]
pub struct ZeContext {
    inner: Rc<ZeInner>,
}

impl ZeContext {
    /// 初始化 `Level Zero` 并选择首个可用 GPU 设备。
    ///
    /// # Errors
    /// 驱动加载、初始化或设备枚举失败时返回错误。
    pub fn init() -> Result<Self, ZeError> {
        let api = ZeApi::load()?;
        unsafe {
            check((api.init)(ZE_INIT_FLAG_GPU_ONLY), "zeInit")?;
            let mut ndrv = 0u32;
            check(
                (api.driver_get)(&mut ndrv, std::ptr::null_mut()),
                "zeDriverGet count",
            )?;
            if ndrv == 0 {
                return Err(ZeError::new("未找到 Level Zero 驱动"));
            }
            let mut drivers = vec![
                std::ptr::null_mut();
                usize::try_from(ndrv).map_err(|_| ZeError::new("驱动数溢出"))?
            ];
            check(
                (api.driver_get)(&mut ndrv, drivers.as_mut_ptr()),
                "zeDriverGet",
            )?;
            for drv in drivers {
                let mut ndev = 0u32;
                if (api.device_get)(drv, &mut ndev, std::ptr::null_mut()) != 0 || ndev == 0 {
                    continue;
                }
                let mut devs = vec![
                    std::ptr::null_mut();
                    usize::try_from(ndev).map_err(|_| ZeError::new("设备数溢出"))?
                ];
                check(
                    (api.device_get)(drv, &mut ndev, devs.as_mut_ptr()),
                    "zeDeviceGet",
                )?;
                let dev = devs[0];
                let mut nq = 0u32;
                check(
                    (api.qgroup_prop)(dev, &mut nq, std::ptr::null_mut()),
                    "qgroup count",
                )?;
                let mut qprops = vec![
                    QGroupProp {
                        stype: ZE_STYPE_QGROUP_PROP,
                        pnext: std::ptr::null(),
                        flags: 0,
                        max_fill: 0,
                        num_queues: 0,
                    };
                    usize::try_from(nq).map_err(|_| ZeError::new("队列组溢出"))?
                ];
                check(
                    (api.qgroup_prop)(dev, &mut nq, qprops.as_mut_ptr()),
                    "qgroup props",
                )?;
                let mut compute_ordinal = 0u32;
                let mut copy_ordinal = 0u32;
                for (i, qp) in qprops.iter().enumerate() {
                    let idx = u32::try_from(i).map_err(|_| ZeError::new("队列组索引溢出"))?;
                    if qp.flags & 1 != 0 && qp.num_queues > 0 {
                        compute_ordinal = idx;
                        break;
                    }
                }
                for (i, qp) in qprops.iter().enumerate() {
                    let idx = u32::try_from(i).map_err(|_| ZeError::new("队列组索引溢出"))?;
                    if idx != compute_ordinal && qp.flags & 2 != 0 && qp.num_queues > 0 {
                        copy_ordinal = idx;
                        break;
                    }
                }
                let cd = ContextDesc {
                    stype: ZE_STYPE_CTX_DESC,
                    pnext: std::ptr::null(),
                    flags: 0,
                };
                let mut ctx: Handle = std::ptr::null_mut();
                check((api.ctx_create)(drv, &cd, &mut ctx), "zeContextCreate")?;
                return Ok(Self {
                    inner: Rc::new(ZeInner {
                        api,
                        ctx,
                        dev,
                        compute_ordinal,
                        copy_ordinal,
                        dev_bytes: std::cell::Cell::new(0),
                    }),
                });
            }
        }
        Err(ZeError::new("未找到可用 Level Zero GPU 设备"))
    }

    pub(crate) fn inner_rc(&self) -> Rc<ZeInner> {
        Rc::clone(&self.inner)
    }

    /// 计算队列组序号。
    #[must_use]
    pub fn compute_ordinal(&self) -> u32 {
        self.inner.compute_ordinal
    }

    /// 拷贝队列组序号。
    #[must_use]
    pub fn copy_ordinal(&self) -> u32 {
        self.inner.copy_ordinal
    }

    /// 创建常规命令队列。
    ///
    /// # Errors
    /// 队列创建失败时返回错误。
    pub fn create_queue(&self, ordinal: u32) -> Result<Rc<ZeQueue>, ZeError> {
        Ok(Rc::new(ZeQueue::new(self, ordinal)?))
    }

    /// 当前活跃设备缓冲分配总字节数。
    #[must_use]
    pub fn allocated_device_bytes(&self) -> usize {
        self.inner.dev_bytes.get()
    }

    /// 创建常规有序命令列表。
    ///
    /// # Errors
    /// 创建失败时返回错误。
    pub fn create_list(&self, queue: &Rc<ZeQueue>) -> Result<ZeList, ZeError> {
        ZeList::new(self, queue)
    }

    /// 分配设备显存缓冲。
    ///
    /// # Errors
    /// 显存分配失败或大小非法时返回错误。
    pub fn alloc_device(&self, size: usize) -> Result<DevBuf, ZeError> {
        if size == 0 {
            return Err(ZeError::new("设备分配大小不能为 0"));
        }
        let ad = DevAllocDesc {
            stype: ZE_STYPE_DEV_ALLOC,
            pnext: std::ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        let mut p: Handle = std::ptr::null_mut();
        unsafe {
            check(
                (self.inner.api.mem_alloc_dev)(
                    self.inner.ctx,
                    &ad,
                    size,
                    256,
                    self.inner.dev,
                    &mut p,
                ),
                "zeMemAllocDevice",
            )?;
        }
        self.inner.dev_bytes.set(self.inner.dev_bytes.get() + size);
        Ok(DevBuf::new(&self.inner, p, size))
    }

    /// 分配主机固定内存（CPU 与 GPU 均可直接访问）。
    ///
    /// # Errors
    /// 固定内存分配失败或大小非法时返回错误。
    pub fn alloc_host(&self, size: usize) -> Result<HostBuf, ZeError> {
        if size == 0 {
            return Err(ZeError::new("主机分配大小不能为 0"));
        }
        let hd = HostAllocDesc {
            stype: ZE_STYPE_HOST_ALLOC,
            pnext: std::ptr::null(),
            flags: 0,
        };
        let mut p: Handle = std::ptr::null_mut();
        unsafe {
            check(
                (self.inner.api.mem_alloc_host)(self.inner.ctx, &hd, size, 256, &mut p),
                "zeMemAllocHost",
            )?;
        }
        Ok(HostBuf::new(&self.inner, p, size))
    }
}

/// `Level Zero` 命令队列。
#[derive(Debug)]
pub struct ZeQueue {
    inner: Rc<ZeInner>,
    handle: Handle,
    ordinal: u32,
}

impl ZeQueue {
    fn new(ctx: &ZeContext, ordinal: u32) -> Result<Self, ZeError> {
        let qd = QueueDesc {
            stype: ZE_STYPE_QUEUE_DESC,
            pnext: std::ptr::null(),
            ordinal,
            index: 0,
            flags: 0,
            mode: 0,
            priority: 0,
        };
        let mut handle: Handle = std::ptr::null_mut();
        unsafe {
            check(
                (ctx.inner.api.queue_create)(ctx.inner.ctx, ctx.inner.dev, &qd, &mut handle),
                "zeCommandQueueCreate",
            )?;
        }
        Ok(Self {
            inner: Rc::clone(&ctx.inner),
            handle,
            ordinal,
        })
    }

    pub(crate) const fn handle(&self) -> Handle {
        self.handle
    }

    pub(crate) const fn ordinal(&self) -> u32 {
        self.ordinal
    }

    /// 单批执行多个已关闭命令列表句柄。
    ///
    /// # Errors
    /// 句柄数溢出或提交失败时返回错误。
    pub fn execute_handles(&self, handles: &[usize]) -> Result<(), ZeError> {
        if handles.is_empty() {
            return Ok(());
        }
        let mut hs: Vec<Handle> = handles
            .iter()
            .map(|h| std::ptr::with_exposed_provenance_mut::<std::ffi::c_void>(*h))
            .collect();
        unsafe {
            check(
                (self.inner.api.queue_exec)(
                    self.handle,
                    u32::try_from(hs.len()).map_err(|_| ZeError::new("列表数溢出"))?,
                    hs.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "zeCommandQueueExecuteCommandLists",
            )
        }
    }

    /// 等待队列空闲。
    ///
    /// # Errors
    /// 同步超时或驱动错误时返回错误。
    pub fn sync(&self) -> Result<(), ZeError> {
        unsafe {
            check(
                (self.inner.api.queue_sync)(self.handle, SYNC_TIMEOUT_NS),
                "队列同步超时",
            )
        }
    }
}

impl Drop for ZeQueue {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.inner.api.queue_sync)(self.handle, SYNC_TIMEOUT_NS);
            let _ = (self.inner.api.queue_destroy)(self.handle);
        }
    }
}
