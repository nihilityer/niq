//! `Level Zero` 命令列表与内核参数封装。

#![allow(unsafe_code, reason = "命令列表与内核参数 L0 C API 调用")]

use super::buffers::ZeKernel;
use super::error::ZeError;
use super::ffi::{
    GroupCount, Handle, ListDesc, ZE_COMMAND_LIST_FLAG_IN_ORDER, ZE_RESULT_SUCCESS,
    ZE_STYPE_LIST_DESC, check,
};
use super::runtime::{ZeContext, ZeInner, ZeQueue};
use std::rc::Rc;

/// 内核参数值（8 字节指针、32 位整型或浮点标量）。
#[derive(Debug, Clone, Copy)]
pub enum KArg {
    /// 指针地址
    Ptr(usize),
    /// 32 位有符号整数
    I32(i32),
    /// 32 位浮点数
    F32(f32),
}

impl KArg {
    /// 参数值字节宽度。
    #[must_use]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Ptr(_) => 8,
            Self::I32(_) | Self::F32(_) => 4,
        }
    }
}

/// `Level Zero` 常规有序命令列表。
#[derive(Debug)]
pub struct ZeList {
    inner: Rc<ZeInner>,
    handle: Handle,
    queue_ref: Rc<ZeQueue>,
    closed: std::cell::Cell<bool>,
    barrier_dirty: std::cell::Cell<bool>,
}

impl ZeList {
    pub(crate) fn new(ctx: &ZeContext, queue: &Rc<ZeQueue>) -> Result<Self, ZeError> {
        let ld = ListDesc {
            stype: ZE_STYPE_LIST_DESC,
            pnext: std::ptr::null(),
            ordinal: queue.ordinal(),
            flags: ZE_COMMAND_LIST_FLAG_IN_ORDER,
        };
        let mut handle: Handle = std::ptr::null_mut();
        unsafe {
            check(
                (ctx.inner_rc().api.list_create)(
                    ctx.inner_rc().ctx,
                    ctx.inner_rc().dev,
                    &ld,
                    &mut handle,
                ),
                "zeCommandListCreate",
            )?;
        }
        Ok(Self {
            inner: Rc::clone(&ctx.inner_rc()),
            handle,
            queue_ref: Rc::clone(queue),
            closed: std::cell::Cell::new(false),
            barrier_dirty: std::cell::Cell::new(false),
        })
    }

    /// 原始命令列表句柄值（用于批量提交）。
    #[must_use]
    pub fn raw_handle(&self) -> usize {
        self.handle.addr()
    }

    pub(crate) const fn raw_handle_ptr(&self) -> Handle {
        self.handle
    }

    /// 提交执行并同步等待完成，完成后重置列表。
    ///
    /// # Errors
    /// 提交失败、队列无法排空或重置失败时返回错误。
    pub fn exec_sync(&self) -> Result<(), ZeError> {
        self.queue_ref.ensure_idle()?;
        if self.closed.get() {
            self.reset()?;
        }
        self.close()?;
        let mut lh = self.handle;
        self.queue_ref.mark_in_flight();
        let r = unsafe {
            (self.inner.api.queue_exec)(self.queue_ref.handle(), 1, &mut lh, std::ptr::null_mut())
        };
        if r != ZE_RESULT_SUCCESS {
            let err = ZeError::new(format!("常规列表提交 失败: 0x{r:08x}"));
            return match self.queue_ref.ensure_idle().and_then(|()| self.reset()) {
                Ok(()) => Err(err),
                Err(e) => Err(ZeError::new(format!("{err}；恢复失败: {e}"))),
            };
        }
        if let Err(e) = self.queue_ref.sync()
            && let Err(e2) = self.queue_ref.ensure_idle()
        {
            return Err(ZeError::new(format!("{e}；后续排空失败: {e2}")));
        }
        self.reset()
    }

    pub(crate) fn ensure_recording(&self) -> Result<(), ZeError> {
        if self.closed.get() {
            return Err(ZeError::new("命令列表未处于录制状态"));
        }
        Ok(())
    }

    /// 关闭命令列表（常规列表执行前调用）。
    ///
    /// # Errors
    /// 关闭失败时返回错误。
    pub fn close(&self) -> Result<(), ZeError> {
        if !self.closed.get() {
            unsafe {
                check(
                    (self.inner.api.list_close)(self.handle),
                    "zeCommandListClose",
                )?;
            }
            self.closed.set(true);
        }
        Ok(())
    }

    /// 重置常规命令列表以便重新录制。
    ///
    /// # Errors
    /// 队列未排空或重置失败时返回错误。
    pub fn reset(&self) -> Result<(), ZeError> {
        self.queue_ref.ensure_idle()?;
        unsafe {
            check(
                (self.inner.api.list_reset)(self.handle),
                "zeCommandListReset",
            )?;
        }
        self.closed.set(false);
        self.barrier_dirty.set(false);
        Ok(())
    }

    /// 插入全局内存屏障。
    ///
    /// # Errors
    /// 列表已关闭或插入失败时返回错误。
    pub fn barrier(&self) -> Result<(), ZeError> {
        self.ensure_recording()?;
        if !self.barrier_dirty.get() {
            return Ok(());
        }
        unsafe {
            check(
                (self.inner.api.append_mrb)(
                    self.handle,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                ),
                "zeCommandListAppendMemoryRangesBarrier",
            )?;
        }
        self.barrier_dirty.set(false);
        Ok(())
    }

    /// 追加内存拷贝。
    ///
    /// # Errors
    /// 列表已关闭、地址或大小非法、追加失败时返回错误。
    pub fn copy(&self, dst: usize, src: usize, bytes: usize) -> Result<(), ZeError> {
        self.ensure_recording()?;
        if bytes == 0 {
            return Ok(());
        }
        self.barrier_dirty.set(true);
        let dst_h = std::ptr::with_exposed_provenance_mut::<std::ffi::c_void>(dst);
        let src_h = std::ptr::with_exposed_provenance_mut::<std::ffi::c_void>(src);
        unsafe {
            check(
                (self.inner.api.append_copy)(
                    self.handle,
                    dst_h,
                    src_h,
                    bytes,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                ),
                "zeCommandListAppendMemoryCopy",
            )
        }
    }

    /// 以零填充设备内存。
    ///
    /// # Errors
    /// 列表已关闭或追加失败时返回错误。
    pub fn zero(&self, ptr: usize, bytes: usize) -> Result<(), ZeError> {
        self.ensure_recording()?;
        self.barrier_dirty.set(true);
        let dst_h = std::ptr::with_exposed_provenance_mut::<std::ffi::c_void>(ptr);
        let pattern: u8 = 0;
        unsafe {
            check(
                (self.inner.api.append_fill)(
                    self.handle,
                    dst_h,
                    std::ptr::from_ref(&pattern).cast(),
                    1,
                    bytes,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                ),
                "zeCommandListAppendMemoryFill",
            )
        }
    }

    /// 追加内核启动（按 `wg` 工作组大小、`gx` 工作组数量）。
    ///
    /// # Errors
    /// 列表已关闭、参数大小不匹配或驱动调用失败时返回错误。
    pub fn launch(
        &self,
        kernel: &ZeKernel,
        wg: u32,
        gx: u32,
        args: &[KArg],
    ) -> Result<(), ZeError> {
        self.ensure_recording()?;
        let kh = kernel.raw();
        unsafe {
            check(
                (self.inner.api.kernel_set_wg)(kh, wg, 1, 1),
                "zeKernelSetGroupSize",
            )?;
            for (i, a) in args.iter().enumerate() {
                let idx = u32::try_from(i).map_err(|_| ZeError::new("参数索引溢出"))?;
                let r = match a {
                    KArg::Ptr(v) => {
                        let val = *v;
                        (self.inner.api.kernel_set_arg)(kh, idx, 8, std::ptr::from_ref(&val).cast())
                    }
                    KArg::I32(v) => {
                        (self.inner.api.kernel_set_arg)(kh, idx, 4, std::ptr::from_ref(v).cast())
                    }
                    KArg::F32(v) => {
                        (self.inner.api.kernel_set_arg)(kh, idx, 4, std::ptr::from_ref(v).cast())
                    }
                };
                check(r, "zeKernelSetArgumentValue")?;
            }
            self.barrier_dirty.set(true);
            let gc = GroupCount { x: gx, y: 1, z: 1 };
            check(
                (self.inner.api.append_launch)(
                    self.handle,
                    kh,
                    &gc,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                ),
                "zeCommandListAppendLaunchKernel",
            )
        }
    }
}

impl Drop for ZeList {
    fn drop(&mut self) {
        if !self.inner.drain_all_queues() {
            return;
        }
        unsafe {
            if !self.closed.get() {
                let _ = (self.inner.api.list_close)(self.handle);
            }
            let _ = (self.inner.api.list_destroy)(self.handle);
        }
    }
}
