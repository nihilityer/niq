//! `Level Zero` 设备与主机事件 RAII 封装。

#![allow(unsafe_code, reason = "Level Zero 事件 C API 调用")]

use super::error::ZeError;
use super::ffi::{
    EventDesc, EventPoolDesc, Handle, ZE_STYPE_EVENT_DESC, ZE_STYPE_EVENT_POOL_DESC, check,
};
use super::list::ZeList;
use super::runtime::{ZeContext, ZeInner};
use std::rc::Rc;

const EVENT_SCOPE_DEVICE_HOST: u32 = 6;
const EVENT_POOL_FLAG_HOST_VISIBLE: u32 = 1;

/// 主机可见事件池。
#[derive(Debug)]
pub struct ZeEventPool {
    inner: Rc<ZeInner>,
    handle: Handle,
}

impl ZeEventPool {
    /// 创建主机可见事件池。
    ///
    /// # Errors
    /// 事件池创建失败时返回错误。
    pub fn new_host_visible(ctx: &ZeContext, count: u32) -> Result<Self, ZeError> {
        let inner = ctx.inner_rc();
        let desc = EventPoolDesc {
            stype: ZE_STYPE_EVENT_POOL_DESC,
            pnext: std::ptr::null(),
            flags: EVENT_POOL_FLAG_HOST_VISIBLE,
            count,
        };
        let mut handle: Handle = std::ptr::null_mut();
        unsafe {
            check(
                (inner.api.event_pool_create)(
                    inner.ctx,
                    &desc,
                    0,
                    std::ptr::null_mut(),
                    &mut handle,
                ),
                "zeEventPoolCreate",
            )?;
        }
        Ok(Self { inner, handle })
    }

    /// 在池内指定索引创建事件。
    ///
    /// # Errors
    /// 事件创建失败或索引超池容量时返回错误。
    pub fn create_event(&self, index: u32) -> Result<ZeEvent, ZeError> {
        let desc = EventDesc {
            stype: ZE_STYPE_EVENT_DESC,
            pnext: std::ptr::null(),
            index,
            signal: EVENT_SCOPE_DEVICE_HOST,
            wait: EVENT_SCOPE_DEVICE_HOST,
        };
        let mut handle: Handle = std::ptr::null_mut();
        unsafe {
            check(
                (self.inner.api.event_create)(self.handle, &desc, &mut handle),
                "zeEventCreate",
            )?;
        }
        Ok(ZeEvent {
            inner: Rc::clone(&self.inner),
            handle,
        })
    }
}

impl Drop for ZeEventPool {
    fn drop(&mut self) {
        if self.inner.drain_all_queues() {
            unsafe {
                let _ = (self.inner.api.event_pool_destroy)(self.handle);
            }
        }
    }
}

/// `Level Zero` 同步事件。
#[derive(Debug)]
pub struct ZeEvent {
    inner: Rc<ZeInner>,
    handle: Handle,
}

impl ZeEvent {
    /// 在命令列表中追加设备信号。
    ///
    /// # Errors
    /// 队列排空、列表重置或追加失败时返回错误。
    pub fn signal(&self, list: &ZeList) -> Result<(), ZeError> {
        list.ensure_recording()?;
        unsafe {
            check(
                (self.inner.api.append_signal_event)(list.raw_handle_ptr(), self.handle),
                "zeCommandListAppendSignalEvent",
            )
        }
    }

    /// 在命令列表中追加等待该事件。
    ///
    /// # Errors
    /// 队列排空、列表重置或追加失败时返回错误。
    pub fn wait(&self, list: &ZeList) -> Result<(), ZeError> {
        list.ensure_recording()?;
        let mut h = self.handle;
        unsafe {
            check(
                (self.inner.api.append_wait_events)(list.raw_handle_ptr(), 1, &mut h),
                "zeCommandListAppendWaitOnEvents",
            )
        }
    }

    /// 主机端直接触发信号。
    ///
    /// # Errors
    /// 信号设置失败时返回错误。
    pub fn signal_host(&self) -> Result<(), ZeError> {
        unsafe {
            check(
                (self.inner.api.event_host_signal)(self.handle),
                "zeEventHostSignal",
            )
        }
    }

    /// 自旋等待事件完成。
    ///
    /// # Errors
    /// 等待超过 60 秒时返回超时错误。
    pub fn spin_sync(&self) -> Result<(), ZeError> {
        let start = std::time::Instant::now();
        let mut spins = 0u32;
        loop {
            let r = unsafe { (self.inner.api.event_query_status)(self.handle) };
            if r == 0 {
                return Ok(());
            }
            if start.elapsed().as_secs() >= 60 {
                return Err(ZeError::new("等待 GPU 事件超时"));
            }
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(4096) && start.elapsed().as_millis() > 2 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }

    /// 主机端重置事件状态。
    ///
    /// # Errors
    /// 队列未排空或重置失败时返回错误。
    pub fn reset_host(&self) -> Result<(), ZeError> {
        Self::reset_batch_host(&[self])
    }

    /// 队列同步一次后批量重置事件。
    ///
    /// # Errors
    /// 队列同步或事件重置失败时返回错误。
    pub fn reset_batch_host(events: &[&Self]) -> Result<(), ZeError> {
        let Some(first) = events.first() else {
            return Ok(());
        };
        first.inner.sync_all_queues()?;
        for ev in events {
            unsafe {
                check(
                    (ev.inner.api.event_host_reset)(ev.handle),
                    "zeEventHostReset",
                )?;
            }
        }
        Ok(())
    }
}

impl Drop for ZeEvent {
    fn drop(&mut self) {
        if self.inner.drain_all_queues() {
            unsafe {
                let _ = (self.inner.api.event_destroy)(self.handle);
            }
        }
    }
}
