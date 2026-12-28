//! Level Zero C ABI 定义与动态符号表。

#![allow(unsafe_code, reason = "Level Zero C API 函数指针加载与调用")]

use crate::error::ZeError;
use libloading::Library;
use std::ffi::CString;
use std::rc::Rc;

pub type Handle = *mut std::ffi::c_void;
pub type Zr = i32;

pub const ZE_RESULT_SUCCESS: Zr = 0;
pub const ZE_RESULT_NOT_READY: Zr = 1;
pub const ZE_RESULT_ERROR_DEVICE_LOST: Zr = 0x70000001;
pub const ZE_RESULT_ERROR_DEVICE_REQUIRES_RESET: Zr = 0x70000006;

pub const ZE_INIT_FLAG_GPU_ONLY: u32 = 1;
pub const ZE_COMMAND_LIST_FLAG_IN_ORDER: u32 = 8;
pub const ZE_MODULE_FORMAT_NATIVE: i32 = 1;
pub const ZE_STYPE_CTX_DESC: i32 = 0x0d;
pub const ZE_STYPE_QUEUE_DESC: i32 = 0x0e;
pub const ZE_STYPE_LIST_DESC: i32 = 0x0f;
pub const ZE_STYPE_QGROUP_PROP: i32 = 0x06;
pub const ZE_STYPE_DEV_ALLOC: i32 = 0x15;
pub const ZE_STYPE_HOST_ALLOC: i32 = 0x16;
pub const ZE_STYPE_MODULE_DESC: i32 = 0x1b;
pub const ZE_STYPE_KERNEL_DESC: i32 = 0x1d;
pub const ZE_STYPE_EVENT_POOL_DESC: i32 = 0x10;
pub const ZE_STYPE_EVENT_DESC: i32 = 0x11;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EventPoolDesc {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub flags: u32,
    pub count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct EventDesc {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub index: u32,
    pub signal: u32,
    pub wait: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ContextDesc {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QueueDesc {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: u32,
    pub mode: i32,
    pub priority: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ListDesc {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub ordinal: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ModuleDesc {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub format: i32,
    pub input_size: usize,
    pub input: *const std::ffi::c_void,
    pub build_flags: *const std::ffi::c_char,
    pub constants: *const std::ffi::c_void,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct KernelDesc {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub flags: u32,
    pub name: *const std::ffi::c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DevAllocDesc {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub flags: u32,
    pub ordinal: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct HostAllocDesc {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct QGroupProp {
    pub stype: i32,
    pub pnext: *const std::ffi::c_void,
    pub flags: u32,
    pub max_fill: usize,
    pub num_queues: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GroupCount {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

type FnInit = unsafe extern "system" fn(u32) -> Zr;
type FnGet = unsafe extern "system" fn(*mut u32, *mut Handle) -> Zr;
type FnDevGet = unsafe extern "system" fn(Handle, *mut u32, *mut Handle) -> Zr;
type FnQGroupProp = unsafe extern "system" fn(Handle, *mut u32, *mut QGroupProp) -> Zr;
type FnCtxCreate = unsafe extern "system" fn(Handle, *const ContextDesc, *mut Handle) -> Zr;
type FnCtxDestroy = unsafe extern "system" fn(Handle) -> Zr;
type FnQCreate = unsafe extern "system" fn(Handle, Handle, *const QueueDesc, *mut Handle) -> Zr;
type FnQDestroy = unsafe extern "system" fn(Handle) -> Zr;
type FnQExec = unsafe extern "system" fn(Handle, u32, *const Handle, Handle) -> Zr;
type FnQSync = unsafe extern "system" fn(Handle, u64) -> Zr;
type FnListCreate = unsafe extern "system" fn(Handle, Handle, *const ListDesc, *mut Handle) -> Zr;
type FnListDestroy = unsafe extern "system" fn(Handle) -> Zr;
type FnListClose = unsafe extern "system" fn(Handle) -> Zr;
type FnListReset = unsafe extern "system" fn(Handle) -> Zr;
type FnAppendLaunch =
    unsafe extern "system" fn(Handle, Handle, *const GroupCount, Handle, u32, *mut Handle) -> Zr;
type FnAppendCopy =
    unsafe extern "system" fn(Handle, Handle, Handle, usize, Handle, u32, *mut Handle) -> Zr;
type FnAppendMrb = unsafe extern "system" fn(
    Handle,
    u32,
    *const usize,
    *const Handle,
    Handle,
    u32,
    *mut Handle,
) -> Zr;
type FnAppendFill = unsafe extern "system" fn(
    Handle,
    Handle,
    *const std::ffi::c_void,
    usize,
    usize,
    Handle,
    u32,
    *mut Handle,
) -> Zr;
type FnAllocDev =
    unsafe extern "system" fn(Handle, *const DevAllocDesc, usize, usize, Handle, *mut Handle) -> Zr;
type FnAllocHost =
    unsafe extern "system" fn(Handle, *const HostAllocDesc, usize, usize, *mut Handle) -> Zr;
type FnMemFree = unsafe extern "system" fn(Handle, Handle) -> Zr;
type FnModuleCreate =
    unsafe extern "system" fn(Handle, Handle, *const ModuleDesc, *mut Handle, *mut Handle) -> Zr;
type FnModuleDestroy = unsafe extern "system" fn(Handle) -> Zr;
type FnKernelCreate = unsafe extern "system" fn(Handle, *const KernelDesc, *mut Handle) -> Zr;
type FnKernelDestroy = unsafe extern "system" fn(Handle) -> Zr;
type FnKernelSetWg = unsafe extern "system" fn(Handle, u32, u32, u32) -> Zr;
type FnKernelSetArg = unsafe extern "system" fn(Handle, u32, usize, *const std::ffi::c_void) -> Zr;
type FnEventPoolCreate =
    unsafe extern "system" fn(Handle, *const EventPoolDesc, u32, *mut Handle, *mut Handle) -> Zr;
type FnEventPoolDestroy = unsafe extern "system" fn(Handle) -> Zr;
type FnEventCreate = unsafe extern "system" fn(Handle, *const EventDesc, *mut Handle) -> Zr;
type FnEventDestroy = unsafe extern "system" fn(Handle) -> Zr;
type FnEventHostReset = unsafe extern "system" fn(Handle) -> Zr;
type FnEventHostSignal = unsafe extern "system" fn(Handle) -> Zr;
type FnEventQueryStatus = unsafe extern "system" fn(Handle) -> Zr;
type FnAppendSignalEvent = unsafe extern "system" fn(Handle, Handle) -> Zr;
type FnAppendWaitEvents = unsafe extern "system" fn(Handle, u32, *mut Handle) -> Zr;

pub struct ZeApi {
    pub _lib: Rc<Library>,
    pub _deps: Vec<Rc<Library>>,
    pub init: FnInit,
    pub driver_get: FnGet,
    pub device_get: FnDevGet,
    pub qgroup_prop: FnQGroupProp,
    pub ctx_create: FnCtxCreate,
    pub ctx_destroy: FnCtxDestroy,
    pub queue_create: FnQCreate,
    pub queue_destroy: FnQDestroy,
    pub queue_exec: FnQExec,
    pub queue_sync: FnQSync,
    pub list_create: FnListCreate,
    pub list_destroy: FnListDestroy,
    pub list_close: FnListClose,
    pub list_reset: FnListReset,
    pub append_launch: FnAppendLaunch,
    pub append_copy: FnAppendCopy,
    pub append_mrb: FnAppendMrb,
    pub append_fill: FnAppendFill,
    pub mem_alloc_dev: FnAllocDev,
    pub mem_alloc_host: FnAllocHost,
    pub mem_free: FnMemFree,
    pub module_create: FnModuleCreate,
    pub module_destroy: FnModuleDestroy,
    pub kernel_create: FnKernelCreate,
    pub kernel_destroy: FnKernelDestroy,
    pub kernel_set_wg: FnKernelSetWg,
    pub kernel_set_arg: FnKernelSetArg,
    pub event_pool_create: FnEventPoolCreate,
    pub event_pool_destroy: FnEventPoolDestroy,
    pub event_create: FnEventCreate,
    pub event_destroy: FnEventDestroy,
    pub event_host_reset: FnEventHostReset,
    pub event_host_signal: FnEventHostSignal,
    pub event_query_status: FnEventQueryStatus,
    pub append_signal_event: FnAppendSignalEvent,
    pub append_wait_events: FnAppendWaitEvents,
}

impl std::fmt::Debug for ZeApi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeApi").finish_non_exhaustive()
    }
}

impl ZeApi {
    pub fn load() -> Result<Rc<Self>, ZeError> {
        let (lib, deps) = super::loader::open_loader()?;
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let s: libloading::Symbol<'_, $ty> = unsafe {
                    lib.get($name).map_err(|e| {
                        ZeError::new(format!("缺少符号 {}: {e}", stringify!($name)))
                    })?
                };
                *s
            }};
        }
        let api = Self {
            init: sym!(b"zeInit\0", FnInit),
            driver_get: sym!(b"zeDriverGet\0", FnGet),
            device_get: sym!(b"zeDeviceGet\0", FnDevGet),
            qgroup_prop: sym!(b"zeDeviceGetCommandQueueGroupProperties\0", FnQGroupProp),
            ctx_create: sym!(b"zeContextCreate\0", FnCtxCreate),
            ctx_destroy: sym!(b"zeContextDestroy\0", FnCtxDestroy),
            queue_create: sym!(b"zeCommandQueueCreate\0", FnQCreate),
            queue_destroy: sym!(b"zeCommandQueueDestroy\0", FnQDestroy),
            queue_exec: sym!(b"zeCommandQueueExecuteCommandLists\0", FnQExec),
            queue_sync: sym!(b"zeCommandQueueSynchronize\0", FnQSync),
            list_create: sym!(b"zeCommandListCreate\0", FnListCreate),
            list_destroy: sym!(b"zeCommandListDestroy\0", FnListDestroy),
            list_close: sym!(b"zeCommandListClose\0", FnListClose),
            list_reset: sym!(b"zeCommandListReset\0", FnListReset),
            append_launch: sym!(b"zeCommandListAppendLaunchKernel\0", FnAppendLaunch),
            append_copy: sym!(b"zeCommandListAppendMemoryCopy\0", FnAppendCopy),
            append_mrb: sym!(b"zeCommandListAppendMemoryRangesBarrier\0", FnAppendMrb),
            append_fill: sym!(b"zeCommandListAppendMemoryFill\0", FnAppendFill),
            mem_alloc_dev: sym!(b"zeMemAllocDevice\0", FnAllocDev),
            mem_alloc_host: sym!(b"zeMemAllocHost\0", FnAllocHost),
            mem_free: sym!(b"zeMemFree\0", FnMemFree),
            module_create: sym!(b"zeModuleCreate\0", FnModuleCreate),
            module_destroy: sym!(b"zeModuleDestroy\0", FnModuleDestroy),
            kernel_create: sym!(b"zeKernelCreate\0", FnKernelCreate),
            kernel_destroy: sym!(b"zeKernelDestroy\0", FnKernelDestroy),
            kernel_set_wg: sym!(b"zeKernelSetGroupSize\0", FnKernelSetWg),
            kernel_set_arg: sym!(b"zeKernelSetArgumentValue\0", FnKernelSetArg),
            event_pool_create: sym!(b"zeEventPoolCreate\0", FnEventPoolCreate),
            event_pool_destroy: sym!(b"zeEventPoolDestroy\0", FnEventPoolDestroy),
            event_create: sym!(b"zeEventCreate\0", FnEventCreate),
            event_destroy: sym!(b"zeEventDestroy\0", FnEventDestroy),
            event_host_reset: sym!(b"zeEventHostReset\0", FnEventHostReset),
            event_host_signal: sym!(b"zeEventHostSignal\0", FnEventHostSignal),
            event_query_status: sym!(b"zeEventQueryStatus\0", FnEventQueryStatus),
            append_signal_event: sym!(b"zeCommandListAppendSignalEvent\0", FnAppendSignalEvent),
            append_wait_events: sym!(b"zeCommandListAppendWaitOnEvents\0", FnAppendWaitEvents),
            _lib: lib,
            _deps: deps,
        };
        Ok(Rc::new(api))
    }
}

pub fn cstring(s: &str) -> Result<CString, ZeError> {
    CString::new(s).map_err(|_| ZeError::new("内核名包含 NUL 字符"))
}

pub fn check(r: Zr, what: &str) -> Result<(), ZeError> {
    if r == 0 {
        Ok(())
    } else {
        Err(ZeError::new(format!("{what} 失败: 0x{r:08x}")))
    }
}
