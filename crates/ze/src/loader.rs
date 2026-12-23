//! `Level Zero` loader 定位与本地运行时依赖预加载。

#![allow(unsafe_code, reason = "动态库句柄加载与进程环境变量设置")]

use libloading::Library;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::error::ZeError;

#[cfg(target_os = "linux")]
const RTLD_NOW_GLOBAL: i32 = 2 | 0x100;
#[cfg(target_os = "linux")]
const RTLD_LAZY_GLOBAL: i32 = 1 | 0x100;

#[cfg(target_os = "linux")]
const SELF_CONTAINED_PREFIXES: &[&str] = &[
    "libigdgmm.so",
    "libopencl-clang",
    "libigdfcl.so",
    "libigc-clang.so",
    "libiga64.so",
    "libigc.so",
];

fn runtime_subdirs(base: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for cand in [base.to_path_buf(), base.join("lib")] {
        #[cfg(target_os = "linux")]
        let marker = cand.join("libze_loader.so.1");
        #[cfg(windows)]
        let marker = cand.join("ze_loader.dll");
        if marker.is_file() {
            out.push(cand);
        }
    }
    out
}

fn candidate_dirs() -> Vec<(String, Option<PathBuf>)> {
    let mut out: Vec<(String, Option<PathBuf>)> = Vec::new();
    if let Ok(p) = std::env::var("NIQ_ZE_LOADER") {
        let pb = PathBuf::from(&p);
        let parent = pb.parent().map(Path::to_path_buf);
        out.push((p, parent));
    }
    if let Ok(d) = std::env::var("NIQ_RUNTIME_DIR") {
        for sub in runtime_subdirs(Path::new(&d)) {
            #[cfg(target_os = "linux")]
            let lp = sub.join("libze_loader.so.1");
            #[cfg(windows)]
            let lp = sub.join("ze_loader.dll");
            out.push((lp.display().to_string(), Some(sub)));
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        for sub in runtime_subdirs(&exe_dir.join("runtime")) {
            #[cfg(target_os = "linux")]
            let lp = sub.join("libze_loader.so.1");
            #[cfg(windows)]
            let lp = sub.join("ze_loader.dll");
            out.push((lp.display().to_string(), Some(sub)));
        }
    }
    #[cfg(target_os = "linux")]
    out.push(("libze_loader.so.1".to_owned(), None));
    #[cfg(windows)]
    out.push(("ze_loader.dll".to_owned(), None));
    out
}

pub fn open_loader() -> Result<(Rc<Library>, Vec<Rc<Library>>), ZeError> {
    let mut last_err = String::new();
    for (loc, dir) in candidate_dirs() {
        let deps = load_deps_for_dir(dir.as_deref());
        #[cfg(target_os = "linux")]
        let res = unsafe {
            use libloading::os::unix::Library as UnixLib;
            UnixLib::open(Some(&loc), RTLD_NOW_GLOBAL).map(Library::from)
        };
        #[cfg(windows)]
        let res = unsafe { Library::new(&loc) };
        match res {
            Ok(lib) => {
                on_loader_loaded(dir.as_deref());
                return Ok((Rc::new(lib), deps));
            }
            Err(e) => last_err = format!("{loc}: {e}"),
        }
    }
    Err(ZeError::new(format!(
        "无法加载 Level Zero loader: {last_err}"
    )))
}

#[cfg(target_os = "linux")]
fn load_deps_for_dir(dir: Option<&Path>) -> Vec<Rc<Library>> {
    let mut v = Vec::new();
    if let Some(d) = dir.filter(|d| d.is_dir()) {
        preload_linux_deps(d, &mut v);
    }
    v
}

#[cfg(windows)]
const fn load_deps_for_dir(_dir: Option<&Path>) -> Vec<Rc<Library>> {
    Vec::new()
}

#[cfg(target_os = "linux")]
fn on_loader_loaded(dir: Option<&Path>) {
    if let Some(d) = dir.filter(|d| d.is_dir()) {
        configure_alt_driver(d);
    }
}

#[cfg(windows)]
const fn on_loader_loaded(_dir: Option<&Path>) {}

#[cfg(target_os = "linux")]
fn preload_linux_deps(d: &Path, deps: &mut Vec<Rc<Library>>) {
    let entries = match std::fs::read_dir(d) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .collect::<Vec<_>>(),
        Err(_) => return,
    };
    for prefix in SELF_CONTAINED_PREFIXES {
        let mut matched: Vec<PathBuf> = entries
            .iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with(prefix) && !p.is_dir())
            })
            .cloned()
            .collect();
        matched.sort();
        for path in matched {
            if let Ok(h) = open_global_lazy(&path) {
                deps.push(Rc::new(h));
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn open_global_lazy(path: &Path) -> Result<Library, libloading::Error> {
    use libloading::os::unix::Library as UnixLib;
    unsafe { UnixLib::open(Some(path), RTLD_LAZY_GLOBAL).map(Library::from) }
}

#[cfg(target_os = "linux")]
fn configure_alt_driver(d: &Path) {
    let umd = d.join("libze_intel_gpu.so.1");
    if umd.is_file() && std::env::var_os("ZE_ENABLE_ALT_DRIVERS").is_none() {
        let full = std::fs::canonicalize(&umd).unwrap_or(umd);
        unsafe {
            std::env::set_var("ZE_ENABLE_ALT_DRIVERS", full);
        }
    }
}
