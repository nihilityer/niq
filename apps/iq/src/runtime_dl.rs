//! `niq runtime download`：免 root 下载并解包官方 `Level Zero` 用户态运行时。

use crate::error::AppError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const USER_AGENT: &str = "nihility-iq-runtime-setup";

#[derive(Debug, Clone)]
pub struct RuntimeDownloadArgs {
    /// 安装目录
    pub dir: Option<PathBuf>,
    /// HTTP/HTTPS 代理
    pub proxy: Option<String>,
    /// 指定 compute-runtime 版本
    pub compute_tag: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GhRelease {
    tag_name: String,
    body: Option<String>,
    assets: Vec<GhAsset>,
}

#[derive(Debug, Clone, Deserialize)]
struct GhAsset {
    name: String,
    browser_download_url: String,
    digest: Option<String>,
}

#[derive(Debug, Serialize)]
struct ManifestEntry {
    asset: String,
    url: String,
    sha256: String,
}

#[derive(Debug, Serialize)]
struct RuntimeManifest {
    packages: Vec<ManifestEntry>,
    libraries: Vec<String>,
}

fn run_checked(cmd: &mut Command, what: &str) -> Result<(), AppError> {
    let out = cmd
        .output()
        .map_err(|e| AppError::new(format!("启动 {what} 失败: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(AppError::new(format!("{what} 失败: {stderr}")));
    }
    Ok(())
}

fn curl_base(proxy: Option<&str>) -> Command {
    let mut c = Command::new("curl");
    c.args([
        "-sS",
        "-fL",
        "--retry",
        "3",
        "--connect-timeout",
        "25",
        "-H",
        "Connection: close",
        "-H",
        &format!("User-Agent: {USER_AGENT}"),
    ]);
    if let Some(p) = proxy {
        c.args(["-x", p]);
    }
    c
}

fn fetch_release(
    repo: &str,
    tag: Option<&str>,
    proxy: Option<&str>,
) -> Result<GhRelease, AppError> {
    let url = match tag {
        Some(t) => format!("https://api.github.com/repos/{repo}/releases/tags/{t}"),
        None => format!("https://api.github.com/repos/{repo}/releases/latest"),
    };
    let mut cmd = curl_base(proxy);
    cmd.arg(&url);
    let out = cmd
        .output()
        .map_err(|e| AppError::new(format!("无法执行 curl（请确认已安装 curl）: {e}")))?;
    if !out.status.success() {
        return Err(AppError::new(format!(
            "获取 GitHub 发行信息失败 {url}: {}",
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    serde_json::from_slice(&out.stdout)
        .map_err(|e| AppError::new(format!("解析 GitHub 发行 JSON 失败: {e}")))
}

fn extract_link_tag(body: &str, marker: &str) -> Result<String, AppError> {
    let (_, rest) = body
        .split_once(marker)
        .ok_or_else(|| AppError::new(format!("发行说明缺少 {marker} 版本信息")))?;
    let end = rest.find(']').unwrap_or(rest.len());
    Ok(rest[..end].trim().to_owned())
}

fn pick_asset(
    rel: &GhRelease,
    pred: impl Fn(&str) -> bool,
    what: &str,
) -> Result<GhAsset, AppError> {
    let mut matches: Vec<GhAsset> = rel
        .assets
        .iter()
        .filter(|a| pred(&a.name))
        .cloned()
        .collect();
    matches.sort_by(|a, b| a.name.cmp(&b.name));
    matches
        .into_iter()
        .next()
        .ok_or_else(|| AppError::new(format!("在 {} 中未找到 {what} 资产", rel.tag_name)))
}

fn sha256_hex(path: &Path) -> Result<String, AppError> {
    let data = fs::read(path)?;
    let digest = Sha256::digest(&data);
    let mut s = String::with_capacity(digest.len() * 2);
    for b in digest {
        write!(s, "{b:02x}").map_err(|_| AppError::new("哈希格式化失败"))?;
    }
    Ok(s)
}

fn download_asset(
    asset: &GhAsset,
    dest: &Path,
    proxy: Option<&str>,
) -> Result<ManifestEntry, AppError> {
    if dest.is_file()
        && let Some(expect) = asset
            .digest
            .as_deref()
            .and_then(|s| s.strip_prefix("sha256:"))
        && sha256_hex(dest)?.eq_ignore_ascii_case(expect)
    {
        return Ok(ManifestEntry {
            asset: asset.name.clone(),
            url: asset.browser_download_url.clone(),
            sha256: expect.to_ascii_lowercase(),
        });
    }
    let part = dest.with_extension("deb.part");
    let mut cmd = curl_base(proxy);
    cmd.arg("-C")
        .arg("-")
        .arg("-o")
        .arg(&part)
        .arg(&asset.browser_download_url);
    run_checked(&mut cmd, &format!("下载 {}", asset.name))?;
    fs::rename(&part, dest)?;
    let sha = sha256_hex(dest)?;
    if let Some(d) = asset
        .digest
        .as_deref()
        .and_then(|s| s.strip_prefix("sha256:"))
        && !d.eq_ignore_ascii_case(&sha)
    {
        return Err(AppError::new(format!(
            "{} SHA-256 校验失败: {sha} != {d}",
            asset.name
        )));
    }
    Ok(ManifestEntry {
        asset: asset.name.clone(),
        url: asset.browser_download_url.clone(),
        sha256: sha,
    })
}

#[cfg(target_os = "linux")]
fn extract_deb_ar(deb: &Path, out_dir: &Path) -> Result<PathBuf, AppError> {
    let bytes = fs::read(deb)?;
    if !bytes.starts_with(b"!<arch>\n") {
        return Err(AppError::new(format!("无效 deb 归档: {}", deb.display())));
    }
    let mut pos = 8usize;
    while pos + 60 <= bytes.len() {
        let header = &bytes[pos..pos + 60];
        if &header[58..60] != b"`\n" {
            return Err(AppError::new("deb ar 头格式损坏"));
        }
        let name = std::str::from_utf8(&header[..16])
            .map_err(|_| AppError::new("ar 文件名非 UTF-8"))?
            .trim_end_matches('/')
            .trim()
            .to_owned();
        let size_str = std::str::from_utf8(&header[48..58])
            .map_err(|_| AppError::new("ar 长度字段非 UTF-8"))?
            .trim();
        let size: usize = size_str
            .parse()
            .map_err(|_| AppError::new(format!("ar 长度解析失败: {size_str}")))?;
        pos += 60;
        let end = pos
            .checked_add(size)
            .ok_or_else(|| AppError::new("ar 成员偏移溢出"))?;
        let data = bytes
            .get(pos..end)
            .ok_or_else(|| AppError::new("ar 成员越界"))?;
        if name.starts_with("data.tar") {
            let out = out_dir.join(&name);
            fs::write(&out, data)?;
            return Ok(out);
        }
        pos = end + (size & 1);
    }
    Err(AppError::new(format!(
        "deb 中缺少 data.tar: {}",
        deb.display()
    )))
}

#[cfg(target_os = "linux")]
fn extract_deb(deb: &Path, work: &Path) -> Result<PathBuf, AppError> {
    if work.exists() {
        drop(fs::remove_dir_all(work));
    }
    let ex_dir = work.join("extracted");
    fs::create_dir_all(&ex_dir)?;
    let data_tar = extract_deb_ar(deb, work)?;
    let mut cmd = Command::new("tar");
    cmd.arg("-xf").arg(&data_tar).arg("-C").arg(&ex_dir);
    run_checked(&mut cmd, &format!("tar 解包 {}", deb.display()))?;
    Ok(ex_dir)
}

fn find_lib_by_prefix(dir: &Path, prefix: &str, out: &mut Vec<PathBuf>) -> Result<(), AppError> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_dir() {
            find_lib_by_prefix(&path, prefix, out)?;
        } else if ft.is_file()
            && path
                .file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|n| n.starts_with(prefix) && n.contains(".so"))
        {
            out.push(path);
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn install_lib(
    root: &Path,
    prefix: &str,
    target_name: Option<&str>,
    dest: &Path,
) -> Result<String, AppError> {
    let mut found = Vec::new();
    find_lib_by_prefix(root, prefix, &mut found)?;
    found.sort();
    found.reverse();
    let src = found
        .into_iter()
        .next()
        .ok_or_else(|| AppError::new(format!("解包目录缺少库 {prefix}: {}", root.display())))?;
    let fname = target_name
        .map(str::to_owned)
        .or_else(|| src.file_name().and_then(OsStr::to_str).map(str::to_owned))
        .ok_or_else(|| AppError::new("库文件名非法"))?;
    fs::copy(&src, dest.join(&fname))?;
    Ok(fname)
}

#[cfg(target_os = "linux")]
fn install_linux_packages(
    args: &RuntimeDownloadArgs,
    dest: &Path,
    tmp: &Path,
    manifest: &mut Vec<ManifestEntry>,
) -> Result<Vec<String>, AppError> {
    let proxy = args.proxy.as_deref();
    let neo = fetch_release("intel/compute-runtime", args.compute_tag.as_deref(), proxy)?;
    let body = neo
        .body
        .clone()
        .ok_or_else(|| AppError::new("compute-runtime 发行说明为空"))?;
    let lz_tag = extract_link_tag(&body, "oneapi-src/level-zero@")?;
    let igc_tag = extract_link_tag(&body, "intel/intel-graphics-compiler@")?;
    let lz_rel = fetch_release("oneapi-src/level-zero", Some(&lz_tag), proxy)?;
    let igc_rel = fetch_release("intel/intel-graphics-compiler", Some(&igc_tag), proxy)?;

    let prefer_u22 = rel_has_u22(&lz_rel);
    let lz_asset = pick_asset(
        &lz_rel,
        |n| {
            n.starts_with("libze1_")
                && n.ends_with("_amd64.deb")
                && !n.contains("dbgsym")
                && (n.contains("u22.04") || !prefer_u22)
        },
        "libze1 u22.04",
    )?;
    let umd_asset = pick_asset(
        &neo,
        |n| {
            n.starts_with("libze-intel-gpu1_") && n.ends_with("_amd64.deb") && !n.contains("dbgsym")
        },
        "libze-intel-gpu1",
    )?;
    let gmm_asset = pick_asset(
        &neo,
        |n| n.starts_with("libigdgmm12_") && n.ends_with("_amd64.deb") && !n.contains("dbgsym"),
        "libigdgmm12",
    )?;
    let igc_core_asset = pick_asset(
        &igc_rel,
        |n| {
            n.starts_with("intel-igc-core-2_") && n.ends_with("_amd64.deb") && !n.contains("dbgsym")
        },
        "intel-igc-core-2",
    )?;
    let igc_cl_asset = pick_asset(
        &igc_rel,
        |n| {
            n.starts_with("intel-igc-opencl-2_")
                && n.ends_with("_amd64.deb")
                && !n.contains("dbgsym")
        },
        "intel-igc-opencl-2",
    )?;

    let specs = [
        (
            lz_asset,
            vec![("libze_loader.so.1.", Some("libze_loader.so.1"))],
        ),
        (
            umd_asset,
            vec![("libze_intel_gpu.so.1.", Some("libze_intel_gpu.so.1"))],
        ),
        (
            gmm_asset,
            vec![("libigdgmm.so.12.", Some("libigdgmm.so.12"))],
        ),
        (
            igc_core_asset,
            vec![
                ("libigc.so.2.", Some("libigc.so.2")),
                ("libiga64.so.2.", Some("libiga64.so.2")),
            ],
        ),
        (
            igc_cl_asset,
            vec![
                ("libigdfcl.so.2.", Some("libigdfcl.so.2")),
                ("libopencl-clang", None),
                ("libigc-clang.so.", None),
            ],
        ),
    ];

    let mut libs = Vec::new();
    for (i, (asset, mappings)) in specs.iter().enumerate() {
        let deb_path = tmp.join(&asset.name);
        manifest.push(download_asset(asset, &deb_path, proxy)?);
        let ex_root = extract_deb(&deb_path, &tmp.join(format!("ex_{i}")))?;
        for (prefix, target) in mappings {
            libs.push(install_lib(&ex_root, prefix, *target, dest)?);
        }
    }
    Ok(libs)
}

#[cfg(target_os = "linux")]
fn rel_has_u22(rel: &GhRelease) -> bool {
    rel.assets.iter().any(|a| {
        a.name.starts_with("libze1_") && a.name.contains("u22.04") && a.name.ends_with("_amd64.deb")
    })
}

#[cfg(windows)]
fn install_windows_package(
    args: &RuntimeDownloadArgs,
    dest: &Path,
    tmp: &Path,
    manifest: &mut Vec<ManifestEntry>,
) -> Result<Vec<String>, AppError> {
    let proxy = args.proxy.as_deref();
    let neo = fetch_release("intel/compute-runtime", args.compute_tag.as_deref(), proxy)?;
    let body = neo
        .body
        .clone()
        .ok_or_else(|| AppError::new("compute-runtime 发行说明为空"))?;
    let lz_tag = extract_link_tag(&body, "oneapi-src/level-zero@")?;
    let lz_rel = fetch_release("oneapi-src/level-zero", Some(&lz_tag), proxy)?;
    let asset = pick_asset(
        &lz_rel,
        |n| n.starts_with("level-zero-win-sdk") && n.ends_with(".zip"),
        "level-zero-win-sdk zip",
    )?;
    let zip_path = tmp.join("win_sdk.zip");
    let entry = download_asset(&asset, &zip_path, proxy)?;
    manifest.push(entry);
    let ex_dir = tmp.join("win_sdk_x");
    fs::create_dir_all(&ex_dir)?;
    let mut cmd = Command::new("tar");
    cmd.arg("-xf").arg(&zip_path).arg("-C").arg(&ex_dir);
    run_checked(&mut cmd, "tar 解压 Windows Level Zero SDK")?;
    let mut found = Vec::new();
    find_lib_by_prefix(&ex_dir, "ze_loader.dll", &mut found)?;
    let dll = found
        .into_iter()
        .next()
        .ok_or_else(|| AppError::new("SDK 压缩包内未找到 ze_loader.dll"))?;
    fs::copy(&dll, dest.join("ze_loader.dll"))?;
    Ok(vec!["ze_loader.dll".to_owned()])
}

/// 下载并安装本地 `Level Zero` 运行时到指定目录。
///
/// # Errors
/// 网络下载、校验、解包或依赖库缺失时返回错误。
pub fn download_runtime(args: &RuntimeDownloadArgs) -> Result<(), AppError> {
    let dest = match &args.dir {
        Some(d) => d.clone(),
        None => {
            let exe = std::env::current_exe()
                .map_err(|e| AppError::new(format!("获取可执行文件路径失败: {e}")))?;
            let parent = exe
                .parent()
                .ok_or_else(|| AppError::new("可执行文件目录无效"))?;
            parent.join("runtime")
        }
    };
    fs::create_dir_all(&dest)?;
    let dest = fs::canonicalize(&dest)?;
    let tmp = dest.join(".dl-tmp");
    fs::create_dir_all(&tmp)?;

    let mut manifest = Vec::new();
    let libs = run_install(args, &dest, &tmp, &mut manifest)?;
    drop(fs::remove_dir_all(&tmp));
    let mf = RuntimeManifest {
        packages: manifest,
        libraries: libs.clone(),
    };
    let json = serde_json::to_string_pretty(&mf)?;
    fs::write(dest.join("runtime-manifest.json"), json)?;

    let mut out = std::io::stdout().lock();
    use std::io::Write;
    writeln!(out, "Level Zero 运行时已安装到: {}", dest.display())?;
    writeln!(out, "内置库: {}", libs.join(", "))?;
    if dest
        .parent()
        .and_then(Path::file_name)
        .is_some_and(|n| n == "runtime")
    {
        writeln!(
            out,
            "该目录位于可执行文件旁 runtime/，niq 启动时会自动加载，无需设置环境变量。"
        )?;
    } else {
        writeln!(
            out,
            "自定义目录运行时请设置 NIQ_RUNTIME_DIR={}",
            dest.display()
        )?;
    }
    Ok(())
}

fn run_install(
    args: &RuntimeDownloadArgs,
    dest: &Path,
    tmp: &Path,
    manifest: &mut Vec<ManifestEntry>,
) -> Result<Vec<String>, AppError> {
    #[cfg(target_os = "linux")]
    return install_linux_packages(args, dest, tmp, manifest);
    #[cfg(windows)]
    return install_windows_package(args, dest, tmp, manifest);
}
