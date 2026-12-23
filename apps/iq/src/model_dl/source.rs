//! 远端文件列表。

use super::Protocol;
use crate::error::AppError;
use serde::Deserialize;
use std::collections::BTreeMap;
use ureq::Agent;

/// 远端文件信息。
#[derive(Debug, Clone)]
pub struct RemoteFile {
    /// 相对路径
    pub path: String,
    /// 字节大小
    pub size: u64,
    /// 内容哈希
    pub sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HfModelInfo {
    siblings: Vec<HfSibling>,
}

#[derive(Debug, Deserialize)]
struct HfSibling {
    rfilename: String,
    size: Option<u64>,
    lfs: Option<HfLfs>,
}

#[derive(Debug, Deserialize)]
struct HfLfs {
    sha256: Option<String>,
    size: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct MsFilesResp {
    #[serde(rename = "Data")]
    data: Option<MsFilesData>,
    #[serde(rename = "Success")]
    success: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct MsFilesData {
    #[serde(rename = "Files")]
    files: Vec<MsFile>,
}

#[derive(Debug, Deserialize)]
struct MsFile {
    #[serde(rename = "Path")]
    path: String,
    #[serde(rename = "Size")]
    size: u64,
    #[serde(rename = "Sha256")]
    sha256: Option<String>,
    #[serde(rename = "Type")]
    kind: String,
}

/// 编码路径部分。
pub fn encode_component(raw: &str, allow_slash: bool) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        let unreserved = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'~')
            || (allow_slash && b == b'/');
        if unreserved {
            out.push(char::from(b));
        } else {
            out.push('%');
            out.push_str(&format!("{b:02X}"));
        }
    }
    out
}

fn valid_rel_path(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') {
        return false;
    }
    path.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn valid_repo(repo: &str) -> bool {
    !repo.is_empty()
        && !repo.starts_with('/')
        && !repo.ends_with('/')
        && !repo.contains("..")
        && !repo.chars().any(char::is_whitespace)
}

/// 校验仓库名。
///
/// # Errors
/// 非法时返回错误。
pub fn check_repo(repo: &str) -> Result<(), AppError> {
    if valid_repo(repo) {
        Ok(())
    } else {
        Err(AppError::new(format!("非法仓库 ID: {repo}")))
    }
}

fn parse_hf(bytes: &[u8]) -> Result<Vec<RemoteFile>, AppError> {
    let info: HfModelInfo = serde_json::from_slice(bytes)
        .map_err(|e| AppError::new(format!("解析 HuggingFace 文件列表失败: {e}")))?;
    let mut map = BTreeMap::new();
    for s in info.siblings {
        if !valid_rel_path(&s.rfilename) {
            return Err(AppError::new(format!("非法远端文件路径: {}", s.rfilename)));
        }
        let lfs_size = s.lfs.as_ref().and_then(|l| l.size);
        let size = s
            .size
            .or(lfs_size)
            .ok_or_else(|| AppError::new(format!("远端文件缺少大小信息: {}", s.rfilename)))?;
        let sha256 = s
            .lfs
            .and_then(|l| l.sha256)
            .map(|v| v.trim().to_owned())
            .filter(|v| v.len() == 64);
        map.insert(
            s.rfilename.clone(),
            RemoteFile {
                path: s.rfilename,
                size,
                sha256,
            },
        );
    }
    Ok(map.into_values().collect())
}

fn parse_ms(bytes: &[u8]) -> Result<Vec<RemoteFile>, AppError> {
    let resp: MsFilesResp = serde_json::from_slice(bytes)
        .map_err(|e| AppError::new(format!("解析 ModelScope 文件列表失败: {e}")))?;
    if resp.success == Some(false) {
        return Err(AppError::new("ModelScope 文件列表接口返回失败状态"));
    }
    let data = resp
        .data
        .ok_or_else(|| AppError::new("ModelScope 文件列表缺少 Data"))?;
    let mut map = BTreeMap::new();
    for f in data.files {
        if f.kind != "blob" {
            continue;
        }
        if !valid_rel_path(&f.path) {
            return Err(AppError::new(format!("非法远端文件路径: {}", f.path)));
        }
        let sha256 = f
            .sha256
            .map(|v| v.trim().to_owned())
            .filter(|v| v.len() == 64);
        map.insert(
            f.path.clone(),
            RemoteFile {
                path: f.path,
                size: f.size,
                sha256,
            },
        );
    }
    Ok(map.into_values().collect())
}

fn get_bytes(agent: &Agent, url: &str) -> Result<Vec<u8>, AppError> {
    let mut resp = agent
        .get(url)
        .call()
        .map_err(|e| AppError::new(format!("请求 {url} 失败: {e}")))?;
    resp.body_mut()
        .read_to_vec()
        .map_err(|e| AppError::new(format!("读取 {url} 响应失败: {e}")))
}

fn list_hf(
    agent: &Agent,
    endpoint: &str,
    repo: &str,
    revision: &str,
) -> Result<Vec<RemoteFile>, AppError> {
    let url = format!(
        "{endpoint}/api/models/{}/revision/{}?blobs=true",
        encode_component(repo, true),
        encode_component(revision, false)
    );
    let bytes = get_bytes(agent, &url)?;
    parse_hf(&bytes)
}

fn list_ms(
    agent: &Agent,
    endpoint: &str,
    repo: &str,
    revision: &str,
) -> Result<Vec<RemoteFile>, AppError> {
    let url = format!(
        "{endpoint}/api/v1/models/{}/repo/files?Revision={}&Recursive=true",
        encode_component(repo, true),
        encode_component(revision, false)
    );
    let bytes = get_bytes(agent, &url)?;
    parse_ms(&bytes)
}

/// 获取文件列表。
///
/// # Errors
/// 失败时返回错误。
pub fn list_files(
    agent: &Agent,
    endpoint: &str,
    repo: &str,
    revision: &str,
    protocol: Protocol,
) -> Result<Vec<RemoteFile>, AppError> {
    check_repo(repo)?;
    let files = match protocol {
        Protocol::Hf => list_hf(agent, endpoint, repo, revision)?,
        Protocol::ModelScope => list_ms(agent, endpoint, repo, revision)?,
    };
    if files.is_empty() {
        return Err(AppError::new("远端仓库没有可下载文件"));
    }
    Ok(files)
}

/// 自动识别协议获取列表。
///
/// # Errors
/// 失败时返回错误。
pub fn list_auto(
    agent: &Agent,
    endpoint: &str,
    repo: &str,
    revision: &str,
) -> Result<(Protocol, Vec<RemoteFile>), AppError> {
    check_repo(repo)?;
    match list_hf(agent, endpoint, repo, revision) {
        Ok(files) if !files.is_empty() => Ok((Protocol::Hf, files)),
        hf_err_or_empty => {
            let hf_msg = match hf_err_or_empty {
                Ok(_) => "HF 列表为空".to_owned(),
                Err(e) => e.message,
            };
            match list_ms(agent, endpoint, repo, revision) {
                Ok(files) if !files.is_empty() => Ok((Protocol::ModelScope, files)),
                ms_result => {
                    let ms_msg = match ms_result {
                        Ok(_) => "MS 列表为空".to_owned(),
                        Err(e) => e.message,
                    };
                    Err(AppError::new(format!(
                        "无法识别站点协议（HF: {hf_msg}；ModelScope: {ms_msg}）"
                    )))
                }
            }
        }
    }
}
