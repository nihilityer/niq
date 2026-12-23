//! `niq model download` 实现。

mod source;
mod transfer;

use crate::error::AppError;
use clap::ValueEnum;
use source::{RemoteFile, encode_component, list_auto, list_files};
use std::fs;
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;
use ureq::{Agent, Proxy};

const HF_REPO: &str = "nihilityer/Qwen4-35B-A3B-int6";
const MS_REPO: &str = "nihilityers/Qwen4-35B-A3B-int6";

/// 下载源类型。
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ModelSourceArg {
    /// HF 官方站
    #[value(name = "huggingface", alias = "hf")]
    Huggingface,
    /// HF 镜像站
    #[value(name = "hf-mirror", alias = "mirror")]
    HfMirror,
    /// `ModelScope` 站
    #[value(name = "modelscope", alias = "ms")]
    Modelscope,
    /// 自定义站点
    #[value(name = "custom")]
    Custom,
}

#[derive(Debug, Clone, Copy)]
enum Protocol {
    Hf,
    ModelScope,
}

/// 模型下载参数。
#[derive(Debug, Clone)]
pub struct ModelDownloadArgs {
    /// 下载源站点
    pub source: ModelSourceArg,
    /// 仓库 ID
    pub repo: Option<String>,
    /// 保存目录
    pub dir: PathBuf,
    /// 版本分支
    pub revision: Option<String>,
    /// 站点根地址
    pub endpoint: Option<String>,
    /// 代理地址
    pub proxy: Option<String>,
    /// 并发文件数
    pub workers: NonZeroUsize,
}

fn normalize_proxy_url(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    }
}

fn build_agent(proxy_arg: Option<&str>) -> Result<(Agent, bool), AppError> {
    let explicit = proxy_arg.map(str::trim).filter(|s| !s.is_empty());
    let proxy = match explicit {
        Some(raw) => {
            let normalized = normalize_proxy_url(raw);
            Some(
                Proxy::new(&normalized)
                    .map_err(|e| AppError::new(format!("无效代理地址 {raw}: {e}")))?,
            )
        }
        None => Proxy::try_from_env(),
    };
    let used = proxy.is_some();
    let config = Agent::config_builder()
        .user_agent("niq-model-dl")
        .proxy(proxy)
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_per_read(Some(Duration::from_secs(45)))
        .build();
    Ok((Agent::new_with_config(config), used))
}

struct ResolvedTarget {
    endpoint: String,
    repo: String,
    revision: Option<String>,
    protocol: Option<Protocol>,
    label: &'static str,
}

fn resolve_target(args: &ModelDownloadArgs) -> Result<ResolvedTarget, AppError> {
    let ep_override = args
        .endpoint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('/').to_owned());
    match args.source {
        ModelSourceArg::Huggingface => Ok(ResolvedTarget {
            endpoint: ep_override.unwrap_or_else(|| "https://huggingface.co".to_owned()),
            repo: args.repo.clone().unwrap_or_else(|| HF_REPO.to_owned()),
            revision: Some(args.revision.clone().unwrap_or_else(|| "main".to_owned())),
            protocol: Some(Protocol::Hf),
            label: "HuggingFace",
        }),
        ModelSourceArg::HfMirror => Ok(ResolvedTarget {
            endpoint: ep_override.unwrap_or_else(|| "https://hf-mirror.com".to_owned()),
            repo: args.repo.clone().unwrap_or_else(|| HF_REPO.to_owned()),
            revision: Some(args.revision.clone().unwrap_or_else(|| "main".to_owned())),
            protocol: Some(Protocol::Hf),
            label: "HF 镜像站",
        }),
        ModelSourceArg::Modelscope => Ok(ResolvedTarget {
            endpoint: ep_override.unwrap_or_else(|| "https://www.modelscope.cn".to_owned()),
            repo: args.repo.clone().unwrap_or_else(|| MS_REPO.to_owned()),
            revision: Some(args.revision.clone().unwrap_or_else(|| "master".to_owned())),
            protocol: Some(Protocol::ModelScope),
            label: "ModelScope",
        }),
        ModelSourceArg::Custom => {
            let endpoint = ep_override
                .ok_or_else(|| AppError::new("--source custom 需要指定 --endpoint 站点地址"))?;
            Ok(ResolvedTarget {
                endpoint,
                repo: args.repo.clone().unwrap_or_else(|| HF_REPO.to_owned()),
                revision: args.revision.clone(),
                protocol: None,
                label: "自定义站点",
            })
        }
    }
}

fn fetch_target_files(
    agent: &Agent,
    target: &ResolvedTarget,
) -> Result<(String, Vec<RemoteFile>), AppError> {
    match (&target.protocol, &target.revision) {
        (Some(p), Some(rev)) => Ok((
            rev.clone(),
            list_files(agent, &target.endpoint, &target.repo, rev, *p)?,
        )),
        (_, Some(rev)) => {
            let (_, files) = list_auto(agent, &target.endpoint, &target.repo, rev)?;
            Ok((rev.clone(), files))
        }
        (_, None) => {
            let rev_main = "main".to_owned();
            match list_auto(agent, &target.endpoint, &target.repo, &rev_main) {
                Ok((_, files)) => Ok((rev_main, files)),
                Err(e1) => {
                    let rev_master = "master".to_owned();
                    list_auto(agent, &target.endpoint, &target.repo, &rev_master)
                        .map(|(_, files)| (rev_master, files))
                        .map_err(|e2| {
                            AppError::new(format!(
                                "自动探测分支失败（main: {}；master: {}）",
                                e1.message, e2.message
                            ))
                        })
                }
            }
        }
    }
}

struct SharedState {
    next: AtomicUsize,
    done: AtomicUsize,
    abort: AtomicBool,
}

struct WorkerCtx<'a> {
    total: usize,
    files: &'a [RemoteFile],
    agent: &'a Agent,
    endpoint: &'a str,
    repo: &'a str,
    revision: &'a str,
    dir: &'a Path,
}

fn worker_loop(state: &SharedState, ctx: &WorkerCtx<'_>) -> Vec<String> {
    let mut errs = Vec::new();
    loop {
        if state.abort.load(Ordering::Relaxed) {
            break;
        }
        let i = state.next.fetch_add(1, Ordering::Relaxed);
        let Some(item) = ctx.files.get(i) else {
            break;
        };
        let url = format!(
            "{}/{}/resolve/{}/{}",
            ctx.endpoint,
            encode_component(ctx.repo, true),
            encode_component(ctx.revision, false),
            encode_component(&item.path, true)
        );
        let dest = ctx.dir.join(&item.path);
        match transfer::ensure_file(ctx.agent, &url, &dest, item.size, item.sha256.as_deref()) {
            Ok(downloaded) => {
                let n = state.done.fetch_add(1, Ordering::Relaxed) + 1;
                let verb = if downloaded {
                    "完成"
                } else {
                    "已存在跳过"
                };
                let line = format!("[{n}/{}] {} {verb}", ctx.total, item.path);
                if writeln!(io::stdout().lock(), "{line}").is_err() {
                    state.abort.store(true, Ordering::Relaxed);
                    errs.push("进度输出失败".to_owned());
                    break;
                }
            }
            Err(e) => {
                state.abort.store(true, Ordering::Relaxed);
                errs.push(format!("{}: {}", item.path, e.message));
                break;
            }
        }
    }
    errs
}

/// 下载并校验权重。
///
/// # Errors
/// 失败时返回错误。
pub fn download_model(args: &ModelDownloadArgs) -> Result<(), AppError> {
    let target = resolve_target(args)?;
    let (agent, proxy_used) = build_agent(args.proxy.as_deref())?;
    let (revision, mut files) = fetch_target_files(&agent, &target)?;
    files.sort_by(|a, b| a.path.cmp(&b.path));

    let total = files.len();
    let total_bytes = files.iter().fold(0u64, |acc, f| acc.saturating_add(f.size));
    let gb_int = total_bytes / 1_000_000_000;
    let gb_frac = (total_bytes % 1_000_000_000) / 10_000_000;
    fs::create_dir_all(&args.dir)?;

    {
        let mut out = io::stdout().lock();
        writeln!(out, "下载源: {} ({})", target.label, target.endpoint)?;
        writeln!(out, "远端仓库: {} @ {revision}", target.repo)?;
        writeln!(out, "保存目录: {}", args.dir.display())?;
        writeln!(
            out,
            "文件总数: {total}，总大小: {gb_int}.{gb_frac:02} GB，并发: {}，代理: {}",
            args.workers.get(),
            if proxy_used { "启用" } else { "未使用" }
        )?;
        out.flush()?;
    }

    let state = SharedState {
        next: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        abort: AtomicBool::new(false),
    };
    let ctx = WorkerCtx {
        total,
        files: &files,
        agent: &agent,
        endpoint: &target.endpoint,
        repo: &target.repo,
        revision: &revision,
        dir: args.dir.as_path(),
    };
    let worker_count = args.workers.get().min(total.max(1));
    let mut all_errs: Vec<String> = Vec::new();
    thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            handles.push(scope.spawn(|| worker_loop(&state, &ctx)));
        }
        for h in handles {
            match h.join() {
                Ok(mut errs) => all_errs.append(&mut errs),
                Err(_) => all_errs.push("下载线程异常终止".to_owned()),
            }
        }
    });

    if !all_errs.is_empty() {
        return Err(AppError::new(format!(
            "部分文件下载失败（可重跑命令断点续传）: {}",
            all_errs.join("；")
        )));
    }
    for item in &files {
        let p = args.dir.join(&item.path);
        let len = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
        if len != item.size {
            return Err(AppError::new(format!(
                "最终文件校验失败 {}: {len} != {}",
                item.path, item.size
            )));
        }
    }
    writeln!(
        io::stdout().lock(),
        "模型权重已下载并校验完成: {}",
        args.dir.display()
    )?;
    Ok(())
}
