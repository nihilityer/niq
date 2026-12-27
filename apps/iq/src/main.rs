//! `niq` 命令行入口。

mod bench;
mod commands;
mod decision_cmd;
mod decision_eval;
mod error;
mod model_dl;
mod runtime_dl;
mod server;

use bench::BenchArgs;
use clap::{Parser, Subcommand};
use commands::{ChatArgs, ModelArgs};
use error::AppError;
use nihility_iq_engine::sampler::SampleParams;
use std::io;
use std::num::NonZeroUsize;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "niq",
    about = "纯 Rust Level Zero 原生内核的 Qwen4-35B-A3B 推理引擎"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Level Zero 用户态运行时管理
    Runtime {
        #[command(subcommand)]
        action: RuntimeAction,
    },
    /// 模型权重下载管理
    Model {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// 查看 GPU 与模型元信息
    Inspect {
        /// 原生模型目录路径
        #[arg(short = 'm', long, default_value = "models/qwen4-35b-a3b")]
        model: PathBuf,
    },
    /// 分词并输出 token 编号序列
    Tokenize {
        /// 原生模型目录路径
        #[arg(short = 'm', long, default_value = "models/qwen4-35b-a3b")]
        model: PathBuf,
        /// 输入文本
        #[arg(short = 't', long)]
        text: Option<String>,
        /// 从文件读取输入文本
        #[arg(long)]
        file: Option<PathBuf>,
        /// 将文本中的控制标记按特殊 token 解析
        #[arg(long, default_value_t = false)]
        special: bool,
        /// 使用 Qwen4 对话模板分词
        #[arg(long, default_value_t = false)]
        chat: bool,
    },
    /// 对话推理（默认交互式，给定 --prompt 时单次执行）
    Chat {
        #[command(flatten)]
        model: ModelArgs,
        /// 单次提示文本
        #[arg(short = 'p', long)]
        prompt: Option<String>,
        /// 最大生成 token 数
        #[arg(short = 'n', long, default_value_t = 512)]
        max_new: usize,
        /// 温度（0 表示贪心）
        #[arg(long, default_value_t = 1.0)]
        temp: f32,
        /// Top-K 截断
        #[arg(long, default_value_t = 20)]
        top_k: usize,
        /// Top-P 截断
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// 贪心采样
        #[arg(long, default_value_t = false)]
        greedy: bool,
        /// 关闭思考模式
        #[arg(long, default_value_t = false)]
        no_think: bool,
        /// 输入图像文件路径（可重复传入多张）
        #[arg(short = 'i', long = "image", value_name = "PATH")]
        images: Vec<PathBuf>,
        /// 推理强度（xhigh/high/low/off）
        #[arg(long)]
        reasoning_effort: Option<String>,
    },
    /// `OpenAI` 兼容 HTTP/SSE 服务
    Serve {
        #[command(flatten)]
        model: ModelArgs,
        /// 监听地址
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// 监听端口
        #[arg(long, default_value_t = 8091)]
        port: u16,
        /// 对外模型名称
        #[arg(long, default_value = "qwen4-35b-a3b")]
        model_id: String,
        /// Bearer API Key（或环境变量 `NIQ_API_KEY`）
        #[arg(long, env = "NIQ_API_KEY")]
        api_key: Option<String>,
        /// 默认温度
        #[arg(long, default_value_t = 1.0)]
        temp: f32,
        /// 默认 Top-K
        #[arg(long, default_value_t = 20)]
        top_k: usize,
        /// 默认 Top-P
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        /// 最大并发批大小（1..=4）
        #[arg(long, default_value_t = 4)]
        max_batch: usize,
        /// prefill 分块 token 数
        #[arg(long, default_value_t = 4096)]
        prefill_chunk: usize,
        /// KV 快照目录
        #[arg(long)]
        kv_cache_dir: Option<PathBuf>,
        /// KV 快照磁盘预算（GB，0 关闭）
        #[arg(long, default_value_t = 32.0)]
        kv_cache_gb: f64,
        /// 决策头目录（默认自动探测模型目录下 decision-heads）
        #[arg(long)]
        decision_head_dir: Option<PathBuf>,
        /// 飞轮记录目录
        #[arg(long)]
        decision_log_dir: Option<PathBuf>,
    },
    /// 决策评测与导出
    Decision {
        #[command(flatten)]
        args: decision_cmd::DecisionArgs,
    },
    /// 预填充与解码吞吐基准
    Bench {
        #[command(flatten)]
        model: ModelArgs,
        /// 预填充 token 数
        #[arg(long, default_value_t = 128)]
        pp: usize,
        /// 解码 token 数
        #[arg(long, default_value_t = 64)]
        tg: usize,
        /// 并发请求批大小
        #[arg(long, default_value_t = 1)]
        batch: usize,
        /// prefill 分块 token 数
        #[arg(long, default_value_t = 8192)]
        prefill_chunk: usize,
    },
}

#[derive(Debug, Subcommand)]
enum RuntimeAction {
    /// 下载并解包官方 Level Zero 用户态运行时（无需 root）
    Download {
        /// 安装目录（默认 <可执行文件所在目录>/runtime）
        #[arg(long)]
        dir: Option<PathBuf>,
        /// HTTP/HTTPS 代理地址（如 <http://127.0.0.1:1080>）
        #[arg(long)]
        proxy: Option<String>,
        /// compute-runtime 发行 tag（默认 latest）
        #[arg(long)]
        compute_tag: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum ModelAction {
    /// 下载模型权重到本地目录
    Download {
        /// 下载源站点
        #[arg(long, value_enum, default_value = "modelscope")]
        source: model_dl::ModelSourceArg,
        /// 远端仓库 ID（默认内置权重仓库）
        #[arg(long)]
        repo: Option<String>,
        /// 保存目录
        #[arg(short = 'm', long, default_value = "models/qwen4-35b-a3b")]
        model: PathBuf,
        /// 版本分支（HF 默认 main，ModelScope 默认 master）
        #[arg(long)]
        revision: Option<String>,
        /// 自定义站点根地址（覆盖所选站点的默认地址）
        #[arg(long)]
        endpoint: Option<String>,
        /// HTTP/HTTPS/SOCKS5 代理地址（默认读取 `HTTPS_PROXY` 等环境变量）
        #[arg(long)]
        proxy: Option<String>,
        /// 并发下载文件数
        #[arg(long, default_value = "4")]
        workers: NonZeroUsize,
    },
}

fn main() {
    match tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                tracing_subscriber::EnvFilter::new("warn,niq=info,nihility_iq=info")
            }),
        )
        .try_init()
    {
        Ok(()) | Err(_) => {}
    }
    if let Err(err) = run() {
        print_main_error(&err);
        std::process::exit(1);
    }
}

#[allow(clippy::print_stderr, reason = "启动期无日志通道")]
fn print_main_error(err: &AppError) {
    eprintln!("错误: {err}");
    let mut cur = std::error::Error::source(err);
    while let Some(s) = cur {
        eprintln!("  原因: {s}");
        cur = std::error::Error::source(s);
    }
}

fn run() -> Result<(), AppError> {
    match Cli::parse().cmd {
        Command::Runtime { action } => match action {
            RuntimeAction::Download {
                dir,
                proxy,
                compute_tag,
            } => runtime_dl::download_runtime(&runtime_dl::RuntimeDownloadArgs {
                dir,
                proxy,
                compute_tag,
            }),
        },
        Command::Model { action } => match action {
            ModelAction::Download {
                source,
                repo,
                model,
                revision,
                endpoint,
                proxy,
                workers,
            } => model_dl::download_model(&model_dl::ModelDownloadArgs {
                source,
                repo,
                dir: model,
                revision,
                endpoint,
                proxy,
                workers,
            }),
        },
        Command::Inspect { model } => commands::inspect(&model),
        Command::Tokenize {
            model,
            text,
            file,
            special,
            chat,
        } => commands::tokenize(&model, text.as_deref(), file.as_deref(), special, chat),
        Command::Chat {
            model,
            prompt,
            max_new,
            temp,
            top_k,
            top_p,
            greedy,
            no_think,
            images,
            reasoning_effort,
        } => commands::chat(ChatArgs {
            model,
            prompt,
            max_new,
            temp,
            top_k,
            top_p,
            greedy,
            no_think,
            images,
            reasoning_effort,
        }),
        Command::Decision { args } => decision_cmd::run(&args),
        Command::Bench {
            model,
            pp,
            tg,
            batch,
            prefill_chunk,
        } => bench::bench(&BenchArgs {
            model,
            pp,
            tg,
            batch,
            prefill_chunk,
        }),
        Command::Serve {
            model,
            host,
            port,
            model_id,
            api_key,
            temp,
            top_k,
            top_p,
            max_batch,
            prefill_chunk,
            kv_cache_dir,
            kv_cache_gb,
            decision_head_dir,
            decision_log_dir,
        } => {
            let expert_cache_gb = model.vram_expert_gb;
            let opts = server::ServeOptions {
                host,
                port,
                model_path: model.model,
                max_ctx: model.ctx,
                expert_cache_gb,
                model_id,
                api_key,
                sample: SampleParams {
                    temperature: temp,
                    top_k,
                    top_p,
                    min_p: 0.0,
                },
                max_batch,
                prefill_chunk,
                kv_pool_gb: model.kv_pool_gb,
                kv_cache_dir,
                kv_cache_gb,
                decision_head_dir,
                decision_log_dir,
            };
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(4)
                .enable_all()
                .build()
                .map_err(|e| AppError::new(format!("创建 Tokio 运行时失败: {e}")))?;
            rt.block_on(server::run_server(opts)).map_err(AppError::new)
        }
    }
}
