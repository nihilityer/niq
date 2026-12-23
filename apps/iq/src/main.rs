//! `niq` 命令行入口。

mod commands;
mod error;
mod runtime_dl;
mod server;

use clap::{Parser, Subcommand};
use commands::{BenchArgs, ChatArgs, ModelArgs};
use error::AppError;
use nihility_iq_engine::sampler::SampleParams;
use std::io;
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
    /// 查看 GPU 与模型元信息
    Inspect {
        /// 模型首分片路径（可选）
        #[arg(short = 'm', long)]
        model: Option<PathBuf>,
    },
    /// 分词并输出 token 编号序列
    Tokenize {
        /// 模型首分片路径
        #[arg(short = 'm', long)]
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

fn main() {
    match tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn,nihility_iq=info")),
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
        Command::Inspect { model } => commands::inspect(model),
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
            reasoning_effort,
        }),
        Command::Bench { model, pp, tg } => commands::bench(&BenchArgs { model, pp, tg }),
        Command::Serve {
            model,
            host,
            port,
            model_id,
            api_key,
            temp,
            top_k,
            top_p,
        } => {
            if model.moe_policy != "hybrid" && model.moe_policy != "cpu" {
                return Err(AppError::new("moe-policy 仅支持 hybrid 或 cpu"));
            }
            let expert_cache_gb = if model.moe_policy == "cpu" {
                0.0
            } else {
                model.vram_expert_gb
            };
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
