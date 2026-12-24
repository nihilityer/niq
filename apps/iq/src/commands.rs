//! CLI 各子命令实现。

use crate::error::AppError;
use clap::Args;
use nihility_iq_engine::chat::{Content, ImageUrlField, Message, TemplateOptions, TextPart};
use nihility_iq_engine::config::ModelConfig;
use nihility_iq_engine::engine::{Engine, EngineConfig};
use nihility_iq_engine::sampler::SampleParams;
use nihility_iq_engine::tokenizer::Tokenizer;
use nihility_iq_engine::vision::{ImageInput, MultimodalRequest};
use nihility_iq_ze::ZeContext;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

/// 模型与后端公共参数。
#[derive(Debug, Clone, Args)]
pub struct ModelArgs {
    /// 原生模型目录路径（含 config.json 与 safetensors）
    #[arg(short = 'm', long, default_value = "models/qwen4-35b-a3b")]
    pub model: PathBuf,
    /// 最大上下文长度
    #[arg(long, default_value_t = 40960)]
    pub ctx: usize,
    /// 显存专家缓存预算（GB）
    #[arg(long, default_value_t = 9.0)]
    pub vram_expert_gb: f64,
    /// KV 分页池显存预算（GB，0 为自动）
    #[arg(long, default_value_t = 0.0)]
    pub kv_pool_gb: f64,
}

/// `inspect` 命令。
#[derive(Debug, serde::Deserialize)]
struct IndexSummary {
    weight_map: std::collections::HashMap<String, String>,
}

/// `inspect` 命令。
pub fn inspect(model: &Path) -> Result<(), AppError> {
    let ctx = ZeContext::init()?;
    let mut info = serde_json::json!({
        "backend": "level_zero_native_dg2",
        "compute_ordinal": ctx.compute_ordinal(),
        "copy_ordinal": ctx.copy_ordinal(),
    });
    let cfg = ModelConfig::from_dir(model)?;
    let tok = Tokenizer::from_hf_dir(model)?;
    let idx: IndexSummary =
        serde_json::from_slice(&std::fs::read(model.join("model.safetensors.index.json"))?)?;
    let shard_set: std::collections::BTreeSet<&String> = idx.weight_map.values().collect();
    info["model"] = serde_json::json!({
        "path": model.display().to_string(),
        "shards": shard_set.len(),
        "tensor_count": idx.weight_map.len(),
        "layers": cfg.n_layer,
        "hidden": cfg.hidden,
        "experts": cfg.n_expert,
        "top_k_experts": cfg.n_expert_used,
        "ple_layer": cfg.ple_layer,
        "vocab_size": tok.vocab_size(),
        "eos_id": tok.eos_id,
    });
    let mut out = io::stdout().lock();
    writeln!(out, "{}", serde_json::to_string_pretty(&info)?)?;
    Ok(())
}

/// `tokenize` 命令。
pub fn tokenize(
    model: &Path,
    text: Option<&str>,
    file: Option<&Path>,
    special: bool,
    chat: bool,
) -> Result<(), AppError> {
    let content = match (text, file) {
        (Some(t), _) => t.to_owned(),
        (None, Some(p)) => std::fs::read_to_string(p)?,
        (None, None) => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            buf
        }
    };
    let tok = Tokenizer::from_hf_dir(model)?;
    let ids = if chat {
        let msgs = vec![Message {
            role: "user".to_owned(),
            content: Some(Content::Text(content)),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
        }];
        nihility_iq_engine::chat::encode_chat(&tok, &msgs, &TemplateOptions::default())?
    } else if special {
        encode_special_aware(&tok, &content)?
    } else {
        tok.encode(&content)?
    };
    let mut out = io::stdout().lock();
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            write!(out, " ")?;
        }
        write!(out, "{id}")?;
    }
    writeln!(out)?;
    Ok(())
}

fn encode_special_aware(
    tok: &Tokenizer,
    text: &str,
) -> Result<Vec<u32>, nihility_iq_engine::EngineError> {
    let names = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ];
    let mut specials = Vec::with_capacity(names.len());
    for n in names {
        specials.push((n, tok.special_id(n)?));
    }
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let mut best: Option<(usize, u32, usize)> = None;
        for (s, id) in &specials {
            if let Some(pos) = rest.find(s)
                && best.as_ref().is_none_or(|(bp, _, _)| pos < *bp)
            {
                best = Some((pos, *id, s.len()));
            }
        }
        match best {
            None => {
                out.extend(tok.encode(rest)?);
                break;
            }
            Some((pos, id, len)) => {
                if pos > 0 {
                    out.extend(tok.encode(&rest[..pos])?);
                }
                out.push(id);
                rest = &rest[pos + len..];
            }
        }
    }
    Ok(out)
}

/// `chat` 参数集合。
pub struct ChatArgs {
    /// 模型参数
    pub model: ModelArgs,
    /// 单次提示
    pub prompt: Option<String>,
    /// 最大生成 token 数
    pub max_new: usize,
    /// 温度
    pub temp: f32,
    /// Top-K
    pub top_k: usize,
    /// Top-P
    pub top_p: f32,
    /// 贪心解码
    pub greedy: bool,
    /// 关闭思考
    pub no_think: bool,
    /// 推理强度
    pub reasoning_effort: Option<String>,
    /// 输入图像文件路径列表
    pub images: Vec<PathBuf>,
}

pub fn make_engine_cfg(args: &ModelArgs, sample: SampleParams) -> Result<EngineConfig, AppError> {
    Ok(EngineConfig {
        model_path: args.model.clone(),
        max_ctx: args.ctx,
        expert_cache_gb: args.vram_expert_gb,
        sample,
        seed: 1234,
        max_batch: 1,
        prefill_chunk: 8192,
        kv_pool_gb: args.kv_pool_gb,
        kv_cache_dir: None,
        kv_cache_gb: 0.0,
    })
}

/// 执行对话命令（单次或交互式）。
pub fn chat(args: ChatArgs) -> Result<(), AppError> {
    let sample = SampleParams {
        temperature: if args.greedy { 0.0 } else { args.temp },
        top_k: args.top_k,
        top_p: args.top_p,
        min_p: 0.0,
    };
    let cfg = make_engine_cfg(&args.model, sample)?;
    let mut engine = Engine::load(&cfg)?;
    let opts = TemplateOptions {
        enable_thinking: if args.no_think { Some(false) } else { None },
        reasoning_effort: args.reasoning_effort.clone(),
        tools: None,
        forced_tool: None,
    };
    let use_ansi = io::stdout().is_terminal();
    let mut messages: Vec<Message> = Vec::new();
    let mut image_inputs: Vec<ImageInput> = args
        .images
        .iter()
        .map(|p| ImageInput::from_path(p))
        .collect::<Result<_, _>>()?;

    if let Some(prompt) = args.prompt {
        let content = if image_inputs.is_empty() {
            Content::Text(prompt)
        } else {
            let mut parts: Vec<TextPart> = Vec::new();
            for im in &args.images {
                parts.push(TextPart {
                    part_type: "image_url".to_owned(),
                    text: None,
                    image_url: Some(ImageUrlField::Url(im.display().to_string())),
                    image: None,
                    url: None,
                });
            }
            parts.push(TextPart {
                part_type: "text".to_owned(),
                text: Some(prompt),
                image_url: None,
                image: None,
                url: None,
            });
            Content::Parts(parts)
        };
        messages.push(Message {
            role: "user".to_owned(),
            content: Some(content),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
        });
        run_turn(
            &mut engine,
            &mut messages,
            &opts,
            args.max_new,
            use_ansi,
            &image_inputs,
        )?;
        return Ok(());
    }

    let mut out = io::stdout().lock();
    writeln!(
        out,
        "交互式对话已开始。输入 /exit 退出，/reset 清空会话，/stats 查看统计。"
    )?;
    drop(out);
    let stdin = io::stdin();
    loop {
        {
            let mut so = io::stdout().lock();
            write!(so, "\n用户> ")?;
            so.flush()?;
        }
        let mut line = String::new();
        let n = stdin.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let input = line.trim_end();
        match input {
            "" => continue,
            "/exit" | "/quit" => break,
            "/reset" => {
                engine.reset_session()?;
                messages.clear();
                let mut so = io::stdout().lock();
                writeln!(so, "已清空会话上下文。")?;
            }
            "/stats" => {
                let mut so = io::stdout().lock();
                writeln!(so, "累计位置: {} tokens", engine.position())?;
            }
            _ => {
                let content = if image_inputs.is_empty() {
                    Content::Text(input.to_owned())
                } else {
                    let mut parts: Vec<TextPart> = image_inputs
                        .iter()
                        .map(|_| TextPart {
                            part_type: "image_url".to_owned(),
                            text: None,
                            image_url: Some(ImageUrlField::Url("interactive".to_owned())),
                            image: None,
                            url: None,
                        })
                        .collect();
                    parts.push(TextPart {
                        part_type: "text".to_owned(),
                        text: Some(input.to_owned()),
                        image_url: None,
                        image: None,
                        url: None,
                    });
                    Content::Parts(parts)
                };
                messages.push(Message {
                    role: "user".to_owned(),
                    content: Some(content),
                    reasoning_content: None,
                    reasoning: None,
                    tool_calls: None,
                    tool_call_id: None,
                });
                run_turn(
                    &mut engine,
                    &mut messages,
                    &opts,
                    args.max_new,
                    use_ansi,
                    &image_inputs,
                )?;
                image_inputs.clear();
            }
        }
    }
    Ok(())
}

fn user_msg(text: &str) -> Message {
    Message {
        role: "user".to_owned(),
        content: Some(Content::Text(text.to_owned())),
        reasoning_content: None,
        reasoning: None,
        tool_calls: None,
        tool_call_id: None,
    }
}

fn run_turn(
    engine: &mut Engine,
    messages: &mut Vec<Message>,
    opts: &TemplateOptions,
    max_new: usize,
    use_ansi: bool,
    images: &[ImageInput],
) -> Result<(), AppError> {
    let mut full_content = String::new();
    let mut full_reason = String::new();
    let mut ansi_state = false;

    let summary = {
        let mut out = io::stdout().lock();
        write!(out, "\n助手> ")?;
        out.flush()?;
        let mut cb = |text: &str, reasoning: bool| -> bool {
            if use_ansi {
                let want_dim = reasoning;
                if want_dim != ansi_state {
                    let code = if want_dim { "\x1b[2m" } else { "\x1b[0m" };
                    if out.write_all(code.as_bytes()).is_err() {
                        return false;
                    }
                    ansi_state = want_dim;
                }
            }
            if reasoning {
                full_reason.push_str(text);
            } else {
                full_content.push_str(text);
            }
            out.write_all(text.as_bytes()).is_ok() && out.flush().is_ok()
        };
        if images.is_empty() {
            let prompt_ids = engine.encode_messages(messages, opts)?;
            engine.generate(&prompt_ids, None, max_new, &[], &mut cb)?
        } else {
            engine.generate_multimodal(
                MultimodalRequest {
                    messages: &messages[..],
                    opts,
                    images,
                },
                None,
                max_new,
                &[],
                &mut cb,
            )?
        }
    };
    {
        let mut out = io::stdout().lock();
        if use_ansi && ansi_state {
            write!(out, "\x1b[0m")?;
        }
        writeln!(out)?;
        let prefill_tps = if summary.prefill_ms > 0.0 {
            (summary.prompt_tokens - summary.cached_prefix_tokens) as f64 * 1000.0
                / summary.prefill_ms
        } else {
            0.0
        };
        let decode_tps = if summary.decode_ms > 0.0 {
            summary.completion_tokens as f64 * 1000.0 / summary.decode_ms
        } else {
            0.0
        };
        writeln!(
            out,
            "[prefill {:.1} tok/s, decode {:.1} tok/s, 复用前缀 {} tok, finish={}]",
            prefill_tps,
            decode_tps,
            summary.cached_prefix_tokens,
            summary.finish_reason.as_str()
        )?;
    }

    let mut assistant = user_msg("");
    assistant.role = "assistant".to_owned();
    assistant.content = Some(Content::Text(full_content));
    assistant.reasoning_content = if full_reason.is_empty() {
        None
    } else {
        Some(full_reason)
    };
    messages.push(assistant);
    let _ = opts;
    Ok(())
}
