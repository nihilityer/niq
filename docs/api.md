# HTTP 服务接口

启动 OpenAI 兼容服务（默认 `127.0.0.1:8091`）：

```bash
niq serve -m models/qwen4-35b-a3b --host 0.0.0.0 --port 8091 --model-id qwen4-35b-a3b
```

## 接口与鉴权

- `GET /health`：健康检查，模型加载完成返回 200，否则返回 503。
- `GET /v1/models`：模型列表。
- `POST /v1/chat/completions`：对话补全，支持 `stream` SSE 流式、`image_url` 图像输入、`max_tokens` / `max_completion_tokens`、`temperature` 及 `chat_template_kwargs`（如 `enable_thinking`）。
- `POST /v1/completions`：文本补全。
- `GET /metrics`：运行指标。

通过 `--api-key <key>` 或环境变量 `NIQ_API_KEY` 开启 Bearer 认证：请求头带 `Authorization: Bearer <key>`。`/v1/models` 与两个补全接口鉴权，`/health` 与 `/metrics` 供健康检查和监控不鉴权。

## 图像输入

`messages[].content` 支持字符串或数组（`{"type":"text","text":"..."}`、`{"type":"image_url","image_url":{"url":"..."}}`，兼容 `{"type":"image","url":"..."}`）。图像 URL 支持 base64 `data:` URL、本地文件路径或 `file://` 路径（PNG/JPEG），不支持远程 `http(s)://` 图片地址。

## 主要启动参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--ctx` | `40960` | 最大上下文 token 数 |
| `--max-batch` | `4` | 并发执行槽位数（1..=4） |
| `--prefill-chunk` | `4096` | prefill 分块 token 数（运行时夹在 128..=8192），共享前缀的轻量检查点在该块边界保存 |
| `--vram-expert-gb` | `9.0` | 显存专家缓存预算（GB） |
| `--kv-pool-gb` | `0`（自动） | 共享分页 KV 池显存预算（GB）；池过小或剩余显存导致专家槽不足时启动报错 |
| `--kv-cache-dir` | `~/.cache/nihility-iq/kv` | SSD 快照目录（遵循 `XDG_CACHE_HOME`，建议放 SSD 而非 `/tmp`） |
| `--kv-cache-gb` | `32.0` | SSD 快照磁盘预算（GB），超出按 LRU 淘汰未引用文件；设 `0` 关闭 SSD 快照 |

## 前缀缓存与多模态复用

纯文本与多模态请求都支持跨请求前缀复用：
- **精确重发**：命中整个 prompt 快照，跳过 prefill（`last_prefill_ms` 为 0）。
- **共享前缀 + 不同后缀 / 多轮追加**：命中块边界轻量检查点（复用 ≤ 公共前缀的 64 对齐块边界）或更短的全量快照；轻量检查点的 KV 页若已被显存池逐出则跳过，改试其它快照或冷 prefill。
- **多模态一致性**：除 token 前缀一致外，还要求对应范围的 `mRoPE` 三维位置与图像特征行摘要一致，不同图片即使 token IDs 完全相同也不会命中。同一图像的 `ViT` 特征另有内存缓存。
- **同槽位驻留延续**：槽位空闲时暂留循环状态与 KV 页，后续纯文本请求严格延续该槽位历史时直接零拷贝续写。

`/metrics` 主要字段：`active_requests`（在途请求数）、`decode_batch`（当前解码批大小）、`last_prefill_ms`、`last_cached_prefix_tokens`（最近完成请求的复用 token 数）、`gpu_hit_tokens` / `ssd_hit_tokens`（由 GPU 热页 / SSD 恢复的累计前缀 token 数）、`ssd_cache_entries`（当前 SSD 快照索引条目数）。`last_*` 字段在每次请求完成时更新（流式与非流式一致）。
