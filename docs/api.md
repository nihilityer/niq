# HTTP 服务接口与图像输入

启动 OpenAI 兼容服务（默认监听 `127.0.0.1:8091`）：

```bash
niq serve -m models/qwen4-35b-a3b --port 8091 --model-id qwen4-35b-a3b
```

## 接口一览

- `GET /health`：健康检查。
- `GET /v1/models`：模型列表。
- `POST /v1/chat/completions`：对话补全（支持 `stream` SSE 流式、`enable_thinking` / `reasoning_effort` 思考控制、`max_tokens` / `max_completion_tokens` 等字段）。
- `POST /v1/completions`：文本补全。
- `GET /metrics`：运行指标（累计提示/生成 token、最近 prefill/decode 吞吐、当前活跃请求数与解码批大小、前缀缓存命中统计等，见下表）。

通过 `--api-key <key>` 或环境变量 `NIQ_API_KEY` 开启 Bearer 认证（请求头 `Authorization: Bearer <key>`，覆盖 `/v1/models`、`/v1/chat/completions`、`/v1/completions`；`/health` 与 `/metrics` 不鉴权供健康检查与监控）。

## 多模态消息格式

`/v1/chat/completions` 的 `messages[].content` 支持字符串或 OpenAI 多模态数组：

- 文本块：`{"type": "text", "text": "图中写了什么？"}`
- 图像块：`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`（兼容扁平形式 `{"type": "image", "url": "..."}`）

图片来源支持：
- base64 `data:` URL；
- 本地文件路径或 `file://` 路径。

暂不支持远程 `http(s)://` 图片 URL，请先下载到本地或转成 base64 `data:` URL。图像解码支持 PNG 与 JPEG。

## 并发调度与 KV 缓存相关启动参数

`niq serve` 支持同时处理多个并发请求：最多 `--max-batch` 个请求占用 GPU 执行槽位（prefill 分块与 decode 批交错推进），其余请求在引擎内 FIFO 排队。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--max-batch <N>` | `4` | 并发执行槽位数（1..=4），同时限制最大 decode batch 行数 |
| `--prefill-chunk <N>` | `4096` | prefill 块 token 数（128 的倍数且不超过 8192），同时也是轻量前缀检查点的粒度。块越小交错 ITL 越低、前缀命中粒度越细，但 prefill 吞吐越低 |
| `--kv-pool-gb <GB>` | `0`（自动） | 共享分页 KV 池显存预算（GB）。自动模式下 `max_batch=1` 约分配 1 个 `max_ctx` 容量，`max_batch>1` 约分配 2.5 GB。过小无法满足单 `max_ctx` 序列页数或使专家缓存槽低于 `max_batch*8` 时启动报错 |
| `--kv-cache-dir <PATH>` | `~/.cache/nihility-iq/kv`（遵循 `XDG_CACHE_HOME`） | SSD KV+GDN 快照目录。请勿放在内存盘 `/tmp` 或模型权重目录中 |
| `--kv-cache-gb <GB>` | `32.0` | SSD 快照磁盘预算（GB，LRU 淘汰未引用快照）。设为 `0` **显式关闭** SSD 快照读写与跨请求快照前缀复用（仍保留同槽位驻留前缀复用与分页池） |

### 前缀复用范围与指标

- **同槽位驻留延续**：请求完成后循环状态与 KV 页暂留槽位；后续纯文本请求若 `prompt` 严格延续该槽位已有 `history` 则直接零拷贝续写（同 prompt 精确延续直接复用槽位末尾 logits）。
- **跨请求前缀与 SSD 快照复用**：纯文本与多模态（含 `image_url`）请求都在 prompt 结束和生成结束保存全量 KV+GDN 快照，并在每个 64 对齐的 prefill 块边界保存轻量 GDN 循环状态检查点（复用仍在 GPU 热页缓存中的 KV 页）。因此**共享长前缀但后缀不同**、多轮对话追加（含首条带图的多轮对话）、精确 prompt 重发都能命中前缀（精确命中时跳过 prefill；共享前缀命中到 ≤ 公共前缀的块边界，粒度受 `--prefill-chunk` 影响）。
  - 多模态命中除要求 token 前缀一致外，还要求对应范围的 **`mRoPE` 三维位置与图像特征行摘要**一致：同一张图、相同位置排布才能复用；不同图片即使 token IDs 与长度完全相同也不会命中图像之后的缓存（不会串图）。
  - 同一图像的视觉编码特征在主机内存缓存（`LRU` 上限 512 MB），重复带图请求也会省去 `ViT` 前向耗时。
- `/metrics` 中新增字段：
  - `active_requests`：当前引擎内活跃调度请求数；`decode_batch`：当前解码批大小。
  - `gpu_hit_tokens` / `ssd_hit_tokens`：由 GPU 分页池热页缓存命中 / SSD 快照恢复提供的累计前缀 token 数。
  - `ssd_cache_entries`：当前 SSD 快照索引条目数（每次调度轮实时刷新）。
- `niq bench` 支持 `--batch <1..4>`（并发请求批大小）、`--prefill-chunk <N>`（单块 prefill token 数，默认 8192）与 `--kv-pool-gb <GB>`（KV 池显存预算 GB，默认 0 自动）。`--batch 1` 保持单流报告字段，`--batch > 1` 输出聚合/单流 decode 吞吐、墙钟耗时、池页统计与 `errors` 列表。
