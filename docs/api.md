# HTTP 服务接口

启动 OpenAI 兼容服务（默认 `127.0.0.1:8091`）：

```bash
niq serve -m models/qwen4-35b-a3b --host 0.0.0.0 --port 8091 --model-id qwen4-35b-a3b
```

## 接口与鉴权

- `GET /health`：健康检查，模型加载完成返回 200，否则返回 503。
- `GET /v1/models`：模型列表。
- `POST /v1/chat/completions`：对话补全，支持 `stream` SSE 流式、`image_url` 图像输入、`tools` / `tool_choice` 工具调用、`max_tokens` / `max_completion_tokens`、`temperature` 及 `chat_template_kwargs`（如 `enable_thinking`）。
- `POST /v1/completions`：文本补全。
- `POST /v1/systemone`：SystemOne 概率决策（模型目录内置 `decision-heads/` 时自动加载，或通过 `--decision-head-dir` 指定），兼容 TypeSafe Jev 接口格式。
- `POST /v1/systemone/reload`：热重载当前决策头目录下的线性决策头（自动探测或 `--decision-head-dir` 指定，同样走 Bearer 鉴权），不重启服务、不影响在途请求。
- `GET /metrics`：运行指标。

通过 `--api-key <key>` 或环境变量 `NIQ_API_KEY` 开启 Bearer 认证：请求头带 `Authorization: Bearer <key>`。`/v1/models`、两个补全接口与 `/v1/systemone` 鉴权，`/health` 与 `/metrics` 供健康检查和监控不鉴权。`/v1/models` 除基础模型外还会列出已加载的决策头名称。

## 图像输入

`messages[].content` 支持字符串或数组（`{"type":"text","text":"..."}`、`{"type":"image_url","image_url":{"url":"..."}}`，兼容 `{"type":"image","url":"..."}`）。图像 URL 支持 base64 `data:` URL、本地文件路径或 `file://` 路径（PNG/JPEG），不支持远程 `http(s)://` 图片地址。

## SystemOne 概率决策接口（`POST /v1/systemone`）

冻结 Qwen4-35B-A3B 主干只做一次 prefill，取 prompt 末尾 token（`[decision]:` 之后最后一个 token）经过 LM head 前的 2048 维 hidden state，过 CPU 线性头 `W [num_slots, 2048]` + `bias [num_slots]`，不调用 248,320 词表的 LM head、不进入 decode、不生成文本。激活槽位上的 logits 除以题型温度 `T` 后做 masked softmax。

启动时指定决策头根目录（每个子目录是一个命名头，**目录名即请求中的 `model` 名称**）：

```bash
niq serve -m models/qwen4-35b-a3b  # 自动加载 models/qwen4-35b-a3b/decision-heads
```

头目录格式：

- `<根目录>/<头名>/head.safetensors`：标准 safetensors，含 BF16 `weight`（形状 `[num_slots, 2048]`）与 BF16 `bias`（形状 `[num_slots]`）。
- `<根目录>/<头名>/config.json`：
  ```json
  {
    "format_version": 1,
    "num_slots": 64,
    "hidden_size": 2048,
    "temperatures": {"noul": 1.0, "choice": 1.0, "score": 1.0},
    "model_fingerprint": "<可选：绑定 niq 模型目录 config+index 的 SHA256，空串不绑定>",
    "base_model": "Qwen/Qwen4-35B-A3B"
  }
  ```
  当 `--decision-head-dir` 显式传入但目录不存在、为空、头文件损坏、维度/温度不合法或 `model_fingerprint` 非空且与当前模型不符时，`serve` 启动直接报错退出。未指定 `--decision-head-dir` 时会自动探测 `<模型目录>/decision-heads` 子目录：存在即自动加载，不存在则不启用决策头（此时调用 `/v1/systemone` 返回 HTTP 503）。

### 槽位与题型规则

- `noul`：固定槽位 `0 = false`、`1 = true`，激活槽 `[0, 1]`。prompt 中选项按 `true` 描述、`false` 描述顺序渲染（与训练集一致）；`criteria` 可省略，默认 `true="Yes"`、`false="No"`。返回 `{"type":"noul","noul": p_true}`（无 `confidence`）。
- `choice`：`criteria` 为选项键到描述的 map，槽位 `k` = JSON 请求中 `criteria` 的第 `k` 个键（按插入顺序保留，不排序），选项数须满足 `2 ≤ K ≤ num_slots`。prompt 中只输出位置字母 `A. 描述`（超过 26 个时按数据集规则为 `X26`、`X27`…）。返回 `{"type":"choice","choice":...,"probabilities":{...},"confidence":...}`，其中 `confidence = (p_max - 1/n) / (1 - 1/n)`。
- `score`：`criteria` 为有序等级描述数组，槽位 `i` 对应第 `i` 级，等级数须满足 `2 ≤ L ≤ 10`。返回 `{"type":"score","score":Σ i·p_i,"confidence":...,"legend":{...},"probabilities":{...}}`，`confidence` 按等级距离加权 MAD 公式计算。
- `state`：字符串原样使用；对象/数组按 `json.dumps(obj, ensure_ascii=False)` 等价格式（键保持插入顺序、分隔符 `", "` / `": "`）转成文本。`instructions` 同理。
- 请求体编码：支持标准 `application/json`、官方 SDK 默认的 `Content-Encoding: zstd` 压缩 JSON 请求，以及 `multipart/form-data`（`name="request"` 的 JSON 部件 + 各二进制图片部件，JSON 内 `assets.<key>.part` 引用对应部件名，与官方 `typesafe_sdk` 默认行为完全一致）。官方 Python `TypeSafeClient` 无需额外参数即可直接调用本接口（`base_url` 指向服务根地址，如 `http://127.0.0.1:8091`）。请求体大小上限 32 MiB。
- 图像输入支持以下方式：
  1. 官方 `assets` 字段：`{"type":"image","format":"jpg","data_base64":"..."}`（`TypeSafe-Danger-Zone-Images` 头可带可不带，本地服务不强制）。图像按 `assets` 插入顺序排在 prompt 的 `[state]` 起始处；`state` 对象中值恰好等于某个 asset 键的引用字段会被剔除（自动还原 `{"context": ..., "image_0": ref}` 包装；若剔除后对象为空则 `state` 文本视为 `""`）。
  2. 官方 `assets` 的 multipart `part` 引用（见上条 multipart 说明，`data_base64` 与 `part` 二选一，`part` 优先）。
  3. niq 扩展字段 `images`：`["<本地路径 / file:// / data:image/...;base64,...>"]`，按数组顺序作为图像列表（与数据集 `images` 字段语义一致）。若同时传入两种字段，`images` 排在 `assets` 之前。不支持远程 `http(s)://` 图片。
- 请求示例与响应示例：

```bash
curl http://127.0.0.1:8091/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "systemone-general",
    "state": "用户被重复扣款，情绪激动并要求立即退款。",
    "questions": {
      "billing": {"type": "noul", "instructions": "是否与账单扣费有关？"},
      "route": {"type": "choice", "instructions": "应转给哪个部门？", "criteria": {"billing": "账务退款组", "tech": "技术支持组", "none": "无需转交"}},
      "urgency": {"type": "score", "instructions": "紧急程度如何？", "criteria": ["低", "中", "高"]}
    }
  }'
```

```json
{
  "model": "systemone-general",
  "answers": {
    "billing": {"type": "noul", "noul": 0.97},
    "route": {"type": "choice", "choice": "billing", "confidence": 0.9, "probabilities": {"billing": 0.94, "tech": 0.04, "none": 0.02}},
    "urgency": {"type": "score", "score": 1.86, "confidence": 0.78, "legend": {"0": "低", "1": "中", "2": "高"}, "probabilities": {"0": 0.02, "1": 0.1, "2": 0.88}}
  },
  "usage": {"input_tokens": 310, "output_tokens": 0},
  "request_id": "req-0000000000000001"
}
```

- **长上下文 `state` 前缀固化复用**（需 `--kv-cache-gb > 0` 开启 SSD 快照，默认 32GB 已开启）：
  - `build_prompt` 的前缀固定为 `[state]\n...\n[/state]`，问题部分从 `\n[question]` 开始。某 `state` 的第一道题冷 prefill 时会先把 `[state]...[/state]` 这一段精确前缀向下取 64 对齐得到 `P`（`P >= 64` 且小于整题长度才启用；因引擎 prefill 块边界需 64 对齐，取整后与整题连续分块逐位一致），写成一个 `kind=0` 全量快照（含真实 `last_logits`；同 key 自动去重），然后接着 prefill 本题后缀。
  - 后续同一 `state` 的问题通过现有快照前缀匹配恢复这 `P` 个 token 的 KV/GDN 状态，**只 prefill 各自的 `[question]...` 后缀**。同一请求内多道题并发到达时，尚未保存前缀快照的首题会优先占槽 prefill，共享同一 `state` 前缀的其余题暂候其前缀快照落盘（不阻塞其它 `state` 任务），随后一起命中快照并行跑后缀；决策任务只命中长度 `< prompt_len` 且为 64 倍数的快照。
  - 决策任务完成时仍不写整题快照（`last_logits` 缺省避免干扰文本生成精确命中）；决策只利用已有快照的部分前缀（严格 `m.token_len < prompt_len`），在途任务通过 `Arc` 持有发起时的线性头引用，热重载不会改变在途任务使用的权重。
- `POST /v1/systemone/reload`（请求体可为 `{}`）会在线程调度间隙重新读取 `--decision-head-dir` 下全部头子目录并原子替换内存头列表与 `model` 名称映射，返回 `{"reloaded": ["systemone-general", ...]}`；若新文件形状/温度/指纹校验失败，返回 400 且**保留旧头继续服务**。
- **可选数据飞轮记录**：`niq serve` 加 `--decision-log-dir <目录>`（默认不开启、零记录开销）后，每个成功完成的决策子问题会被异步记录到该目录：
  - `seg_XXXXXX.bin` + `seg_XXXXXX.jsonl`：每 64 条（或空闲 2 秒）原子成段落盘。`.bin` 存每题当时的 `last_hidden`（2048 个 f32 = 8KB/条），`.jsonl` 每行包含与数据集相同的 `sample_id/state_id/q_type/state/images/instructions/criteria/gold/meta` 字段（`images` 指向日志目录下 `images/` 中按 SHA-256 去重保存的原图），外加 `pred_gold/pred_probs/confidence/top_prob/model_fingerprint/head/ts/h_finite/h_row`。`gold` 初始填模型预测标签，人工确认/修正后覆盖。
  - 原始分段文件只写一次不改；人工标注单独追加到 `annotations.jsonl`（同一 `sample_id` 最后一条生效），支持 `accept` / `correct` / `reject`（用法见 `docs/development.md`「数据飞轮闭环」）。
  - `/metrics` 新增 `flywheel_written_total`、`flywheel_log_errors`、`flywheel_log_dropped` 三个字段；写盘失败或队列满不会静默（分别累加计数并打 error 日志，绝不阻塞推理）。
- 错误返回：`model` 不存在、`questions` 为空（或 >256 个）、题型不支持（含 `box`）、选项/等级数量越界、base64/图像损坏、prompt 超上下文上限均返回 HTTP 400；未配置决策头返回 HTTP 503；鉴权失败返回 401。

## 工具调用（Function Calling）

`/v1/chat/completions` 支持 OpenAI 风格的函数工具：

- **请求参数**：`tools` 接受标准 `[{"type":"function","function":{"name":"...","description":"...","parameters":{...}}}]`，也兼容裸函数 schema 字典；`tool_choice` 支持 `"auto"`（默认，模型自行决定是否调用）、`"none"`（不向模板注入工具，也不解析工具输出）、`"required"`（强制至少调用一个工具，非流式与流式均生效）以及 `{"type":"function","function":{"name":"函数名"}}`（强制只调用指定函数一次）。`required` 与指定函数通过在提示末尾预填 `<tool_call>`（或 `<function=函数名>`）前缀实现模型级强制调用；若开启思考会立即闭合空思考块直接生成参数。当强制调用时 `tools` 为空、函数名不在 `tools` 中或 `tool_choice` 取值非法时返回 HTTP 400。`parallel_tool_calls` 等未声明字段会被忽略，`auto` 下模型本身支持一次生成多个工具调用。
- **非流式响应**：调用工具时 `message.tool_calls` 形如 `[{"id":"call_...","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"杭州\"}"}}]`，参数值按工具 schema 中的 `type` 转换（`string` 保留原始字符串，其余优先解析为 JSON 数字/布尔/数组/对象），`arguments` 为紧凑 JSON 字符串；`message.content` 为工具块前的正文（无正文时为 `null`），`finish_reason` 为 `"tool_calls"`。若生成在工具块中途被长度截断，则不输出该不完整调用并保留 `"length"`。
- **流式响应**：工具调用通过 `delta.tool_calls` 下发，每项包含 `index`、`id`（该调用首帧）、`type`（首帧）与 `function`（`name` 与 `arguments`）。当前实现将每个完整调用合并为一个增量帧下发完整参数 JSON 串，客户端按 `index` 拼接 `arguments` 即可；`finish_reason` 同样为 `"tool_calls"`，工具标记本身不会出现在 `delta.content` 中。
- **多轮工具结果回传**：assistant 历史消息中的 `function.arguments` 支持 OpenAI 标准 JSON 字符串（服务端反序列化为对象）或 JSON 对象；工具结果消息使用 `{"role":"tool","tool_call_id":"call_...","content":"..."}`，服务端按最近一次 assistant `tool_calls` 的编号顺序排列工具结果（无法匹配编号时保持原顺序）。

示例：

```bash
curl http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "查一下杭州明天的天气"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }]
  }'
```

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
| `--decision-head-dir` | 自动探测 `<模型目录>/decision-heads` | SystemOne 决策头根目录（子目录名作为 `model` 名） |
| `--decision-log-dir` | 未开启 | 决策飞轮记录目录（记录 hidden、图像与预测元数据，配合人工复核离线重训） |

## 前缀缓存与多模态复用

纯文本与多模态请求都支持跨请求前缀复用：
- **精确重发**：命中整个 prompt 快照，跳过 prefill（`last_prefill_ms` 为 0）。
- **共享前缀 + 不同后缀 / 多轮追加**：命中块边界轻量检查点（复用 ≤ 公共前缀的 64 对齐块边界）或更短的全量快照；轻量检查点的 KV 页若已被显存池逐出则跳过，改试其它快照或冷 prefill。
- **多模态一致性**：除 token 前缀一致外，还要求对应范围的 `mRoPE` 三维位置与图像特征行摘要一致，不同图片即使 token IDs 完全相同也不会命中。同一图像的 `ViT` 特征另有内存缓存。
- **同槽位驻留延续**：槽位空闲时暂留循环状态与 KV 页，后续纯文本请求严格延续该槽位历史时直接零拷贝续写。

`/metrics` 主要字段：`active_requests`（在途请求数）、`decode_batch`（当前解码批大小）、`last_prefill_ms`、`last_cached_prefix_tokens`（最近完成请求的复用 token 数）、`gpu_hit_tokens` / `ssd_hit_tokens`（由 GPU 热页 / SSD 恢复的累计前缀 token 数）、`ssd_cache_entries`（当前 SSD 快照索引条目数）。`last_*` 字段在每次请求完成时更新（流式与非流式一致）。
