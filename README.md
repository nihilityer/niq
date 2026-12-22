# nihility-iq

纯 Rust（`wgpu` + WGSL，无 C/C++ 推理内核）实现的 Qwen4-35B-A3B 本地推理引擎，参考 Aila 的显存热点专家缓存与主机内存异构调度思路，面向 Intel Arc A770（Linux + Vulkan ANV 驱动）。

## 特性

- 支持 `qwen4exp` 混合架构：GDN 线性注意力、QSA 稀疏注意力、Hyper-Connections、PLE n-gram 嵌入与 256 选 8 MoE（含共享专家）。
- 量化 GGUF 直接加载（本机实测 `Unsloth UD-Q4_K_XL` 双分片），非专家权重与 KV/GDN 状态常驻显存。
- 按层分区 LRU 显存热点专家槽缓存（直写槽位与合并批量专家 GEMV）+ 纯 CPU AVX2/FMA 冷专家计算，支持纯 CPU 策略。
- 长上下文批量预填充（默认 `--ctx 65536`）：量化分块 GEMM、GDN 块内持久递推扫描、GPU 索引池基数选择与 GQA 在线 softmax 稀疏注意力、按专家聚合的 CPU AVX2/FMA MoE。
- 字节级 BPE 分词、Qwen4 chat 模板与 thinking 开关/强度控制；多轮对话前缀状态快照复用。
- 交互式 CLI、OpenAI 兼容 HTTP/SSE 服务、客户端断开自动取消与 JSON 指标接口。

## 构建

```bash
cargo build --release --workspace
```

## 使用

默认模型路径示例：`models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`（分片 2 自动发现）。

```bash
# 查看 GPU 与模型信息
./target/release/niq inspect -m <模型首分片.gguf>

# 单次对话
./target/release/niq chat -m <模型首分片.gguf> --no-think -p "你好，请介绍一下你自己" -n 128

# 交互式对话（支持 /exit、/reset、/stats）
./target/release/niq chat -m <模型首分片.gguf>

# 启动 HTTP 服务（默认监听 127.0.0.1:8091）
./target/release/niq serve -m <模型首分片.gguf> --port 8091 --model-id qwen4-35b-a3b

# 吞吐基准
./target/release/niq bench -m <模型首分片.gguf> --pp 128 --tg 64
```

接口列表：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（支持 `stream`、`enable_thinking`/`reasoning_effort`）、`POST /v1/completions`、`GET /metrics`。通过 `--api-key` 或环境变量 `NIQ_API_KEY` 开启 Bearer 认证。

## 工作区结构

- `crates/gguf`：GGUF v3 mmap 解析、张量视图与量化反量化。
- `crates/engine`：分词、模板、wgpu 后端、模型前向、专家缓存、采样与高层 `Engine`。
- `apps/iq`：`niq` 可执行程序（`inspect` / `tokenize` / `chat` / `bench` / `serve`）。

## 范围说明

当前版本面向文本推理，尚未接入视觉编码器与 MTP/DFlash 投机解码。预填充采用分块批量前向（块长 1024），单 token decode 沿用已验证的逐 token 路径；最大支持 64k 上下文。
