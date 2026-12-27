# nihility-iq

纯 Rust Level Zero 本地推理引擎，面向 Intel Arc A770（DG2）显卡，运行 Qwen4-35B-A3B 文本与多图推理，支持 Linux 与 Windows。直接动态加载 `libze_loader`（无 `libsycl`、无 C++ 桥接库、无 GGUF），内置预编译 DG2 XMX/ESIMD 原生内核，日常构建只需要 Rust 工具链。

## 特性

- **原生性能**：INT6 group-64 专家常驻 USM 主机内存（约 25.17 GB）+ BF16 主干常驻显存（16 GB 显卡可跑），DG2 XMX 加速矩阵运算。
- **并发连续批处理与 KV 复用**：`--max-batch`（默认 4）路批解码与分块 prefill 交错；共享分页 KV 池 + GPU 热页 / SSD KV+GDN 快照两级前缀复用（`serve` 默认 32GB SSD 预算）。A770 实测单流 8k prefill 约 2,729 tok/s、decode 约 37.5 tok/s，4 路并发聚合 decode 约 85 tok/s。
- **长上下文与确定性**：默认 40k 上下文，32k 非重复文本重复全量 prefill 贪心输出逐字节一致。
- **多模态与 OpenAI 兼容**：支持单图/多图输入、图像特征与前缀缓存（按图像内容哈希防串缓存）与思考模式，提供兼容 OpenAI 的 HTTP/SSE 接口（支持 Bearer Token 鉴权、Function Calling 工具调用）。
- **词级 JSON Schema 约束与共享前缀**：`engine` 库支持 `EngineJobSpec.json_schema` 词级约束解码与跨决策/生成任务的 `state_prefix_len` 共享前缀快照复用。
- **SystemOne 概率决策**：冻结主干一次 prefill + 极轻 CPU 线性头输出 `noul`/`choice`/`score` 校准概率（兼容 TypeSafe `/v1/systemone` 接口格式），支持多命名头；模型目录内置 `decision-heads/` 子目录时 `serve` 默认自动加载（也可用 `--decision-head-dir` 显式覆盖）。

## 仓库结构

- `crates/ze`：Level Zero FFI 动态加载与安全 RAII 封装。
- `crates/kernels`：内嵌的 DG2 预编译内核资产与启动封装。
- `crates/engine`：分词、chat 模板、safetensors 读取、Qwen4 前向、专家缓存与采样。
- `apps/iq`：`niq` 命令行与 HTTP 服务。
- `tools/`：权重转换脚本与内核导出工具（仅开发/构建期使用）。

## 作为库使用与 crates 发布

三个内核 crate 均可独立打包发布到 crates.io（不依赖 HTTP 服务层，可在其它 Rust 程序中直接嵌入调用）：

- `nihility-iq-ze`：Level Zero 动态加载与安全 RAII 封装。
- `nihility-iq-kernels`：内嵌 DG2 预编译内核资产与算子启动封装。
- `nihility-iq-engine`：完整推理引擎库（`Engine::load` / `enqueue_job` / `DecisionHead` / `GrammarEnv` / `flywheel::FlywheelLogger`），外部程序通过 crate 依赖直接驱动模型前向、决策线性头、JSON Schema 约束生成与数据飞轮记录，前缀文本统一用 `decision::build_state_prefix_text` 构造并设置 `EngineJobSpec.state_prefix_len` 共享快照。

首次发布需按依赖顺序逐个执行（`--registry crates-io` 用于绕过本地镜像源替换，需本机已配置 crates.io 发布令牌）：

```bash
cargo publish -p nihility-iq-ze --registry crates-io
cargo publish -p nihility-iq-kernels --registry crates-io
cargo publish -p nihility-iq-engine --registry crates-io
```

上层 crate 打包校验要求下层 crate 已在 crates.io 可解析，因此在下层未发布前对上层直接执行 `cargo package`（含 verify）会因 registry 中找不到内部依赖而失败，按上述顺序依次发布即可。

## 快速开始

### 1. 获取 `niq`

- **下载预编译 Linux 版本**：从 [GitHub Releases](https://github.com/nihilityer/niq/releases) 下载最新 `niq-*-x86_64-unknown-linux-gnu.tar.gz`，解压后使用。
- **源码构建**（无需 oneAPI 或本机 GPU）：

  ```bash
  cargo build --release --workspace --locked
  # 产物位于 target/release/niq
  ```

### 2. 准备 Level Zero 运行时

如果系统未安装 Intel compute-runtime，可免 root 一键下载到可执行文件旁的 `runtime/` 目录：

```bash
./target/release/niq runtime download
```

### 3. 准备模型权重

使用内置命令下载已转换好的权重（约 52.5 GB，Apache-2.0）到默认目录 `models/qwen4-35b-a3b`，纯 Rust 下载器不依赖 `curl`，支持断点续传和 SHA-256 校验：

```bash
# ModelScope（默认源，国内直连）
./target/release/niq model download

# HuggingFace 官方站（可指定代理）或 hf-mirror 镜像站
./target/release/niq model download --source huggingface --proxy http://127.0.0.1:1080
./target/release/niq model download --source hf-mirror
```

模型同时镜像在 [HuggingFace](https://huggingface.co/nihilityer/Qwen4-35B-A3B-int6) 与 [ModelScope](https://www.modelscope.cn/models/nihilityers/Qwen4-35B-A3B-int6)。镜像站自定义、代理环境变量、断点续传与自行转换脚本详见 [docs/model-format.md](docs/model-format.md)。

### 4. 运行

```bash
NIQ=./target/release/niq

# 查看 GPU 与模型元信息
$NIQ inspect

# 文本对话（关闭思考、贪心采样）
$NIQ chat --no-think --greedy -p "你好，请介绍一下你自己" -n 128

# 图像对话（--image 可传多张）
$NIQ chat --image photo.png --greedy -p "图中写了什么？" -n 256

# 启动 OpenAI 兼容 HTTP 服务（默认 127.0.0.1:8091）
$NIQ serve --port 8091 --model-id qwen4-35b-a3b
# 可选：--max-batch 4 --prefill-chunk 4096 --kv-cache-gb 32 --api-key <TOKEN>（--kv-cache-gb 0 关闭 SSD KV 快照）

# 并发批吞吐基准（--batch 1..4）
$NIQ bench --pp 4096 --tg 256 --batch 4
```

服务提供 `GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（含流式与多模态）、`POST /v1/completions`、可选的 `POST /v1/systemone` 决策接口、`GET /metrics`；可用 `--api-key` 或 `NIQ_API_KEY` 开启 Bearer 认证。详见 [docs/api.md](docs/api.md)。

## 技术文档

- [架构与显存驻留策略](docs/architecture.md)
- [模型格式与权重准备](docs/model-format.md)
- [实测性能与正确性](docs/performance.md)
- [HTTP 接口与图像输入](docs/api.md)
- [开发与内核重导出](docs/development.md)

## 许可证

- 引擎代码采用 [MIT 许可证](LICENSE)。内核与调度思路参考 Aurex / [Aila](https://github.com/Blackwood416/Aila)，第三方许可证文本见 `licenses/`。
- 转换后的模型权重派生自 `Qwen/Qwen4-35B-A3B`，遵循其 **Apache-2.0** 许可证。
