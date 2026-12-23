# nihility-iq

纯 Rust Level Zero（直接动态加载 `libze_loader`，无 `libsycl` 链接、无 C++ 桥接动态库）+ 内置 DG2 XMX/ESIMD 预编译原生内核（`.zebin`）实现的 Qwen4-35B-A3B 本地推理引擎，面向 Intel Arc A770（DG2）等显卡，支持 Linux 与 Windows 宿主机。

## 架构

- `crates/ze`（`nihility-iq-ze`）：通用 Level Zero 安全 RAII 封装。负责动态加载 `libze_loader`、本地运行时目录自动发现与依赖预加载、设备/主机 USM 缓冲、命令列表/队列、事件、原生模块与内核启动、跨平台文件定位读。
- `crates/kernels`（`nihility-iq-kernels`）：按模型族封装的预编译原生内核资产与算子启动函数。当前包含 `qwen4` 模块（资产位于 `crates/kernels/assets/qwen4/`，通过 `include_bytes!` 内嵌进二进制），后续新增模型可在该 crate 下新增子模块。构建期导出工具在 `tools/ze_kernels/`。
- `crates/engine`：Qwen4 混合架构前向（GDN 线性注意力、QSA 稀疏注意力、Hyper-Connections、PLE n-gram 嵌入、256 选 8 MoE 与共享专家）、热点专家缓存、decode 预录命令列表与事件流水线、分词与 chat 模板、采样、高层 `Engine`。
- `crates/gguf`：GGUF 解析（本引擎用 GGUF 提供分词器与模型超参；计算权重来自独立权重目录）。
- `apps/iq`：`niq` 命令行与 OpenAI 兼容 HTTP/SSE 服务，以及 `niq runtime download` 运行时获取工具。

## 精度配置

- **官方 BF16**：非专家主干（注意力/GDN、QSA、HC 混流、共享专家与路由层等）与 `lm_head`、PLE 投影/norm/conv。运行时不会把 GGUF 的 Q4_K 量化权重当计算权重。
- **BNB nested NF4**：256 个路由专家与 PLE n-gram 嵌入表；计算时反量化回 BF16 交给 XMX 矩阵核执行。
- **KV cache 为 BF16**，GDN 循环状态与卷积状态为 F32。

## 权重与显存策略

- 全部 40 层路由专家 NF4 slab（约 16.6 GB）常驻 USM 固定主机内存，避免大文件 mmap 缺页与 readahead 抖动。
- 显存按安全预算（默认约 14.6 GB，留出驱动/非缓冲开销避免超配换页）分配基础权重、64k KV 缓存、工作缓冲与每层常驻热点专家槽（预载热点表 + LRU 替换）。
- decode 使用预录闭合命令列表，按层事件驱动专家槽检查：命中时主机信号放行，未命中时由独立 copy queue 从 USM 常驻 slab DMA 补入槽位。
- prefill 按 8192 token 分块，路由专家聚合后在显存内反量化 NF4 权重并调用 XMX 分组 GEMM；PLE NF4 嵌入用多线程定位读（`pread`/`seek_read`）减少 SSD 随机小读放大。

## 构建

Rust 构建不需要 oneAPI/icpx（原生内核已预编译内嵌）：

```bash
cargo build --release --workspace
```

如需修改/重导出 DG2 内核（仅构建期，需要 oneAPI DPC++ 编译器、Aurex 源码与本机 GPU）：

```bash
# 要求 AUREX_BUILD 下已用 spir64_gen (device dg2) 编出 libaurex.a
export ONEAPI_ROOT=/path/to/oneapi-root   # 内含 opt/intel/oneapi/compiler/... 与 l0dev/include
export AUREX_DIR=/path/to/Aurex
export AUREX_BUILD=/path/to/aurex-aot-build
export WORK="$PWD/target/ze_kernels"
bash tools/ze_kernels/build_and_capture.sh
python3 tools/ze_kernels/pack_kernels.py   # 输出到 crates/kernels/assets/qwen4/
```

## 运行时准备（无需 root，不依赖系统安装 Level Zero 用户态库）

用户态 Level Zero 运行时包含 `libze_loader`、UMD（`libze_intel_gpu`）、GMML（`libigdgmm`）与 IGC 编译器相关库。内核态驱动仍由操作系统提供（Linux `i915`/`xe` 内核模块与 GuC/HuC 固件；Windows 由 Intel 显卡驱动提供）。

### Linux

使用内置子命令从 Intel 官方 GitHub Releases（按 `compute-runtime` release notes 中配套的 `level-zero` 与 `intel-graphics-compiler` 精确版本）下载 `.deb`，自动做 SHA-256 校验、本地解 `ar`/`tar` 提取 8 个 `.so`（不执行 postinst、不需要 root）：

```bash
# 默认安装到 <可执行文件所在目录>/runtime，niq 启动时自动发现并预加载依赖
./target/release/niq runtime download

# 也可指定目录与代理
./target/release/niq runtime download --dir ./ze_runtime --proxy http://127.0.0.1:1080
NIQ_RUNTIME_DIR=./ze_runtime ./target/release/niq inspect
```

若系统本身已正确安装 `libze_loader.so.1` 及配套驱动，也可直接运行而不下载。也可手动用 `NIQ_ZE_LOADER` 指定 loader 路径、`NIQ_RUNTIME_DIR` 指定运行时目录（支持目录根部或 `lib/` 子目录布局）。

### Windows

- `niq runtime download` 在 Windows 下会下载官方 `level-zero-win-sdk` 压缩包并提取 `ze_loader.dll` 到目标目录；GPU 用户态驱动（UMD）由已安装的 Intel 显卡驱动提供。
- 运行时同样内置 DG2 原生 `.zebin` 内核，运行不需要 `libsycl` 或 C++ 编译器。

## 权重准备

1. 准备一个 Qwen4-35B-A3B 的 GGUF 首分片（例如 Unsloth `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`），仅用于读取分词器与模型元数据。
2. 用脚本下载并组装计算权重目录（默认从 ModelScope 直连下载，速度快；也可选 HuggingFace）：

```bash
# 输出到 GGUF 同级 qwen4_l0_weights/ 目录时 niq 会自动找到（也可设 NIQ_WEIGHTS_DIR）
python3 tools/weights/prepare_weights.py \
    --out /path/to/models/qwen4_l0_weights \
    --source modelscope \
    --workers 16

# 使用 HuggingFace 并走代理：
python3 tools/weights/prepare_weights.py \
    --out /path/to/models/qwen4_l0_weights \
    --source huggingface \
    --proxy http://127.0.0.1:1080
```

脚本生成的目录包含：

- `dense_bf16.bin` + `weights_index.json`（官方 BF16 主干与 `lm_head`）
- `experts_nf4.bin`（BNB NF4 专家原始数据；首次启动模型会自动生成紧凑布局 `experts_compact.bin`）
- `ple_nf4/`（NF4 PLE 分片与量化映射）

目录查找优先级：`NIQ_WEIGHTS_DIR` 环境变量 > GGUF 同级 `qwen4_l0_weights/` > GGUF 所在目录本身。磁盘占用建议预留约 60 GB；主机内存建议 32 GB 以上（最好带充足 swap 或 64 GB）。

## 使用

默认最大上下文为 `--ctx 40960`（40k，足以覆盖约 39.3k 输入加短输出），此时每层专家缓存为 105 槽；如需更长上下文可显式传 `--ctx 43008` 或 `--ctx 65536`（后者每层 96 槽）。

```bash
MODEL=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf

# 查看 Level Zero 设备与模型元信息
./target/release/niq inspect -m "$MODEL"

# 单次对话（贪心、关闭思考）
./target/release/niq chat -m "$MODEL" --no-think --greedy -p "你好，请介绍一下你自己" -n 128

# 交互式对话（/exit 退出、/reset 清空、/stats 查看位置）
./target/release/niq chat -m "$MODEL"

# 吞吐基准
./target/release/niq bench -m "$MODEL" --pp 8192 --tg 64
./target/release/niq bench -m "$MODEL" --pp 32768 --tg 32

# OpenAI 兼容 HTTP/SSE 服务（默认 127.0.0.1:8091）
./target/release/niq serve -m "$MODEL" --port 8091 --model-id qwen4-35b-a3b
```

服务接口：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（支持 `stream`、`enable_thinking`/`reasoning_effort`）、`POST /v1/completions`、`GET /metrics`。通过 `--api-key` 或环境变量 `NIQ_API_KEY` 开启 Bearer 认证。

## 本机实测性能（Arc A770 16 GB，BF16 主干 + NF4 专家）

| 场景 | 本引擎 | 参考：Aila 公开数据（Qwen4-35B-A3B BNB NF4, A770） |
| --- | --- | --- |
| Prefill 8k（chunk=8192） | 2,790–2,890 tok/s（约 2.84–2.94 s） | 2,503 tok/s（3.05 s） |
| Prefill 32k（chunk=8192） | 2,690–2,700 tok/s（约 12.1–12.2 s） | — |
| Prefill 64k 边界（65,500 tok） | ~2,494 tok/s | — |
| Decode B1（贪心） | 纯 GPU 等待约 22 ms/step，端到端约 35–40 tok/s | 75.2 tok/s（使用 Q8 LM Head + HC W8A16 INT8 权重） |

说明：

- 贪心解码在 GPU 端用 `argmax_p1/p2` 内核直接求最大值索引并回传 4 字节 token id，连续多次对话输出逐字一致。
- QSA 在上下文超过约 2048 token 后进入稀疏块注意力；本实现已按 `ab_stride = block_topk + 4` 对齐写入与读取步长，并通过了长文针尖检索验证。
- 上表 8k 数值区间对应内置下载的 26.44 UMD 与系统 26.40 UMD 的实测波动；短提示对话 decode 约 32–48 tok/s。
- decode 与 Aila 的差距主要来自非专家主干精度（本引擎保持官方 BF16，每 token 读取约 4.6 GB 权重；Aila 使用 Q8 LM Head 与 W8A16 INT8 主干，权重读取量减半）。由于本场景优先 prefill，主干保留 BF16 以兼顾精度。

## 工作区结构与约定

仓库开发约定见 `AGENTS.md`（单文件不超过 500 行、禁止 `unwrap`/`panic`/`mod.rs`、OS `cfg` 只允许在 `crates/ze` 与运行时管理模块等）。

当前版本面向文本推理，尚未接入视觉编码器与 MTP/DFlash 投机解码；最大支持 64k 上下文。

## 参考与许可证

- 内核与算子 ABI 参考并导出自 [Aurex](https://github.com/Blackwood416/Aila) 生态的 Aurex 内核库，热点专家表与异构调度思路参考 [Aila](https://github.com/Blackwood416/Aila)。两者许可证文本已附于 `licenses/`（`Aila-LICENSE`、`Aurex-LICENSE`）。
- 本项目以仓库根许可证发布。
