# nihility-iq

纯 Rust Level Zero（直接动态加载 `libze_loader`，不链接 `libsycl`、无 C++ 桥接动态库、无 GGUF 依赖）+ 内置 DG2 XMX/ESIMD 预编译原生内核（`.zebin`）实现的 Qwen4-35B-A3B 本地推理引擎，面向 Intel Arc A770（DG2）显卡，支持 Linux 与 Windows 宿主机。

## 架构

- `crates/ze`（`nihility-iq-ze`）：通用 Level Zero 安全 RAII 封装。负责动态加载 `libze_loader`、本地运行时目录自动发现与依赖预加载、设备/主机 USM 缓冲、命令列表/队列、事件、原生模块与内核启动、跨平台文件定位读（`read_at_exact`）。这也是仓库唯一包含 `unsafe` 的 crate。
- `crates/kernels`（`nihility-iq-kernels`）：按模型族封装的预编译原生内核资产与算子启动函数。当前包含 `qwen4` 模块（资产位于 `crates/kernels/assets/qwen4/`，通过 `include_bytes!` 内嵌进二进制），后续新增模型可在该 crate 下新增子模块。构建期导出工具在 `tools/ze_kernels/`。
- `crates/engine`：标准 `safetensors` 分片读取（`st.rs`）、标准 HF `config.json` / `tokenizer.json` 解析、Qwen4 混合架构前向（GDN 线性注意力、QSA 稀疏注意力、Hyper-Connections、PLE n-gram、256 选 8 MoE 与共享专家）、全量常驻 USM 的 INT6 专家缓存、decode 预录命令列表与事件流水线、采样、高层 `Engine`。
- `apps/iq`：`niq` 命令行与 OpenAI 兼容 HTTP/SSE 服务，以及 `niq runtime download` 运行时获取工具。

## 模型文件布局（纯标准文件，无 GGUF、无自定义打包容器）

模型放在仓库 `models/` 目录下（已在 `.gitignore` 中排除），例如 `models/qwen4-35b-a3b/`：

```text
models/qwen4-35b-a3b/
├── config.json                        # 标准 HF config（读取 text_config）
├── generation_config.json             # 标准 HF 生成配置
├── tokenizer.json                     # 标准 HF BPE tokenizer.json
├── tokenizer_config.json              # 标准 HF tokenizer_config（提供 eos/pad token）
├── vocab.json / merges.txt             # 标准 BPE 原始文件（附带保留）
├── chat_template.jinja                # 标准 HF chat 模板（附带保留）
├── preprocessor_config.json           # 官方图像预处理配置（尺寸范围/patch/mean/std）
├── model.safetensors.index.json       # 标准 safetensors 索引（weight_map -> 分片文件名，共 34 个分片）
└── model-00001-of-00033.safetensors   # 文本 safetensors 分片（另含独立视觉分片 model-visual.safetensors）
```

分片内张量全部为合法标准 `safetensors` 条目（任何标准 safetensors 读取器均可打开）：

- **非专家主干与 `lm_head`**：官方原始 `BF16` 张量（及少量 `I64` 的 PLE 哈希元数据张量），张量名与官方一致。
- **路由专家（`int6_slab`）**：每层一个 `U8` 张量 `model.language_model.layers.{l}.mlp.experts.int6_slab`，形状 `[256, 2457600]`。每专家占一个固定宽度 `2,457,600` 字节的 slab：
  - `gate_up` 6-bit 对称量化权重（每 4 个权重打包成 3 字节小端 24-bit，偏置 +32）：`1,572,864` 字节；
  - `gate_up` 分组 BF16 scale（每 64 个权重一个 scale，`1024 × 32`）：`65,536` 字节；
  - `down` 6-bit 打包权重（`2048 × 512`）：`786,432` 字节；
  - `down` BF16 scale（`2048 × 8`）：`32,768` 字节。
- **视觉塔（`model-visual.safetensors`）**：333 个官方 `model.visual.*` 原始 `BF16` 张量（27 层 ViT、patch embed、位置嵌入表与 merger），文件名独立、同样登记在标准索引中。
- **PLE n-gram 嵌入（行级 INT8）**：`<ple前缀>ngram_embedding.shard_{i}.int8` 为 `U8` 张量，形状 `[rows, 130]`，每行 128 个 `int8` 权重 + 2 字节小端 `BF16` scale。

## 精度与驻留策略

- **非专家主干、`lm_head`、PLE 投影/norm/conv、视觉塔**：官方原始 `BF16` 常驻显存；KV cache 为 `BF16`，GDN 循环状态为 `F32`。
- **专家精度对比（group-64 高斯权重实测相对 RMS 误差）**：BNB NF4 约 **9.2%**，本引擎 INT6 group-64 约 **2.43%**（误差约为 NF4 的四分之一），行级 INT8 PLE 约 **0.45% 最大相对误差**。
- **专家全量 USM 常驻**：全部 40 层 INT6 slab（共约 **25.17 GB**）在加载时一次性并行读入锁定的 USM 固定主机内存，之后 prefill 与 decode 的专家 DMA 均直接从 USM 发出，运行期不再从 SSD 读取专家。相比全量 INT8（33.23 GB，超过 32 GB 物理内存导致 SSD 反复换读），25.17 GB 可稳定驻留内存并与 OS 共存。
- **显存预算与多驻留**：安全总显存预算 14.6 GB（默认 `--ctx 40960` 40k 上下文以压缩 KV 预分配、扩大专家槽空间），每层预留常驻 INT6 热点专家槽（含视觉塔权重常驻显存时为 59 槽/层），prefill 未命中专家按波次 DMA 到显存 arena 反量化后用 XMX BF16 分组 GEMM 计算；decode 使用预录命令列表与事件流水线，未命中槽由独立 copy queue 从 USM 直接 DMA 补槽。不支持多请求并发（单会话串行）。

## 实测性能与正确性（Arc A770 16GB + 32GB 内存）

| 场景（默认 `--ctx 40960`） | Prefill 吞吐 | Decode 吞吐 | 备注 |
|---|---|---|---|
| `niq bench --pp 8192 --tg 64` | 2,668 tok/s（3.07 s） | 27.3 tok/s | 59 专家槽/层 |
| `niq bench --pp 32768 --tg 64` | 2,658 tok/s（12.33 s） | 27.4 tok/s | 59 专家槽/层 |
| `niq bench --pp 39316 --tg 64` | 2,583 tok/s（15.22 s） | 26.8 tok/s | 39,316 目标场景输入长度 |

- **真实非重复文本 prefill**：经 `serve` `/metrics` 实测 32k / 39.3k 非周期混合文本全量 prefill 约 **2,275–2,300 tok/s**。
- **长上下文确定性与正确性**：命令列表屏障统一使用 `zeCommandListAppendMemoryRangesBarrier` 保证跨内核与 DMA 的全局内存可见性；稀疏 QSA 的 prefill top-k 采用确定性前缀和压缩替代原子抢占，使 32k prefill 多次运行 logits **逐位一致（`max_diff = 0`）**，同位置 prefill 与 decode logits 余弦相似度约 **0.9996**。经 HTTP 实测 32,039 与 39,339 token 提示下“首次全量 prefill → 换提示 → 再次全量 prefill”输出**字节级完全一致**，且开头“大海捞针”口令检索全部命中。
- **内核覆盖**：内嵌 56 个 DG2 原生内核（含 HC 低行数变体 `hc_down_r1..4`/`hc_up_r1..4` 与 5 个视觉编码内核），打包时全部经 Level Zero 加载校验，`max_spill = 0`。
- **图像输入验证**：使用 27 层 ViT + merger 原生 L0 前向与 interleaved mRoPE（prefill 逐 token `(t,h,w)` 三维位置、decode 经 `GraphControl.reserved0` 偏移），已实测单图/多图识别与中文截图 OCR（逐字及标点全对）、默认思考模式理解问答、OpenAI `image_url` base64 非流式与 SSE 流式以及图像/纯文本会话交替。

## 构建

Rust 构建不需要 oneAPI/icpx（原生内核已预编译内嵌）：

```bash
cargo build --release --workspace
```

如需修改/重导出 DG2 内核（仅构建期，需要 oneAPI DPC++ 编译器、Aurex 源码与本机 GPU）：

```bash
export ONEAPI_ROOT=/path/to/oneapi-root
export AUREX_DIR=/path/to/Aurex
export AUREX_BUILD=/path/to/aurex-aot-build   # 含 dg2 AOT 的 libaurex.a
export WORK=/path/to/work-dir
bash tools/ze_kernels/build_and_capture.sh
python3 tools/ze_kernels/pack_kernels.py
```

## 运行时准备（无需 root）

`niq runtime download` 从 Intel 官方 GitHub Releases 下载配套版本的 `level-zero` loader、`compute-runtime` UMD/gmmlib 与 `intel-graphics-compiler` 的 `.deb`，做 SHA-256 校验后本地解包（纯 Rust 解 `ar` + `tar` 解压，不跑 postinst、不需要 root）到目标目录（默认 `<可执行文件所在目录>/runtime`）：

```bash
./target/release/niq runtime download
./target/release/niq runtime download --dir ./ze_runtime --proxy http://127.0.0.1:1080
```

- Linux：安装后包含 8 个用户态 `.so`，放在 `<可执行文件>/runtime/` 时启动自动加载（无需环境变量），自定义目录用 `NIQ_RUNTIME_DIR` 指定；内核态驱动（`i915`/`xe` 与 GuC/HuC 固件）由操作系统内核提供。
- Windows：下载官方 `level-zero-win-sdk` 提取 `ze_loader.dll`，UMD 由已安装的 Intel 显卡驱动提供。

## 权重准备与转换

需要 Python 3 和 `numpy`（仅转换脚本依赖，推理运行不需要 Python）。转换脚本 `tools/weights/prepare_native_model.py` 从官方 `Qwen/Qwen4-35B-A3B` 下载标准 `config.json`/`tokenizer.json`（取官方 `tokenizer-compat/` 下的标准 BPE 文件）与 safetensors 张量，流式量化为专家 INT6 与 PLE 行级 INT8，写成标准 safetensors 分片并最后原子写出 `model.safetensors.index.json`：

```bash
# 全量生成（默认直连 ModelScope；HF 源需 --source huggingface --proxy ...）
python3 tools/weights/prepare_native_model.py --out models/qwen4-35b-a3b --source modelscope --workers 24

# 已生成目录上仅重生成专家 INT6 分片（复用非专家与 PLE 分片，支持任务级断点续传）
python3 tools/weights/prepare_native_model.py --out models/qwen4-35b-a3b --only-experts --workers 24

# 在已有模型目录上补充官方 BF16 视觉塔分片 model-visual.safetensors（并下载 preprocessor_config.json）
python3 tools/weights/prepare_native_model.py --out models/qwen4-35b-a3b --only-vision --workers 16
```

模型目录通过 `-m / --model <目录>` 指定（默认值 `models/qwen4-35b-a3b`），引擎检查目录中的 `config.json`、`tokenizer.json` 与 `model.safetensors.index.json`，**不再接受 GGUF 文件**。

## 使用

默认模型目录为 `models/qwen4-35b-a3b`，默认上下文为 `--ctx 40960`（40k；需要更长上下文可显式传 `--ctx 43008` 或 `--ctx 65536`）。运行前确认 Level Zero 运行时就绪（系统已安装或已放入 `target/release/runtime/`）。

```bash
# 查看 Level Zero 设备与模型元信息
./target/release/niq inspect -m models/qwen4-35b-a3b

# 单次对话（贪心、关闭思考）
./target/release/niq chat --no-think --greedy -p "你好，请介绍一下你自己" -n 128

# 图像对话（--image/-i 可重复传多张；支持思考模式与 --no-think）
./target/release/niq chat --image /path/to/photo.png --greedy -p "图中写了什么？简单描述图片" -n 256

# 交互式对话（看到 用户> 后输入问题回车；/exit 退出、/reset 清空、/stats 看位置）
./target/release/niq chat --no-think

# 吞吐基准
./target/release/niq bench --pp 8192 --tg 64
./target/release/niq bench --pp 32768 --tg 64

# OpenAI 兼容 HTTP/SSE 服务（默认 127.0.0.1:8091）
./target/release/niq serve --port 8091 --model-id qwen4-35b-a3b
```

服务接口：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（支持 `stream`、`enable_thinking`/`reasoning_effort`）、`POST /v1/completions`、`GET /metrics`。通过 `--api-key` 或环境变量 `NIQ_API_KEY` 开启 Bearer 认证。

`/v1/chat/completions` 的 `messages[].content` 支持 OpenAI 多模态数组：文本 `{"type":"text","text":"..."}` 与图像 `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`（也兼容扁平 `{"type":"image","url":"..."}`）。图片来源支持 base64 `data:` URL、本地文件路径或 `file://` 路径；远程 `http(s)://` 图片 URL 暂不支持，请先下载到本地或转成 base64 `data:` URL。图像解码支持 PNG/JPEG。

## 范围说明

当前版本支持 Qwen4-35B-A3B 文本与图像（多图）推理，单会话串行，尚未接入视频编码输入与 MTP/DFlash 投机解码。开发约定见 `AGENTS.md`（单 `.rs` 文件 ≤500 行、禁 `unwrap`/`panic`/`mod.rs`、OS `cfg` 与 `unsafe` 白名单、`models/` 目录不入库等）。

## 参考与许可证

本项目采用 [MIT 许可证](LICENSE)。

- 内核与算子 ABI 参考 Aurex 内核库，热点专家表与异构调度思路参考 [Aila](https://github.com/Blackwood416/Aila)。第三方许可证文本附于 `licenses/`（`Aila-LICENSE`、`Aurex-LICENSE`）。
