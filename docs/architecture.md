# 架构与显存驻留策略

## Crate 划分

- `crates/ze`（`nihility-iq-ze`）：通用 Level Zero 安全 RAII 封装。负责动态加载 `libze_loader`（不链接 `libsycl`、无 C++ 桥接动态库）、本地运行时目录自动发现与依赖预加载、设备/主机 USM 缓冲、命令列表/队列、事件、原生模块与内核启动、跨平台文件定位读（`read_at_exact`）。这也是仓库唯一包含 `unsafe` 的 crate。
- `crates/kernels`（`nihility-iq-kernels`）：按模型族封装的预编译原生内核资产与算子启动函数。当前包含 `qwen4` 模块（资产位于 `crates/kernels/assets/qwen4/`，通过 `include_bytes!` 内嵌进二进制），后续新增模型可在该 crate 下新增子模块。构建期导出工具在 `tools/ze_kernels/`。
- `crates/engine`（`nihility-iq-engine`）：标准 `safetensors` 分片读取（`st.rs`）、标准 HF `config.json` / `tokenizer.json` 解析、Qwen4 混合架构前向（GDN 线性注意力、QSA 稀疏注意力、Hyper-Connections、PLE n-gram、256 选 8 MoE 与共享专家）、全量常驻 USM 的 INT6 专家缓存、decode 预录命令列表与事件流水线、采样、高层 `Engine`。
- `apps/iq`（`nihility-iq`，二进制 `niq`）：命令行与 OpenAI 兼容 HTTP/SSE 服务，以及 `niq runtime download` 运行时获取工具。

## 精度与驻留策略

- **非专家主干、`lm_head`、PLE 投影/norm/conv、视觉塔**：官方原始 `BF16` 常驻显存；KV cache 为 `BF16`，GDN 循环状态为 `F32`。
- **专家精度对比（group-64 高斯权重实测相对 RMS 误差）**：BNB NF4 约 **9.2%**，本引擎 INT6 group-64 约 **2.43%**（误差约为 NF4 的四分之一），行级 INT8 PLE 约 **0.45% 最大相对误差**。
- **专家全量 USM 常驻**：全部 40 层 INT6 slab（共约 **25.17 GB**）在加载时一次性并行读入锁定的 USM 固定主机内存，之后 prefill 与 decode 的专家 DMA 均直接从 USM 发出，运行期不再从 SSD 读取专家。相比全量 INT8（33.23 GB，超过 32 GB 物理内存导致 SSD 反复换读），25.17 GB 可稳定驻留内存并与 OS 共存。
- **显存预算与多驻留**：安全总显存预算 14.6 GB（默认 `--ctx 40960` 40k 上下文以压缩 KV 预分配、扩大专家槽空间），每层预留常驻 INT6 热点专家槽（含视觉塔权重常驻显存时为 59 槽/层），prefill 未命中专家按波次 DMA 到显存 arena 反量化后用 XMX BF16 分组 GEMM 计算；decode 使用预录命令列表与事件流水线，未命中槽由独立 copy queue 从 USM 直接 DMA 补槽。不支持多请求并发（单会话串行）。

## 运行时加载细节

- **Linux**：`niq runtime download` 安装后包含 8 个用户态 `.so`，放在 `<可执行文件>/runtime/` 时启动自动加载（无需环境变量），自定义目录用 `NIQ_RUNTIME_DIR` 指定；内核态驱动（`i915`/`xe` 与 GuC/HuC 固件）由操作系统内核提供。运行时下载内部使用纯 Rust 解析 `ar` + `tar` 解包 `.deb`（不跑 postinst、不需要 root），并做 SHA-256 校验。
- **Windows**：下载官方 `level-zero-win-sdk` 提取 `ze_loader.dll`，UMD 由已安装的 Intel 显卡驱动提供。

## 当前范围

当前版本支持 Qwen4-35B-A3B 文本与图像（多图）推理，单会话串行，尚未接入视频编码输入与 MTP/DFlash 投机解码。开发约定见根目录 `AGENTS.md`。
