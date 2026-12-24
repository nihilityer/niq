# 架构与显存驻留策略

## Crate 划分

- `crates/ze`（`nihility-iq-ze`）：通用 Level Zero 安全 RAII 封装。负责动态加载 `libze_loader`（不链接 `libsycl`、无 C++ 桥接动态库）、本地运行时目录自动发现与依赖预加载、设备/主机 USM 缓冲、命令列表/队列、事件、原生模块与内核启动、跨平台文件定位读（`read_at_exact`）。这也是仓库唯一包含 `unsafe` 的 crate。
- `crates/kernels`（`nihility-iq-kernels`）：按模型族封装的预编译原生内核资产与算子启动函数。当前包含 `qwen4` 模块（资产位于 `crates/kernels/assets/qwen4/`，通过 `include_bytes!` 内嵌进二进制），后续新增模型可在该 crate 下新增子模块。构建期导出工具在 `tools/ze_kernels/`。
- `crates/engine`（`nihility-iq-engine`）：标准 `safetensors` 分片读取（`st.rs`）、标准 HF `config.json` / `tokenizer.json` 解析、Qwen4 混合架构前向（GDN 线性注意力、QSA 稀疏注意力、Hyper-Connections、PLE n-gram、256 选 8 MoE 与共享专家）、全量常驻 USM 的 INT6 专家缓存、连续批调度、共享分页 KV 池、两级 KV 快照复用、采样与高层 `Engine`。
- `apps/iq`（`nihility-iq`，二进制 `niq`）：命令行与 OpenAI 兼容 HTTP/SSE 服务，以及 `niq runtime download` 运行时获取工具。

## 精度与驻留策略

- **非专家主干、`lm_head`、PLE 投影/norm/conv、视觉塔**：官方原始 `BF16` 常驻显存；KV cache 为 `BF16`，GDN 循环状态为 `F32`。
- **专家精度对比（group-64 高斯权重实测相对 RMS 误差）**：BNB NF4 约 **9.2%**，本引擎 INT6 group-64 约 **2.43%**（误差约为 NF4 的四分之一），行级 INT8 PLE 约 **0.45% 最大相对误差**。
- **专家全量 USM 常驻**：全部 40 层 INT6 slab（共约 **25.17 GB**）在加载时一次性并行读入锁定的 USM 固定主机内存，之后 prefill 与 decode 的专家 DMA 均直接从 USM 发出，运行期不再从 SSD 读取专家。
- **显存预算与专家槽数**：安全总显存预算 14.6 GB。专家槽数 = `min(--vram-expert-gb 预算槽数, 剩余安全预算槽数)`，因此取决于 KV 分页池大小与并发槽位数：CLI 单请求（`max_batch=1`、自动池约 1 个 `max_ctx`）实测约 **58 槽/层**；`serve` 默认（`max_batch=4`、自动共享池 2.5 GB）实测约 **41 槽/层**。启动期硬校验 `专家槽/层 >= max_batch * TOP_K`（默认 4 并发需 ≥32 槽/层，保证最坏情况下 4 行路由专家并集可同层驻留），不满足直接报错并提示调低 `--kv-pool-gb` 或 `--max-batch`。
- **专家计算与补槽**：prefill 未命中专家按波次 DMA 到显存 arena 反量化后用 XMX BF16 分组 GEMM 计算；decode 用预录组件命令列表拼接的动态句柄列表与事件流水线，每层路由 top-k 先写主机可见 `h_rids`，CPU 按当前批**所有活跃行的 top-k 并集**去重补槽（copy queue 从 USM DMA 到缓存槽，GPU `slots_ev` 事件同步后执行 INT6 路由专家 GEMV）。

## 连续批调度与分块 Prefill 交错

- **执行槽位（`max_batch` 1..=4，默认 4）**：每个并发在途请求绑定一个槽位，持有独立的 GDN 循环矩阵 `gdn_s`、卷积环 `gdn_cs`、槽位 `gdn_heads` 与 PLE 卷积环 `ple_conv`（每槽约 66 MB），循环状态随槽位独立更新，不同请求不互相覆盖。
- **槽位稠密前缀不变量**：调度器通过交换槽位内容（仅 66 MB 循环/卷积状态 D2D 拷贝与页表更新）维持“槽位 `0..B_decode-1` 恒为 Decode 请求、活跃槽位集合恒为 `0..B_used`”。这样所有按行预录命令列表绑定固定槽位指针即可跨任意 batch 组合复用，无需运行时重录命令列表。
- **分块 prefill 与 decode 交错**：调度器每轮先在 `Prefill` 槽位间轮询推进一个 `prefill_chunk` 预算的块，再对已就绪的 Decode 槽位执行一次大小为 `B_decode` 的 batch decode step。槽位耗尽时超出的 HTTP 请求在调度器 FIFO 队列中等待空槽，不阻塞其它正在解码的请求。
- **Batch decode 内核分工**：投影（`w_qkv`/`w_idx`/`w_lin`、`w_o`/`w_out`）、HC 混流与 MoE 共享专家/门控使用多行 GEMV 与 `hc_down_r1..4`/`hc_up_r1..4`/`moe_front_r1..4` 共享权重读取；GDN 递推、QSA KV/indexer/稀疏选择/SDPA、PLE 膨胀卷积与 INT6 路由专家 GEMV 在批内按行独立缓冲与各自槽位状态执行（MoE 按 gu/down/accum 阶段批量插屏障以消除行间无效同步）。

## 共享分页 KV 池（显存内）

- **页粒度与布局**：固定 **64 token/页**（4 的倍数，逻辑 4-token 压缩块永不跨物理页）。物理页号在全部 10 个 QSA 层间共享，K/V 按 `(kv_h * pool_tokens + phys_t)` 寻址，IK 按 `phys_t` 寻址，CK 按物理 4-token 块号 `phys_b4 = ptable[b>>4]*16 + (b&15)` 寻址。
- **池容量**：`--kv-pool-gb`（0 为自动）。每页跨 10 层 K/V/IK/CK 共 1,515,520 字节；自动模式下 `max_batch=1` 分配 `ceil(max_ctx/64)+1` 页（与旧单会话预分配占用相当），`max_batch>1` 默认约 2.5 GB（约 1650 页、10.5 万 token 池容量）。启动校验池页数 ≥ `ceil(max_ctx/64) + max_batch`。
- **引用计数与 COW**：物理页带 CPU 引用计数；完整页写满后不再被该序列改写，可直接共享引用。尾部不满页在追加写入前检查引用计数，若与其它请求/缓存共享则先分配私有物理页并做 D2D COW 拷贝再写。
- **GPU 热页缓存**：完整 64-token 页按其前缀链哈希（SHA-256 链 digest）登记到内容寻址缓存并持有 1 份缓存引用。池页紧张时只回收 `refcount == 1`（仅缓存引用、无活跃序列引用）的页，绝不驱逐活跃序列正在使用的物理页。

## SSD KV+GDN 快照缓存（默认 `serve` 开启）

- **为什么必须连同 GDN/PLE 一起存**：本模型 30 层 GDN 的循环状态 `gdn_s` 不能由 QSA KV 重建；恢复前缀时必须同时恢复该前缀位置处的 `gdn_s`、卷积环 `gdn_cs`、PLE 卷积环与 `gdn_heads` 对应的逻辑位置，以及与 `tokens` 严格对齐的末尾 `last_logits`。
- **快照文件内容**：固定 32B 头 + 对齐 JSON 元数据（模型指纹 `config.json` + `model.safetensors.index.json` 的 SHA-256、负载字节数、满页链摘要与尾页摘要 hex）+ 原始 token IDs + GDN S/CS + PLE conv + `last_logits`（f32）+ 10 个 QSA 层按逻辑顺序排列的 K/V/IK/完整 CK 块前缀。通过临时 `.tmp` 写全、`sync_all` 后原子 `rename` 发布，进程启动时扫描目录清理孤儿 `.tmp` 并重建索引（重启后缓存仍可用；旧版无摘要字段的纯文本快照按统一文本规则补算摘要兼容加载）。
- **统一内容链哈希（支持多模态防串缓存）**：每个 token 以 48B 编码（`token_id` + 三维 `mRoPE` 位置 `pos3` + 视觉特征行 `SHA-256` 摘要，纯文本位置特征摘要为全零）按 64-token 页做链式 `SHA-256`，另算非整页尾摘要。因此即使两次请求 token IDs 完全相同（如相同尺寸的不同颜色图片），只要图像特征或 `pos3` 不同，页摘要即不同，不会错误复用 KV。内容键 `key_hex` 同时混入尾摘要，不同图像不会覆盖同一快照文件。
- **后台纯文件 I/O 线程**：Level Zero `Rc` 对象与 USM 只在引擎线程使用。后台 writer 线程负责顺序写盘/rename；后台 reader 线程池按块并行 `pread` 并通过有界通道回传 `Vec<u8>`（上限约百余 MB 内存），引擎线程逐块上传/scatter 到已分配好的独立物理页，恢复期间其它槽位的 decode 可继续推进。
- **两级命中路径**：对新请求（纯文本与多模态均参与）先在索引中做最长前缀匹配（要求 `tokens` 前缀相同且对应范围的页链摘要/尾摘要一致）：
  1. 完整 64-token 逻辑页优先查 GPU 热页缓存，命中则引用计数 +1 **零拷贝挂接**；未命中的页由后台从 SSD 异步预读并 scatter 到私有物理页，完成后登记进 GPU 热页缓存。
  2. 部分尾页总是恢复到私有新物理页（不进内容寻址缓存，避免后续写入污染共享页）；GDN/PLE 与 `last_logits` 从 SSD 读入对应槽位。
  3. 若 `snapshot.token_len == prompt.len()`（精确 prompt 命中），直接复用快照末尾 `last_logits` 采样，**跳过全部 prefill**；若是严格前缀，则从长度 `L` 继续分块 prefill 剩余 token。
- **保存时机与去重**：全量快照（kind 0）在 prompt prefill 完成时和生成结束释放槽位前各尝试保存一次（默认至少 16 token，纯文本与多模态一致）。此外纯文本与多模态都在 prefill 的**每个中间块边界**（块长为 64 的倍数，默认 `prefill_chunk=4096` 时即 4096、8192、12288… 处）额外保存**轻量 GDN 检查点（kind 1）**：只含 tokens + GDN/PLE 循环状态 + 对齐 `last_logits`（约 67 MB），不重复搬运 KV。轻量检查点按内容键去重。
- **多模态视觉编码与续写细节**：
  - `ViT` 特征在主机内存按输入图像像素与缩放参数的 `SHA-256` 缓存（`LRU`，上限 512 MB / 64 张），同一图像再次出现时跳过视觉塔前向。
  - 前缀恢复后继续 prefill 时，`mRoPE` `pos3` 上传起点向下对齐到 4 的倍数（索引器压缩块按 `pos3[4*b]` 读取全局位置），非 4 倍数长度的快照恢复也能正确计算后缀位置编码。
- **共享前缀 + 不同后缀复用**：当两次请求共享长前缀但后缀不同时，无法使用完整 prompt 末尾的全量快照（其 token 序列包含上一问后缀）。轻量检查点在请求准入时按最长精确 token 前缀匹配，并校验该检查点的所有完整 64-token KV 页仍在 GPU 热页缓存中；命中后零拷贝挂接物理 KV 页、仅从 SSD 读入约 66 MB 循环状态并恢复 `last_logits`，随后只 prefill 剩余未复用后缀。因此可复用长度受 `prefill_chunk` 粒度约束（例如默认块长 4096 时，36k 共享前缀可命中 32,768 token）；若页已被池压力逐出或检查点被磁盘 LRU 清理，则自动回退到其它更长有效快照或冷 prefill。全量快照仍在 SSD 保留，服务重启或页被逐出后仍可从 SSD 恢复完整 KV。
- **磁盘 LRU 与失败语义**：默认目录 `~/.cache/nihility-iq/kv`（遵循 `XDG_CACHE_HOME`，放 SSD 而非 `/tmp` 内存盘），默认预算 `--kv-cache-gb 32`（GB）。超出预算时按最近最少使用淘汰无活跃恢复引用的快照文件。缓存未命中返回正常 None；已提交快照的读写失败、校验失败或后台线程异常均作为错误向上传递（引擎 worker 记录 `worker_error` 并使 `/health` 返回 503），不静默降级。显式关闭使用 `--kv-cache-gb 0`。

## 运行时加载细节

- **Linux**：`niq runtime download` 安装后包含 8 个用户态 `.so`，放在 `<可执行文件>/runtime/` 时启动自动加载（无需环境变量），自定义目录用 `NIQ_RUNTIME_DIR` 指定；内核态驱动（`i915`/`xe` 与 GuC/HuC 固件）由操作系统内核提供。运行时下载内部使用纯 Rust 解析 `ar` + `tar` 解包 `.deb`（不跑 postinst、不需要 root），并做 SHA-256 校验。
- **Windows**：下载官方 `level-zero-win-sdk` 提取 `ze_loader.dll`，UMD 由已安装的 Intel 显卡驱动提供。

## 当前范围

当前版本支持 Qwen4-35B-A3B 文本与图像（多图）推理、多请求连续批处理（batch decode + 分块 prefill 交错）与两级 KV 前缀复用；尚未接入视频编码输入、调度抢占（超出槽位的请求排队）与 MTP/DFlash 投机解码。开发约定见根目录 `AGENTS.md`。
