# 架构与显存驻留

## Crate 划分

- `crates/ze`：Level Zero FFI 动态加载与安全 RAII 封装（缓冲、命令列表、队列、事件、跨平台定位读 `read_at_exact`），唯一含 `unsafe` 的 crate。
- `crates/kernels`：按模型族内嵌的预编译 DG2 `.zebin` 内核资产与算子启动封装（`include_bytes!` 内嵌，共 59 个内核）。
- `crates/engine`：分词、chat 模板、`safetensors` 读取、Qwen4 前向（GDN 线性注意力、QSA 稀疏注意力、Hyper-Connections、PLE n-gram、256 选 8 MoE、27 层 ViT）、专家缓存、连续批调度、分页 KV 池与 KV 快照复用、采样。
- `apps/iq`：`niq` 命令行、`serve` OpenAI HTTP/SSE 服务、`runtime download` 与 `model download`。

## 精度与显存预算

- **驻留精度**：非专家主干、`lm_head`、PLE 投影与视觉塔为 BF16 常驻显存；KV 为 BF16，GDN 循环状态为 F32。专家为 group-64 INT6（相对 RMS 误差约 2.43%），PLE 嵌入为行级 INT8。
- **专家驻留**：全部 40 层 INT6 专家（约 25.17 GB）常驻 USM 锁页主机内存，运行期不读 SSD。每专家 slab 为 2,457,600 字节；prefill 非驻留专家经 arena 暂存反量化，decode 优先读显存专家槽，未命中专家从主机 slab DMA 补槽。
- **显存预算**：总安全预算 15.5 GB。专家槽数取预算与剩余显存允许值的较小者，硬校验每层的专家槽数 ≥ `max_batch * 8`，不足时报错并提示调低 `--kv-pool-gb` 或 `--max-batch`（`--ctx 40960` 下 `max_batch=1` 实测约 68 槽/层，`max_batch=4` 约 50 槽/层）。
- **专家计算**：prefill 未命中专家 DMA 到显存 arena 反量化后走 XMX BF16 分组 GEMM（`shared_prefill` 提前异步提交，与 CPU 分组计划构建重叠）；decode 每层按当前批所有行 top-8 的并集去重补槽后执行并集多行 INT6 GEMV（`niq_moe_bgu_int6` / `niq_moe_bdn_int6`：按去重专家共享一次权重加载、各命中行分别点积并保持原 top-8 位置写出，每层各一次 launch，点积与归约逐位对齐旧单行内核）。专家槽采用每 64 token 频率分减半衰减的 LFU 策略替换，同分按最近最少使用次序决胜。

## 连续批调度与槽位不变量

- **槽位**：最多 `max_batch`（1..=4，默认 4）个在途任务各占一个槽位，槽位独立持有 `gdn_s`、`gdn_cs`、PLE 卷积环（每槽约 66 MB）与逻辑页表；超出槽位的请求在队列中 FIFO 等待。
- **稠密排列与物理映射**：逻辑槽位 `r`（对应 `slot_meta[r]`、`d_ctrl` 行、`ptable` 行与激活缓冲行）经 `phys_slot[r]` 映射到物理 GDN S/CS 与 PLE 卷积环槽位；调度器维持槽位 `0..B_decode` 恒为 Decode 任务、活跃槽位恒为 `0..B_used` 时只交换 `slot_meta`、`phys_slot` 与槽位任务条目，预录列表按 `[逻辑行][物理槽]`（GDN）与 `[逻辑行×max_batch+物理槽][相位]`（PLE conv）选用对应句柄，不做循环状态 D2D 拷贝。页表 `h_ptable` 由 CPU 更新后随预录 `embed_cl` 统一拷贝上卡。纯贪心批（无 grammar 且贪心温度）走 GPU 两阶段 argmax（`niq_argmax_bf16_blk`/`red`）直接产出 token ID 与非有限标记，CPU 侧仅在保存快照时从 `h_logits` 按需转换 `last_logits`。
- **每轮推进**：先在 Prefill 槽位间轮询执行一个 `prefill_chunk` token 预算的分块 prefill，再对 Decode 槽位执行一次 `B_decode` 批解码。投影、HC 与共享专家使用多行 GEMV，GDN/QSA/路由专家按行独立缓冲执行。

## 共享分页 KV 池

- **页布局**：64 token/物理页，页号跨 10 个 QSA 层共享。每页跨层 K/V/IK/CK 合计 1,515,520 字节。自动池大小：`max_batch=1` 容纳约 1 个最大上下文，`max_batch>1` 约 2.5 GB。
- **引用计数与 COW**：物理页引用计数管理；尾部未满页在写入前若与其它请求或缓存共享，则分配私有页并 D2D 拷贝（写时复制），已写满的页不再被改写。
- **GPU 热页缓存**：写满的 64-token 页按链哈希登记为内容寻址缓存页并额外持有 1 份引用。显存紧张时只回收仅持缓存引用（`refcount == 1`）的页，绝不驱逐活跃请求的页。

## KV 快照与前缀复用（`serve` 默认开启）

- **两级缓存**：
  1. **全量快照（kind 0）**：tokens + GDN S/CS + PLE conv + `last_logits` + 10 层 QSA 的 K/V/IK/CK。在 prompt prefill 完成时与生成结束释放槽位前保存（长度 ≥16）。精确命中整个 prompt 时直接复用 `last_logits` 跳过 prefill；部分命中则从命中长度续写后缀。
  2. **轻量检查点（kind 1）**：tokens + GDN/PLE 状态 + `last_logits`（约 67 MB，不含 KV）。在每个 64 对齐的中间 prefill 块边界保存。命中条件是所有完整 KV 页仍在 GPU 热页缓存中，命中后零拷贝挂接物理页、从 SSD 读入循环状态，仅 prefill 后缀（复用长度受 `--prefill-chunk` 边界约束）。
- **内容链哈希**：每 token 编码 48 字节（`token_id` + 三维 `mRoPE` 位置 `pos3` + 视觉特征行 `SHA-256` 摘要，纯文本特征摘要为零），按 64-token 页链式 `SHA-256` 并另算非整页尾摘要。多模态只有 token 前缀、`pos3` 与图像特征都一致才命中，不同图片不会串缓存。快照文件名与去重键同时包含尾摘要。
- **快照文件与 I/O**：固定 32B 头 + 256B 对齐 JSON 元数据（模型指纹、负载字节数、类型、页链与尾摘要 hex）+ 负载区。`.tmp` 写全并 `sync_all` 后原子 `rename` 发布；后台线程负责顺序写盘与多块并行定位读，引擎线程负责 L0 scatter，重启后扫描目录重建索引。
- **恢复流程**：完整页优先挂接 GPU 热页（引用计数 +1），未命中的页分配私有页并由后台线程从 SSD 异步读入；部分尾页总是恢复到私有页。恢复期间其它槽位的 decode 继续推进。
- **决策前向路径（SystemOne）**：`JobKind::Decision` 在 prompt prefill 完成后只从 `ps.x` 最后一行取 2048 维 `last_hidden`（存入 `SlotMeta.last_hidden`，BF16 转 F32 共 8KB），跳过 `lm_head` GEMV，在 CPU 上对激活槽位计算 `64×2048` 线性层与温度 softmax 后经 `EngineEvent::Decision` 返回，`completion_tokens = 0` 且不进入 `JobPhase::Decode`。全部 4 处 prompt 完成分支统一走 `scheduler/decision_done.rs::finish_prompt_done`；非有限 hidden 或头计算错误只把当前任务标记失败并释放槽位，不会拖垮引擎。决策任务使用 `--decision-head-dir` 加载多命名头（`Job` 持有所需头的 `Arc` 引用，支持 HTTP 热重载原子替换而不影响在途任务），并支持 `[/state]` 边界的状态前缀快照固化复用：首个问题冷 prefill 到前缀 64 对齐边界 `P`（保证分块起点页对齐，与整段连续 prefill 数值逐位一致）时保存一次标准 `kind=0` 快照（该分块计算真实 `last_logits`），后续同 `state` 问题复用快照恢复前缀 KV/GDN 仅 prefill 问题后缀；同批未落盘前的前缀共享任务暂缓入槽以避免首波并发全冷跑。快照格式未改动，决策完成时不写整题快照，因此生成任务的 `last_logits` 精确命中假设不变。
- **视觉特征缓存**：`ViT` 输出特征按输入图像像素与缩放参数的 `SHA-256` 在主机内存做 `LRU` 缓存（上限 512 MB / 64 张），同一图像再次输入时跳过视觉塔前向。ViT 前向的设备缓冲共享一块按需增长的 arena、输入/输出使用持久锁页缓冲，整段前向只录一次并在末尾 `exec_sync` 一次（27 层循环内无逐层同步）。续写 prefill 的 `pos3` 上传起点向下对齐到 4 的倍数。

## Level Zero 运行时加载

- **Linux**：`niq runtime download` 免 root 下载 8 个用户态 `.so` 到 `<可执行文件>/runtime/`（支持 `--dir` 自定义），`crates/ze` 自动发现并预加载，也可通过 `NIQ_RUNTIME_DIR` 指定；内核态驱动由系统提供。
- **Windows**：下载官方 `level-zero-win-sdk` 中的 `ze_loader.dll`，UMD 由显卡驱动提供。
