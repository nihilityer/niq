# 实测性能与正确性

测试硬件：Intel Arc A770 16GB + 32GB 系统内存，默认上下文 `--ctx 40960`（40k）。

## 吞吐基准

| 场景（默认 `--ctx 40960`） | Prefill 吞吐 | Decode 吞吐 | 备注 |
|---|---|---|---|
| `niq bench --pp 8192 --tg 64` | 2,668 tok/s（3.07 s） | 27.3 tok/s | 59 专家槽/层 |
| `niq bench --pp 32768 --tg 64` | 2,658 tok/s（12.33 s） | 27.4 tok/s | 59 专家槽/层 |
| `niq bench --pp 39316 --tg 64` | 2,583 tok/s（15.22 s） | 26.8 tok/s | 39,316 目标场景输入长度 |

- **真实非重复文本 prefill**：经 `serve` `/metrics` 实测 32k / 39.3k 非周期混合文本全量 prefill 约 **2,275–2,300 tok/s**。
- 基准复现命令：

  ```bash
  niq bench -m models/qwen4-35b-a3b --pp 8192 --tg 64
  niq bench -m models/qwen4-35b-a3b --pp 32768 --tg 64
  ```

## 精度与确定性验证

- **长上下文确定性**：命令列表屏障统一使用 `zeCommandListAppendMemoryRangesBarrier` 保证跨内核与 DMA 的全局内存可见性；稀疏 QSA 的 prefill top-k 采用确定性前缀和压缩替代原子抢占，使 32k prefill 多次运行 logits **逐位一致（`max_diff = 0`）**，同位置 prefill 与 decode logits 余弦相似度约 **0.9996**。
- **重复全量 prefill 一致性**：经 HTTP 实测 32,039 与 39,339 token 提示下“首次全量 prefill → 换提示 → 再次全量 prefill”输出**字节级完全一致**，且开头“大海捞针”口令检索全部命中。

## 内核与图像输入验证

- **内核覆盖**：内嵌 57 个 DG2 原生内核（含 HC 低行数变体 `hc_down_r1..4`/`hc_up_r1..4`、多行 `moe_front_r1..4`、分页 QSA 内核与 5 个视觉编码内核），打包时全部经 Level Zero 加载校验，`max_spill = 0`。
- **图像输入验证**：使用 27 层 ViT + merger 原生 L0 前向与 interleaved mRoPE（prefill 逐 token `(t,h,w)` 三维位置、decode 经 `GraphControl.reserved0` 偏移），已实测单图/多图识别与中文截图 OCR（逐字及标点全对）、默认思考模式理解问答、OpenAI `image_url` base64 非流式与 SSE 流式以及图像/纯文本会话交替。

## 并发批处理、分页 KV 与 SSD 快照实测（新版实现）

测试硬件同上：Intel Arc A770 16GB + 32GB 系统内存，默认 `--ctx 40960`。基线对照为改动前串行引擎（`batch 1` 单请求基准）。

### 单流对照（`niq bench --batch 1`）

| 场景 | 版本 | Prefill 吞吐 | Decode 吞吐 | 专家槽/层 | 备注 |
|---|---|---|---|---|---|
| `pp 4096, tg 256` | 基线串行 | 2,177.9 tok/s | 29.19 tok/s | 59 | 关闭快照缓存的 CLI 默认 |
| `pp 4096, tg 256` | 新版分页 | 2,216.6 tok/s | 28.51 tok/s | 58 | 分页池与批组件图开销 |
| `pp 8192, tg 64` | 基线串行 | 2,686.3 tok/s | 27.64 tok/s | 59 | — |
| `pp 8192, tg 64` | 新版分页 | 2,683.1 tok/s | 27.07 tok/s | 58 | 单流 prefill 基本持平，decode 约 -2% |
| `pp 32768, tg 64` | 基线串行 | 2,682.5 tok/s | 27.69 tok/s | 59 | — |
| `pp 32768, tg 64` | 新版分页 | 2,683.6 tok/s | 27.12 tok/s | 58 | 重复文本 prefill 逐位确定性保持 |

- 新版 `--batch 1` 单流 decode 比基线低约 2%（主要来自专家槽由 59 微降到 58 与分页 QSA 准备路径），单流 prefill 吞吐与基线持平（在 ±1% 内）。
- 单流 8k 场景 `vram_allocated_mb` 约 14,502 MB（基线 14,519 MB）。

### 批解码吞吐（`niq bench --pp 4096 --tg 256 --batch <B>`）

| 并发 `B` | 聚合 decode 吞吐（decode busy 时间） | 单流平均 decode 速度 | 相对 `B=1` 加速比 | 专家槽/层 | 专家命中率 |
|---|---|---|---|---|---|
| 1 | 28.51 tok/s | 28.51 tok/s | 1.00× | 58 | 93.4% |
| 2 | 37.38 tok/s | 18.69 tok/s | 1.31× | 42 | 79.9% |
| 4 | **49.10 tok/s** | 12.28 tok/s | **1.72×** | 41 | 93.5% |

- 上表为 decode 步占用时间口径的吞吐；包含各批 prefill 的端到端墙钟吞吐 `B=4` 为 35.55 tok/s（16,384 prefill token + 1,024 decode token 总墙钟 28.81 s）。若对比基线单流同长度 decode（29.19 tok/s），4 路聚合 decode 吞吐提升约 **68%**。
- 批解码未呈线性扩展的原因：dense 投影/HC/MoE 前门已多行共享权重读取，但 GDN 循环矩阵、QSA KV 注意力与 INT6 路由专家 GEMV 各行的循环/路由权重不同，按行内核启动仍随 `B` 增加线性消耗访存/计算与事件等待；专家槽并集补槽在 41 槽/层（≥ 4×8=32）下保持约 93% 命中率。
- `max_batch=1` 与 `max_batch=4` 显存总分配分别为约 14.50 GB / 14.56 GB（共享 KV 池替代多份整上下文 KV 预分配），默认 `serve` 自动池约 2.5 GB（1650 页 ≈ 10.5 万 token 容量），为 4 并发保留了 ≥32 专家槽并集安全余量。

### Prefill 块长吞吐与延迟权衡（`--prefill-chunk`）

`niq bench --pp 32768 --tg 4 --prefill-chunk <N>`（重复文本基准，单请求）实测：

| 块 token 数 `N` | 32k prefill 吞吐 | 32k prefill 耗时 |
|---|---|---|
| 1024 | 1,336.2 tok/s | 24.52 s |
| 2048 | 1,865.2 tok/s | 17.57 s |
| 4096 | 2,354.5 tok/s | 13.92 s |
| 8192 | 2,686.3 tok/s | 12.20 s |

- 小块主要损失来自每块 40 层的 `moe_prefill` 同步/路由规划开销与非驻留专家 slab 跨块重复 DMA（非重复文本在 `serve --prefill-chunk 4096` 默认下实测 32k 非重复文本 prefill 约 **1,627 tok/s**，`2048` 下约 1,121 tok/s；基线 8192 块非重复文本约 2,275–2,300 tok/s）。
- 默认 `--prefill-chunk 4096` 是吞吐与交错的折中；追求单流最大 prefill 吞吐可显式 `--prefill-chunk 8192`，追求更紧的交错 ITL 可调低到 1024–2048。

### 并发正确性、延迟与 KV 缓存复用验证

- **并发无串话与排队**：`--max-batch 4` 同时发 6 个不同算术题非流式请求，6/6 答案逐字正确，监控到峰值 `decode_batch = 4`、峰值 `active_requests = 6`（2 个排队任务在空槽释放后完成）。
- **Prefill 与 Decode 交错**：默认 `prefill_chunk=4096` 下，先起 2 个长流请求，0.5s 后插入 2 个短请求（问 37+58、41+62），短请求首文本块延迟分别为 **4.90 s / 4.90 s**（内容精确为 `'95'`/`'103'`），长流解码 chunk 间隔大部分在毫秒级（测试中出现的长间隔与后台其它大 prefill 块重叠，实测最大单次间隙 3.28 s）；在 `--prefill-chunk 512` 下短请求首块约 3.38 s。长流与短流并发时所有请求均完整完成。注意 `prefill_ms` 是各请求分块占用引擎时间的累加，交错执行时单请求墙钟还包括其它槽位块时间。
- **客户端断开取消**：SSE 读取 200 字节后主动关闭连接，1–2 秒内 `/metrics` 的 `active_requests` 回落到 0，槽位释放后后续请求正常完成且答案正确（12×12 返回 `'144'`）。
- **多模态混合并发**：2 个不同纯色图像请求（纯红/纯蓝 96×96 PNG）+ 2 个不同文本算术请求同时并发 4 路，分别精确返回 `'红色'`、`'蓝色'`、`'30'`、`'32'`（多模态与纯文本可同批 decode，多模态亦支持跨请求快照前缀复用）。
- **两级 KV 与快照正确性**：
  - 630 token 提示第二次精确重复请求命中快照，`last_cached_prefix_tokens = 630`、`last_prefill_ms = 0.0 ms`（完全跳过 prefill），单次端到端约 0.11–0.9 s；混合恢复（384 token 来自 GPU 热页缓存 + 尾部来自 SSD）输出与冷跑一致。
  - 进程重启（保留 SSD 目录）后索引从磁盘重建，纯 SSD 冷恢复 630 token 前缀并以 greedy 生成 64 token，输出与冷 prefill **逐字节完全一致**（`gpu_hit_tokens = 0`、该请求 SSD 恢复 630 token）。
  - 跨服务重启/小池驱逐后重跑旧前缀：分页池设为 1.2 GB（`--ctx 16384`）连续跑 3 轮不同 12k 字符级文档后再重复第 1 轮请求，从 SSD 重载了 25,716 个前缀 token（`ssd_hit_tokens` 增量），专属密码检索全部正确。
- **32k 确定性**：`--kv-cache-gb 0` 关闭快照复用下，同一 32,522 token 非重复文本两次全量 prefill（`cached_prefix_tokens = 0`）贪心输出**逐字节一致**；该长文测试还能正确检索出埋入的专属密码（`Neptune-48291`、`Sakura-15377` 精确命中）。
- **多模态前缀缓存实测**（线上 `serve`，`--max-batch 4`、`--prefill-chunk 4096`、`--kv-cache-gb 32`、`--ctx` 默认 40,960，`temperature=0`）：
  - 100 token 短图精确重发：`cached=100`、`prefill_ms=0.0`、端到端约 **0.06–0.09 s**（冷跑 prefill 约 0.84–0.94 s、墙钟约 1.2–1.4 s）。
  - 防串图：从未缓存过的新绿色图像与此前红/蓝图像 `prompt_tok` 完全相同（100 token、token IDs 相同），请求结果为 `cached=0`、`prefill_ms=874.5 ms`、正确返回 `'绿色'`；纯红/纯蓝各自重复命中各自快照也均只返回各自颜色。
  - 24.7k 多模态共享前缀 + 不同后缀问题：冷跑 `prefill_ms=15,829.5 ms`（墙钟 16.67 s）；第二次命中轻量检查点 `light_gpu` 复用 **24,576 token**，`prefill_ms=1,150.9 ms`（墙钟 2.92 s）；同问题流式 `TTFT=1.37 s`，精确重发 `cached=24,744`、`prefill_ms=0`、流式 `TTFT=0.096 s`；换不同颜色图片跑相同长文本则 `cached=0`、正确从冷 prefill 算出密码。
  - 40.76k 多模态共享长前缀 + 不同后缀问题：冷跑 `prefill_ms=24,490.9 ms`（墙钟 26.15 s）；第二次 `cached=36,864`、`prefill_ms=3,105.7 ms`（墙钟 5.00 s），约加速 **7.9×**；精确重发 `cached=40,758`、`prefill_ms=0`。两组密码检索均正确（`MM-35K-88421`）。
  - 多模态多轮追加（首轮带图快照为非 64 倍数长度）：第二轮命中前缀 101 token（总 126 token）、`prefill_ms≈397 ms`、总墙钟约 0.53 s；进程重启后从 SSD 恢复 100 token 带图快照 `prefill_ms=0.0`、答案一致。
- **磁盘 LRU 与显式关闭**：`--kv-cache-gb 1` 连续跑 8 个独立长提示后收敛到 8 个 `.snap` 文件共 **956.7 MB ≤ 1 GB** 预算、0 个 `.tmp` 残留、索引条目与文件数一致；`--kv-cache-gb 0` 下缓存目录不生成 `.snap` 文件、`ssd_hit_tokens = 0`。
- **内核打包校验**：重打包后共 **57 个** DG2 内核（新增分页 QSA 打分/SDPA/块映射/块搬运、多行 `moe_front_r1..4`，移除不再使用的旧单会话 QSA decode 内核与 `argmax`/`inc_mod`），全部通过 `zeModuleCreate`/`zeKernelCreate` 校验，`max_spill = 0`。
