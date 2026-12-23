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

- **内核覆盖**：内嵌 56 个 DG2 原生内核（含 HC 低行数变体 `hc_down_r1..4`/`hc_up_r1..4` 与 5 个视觉编码内核），打包时全部经 Level Zero 加载校验，`max_spill = 0`。
- **图像输入验证**：使用 27 层 ViT + merger 原生 L0 前向与 interleaved mRoPE（prefill 逐 token `(t,h,w)` 三维位置、decode 经 `GraphControl.reserved0` 偏移），已实测单图/多图识别与中文截图 OCR（逐字及标点全对）、默认思考模式理解问答、OpenAI `image_url` base64 非流式与 SSE 流式以及图像/纯文本会话交替。
