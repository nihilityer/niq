# 开发与内核重导出

## 常规 Rust 构建

仓库内嵌的 `crates/kernels/assets/qwen4/kernels.bin` 已包含预编译的 DG2 `.zebin` 原生内核，日常 Rust 构建不需要 oneAPI、icpx 或本机 GPU：

```bash
cargo build --release --workspace --locked
```

## 重新导出 DG2 原生内核

仅在修改 `tools/ze_kernels/` 下内核源码、需要重新生成 `kernels.bin` 时执行。需要 oneAPI DPC++ 编译器、Aurex 源码与本机 DG2 GPU：

```bash
export ONEAPI_ROOT=/path/to/oneapi-root
export AUREX_DIR=/path/to/Aurex
export AUREX_BUILD=/path/to/aurex-aot-build   # 含 dg2 AOT 的 libaurex.a
export WORK=/path/to/work-dir
bash tools/ze_kernels/build_and_capture.sh
python3 tools/ze_kernels/pack_kernels.py
```

`pack_kernels.py` 会将打包后的内核写入 `crates/kernels/assets/qwen4/` 并生成 `manifest.json`，下次 `cargo build` 会自动内嵌。

- 内嵌 57 个 DG2 内核。分页 QSA 内核源码在 `tools/ze_kernels/niq_paged_kernels.hpp`（SYCL：分页块搬运 `NiqKvPageXfer` 等）与 `tools/ze_kernels/niq_paged_esimd.hpp`（ESIMD：分页压缩 K 打分与分页 prefill SDPA）。`niq_qsa_pre_prep` 与 `niq_qsa_idx_pre` 同时服务 prefill 与逐行 decode（读取 `ctrl` 逻辑位置并查 `ptable` 页表）。INT6 路由 MoE 内核 `NiqMoeGuInt6` / `NiqMoeDownInt6` 及视觉塔自定义内核位于 `tools/ze_kernels/niq_kernels.hpp`。
- 重导出路径要求：`ONEAPI_ROOT` 含 `opt/intel/oneapi/compiler/latest` 与 `l0dev`，`AUREX_BUILD` 指向含 `libaurex.a`（dg2 AOT）的构建目录；`WORK` 建议设为 `target/ze_kernels`（已 git 忽略）。
- `pack_kernels.py` 通过 `zeKernelGetProperties` 校验每个内核的 L0 参数个数与 `args` 长度一致；若某结构体字段未在内核体引用而被 IGC 死参数消除，需删除该字段或在核函数中引用，保持 ABI 与清单一致。

## 提交前检查

按 `AGENTS.md` 约定，提交前运行并通过以下命令（0 错误、0 clippy 告警、`cargo doc` 0 告警）：

```bash
cargo build --workspace --all-targets
cargo clippy --workspace --all-targets
cargo fmt --all --check
cargo doc --workspace --no-deps
```

## 参考与第三方许可证

- 内核与算子 ABI 参考 Aurex 内核库，热点专家表与异构调度思路参考 [Aila](https://github.com/Blackwood416/Aila)。第三方许可证文本附于 `licenses/`（`Aila-LICENSE`、`Aurex-LICENSE`）。
- 引擎代码采用 [MIT 许可证](../LICENSE)；转换后的模型权重遵循上游 Qwen 模型的 Apache-2.0 许可证。
