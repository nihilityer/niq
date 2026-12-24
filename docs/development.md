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

- 当前内嵌 57 个 DG2 内核。分页 QSA 内核位于构建期头文件 `tools/ze_kernels/niq_paged_kernels.hpp`（普通 SYCL：逻辑/物理块映射与分页池块搬运 `NiqKvPageXfer`）与 `tools/ze_kernels/niq_paged_esimd.hpp`（非模板 ESIMD：分页压缩 K 打分 `NiqQsaScoreHistPaged` 与分页 prefill SDPA `NiqSdpaPreQsaPaged`）。`niq_qsa_pre_prep` 与 `niq_qsa_idx_pre` 同时服务分页 prefill 和批内逐行 decode（通过 `ctrl` 指针读取逻辑位置并查 `ptable` 页表）。
- 在自有开发机上重导出时设置对应实际路径即可，例如 `ONEAPI_ROOT=/path/to/oneapi-root`（含 `opt/intel/oneapi/compiler/latest` 与 `l0dev`）、`AUREX_DIR=/path/to/Aurex`、`AUREX_BUILD=/path/to/aurex-aot`，并令 `WORK=$PWD/target/ze_kernels`（`target/` 已被 git 忽略）。
- `pack_kernels.py` 会通过 `zeKernelGetProperties` 断言每个内核的 L0 参数个数与 `args` 数组长度一致；若 SYCL/ESIMD 内核某个结构体字段未在内核体中引用被 IGC 死参数消除，需删除该未用字段或在使用处引用，保持 ABI 与打包清单一致。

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
