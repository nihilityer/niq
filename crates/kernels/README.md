# nihility-iq-kernels

Intel Arc DG2（Alchemist，如 A770）原生预编译 XMX / ESIMD 内核资产与启动封装。内核二进制与清单随 crate 打包在 `assets/qwen4/` 内并在编译期内嵌，使用者无需构建期 C++/SYCL 工具链。

依赖 `nihility-iq-ze` 提供的 Level Zero 上下文与模块封装加载 `.zebin` 内核并启动算子。仅面向 DG2 架构设备（XMX 指令集）。
