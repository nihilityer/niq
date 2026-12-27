# nihility-iq-ze

纯 Rust Intel Level Zero 用户态封装：通过 `libloading` 运行时动态加载 `libze_loader.so.1`（Linux）或 `ze_loader.dll`（Windows），不链接 `libsycl`，也不需要编译期安装 Level Zero SDK。

对外只暴露安全的 RAII 类型（驱动初始化、上下文、设备、命令队列、内存分配与模块加载），FFI 与 `unsafe` 全部封装在 crate 内部。

运行时 `libze_loader` 查找路径可通过环境变量 `NIQ_RUNTIME_DIR` 指定目录，或由 `iq runtime download` 工具下载到可执行文件旁的 `runtime/` 目录自动发现。

主要消费者为同仓库的 `nihility-iq-kernels` 与 `nihility-iq-engine`。
