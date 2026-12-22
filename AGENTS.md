# AGENTS.md

面向 AI 编码代理的仓库约定。与本文件冲突的写法，一律以本文件为准。

## 1. 运行环境

服务运行环境有且只有 Linux 服务器。

- 不写区分操作系统的代码：没有 `cfg(windows)`、`cfg(target_os = ...)` 分支，不引入跨平台抽象层，平台能力直接用 Linux 提供的。
- 不做容器化部署：不写 Dockerfile、compose 或 Kubernetes 清单。
- 部署形态是宿主机上的 systemd 用户服务，服务单元由系统侧配置声明，程序只提供 `serve`。
- 失败不得降级：返回 `Ok` 必须代表函数声明的目标已经达成；必要步骤失败直接报错，不降级为警告或静默跳过。
- 不保留兼容层：破坏式修改直接删掉旧代码，不写转发函数或过渡别名。

## 2. 文件树

```text
nihility-iq/
├── Cargo.toml          工作区：成员、依赖版本、lints（唯一来源）
├── rust-toolchain.toml 工具链版本
├── AGENTS.md           本文件
├── crates/             库
│   ├── gguf/           GGUF 解析、张量视图、量化反量化（包名 nihility-iq-gguf）
│   └── engine/         分词、chat 模板、wgpu 后端、模型前向、采样与推理引擎（包名 nihility-iq-engine）
└── apps/               可执行程序
    └── iq/             `niq` 命令行与 OpenAI HTTP/SSE 服务（包名 nihility-iq，含 serve）
```

- 库放 `crates/`，可执行程序放 `apps/`。
- crate 内按领域分子目录，根目录只放门面与跨领域构件。
- 不使用 `mod.rs`，用 `foo.rs` + `foo/` 目录。
- 单个源文件不超过 500 行，超出按主题拆分模块。

## 3. 注释规范

- 只写「是什么」，不写设计论证、替代方案对比、开发过程或缺陷记录。
- 每条注释不超过十个字；公开类型每个字段都要有注释。
- 不重复代码本身已表达的信息；私有项注释只在逻辑不自明时添加。
- 中文注释；公开 `Result` 接口用 `# Errors` 简明说明错误条件。

## 4. 代码规范

### 4.1 依赖声明

- 版本只在根 `Cargo.toml` 的 `[workspace.dependencies]` 写一次，成员用 `.workspace = true` 继承，必要时追加 `features`。
- 版本号写语义化版本的前两位（如 `"4.6"`、`"0.9"`、`"1.25"`），`0.x` 次版本为不兼容边界。
- 每条依赖统一写成内联表，三个键按固定顺序写全：`version`、`default-features`、`features`。一律 `default-features = false`，需要的默认 feature 在 `features` 显式列出；无额外 feature 时写 `features = []`。
- 已有成熟 crate 能覆盖的能力不自行实现；新增依赖前先确认是否已有可复用条目。

### 4.2 lints

- 成员一律 `[lints] workspace = true`，不写本地副本。
- 工作区 lint 全部为 deny；必要例外只在局部使用 `#[allow(..., reason = "...")]` 并写明原因。
- 不得出现 `unwrap()`、`expect()`、`panic!()`、`todo!()`、`unimplemented!()`、`println!()`、`eprintln!()`、`dbg!()`、`mod.rs`、不安全代码（`unsafe_code = "deny"`）。
- 需要 SIMD 时使用安全的 Rust 类型与自动向量化或封装在依赖库内的 SIMD；除只读 `mmap` 映射与封装的 AVX2/FMA 内建函数模块（`crates/gguf/src/quant_avx2.rs`）外不写 `unsafe` 代码，封装处用文件级 `#[allow(unsafe_code, reason = "...")]` 并只在运行时确认支持指令集后调用。
- 截断/符号转换的 `as` 被禁，使用 `u32::from`、`usize::from`、`try_from` 等受检转换。
- 例外：
  - 进程入口 `main` 仅在启动期允许 `#[allow(clippy::print_stderr, reason = "启动期无日志通道")]`；
  - `build.rs` 允许 `println!` 输出 `cargo:` 指令；
  - 交互式 CLI 输出正文使用 `std::io::Write` 写入标准输出，不用 `println!`。

### 4.3 接口与负载

- 结构化负载先定义 `serde` 结构体再反序列化；不用 `Value::get` 手抠已知字段；外部动态键集合除外。
- 公共构件抽到所属库 crate 中，不在各调用处重复实现或写转发包装。

### 4.4 测试与检查

- 默认不建 `tests/`、`examples/`、`benches/` 目录，不写 `#[cfg(test)]` 模块；使用者明确要求时才写。
- 数值正确性通过临时外部脚本/基准工具对照后清理，不保留临时脚本、临时二进制或调试代码；`inspect` 与 `bench` 为正式功能。
- 阶段完成后提交本地 commit（格式 `<type>: <中文动宾短语>`，不加句号，不超过 50 字），绝不执行 `git push` 或任何远端写操作。

### 4.5 提交前检查

```bash
cargo build --workspace --all-targets
cargo clippy --workspace --all-targets
cargo fmt --all --check
cargo doc --workspace --no-deps
```

四项全部通过（0 错误、0 clippy 告警、`cargo doc` 0 告警）才算完成。

## 5. 服务运行约束

- 默认服务监听 `127.0.0.1:8091`，不改动用户其它正在运行的服务配置；除非使用者明确要求，不执行 `systemctl` 写操作。
- 模型文件以只读 `mmap` 方式打开，绝不修改原始权重文件。
