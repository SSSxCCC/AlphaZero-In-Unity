# AGENTS.md — AI 协作指南

面向在本仓库工作的 AI 代理。目标：先读文档了解项目，每次提交保持文档同步。

## 先读这些（按顺序）

1. `README.md`：项目概览、构建命令、分支说明。
2. `docs/ARCHITECTURE.md`：整体架构、代码分层、联机协议、断网恢复、AI/测试/构建架构。
3. `docs/PITFALLS.md`：环境坑与调试经验；换机或新会话先读它。
4. `docs/TESTING.md`：测试跑法、e2e 组合、回归 bug 目录（新增棋类逐条回归）。
5. `docs/ADDING-A-GAME.md`：新增棋类的完整步骤与清单。

## 提交规则（文档同步，同一笔 commit）

每次提交前检查以下内容；**过时的文档必须与代码改动在同一笔 commit 里更新**，
不要拆成单独的信息提交：

- `docs/ARCHITECTURE.md`：改了模块划分、数据流、联机协议/选举/座位/重同步机制、
  AI 入口、测试结构、构建流水线 → 同步更新。
- `docs/PITFALLS.md`：踩到新坑、修复旧坑、环境/坐标/端口变化 → 同步更新。
- `docs/ADDING-A-GAME.md`：`Game` trait 契约、frb 流程、会话分发、测试层级、
  构建脚本命令变化 → 同步更新。
- `docs/TESTING.md`：测试层级、回归场景增删、e2e 组合或清场命令变化 → 同步更新。
- `README.md`：功能列表、构建命令、产物路径、测试数量、文档链接、分支状态变化 → 同步更新。
- `AGENTS.md`（本文件）：协作规则、阅读顺序、提交纪律本身变化 → 同步更新。

提交前自检清单：
1. 架构/协议/测试结构变了吗？→ ARCHITECTURE.md
2. 有坑要记或坑已修吗？→ PITFALLS.md
3. 新增棋类流程变了吗？→ ADDING-A-GAME.md
4. 命令/产物/计数/功能清单变了吗？→ README.md
5. 协作规则变了吗？→ AGENTS.md

## 开发约定

- 单一真源：规则/AI/联机只写在 `crates/boardgame-core`；Flutter 薄壳渲染，不重复判定。
- 改 Rust API 后必须重生成 frb 并重编：
  `flutter_rust_bridge_codegen generate -r crate::api -d app/lib/bridge --rust-root crates/boardgame-core`
  然后 `cargo build -p boardgame-core`，否则 Dart 侧 content hash 不同步。
- 测试：`cargo test -p boardgame-core`；`cd app; flutter test`。
  跑全量前清场：杀残留 boardgame 进程 + `adb -s emulator-5554 forward --remove-all`；
  选举时序测试并行下偶发 flaky，失败先复跑再判断。
- 构建：`scripts\build-android.ps1` / `scripts\build-windows.ps1` / `scripts\build-all.ps1`。
- 提交粒度：一个功能闭环（代码 + 测试 + 文档同步）一笔 commit；里程碑即提交推送。
- 联机验证：双实例 LAN 全流程（发现/加入/开局/走子/断线重连）；坐标参考
  PITFALLS「联机测试坐标」节；模拟器当主机无需手动 adb 命令（客户机自动回落）。