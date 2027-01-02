# 棋类合集（Board Game Collection）

几十种热门棋类的人机/局域网对战合集，重构自原 Unity 版 AlphaZero-In-Unity。

开发环境踩坑与调试经验见 [`docs/PITFALLS.md`](docs/PITFALLS.md)（换机/新会话先读它）。
新增棋类按 [`docs/ADDING-A-GAME.md`](docs/ADDING-A-GAME.md) 实施（规则/AI/桥/UI/测试闭环）。
整体架构与联机协议见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。
AI 协作与文档同步规则见 [`AGENTS.md`](AGENTS.md)。
测试跑法与回归目录见 [`docs/TESTING.md`](docs/TESTING.md)。

## 构建

前置条件：Rust 工具链与 `cargo-ndk`（`cargo install cargo-ndk`）、
Flutter SDK、Android SDK 与 NDK（脚本内 `ANDROID_NDK_HOME` 路径按本机修改）；
Windows 桌面版另需 Visual Studio 的 C++ 桌面开发工作负载。

| 命令 | 产物 |
|---|---|
| `powershell -ExecutionPolicy Bypass -File scripts\build-all.ps1` | Windows exe + Android APK（一键全量） |
| `powershell -ExecutionPolicy Bypass -File scripts\build-windows.ps1` | 仅 Windows exe |
| `powershell -ExecutionPolicy Bypass -File scripts\build-android.ps1` | 仅 Android APK |

三个脚本都会重编 Rust 核心并把最新产物打包进去（Windows 的 dll、
Android 的 arm64-v8a/x86_64 双 ABI so），`build-all.ps1` 另做 dll 哈希同步校验，
Windows 脚本会自动结束占用 dll 的 boardgame 进程。

依赖：Rust（`cargo`，Android 构建另需 `cargo-ndk` 与 NDK）、Flutter SDK。
Android 的 `libboardgame_core.so`（jniLibs 双 ABI）不入库，由
`build-android.ps1` / `build-all.ps1` 用 cargo-ndk 现编现放；克隆仓库后直接跑脚本即可。

产物路径：`app\build\windows\x64\runner\Release\boardgame.exe`、
`app\build\app\outputs\flutter-apk\app-release.apk`。

注意：增量构建下 `boardgame.exe` 的时间戳可能不变——它只是 C++ 运行器壳，
Dart 代码在 `data\app.so`、Rust 核心在 `boardgame_core.dll`（运行时加载），
这两者的时间戳才反映代码是否进入产物；`Copy-Item` 保留源文件时间戳属正常。

测试：`cargo test`（Rust 规则/AI/联机）、`flutter test`（Dart UI 无头闭环）。

## 分支说明

| 分支 | 用途 |
|---|---|
| `master` | 主分支。重构成熟后由开发分支覆盖 |
| `legacy-archive` | 旧 Unity 版代码存档（已推送远端），重构覆盖 master 后在此追溯历史 |
| `refactor/boardgame` | 当前开发分支：新架构骨架 |

## 技术栈

- **Rust（`crates/boardgame-core`）**：规则 + AI + 联机的唯一真源。所有棋类实现统一 `Game` trait，
  同一套代码供训练（自对弈数据生成）、运行时 AI、回放日志/联机校验使用。
  局域网联机（发现/组播/TCP 中继/主机迁移）全部实现在 Rust 层，
  并暴露 `NetGame` 接口 + 无头 `net_server` 二进制（服务器模式不需要 UI）。
- **Flutter（`app/`）**：薄壳 UI。通过 flutter_rust_bridge 调用 Rust 核心，
  不做任何规则判定，也不做联机逻辑（只轮询 Rust 侧状态并渲染）。
- **训练**：与核心同语言（Rust），不再依赖 Python。

选择理由：单一规则源杜绝训练/运行时漂移；无编辑器依赖，AI 可完成
开发→测试→打包全闭环（`cargo test` / `flutter test` / `flutter build`）；
Windows + Android 一等支持；静止画面天然省电。

## 已实现

- `Game` trait：合法走法 / 落子 / 终局判定 / 局面哈希（回放一致性契约）
- 五子棋 / 四子棋（重力落子）/ 黑白棋（翻转+pass）规则 + 启发评估器
- 泛化会话 `GameSession`：按棋类名分发规则与评估器，人机/联机共用
- 通用 PUCT MCTS（随机 rollout 版，节点结构为后续接入神经网络预留）
- Negamax + alpha-beta 引擎（第一档棋 / 低难度 AI）
- **AI 难度分级**：简单/普通/困难/专家（候选点搜索 + 深度分级）
- **flutter_rust_bridge 接线**：Flutter UI 只调 Rust 核心（规则 + AI），零规则重复实现
- **三种棋完整可玩**：五子棋/四子棋/黑白棋，人机对弈（四档难度）+ 局域网联机；
  棋盘 UI 支持任意长宽比与列落子（重力）映射
- **Android 构建打通**：cargo-ndk 交叉编译 arm64-v8a / x86_64 的 `libboardgame_core.so`，
  `flutter build apk --release` 产出可直接安装
- **模拟器低显存调试**：`scripts/run-emulator.ps1` 默认以 SwiftShader 软件渲染 + 可见窗口启动
  （`-gpu guest`），显存净增 ~0（RTX 3080 实测窗口/无头均 <12 MiB），对比宿主 GPU 渲染的 ~1 GiB；
  渲染转移到 CPU/内存（qemu 进程约 3 GiB 系统内存）。`-Headless` 去窗口纯 adb 调试
  （截图/注入/uiautomator 无头全可用）。显存紧张的机器上安卓调试优先用该脚本。
- **局域网联机（逻辑全部在 Rust 层）**：组播/广播发现、列表加入、主机开局、
  TCP 星型中继、哈希校验 + 快照重同步、断线自动重连、主机掉线迁移、座位跟随人；
  房间页另支持「按地址连接」直连与模拟器 slirp 主机的回环回落（自动 adb forward）。
  协议、选举与恢复细节见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。
- 自对弈冒烟程序：`cargo run --release -p boardgame-core --bin selfplay`
- 无头联机服务器冒烟：`cargo run -p boardgame-core --bin net_server`
- **通用 UI 反馈**：落子/翻子动画（黑白棋翻子可读为"对方落子+我方翻子"）、
  每方最后落子青环标记、终局胜利连线高亮（`Game::win_line` 驱动，全棋类通用）
- **纯 Rust AlphaZero 工作流（`crates/az-core`）**：手写 f32 策略/价值小网络 +
  PUCT 自对弈 + Adam 回放训练；checkpoint 断点续训；holdout 对局自动选最优、
  停滞早停防过拟合；模型导出为 `models/az-<game>.bin`（不入库），打包脚本
  有模型则捆绑（Windows 放 exe 旁、Android 进 assets），无模型照常打包、
  AI 列表只剩规则 AI。难度选择器升级为 **AI 选择器**（规则档 + AlphaZero，
  每项标注算法名）。训练：`cargo run -p az-core --bin az-train -- --game gomoku`
- 测试：Rust 56 项 + Flutter 13 项（含双实例局域网集成测试与真实 Rust 桥接测试），全部通过

## AI 算法路线

按棋类分档，统一 `best_move(state, budget)` 接口，难度 = 搜索预算 + 温度采样：

1. **小棋盘可解类**（四子棋/黑白棋等）：alpha-beta + 置换表 + 残局库，免训练
2. **中等复杂度**（象棋/国际象棋等）：改良 AlphaZero（PUCTSB、树复用、对称增强、
   内置置换表）。**已落地纯 Rust 最小版**：`crates/az-core` 自对弈训练工作流
   （手写 f32 网络 + Adam，checkpoint 续训 + 自动最优 + 防过拟合早停），
   运行时 PUCT 推理（GPU 优先、CPU 回退的接口已留）
3. **带运气类**（Ludo/双陆棋等）：MCTS chance node + rollout

## 路线图

- [x] flutter_rust_bridge 接线（Dart ↔ Rust）
- [x] Flutter 棋盘 UI + 五子棋人机对弈跑通（Windows）
- [x] Android 构建（cargo-ndk + jniLibs 集成，APK 可产出）
- [x] 局域网联机：组播发现（每秒广播）/ 加入 / 主机开局 / 走子转发 /
      哈希校验 + 快照重同步 / 断线重连 / 主机掉线迁移（最小 peer id 晋升）
- [x] 联机逻辑下沉到 Rust 层（`RoomClient` + `NetGame` 桥接，Dart 薄壳化，
      删除 Dart 网层；附无头 `net_server` 二进制）
- [x] 难度分级（搜索深度 + 随机温度，简单/普通/困难/专家）
- [x] 棋盘木质底色 UI（黑/白棋清晰可读）
- [x] 打包脚本：`scripts/build-windows.ps1`（Windows）、`scripts/build-all.ps1`
      （一键 Windows exe + Android APK：Rust 重编 → cargo-ndk 两 ABI →
      flutter build windows/apk → dll 哈希同步校验，自动清理占用 dll 的进程）
- [x] 真机双设备局域网实测（Windows × Android：发现/加入/开局/双向走子/回合标签）
- [ ] 发现层升级：mDNS/NSD 服务发现（对组播被 AP 隔离的网络更稳）
- [ ] 跨 NAT 联机：WebRTC data channel（STUN/TURN）或 QUIC 打洞 + 中继兜底
- [x] Android 打包脚本（一键 cargo-ndk + flutter build apk，并入 `scripts/build-all.ps1`）
- [ ] 通用 MCTS 树复用与多线程
- [x] 四子棋、黑白棋规则接入
- [x] 训练管线（自对弈数据生成 → 手写 f32 Adam 训练 → checkpoint 续训 →
      权重导出加载；模型不入库、打包容忍缺失）
- [x] AI 选择器（难度选择升级：规则档 + AlphaZero，标注算法名）
- [x] 通用 UI 反馈（翻子/落子动画、最后落子标记、胜利连线高亮）

## 开发命令

```powershell
cargo test                                        # Rust 核心测试
cargo run -p boardgame-core --bin selfplay        # 自对弈冒烟
cd app; flutter test                              # Dart 测试
cd app; flutter build apk                         # Android 打包（配置好后）
```