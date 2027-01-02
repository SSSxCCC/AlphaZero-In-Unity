# 棋类合集（Board Game Collection）

几十种热门棋类的人机/局域网对战合集，重构自原 Unity 版 AlphaZero-In-Unity。

开发环境踩坑与调试经验见 [`docs/PITFALLS.md`](docs/PITFALLS.md)（换机/新会话先读它）。
新增棋类按 [`docs/ADDING-A-GAME.md`](docs/ADDING-A-GAME.md) 实施（规则/AI/桥/UI/测试闭环）。

## 断网恢复

- 主机断线：客户端 TCP 链路断开后自动重连（每秒重试，直到主机重新出现）；
  重连握手后主机回发快照，客户端自动 resync，界面显示"对方离线，重连中…"直到恢复。
- 客户端断线：主机收到 `EV_PEER_LEFT`（"已加入"列表移除该玩家）；客户端恢复后
  经主机中继快照重新同步。
- 走子哈希不一致时触发快照 resync（`EV_DESYNC`），两端以主机状态为准重新对齐。
- 主机离开后客户端可被提升为主机（host election），避免房间整体失效。
- 晋升前提是此刻没有其他主机在广播：否则同机双客户端会各自成为主机、
  双方都看不到加入列表（测试 `peer_not_promoted_while_host_announces`）。
- 座位（黑/白）跟随人不跟随角色：创建者拿座位 1、客户端拿座位 2 并在
  Welcome 中下发；晋升/降级/重进都不交换颜色，空出的座位可被原持有者或
  新加入者复用（测试 `seats_stay_with_people_across_promotion`）。
- 原主机回归时自动让位：被提升的客户端发现原主机再次广播后会重连回去并
  降级为客户端（Welcome 即降级），两端重新接回原主机；测试
  `host_return_demotes_promoted_client` 覆盖该路径。
- 主机退出房间即停止广播：其他实例的发现列表约 4 秒内清空（TTL 过滤 4 秒、
  后台清理 6 秒）；凭过期条目点「加入」不会无响应——连接失败后界面提示
  「主机未响应（可能已离开或房间已关闭），自动重试中…」，主机回归即自动重连。
- 客户端整个退出后重进重连：Welcome 后主机回快照 resync，双方棋盘对齐可继续下棋
  （Rust 矩阵测试 `client_exit_and_rejoin_resumes_play`、`host_rejoin_resumes_play`
  覆盖"客户端退出重进""主机掉线回归"两条路径）。
- 重连竞态防护：同一客户端的重复连接（join 循环与健康检查竞态）不会因旧连接
  关闭而误报离线（连接代际守卫，测试 `duplicate_client_connections_keep_link_up`）。
- 人齐停广播：主机在房间满员且无人掉线时停止组播/广播与单播应答，第三方发现
  列表内该房间消失；即使凭缓存地址直连也会被 `Refuse` 拒绝（界面提示主机未响应
  并继续重试），曾连接过的 peer id 允许重新加入（测试
  `full_room_refuses_strangers_and_hides_itself`）。
- 固定 TCP 端口被占用时回落临时端口；同机 peer 可用 `host_tcp_port()` 获知实际
  端口后按地址直连（测试覆盖）。
- 终局同步：分胜负的最后一步连同权威终局状态广播，两端 outcome 与棋盘一致
  （测试 `finished_game_outcome_reaches_both_peers`）；哈希不符触发
  `EV_DESYNC` 并 resync（测试 `hash_mismatch_triggers_desync_and_resync`）。
- 局中返回房间页后可用「返回对局」按钮回到棋局，棋盘状态保持不变。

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
- 五子棋规则 + 线窗启发评估器
- 通用 PUCT MCTS（随机 rollout 版，节点结构为后续接入神经网络预留）
- Negamax + alpha-beta 引擎（第一档棋 / 低难度 AI）
- **AI 难度分级**：简单/普通/困难/专家（候选点搜索 + 深度分级）
- **flutter_rust_bridge 接线**：Flutter UI 只调 Rust 核心（规则 + AI），零规则重复实现
- **五子棋完整可玩（Windows）**：人机对弈、难度选择、重新开局；已构建验证
- **Android 构建打通**：cargo-ndk 交叉编译 arm64-v8a / x86_64 的 `libboardgame_core.so`，
  `flutter build apk --release` 产出可直接安装
- **模拟器低显存调试**：`scripts/run-emulator.ps1` 默认以 SwiftShader 软件渲染 + 可见窗口启动
  （`-gpu guest`），显存净增 ~0（RTX 3080 实测窗口/无头均 <12 MiB），对比宿主 GPU 渲染的 ~1 GiB；
  渲染转移到 CPU/内存（qemu 进程约 3 GiB 系统内存）。`-Headless` 去窗口纯 adb 调试
  （截图/注入/uiautomator 无头全可用）。显存紧张的机器上安卓调试优先用该脚本。
- **局域网联机（逻辑全部在 Rust 层）**：主菜单 → 选棋 → 房间页；主机每秒组播广播
  （239.255.0.1:45678，固定端口被占时自动回落到临时端口并带端口字段回包）；
  列表点击加入；主机点"开始游戏"开局（按加入顺序分配座位 1/2）；TCP 星型拓扑转发走子；
  哈希校验 + 快照重同步；断线自动重连；主机掉线后由最小 peer id 晋升为新主机。
  房间页首屏即有「创建房间（主机）」按钮（早先版本它在页面底部，窗口矮时容易漏点，
  造成"两个客户端互相发现不了"的观感）；客户端加入成功后房间页显示
  「已连接主机，等待主机开始游戏…」（依据 `connected_to_host`，即 TCP 链路已建立），
  掉线重连期间该指示消失并回落到发现列表/重连提示。
  Dart 侧只轮询 `NetGame.drain()` 渲染状态，后续做无 UI 服务器可直接复用
  `RoomClient`（`cargo run -p boardgame-core --bin net_server` 可无头验证）。
  房间页另支持「按地址连接」（对目标 IP 单播探测 12×1s），组播被 AP 隔离时可用。
  平台坑：Android release 清单必须声明 `INTERNET`（缺失时所有 socket 调用返回
  EPERM；该权限只在 debug/profile 清单里自带，release 最易漏）。早期把模拟器
  "客机↔宿主不通" 归因于 slirp NAT，实为同一 EPERM 所掩盖——补权限后模拟器
  slirp 下组播发现/加入/对弈全部走通（真机同网段实测亦通过）。
  主机 TCP 监听优先固定端口 45679（被占才回落临时端口），房间页"按地址连接"
  走该端口的直连 TCP（`join_by_address`），NAT 后发现包丢失时仍可手动加入。
  模拟器（slirp）当主机：guest 的公告被 slirp NAT 成宿主机 LAN IP，而主机 TCP
  端口在 guest 里，同机客户机直连该 IP 必失败、报"主机未响应"；客户机现在直连
  失败时回落 `127.0.0.1:同端口`，回环也失败时自动执行一次
  `adb forward tcp:<port> tcp:<port>`（adb 路径自动探测：`ADB_PATH` /
  `ANDROID_HOME` / `ANDROID_SDK_ROOT` / 默认 SDK 目录 / PATH；emulator 序列号优先；
  每端口每进程仅一次），无需手动命令（实测模拟器主机 + Windows 客户机加入、
  开局、双向走子全通）。
- 自对弈冒烟程序：`cargo run --release -p boardgame-core --bin selfplay`
- 无头联机服务器冒烟：`cargo run -p boardgame-core --bin net_server`
- 测试：Rust 38 项 + Flutter 10 项（含双实例局域网集成测试与真实 Rust 桥接测试），全部通过

## AI 算法路线

按棋类分档，统一 `best_move(state, budget)` 接口，难度 = 搜索预算 + 温度采样：

1. **小棋盘可解类**（四子棋/黑白棋等）：alpha-beta + 置换表 + 残局库，免训练
2. **中等复杂度**（象棋/国际象棋等）：改良 AlphaZero（PUCTSB、树复用、对称增强、
   内置置换表），burn/candle 训练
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
- [ ] 四子棋、黑白棋规则接入
- [ ] 训练管线（自对弈数据生成 → burn 训练 → 权重加载）

## 开发命令

```powershell
cargo test                                        # Rust 核心测试
cargo run -p boardgame-core --bin selfplay        # 自对弈冒烟
cd app; flutter test                              # Dart 测试
cd app; flutter build apk                         # Android 打包（配置好后）
```