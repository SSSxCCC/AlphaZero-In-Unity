# 项目架构

棋类合集的整体架构与内部机制说明。环境坑见 [`PITFALLS.md`](PITFALLS.md)，
新增棋类见 [`ADDING-A-GAME.md`](ADDING-A-GAME.md)，构建命令见 README「构建」节。

## 设计原则

- **单一真源**：规则、AI、联机全部在 Rust 核心；Flutter 是薄壳 UI，只渲染与转发点击；
  训练（自对弈数据）、运行时 AI、回放/联机校验共用同一份代码，杜绝漂移。
- **AI 全闭环**：开发 → 测试 → 打包不需要人工介入（`cargo test` / `flutter test` / 构建脚本）。
- **平台一等支持**：Windows 桌面与 Android 同代码同桥接；无编辑器依赖。

## 代码分层

| 层 | 位置 | 职责 |
|---|---|---|
| Rust 核心 | `crates/boardgame-core` | 规则、AI、联机房间、frb 桥接口 |
| 桥接生成物 | `crates/boardgame-core/src/frb_generated.rs`、`app/lib/bridge/*` | Dart ↔ Rust 自动绑定 |
| Flutter UI | `app/lib` | 菜单、棋盘渲染、房间页、状态轮询 |
| 脚本 | `scripts/` | 三平台构建、模拟器低显存启动 |

Rust 核心模块：

- `src/game.rs`：`Game` trait 契约（`name/initial/is_terminal/legal_moves/apply/hash`）、
  `GameState`（行主序 `u8` 棋盘、`to_move`、`history`）、`replay_hashes` 回放契约。
- `src/games/<name>.rs`：各棋类规则 + `Evaluator` 启发式（模板：五子棋）。
- `src/alphabeta.rs`：通用 negamax + alpha-beta（`dyn Game` + `dyn Evaluator`）。
- `src/mcts.rs`：通用 PUCT MCTS（随机 rollout，节点结构预留神经网络）。
- `src/ai.rs`：按棋类的搜索入口、候选剪枝、难度档位（深度 + seed 随机）。
- `src/net/protocol.rs`：线上消息编解码（公告、Hello/Welcome、走子、开局、快照、拒绝）。
- `src/net/room.rs`：`RoomClient`——发现、TCP 星型、选举/晋升/降级、座位、重同步、TTL、满员隐藏。
- `src/net/game.rs`：`NetGameCore`——规则核心与房间传输的 glue（无 frb 属性）。
- `src/api.rs`：frb 面——会话（人机）、`NetGame`（联机）、`Snapshot`、`game_list`。
- `src/bin/selfplay.rs`、`src/bin/net_server.rs`：无头冒烟（自对弈 / 无 UI 服务器）。

Flutter 侧：

- `main_menu.dart`：按 `game_list()` 出棋类列表，人机/局域网入口。
- `game_page.dart`：通用网格棋盘渲染（`size` 来自快照）、状态与回合标签、难度下拉。
- `room_page.dart`：房间流程（创建/发现/加入/按地址连接/连接指示/调试尾行）。
- `session.dart` / `net_session.dart` / `fake_session.dart`：会话注入点（人机 / 联机 / 测试替身）。
- `bridge/*`：frb 生成物，UI 只调这些接口，零规则重复。

## 数据流

单机：UI 点击 → `play_human`/`play_ai` → Rust 规则落子 → `Snapshot` → frb → UI 渲染。
联机：UI 点击 → `play_local` → Rust 落子并经房间中继广播走子 → 对端应用并比对哈希 →
双端各自渲染快照；Dart 只轮询 `NetGame.drain()` 取事件，不做任何判定。

## 联机架构

- **发现**：UDP 组播 239.255.0.1:45678 + 受限广播；公告带 peer id、游戏名、端口；
  条目 TTL 4 秒、后台清理 6 秒；满员且无人掉线时停播（第三方列表消失）；
  「按地址连接」单播探测应对 AP 组播隔离。
- **传输**：TCP 星型拓扑。主机监听 45679（被占回落临时端口并在公告带端口），
  客户机出站连接主机，主机中继走子与快照；无 mesh、无全局状态。
- **选举**：housekeeping 每 2 秒；晋升条件为此刻无其他主机广播、曾连接/见过主机、
  且自己是存活最小 peer id；原主机回归时被晋升者重连回去并经 Welcome 降级让位。
- **座位**：黑/白存于人（`peer_seats`），创建者槽 1、客户端槽 2，经 Welcome 下发；
  晋升/降级/重进不交换颜色；断线释放座位可复用。
- **一致性**：每步带状态哈希；不一致触发 `EV_DESYNC` → 主机快照重同步；
  终局最后一步连同权威终局状态广播，双端 outcome 一致。
- **NAT / 模拟器**：slirp 下 guest 公告的源 IP 被 NAT 成宿主机 LAN IP，同机客户机
  直连必失败；客户机回落 `127.0.0.1:同端口`，回环也失败时自动执行一次
  `adb forward tcp:<port> tcp:<port>`（adb 路径自动探测、emulator 序列号优先、
  每端口每进程一次），无需手动命令。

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

## AI 架构

按棋类分档，统一 `best_move(state, budget)` 方向演进，难度 = 搜索预算 + 温度采样：

1. 小棋盘可解类（五子棋/四子棋/黑白棋）：negamax + alpha-beta + 候选剪枝，免训练；
   终端分必须压过评估器权重（否则搜索重"形状"轻胜负）。
2. 中等复杂度（象棋/国际象棋）：改良 AlphaZero（PUCTSB、树复用、对称增强、置换表）。
3. 带运气类（Ludo/双陆棋）：MCTS chance node + rollout。

难度档位 `Difficulty`（简单/普通/困难/专家）= 搜索深度 + seed 随机性；seed 由会话
LCG 推进，保证测试与回放可复现。

### AlphaZero 工作流（`crates/az-core`）

纯 Rust、无外部深度学习框架：网络为手写 f32 小模型（输入=双方棋子两平面，
单 ReLU 隐层，策略头按格输出 + 价值头 tanh），运行时与训练共用
`boardgame_core::az::AzNet` 的模型文件（magic `AZM1`：JSON 头 + f32 小端数组）。

- **训练**（`az-core::train`，CLI `az-train`）：PUCT 自对弈（根节点 Dirichlet 噪声）
  → 回放缓冲 → 手写 Adam 小批训练 → holdout 对局（对当前最优/规则 AI）胜率评估；
  胜率创新高才更新"最优"，连续 `patience` 次无提升早停（防过拟合），
  每轮写 checkpoint（`AZC1`：元数据 + 权重 + Adam 一/二阶矩）支持断点续训。
- **运行时**：`GameSession::play_ai_spec(id)`；`id == "az"` 时对训练模型跑 PUCT，
  模型缺失自动回落规则 AI；`ai_options(game)` 列出规则档 + AlphaZero（有模型才出现），
  UI 选择器按 `label · algorithm` 显示。
- **模型分发**：`models/` 不入库；打包脚本有模型则捆绑（Windows 放 exe 旁 `models/`、
  Android 进 `app/assets/models`），启动时 Dart 把资产拷到可写目录并
  `set_models_dir` 注入；无模型照常打包，AI 列表只剩规则 AI。
- **设备**：推理接口预留 GPU 优先 / CPU 回退（`forward_preferring_gpu`）；
  训练当前为 CPU f32（小网络足够），GPU 训练路径留待显存充裕时启用。

## 测试架构

- Rust 单元：规则契约（合法走法/终局/哈希确定性）、评估器、AI 合法性与可复现。
- Rust 集成：双 `RoomClient` 矩阵覆盖断线/晋升/座位/重同步/满员/竞态（见上节引用）。
- Dart widget：`fake_session.dart` 注入快照渲染，断言点击换算与状态标签。
- 无头冒烟：`selfplay`（自对弈）、`net_server`（无 UI 服务器）。
- 双端 e2e：Windows×Windows、Windows×Android 真机/模拟器 LAN 全流程
  （发现/加入/开局/走子/断线重连），坐标与窗口布局见 PITFALLS「联机测试坐标」。
- 跑全量前清场：杀残留 boardgame 进程 + `adb -s emulator-5554 forward --remove-all`；
  选举时序测试并行下偶发 flaky，失败先复跑。

## 构建与产物架构

- 三脚本（`build-android.ps1` / `build-windows.ps1` / `build-all.ps1`）统一流水线：
  Rust 重编 → 平台打包（Windows dll / Android 双 ABI so）→ 哈希同步校验。
- frb 改动流程：改 Rust API → `flutter_rust_bridge_codegen generate ...` →
  `cargo build -p boardgame-core` → 重打产物（否则 content hash 不同步）。
- 产物语义：`boardgame.exe` 只是 C++ 壳，Dart 在 `data\app.so`、Rust 在
  `boardgame_core.dll`；Android 的 `libboardgame_core.so` 由脚本现编不入库。