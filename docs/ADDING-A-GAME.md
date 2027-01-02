# 新增棋类游戏指南

目标：在"Flutter UI + Rust 核心单一真源"的架构下，以五子棋为模板，新增一个棋类
（下文以四子棋 connect4 为示例名）。全程不改网络层与房间层——它们只认
`u32` 走子索引、棋盘字节快照与状态哈希，与具体棋类无关。

## 0. 架构速览（改哪里、不改哪里）

- `crates/boardgame-core`：规则、AI、联机房间、frb 桥接口。唯一真源。
  - `src/game.rs`：`Game` trait 契约 + `GameState`（board 行主序 `u8`、
    `to_move` 1/2、`history`）+ `replay_hashes` 契约。
  - `src/games/<name>.rs`：每个棋类的规则 + 启发式评估器。
  - `src/alphabeta.rs`：通用 negamax+alpha-beta（`dyn Game` + `dyn Evaluator`）。
  - `src/ai.rs`：按棋类的搜索入口与难度档位。
  - `src/api.rs`：frb 面（会话、快照、`game_list`）。
  - `src/net/*`：房间/传输，游戏无关。
- `app/lib`：Flutter UI。`main_menu.dart` 按 `game_list()` 出列表；
  `game_page.dart` 的棋盘渲染对"网格 + 每格棋子码"通用（`size` 来自快照）。
- 不改：`src/net/room.rs`、`protocol.rs`、UI 的房间页与传输轮询逻辑。

## 1. 规则层：实现 `Game` trait

新建 `crates/boardgame-core/src/games/connect4.rs`，并在 `games/mod.rs` 加
`pub mod connect4;`。契约（见 `src/game.rs`）：

```rust
pub trait Game: Send + Sync {
    fn name(&self) -> &'static str;          // 稳定字符串：公告/房间过滤靠它
    fn initial(&self) -> GameState;          // board 初值 + 先手 to_move=1
    fn is_terminal(&self, s: &GameState) -> Option<Outcome>; // 进行中返 None
    fn legal_moves(&self, s: &GameState) -> Vec<u32>;
    fn apply(&self, s: &GameState, m: u32) -> GameState;     // 换 to_move、推 history
    fn hash(&self, s: &GameState) -> u64;    // 确定性内容哈希
    fn win_line(&self, s: &GameState) -> Option<Vec<usize>>; // 胜利连线格（UI 高亮）
}
```

要点：
- `board` 用行主序 `u8`：`EMPTY=0`，玩家码 1/2（>2 人游戏可扩展码表）。
  落子索引约定为 `cell(r,c)`，与 UI 点击坐标换算一致。
- **超出棋盘的状态**（吃子、王车易位标志等）要么编进 board 字节的高位/附加区，
  要么扩展 `GameState` 字段；无论哪种，`hash` 必须覆盖全部可变状态，否则
  联机防作弊（哈希比对/快照重同步）会漏检。
- `hash` 用 `fnv1a(board ++ to_move)` 起步即可；确定性是硬要求（跨端一致、
  断线重同步都靠它）。
- 同时实现 `Evaluator`（`alphabeta.rs` 的 trait）：静态评估，正值利当前评估方。
  模板见 `GomokuEvaluator`（连珠窗口指数计分）。
- **`win_line` 必做**：终局时返回构成胜利的那串格子（五子棋 5 格、四子棋 4 格），
  UI 靠它高亮"为什么赢"；非连线胜负（黑白棋比子数）保持默认 `None` 即可。

## 2. AI 层：搜索入口

在 `src/ai.rs` 增加 `<name>_ai_move(g, s, difficulty, seed) -> Option<u32>`：
- 候选剪枝：邻域格（五子棋模板 `candidate_moves`）或列/边集合（四子棋按列）。
- 搜索：直接复用通用 `alphabeta::negamax(g, eval, s, depth, alpha, beta)`；
  需要更深档位时参考 `negamax_c` 的终端分加权写法。
- 难度 = 深度 + 随机性：`Difficulty::depth()` 已给 1..4；随机项用入参 `seed`
  保证可复现（测试与回放依赖确定性）。
- 大棋盘/大分支比（围棋类）走 `src/mcts.rs` 的同款入口约定，后续替换实现。
- 小分支棋类（四子棋/黑白棋已这么做）可直接用通用入口
  `ai::search_move(g, eval, s, difficulty, seed)`：即时胜 shortcut + Easy
  随机 + 根节点 negamax（`negamax_dyn`），无需每棋类写入口。

## 3. 会话与 frb 桥

`src/api.rs`：
- `game_list()` 追加新名字（UI 主菜单与房间过滤都读它）。
- 会话：`GameSession` 已泛化为持 `Box<dyn Game>` + `Box<dyn Evaluator>`。
  新棋类在 `build_game(name)` 加一个分支即可；有换边/pass 语义的棋类
  （如黑白棋）在 `normalize_state` 里追加分支（snapshot/play_human/play_ai
  读取与落子前都会先 normalize）。
- `NetGameCore::new(my_peer_id, my_name, game)` 已把 `game` 传给
  `GameSession::new`，房间层与 `src/net/game.rs` 无需改动。
- `Snapshot` 含 board/size/height/col_mode/to_move/history/outcome/hash；
  重力类棋（列落子）置 `column_moves()=true`，UI 按列索引发送走法。
- UI：`main_menu.dart`/`room_page.dart` 的 `_gameLabel` 加中文名；
  `GomokuPage` 传 `game:` 参数（人机模式按名建会话）。

改完 Rust API 后必须重生成桥并重编，否则 Dart 侧 content hash 不同步：

```powershell
$env:PATH = "D:\flutter\bin;" + $env:PATH
flutter_rust_bridge_codegen generate -r crate::api -d app/lib/bridge --rust-root crates/boardgame-core
cargo build -p boardgame-core
```

## 4. UI 层

- `main_menu.dart`：`_gameLabel` 加中文名映射；列表由 `game_list()` 自动驱动，
  人机/局域网按钮已通用。
- `game_page.dart`：棋盘渲染对"网格 + 每格棋子码"通用（`size` 来自快照、
  点击换算 `r*size+c`），新棋类传 `titlePrefix` 即可复用；需要特殊视觉
  （翻子、叠子、非网格落点）时新增 painter 或页面，不要改通用路径。
- **通用 UI 反馈（新棋类自动获得，无需额外代码）**：painter 从快照字段驱动——
  `lastMoves`（每方最后落子）画青色圆环标记、`winCells`（`Game::win_line`）
  高亮胜利连线、相邻快照 `boardDiff` 驱动落子缩放/翻子挤压动画。重力棋（列索引）
  的标记由 painter 解析列顶石位置。新棋类只要 `win_line` 正确即全覆盖。
- 座位/回合标签（`seat` 驱动"你的回合/对方回合"）按 1/2 玩家语义通用；
  >2 人游戏需扩展标签逻辑。

## 5. 联机层（确认即可，不改代码）

房间公告带 `game=<name>` 字段，发现列表按游戏名过滤——新棋类的房间与五子棋
房间天然隔离。传输只交换：走子 `u32`、快照（board/to_move/outcome）、哈希
比对与 `EV_DESYNC` 重同步、座位分配、晋升重连。全部游戏无关。

## 6. 测试闭环（每层都要有）

- 规则单测（Rust）：脚本化棋序列断言 `legal_moves`/`is_terminal`/`apply`；
  哈希确定性与敏感性（改一格哈希变）；`replay_hashes` 往返。
- AI 单测（Rust）：各难度返回合法着法；同 seed 可复现。
- 房间集成（Rust）：复用现有双客户端模板（见 `seats_stay_with_people_across_promotion`、
  `host_drop_promotes_peer`），换游戏名即可验证座位/晋升/重同步。
- **参数化联机回归**：`net/game.rs` 的 desync/reset/endgame 三个测试按游戏名循环
  （`hash_mismatch_triggers_desync_and_resync` 等）。新增棋类必须：
  1. 在 `first_move`/`initial_nonempty`/`winning_moves` 三个辅助函数补该棋的
     开局着法码、初始占位格（空盘为 `vec![]`）、终局着法序列；
  2. 把该棋名加进三个 wrapper 测试的循环数组（peer id 互不重复）；
  3. 游戏名必须是 `build_game` 的精确键——房间发现按游戏名过滤，且并发测试
     同游戏名会互抢主机，发现后必须按 host peer id 挑选（模板已用 `find`）。
- Dart widget 测试：用 `fake_session.dart` 注入快照渲染新棋盘，断言点击换算。
- 无头冒烟：`cargo run --release -p boardgame-core --bin selfplay`（自对弈）、
  `cargo run -p boardgame-core --bin net_server`（无房间服务器）。
- 跑全量前：杀残留 boardgame 进程 + `adb -s emulator-5554 forward --remove-all`
  （端口占用致 bind 失败/选举误判）；选举时序测试并行下偶发 flaky，失败先复跑。
- **回归**：读 [`TESTING.md`](TESTING.md)「回归 bug 目录」，1-13 条联机/会话场景
  换用新棋类名逐条重跑，14-18 按原场景跑一遍；结果回写 TESTING.md。

## 7. 构建与真机/模拟器闭环

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-android.ps1   # APK（cargo-ndk 双 ABI 现编）
powershell -ExecutionPolicy Bypass -File scripts\build-windows.ps1   # Windows exe
powershell -ExecutionPolicy Bypass -File scripts\build-all.ps1       # 两者 + dll 哈希同步校验
```

联机 e2e：双实例（Windows 或模拟器+Windows）创建/加入/开局/走子/断线重连，
坐标与窗口布局参考 `docs/PITFALLS.md`「联机测试坐标」节。模拟器当主机时客户机
会自动回落回环并注册 `adb forward`，无需手动命令。

## 8. 清单（逐项勾掉即完成）

1. `games/<name>.rs`：`Game` + `Evaluator`，`games/mod.rs` 注册。
2. `ai.rs`：搜索入口；`alphabeta` 或 `mcts` 复用。
3. `api.rs`：`game_list()` 追加；会话（具体或泛化）；`net/game.rs` 分发。
4. frb 重生成 + `cargo build`。
5. `main_menu.dart` 标签映射；`game_page.dart` 复用或新 painter。
6. 六层测试全绿（规则/AI/房间/Dart/无头/双端 e2e）。
7. 回归：按 `docs/TESTING.md`「回归 bug 目录」对新棋类跑全部场景并回写结果。
8. 三脚本出包；LAN 与断线重连实测通过。

常见坑速查见 `docs/PITFALLS.md`（frb 哈希不同步、cargo-ndk 静默失败、
UIA 坐标漂移、slirp 主机不对称、测试端口占用等）。