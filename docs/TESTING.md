# 测试指南

怎么跑、跑什么、以及历史 bug 的回归清单。架构分层见 [`ARCHITECTURE.md`](ARCHITECTURE.md)，
环境坑见 [`PITFALLS.md`](PITFALLS.md)。

## 运行方式

```powershell
cargo test -p boardgame-core        # Rust 规则 / AI / 联机房间
cd app; flutter test                # Dart UI 无头闭环
```

跑全量前清场（端口占用会致 bind 失败/选举误判）：

```powershell
Get-Process boardgame -ErrorAction SilentlyContinue | Stop-Process -Force
adb -s emulator-5554 forward --remove-all
# 设备上残留的应用房间主机会经 adb forward 应答测试的重连拨号（幻影主机），
# 造成选举/晋升测试假红；跑全量前停掉两端应用：
adb -s emulator-5554 shell am force-stop com.sssxccc.boardgame
adb -s 192.168.31.149:41487 shell am force-stop com.sssxccc.boardgame
```

选举/晋升时序测试在并行高负载下偶发 flaky（AI 自对弈用例占 CPU 60s+）：
失败先复跑确认，复跑仍红才视为真回归；必要时 `--test-threads=1`。

无头冒烟：`cargo run --release -p boardgame-core --bin selfplay`、
`cargo run -p boardgame-core --bin net_server`。

## e2e 组合

- Windows × Windows：双/三实例，验证选举、座位、晋升、满员、隐藏。
- Windows × 模拟器：模拟器当主机时客户机自动回落回环并注册 adb forward，无需手动命令。
- Windows × 真机（同网段 WiFi）：最接近真实 LAN 的组合。
- 步骤与窗口坐标见 PITFALLS「联机测试坐标」节；断言点：发现列表、加入指示、
  开局、双向走子同步、回合标签、断线重连后棋盘一致。

## 回归 bug 目录（新增棋类必须逐条回归）

每条 = 历史 bug 现象 → 期望行为 → 回归点。前 13 条为棋类无关的联机/会话场景，
新增棋类后**全部换用新棋类名重跑一遍**；14-18 为平台/构建/UI 场景。

| # | 场景 | 期望行为 | 回归点 | 覆盖 |
|---|---|---|---|---|
| 1 | 选举双主 | 主机仍在广播时其他客户端不晋升；仅无主机且最小存活 peer id 晋升 | 双客户端同机起房 | `peer_not_promoted_while_host_announces` |
| 2 | 晋升残留横幅 | 客户端晋升为主机后不残留"主机未响应/对方离线"横幅 | 杀主机看晋升视图 | e2e（杀主机） |
| 3 | 座位跟随人 | 黑/白存于人：晋升/降级/重进不换色；空位可复用 | 三实例杀主机换人 | `seats_stay_with_people_across_promotion` + e2e |
| 4 | 原主机回归让位 | 被晋升者重连原主机并经 Welcome 降级，双端 resync | 主机回归 | `host_return_demotes_promoted_client` |
| 5 | 主机断线重连 | 客户机每秒重试；恢复后快照 resync、续棋 | 杀主机再起 | `host_rejoin_resumes_play`、`client_link_down_and_auto_reconnect` |
| 6 | 客户退出重进 | Welcome 后快照 resync，双端棋盘对齐续棋 | 客户整退重进 | `client_exit_and_rejoin_resumes_play` |
| 7 | 重复连接竞态 | join 循环与健康检查竞态不误报离线 | 连接代际守卫 | `duplicate_client_connections_keep_link_up` |
| 8 | 满员隐藏与拒绝 | 满员无人掉线停播；第三方列表消失；陌生人直连 Refuse；旧 peer 可重进 | 三实例第三个体 | `full_room_refuses_strangers_and_hides_itself` |
| 9 | 主机退出隐藏房间 | 停播；他端列表约 4s 清空；过期条目加入提示"主机未响应…重试"，回归即重连 | 杀主机后观察列表 | e2e |
| 10 | 哈希不一致 resync | 走子哈希不符 → `EV_DESYNC` → 主机快照重同步 | 注入坏哈希 | `hash_mismatch_triggers_desync_and_resync` |
| 11 | 终局同步 | 胜着连同权威终局广播，双端 outcome/棋盘一致 | 下满胜局 | `finished_game_outcome_reaches_both_peers` |
| 12 | 端口回落 | 固定 TCP 端口被占回落临时端口并带端口回包；同机按 `host_tcp_port()` 直连 | 占 45679 起房 | Rust 集成 |
| 13 | 模拟器 slirp 主机 | 同机客户机直连失败回落回环 + 自动 adb forward；双向走子通 | 模拟器当主机 | e2e |
| 14 | release EPERM | release 清单含 INTERNET，APK 内 socket 全通 | 检查清单 + 真机 e2e | 构建检查 |
| 15 | frb 哈希同步 | 改 Rust API 后重生成+重编，启动无 `Bad state: Content hash` | 改 API 后跑 Dart 测试 | 构建流程 |
| 16 | 首屏与连接指示 | 创建按钮首屏可见；加入后显示"已连接主机…" | 矮窗口 + 加入 | Dart widget / e2e |
| 17 | 返回对局 | 局中回房间页再返回，棋盘不变 | 局中返回再返回 | e2e |
| 18 | AI 合法与可复现 | 各难度返回合法着法；同 seed 可复现 | 各难度自对弈 | Rust 单元 |
| 19 | 通用 UI 反馈 | 每方最后落子有圆环标记；落子/翻子有动画（黑白棋翻子可读为"对方落子+我方翻子"）；终局高亮胜利连线（五子棋 5 格/四子棋 4 格） | 三棋人机+联机各走几步截图核对 | e2e + `boardDiff` 单测 |
| 20 | AlphaZero 工作流 | 训练导出模型可被运行时加载；checkpoint 续训续接迭代计数；搜索着法合法且策略份额归一；AI 选择器在有模型时出现 AlphaZero 项并标注算法 | `cargo test -p az-core`（导出+续训）、`boardgame-core` az/api 单测、e2e 选择器截图 | Rust 单元 + e2e |

## 新增棋类后的回归流程

1. 规则/AI 单元测试按新棋类补齐（见 ADDING-A-GAME 第 6 节）。
2. 上表 1-13 条换用新棋类名逐条重跑（Rust 集成改游戏名；e2e 用新棋类起房）。
3. 14-18 按原场景跑一遍（平台无关部分直接复用）。
4. 全部通过后在本文件「回归结论」追加新棋类一行结论（日期 + 结果），并按 AGENTS.md
   规则在同一笔 commit 更新本文档与 ADDING-A-GAME.md。

## 回归结论（按棋类）

| 棋类 | 日期 | 结果 |
|---|---|---|
| 五子棋 | 2027-01-02 | 1-13 全过（基线 + 参数化回归）；14-18 过；e2e 人机/局域网双向同步过 |
| 四子棋 | 2027-01-02 | 1-13 全过：desync/reset/endgame 三棋参数化重跑过；e2e 人机 + 局域网（手机主机/模拟器客）双向同步过；14-18 过 |
| 黑白棋 | 2027-01-02 | 1-13 全过：同上参数化回归；e2e 人机（含 pass 归一后 AI 跟进）+ 局域网双向同步过；14-18 过 |

参数化回归说明：`net/game.rs` 三个联机测试对三棋循环重跑（游戏名取精确键）；
发现主机按 peer id 挑选避免并发互抢；黑白棋重置断言比对初始占位格而非空盘。

UI 反馈回归（条目 19，2027-01-02）：黑白棋人机 e2e 截帧确认翻子挤压动画中间帧
与双方最后落子青环；五子棋人机 e2e 截帧确认终局黄色高亮胜利连线（AI 斜线五连）
与双方最后落子青环。`boardDiff` 单测 + `api` 会话单测（`session_tracks_last_moves_per_seat`、
`session_reports_win_line_and_markers_for_all_games`、`session_marks_cell_zero_as_last_move`）
覆盖逻辑层。环境注意：跑全量/座位测试前需停掉两端设备上的应用（残留房间主机经
adb forward 应答会造成选举假红），见上文清场步骤。

AlphaZero 回归（条目 20，2027-01-02）：`az-core` 单测覆盖训练导出模型与
checkpoint 续训；`az` 单测覆盖模型文件往返与搜索合法性/策略归一；e2e 确认
AI 选择器列出规则三档 + AlphaZero（标注算法名）且选中后推理应答正常。
已知坑：cell 索引 0 与"无最后落子"哨兵冲突曾使角上落子无环，已改 `u32::MAX`
哨兵并加单测。
Legacy conv network restoration (item 21, 2027-01-02): new `conv.rs` in
boardgame-core restores the old project's legacy-scale network (3x3 conv
trunk 32/64/128 + 1x1 policy conv -> FC over cells + 1x1 value conv ->
FC(64) -> FC(1) tanh, four input planes) in an AZM2 container; `conv_train.rs`
in az-core adds CPU backprop, self-play, Adam, checkpoint resume and the
overfit guard, exposed via `az-train --conv`; the runtime GameSession picks
AZM2 (conv) or AZM1 (MLP) automatically. GPU (wgpu feature): forward and
backward kernels verified against CPU — forward parity relative 1e-4,
gradient parity exact on positions with stones; CPU backprop checked against
finite differences. Known edge case: GPU backward on the empty board needs a
second look (docs/COMPARISON.md). The `az-burn` crate is the burn 0.20.1
wgpu-backend solution: 6/6 tests, CLI end-to-end on GPU and CPU paths.
Note: `net::` timing tests occasionally time out under parallel load and
pass in isolation.

Toolchain and burn migration (item 22, 2027-01-03): rust stable updated 1.91
-> 1.101.0 via the rsproxy rustup mirror (RUSTUP_DIST_SERVER/RUSTUP_UPDATE_ROOT
user env fixed to `https://rsproxy.cn` and `https://rsproxy.cn/rustup`).
Solution A (hand-written wgpu) removed: `gpu` modules in `conv.rs`/`az.rs`,
the `gpu`/`wgpu` cargo features, GPU gradient dispatch and kernel parity
tests; CPU trainers and runtime model selection unchanged and still green.
`az-burn` migrated to burn 0.22.1 runtime-Device API (non-generic modules,
autodiff as a device decorator, wgpu 30 async adapter probe with a hand-rolled
block_on): 6/6 tests green including GPU parity on the RTX 3080, CLI
end-to-end GPU and CPU exports verified against `ConvNet::load` (max diff
< 4e-8). Dependency notes: direct wgpu pinned to 30 to keep one wgpu/windows
stack; `cargo update -p windows@0.61.3 --precise 0.62.2` recorded in the
lock to fix the wgpu-hal 30 dx12 build.
