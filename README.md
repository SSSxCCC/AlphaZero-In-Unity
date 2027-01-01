# 棋类合集（Board Game Collection）

几十种热门棋类的人机/局域网对战合集，重构自原 Unity 版 AlphaZero-In-Unity。

## 分支说明

| 分支 | 用途 |
|---|---|
| `master` | 主分支。重构成熟后由开发分支覆盖 |
| `legacy-archive` | 旧 Unity 版代码存档（已推送远端），重构覆盖 master 后在此追溯历史 |
| `refactor/boardgame` | 当前开发分支：新架构骨架 |

## 技术栈

- **Rust（`crates/boardgame-core`）**：规则 + AI 的唯一真源。所有棋类实现统一 `Game` trait，
  同一套代码供训练（自对弈数据生成）、运行时 AI、回放日志/联机校验使用。
- **Flutter（`app/`）**：UI 与联机传输层。通过 flutter_rust_bridge 调用 Rust 核心，
  不做任何规则判定。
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
- **局域网联机**：主菜单 → 选棋 → 房间页；主机每秒组播广播（239.255.0.1:45678，
  固定端口被占时自动回落到临时端口并带端口字段回包）；列表点击加入；
  主机点"开始游戏"开局（按加入顺序分配座位 1/2）；TCP 星型拓扑转发走子；
  哈希校验 + 快照重同步；断线自动重连；主机掉线后由最小 peer id 晋升为新主机
- 自对弈冒烟程序：`cargo run --release -p boardgame-core --bin selfplay`
- 联机冒烟程序：`dart run tool/lan_smoke.dart`（app 目录内，双实例走发现→连接→转发）
- 测试：Rust 14 项 + Flutter 5 项（含双实例局域网集成测试），全部通过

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
- [x] 难度分级（搜索深度 + 随机温度，简单/普通/困难/专家）
- [x] 棋盘木质底色 UI（黑/白棋清晰可读）
- [x] Windows 打包脚本 `scripts/build-windows.ps1`
- [ ] 真机双设备局域网实测（Windows × Android）
- [ ] 发现层升级：mDNS/NSD 服务发现（对组播被 AP 隔离的网络更稳）
- [ ] 跨 NAT 联机：WebRTC data channel（STUN/TURN）或 QUIC 打洞 + 中继兜底
- [ ] Android 打包脚本（一键 cargo-ndk + flutter build apk）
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