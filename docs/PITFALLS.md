# 踩坑记录（环境 / 工具链 / 调试经验）

记录本机开发中踩过的坑与结论，供换机或新会话时快速恢复上下文。
按主题分组；每条尽量给出"现象 → 根因 → 处置"。

## Android / MIUI 真机

- **release 包所有 socket 调用 EPERM**：`AndroidManifest.xml` 的 `main` 清单缺
  `INTERNET` 权限（flutter 模板只在 debug/profile 清单里自带）。现象：UDP/TCP 创建
  即 `PermissionDenied, Operation not permitted`，发现列表永远空。处置：main 清单
  补 `<uses-permission android:name="android.permission.INTERNET"/>`。
  连带误判：早期把模拟器/真机不通归咎 slirp/防火墙，实为该 EPERM 掩盖。
- **MIUI `am force-stop` / shell kill 经常不杀进程**：安装后"测试"可能跑旧实例。
  处置：循环 `force-stop` 直到 `pidof` 为空再 `am start`。
- **MIUI 注入点击需开发者选项「USB 调试（安全设置）」**：否则 `input tap` 报
  `SecurityException INJECT_EVENTS`；`sendevent /dev/input/event*` 亦 Permission denied。
  **开启该开关后必须重启手机才生效**；重启后无线 adb 的 ip:端口通常会变，
  需按新地址重连（`adb connect`）。重连后若首次注入仍偶发失败，再重连一次无线 adb
  即可恢复（实测换端口后成功）。
- **release 包 `debugPrint` 不可见、`run-as` 不可用**：诊断靠 Rust 侧 nlog 落盘
  （`/sdcard/Android/data/<pkg>/files/bg_net.log`）+ 房间页 UI 调试行。
- **无线 adb 端口重启会变**：重连需新 `ip:port`（`adb connect`）。

## 构建 / flutter_rust_bridge

- **frb 内容哈希不同步**：Rust 或桥接口变更后必须重编 Rust 并重打 APK/EXE，
  否则启动即 `Bad state: Content hash ...`。
- **`flutter build windows` 不重编 Rust cdylib**：exe 新 dll 旧 → 哈希不同步。
  处置：手动 `cargo build --release -p boardgame-core` 后把
  `target\release\boardgame_core.dll` 拷进 `app\build\windows\x64\runner\Release\`
  （拷前先杀 boardgame 进程，否则文件占用）。
- **`cargo ndk` 不支持 `--manifest-path`**（报 Failed to load Cargo.toml）：
  必须先 `cd crates\boardgame-core` 再跑；静默失败会留下旧 .so，jniLibs 的
  arm64/x86_64 都要更新。
- Android 交叉编译需 `ANDROID_NDK_HOME` 指向 NDK；gradle 不会自动重编 Rust。

## Android 模拟器

- **slirp NAT 其实是通的**：组播/单播发现、TCP 星型拓扑在 slirp 下均可工作；
  早期"客机↔宿主不通"是 release EPERM 所掩盖。
- **netsimd 忽略 eth 的 `-net-tap`**（该模拟器版本 eth TAP 不可用）；`-wifi-tap`
  无载波。真桥接需换模拟器修订版，或直接用 slirp（默认即可）。
- **显存**：默认宿主 GPU 渲染约 1 GiB 显存（曾爆显存卡死 Strata）。
  `-gpu guest`（SwiftShader 软件渲染）窗口/无头均 <12 MiB 净增；窗口化不再额外吃显存。
  脚本 `scripts/run-emulator.ps1` 默认窗口+软件渲染，`-Headless` 纯 adb。
- **内存**：窗口与无头都约 3 GB（qemu WS ~3.4 GB、私有 ~2 GB = AVD `hw.ramSize`
  用满）。`-Headless` 降不了；要省只能调低 hw.ramSize（现 2048，再低怕 LMK 杀应用）
  或不用时 `adb -s emulator-5554 emu kill` 整块拿回。
- 无头模式下 adb 截图/注入/uiautomator 全部可用，自动化不受影响。
- **模拟器当"主机"时可达性不对称**：guest→host 方向（TCP/组播）通，host→guest
  无路由；且 guest 的公告被 slirp NAT 成宿主机 LAN IP，同机客户机直连该 IP 的
  45679 必失败（宿主上没人监听），表现为"主机未响应"。处置：客户机直连失败回落
  `127.0.0.1:同端口`，回环也失败时自动执行一次 `adb forward tcp:<port> tcp:<port>`。
- **`adb forward` 只监听 127.0.0.1**：LAN IP 同端口仍 refused；多设备时不带 `-s` 的
  `adb forward` / `forward --remove-all` 报 `more than one device/emulator`，
  必须 `adb -s emulator-5554 ...`（真机与模拟器同时在线是常态）。

## Windows 宿主 / 自动化 / 网络

- **git push 走已杀掉的 Clash 代理**（127.0.0.1:7890）报 connect refused：
  用 `git -c http.proxy= -c https.proxy= push` 绕过。
- **窗口自动化**：`SetWindowPos` 移窗后高度会被屏幕夹取，点击前用 `GetWindowRect`
  校准；按钮被裁切时先加高窗口再点。`mouse_event` 左键 down/up 即可触发 Flutter 点击。
- **Flutter 语义树在 UIA 下不完整**：按窗口 `FromHandle` 只暴露 FLUTTERVIEW Pane、
  拿不到按钮节点（root 级搜索也不稳定）；且按钮 Y 坐标随状态卡高度漂移（调试尾行、
  连接指示增减都会推按钮）。处置：点击前截屏实测坐标再 `mouse_event`，或点完截图确认；
  不要硬编码一次成功的坐标复用。模拟器 tap 用 qemu 进程 `GetWindowRect` 取窗口矩形
  再换算客户机坐标（模拟器窗口有边框/标题栏偏移）。
- **pktmon 抓包**需提权 cmd；用于证实包是否到达网卡（区分"没发"与"没到"）。

## 联机测试坐标（当前布局，供复跑参考）

- 真机 1080x2400 / 模拟器 1080x2424：主菜单「局域网」≈ (886,357)；房间页加入按钮
  随调试尾行/键盘开合位移（无键盘有列表 ≈ (835,1122)，键盘开有列表 ≈ (835,1250)）；
  TextField ≈ (345,527)；棋盘天元 ≈ (540,1342)、偏右一点 ≈ (677,1342)。
- Windows 窗口 (40,40,1300,960)：主菜单「局域网」≈ (1194,257)；「创建房间（主机）」
  ≈ (687,920)；主机页「开始游戏」≈ (687,837)；棋盘天元 ≈ (678,596）。
- Windows 窗口 (0,0,1100,1500)（双/三实例常用布局）：「局域网」chip ≈ (947,220)；
  「创建房间（主机）」≈ (545,797)（随状态卡高度漂移 ±40，先截屏确认）；客户端
  「加入」≈ (903,967)；主机「开始游戏」≈ (545,963)；棋盘左上格 ≈ (74,349)。
  第二实例放 (1200,0) 同尺寸，坐标加 1200。
- 模拟器窗口 500x1000：「开始游戏」≈ 窗口内 (107,620)；棋盘左上格 ≈ (51,377)；
  主菜单「局域网」chip 在主菜单行右侧。

## 测试环境（跑全量测试前）

- **残留进程/转发占端口致 cargo 测试异常**：上轮 boardgame.exe 残留占 45678/45679，
  `adb forward tcp:45679` 也让宿主监听 45679，全量跑时出现 bind 失败/选举误判。
  处置：跑全量前 `Get-Process boardgame | Stop-Process -Force` +
  `adb -s emulator-5554 forward --remove-all`。
- **选举/晋升时序测试并行下 flaky**：AI 自对弈用例占 CPU 60s+，全量并行时
  `seats_stay_with_people_across_promotion`、`host_return_demotes_promoted_client`
  等偶发超时失败，单跑即过。处置：全量失败先复跑确认，勿直接改代码；必要时
  `--test-threads=1`。

## 仓库历史 / 大文件

- **重写历史移除已提交大文件**：`git filter-repo` 未安装时用内置
  `git filter-branch --index-filter` 删路径 + 删 `refs/original/*` +
  `git reflog expire --expire=now --all` + `git gc --prune=now` 才真正缩小
  （实测 .git 27.1 MB → 4.5 MB）。重写后必须 `git push --all --tags --force`，
  并用新克隆验证无残留、体积正确。
- **构建产物 `.so` 不入库**：jniLibs 双 ABI 的 `libboardgame_core.so` 由
  `scripts/build-android.ps1`（cargo-ndk）/`build-all.ps1` 现编现放，`.gitignore`
  排除该目录；克隆者自行编译。exe 同理是 C++ 壳，Dart 在 `data\app.so`、Rust 在 dll。

## 本机路径（换机后按新路径替换）

- adb：`D:\tool\Android\Sdk\platform-tools\adb.exe`；emulator：同 SDK 下 `emulator.exe`
- flutter：`D:\flutter\bin\flutter.bat`；NDK：`D:\tool\Android\Sdk\ndk\28.2.13676358`
- 真机 wireless adb：`192.168.31.149:<端口>`（重启会变）；AVD：`Pixel_9_API_36`（x86_64）
- 仓库：`D:\work\AlphaZero-In-Unity`，分支 `refactor/boardgame`