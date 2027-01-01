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

## Windows 宿主 / 自动化 / 网络

- **git push 走已杀掉的 Clash 代理**（127.0.0.1:7890）报 connect refused：
  用 `git -c http.proxy= -c https.proxy= push` 绕过。
- **窗口自动化**：`SetWindowPos` 移窗后高度会被屏幕夹取，点击前用 `GetWindowRect`
  校准；按钮被裁切时先加高窗口再点。`mouse_event` 左键 down/up 即可触发 Flutter 点击。
- **pktmon 抓包**需提权 cmd；用于证实包是否到达网卡（区分"没发"与"没到"）。

## 联机测试坐标（当前布局，供复跑参考）

- 真机 1080x2400 / 模拟器 1080x2424：主菜单「局域网」≈ (886,357)；房间页加入按钮
  随调试尾行/键盘开合位移（无键盘有列表 ≈ (835,1122)，键盘开有列表 ≈ (835,1250)）；
  TextField ≈ (345,527)；棋盘天元 ≈ (540,1342)、偏右一点 ≈ (677,1342)。
- Windows 窗口 (40,40,1300,960)：主菜单「局域网」≈ (1194,257)；「创建房间（主机）」
  ≈ (687,920)；主机页「开始游戏」≈ (687,837)；棋盘天元 ≈ (678,596)。

## 本机路径（换机后按新路径替换）

- adb：`D:\tool\Android\Sdk\platform-tools\adb.exe`；emulator：同 SDK 下 `emulator.exe`
- flutter：`D:\flutter\bin\flutter.bat`；NDK：`D:\tool\Android\Sdk\ndk\28.2.13676358`
- 真机 wireless adb：`192.168.31.149:<端口>`（重启会变）；AVD：`Pixel_9_API_36`（x86_64）
- 仓库：`D:\work\AlphaZero-In-Unity`，分支 `refactor/boardgame`