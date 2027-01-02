# 一键构建：Windows 可执行文件 + Android APK（Rust 核心重编并打包进两种产物）
# 用法: powershell -ExecutionPolicy Bypass -File scripts\build-all.ps1
# 内部依次调用 build-android.ps1 与 build-windows.ps1，最后校验 dll 同步。
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent

Write-Host "== 1/3 Android APK =="
& "$PSScriptRoot\build-android.ps1"

Write-Host "== 2/3 Windows exe =="
& "$PSScriptRoot\build-windows.ps1"

Write-Host "== 3/3 verify artifact sync =="
$src = (Get-FileHash "$root\target\release\boardgame_core.dll").Hash
$dst = (Get-FileHash "$root\app\build\windows\x64\runner\Release\boardgame_core.dll").Hash
if ($src -ne $dst) { throw "dll hash mismatch between target and windows release dir" }
Write-Host "Windows: $root\app\build\windows\x64\runner\Release\boardgame.exe"
Write-Host "APK:     $root\app\build\app\outputs\flutter-apk\app-release.apk"
Write-Host "done"