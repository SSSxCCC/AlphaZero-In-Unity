# 一键构建 Windows 桌面版（Rust 核心 + Flutter 应用）
# 用法: powershell -ExecutionPolicy Bypass -File scripts\build-windows.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent

if (Test-Path "D:\flutter\bin") { $env:Path = "D:\flutter\bin;" + $env:Path }

Write-Host "== building Rust core =="
Push-Location $root
cargo build --release -p boardgame-core
Pop-Location

Write-Host "== building Flutter Windows app =="
Push-Location "$root\app"
flutter build windows --release
Pop-Location

$dir = "$root\app\build\windows\x64\runner\Release"
Copy-Item "$root\target\release\boardgame_core.dll" $dir -Force
Write-Host "done: $dir\boardgame.exe"