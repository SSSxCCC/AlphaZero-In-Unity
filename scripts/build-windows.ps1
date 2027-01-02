# 一键构建 Windows 桌面版（Rust 核心 + Flutter 应用）
# 用法: powershell -ExecutionPolicy Bypass -File scripts\build-windows.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent

if (Test-Path "D:\flutter\bin") { $env:Path = "D:\flutter\bin;" + $env:Path }
if (Test-Path "$env:USERPROFILE\.cargo\bin") { $env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path }

Write-Host "== building Rust core =="
Push-Location $root
cargo build --release -p boardgame-core
Pop-Location

Write-Host "== building Flutter Windows app =="
Push-Location "$root\app"
flutter build windows --release
Pop-Location

$dir = "$root\app\build\windows\x64\runner\Release"
# A running boardgame.exe locks the dll; stop it before replacing.
Get-Process boardgame -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 1
Copy-Item "$root\target\release\boardgame_core.dll" $dir -Force

# Optional AI models: bundle when trained models exist, skip when not.
$models = Get-ChildItem "$root\models" -Filter *.bin -ErrorAction SilentlyContinue
if ($models) {
    New-Item -ItemType Directory -Force -Path "$dir\models" | Out-Null
    Copy-Item "$root\models\*.bin" "$dir\models\" -Force
    Write-Host "bundled $($models.Count) AI model(s)"
} else {
    Write-Host "no AI models; app lists rule AIs only"
}
Write-Host "done: $dir\boardgame.exe"