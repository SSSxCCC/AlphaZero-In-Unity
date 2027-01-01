# 一键构建：Windows 可执行文件 + 安卓 APK（Rust 核心重编并打包进两种产物）
# 用法: powershell -ExecutionPolicy Bypass -File scripts\build-all.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent

if (Test-Path "D:\flutter\bin") { $env:Path = "D:\flutter\bin;" + $env:Path }
if (Test-Path "$env:USERPROFILE\.cargo\bin") { $env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path }
$env:ANDROID_NDK_HOME = "D:\tool\Android\Sdk\ndk\28.2.13676358"

Write-Host "== 0/5 stop running boardgame (dll lock) =="
Get-Process boardgame -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 1

Write-Host "== 1/5 Rust core (release) =="
Push-Location $root
cargo build --release -p boardgame-core
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo build failed" }

Write-Host "== 2/5 Android native libs (arm64-v8a + x86_64) =="
Push-Location "$root\crates\boardgame-core"
cargo ndk -t arm64-v8a -o "..\..\app\android\app\src\main\jniLibs" build --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo ndk arm64-v8a failed" }
cargo ndk -t x86_64 -o "..\..\app\android\app\src\main\jniLibs" build --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo ndk x86_64 failed" }
Pop-Location

Write-Host "== 3/5 Windows app =="
Push-Location "$root\app"
flutter build windows --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "flutter build windows failed" }
Pop-Location
Copy-Item "$root\target\release\boardgame_core.dll" "$root\app\build\windows\x64\runner\Release" -Force

Write-Host "== 4/5 Android APK =="
Push-Location "$root\app"
flutter build apk --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "flutter build apk failed" }
Pop-Location

Write-Host "== 5/5 verify artifact sync =="
$src = (Get-FileHash "$root\target\release\boardgame_core.dll").Hash
$dst = (Get-FileHash "$root\app\build\windows\x64\runner\Release\boardgame_core.dll").Hash
if ($src -ne $dst) { throw "dll hash mismatch between target and windows release dir" }
Write-Host "Windows: $root\app\build\windows\x64\runner\Release\boardgame.exe"
Write-Host "APK:     $root\app\build\app\outputs\flutter-apk\app-release.apk"
Write-Host "done"