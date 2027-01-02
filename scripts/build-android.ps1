# 一键构建：Android APK（Rust 核心重编 + cargo-ndk 两 ABI + flutter build apk）
# 用法: powershell -ExecutionPolicy Bypass -File scripts\build-android.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent

if (Test-Path "D:\flutter\bin") { $env:Path = "D:\flutter\bin;" + $env:Path }
if (Test-Path "$env:USERPROFILE\.cargo\bin") { $env:Path = "$env:USERPROFILE\.cargo\bin;" + $env:Path }
$env:ANDROID_NDK_HOME = "D:\tool\Android\Sdk\ndk\28.2.13676358"

Write-Host "== 1/3 Rust core (release) =="
Push-Location $root
cargo build --release -p boardgame-core
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo build failed" }

Write-Host "== 2/3 Android native libs (arm64-v8a + x86_64) =="
Push-Location "$root\crates\boardgame-core"
cargo ndk -t arm64-v8a -o "..\..\app\android\app\src\main\jniLibs" build --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo ndk arm64-v8a failed" }
cargo ndk -t x86_64 -o "..\..\app\android\app\src\main\jniLibs" build --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo ndk x86_64 failed" }
Pop-Location

Write-Host "== 2.5/3 AI models (optional) =="
New-Item -ItemType Directory -Force -Path "$root\app\assets\models" | Out-Null
$models = Get-ChildItem "$root\models" -Filter *.bin -ErrorAction SilentlyContinue
if ($models) {
    Copy-Item "$root\models\*.bin" "$root\app\assets\models\" -Force
    Write-Host "bundled $($models.Count) AI model(s) into APK assets"
} else {
    Write-Host "no AI models; APK will list rule AIs only"
}

Write-Host "== 3/3 Android APK =="
Push-Location "$root\app"
flutter build apk --release
if ($LASTEXITCODE -ne 0) { Pop-Location; throw "flutter build apk failed" }
Pop-Location

Write-Host "APK: $root\app\build\app\outputs\flutter-apk\app-release.apk"
Write-Host "done"