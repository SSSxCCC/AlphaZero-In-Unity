# Launch the Android emulator with a small VRAM footprint.
#
#   -gpu guest   SwiftShader software rendering inside the guest: the guest's
#                GPU work happens on CPU/RAM instead of host VRAM. Measured on
#                an RTX 3080: ~0-12 MiB of extra VRAM (windowed or headless)
#                vs ~1 GiB with the default host-GPU rendering.
#   windowed     visible emulator window by default, so the UI can be watched
#                by hand; -Headless drops the window (adb-only debugging).
#
# Usage:
#   scripts\run-emulator.ps1                 # visible window, software rendering
#   scripts\run-emulator.ps1 -Headless       # no window, software rendering
#   scripts\run-emulator.ps1 -Gpu host       # host GPU (fast but VRAM-heavy)
param(
    [switch]$Headless,
    [string]$Gpu = "guest",
    [string]$Avd = "Pixel_9_API_36"
)

$emu = "D:\tool\Android\Sdk\emulator\emulator.exe"
$emuArgs = @("-avd", $Avd, "-gpu", $Gpu)
if ($Headless) { $emuArgs += "-no-window" }

Start-Process -FilePath $emu -ArgumentList $emuArgs -WindowStyle Hidden

$adb = "D:\tool\Android\Sdk\platform-tools\adb.exe"
& $adb -s emulator-5554 wait-for-device
for ($i = 0; $i -lt 60; $i++) {
    $booted = & $adb -s emulator-5554 shell getprop sys.boot_completed
    if ($booted -match "1") { break }
    Start-Sleep -Seconds 3
}
Write-Host "emulator-5554 ready ($Gpu, headless=$($Headless.IsPresent))"