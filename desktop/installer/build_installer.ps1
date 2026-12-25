# SPDX-License-Identifier: GPL-3.0-or-later
# Builds the one-click Windows x64 installer (GeoRelief-Desktop-Setup-x64.exe)
# Default: Lightweight Online Guided Installer (~20-50 MB)
# Optional -OfflineBundle: Bundles D:\tool\kv-slam-venv for fully offline field deployment
param(
    [switch]$OfflineBundle,
    [switch]$SkipFlutterBuild
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$envScript = Join-Path $repoRoot "scripts\env_georelief.ps1"
$sb = [ScriptBlock]::Create([System.IO.File]::ReadAllText($envScript))
& $sb

$appDir     = Join-Path $repoRoot "desktop\app"
$engineDir  = Join-Path $repoRoot "desktop\engine"
$instDir    = Join-Path $repoRoot "desktop\installer"
$stageDir   = Join-Path $instDir "stage"
$distDir    = Join-Path $instDir "dist"
$releaseDir = Join-Path $appDir "build\windows\x64\runner\Release"

if (-not $SkipFlutterBuild) {
    Write-Output "=== [1/4] Building Flutter Windows Release ==="
    Push-Location $appDir
    flutter pub get
    flutter build windows --release
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "Flutter Windows release build failed" }
    Pop-Location
}

if (-not (Test-Path (Join-Path $releaseDir "georelief_desktop.exe"))) {
    throw "Missing Flutter release executable at $releaseDir"
}

Write-Output "=== [2/4] Staging application payload ==="
if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
New-Item -ItemType Directory -Force -Path $stageDir, $distDir | Out-Null

# 1. Flutter Windows Release runtime & assets
Copy-Item -Path (Join-Path $releaseDir "*") -Destination $stageDir -Recurse -Force

# 2. KV-SLAM Engine Python source (clean, no __pycache__)
$stageEngine = Join-Path $stageDir "engine"
New-Item -ItemType Directory -Force -Path $stageEngine | Out-Null
robocopy $engineDir $stageEngine /E /XD __pycache__ .pytest_cache /XF *.pyc *.pyo | Out-Null

# 2b. Bundle pure-Python Apache-2.0 Depth-Anything-3 source (~1 MB, ~180 KB LZMA)
#     100% GPL-3.0 compatible; eliminates GitHub access & hatch-vcs VCS errors on end-user PCs
$da3PkgSrc = "D:\tool\src\Depth-Anything-3\src\depth_anything_3"
if (Test-Path $da3PkgSrc) {
    $stageVendorDa3 = Join-Path $stageEngine "vendor\depth_anything_3"
    New-Item -ItemType Directory -Force -Path $stageVendorDa3 | Out-Null
    robocopy $da3PkgSrc $stageVendorDa3 /E /XD __pycache__ /XF *.pyc *.pyo | Out-Null
    $da3Lic = "D:\tool\src\Depth-Anything-3\LICENSE"
    if (Test-Path $da3Lic) {
        Copy-Item -Path $da3Lic -Destination (Join-Path $stageEngine "vendor\LICENSE-Depth-Anything-3-Apache-2.0.txt") -Force
    }
    Write-Output "Staged Apache-2.0 Depth-Anything-3 package into engine/vendor"
}

# 3. Embeddable Python 3.11 runtime from D:\tool\python-embed (keeps installer tiny & self-contained)
$embedSrc = "D:\tool\python-embed"
if (Test-Path $embedSrc) {
    $stageEmbed = Join-Path $stageDir "runtime\python-embed"
    New-Item -ItemType Directory -Force -Path $stageEmbed | Out-Null
    Copy-Item -Path (Join-Path $embedSrc "*") -Destination $stageEmbed -Recurse -Force
    Write-Output "Staged embeddable Python 3.11 from $embedSrc"
}

# 4. Optional full offline CUDA venv bundle
$outName = "GeoRelief-Desktop-Setup-x64"
if ($OfflineBundle) {
    $venvSrc = "D:\tool\kv-slam-venv"
    if (-not (Test-Path $venvSrc)) { throw "Offline bundle requested but $venvSrc not found" }
    Write-Output "Staging full offline venv from $venvSrc (this may take a few minutes)..."
    $stageVenv = Join-Path $stageDir "runtime\venv"
    New-Item -ItemType Directory -Force -Path $stageVenv | Out-Null
    robocopy $venvSrc $stageVenv /E /XD __pycache__ | Out-Null
    $outName = "GeoRelief-Desktop-Offline-Setup-x64"
}

# 5. GPL v3 License & Notice
Copy-Item -Path (Join-Path $repoRoot "LICENSE") -Destination (Join-Path $stageDir "LICENSE.txt") -Force

$exeOut = Join-Path $distDir "$outName.exe"
$makensis = "D:\tool\nsis\makensis.exe"
if (-not (Test-Path $makensis)) {
    throw "NSIS compiler not found at $makensis (install portable NSIS 3.x under D:\tool\nsis)"
}
Write-Output "=== [3/4] Compiling NSIS 3 Open-Source Installer ==="
$nsiFile = Join-Path $instDir "georelief_desktop.nsi"
& $makensis /INPUTCHARSET UTF8 "/DSTAGE_DIR=$stageDir" "/DOUT_FILE=$exeOut" $nsiFile
if ($LASTEXITCODE -ne 0) { throw "NSIS compilation failed" }

$sizeMb = [math]::Round((Get-Item $exeOut).Length / 1MB, 2)
Write-Output "=== [4/4] SUCCESS: $exeOut ($sizeMb MB) ==="
