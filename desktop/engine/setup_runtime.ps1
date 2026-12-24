# SPDX-License-Identifier: GPL-3.0-or-later
# First-run guided runtime bootstrap for GeoRelief Desktop (Lightweight Online Installer).
param(
    [string]$TargetVenv = "$env:LOCALAPPDATA\GeoReliefDesktop\venv",
    [switch]$UseCuda,
    [switch]$UseChinaMirror
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

# Prefer bundled embeddable/dev Python; keep caches in D:\tool when present, else user data dir
$toolRoot = "D:\tool"
if (Test-Path $toolRoot) {
    $env:PIP_CACHE_DIR = Join-Path $toolRoot "pip-cache"
    $env:HF_HOME       = Join-Path $toolRoot "hf-cache"
} else {
    $baseData = Split-Path -Parent $TargetVenv
    $env:PIP_CACHE_DIR = Join-Path $baseData "pip-cache"
    $env:HF_HOME       = Join-Path $baseData "models"
}
if ($UseChinaMirror) {
    $env:HF_ENDPOINT = "https://hf-mirror.com"
}

New-Item -ItemType Directory -Force -Path $env:PIP_CACHE_DIR, $env:HF_HOME | Out-Null

# Locate full Python or fall back to bundled Windows embeddable Python 3.11
$basePython = $null
$isEmbed = $false
foreach ($cand in @(
    (Join-Path $toolRoot "python\python.exe"),
    (Get-Command python -ErrorAction SilentlyContinue | ForEach-Object Source),
    (Get-Command py -ErrorAction SilentlyContinue | ForEach-Object Source)
)) {
    if ($cand -and (Test-Path $cand) -and ($cand -notlike "*WindowsApps*")) { $basePython = $cand; break }
}
$embedDir = Join-Path (Split-Path -Parent $scriptDir) "runtime\python-embed"
if (-not $basePython -and (Test-Path (Join-Path $embedDir "python.exe"))) {
    $basePython = Join-Path $embedDir "python.exe"
    $isEmbed = $true
}
if (-not $basePython) {
    throw "未找到 Python 3.11 解释器。请先安装 Python 3.11 或使用离线完整包。"
}

Write-Output "[1/4] 使用解释器: $basePython (embed=$isEmbed)"
if ($isEmbed) {
    if (-not (Test-Path (Join-Path $TargetVenv "python.exe"))) {
        Write-Output "[2/4] 正在从内置嵌入式 Python 展开独立运行时: $TargetVenv"
        New-Item -ItemType Directory -Force -Path $TargetVenv | Out-Null
        Copy-Item -Path (Join-Path $embedDir "*") -Destination $TargetVenv -Recurse -Force
        # Enable site-packages in python311._pth
        $pth = Join-Path $TargetVenv "python311._pth"
        if (Test-Path $pth) {
            $txt = [System.IO.File]::ReadAllText($pth) -replace '#import site', 'import site'
            [System.IO.File]::WriteAllText($pth, $txt, [System.Text.UTF8Encoding]::new($false))
        }
        $getPip = Join-Path $TargetVenv "get-pip.py"
        Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip -TimeoutSec 60
        & (Join-Path $TargetVenv "python.exe") $getPip --no-warn-script-location
    }
    $vpy = Join-Path $TargetVenv "python.exe"
    $vpip = Join-Path $TargetVenv "Scripts\pip.exe"
} else {
    if (-not (Test-Path (Join-Path $TargetVenv "Scripts\python.exe"))) {
        Write-Output "[2/4] 正在创建独立虚拟环境: $TargetVenv"
        & $basePython -m venv $TargetVenv
    }
    $vpy = Join-Path $TargetVenv "Scripts\python.exe"
    $vpip = Join-Path $TargetVenv "Scripts\pip.exe"
}
$pipMirrorArgs = @()
if ($UseChinaMirror) {
    $pipMirrorArgs = @("-i", "https://pypi.tuna.tsinghua.edu.cn/simple")
}

& $vpy -m pip install --upgrade pip wheel setuptools @pipMirrorArgs

Write-Output "[3/4] 正在安装 PyTorch ($(if ($UseCuda) { 'CUDA 12.6 GPU' } else { 'CPU' }))..."
if ($UseCuda) {
    $torchIdx = if ($UseChinaMirror) { "https://mirror.sjtu.edu.cn/pytorch-wheels/cu126" } else { "https://download.pytorch.org/whl/cu126" }
    & $vpip install torch torchvision --index-url $torchIdx
} else {
    $torchIdx = if ($UseChinaMirror) { "https://mirror.sjtu.edu.cn/pytorch-wheels/cpu" } else { "https://download.pytorch.org/whl/cpu" }
    & $vpip install torch torchvision --index-url $torchIdx
}

Write-Output "[4/4] 正在安装 KV-SLAM 依赖与 Apache-2.0 Depth Anything 3..."
$req = Join-Path $scriptDir "requirements.txt"
& $vpip install -r $req @pipMirrorArgs
& $vpip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"

Write-Output "GeoRelief Desktop KV-SLAM 运行时配置完成！"
