# GeoRelief x KV-SLAM unified environment loader (keeps all tools & caches under D:\tool)
param(
    [string]$DevTools = "D:\tool"
)

$ErrorActionPreference = "Stop"

# Load base D:\tool environment via ScriptBlock (bypasses Restricted ExecutionPolicy)
$baseEnv = Join-Path $DevTools "env.ps1"
if (Test-Path $baseEnv) {
    $sb = [ScriptBlock]::Create([System.IO.File]::ReadAllText($baseEnv))
    & $sb -DevTools $DevTools
}

# Redirect ALL caches & runtimes strictly under D:\tool
$env:PIP_CACHE_DIR      = Join-Path $DevTools "pip-cache"
$env:HF_HOME            = Join-Path $DevTools "hf-cache"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $DevTools "hf-cache\hub"
$env:TORCH_HOME         = Join-Path $DevTools "torch-cache"
$env:PUB_CACHE          = Join-Path $DevTools "pub-cache"
$env:KV_SLAM_VENV       = Join-Path $DevTools "kv-slam-venv"
$env:NSIS_DIR           = Join-Path $DevTools "nsis"
$env:INNO_SETUP_DIR     = Join-Path $DevTools "inno-setup"
$env:PYTHON_EMBED_DIR   = Join-Path $DevTools "python-embed"

foreach ($dir in @($env:PIP_CACHE_DIR, $env:HF_HOME, $env:TORCH_HOME, $env:PUB_CACHE)) {
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
}

# Prepend ffmpeg, kv-slam-venv, nsis, and inno-setup to PATH
$extraPaths = @(
    (Join-Path $env:KV_SLAM_VENV "Scripts"),
    (Join-Path $DevTools "ffmpeg\bin"),
    $env:NSIS_DIR,
    $env:INNO_SETUP_DIR
)
foreach ($p in $extraPaths) {
    if ((Test-Path $p) -and ($env:PATH -notlike "*$p*")) {
        $env:PATH = "$p;$env:PATH"
    }
}

Write-Host "GeoRelief KV-SLAM 环境已就绪 (全部缓存位于 $DevTools)" -ForegroundColor Green
