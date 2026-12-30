# SPDX-License-Identifier: GPL-3.0-or-later
# First-run & in-settings guided runtime bootstrap for GeoRelief Desktop (Lightweight Online Installer).
param(
    [string]$TargetVenv = "",
    [switch]$UseCuda,
    [switch]$UseRocm,
    [ValidateSet("auto","gfx1103","gfx1100","gfx1101","gfx1102","gfx1150","gfx1151","gfx1152","gfx1153","gfx1200","gfx1201","gfx1030","all")]
    [string]$RocmTarget = "auto",
    [switch]$CheckRocmPlan,
    [switch]$UseChinaMirror,
    [switch]$ForceReinstallTorch,
    [string]$CudaTag = "auto"
)

# IMPORTANT: Keep Continue (NOT Stop) in Windows PowerShell 5.1 so native tools (pip / python)
# emitting harmless warnings to stderr NEVER trigger spurious NativeCommandError terminations!
# Every critical step checks $LASTEXITCODE explicitly.
$ErrorActionPreference = "Continue"
try {
    [Console]::InputEncoding  = [System.Text.UTF8Encoding]::new($false)
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
} catch {}
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:PYTHONWARNINGS = "ignore::UserWarning,ignore::FutureWarning"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$toolRoot = "D:\tool"

function Test-AsciiPath([string]$PathValue) {
    if (-not $PathValue) { return $false }
    return ($PathValue -notmatch '[^\x00-\x7F]')
}

if ($UseRocm -and $UseCuda) { throw "请分别安装 ROCm 与 CUDA 运行时。" }

function Get-RocmTarget([string]$Requested) {
    if ($Requested -ne "auto") { return $Requested }
    $cards = @(Get-CimInstance -ClassName Win32_VideoController -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -match 'Radeon' } | ForEach-Object { $_.Name })
    foreach ($card in $cards) {
        if ($card -match '\b(740M|760M|780M)\b') { return "gfx1103" }
        if ($card -match '\b(890M|880M)\b') { return "gfx1150" }
        if ($card -match '\b(8050S|8060S|8050|8060)\b') { return "gfx1151" }
        if ($card -match '\b(860M|840M)\b') { return "gfx1152" }
        if ($card -match '\b(7900|W7900|W7800)\b') { return "gfx1100" }
        if ($card -match '\b(7800|7700|W7700)\b') { return "gfx1101" }
        if ($card -match '\b(7600|W7600|W7500)\b') { return "gfx1102" }
        if ($card -match '\b(9070|R9700)\b') { return "gfx1201" }
        if ($card -match '\b9060\b') { return "gfx1200" }
    }
    return "all"
}

if ($UseRocm -or $CheckRocmPlan) {
    $arch = Get-RocmTarget $RocmTarget
    $amdIndex = "https://stable.repo.amd.com/rocm/whl-next/"
    $amdPackages = @("torch[device-$arch]==2.14.0+rocm10.2.0", "torchvision[device-$arch]==0.29.0+rocm10.2.0")
    Write-Output "AMD ROCm 10.2.0 ($arch) $amdIndex $amdPackages"
    if ($CheckRocmPlan) { return }
}
$defaultTarget = (-not $TargetVenv -or -not $TargetVenv.Trim())
if ($defaultTarget) {
    if (Test-Path $toolRoot) {
        $TargetVenv = Join-Path $toolRoot "kv-slam-venv"
    } elseif (Test-AsciiPath $env:LOCALAPPDATA) {
        $TargetVenv = Join-Path $env:LOCALAPPDATA "GeoReliefDesktop\venv"
    } elseif ($env:PUBLIC -and (Test-AsciiPath $env:PUBLIC)) {
        $TargetVenv = Join-Path $env:PUBLIC "GeoReliefDesktop\venv"
    } else {
        $TargetVenv = Join-Path $env:LOCALAPPDATA "GeoReliefDesktop\venv"
    }
}

if ($UseRocm -and $defaultTarget) { $TargetVenv = "$TargetVenv-rocm" }
# Keep caches in D:\tool when present, else next to TargetVenv (ASCII-safe)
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

New-Item -ItemType Directory -Force -Path $env:PIP_CACHE_DIR, $env:HF_HOME -ErrorAction Stop | Out-Null

function Test-CompatiblePython([string]$PyExe) {
    if (-not $PyExe -or -not (Test-Path $PyExe)) { return $false }
    if ($PyExe -like "*WindowsApps*") { return $false }
    try {
        $ver = & $PyExe -c "import sys, struct; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor) + ':' + str(struct.calcsize('P') * 8))" 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver) {
            $s = ($ver | Select-Object -Last 1).ToString().Trim()
            return ($s -match '^3\.(11|12):64$')
        }
    } catch {}
    return $false
}

function Invoke-Checked {
    param(
        [string]$Exe,
        [string[]]$Arguments,
        [string]$StepName
    )
    & $Exe @Arguments
    $rc = $LASTEXITCODE
    if ($rc -ne 0) {
        throw "$StepName 失败 (退出码 $rc)"
    }
}

function Get-CudaWheelPlan([string]$RequestedTag) {
    $gpuName = ""
    $drvText = ""
    $drvMajor = 0
    try {
        $raw = & nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $raw) {
            $first = ($raw | Select-Object -First 1).ToString().Trim()
            $parts = $first -split ','
            if ($parts.Length -ge 1) { $gpuName = $parts[0].Trim() }
            if ($parts.Length -ge 2) {
                $drvText = $parts[1].Trim()
                if ($drvText -match '^(\d+)') { $drvMajor = [int]$Matches[1] }
            }
        }
    } catch {}

    $tag = ""
    $warn = ""
    if ($RequestedTag -and $RequestedTag -ne "auto") {
        $tag = $RequestedTag.Trim().ToLowerInvariant()
    } elseif ($gpuName -match 'RTX\s*50\d\d|RTX\s*PRO\s*\d+000|Blackwell|B100|B200') {
        $tag = "cu128"
        if ($drvMajor -gt 0 -and $drvMajor -lt 570) {
            $warn = "警告: RTX 50 系显卡需要 NVIDIA 驱动 >= 570 才能启用 CUDA 12.8 加速，当前驱动为 $drvText，建议更新显卡驱动。"
        }
    } elseif ($drvMajor -ge 570 -or $drvMajor -eq 0) {
        $tag = "cu128"
    } elseif ($drvMajor -ge 560) {
        $tag = "cu126"
    } else {
        $tag = "cu124"
    }

    return @{
        Tag     = $tag
        GpuName = $gpuName
        Driver  = $drvText
        Warning = $warn
    }
}

$pypiMirrors = if ($UseChinaMirror) {
    @(
        "https://pypi.tuna.tsinghua.edu.cn/simple",
        "https://mirrors.aliyun.com/pypi/simple",
        "https://pypi.org/simple"
    )
} else {
    @(
        "https://pypi.org/simple",
        "https://pypi.tuna.tsinghua.edu.cn/simple"
    )
}
$primaryPypi = $pypiMirrors[0]

# Detect if TargetVenv is ALREADY an existing standard venv (Scripts\python.exe) so we never overlay embed files onto it!
$existingStdVenvPy = Join-Path $TargetVenv "Scripts\python.exe"
$existingEmbedVenvPy = Join-Path $TargetVenv "python.exe"
$embedDir = Join-Path (Split-Path -Parent $scriptDir) "runtime\python-embed"
$embedPy = Join-Path $embedDir "python.exe"

$vpy = $null
$isEmbed = $false

if (Test-CompatiblePython $existingStdVenvPy) {
    $vpy = $existingStdVenvPy
    Write-Output "[1/4] 复用已有标准虚拟环境: $vpy"
} elseif ((Test-Path (Join-Path $TargetVenv "python311._pth")) -and (Test-CompatiblePython $existingEmbedVenvPy)) {
    $vpy = $existingEmbedVenvPy
    $isEmbed = $true
    Write-Output "[1/4] 复用已有嵌入式运行时: $vpy"
} else {
    # Locate known-good 64-bit Python 3.11/3.12:
    #   1) Developer D:\tool\python (if 3.11/3.12 x64)
    #   2) Bundled Windows Embeddable Python 3.11 (runtime\python-embed) -- avoids system Python 3.13/3.14/3.8 conflicts!
    #   3) System Python ONLY if verified 64-bit 3.11 or 3.12
    $basePython = $null
    $devPy = Join-Path $toolRoot "python\python.exe"

    if (Test-CompatiblePython $devPy) {
        $basePython = $devPy
    } elseif (Test-Path $embedPy) {
        $basePython = $embedPy
        $isEmbed = $true
    } else {
        foreach ($cand in @(
            (Get-Command python -ErrorAction SilentlyContinue | ForEach-Object Source),
            (Get-Command python3.11 -ErrorAction SilentlyContinue | ForEach-Object Source),
            (Get-Command python3.12 -ErrorAction SilentlyContinue | ForEach-Object Source)
        )) {
            if (Test-CompatiblePython $cand) {
                $basePython = $cand
                break
            }
        }
    }

    if (-not $basePython) {
        throw "未找到兼容的 64 位 Python 3.11/3.12 解释器（内置 runtime\python-embed 缺失）。请重新安装 GeoRelief Desktop。"
    }

    Write-Output "[1/4] 使用解释器: $basePython (embed=$isEmbed)"
    Write-Output "      目标虚拟环境: $TargetVenv"

    if ($isEmbed) {
        Write-Output "[2/4] 正在从内置嵌入式 Python 3.11 展开独立运行时: $TargetVenv"
        New-Item -ItemType Directory -Force -Path $TargetVenv -ErrorAction Stop | Out-Null
        Copy-Item -Path (Join-Path $embedDir "*") -Destination $TargetVenv -Recurse -Force -ErrorAction Stop
        $vpy = $existingEmbedVenvPy
    } else {
        Write-Output "[2/4] 正在创建独立虚拟环境: $TargetVenv"
        Invoke-Checked -Exe $basePython -Arguments @("-m", "venv", $TargetVenv) -StepName "创建虚拟环境"
        $vpy = $existingStdVenvPy
    }
}

if ($isEmbed) {
    # Ensure python311._pth enables site-packages cleanly (UTF-8 without BOM)
    $pth = Join-Path $TargetVenv "python311._pth"
    if (Test-Path $pth) {
        $pthLines = @(
            "python311.zip",
            ".",
            "Lib\site-packages",
            "import site"
        )
        [System.IO.File]::WriteAllText($pth, ($pthLines -join "`r`n") + "`r`n", [System.Text.UTF8Encoding]::new($false))
    }
    New-Item -ItemType Directory -Force -Path (Join-Path $TargetVenv "Lib\site-packages") -ErrorAction Stop | Out-Null

    # Bootstrap pip only if missing, with multi-mirror fallback
    & $vpy -m pip --version 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        $getPip = Join-Path $TargetVenv "get-pip.py"
        $getPipUrls = if ($UseChinaMirror) {
            @("https://mirrors.aliyun.com/pypi/get-pip.py", "https://bootstrap.pypa.io/get-pip.py")
        } else {
            @("https://bootstrap.pypa.io/get-pip.py", "https://mirrors.aliyun.com/pypi/get-pip.py")
        }
        $downloaded = $false
        foreach ($u in $getPipUrls) {
            try {
                Write-Output "正在获取 pip 引导脚本: $u"
                Invoke-WebRequest -Uri $u -OutFile $getPip -TimeoutSec 45 -UseBasicParsing -ErrorAction Stop
                if ((Test-Path $getPip) -and ((Get-Item $getPip).Length -gt 100000)) {
                    $downloaded = $true
                    break
                }
            } catch {
                Write-Output "获取 $u 失败，尝试下一个镜像..."
            }
        }
        if (-not $downloaded) {
            throw "无法下载 get-pip.py，请检查网络连接或关闭代理后重试。"
        }
        Invoke-Checked -Exe $vpy -Arguments @($getPip, "--no-warn-script-location", "-i", $primaryPypi, "--retries", "5", "--timeout", "120") -StepName "初始化 pip"
    }
}

# Never replace a working CUDA environment with HIP wheels, or vice versa.
$existingTorch = & $vpy -c "import importlib.metadata as m;print(m.version('torch'))" 2>$null
if ($LASTEXITCODE -eq 0 -and $existingTorch) {
    $isAmd = [bool]($existingTorch -match 'rocm|hip')
    if ($isAmd -ne [bool]$UseRocm) {
        throw "已有环境装有不同类型的 PyTorch ($existingTorch)，请为 AMD ROCm 选择独立目录。"
    }
}

# Write georelief_engine.pth so kv_slam, server, and bundled Apache-2.0 vendor packages are always importable
$sitePkgsDir = Join-Path $TargetVenv "Lib\site-packages"
New-Item -ItemType Directory -Force -Path $sitePkgsDir -ErrorAction Stop | Out-Null
$pthPaths = @($scriptDir)
$vendorDir = Join-Path $scriptDir "vendor"
if (Test-Path (Join-Path $vendorDir "depth_anything_3")) {
    $pthPaths += $vendorDir
}
$localDa3Src = Join-Path $toolRoot "src\Depth-Anything-3\src"
if (Test-Path (Join-Path $localDa3Src "depth_anything_3")) {
    $pthPaths += $localDa3Src
}
[System.IO.File]::WriteAllText(
    (Join-Path $sitePkgsDir "georelief_engine.pth"),
    ($pthPaths -join "`r`n") + "`r`n",
    [System.Text.UTF8Encoding]::new($false)
)

# Upgrade pip/wheel/setuptools (always via `python -m pip` so non-ASCII paths never break pip.exe shebangs)
$pipUpgraded = $false
foreach ($mir in $pypiMirrors) {
    & $vpy -m pip install --upgrade pip wheel setuptools --no-warn-script-location --retries 3 --timeout 60 -i $mir
    if ($LASTEXITCODE -eq 0) { $pipUpgraded = $true; break }
    Write-Output "从 $mir 升级 pip 失败，自动切换下一个镜像..."
}
if (-not $pipUpgraded) {
    Write-Output "警告: pip 升级未成功，继续使用现有 pip 版本安装依赖..."
}

if ($UseRocm) {
    Write-Output "[3/4] 正在从 AMD 官方源安装 ROCm ($arch) 及 PyTorch..."
    $amdArgs = @("-m", "pip", "install", "--prefer-binary", "--index-url", $amdIndex,
                 "--timeout", "180", "--retries", "5") + $amdPackages
    if ($ForceReinstallTorch) { $amdArgs += "--force-reinstall" }
    Invoke-Checked -Exe $vpy -Arguments $amdArgs -StepName "安装 AMD ROCm PyTorch"
} else {
$resolvedCuda = "cpu"
if ($UseCuda) {
    $cudaPlan = Get-CudaWheelPlan $CudaTag
    $resolvedCuda = $cudaPlan.Tag
    if ($cudaPlan.GpuName) {
        Write-Output "检测到 NVIDIA GPU: $($cudaPlan.GpuName) (驱动: $($cudaPlan.Driver)) -> 自动选择 $resolvedCuda"
    }
    if ($cudaPlan.Warning) {
        Write-Output $cudaPlan.Warning
    }
}
Write-Output "[3/4] 正在安装 PyTorch ($(if ($UseCuda) { "GPU $resolvedCuda" } else { 'CPU' }))..."

$needUninstallTorch = [bool]$ForceReinstallTorch
$torchAlreadyOk = $false
if (-not $needUninstallTorch) {
    $checkCode = @"
import torch
ver = torch.__version__
has_cu = ('+cu' in ver)
kernel_ok = True
if has_cu and torch.cuda.is_available():
    try:
        _ = (torch.zeros(1, device='cuda') + 1.0).item()
    except Exception:
        kernel_ok = False
print(f'{ver}|cu={has_cu}|kernel_ok={kernel_ok}')
"@
    $curTorch = & $vpy -c $checkCode 2>$null
    if ($LASTEXITCODE -eq 0 -and $curTorch) {
        $line = ($curTorch | Select-Object -Last 1).ToString().Trim()
        $hasCu = ($line -match 'cu=True')
        $kernelOk = ($line -match 'kernel_ok=True')
        if (($UseCuda -and (-not $hasCu -or -not $kernelOk)) -or (-not $UseCuda -and $hasCu)) {
            Write-Output "检测到现有 PyTorch ($line) 与当前硬件/目标模式不匹配，将先卸载旧版本再安装 $resolvedCuda ..."
            $needUninstallTorch = $true
        } else {
            Write-Output "现有 PyTorch 已满足要求: $line"
            $torchAlreadyOk = $true
        }
    }
}

if ($needUninstallTorch) {
    Write-Output "正在卸载旧版 PyTorch..."
    & $vpy -m pip uninstall -y torch torchvision torchaudio 2>&1 | Out-Null
}

if (-not $torchAlreadyOk) {
    # Pre-install pure-Python torch/torchvision runtime deps from fast PyPI mirror first,
    # then install torch/torchvision strictly from --index-url (NEVER --extra-index-url PyPI,
    # because newer CPU-only torch on PyPI would silently shadow the +cu128 GPU wheel!).
    & $vpy -m pip install filelock typing-extensions sympy networkx jinja2 fsspec markupsafe mpmath pillow "numpy>=1.26,<2.2" -i $primaryPypi --prefer-binary --retries 3 --timeout 60 --no-warn-script-location 2>&1 | Out-Null

    $torchIndexes = if ($UseChinaMirror) {
        @(
            "https://mirror.sjtu.edu.cn/pytorch-wheels/$resolvedCuda",
            "https://mirrors.nju.edu.cn/pytorch/whl/$resolvedCuda",
            "https://download.pytorch.org/whl/$resolvedCuda"
        )
    } else {
        @(
            "https://download.pytorch.org/whl/$resolvedCuda",
            "https://mirror.sjtu.edu.cn/pytorch-wheels/$resolvedCuda"
        )
    }
    $torchInstalled = $false
    foreach ($idx in $torchIndexes) {
        Write-Output "尝试安装 PyTorch ($resolvedCuda) 源: $idx"
        & $vpy -m pip install torch torchvision --index-url $idx --prefer-binary --retries 5 --timeout 120 --no-warn-script-location
        if ($LASTEXITCODE -eq 0) {
            $verCheck = & $vpy -c "import torch; print(torch.__version__)" 2>$null
            $verLine = if ($verCheck) { ($verCheck | Select-Object -Last 1).ToString().Trim() } else { "" }
            if ($LASTEXITCODE -eq 0 -and $verLine -and ((-not $UseCuda) -or ($verLine -match '\+cu'))) {
                Write-Output "PyTorch 安装成功: $verLine"
                $torchInstalled = $true
                break
            }
            Write-Output "警告: 安装后的 PyTorch ($verLine) 未包含预期 CUDA 后缀，切换下一个源重试..."
        } else {
            Write-Output "从 $idx 安装 PyTorch 失败 (退出码 $LASTEXITCODE)，自动切换备用镜像..."
        }
    }
    if (-not $torchInstalled) {
        throw "所有 PyTorch ($resolvedCuda) 镜像源均安装失败。请检查网络稳定性、磁盘剩余空间（需至少 6 GB）或关闭系统代理干扰。"
    }
}

}
Write-Output "[4/4] 正在安装 KV-SLAM 依赖与 Apache-2.0 Depth Anything 3..."
$req = Join-Path $scriptDir "requirements.txt"
$reqInstalled = $false
foreach ($mir in $pypiMirrors) {
    Write-Output "尝试从 $mir 安装 KV-SLAM 核心依赖..."
    & $vpy -m pip install -r $req -i $mir --prefer-binary --retries 5 --timeout 120 --no-warn-script-location
    if ($LASTEXITCODE -eq 0) {
        $reqInstalled = $true
        break
    }
    Write-Output "从 $mir 安装依赖失败，自动切换下一个镜像..."
}
if (-not $reqInstalled) {
    throw "安装 requirements.txt 依赖失败，请检查网络连接。"
}

# Ensure Apache-2.0 Depth-Anything-3 is importable (prefer bundled vendor or local dev checkout; fallback to direct zip extract bypassing hatch-vcs)
& $vpy -c "import depth_anything_3" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Output "正在获取 Apache-2.0 Depth Anything 3 源码包..."
    $da3Zip = Join-Path $env:PIP_CACHE_DIR "depth-anything-3-main.zip"
    $da3Urls = if ($UseChinaMirror) {
        @(
            "https://gh-proxy.com/https://github.com/ByteDance-Seed/Depth-Anything-3/archive/refs/heads/main.zip",
            "https://github.com/ByteDance-Seed/Depth-Anything-3/archive/refs/heads/main.zip"
        )
    } else {
        @(
            "https://github.com/ByteDance-Seed/Depth-Anything-3/archive/refs/heads/main.zip",
            "https://gh-proxy.com/https://github.com/ByteDance-Seed/Depth-Anything-3/archive/refs/heads/main.zip"
        )
    }
    $da3Ready = $false
    foreach ($u in $da3Urls) {
        try {
            Invoke-WebRequest -Uri $u -OutFile $da3Zip -TimeoutSec 60 -UseBasicParsing -ErrorAction Stop
            $tmpExtract = Join-Path $env:PIP_CACHE_DIR "da3_extract"
            if (Test-Path $tmpExtract) { Remove-Item -Recurse -Force $tmpExtract }
            Expand-Archive -Path $da3Zip -DestinationPath $tmpExtract -Force -ErrorAction Stop
            $pkgDir = Get-ChildItem -Path $tmpExtract -Directory -Recurse -Filter "depth_anything_3" | Where-Object { $_.Parent.Name -eq "src" } | Select-Object -First 1
            if ($pkgDir) {
                $dstPkg = Join-Path $sitePkgsDir "depth_anything_3"
                if (Test-Path $dstPkg) { Remove-Item -Recurse -Force $dstPkg }
                Copy-Item -Path $pkgDir.FullName -Destination $dstPkg -Recurse -Force -ErrorAction Stop
                $da3Ready = $true
                break
            }
        } catch {
            Write-Output "从 $u 获取 Depth-Anything-3 失败，尝试下一个源..."
        }
    }
    if (-not $da3Ready) {
        throw "安装 Apache-2.0 Depth-Anything-3 失败，请检查网络连接。"
    }
}

# Final end-to-end self-test verifying PyTorch, CUDA kernel execution, FastAPI, OpenCV, DA3, and server.app
Write-Output "正在执行运行时自检..."
$expectedBackend = if ($UseRocm) { "rocm" } elseif ($UseCuda) { "cuda" } else { "cpu" }
$selfTest = @"
import sys, torch, torchvision, fastapi, uvicorn, cv2, numpy, depth_anything_3
import server.app
ver = torch.__version__
from kv_slam.compute import probe, resolve_compute_device
info = probe()
device = resolve_compute_device('$expectedBackend')
if info['gpu_backend'] != '$expectedBackend':
    raise RuntimeError('Unexpected PyTorch platform: ' + info['gpu_backend'])
print(f'SELF_TEST_OK torch={ver} backend=$expectedBackend device={device} gpu={info}')
"@
Invoke-Checked -Exe $vpy -Arguments @("-c", $selfTest) -StepName "运行时自检"

Write-Output "GeoRelief Desktop KV-SLAM 运行时配置完成！"
