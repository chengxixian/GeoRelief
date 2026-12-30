# SPDX-License-Identifier: GPL-3.0-or-later
"""Translate the selected runtime to PyTorch's shared CUDA/HIP device API."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from functools import lru_cache
import torch


def is_hip():
    return bool(getattr(torch.version, "hip", None))


def nvidia(device):
    return device.type == "cuda" and not is_hip()


def _prepare_hip_cache():
    # Windows MIOpen's SQLite path handling can fail for non-ASCII user profiles.
    # Keep the cache local to the active Python runtime and respect explicit overrides.
    if sys.platform != "win32" or not is_hip():
        return
    root = Path(sys.prefix) / "miopen"
    if not str(root).isascii():
        root = Path(os.environ.get("PUBLIC", "C:/Users/Public")) / "GeoReliefDesktop" / "miopen"
    for name, leaf in (("MIOPEN_USER_DB_PATH", "db"), ("MIOPEN_CUSTOM_CACHE_DIR", "cache")):
        if not os.environ.get(name):
            path = root / leaf
            path.mkdir(parents=True, exist_ok=True)
            os.environ[name] = str(path)


def _check_ops(dtype):
    # Merely enumerating an AMD APU does not ensure its rocBLAS kernels are present.
    x = torch.ones((32, 32), device="cuda", dtype=dtype)
    mm = x @ x
    attn = torch.nn.functional.scaled_dot_product_attention(
        x[None, None], x[None, None], x[None, None])
    conv = torch.nn.functional.conv2d(x[None, None], x[None, None, :3, :3].contiguous())
    if not (mm[0,0].item() == 32 and abs(attn[0,0,0,0].item()-1) < .02 and conv[0,0,0,0].item() == 9):
        raise RuntimeError("GPU 矩阵、注意力或卷积校验失败")


@lru_cache(maxsize=1)
def probe():
    """One smoke test per sidecar process. Switching the runtime restarts the process."""
    backend = "rocm" if is_hip() else ("cuda" if torch.version.cuda else "cpu")
    out = dict(gpu_backend=backend, rocm_available=False, cuda_available=False, gpu_name="CPU",
               hip_version=str(getattr(torch.version, "hip", None) or ""), gpu_arch="",
               vram_total_gb=0., gpu_error="")
    if backend == "cpu":
        return out
    try:
        _prepare_hip_cache()
        if not torch.cuda.is_available():
            raise RuntimeError("运行时无法访问 GPU，请核对显卡驱动和 PyTorch 版本")
        props = torch.cuda.get_device_properties(0)
        out.update(gpu_name=props.name, vram_total_gb=round(props.total_memory / 2**30, 2))
        out["gpu_arch"] = (str(getattr(props, "gcnArchName", "")).split(":")[0] if is_hip()
                           else f"sm_{props.major}{props.minor}")
        with torch.inference_mode():
            _check_ops(torch.float32)
            if is_hip():
                _check_ops(torch.float16)
        out[backend + "_available"] = True
    except Exception as exc:
        out["gpu_error"] = str(exc)[:300]
    return out


def resolve_compute_device(pref="auto"):
    norm = (pref or "auto").strip().lower()
    if norm == "cpu":
        return torch.device("cpu")
    if norm not in ("auto", "cuda", "rocm"):
        raise ValueError(f"无效的计算设备 {pref}，可选 auto / cuda / rocm / cpu")
    info = probe()
    backend = info["gpu_backend"]
    if norm != "auto" and norm != backend:
        raise RuntimeError(f"当前 PyTorch 为 {backend}，请在设置中切换至 {norm} 运行时")
    if info["cuda_available"] or info["rocm_available"]:
        return torch.device("cuda")
    if norm == "auto":
        return torch.device("cpu")
    raise RuntimeError(f"{backend} 自检未通过，{info['gpu_error']}")
