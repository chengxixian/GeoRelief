# SPDX-License-Identifier: GPL-3.0-or-later
"""Model catalog, GPL-3.0 license compliance guards, and HuggingFace download manager."""

from __future__ import annotations

import gc
import os
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

_BACKBONE_LOCK = threading.Lock()
_CACHED_BACKBONE_KEY: Optional[Tuple[str, str, str]] = None
_CACHED_BACKBONE_OBJ: Optional["GeometryBackbone"] = None


def clear_backbone_cache() -> None:
    global _CACHED_BACKBONE_KEY, _CACHED_BACKBONE_OBJ
    old_bb: Optional["GeometryBackbone"] = None
    with _BACKBONE_LOCK:
        old_bb = _CACHED_BACKBONE_OBJ
        _CACHED_BACKBONE_KEY = None
        _CACHED_BACKBONE_OBJ = None
    if old_bb is not None:
        try:
            old_bb.unload()
        except Exception:
            pass
        del old_bb
    gc.collect()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if not torch.version.hip and hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass

if TYPE_CHECKING:
    import torch
    from .base import GeometryBackbone


@dataclass(frozen=True)
class ModelSpec:
    id: str
    display_name: str
    repo_id: str
    license: str
    commercial_ok: bool
    gpl_bundle_allowed: bool
    size_mb: int
    recommended_vram_gb: float
    speed_tier: str
    accuracy_tier: str
    description: str


MODEL_CATALOG: Dict[str, ModelSpec] = {
    "da3-small": ModelSpec(
        id="da3-small",
        display_name="Depth Anything 3 Small (极速 / Apache-2.0)",
        repo_id="depth-anything/DA3-SMALL",
        license="Apache-2.0",
        commercial_ok=True,
        gpl_bundle_allowed=True,
        size_mb=131,
        recommended_vram_gb=4.0,
        speed_tier="极速 (40-85 FPS)",
        accuracy_tier="良好",
        description="轻量级 Apache-2.0 几何基础模型，100% 兼容 GPL v3，适合 4-8GB 显存或超大视频快速预览。",
    ),
    "da3-base": ModelSpec(
        id="da3-base",
        display_name="Depth Anything 3 Base (默认均衡 / Apache-2.0)",
        repo_id="depth-anything/DA3-BASE",
        license="Apache-2.0",
        commercial_ok=True,
        gpl_bundle_allowed=True,
        size_mb=516,
        recommended_vram_gb=6.0,
        speed_tier="流畅 (25-55 FPS)",
        accuracy_tier="高",
        description="默认推荐模型：Apache-2.0 协议与 GPL v3 完全兼容，在 8GB 显存上兼顾高精度与实时重建。",
    ),
    "panovggt": ModelSpec(
        id="panovggt",
        display_name="PanoVGGT (360° 全景 / MIT)",
        repo_id="YijingGuo/PanoVGGT",
        license="MIT",
        commercial_ok=True,
        gpl_bundle_allowed=True,
        size_mb=3757,
        recommended_vram_gb=8.0,
        speed_tier="全景分窗推理",
        accuracy_tier="360° 球面深度",
        description="用于已拼接的 2∶1 等距柱状全景视频或图片序列。高分辨率权重，原生球面重建，重叠帧对齐。普通相机请选 DA3 或 VGGT。",
    ),
    "vggt-omega": ModelSpec(
        id="vggt-omega",
        display_name="VGGT-Ω (Meta 新一代 Register Attention / FAIR 非商用协议)",
        repo_id="wincentIsMe/VGGT-Omega",
        license="FAIR-Noncommercial-v1",
        commercial_ok=False,
        gpl_bundle_allowed=False,
        size_mb=4577,
        recommended_vram_gb=6.0,
        speed_tier="FP8 硬件量化 + Register Attention",
        accuracy_tier="极高 (CVPR 2026 新一代 1B)",
        description="Meta AI 与牛津 VGG 推出的新一代 VGGT-Ω（patch_size=16 + Register Attention + 动态场景增强）；RTX 40/50 系自动启用原生 FP8 量化，遵循 FAIR 非商用协议，需确认协议后自行拉取。",
    ),
    "vggt-1b": ModelSpec(
        id="vggt-1b",
        display_name="VGGT-1B (Meta 1.26B / RTX 40/50 系自动 FP8 量化)",
        repo_id="facebook/VGGT-1B",
        license="VGGT-License (Research/AUP)",
        commercial_ok=False,
        gpl_bundle_allowed=False,
        size_mb=4800,
        recommended_vram_gb=6.0,
        speed_tier="FP8 加速 (端到端 308² 4.6 FPS / 224² 5.3 FPS / 纯追踪 ~11 FPS)",
        accuracy_tier="极高 (1.26B 参数)",
        description="Meta AI 开源的 12.6 亿参数 72 层 ViT-Large 几何模型；在 RTX 40/50 系显卡上自动启用原生硬件 FP8 量化（权重 1.28 GB，308² 峰值 2.65 GB / 实测 4.6 FPS，224² 5.3 FPS，纯追踪 ~11 FPS），遵循 Meta VGGT 协议，需确认后自行拉取。",
    ),
    "pi3x": ModelSpec(
        id="pi3x",
        display_name="π³X (论文原版高精度 / 仅限非商用 CC BY-NC 4.0)",
        repo_id="yyfz233/Pi3X",
        license="CC-BY-NC-4.0",
        commercial_ok=False,
        gpl_bundle_allowed=False,
        size_mb=5188,
        recommended_vram_gb=8.0,
        speed_tier="标准 (10-35 FPS)",
        accuracy_tier="极高 (论文 SOTA)",
        description="KV-SLAM 论文默认模型。权重为 CC BY-NC 4.0（严禁商用），不随安装包分发，需用户确认非商用协议后自行从 HuggingFace 下载。",
    ),
}


def get_hf_cache_dir() -> Path:
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home)
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "GeoReliefDesktop" / "models"
    return Path.home() / ".cache" / "georelief_models"


def get_local_model_dir(model_id: str) -> Path:
    return get_hf_cache_dir() / "weights" / model_id


def _find_model_weight_file(model_dir: Path, model_id: str) -> Optional[Path]:
    if model_id == "panovggt":
        from .panovggt import WEIGHT_BYTES
        p = model_dir / "model.pt"
        return p if p.is_file() and p.stat().st_size == WEIGHT_BYTES else None
    candidates = (
        ("vggt_omega_1b_512.pt", "model.pt", "model.safetensors", "vggt_omega_1b_416_reproduce.pt")
        if model_id == "vggt-omega"
        else ("model.safetensors", "model.pt")
    )
    for name in candidates:
        p = model_dir / name
        if p.is_file():
            return p
    return None


def is_model_downloaded(model_id: str) -> bool:
    d = get_local_model_dir(model_id)
    wt = _find_model_weight_file(d, model_id)
    if wt is None:
        return False
    if model_id in ("vggt-omega", "panovggt"):
        return True
    return (d / "config.json").is_file()


def get_model_status(model_id: str) -> dict:
    spec = MODEL_CATALOG[model_id]
    local_dir = get_local_model_dir(model_id)
    wt = _find_model_weight_file(local_dir, model_id)
    downloaded = is_model_downloaded(model_id)
    actual_mb = round(wt.stat().st_size / (1024 * 1024), 1) if (wt is not None and wt.is_file()) else 0.0
    data = asdict(spec)
    data["downloaded"] = downloaded
    data["local_path"] = str(local_dir)
    data["actual_size_mb"] = actual_mb
    return data


def list_all_models() -> List[dict]:
    return [get_model_status(mid) for mid in MODEL_CATALOG]


def _ensure_vggt_package(progress_cb: Optional[Callable[[float, str], None]] = None) -> None:
    """Install upstream facebookresearch/vggt package on demand (never bundled in GPL-3.0 repo)."""
    try:
        import vggt  # noqa: F401
        return
    except ImportError:
        pass
    import subprocess
    import sys

    if progress_cb:
        progress_cb(0.92, "正在安装 VGGT 模型代码包 (facebookresearch/vggt)...")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "https://github.com/facebookresearch/vggt/archive/refs/heads/main.zip",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
        raise RuntimeError(
            "VGGT 权重已下载，但自动安装 facebookresearch/vggt 代码包失败（请检查网络/GitHub 连接，或手动执行 "
            "pip install --no-deps https://github.com/facebookresearch/vggt/archive/refs/heads/main.zip）。\n"
            f"详情: {err_tail}"
        )


def _ensure_vggt_omega_package(progress_cb: Optional[Callable[[float, str], None]] = None) -> None:
    """Install upstream facebookresearch/vggt-omega package on demand (never bundled in GPL-3.0 repo)."""
    try:
        import vggt_omega  # noqa: F401
        return
    except ImportError:
        pass
    import subprocess
    import sys

    if progress_cb:
        progress_cb(0.92, "正在安装 VGGT-Omega 模型代码包 (facebookresearch/vggt-omega)...")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "https://github.com/facebookresearch/vggt-omega/archive/refs/heads/main.zip",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
        raise RuntimeError(
            "VGGT-Omega 权重已下载，但自动安装 facebookresearch/vggt-omega 代码包失败（请检查网络/GitHub 连接，或手动执行 "
            "pip install --no-deps https://github.com/facebookresearch/vggt-omega/archive/refs/heads/main.zip）。\n"
            f"详情: {err_tail}"
        )


def download_model(
    model_id: str,
    hf_endpoint: Optional[str] = None,
    allow_noncommercial: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Path:
    if model_id not in MODEL_CATALOG:
        raise ValueError(f"Unknown model id: {model_id}")
    spec = MODEL_CATALOG[model_id]
    if not spec.commercial_ok and not allow_noncommercial:
        raise PermissionError(
            f"模型 {spec.display_name} 的权重遵循 {spec.license} 非商用协议。"
            "请先在模型管理中勾选确认非商用用途后再下载。"
        )

    from huggingface_hub import hf_hub_download

    target_dir = get_local_model_dir(model_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    endpoint = hf_endpoint or os.environ.get("HF_ENDPOINT") or None

    if model_id == "panovggt":
        from .panovggt import REVISION, verify_weights
        if progress_cb:
            progress_cb(.01, "正在下载 PanoVGGT 高分辨率权重 model.pt（约 3.94 GB）…")
        path = hf_hub_download(repo_id=spec.repo_id, filename="model.pt", revision=REVISION,
                               local_dir=str(target_dir), endpoint=endpoint)
        if progress_cb:
            progress_cb(.95, "正在校验 PanoVGGT 权重…")
        verify_weights(Path(path))
        if progress_cb:
            progress_cb(1., "PanoVGGT 已就绪")
        return target_dir

    files = ["vggt_omega_1b_512.pt"] if model_id == "vggt-omega" else ["config.json", "model.safetensors"]
    for idx, fname in enumerate(files):
        if progress_cb:
            progress_cb(idx / len(files), f"正在下载 {spec.repo_id}/{fname} ...")
        hf_hub_download(
            repo_id=spec.repo_id,
            filename=fname,
            local_dir=str(target_dir),
            endpoint=endpoint,
        )

    # Auto-install optional upstream model definition package (not bundled in GPL-3.0 repo)
    if model_id == "vggt-1b":
        _ensure_vggt_package(progress_cb)
    elif model_id == "vggt-omega":
        _ensure_vggt_omega_package(progress_cb)

    if progress_cb:
        progress_cb(1.0, f"{spec.display_name} 下载完成")
    return target_dir


def delete_model(model_id: str) -> bool:
    import shutil

    if _CACHED_BACKBONE_KEY is not None and _CACHED_BACKBONE_KEY[0] == model_id:
        clear_backbone_cache()
    target_dir = get_local_model_dir(model_id)
    if target_dir.exists():
        shutil.rmtree(target_dir, ignore_errors=True)
        return True
    return False


def create_backbone(
    model_id: str,
    device: Optional["torch.device"] = None,
    dtype_name: str = "bfloat16",
    hf_endpoint: Optional[str] = None,
    allow_noncommercial: bool = False,
    enable_loop_vggt: bool = False,
    loop_vggt_k: int = 0,
) -> "GeometryBackbone":
    global _CACHED_BACKBONE_KEY, _CACHED_BACKBONE_OBJ
    import torch
    from .loop_vggt import resolve_loop_config

    loop_cfg = resolve_loop_config(model_id, enabled=enable_loop_vggt, stages_override=loop_vggt_k)

    if device is None:
        from ..compute import resolve_compute_device
        device = resolve_compute_device()

    if device.type == "cpu":
        dtype = torch.float32
    elif dtype_name == "bfloat16" and not torch.version.hip and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif dtype_name in ("bfloat16", "float16"):
        dtype = torch.float16
    else:
        dtype = torch.float32

    cache_key = (model_id, str(device), str(dtype))
    old_bb: Optional["GeometryBackbone"] = None
    with _BACKBONE_LOCK:
        if _CACHED_BACKBONE_KEY == cache_key and _CACHED_BACKBONE_OBJ is not None:
            _CACHED_BACKBONE_OBJ.set_loop_config(loop_cfg)
            return _CACHED_BACKBONE_OBJ
        # Switching model or device: explicitly unload & destroy old GPU weights + CUDA Graphs first!
        if _CACHED_BACKBONE_OBJ is not None:
            old_bb = _CACHED_BACKBONE_OBJ
            _CACHED_BACKBONE_KEY = None
            _CACHED_BACKBONE_OBJ = None
    if old_bb is not None:
        try:
            old_bb.unload()
        except Exception:
            pass
        del old_bb
        gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if not torch.version.hip and hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()

    if not is_model_downloaded(model_id):
        download_model(
            model_id=model_id,
            hf_endpoint=hf_endpoint,
            allow_noncommercial=allow_noncommercial,
        )

    local_dir = get_local_model_dir(model_id)
    bb: GeometryBackbone
    if model_id == "panovggt":
        from .panovggt import PanoVGGTBackbone

        bb = PanoVGGTBackbone(model_dir=local_dir, device=device, dtype=dtype)
    elif model_id in ("da3-small", "da3-base"):
        from .da3_kv import DA3KVBackbone

        bb = DA3KVBackbone(model_id=model_id, model_dir=local_dir, device=device, dtype=dtype)
    elif model_id == "vggt-omega":
        if not allow_noncommercial:
            raise PermissionError("VGGT-Omega 遵循 FAIR 非商用研究协议，必须显式确认第三方协议开关。")
        _ensure_vggt_omega_package()
        from .vggt_omega_kv import VGGTOmegaKVBackbone

        bb = VGGTOmegaKVBackbone(model_dir=local_dir, device=device, dtype=dtype)
    elif model_id == "vggt-1b":
        if not allow_noncommercial:
            raise PermissionError("VGGT-1B 遵循 Meta VGGT 协议，必须显式确认第三方协议开关。")
        _ensure_vggt_package()
        from .vggt_kv import VGGTKVBackbone

        bb = VGGTKVBackbone(model_dir=local_dir, device=device, dtype=dtype)
    elif model_id == "pi3x":
        if not allow_noncommercial:
            raise PermissionError("π³X 权重遵循 CC BY-NC 4.0，必须显式启用非商用确认开关。")
        from .pi3x_kv import Pi3XKVBackbone

        bb = Pi3XKVBackbone(model_dir=local_dir, device=device, dtype=dtype)
    else:
        raise ValueError(f"Unsupported backbone: {model_id}")

    bb.set_loop_config(loop_cfg)
    with _BACKBONE_LOCK:
        _CACHED_BACKBONE_KEY = cache_key
        _CACHED_BACKBONE_OBJ = bb
    return bb
