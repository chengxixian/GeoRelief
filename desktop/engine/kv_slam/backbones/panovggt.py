# SPDX-License-Identifier: GPL-3.0-or-later
"""PanoVGGT predicts a jointly scaled window of spherical cameras, not a KV query."""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch

from .loop_vggt import LoopVGGTConfig


REVISION = "9722ecd501b7b2234106ae37e44caeab84fbc035"
WEIGHT_BYTES = 3939890032
SHA256 = "4adab888064ef206c20ab42c08c5f973e3bd98a813fa2c3d849b4d445e278670"


@lru_cache(maxsize=3)
def _validate(path: Path, mtime: int, ctime: int):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHA256:
        raise ValueError("PanoVGGT 高分辨率权重校验失败，请在模型管理中删除并重新下载。")


def verify_weights(path: Path):
    stat = path.stat()
    if stat.st_size != WEIGHT_BYTES:
        raise ValueError("PanoVGGT model.pt 大小不符，下载可能尚未完成。")
    _validate(path, stat.st_mtime_ns, stat.st_ctime_ns)


class PanoVGGTBackbone:
    model_id = "panovggt"

    def __init__(self, model_dir: Path, device: torch.device, dtype: torch.dtype):
        from ._panovggt.models.panovggt_model import PanoVGGTModel

        self.device, self.dtype = device, dtype
        path = model_dir / "model.pt"
        verify_weights(path)
        # The local depth and camera heads define the same world-points output
        # used by upstream inference. Skip the independent auxiliary global head.
        with torch.device("meta"):
            model = PanoVGGTModel(enable_global_points=False)
        state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        weights = {}
        for key, param in model.state_dict().items():
            value = state.get(key)
            if value is None or value.shape != param.shape:
                raise ValueError(f"PanoVGGT 权重不匹配 {key}")
            # Both heads explicitly disable autocast for depth exp and rotation SVD.
            target = torch.float32 if key.startswith(("point_head.", "camera_head.")) else dtype
            weights[key] = value.to(device=device, dtype=target)
        model.load_state_dict(weights, strict=True, assign=True)
        del state, weights
        self.model = model.to(device=device).eval().requires_grad_(False)
        self._loop_cfg: LoopVGGTConfig = LoopVGGTConfig()

    def set_loop_config(self, cfg: LoopVGGTConfig | None) -> None:
        self._loop_cfg = cfg if cfg is not None else LoopVGGTConfig()
        if self.model is not None and hasattr(self.model, "aggregator"):
            self.model.aggregator.loop_cfg = self._loop_cfg

    @property
    def loop_config(self) -> LoopVGGTConfig:
        return self._loop_cfg

    @torch.inference_mode()
    def predict(self, frames):
        """Return camera-to-window poses and per-pixel radial ranges (not Z)."""
        images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
        images = images.to(device=self.device, dtype=torch.float32).div_(255)
        mixed = self.device.type == "cuda" and self.dtype != torch.float32
        with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=mixed):
            prediction = self.model(images.unsqueeze(0))
        poses = prediction["camera_poses"][0].double().cpu().numpy()
        depths = prediction["depth"][0, ..., 0].float().cpu().numpy()
        if (poses.shape != (len(frames), 4, 4) or not np.isfinite(poses).all()
                or np.any(np.abs(np.linalg.det(poses[:, :3, :3]) - 1) > .01)):
            raise RuntimeError("PanoVGGT 返回了无效的全景相机位姿。")
        if depths.shape != images.shape[:1] + images.shape[2:]:
            raise RuntimeError("PanoVGGT 深度尺寸与全景输入不一致。")
        valid = np.isfinite(depths) & (depths > 0)
        if np.any(valid.mean(axis=(1, 2)) < .5):
            raise RuntimeError("PanoVGGT 有效深度不足，请检查全景格式或切换计算设备。")
        depths[~valid] = 0
        return poses, depths

    def unload(self):
        self.model = None
