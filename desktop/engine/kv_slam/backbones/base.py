# SPDX-License-Identifier: GPL-3.0-or-later
"""Abstract interface for off-the-shelf multi-view geometry models with flexible KV caching."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import torch
    from .loop_vggt import LoopVGGTConfig


@dataclass
class KVCache:
    """Stores post-RoPE (K, V) tensors for each global-attention layer (Eq. 1)."""
    layers: Dict[int, Tuple[torch.Tensor, torch.Tensor]]
    num_ref_views: int
    image_size: Tuple[int, int]          # (H, W)
    extra: Dict[str, Any]


@dataclass
class BackboneCacheResult:
    poses_c2w: torch.Tensor              # (N, 4, 4) float32 camera-to-world in local frame G
    pointmaps: torch.Tensor              # (N, H, W, 3) float32 camera-frame 3D pointmaps
    confidences: torch.Tensor            # (N, H, W) float32 confidence maps
    descriptors: torch.Tensor            # (N, D) float32 L2-normalized image descriptors
    intrinsics: Optional[torch.Tensor]   # (N, 3, 3) float32 or None
    kv_cache: KVCache


@dataclass
class BackboneQueryResult:
    pose_c2w: torch.Tensor               # (4, 4) float32 camera-to-world in local frame G
    pointmap: torch.Tensor               # (H, W, 3) float32 camera-frame 3D pointmap
    confidence: torch.Tensor             # (H, W) float32 confidence map
    descriptor: torch.Tensor             # (D,) float32 L2-normalized image descriptor
    intrinsic: Optional[torch.Tensor]    # (3, 3) float32 or None


class GeometryBackbone(ABC):
    """Unified interface for DA3-Small, DA3-Base (Apache-2.0) and optional Pi3X (CC BY-NC 4.0)."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @property
    @abstractmethod
    def device(self) -> torch.device:
        ...

    @abstractmethod
    def build_cache(self, images_rgb_01: torch.Tensor) -> BackboneCacheResult:
        """
        Joint bidirectional inference on N reference frames (Eq. 1).
        Args:
            images_rgb_01: float32 tensor (N, 3, H, W) in [0, 1]
        """

    @abstractmethod
    def query_cache(self, image_rgb_01: torch.Tensor, kv_cache: KVCache) -> BackboneQueryResult:
        """
        Single-frame tracking query attending to fixed KV cache + self (Eq. 2).
        Args:
            image_rgb_01: float32 tensor (1, 3, H, W) in [0, 1]
        """

    def query_cache_batch(
        self,
        images_rgb_01: torch.Tensor,
        kv_cache: KVCache,
    ) -> List[BackboneQueryResult]:
        """
        Speculative batched tracking (Eq. 2) for B independent incoming frames attending
        to the SAME fixed KV cache + self (zero cross-frame mixing between the B queries).
        Args:
            images_rgb_01: float32 tensor (B, 3, H, W) in [0, 1]
        """
        return [self.query_cache(images_rgb_01[i : i + 1], kv_cache) for i in range(images_rgb_01.shape[0])]

    @abstractmethod
    def infer_pair(self, img_a: torch.Tensor, img_b: torch.Tensor) -> BackboneCacheResult:
        """Two-view bidirectional inference for loop closure geometric verification (Sec. 3.6)."""

    def set_loop_config(self, cfg: Optional["LoopVGGTConfig"]) -> None:
        """Configure optional training-free LoopVGGT damped-Euler block refinement."""
        self._loop_cfg = cfg

    @property
    def loop_config(self) -> Optional["LoopVGGTConfig"]:
        return getattr(self, "_loop_cfg", None)

    def unload(self) -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
