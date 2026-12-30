# SPDX-License-Identifier: GPL-3.0-or-later
"""Pluggable KV-cached geometry foundation model backbones."""

from .base import BackboneCacheResult, BackboneQueryResult, GeometryBackbone, KVCache
from .loop_vggt import LOOP_VGGT_PRESETS, LoopVGGTConfig, damped_euler_loop, resolve_loop_config
from .registry import MODEL_CATALOG, ModelSpec, create_backbone, get_model_status, download_model

__all__ = [
    "BackboneCacheResult",
    "BackboneQueryResult",
    "GeometryBackbone",
    "KVCache",
    "LOOP_VGGT_PRESETS",
    "LoopVGGTConfig",
    "damped_euler_loop",
    "resolve_loop_config",
    "MODEL_CATALOG",
    "ModelSpec",
    "create_backbone",
    "get_model_status",
    "download_model",
]
