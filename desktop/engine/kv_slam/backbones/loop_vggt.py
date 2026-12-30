# SPDX-License-Identifier: GPL-3.0-or-later
"""
Training-Free Looped Vision Geometry Transformers (LoopVGGT, arXiv:2611.38227).

Replays a contiguous transformer block/pair window `K` times with damped Euler
updates (`h_{m} = h_{m-1} + (g(h_{m-1}) - h_{m-1}) / K`) and optional token-scope
gating / one-step anchor blending (`beta * g(x0) + (1 - beta) * F_K(x0)`).

Zero extra model weights required; works natively with KV-SLAM's flexible KV cache,
hardware FP8 quantization, and CUDA Graph query replay across all GeoRelief backbones.
Preset windows and K values follow Visionary-Laboratory/LoopVGGT (MIT License).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import torch


@dataclass(frozen=True)
class LoopVGGTConfig:
    """Configuration for training-free damped-Euler looped transformer inference."""

    enabled: bool = False
    start: int = 0             # Zero-based inclusive window start index
    end: int = 0               # Zero-based inclusive window end index
    stages: int = 1            # Total window evaluations K (K=1 == raw baseline, K-1 replays)
    token_scope: str = "all"   # "all" | "patch" (update patch tokens only, keep camera/register from anchor)
    anchor_beta: float = 0.0   # Blend weight beta in [0, 1] toward ordinary 1-pass output g(x0)
    unit: str = "pair"         # "pair" (frame+global attention pair) | "block" (single-view physical block)

    @property
    def active(self) -> bool:
        return bool(self.enabled and self.stages > 1 and self.end >= self.start >= 0)

    def label(self) -> str:
        if not self.active:
            return "off"
        beta_s = f", β={self.anchor_beta:g}" if self.anchor_beta > 0 else ""
        scope_s = f", {self.token_scope}" if self.token_scope != "all" else ""
        return f"[{self.start},{self.end}]×K{self.stages}{scope_s}{beta_s}"


# Paper-validated main-table presets (Visionary-Laboratory/LoopVGGT configs/main.json)
LOOP_VGGT_PRESETS: Dict[str, LoopVGGTConfig] = {
    "vggt-1b": LoopVGGTConfig(
        enabled=True, start=5, end=8, stages=4, token_scope="all", anchor_beta=0.0, unit="pair",
    ),
    "vggt-omega": LoopVGGTConfig(
        enabled=True, start=8, end=9, stages=4, token_scope="patch", anchor_beta=0.125, unit="pair",
    ),
    "pi3x": LoopVGGTConfig(
        enabled=True, start=4, end=8, stages=3, token_scope="all", anchor_beta=0.0, unit="pair",
    ),
    "panovggt": LoopVGGTConfig(
        # Pi3-derived 36-block (18-pair) spherical aggregator: matches Pi3 pair window [4, 8], K=3
        enabled=True, start=4, end=8, stages=3, token_scope="all", anchor_beta=0.0, unit="pair",
    ),
    "da3-base": LoopVGGTConfig(
        # Proportional single-view physical block inside DA3-Base's 4-block pre-alt stage (mirrors Giant [6,6] in 0..12)
        enabled=True, start=2, end=2, stages=3, token_scope="all", anchor_beta=0.0, unit="block",
    ),
    "da3-small": LoopVGGTConfig(
        enabled=True, start=2, end=2, stages=3, token_scope="all", anchor_beta=0.0, unit="block",
    ),
}


def resolve_loop_config(
    model_id: str,
    enabled: bool,
    stages_override: int = 0,
) -> LoopVGGTConfig:
    """Resolve the exact LoopVGGT preset for `model_id`, or disabled `K=1` when off."""
    if not enabled or stages_override == 1:
        return LoopVGGTConfig(enabled=False, stages=1)
    base = LOOP_VGGT_PRESETS.get(model_id)
    if base is None:
        return LoopVGGTConfig(enabled=False, stages=1)
    if stages_override and stages_override >= 2:
        k_clamped = int(max(2, min(6, stages_override)))
        return LoopVGGTConfig(
            enabled=True,
            start=base.start,
            end=base.end,
            stages=k_clamped,
            token_scope=base.token_scope,
            anchor_beta=base.anchor_beta,
            unit=base.unit,
        )
    return base


def _merge_token_scope(
    anchor: torch.Tensor,
    candidate: torch.Tensor,
    token_scope: str,
    patch_token_start: int,
) -> torch.Tensor:
    """Apply token-scoped gating (CUDA-Graph safe, zero host-device syncs)."""
    if token_scope == "all" or patch_token_start <= 0:
        return candidate
    if token_scope == "patch":
        # Keep special (camera + register) tokens fixed at the 1-pass anchor; update patch tokens only.
        return torch.cat(
            (anchor[..., :patch_token_start, :], candidate[..., patch_token_start:, :]),
            dim=-2,
        )
    raise ValueError(f"Unsupported LoopVGGT token_scope: {token_scope!r}")


def damped_euler_loop(
    x0: torch.Tensor,
    anchor: torch.Tensor,
    run_window: Callable[[torch.Tensor, bool], torch.Tensor],
    stages: int,
    *,
    token_scope: str = "all",
    anchor_beta: float = 0.0,
    patch_token_start: int = 0,
) -> torch.Tensor:
    """Execute K-stage training-free damped-Euler integration starting from `x0` and 1-pass `anchor = g(x0)`.

    Args:
        x0: Window input tensor before block `start`.
        anchor: Ordinary 1-pass window output `g(x0)` after block `end`.
        run_window: Callable `(hidden, is_last) -> proposal` replaying blocks `[start..end]`.
            `is_last` is True ONLY on the final replay (`stage == stages - 1`) so KV-SLAM
            backbones capture converged multi-view K/V tensors without extra overhead.
        stages: Total window evaluations `K >= 1` (`K=1` returns `anchor` unmodified).
        token_scope: `"all"` or `"patch"` (dim -2 must be token count `P` when `"patch"`).
        anchor_beta: Optional final blend weight toward `anchor` in `[0, 1]`.
        patch_token_start: Starting index of patch tokens along dim -2.
    """
    if stages <= 1:
        return anchor

    inv_k = 1.0 / float(stages)
    hidden = _merge_token_scope(
        anchor,
        x0 + (anchor - x0) * inv_k,
        token_scope,
        patch_token_start,
    )
    for stage in range(1, stages):
        is_last = stage == (stages - 1)
        proposal = run_window(hidden, is_last)
        candidate = hidden + (proposal - hidden) * inv_k
        hidden = _merge_token_scope(anchor, candidate, token_scope, patch_token_start)

    if anchor_beta > 0.0:
        blended = anchor_beta * anchor + (1.0 - anchor_beta) * hidden
        hidden = _merge_token_scope(anchor, blended, token_scope, patch_token_start)
    return hidden
