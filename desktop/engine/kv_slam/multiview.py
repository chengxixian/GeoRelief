# SPDX-License-Identifier: GPL-3.0-or-later
"""Visibility checks shared by the streaming preview and dense CPU/CUDA fusion."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
import torch

from .geometry import sim3_inv

if TYPE_CHECKING:
    from .pipeline import KeyframeRecord


class MultiViewFilter:
    """Compare each sample to overlapping cameras in their own depth units."""

    def __init__(
        self,
        ids: Sequence[int],
        keyframes: Mapping[int, KeyframeRecord],
        poses: Mapping[int, np.ndarray],
        tau_conf: float,
        device: torch.device | None = None,
    ):
        self.tau_conf = tau_conf
        self.device = device
        self._maps = {}
        self._intrinsics = {}
        self._inverse = {}
        self._cache = OrderedDict()
        self._ids = list(ids)
        self._index = {kid: i for i, kid in enumerate(ids)}
        self._centers = np.array([poses[k][:3, 3] for k in ids])
        axes = np.array([poses[k][:3, 2] for k in ids]).reshape(-1, 3)
        self._axes = axes / np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-9)
        for kid in ids:
            kf = keyframes[kid]
            # Fusion replaces tensors. Retain references from one update together.
            with kf.lock:
                K = kf.intrinsic
                if K is None or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
                    continue
                self._maps[kid] = (kf.pointmap[..., 2], kf.confidence, kf.obs_count)
            self._intrinsics[kid] = tuple(map(float, (K[0, 0], K[1, 1], K[0, 2], K[1, 2])))
            self._inverse[kid] = sim3_inv(poses[kid])

    def _neighbors(self, kid: int):
        # At a switchback the nearest cameras may face the opposite wall.
        i = self._index[kid]
        cos = self._axes @ self._axes[i]
        dist = np.linalg.norm(self._centers - self._centers[i], axis=1)
        order = np.argsort(dist / np.maximum(cos, 0.25), kind="stable")
        neighbors = []
        for j in order:
            if j != i and cos[j] > 0.15 and self._ids[j] in self._maps:
                neighbors.append(self._ids[j])
                if len(neighbors) == 6:
                    break
        return neighbors

    def _view(self, kid):
        if self.device is None:
            return (self._inverse[kid], *(t.numpy() for t in self._maps[kid]))
        if kid not in self._cache:
            # Bound GPU memory even for long sequences and high-resolution models.
            if len(self._cache) >= 16:
                self._cache.popitem(last=False)
            self._cache[kid] = (
                torch.as_tensor(self._inverse[kid], dtype=torch.float64, device=self.device),
                *(t.to(self.device, non_blocking=True) for t in self._maps[kid]),
            )
        self._cache.move_to_end(kid)
        return self._cache[kid]

    @staticmethod
    def _quality(conf, observations):
        # Small, capped bonus for repeated observations of THIS pixel only.
        count = observations.clip(1, 5)
        return conf + 0.005 * (count.float() if torch.is_tensor(count) else count.astype(np.float32))

    @torch.no_grad()
    def keep(self, kid, xyz, confidence, observations):
        """Return a mask aligned with xyz and RGB, including the all-rejected case."""
        xp = np if self.device is None else torch
        support = xp.zeros_like(confidence, dtype=xp.int16)
        conflicts = xp.zeros_like(support)
        beaten = xp.zeros_like(confidence, dtype=bool)
        corrections = []
        origin = self._centers[self._index[kid]]
        quality = self._quality(confidence, observations)

        for other in self._neighbors(kid):
            inv, depth, conf, obs = self._view(other)
            h, w = depth.shape
            fx, fy, cx, cy = self._intrinsics[other]
            # Subtract the ENU offset in float64 before projecting to image coordinates.
            p = xyz @ inv[:3, :3].T + inv[:3, 3]
            z = p[:, 2]
            inv_z = 1.0 / z.clip(0.05, None)
            u = fx * p[:, 0] * inv_z + cx
            v = fy * p[:, 1] * inv_z + cy
            inside = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            # Backprojection uses i + 0.5. Truncation on the positive image domain
            # selects the containing pixel, including the last row and column.
            if self.device is None:
                u = u.clip(0, w - 1).astype(np.intp)
                v = v.clip(0, h - 1).astype(np.intp)
            else:
                u = u.clip(0, w - 1).long()
                v = v.clip(0, h - 1).long()
            zo, co = depth[v, u], conf[v, u]
            valid = inside & xp.isfinite(zo) & (zo > 0.05) & xp.isfinite(co) & (co >= self.tau_conf)
            # A symmetric tolerance avoids classifying a split as occlusion in only
            # one direction. A much closer surface hides the sample and cannot vote.
            gap = abs(z - zo)
            scale = xp.maximum(z, zo)
            same = gap <= 0.02 * scale
            split = gap <= 0.12 * scale
            free = (z < zo) & ~split
            conflict = valid & ~same & (split | free)
            other_quality = self._quality(co, obs[v, u])
            wins = (other_quality > quality) | ((other_quality == quality) & (other > kid))
            support += valid & same
            conflicts += conflict
            beaten |= conflict & (wins | (free & (co >= 0.95 * confidence)))
            # Two independent neighbors seeing the same competing layer can
            # overrule an isolated high-confidence hallucination. Compare signed
            # depth corrections along the source ray in units of its length.
            other_inv = self._inverse[other]
            origin_z = float(other_inv[2, :3] @ origin + other_inv[2, 3])
            along = z - origin_z
            usable = conflict & split & (along > 0.25 * z)
            correction = (zo - z) / along.clip(1e-6, None)
            corrections.append(xp.where(usable, correction, 0.0))

        # A single contradictory view must not punch holes in a corroborated
        # surface. Unobserved and genuinely occluded points have no negative votes.
        reject = beaten & (conflicts > 2 * support)
        if len(corrections) >= 2:
            # Sorted adjacent pairs find agreement regardless of camera order.
            if self.device is None:
                offsets = np.sort(np.stack(corrections), axis=0)
            else:
                offsets = torch.sort(torch.stack(corrections), dim=0).values
            a, b = offsets[:-1], offsets[1:]
            consensus = ((a * b > 0) & (b - a <= 0.02)).any(0)
            # Count the source itself when breaking a tie between two layers.
            reject |= consensus & ((support == 0) | (beaten & (conflicts >= support + 1)))
        return ~reject
