# SPDX-License-Identifier: GPL-3.0-or-later
"""Cross-temporal visibility & de-ghosting checks shared by live previews, dense fusion, and TSDF baking."""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Mapping, Sequence

import numpy as np
import torch

from .geometry import sim3_inv
from .locality import visibility_radius

if TYPE_CHECKING:
    from .pipeline import KeyframeRecord


class MultiViewFilter:
    """Compare each sample to both spatial AND temporally-distant overlapping cameras.

    Eliminates double-wall / revisit ghosting ("重影") and floating mid-air depth
    hallucinations via cross-pass majority voting + free-space ray carving.
    """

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
        self._batch_limit = 12
        self._ids = list(ids)
        self._index = {kid: i for i, kid in enumerate(ids)}
        self._centers = np.array([poses[k][:3, 3] for k in ids], dtype=np.float64)
        axes = np.array([poses[k][:3, 2] for k in ids], dtype=np.float64).reshape(-1, 3)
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
        """Select up to 12 diverse overlapping views: 6 spatially nearest + 6 temporally separated revisits.

        Checking temporally distant revisits ensures two drifted passes observing the same wall
        directly compete against each other instead of only voting within their own local pass!
        """
        i = self._index[kid]
        n_total = len(self._ids)
        cos = self._axes @ self._axes[i]
        dist = np.linalg.norm(self._centers - self._centers[i], axis=1)
        if kid in self._maps:
            depth = self._maps[kid][0][::16, ::16].numpy()
            valid = depth[np.isfinite(depth) & (depth > 0)]
            if valid.size:
                scale = 1. / max(np.linalg.norm(self._inverse[kid][:3, 0]), 1.e-8)
                radius = visibility_radius(self._centers, i, np.median(valid)*scale)
                cos[dist > radius] = -1.
        score = dist / np.maximum(cos, 0.25)
        order = np.argsort(score, kind="stable")

        neighbors = []
        picked = {i}

        # 1. Up to 6 nearest overlapping spatial neighbors (local geometric consensus)
        for j in order:
            if j in picked:
                continue
            if cos[j] > 0.15 and self._ids[j] in self._maps:
                neighbors.append(self._ids[j])
                picked.add(int(j))
                if len(neighbors) == 6:
                    break

        # 2. Up to 6 temporally separated overlapping neighbors (cross-pass loop/revisit de-ghosting!)
        if n_total > 10:
            min_gap = max(5, n_total // 12)
            for j in order:
                if j in picked:
                    continue
                if abs(int(j) - i) >= min_gap and cos[j] > 0.12 and self._ids[j] in self._maps:
                    neighbors.append(self._ids[j])
                    picked.add(int(j))
                    if len(neighbors) >= 12:
                        break

        return neighbors

    def _view(self, kid):
        if self.device is None:
            return (self._inverse[kid], *(t.numpy() for t in self._maps[kid]))
        if kid not in self._cache:
            # Bound GPU memory even for long sequences and high-resolution models.
            if len(self._cache) >= 24:
                self._cache.popitem(last=False)
            self._cache[kid] = (
                torch.as_tensor(self._inverse[kid], dtype=torch.float64, device=self.device),
                *(t.to(self.device, non_blocking=True) for t in self._maps[kid]),
            )
        self._cache.move_to_end(kid)
        return self._cache[kid]

    @staticmethod
    def _quality(conf, observations):
        # Prefer repeatedly fused pixels with strong confidence
        count = observations.clip(1, 8)
        return conf + 0.008 * (count.float() if torch.is_tensor(count) else count.astype(np.float32))

    @torch.no_grad()
    def keep(self, kid, xyz, confidence, observations):
        """Vote in groups when the GPU can hold more than one projection."""
        neighbors = self._neighbors(kid)
        batch = 1
        if self.device is not None and self.device.type == "cuda" and len(neighbors) > 1:
            pixels = max(self._maps[j][0].numel() for j in neighbors)
            if len({self._maps[j][0].shape for j in neighbors}) == 1:
                # Approximate temporary cost for stacked view maps and double-precision
                # projections. A failed allocation lowers the bound for the rest of this scan.
                cost = pixels * 12 + len(xyz) * 160
                batch = min(len(neighbors), self._batch_limit, max(1, (256 << 20) // max(cost, 1)))
        while True:
            try:
                return self._vote(kid, xyz, confidence, observations, neighbors, batch)
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
            self._cache.clear()
            torch.cuda.empty_cache()
            self._batch_limit = batch = max(1, batch // 2)

    def _vote(self, kid, xyz, confidence, observations, neighbors, batch):
        xp = np if self.device is None else torch
        support = xp.zeros_like(confidence, dtype=xp.int16)
        conflicts = xp.zeros_like(support)
        free_hits = xp.zeros_like(support)
        beaten = xp.zeros_like(confidence, dtype=bool)
        corrections = []
        origin = self._centers[self._index[kid]]
        quality = self._quality(confidence, observations)

        for start in range(0, len(neighbors), batch):
            group = neighbors[start:start+batch]
            # Subtract the ENU offset in float64 before projecting to image coordinates.
            if batch == 1:
                other = group[0]
                inv, depth, conf, obs = self._view(other)
                fx, fy, cx, cy = self._intrinsics[other]
                other_inv = self._inverse[other]
                origin_z = float(other_inv[2, :3] @ origin + other_inv[2, 3])
                newer = other > kid
                p = xyz @ inv[:3, :3].T + inv[:3, 3]
            else:
                inv, depth, conf, obs = (torch.stack(t) for t in zip(*(self._view(j) for j in group)))
                params = [(*self._intrinsics[j], self._inverse[j][2, :3] @ origin + self._inverse[j][2, 3],
                           j > kid) for j in group]
                fx, fy, cx, cy, origin_z, later = torch.as_tensor(
                    params, dtype=torch.float64, device=self.device).T.unsqueeze(-1)
                newer = later.bool()
                p = xyz @ inv[:, :3, :3].transpose(1, 2) + inv[:, None, :3, 3]
            h, w = depth.shape[-2:]
            z = p[..., 2]
            inv_z = 1.0 / z.clip(0.05, None)
            u = fx * p[..., 0] * inv_z + cx
            v = fy * p[..., 1] * inv_z + cy
            inside = (z > 0.05) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if self.device is None:
                u = u.clip(0, w - 1).astype(np.intp)
                v = v.clip(0, h - 1).astype(np.intp)
            else:
                u = u.clip(0, w - 1).long()
                v = v.clip(0, h - 1).long()
            idx = (v, u) if batch == 1 else (torch.arange(len(group), device=self.device)[:, None], v, u)
            zo, co = depth[idx], conf[idx]
            valid = inside & xp.isfinite(zo) & (zo > 0.05) & xp.isfinite(co) & (co >= self.tau_conf)

            # Tighter single-sheet tolerance (1.8%) and wider double-wall split detection (up to 22% depth)
            gap = abs(z - zo)
            scale = xp.maximum(z, zo)
            same = gap <= 0.018 * scale
            split = gap <= 0.22 * scale
            free = (z < zo) & ~split
            conflict = valid & ~same & (split | free)
            other_quality = self._quality(co, obs[idx])
            wins = (other_quality > quality) | ((other_quality == quality) & newer)

            hit = valid & free & (co >= 0.72 * confidence)
            better = conflict & (wins | (free & (co >= 0.78 * confidence)))
            if batch == 1:
                support += valid & same
                conflicts += conflict
                free_hits += hit
                beaten |= better
            else:
                support += (valid & same).sum(0, dtype=torch.int16)
                conflicts += conflict.sum(0, dtype=torch.int16)
                free_hits += hit.sum(0, dtype=torch.int16)
                beaten |= better.any(0)

            # Independent neighbors seeing the same competing surface layer overrule isolated ghosts
            along = z - origin_z
            usable = conflict & split & (along > 0.25 * z)
            correction = (zo - z) / along.clip(1e-6, None)
            offsets = xp.where(usable, correction, 0.0)
            if batch == 1:
                corrections.append(offsets)
            else:
                corrections.extend(offsets.unbind(0))

        # 1. Majority winner-take-all between competing split layers (prevents both ghost passes surviving!)
        reject = beaten & (conflicts > support)
        # 2. Free-space ray carving: if >= 2 views cleanly look straight through a floating point into a real wall behind it
        reject |= (free_hits >= 2) & (free_hits > support)
        # 3. Consensus layer override: >= 2 neighbors agreeing on a competing surface shift beat an isolated ghost
        if len(corrections) >= 2:
            if self.device is None:
                offsets = np.sort(np.stack(corrections), axis=0)
            else:
                offsets = torch.sort(torch.stack(corrections), dim=0).values
            a, b = offsets[:-1], offsets[1:]
            consensus = ((a * b > 0) & (b - a <= 0.025)).any(0)
            reject |= consensus & ((support == 0) | (beaten & (conflicts >= support + 1)))
        return ~reject
