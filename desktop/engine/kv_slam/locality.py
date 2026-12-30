# SPDX-License-Identifier: GPL-3.0-or-later
"""Bound matching in the current reconstruction's units, independently of VRAM."""
from __future__ import annotations

import numpy as np


def local_radius(ids, poses, ceiling):
    """Six typical keyframe steps. A single bad step cannot expand the search."""
    tail = [poses[k] for k in ids[-13:] if k in poses]
    if not tail:
        return float(ceiling)
    centers = np.stack([T[:3, 3] for T in tail])
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    steps = steps[np.isfinite(steps)]
    # Preserve stationary turns, which have small translation but useful overlap.
    floor = .04 * np.linalg.norm(tail[-1][:3, 0])
    extent = 6. * float(np.median(steps)) if len(steps) >= 3 else min(.85, float(ceiling))
    return min(float(ceiling), max(float(floor), extent, 1e-6))


def near_pose(pose, anchor, radius, min_cos=None):
    delta = pose[:3, 3] - anchor[:3, 3]
    if not delta @ delta <= radius*radius:
        return False
    if min_cos is None:
        return True
    a, b = pose[:3, 2], anchor[:3, 2]
    return bool(a @ b >= min_cos * np.linalg.norm(a) * np.linalg.norm(b))


def local_candidates(ids, poses, cfg, *, view=None):
    """Anchor at the last committed pose, never at a possibly drifted query."""
    if not ids or not poses:
        return set(ids)
    anchor = poses[ids[-1]]
    radius = local_radius(ids, poses, cfg.r_sp)
    recent = ids[-max(12, min(cfg.k, 24)):]
    keep = {k for k in recent if k in poses and near_pose(poses[k], anchor, radius)
            and (view is None or near_pose(poses[k], view, radius * 1.25, .10))}
    # A local solve needs an anchor even if tracking has just diverged.
    keep.add(ids[-1])
    return keep


def plausible_recovery(candidate, trusted, ids, poses, cfg, elapsed_ms):
    """Reject teleportation before committing a changed cache or map edge."""
    if not np.isfinite(candidate).all():
        return False
    radius = local_radius(ids, poses, cfg.r_sp)
    # Allow up to two typical keyframe steps on a short gap. Even a prolonged
    # loss never authorizes jumping across the whole map.
    gap = float(np.clip(elapsed_ms/1000., 0., 1.))
    return near_pose(candidate, trusted, radius * (1 + 2*gap)/3)


def visibility_radius(centers, index, scene_depth):
    """Range for cross-view tests in either a local frame or a georeferenced cloud."""
    if not np.isfinite(scene_depth) or scene_depth <= 0:
        return 0.
    local = centers[max(0, index-6):index+7]
    steps = np.linalg.norm(np.diff(local, axis=0), axis=1)
    typical = float(np.median(steps)) if steps.size else 0.
    return float(np.clip(6*typical, .20*scene_depth, .85*scene_depth))
