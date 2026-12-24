# SPDX-License-Identifier: GPL-3.0-or-later
"""Historical support view selection & geometric support checks (KV-SLAM Sec. 3.2 & 3.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .config import KVSlamConfig
from .geometry import iterative_pointmap_match, sim3_inv


@dataclass
class SupportEvalResult:
    joint_coverage: float          # c_t(B)
    best_pairwise: float           # b_t(B)
    per_kf_p: Dict[int, float]
    per_kf_q: Dict[int, float]
    per_kf_conf_map: Dict[int, torch.Tensor]
    per_kf_mask: Dict[int, torch.Tensor]
    is_sufficient: bool


def evaluate_geometric_support(
    ref_kf_ids: Sequence[int],
    ref_poses_world: Dict[int, np.ndarray],
    ref_pointmaps: Dict[int, torch.Tensor],
    ref_confs: Dict[int, torch.Tensor],
    cur_pose_world: np.ndarray,
    cur_pts: torch.Tensor,
    cur_conf: torch.Tensor,
    cfg: KVSlamConfig,
    device: torch.device,
) -> SupportEvalResult:
    """Compute Eq. (3) joint coverage c_t(B), best pairwise support b_t(B), and Eq. (4) check."""
    per_p: Dict[int, float] = {}
    per_q: Dict[int, float] = {}
    per_conf: Dict[int, torch.Tensor] = {}
    per_mask: Dict[int, torch.Tensor] = {}

    cur_inv = sim3_inv(cur_pose_world)
    union_mask: torch.Tensor | None = None
    best_pair = 0.0

    for kf_id in ref_kf_ids:
        T_dst_src_np = cur_inv @ ref_poses_world[kf_id]
        T_dst_src = torch.from_numpy(T_dst_src_np).to(device=device, dtype=torch.float32)

        src_pts = ref_pointmaps[kf_id].to(device=device, non_blocking=True)
        src_conf = ref_confs[kf_id].to(device=device, non_blocking=True)

        p_i, q_i, mask_i, conf_i = iterative_pointmap_match(
            src_pts=src_pts,
            src_conf=src_conf,
            dst_pts=cur_pts,
            dst_conf=cur_conf,
            T_dst_src=T_dst_src,
            tau_conf=cfg.tau_conf,
            dist_rel_thresh=cfg.match_dist_rel_thresh,
            n_iters=cfg.match_gn_iters,
        )
        per_p[kf_id] = p_i
        per_q[kf_id] = q_i
        per_mask[kf_id] = mask_i
        per_conf[kf_id] = conf_i

        pair_score = min(p_i, q_i)
        if pair_score > best_pair:
            best_pair = pair_score
        union_mask = mask_i if union_mask is None else (union_mask | mask_i)

    if union_mask is None or union_mask.numel() == 0:
        joint_cov = 0.0
    else:
        joint_cov = float(union_mask.sum().item()) / float(union_mask.numel())

    # Eq. (4): insufficient when b_t < tau_strong AND (c_t < tau_cov OR b_t < tau_pair)
    insufficient = (best_pair < cfg.tau_strong) and (
        joint_cov < cfg.tau_cov or best_pair < cfg.tau_pair
    )
    return SupportEvalResult(
        joint_coverage=joint_cov,
        best_pairwise=best_pair,
        per_kf_p=per_p,
        per_kf_q=per_q,
        per_kf_conf_map=per_conf,
        per_kf_mask=per_mask,
        is_sufficient=not insufficient,
    )


def select_historical_support_views(
    active_ids: Sequence[int],
    all_kf_ids: Sequence[int],
    kf_poses_world: Dict[int, np.ndarray],
    kf_pointmaps: Dict[int, torch.Tensor],
    kf_confs: Dict[int, torch.Tensor],
    cur_pose_world: np.ndarray,
    cur_pts: torch.Tensor,
    cur_conf: torch.Tensor,
    cfg: KVSlamConfig,
    device: torch.device,
) -> Tuple[List[int], float, float]:
    """
    Sec. 3.3 Historical Support View Selection.

    Builds bounded pool P_t <= A u R_t u S_t (max N_pool=32), qualifies candidates
    covering >= 3% valid pixels, then runs greedy submodular max-coverage on Eq. (5)
    until Eq. (6) F_t(B) >= tau_sel * F_t(P_t+) with at least ceil(k/2)-1 views
    and at most k-1 views.

    Returns:
        (selected_H_t, joint_cov_H_t, best_pair_H_t)
    """
    k = cfg.k
    min_views = max(1, math.ceil(k / 2) - 1)
    max_views = max(1, k - 1)

    # 1. Construct bounded candidate pool P_t: A -> R_t (recent k) -> S_t (spatial within r_sp)
    pool: List[int] = []
    seen = set()

    def _add(kf_id: int) -> None:
        if kf_id not in seen and len(pool) < cfg.n_pool:
            seen.add(kf_id)
            pool.append(kf_id)

    for kid in active_ids:
        _add(kid)

    recent_k = list(all_kf_ids[-k:])[::-1]
    for kid in recent_k:
        _add(kid)

    cur_center = cur_pose_world[:3, 3]
    spatial_cands: List[Tuple[float, int]] = []
    for kid in all_kf_ids:
        if kid in seen:
            continue
        dist = float(np.linalg.norm(kf_poses_world[kid][:3, 3] - cur_center))
        if dist <= cfg.r_sp:
            spatial_cands.append((dist, kid))
    spatial_cands.sort(key=lambda x: x[0])
    for _, kid in spatial_cands:
        _add(kid)

    if not pool:
        return [], 0.0, 0.0

    # 2. Match candidates to current view and retain P_t+ covering >= min_cand_coverage
    eval_res = evaluate_geometric_support(
        ref_kf_ids=pool,
        ref_poses_world=kf_poses_world,
        ref_pointmaps=kf_pointmaps,
        ref_confs=kf_confs,
        cur_pose_world=cur_pose_world,
        cur_pts=cur_pts,
        cur_conf=cur_conf,
        cfg=cfg,
        device=device,
    )

    qualified = [kid for kid in pool if eval_res.per_kf_q.get(kid, 0.0) >= cfg.min_cand_coverage]
    if not qualified:
        # Fallback: take recent committed keyframes
        fallback = list(all_kf_ids[-min_views:])
        return fallback, 0.0, 0.0

    # Compute total pool support F_t(P_t+)
    pool_max = torch.zeros_like(eval_res.per_kf_conf_map[qualified[0]])
    for kid in qualified:
        pool_max = torch.maximum(pool_max, eval_res.per_kf_conf_map[kid])
    total_support = float(pool_max.sum().item())

    # 3. Submodular greedy selection (Eq. 5 & 6)
    selected: List[int] = []
    remaining = list(qualified)
    cur_max = torch.zeros_like(pool_max)
    cur_val = 0.0

    while remaining and len(selected) < max_views:
        best_kid = None
        best_gain = -1.0
        best_next_map = None
        for kid in remaining:
            cand_map = torch.maximum(cur_max, eval_res.per_kf_conf_map[kid])
            gain = float(cand_map.sum().item()) - cur_val
            if gain > best_gain:
                best_gain = gain
                best_kid = kid
                best_next_map = cand_map
        if best_kid is None or best_next_map is None:
            break
        selected.append(best_kid)
        remaining.remove(best_kid)
        cur_max = best_next_map
        cur_val += max(best_gain, 0.0)

        if len(selected) >= min_views and total_support > 1e-8:
            if cur_val >= cfg.tau_sel * total_support:
                break

    # Supplement with recent committed keyframes if fewer than ceil(k/2)-1
    if len(selected) < min_views:
        sel_set = set(selected)
        for kid in reversed(all_kf_ids):
            if kid not in sel_set:
                selected.append(kid)
                sel_set.add(kid)
                if len(selected) >= min_views:
                    break

    # Compute c_t(H_t) and b_t(H_t) for map reuse decision (Sec. 3.4)
    union_mask: torch.Tensor | None = None
    best_pair = 0.0
    for kid in selected:
        if kid in eval_res.per_kf_mask:
            m = eval_res.per_kf_mask[kid]
            union_mask = m if union_mask is None else (union_mask | m)
            pair = min(eval_res.per_kf_p[kid], eval_res.per_kf_q[kid])
            best_pair = max(best_pair, pair)

    cov_h = float(union_mask.sum().item()) / float(union_mask.numel()) if union_mask is not None else 0.0
    return selected, cov_h, best_pair
