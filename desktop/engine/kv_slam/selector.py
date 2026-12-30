# SPDX-License-Identifier: GPL-3.0-or-later
"""Historical support view selection & geometric support checks (KV-SLAM Sec. 3.2 & 3.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import KVSlamConfig
from .locality import local_candidates
from .geometry import (
    PreparedMatchTarget,
    batched_pointmap_match,
    compute_match_stride,
    sim3_inv,
)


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
    ref_already_strided: bool = False,
    precomputed: Optional[SupportEvalResult] = None,
) -> SupportEvalResult:
    """Compute Eq. (3) joint coverage c_t(B), best pairwise support b_t(B), and Eq. (4) check."""
    per_p: Dict[int, float] = {}
    per_q: Dict[int, float] = {}
    per_conf: Dict[int, torch.Tensor] = {}
    per_mask: Dict[int, torch.Tensor] = {}

    cur_inv = sim3_inv(cur_pose_world)
    H, W = cur_pts.shape[0], cur_pts.shape[1]
    eff_stride = compute_match_stride(H, W)

    # Separate already-evaluated active keyframes from uncomputed candidates
    todo_ids: List[int] = []
    for kf_id in ref_kf_ids:
        if precomputed is not None and kf_id in precomputed.per_kf_p:
            per_p[kf_id] = precomputed.per_kf_p[kf_id]
            per_q[kf_id] = precomputed.per_kf_q[kf_id]
            per_mask[kf_id] = precomputed.per_kf_mask[kf_id]
            per_conf[kf_id] = precomputed.per_kf_conf_map[kf_id]
        else:
            todo_ids.append(kf_id)

    if todo_ids:
        prepared_dst = PreparedMatchTarget(cur_pts, eff_stride)
        T_list = [cur_inv @ ref_poses_world[kid] for kid in todo_ids]
        T_batch = torch.from_numpy(np.stack(T_list, axis=0).astype(np.float32)).to(device=device, non_blocking=True)

        pts_list: List[torch.Tensor] = []
        conf_list: List[torch.Tensor] = []
        for kid in todo_ids:
            sp = ref_pointmaps[kid]
            sc = ref_confs[kid]
            if not ref_already_strided:
                sp = sp[::eff_stride, ::eff_stride]
                sc = sc[::eff_stride, ::eff_stride]
            if sp.device != device:
                sp = sp.to(device=device, non_blocking=True)
            if sc.device != device:
                sc = sc.to(device=device, non_blocking=True)
            pts_list.append(sp)
            conf_list.append(sc)

        src_pts_b = torch.stack(pts_list, dim=0)
        src_conf_b = torch.stack(conf_list, dim=0)

        p_all, q_all, masks_b, confs_b = batched_pointmap_match(
            src_pts_batch=src_pts_b,
            src_conf_batch=src_conf_b,
            T_dst_src_batch=T_batch,
            prepared_dst=prepared_dst,
            tau_conf=cfg.tau_conf,
            dist_rel_thresh=cfg.match_dist_rel_thresh,
            n_iters=cfg.match_gn_iters,
        )
        # Single batched CPU readback for all K keyframes + union mask!
        union_new = masks_b.any(dim=0)
        for kid in ref_kf_ids:
            if kid in per_mask:
                union_new = union_new | per_mask[kid]
        cov_t = union_new.float().mean()
        stats_cpu = torch.cat([p_all, q_all, cov_t.unsqueeze(0)]).cpu().tolist()
        k_n = len(todo_ids)
        for idx, kid in enumerate(todo_ids):
            per_p[kid] = float(stats_cpu[idx])
            per_q[kid] = float(stats_cpu[k_n + idx])
            per_mask[kid] = masks_b[idx]
            per_conf[kid] = confs_b[idx]
        joint_cov = float(stats_cpu[2 * k_n])
    else:
        union_mask: torch.Tensor | None = None
        for kf_id in ref_kf_ids:
            m = per_mask[kf_id]
            union_mask = m if union_mask is None else (union_mask | m)
        joint_cov = float(union_mask.float().mean().item()) if union_mask is not None and union_mask.numel() > 0 else 0.0

    best_pair = 0.0
    for kf_id in ref_kf_ids:
        pair_score = min(per_p[kf_id], per_q[kf_id])
        if pair_score > best_pair:
            best_pair = pair_score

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


@torch.no_grad()
def evaluate_geometric_support_batch(
    ref_kf_ids: Sequence[int],
    ref_poses_world_gpu64: torch.Tensor,
    ref_pts_stack: torch.Tensor,
    ref_conf_stack: torch.Tensor,
    T_world_local_gpu64: torch.Tensor,
    cur_poses_local_gpu: torch.Tensor,
    cur_pts_list: Sequence[torch.Tensor],
    cur_conf_list: Sequence[torch.Tensor],
    cfg: KVSlamConfig,
    device: torch.device,
) -> Tuple[List[np.ndarray], List[SupportEvalResult]]:
    """Zero-intermediate-sync batched GPU support evaluation for B speculative tracking frames.

    Executes all B world-pose transforms, relative transforms, and iterative pointmap matches
    back-to-back on GPU and performs ONE single GPU->CPU transfer for the whole batch!
    """
    B = len(cur_pts_list)
    k_n = len(ref_kf_ids)
    cur_poses_w_gpu64 = T_world_local_gpu64.unsqueeze(0) @ cur_poses_local_gpu.to(device=device, dtype=torch.float64)
    cur_inv_all, _ = torch.linalg.inv_ex(cur_poses_w_gpu64)
    T_all = (cur_inv_all.unsqueeze(1) @ ref_poses_world_gpu64.unsqueeze(0)).float()  # (B, K, 4, 4)

    H, W = cur_pts_list[0].shape[0], cur_pts_list[0].shape[1]
    eff_stride = compute_match_stride(H, W)

    masks_list: List[torch.Tensor] = []
    confs_list: List[torch.Tensor] = []
    stats_rows: List[torch.Tensor] = []
    for b in range(B):
        prepared_dst = PreparedMatchTarget(cur_pts_list[b], eff_stride)
        p_all, q_all, masks_b, confs_b = batched_pointmap_match(
            src_pts_batch=ref_pts_stack,
            src_conf_batch=ref_conf_stack,
            T_dst_src_batch=T_all[b],
            prepared_dst=prepared_dst,
            tau_conf=cfg.tau_conf,
            dist_rel_thresh=cfg.match_dist_rel_thresh,
            n_iters=cfg.match_gn_iters,
        )
        cov_t = masks_b.any(dim=0).float().mean()
        masks_list.append(masks_b)
        confs_list.append(confs_b)
        stats_rows.append(torch.cat([p_all, q_all, cov_t.unsqueeze(0)]))

    # Single batched GPU -> CPU readback for ALL B poses + ALL B*K support metrics!
    poses_w_np = cur_poses_w_gpu64.cpu().numpy()
    stats_all = torch.stack(stats_rows, dim=0).cpu().tolist()

    poses_out: List[np.ndarray] = []
    results_out: List[SupportEvalResult] = []
    for b in range(B):
        poses_out.append(poses_w_np[b].astype(np.float64, copy=False))
        row = stats_all[b]
        per_p: Dict[int, float] = {}
        per_q: Dict[int, float] = {}
        per_mask: Dict[int, torch.Tensor] = {}
        per_conf: Dict[int, torch.Tensor] = {}
        best_pair = 0.0
        for idx, kid in enumerate(ref_kf_ids):
            pv = float(row[idx])
            qv = float(row[k_n + idx])
            per_p[kid] = pv
            per_q[kid] = qv
            per_mask[kid] = masks_list[b][idx]
            per_conf[kid] = confs_list[b][idx]
            ps = pv if pv < qv else qv
            if ps > best_pair:
                best_pair = ps
        joint_cov = float(row[2 * k_n])
        insufficient = (best_pair < cfg.tau_strong) and (
            joint_cov < cfg.tau_cov or best_pair < cfg.tau_pair
        )
        results_out.append(
            SupportEvalResult(
                joint_coverage=joint_cov,
                best_pairwise=best_pair,
                per_kf_p=per_p,
                per_kf_q=per_q,
                per_kf_conf_map=per_conf,
                per_kf_mask=per_mask,
                is_sufficient=not insufficient,
            )
        )
    return poses_out, results_out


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
    ref_already_strided: bool = False,
    precomputed_active: Optional[SupportEvalResult] = None,
) -> Tuple[List[int], float, float]:
    """
    Sec. 3.3 Historical Support View Selection.

    Builds bounded pool P_t <= A u R_t u S_t (max N_pool=32), qualifies candidates
    covering >= 3% valid pixels, then runs greedy submodular max-coverage on Eq. (5)
    until Eq. (6) F_t(B) >= tau_sel * F_t(P_t+). Aim for ceil(k/2)-1 qualified
    views, at most k-1. Extra cache capacity never expands the weak-overlap fallback.

    Returns:
        (selected_H_t, joint_cov_H_t, best_pair_H_t)
    """
    k = cfg.k
    min_views = max(1, math.ceil(k / 2) - 1)
    max_views = max(1, k - 1)
    # The previous 6/10-view windows fell back to 2/4 recent anchors. Enlarging
    # that fallback would pull unrelated views into the map during abrupt turns.
    legacy_k = 6 if cfg.backbone in ("vggt-omega", "vggt-1b", "pi3x") else 10
    fallback_views = min(min_views, legacy_k // 2 - 1)

    # 1. Construct bounded candidate pool P_t: A -> R_t (recent k) -> S_t (spatial within r_sp)
    allowed = local_candidates(all_kf_ids, kf_poses_world, cfg, view=cur_pose_world)
    pool: List[int] = []
    seen = set()

    def _add(kf_id: int) -> None:
        if kf_id in allowed and kf_id not in seen and len(pool) < cfg.n_pool:
            seen.add(kf_id)
            pool.append(kf_id)

    for kid in active_ids:
        _add(kid)

    recent_k = list(all_kf_ids[-k:])[::-1]
    for kid in recent_k:
        _add(kid)

    cur_center = cur_pose_world[:3, 3]
    unseen_ids = sorted(allowed - seen, reverse=True)
    if unseen_ids:
        centers = np.array([kf_poses_world[kid][:3, 3] for kid in unseen_ids], dtype=np.float64)
        dists = np.linalg.norm(centers - cur_center[None, :], axis=1)
        near_idx = np.where(dists <= cfg.r_sp)[0]
        if len(near_idx) > 0:
            order = near_idx[np.argsort(dists[near_idx])]
            for idx in order:
                _add(unseen_ids[int(idx)])
                if len(pool) >= cfg.n_pool:
                    break

    if not pool:
        return [], 0.0, 0.0

    # 2. Match candidates to current view (reusing already-evaluated active keyframes!)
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
        ref_already_strided=ref_already_strided,
        precomputed=precomputed_active,
    )

    qualified = [kid for kid in pool if eval_res.per_kf_q.get(kid, 0.0) >= cfg.min_cand_coverage]
    if not qualified:
        # Fallback: take recent committed keyframes
        fallback = [kid for kid in all_kf_ids[-max(12, k):] if kid in allowed][-fallback_views:]
        return fallback, 0.0, 0.0

    # Compute total pool support F_t(P_t+) in one vectorized GPU op
    qual_maps = torch.stack([eval_res.per_kf_conf_map[kid] for kid in qualified], dim=0)  # (Q, Hs, Ws)
    total_support = float(qual_maps.amax(dim=0).sum().item())

    # 3. Vectorized GPU submodular greedy selection (Eq. 5 & 6)
    selected: List[int] = []
    rem_indices = list(range(len(qualified)))
    cur_max = torch.zeros_like(qual_maps[0])
    cur_val = 0.0

    while rem_indices and len(selected) < max_views:
        # After normal coverage is met, additional context must really match
        # in both directions. A sliver of overlap during a turn is not enough.
        if k > legacy_k and (len(selected) >= legacy_k - 1 or (
                len(selected) >= fallback_views and cur_val >= cfg.tau_sel * total_support)):
            rem_indices = [idx for idx in rem_indices
                           if min(eval_res.per_kf_p.get(qualified[idx], 0.0),
                                  eval_res.per_kf_q.get(qualified[idx], 0.0)) >= cfg.tau_pair]
            if not rem_indices:
                break
        rem_stack = qual_maps[rem_indices]  # (R, Hs, Ws)
        cand_vals = torch.maximum(cur_max.unsqueeze(0), rem_stack).flatten(1).sum(dim=1)
        best_pos = int(torch.argmax(cand_vals).item())
        best_val = float(cand_vals[best_pos].item())
        q_idx = rem_indices.pop(best_pos)
        selected.append(qualified[q_idx])
        cur_max = torch.maximum(cur_max, qual_maps[q_idx])
        cur_val = best_val

        if len(selected) >= min_views and total_support > 1e-8:
            if cur_val >= cfg.tau_sel * total_support:
                break

    # Supplement only the original minimum when too few views pass the overlap gate.
    if len(selected) < fallback_views:
        sel_set = set(selected)
        for kid in reversed(all_kf_ids[-max(12, k):]):
            if kid in allowed and kid not in sel_set:
                selected.append(kid)
                sel_set.add(kid)
                if len(selected) >= fallback_views:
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
