# SPDX-License-Identifier: GPL-3.0-or-later
"""Visual place recognition & bidirectional geometric loop verification (KV-SLAM Sec. 3.6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .backbones.base import GeometryBackbone
from .config import KVSlamConfig
from .geometry import iterative_pointmap_match, sim3_inv, weighted_median


@dataclass
class VerifiedLoop:
    i: int              # Historical keyframe ID
    j: int              # Current keyframe ID
    Z_ij: np.ndarray    # 4x4 relative pose (T_GC_i)^{-1} T_GC_j from 2-view inference
    gamma_wi: float     # Depth scale ratio at keyframe i
    gamma_wj: float     # Depth scale ratio at keyframe j
    score_fwd: float
    score_bwd: float


class LoopClosureDetector:
    """
    Retrieves up to top-3 historical keyframes with descriptor L2 distance < tau_ret,
    applies topological/temporal exclusion & NMS within k keyframes, and performs
    bidirectional two-view geometric verification (Sec. 3.6 & 9.2).

    Supports zero-overhead DINOv2-GeM descriptors (reused from backbone) and
    optional GPL-3.0 SALAD (serizba/salad) VPR model.
    """

    def __init__(self, cfg: KVSlamConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self._descriptors: Dict[int, torch.Tensor] = {}
        self._accepted_loop_j: List[int] = []
        self._salad_model: Optional[torch.nn.Module] = None
        self._salad_tried = False

    def _maybe_load_salad(self) -> Optional[torch.nn.Module]:
        if self.cfg.vpr_backend != "salad":
            return None
        if self._salad_tried:
            return self._salad_model
        self._salad_tried = True
        try:
            model = torch.hub.load("serizba/salad", "dinov2_salad", trust_repo=True)
            model.to(self.device).eval()
            self._salad_model = model
        except Exception:
            self._salad_model = None
        return self._salad_model

    @torch.no_grad()
    def compute_descriptor(self, image_rgb_01: torch.Tensor, backbone_desc: torch.Tensor) -> torch.Tensor:
        salad = self._maybe_load_salad()
        if salad is not None:
            img = image_rgb_01.to(self.device).float()
            if img.ndim == 3:
                img = img.unsqueeze(0)
            img = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
            desc = salad((img - mean) / std)[0].float()
            return F.normalize(desc, dim=-1).cpu()
        return F.normalize(backbone_desc.float(), dim=-1).cpu()

    def register_keyframe(self, kf_id: int, descriptor: torch.Tensor) -> None:
        self._descriptors[kf_id] = F.normalize(descriptor.float().cpu(), dim=-1)

    def detect_and_verify(
        self,
        cur_kf_id: int,
        cur_img: torch.Tensor,
        cur_pts: torch.Tensor,
        cur_conf: torch.Tensor,
        cur_desc: torch.Tensor,
        kf_images: Dict[int, torch.Tensor],
        kf_pointmaps: Dict[int, torch.Tensor],
        kf_confs: Dict[int, torch.Tensor],
        has_edge_fn,
        backbone: GeometryBackbone,
    ) -> Optional[VerifiedLoop]:
        if not self.cfg.enable_loop_closure:
            return None

        # Suppress loop attempts within k keyframes of a recently accepted loop
        for prev_j in self._accepted_loop_j:
            if abs(cur_kf_id - prev_j) < self.cfg.k:
                return None

        q = F.normalize(cur_desc.float().cpu(), dim=-1)
        candidates: List[Tuple[float, int]] = []
        for kid, d_ref in self._descriptors.items():
            if kid >= cur_kf_id - self.cfg.k:
                continue
            if has_edge_fn(kid, cur_kf_id):
                continue
            l2_dist = float(torch.linalg.norm(q - d_ref).item())
            if l2_dist < self.cfg.tau_ret:
                candidates.append((l2_dist, kid))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0])
        top_cands = candidates[: self.cfg.loop_top_k]

        for _dist, cand_id in top_cands:
            img_i = kf_images[cand_id].unsqueeze(0)
            img_j = cur_img.unsqueeze(0)
            pair_res = backbone.infer_pair(img_i, img_j)

            T_i = pair_res.poses_c2w[0].cpu().numpy().astype(np.float64)
            T_j = pair_res.poses_c2w[1].cpu().numpy().astype(np.float64)
            Z_ij = sim3_inv(T_i) @ T_j
            Z_ji = sim3_inv(Z_ij)

            pts_i_new = pair_res.pointmaps[0]
            conf_i_new = pair_res.confidences[0]
            pts_j_new = pair_res.pointmaps[1]
            conf_j_new = pair_res.confidences[1]

            T_ji_t = torch.from_numpy(Z_ji).to(device=self.device, dtype=torch.float32)
            T_ij_t = torch.from_numpy(Z_ij).to(device=self.device, dtype=torch.float32)

            p_ij, q_ij, _, _ = iterative_pointmap_match(
                pts_i_new, conf_i_new, pts_j_new, conf_j_new, T_ji_t,
                tau_conf=self.cfg.tau_conf,
                dist_rel_thresh=self.cfg.match_dist_rel_thresh,
                n_iters=self.cfg.match_gn_iters,
            )
            p_ji, q_ji, _, _ = iterative_pointmap_match(
                pts_j_new, conf_j_new, pts_i_new, conf_i_new, T_ij_t,
                tau_conf=self.cfg.tau_conf,
                dist_rel_thresh=self.cfg.match_dist_rel_thresh,
                n_iters=self.cfg.match_gn_iters,
            )

            fwd_ok = (p_ij >= self.cfg.tau_loop) and (q_ij >= self.cfg.tau_loop)
            bwd_ok = (p_ji >= self.cfg.tau_loop) and (q_ji >= self.cfg.tau_loop)
            if fwd_ok and bwd_ok:
                gamma_wi = self._depth_scale_ratio(
                    kf_pointmaps[cand_id], kf_confs[cand_id], pts_i_new.cpu(), conf_i_new.cpu()
                )
                gamma_wj = self._depth_scale_ratio(
                    cur_pts.cpu(), cur_conf.cpu(), pts_j_new.cpu(), conf_j_new.cpu()
                )
                self._accepted_loop_j.append(cur_kf_id)
                return VerifiedLoop(
                    i=cand_id,
                    j=cur_kf_id,
                    Z_ij=Z_ij,
                    gamma_wi=gamma_wi,
                    gamma_wj=gamma_wj,
                    score_fwd=min(p_ij, q_ij),
                    score_bwd=min(p_ji, q_ji),
                )

        return None

    @staticmethod
    def _depth_scale_ratio(
        stored_pts: torch.Tensor,
        stored_conf: torch.Tensor,
        new_pts: torch.Tensor,
        new_conf: torch.Tensor,
    ) -> float:
        z_old = stored_pts[..., 2].numpy()
        z_new = new_pts[..., 2].numpy()
        w_old = stored_conf.numpy()
        w_new = new_conf.numpy()
        valid = np.isfinite(z_old) & np.isfinite(z_new) & (z_old > 1e-3) & (z_new > 1e-3) & (w_old > 0) & (w_new > 0)
        if not np.any(valid):
            return 1.0
        ratios = z_old[valid] / z_new[valid]
        weights = np.sqrt(w_old[valid] * w_new[valid])
        return float(np.clip(weighted_median(ratios, weights), 0.1, 10.0))
