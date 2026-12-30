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
        self._desc_ids: List[int] = []
        self._desc_mat: Optional[torch.Tensor] = None
        self._desc_sum: Optional[torch.Tensor] = None
        self._desc_count: int = 0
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
        d = F.normalize(descriptor.float().cpu(), dim=-1)
        self._descriptors[kf_id] = d
        self._desc_ids.append(kf_id)
        self._desc_mat = d.unsqueeze(0) if self._desc_mat is None else torch.cat([self._desc_mat, d.unsqueeze(0)], dim=0)
        self._desc_sum = d.clone() if self._desc_sum is None else (self._desc_sum + d)
        self._desc_count += 1

    def unregister_keyframe(self, kf_id: int) -> None:
        """Remove a rolled-back poisoned keyframe from the descriptor index cleanly."""
        if kf_id not in self._descriptors:
            return
        self._descriptors.pop(kf_id, None)
        self._desc_ids = [kid for kid in self._desc_ids if kid != kf_id]
        self._accepted_loop_j = [j for j in self._accepted_loop_j if j != kf_id]
        if self._desc_ids:
            self._desc_mat = torch.stack([self._descriptors[k] for k in self._desc_ids], dim=0)
            self._desc_sum = self._desc_mat.sum(dim=0)
            self._desc_count = len(self._desc_ids)
        else:
            self._desc_mat = None
            self._desc_sum = None
            self._desc_count = 0

    def retrieve_reloc_candidates(
        self,
        query_desc: torch.Tensor,
        top_k: int = 4,
        allowed_ids=None,
    ) -> List[int]:
        """Retrieve top-K visually closest historical healthy keyframes for LOST relocalization."""
        if self._desc_mat is None or not self._desc_ids:
            return []
        q_raw = F.normalize(query_desc.detach().float().cpu(), dim=-1)
        if allowed_ids is None:
            ref_ids, ref_mat = self._desc_ids, self._desc_mat
        else:
            # Probe the local keys directly. Rolled-back keyframes need not be contiguous.
            ref_ids = sorted(k for k in allowed_ids if k in self._descriptors)
            if not ref_ids:
                return []
            ref_mat = torch.stack([self._descriptors[k] for k in ref_ids])
        if self._desc_sum is not None and self._desc_count >= 8:
            mean_d = self._desc_sum / float(self._desc_count)
            q_cmp = F.normalize(q_raw - mean_d, dim=-1)
            ref_mat = F.normalize(ref_mat - mean_d.unsqueeze(0), dim=-1)
        else:
            q_cmp = q_raw
        dists = torch.linalg.norm(ref_mat - q_cmp.unsqueeze(0), dim=-1).numpy()
        order = np.argsort(dists)
        out: List[int] = []
        for idx in order:
            kid = ref_ids[int(idx)]
            if all(abs(kid - prev) >= 2 for prev in out):
                out.append(kid)
                if len(out) >= top_k:
                    break
        return out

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
        spatial_check=None,
    ) -> Optional[VerifiedLoop]:
        if not self.cfg.enable_loop_closure:
            return None

        # Heavy 1B+ models: check loop closure every 2nd keyframe (adjacent KFs overlap >75%)
        # so repetitive indoor corridors/staircases don't cut FPS in half with redundant infer_pair calls.
        is_heavy_1b = self.cfg.backbone in ("vggt-omega", "vggt-1b", "pi3x")
        if is_heavy_1b and (cur_kf_id % 2 == 1):
            return None

        use_salad = self._salad_model is not None
        min_gap = self.cfg.k if use_salad else max(self.cfg.k * 2, 32)

        # Suppress loop attempts within min_gap keyframes of a recently accepted loop
        for prev_j in self._accepted_loop_j:
            if abs(cur_kf_id - prev_j) < min_gap:
                return None

        if self._desc_count < min_gap + 4:
            return None

        # For DINOv2-GeM, subtract running sequence mean before L2-normalizing to remove
        # anisotropic lighting/road texture bias (otherwise unrelated frames sit at L2 ~ 0.55 < 1.0!)
        q_raw = F.normalize(cur_desc.float().cpu(), dim=-1)
        if not use_salad and self._desc_sum is not None and self._desc_count >= 8:
            mean_d = self._desc_sum / float(self._desc_count)
            q_cmp = F.normalize(q_raw - mean_d, dim=-1)
            ret_thresh = min(self.cfg.tau_ret, 0.72)
            loop_overlap_thresh = max(self.cfg.tau_loop, 0.28)
        else:
            mean_d = None
            q_cmp = q_raw
            ret_thresh = self.cfg.tau_ret
            loop_overlap_thresh = self.cfg.tau_loop

        # Vectorized O(1) matrix L2 distance scan across all historical keyframes
        if self._desc_mat is None or len(self._desc_ids) == 0:
            return None
        ref_mat = self._desc_mat
        if mean_d is not None:
            ref_mat = F.normalize(ref_mat - mean_d.unsqueeze(0), dim=-1)
        dists_all = torch.linalg.norm(ref_mat - q_cmp.unsqueeze(0), dim=-1).numpy()

        candidates: List[Tuple[float, int]] = []
        cutoff = cur_kf_id - min_gap
        for idx, kid in enumerate(self._desc_ids):
            if kid >= cutoff:
                break
            d_val = float(dists_all[idx])
            if (d_val < ret_thresh and (spatial_check is None or spatial_check(kid))
                    and not has_edge_fn(kid, cur_kf_id)):
                candidates.append((d_val, kid))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0])
        # Temporal NMS within k keyframes so we never waste infer_pair on adjacent duplicate KFs
        nms_radius = max(self.cfg.k, 6)
        max_cands = 1 if is_heavy_1b else self.cfg.loop_top_k
        top_cands: List[Tuple[float, int]] = []
        for d_val, kid in candidates:
            if all(abs(kid - sel_id) >= nms_radius for _, sel_id in top_cands):
                top_cands.append((d_val, kid))
                if len(top_cands) >= max_cands:
                    break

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
            del pair_res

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

            fwd_ok = (p_ij >= loop_overlap_thresh) and (q_ij >= loop_overlap_thresh)
            bwd_ok = (p_ji >= loop_overlap_thresh) and (q_ji >= loop_overlap_thresh)
            if fwd_ok and bwd_ok:
                gamma_wi, inlier_i = self._depth_scale_and_consistency(
                    kf_pointmaps[cand_id], kf_confs[cand_id], pts_i_new.cpu(), conf_i_new.cpu()
                )
                gamma_wj, inlier_j = self._depth_scale_and_consistency(
                    cur_pts.cpu(), cur_conf.cpu(), pts_j_new.cpu(), conf_j_new.cpu()
                )
                # Reject hallucinated 2-view loops whose predicted depths disagree with already-mapped geometry
                if not (0.50 <= gamma_wi <= 2.0 and 0.50 <= gamma_wj <= 2.0):
                    continue
                if inlier_i < 0.55 or inlier_j < 0.55:
                    continue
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
    def _depth_scale_and_consistency(
        stored_pts: torch.Tensor,
        stored_conf: torch.Tensor,
        new_pts: torch.Tensor,
        new_conf: torch.Tensor,
    ) -> Tuple[float, float]:
        z_old = stored_pts[::4, ::4, 2].numpy()
        z_new = new_pts[::4, ::4, 2].numpy()
        w_old = stored_conf[::4, ::4].numpy()
        w_new = new_conf[::4, ::4].numpy()
        valid = np.isfinite(z_old) & np.isfinite(z_new) & (z_old > 1e-3) & (z_new > 1e-3) & (w_old > 0) & (w_new > 0)
        if not np.any(valid):
            return 1.0, 0.0
        ratios = z_old[valid] / z_new[valid]
        weights = np.sqrt(w_old[valid] * w_new[valid])
        s = float(np.clip(weighted_median(ratios, weights), 0.1, 10.0))
        rel_err = np.abs(z_new[valid] * s - z_old[valid]) / np.maximum(z_old[valid], 1e-4)
        inlier_frac = float((rel_err < 0.25).mean())
        return s, inlier_frac
