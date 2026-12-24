# SPDX-License-Identifier: GPL-3.0-or-later
"""Global Sim(3) + inference-scale log(beta_w) pose graph optimizer (KV-SLAM Sec. 3.6 Eq. 8)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .geometry import sim3_exp, sim3_inv, sim3_log, sim3_scale_matrix


@dataclass
class Sim3FactorEdge:
    """Relative-pose factor connecting keyframe i to j from inference w (Eq. 8)."""
    i: int                # Keyframe index i
    j: int                # Keyframe index j
    inference_id: int     # Inference group index w (for shared scale variable log beta_w)
    Z_ij: np.ndarray      # 4x4 SE(3)/Sim(3) measured relative pose (T_GC_i)^{-1} T_GC_j
    gamma_wi: float       # Confidence-weighted median depth ratio at kf i
    gamma_wj: float       # Confidence-weighted median depth ratio at kf j
    weight: float = 1.0
    is_loop: bool = False


class Sim3PoseGraph:
    """
    Joint Levenberg-Marquardt optimizer over keyframe camera-to-world transforms
    S_i in Sim(3) and per-inference scale factors log(beta_w), with Huber robust kernel.

    Implements Eq. (8):
        r_{ij}^w = Log[ (Z_{ij}^w)^{-1} (S_i D(gamma_{wi} beta_w))^{-1} S_j D(gamma_{wj} beta_w) ]
    """

    def __init__(self, huber_delta: float = 0.05) -> None:
        self.huber_delta = huber_delta
        self.poses: Dict[int, np.ndarray] = {}
        self.log_betas: Dict[int, float] = {}
        self.edges: List[Sim3FactorEdge] = []
        self._edge_pairs: set[Tuple[int, int]] = set()
        self._next_inf_id: int = 0
        self.pending_updates: int = 0

    def allocate_inference_id(self) -> int:
        wid = self._next_inf_id
        self._next_inf_id += 1
        self.log_betas[wid] = 0.0
        return wid

    def add_keyframe(self, kf_id: int, pose_c2w: np.ndarray) -> None:
        self.poses[kf_id] = np.asarray(pose_c2w, dtype=np.float64).copy()

    def has_edge(self, i: int, j: int) -> bool:
        return (min(i, j), max(i, j)) in self._edge_pairs

    def add_edge(self, edge: Sim3FactorEdge) -> None:
        if edge.inference_id not in self.log_betas:
            self.log_betas[edge.inference_id] = 0.0
        self.edges.append(edge)
        self._edge_pairs.add((min(edge.i, edge.j), max(edge.i, edge.j)))
        self.pending_updates += 1

    def _edge_residual(
        self,
        edge: Sim3FactorEdge,
        S_i: np.ndarray,
        S_j: np.ndarray,
        log_beta: float,
    ) -> np.ndarray:
        beta = math.exp(float(np.clip(log_beta, -4.0, 4.0)))
        D_i = sim3_scale_matrix(edge.gamma_wi * beta)
        D_j = sim3_scale_matrix(edge.gamma_wj * beta)
        lhs = S_i @ D_i
        rhs = S_j @ D_j
        err_T = sim3_inv(edge.Z_ij) @ sim3_inv(lhs) @ rhs
        return sim3_log(err_T)

    def _huber_weight(self, r_norm: float) -> float:
        d = self.huber_delta
        if r_norm <= d:
            return 1.0
        return d / max(r_norm, 1e-12)

    def optimize(self, max_iters: int = 12, tol: float = 1e-5) -> float:
        """Run sparse Huber-weighted Levenberg-Marquardt optimization."""
        kf_ids = sorted(self.poses.keys())
        if len(kf_ids) <= 1 or not self.edges:
            self.pending_updates = 0
            return 0.0

        # Active inference IDs actually referenced by edges
        inf_ids = sorted({e.inference_id for e in self.edges})
        kf_to_idx = {kid: idx for idx, kid in enumerate(kf_ids)}
        inf_to_idx = {wid: idx for idx, wid in enumerate(inf_ids)}

        n_kf = len(kf_ids)
        n_inf = len(inf_ids)
        # Anchor first keyframe S_0 (prior) -> optimize kf 1..n_kf-1 (7 DoF each) + log_beta_w (1 DoF each)
        # Include kf 0 with strong prior so index arithmetic stays uniform and simple
        n_pose_vars = 7 * n_kf
        n_vars = n_pose_vars + n_inf

        lam = 1e-3
        eps_fd = 1e-5
        prev_cost = float("inf")

        for _it in range(max_iters):
            rows: List[int] = []
            cols: List[int] = []
            vals: List[float] = []
            b = np.zeros(n_vars, dtype=np.float64)
            total_cost = 0.0

            def _accumulate(var_blocks: List[Tuple[int, np.ndarray]], r: np.ndarray, w_eff: float) -> None:
                # var_blocks: list of (start_col, J_block of shape (m, d))
                for c1, J1 in var_blocks:
                    # RHS: -J1^T (w_eff * r)
                    b[c1 : c1 + J1.shape[1]] -= w_eff * (J1.T @ r)
                    for c2, J2 in var_blocks:
                        H12 = w_eff * (J1.T @ J2)
                        m1, m2 = H12.shape
                        for a in range(m1):
                            for bb in range(m2):
                                v = float(H12[a, bb])
                                if abs(v) > 1e-15:
                                    rows.append(c1 + a)
                                    cols.append(c2 + bb)
                                    vals.append(v)

            # 1. Strong prior on first keyframe S_0 to fix gauge freedom
            J_prior = np.eye(7, dtype=np.float64)
            _accumulate([(0, J_prior)], np.zeros(7, dtype=np.float64), 1e6)

            # 2. Regularization priors on log(beta_w) -> 0
            for wid in inf_ids:
                col_w = n_pose_vars + inf_to_idx[wid]
                lb = self.log_betas[wid]
                _accumulate([(col_w, np.array([[1.0]], dtype=np.float64))], np.array([lb], dtype=np.float64), 0.1)
                total_cost += 0.05 * (lb * lb)

            # 3. Relative-pose Sim(3) factors (Eq. 8)
            for edge in self.edges:
                if edge.i not in kf_to_idx or edge.j not in kf_to_idx:
                    continue
                ci = 7 * kf_to_idx[edge.i]
                cj = 7 * kf_to_idx[edge.j]
                cw = n_pose_vars + inf_to_idx[edge.inference_id]

                S_i = self.poses[edge.i]
                S_j = self.poses[edge.j]
                lb = self.log_betas[edge.inference_id]

                r0 = self._edge_residual(edge, S_i, S_j, lb)
                r_norm = float(np.linalg.norm(r0))
                w_huber = self._huber_weight(r_norm)
                w_eff = edge.weight * w_huber
                total_cost += 0.5 * w_eff * (r_norm * r_norm)

                # Right-perturbation numerical Jacobians on Sim(3) manifold: S <- S * exp(dxi)
                Ji = np.zeros((7, 7), dtype=np.float64)
                Jj = np.zeros((7, 7), dtype=np.float64)
                for d in range(7):
                    delta = np.zeros(7, dtype=np.float64)
                    delta[d] = eps_fd
                    dT = sim3_exp(delta)
                    Ji[:, d] = (self._edge_residual(edge, S_i @ dT, S_j, lb) - r0) / eps_fd
                    Jj[:, d] = (self._edge_residual(edge, S_i, S_j @ dT, lb) - r0) / eps_fd

                Jw = ((self._edge_residual(edge, S_i, S_j, lb + eps_fd) - r0) / eps_fd).reshape(7, 1)
                _accumulate([(ci, Ji), (cj, Jj), (cw, Jw)], r0, w_eff)

            H = sparse.coo_matrix((vals, (rows, cols)), shape=(n_vars, n_vars)).tocsc()
            diag = H.diagonal().copy()
            diag = np.maximum(diag, 1e-6)
            H_damped = H + sparse.diags(lam * diag, format="csc")

            try:
                dx = spsolve(H_damped, b)
            except Exception:
                lam *= 10.0
                continue

            if not np.all(np.isfinite(dx)):
                lam *= 10.0
                continue

            step_norm = float(np.linalg.norm(dx))

            # Trial update
            new_poses = {}
            for idx, kid in enumerate(kf_ids):
                if idx == 0:
                    new_poses[kid] = self.poses[kid]
                else:
                    dxi = dx[7 * idx : 7 * (idx + 1)]
                    new_poses[kid] = self.poses[kid] @ sim3_exp(dxi)
            new_betas = {}
            for idx, wid in enumerate(inf_ids):
                new_betas[wid] = float(np.clip(self.log_betas[wid] + dx[n_pose_vars + idx], -4.0, 4.0))

            # Evaluate trial cost
            trial_cost = 0.0
            for wid in inf_ids:
                lb = new_betas[wid]
                trial_cost += 0.05 * (lb * lb)
            for edge in self.edges:
                if edge.i not in new_poses or edge.j not in new_poses:
                    continue
                r = self._edge_residual(edge, new_poses[edge.i], new_poses[edge.j], new_betas[edge.inference_id])
                rn = float(np.linalg.norm(r))
                trial_cost += 0.5 * edge.weight * self._huber_weight(rn) * (rn * rn)

            if trial_cost < total_cost:
                self.poses = new_poses
                self.log_betas = new_betas
                lam = max(lam * 0.3, 1e-7)
                rel_improv = (total_cost - trial_cost) / max(total_cost, 1e-12)
                prev_cost = trial_cost
                if step_norm < tol or rel_improv < 1e-5:
                    break
            else:
                lam = min(lam * 5.0, 1e6)
                prev_cost = total_cost

        self.pending_updates = 0
        return prev_cost
