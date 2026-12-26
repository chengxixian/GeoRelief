# SPDX-License-Identifier: GPL-3.0-or-later
"""Global Sim(3) + inference-scale log(beta_w) pose graph optimizer (KV-SLAM Sec. 3.6 Eq. 8)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .geometry import sim3_exp, sim3_inv, skew, so3_log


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


def _sim3_inv_fast(T: np.ndarray) -> np.ndarray:
    """Fast Sim(3) inverse without SVD (for valid s*R blocks: A^{-1} = A^T / s^2)."""
    A = T[:3, :3]
    s2 = float(np.sum(A * A)) / 3.0
    if s2 < 1e-18:
        return sim3_inv(T)
    A_inv = A.T / s2
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = A_inv
    out[:3, 3] = -(A_inv @ T[:3, 3])
    return out


def _sim3_log_fast(T: np.ndarray) -> np.ndarray:
    """Fast Sim(3) log map avoiding 3x3 SVD on already-orthonormal s*R blocks."""
    A = T[:3, :3]
    s2 = float(np.sum(A * A)) / 3.0
    s = math.sqrt(max(s2, 1e-18))
    R = A / s
    t = T[:3, 3]
    sigma = math.log(max(s, 1e-12))

    tr = max(-1.0, min(1.0, (float(R[0, 0] + R[1, 1] + R[2, 2]) - 1.0) * 0.5))
    theta = math.acos(tr)
    wx = float(R[2, 1] - R[1, 2])
    wy = float(R[0, 2] - R[2, 0])
    wz = float(R[1, 0] - R[0, 1])
    if theta < 1e-7:
        w0, w1, w2 = 0.5 * wx, 0.5 * wy, 0.5 * wz
    else:
        fac = theta / (2.0 * math.sin(theta))
        w0, w1, w2 = fac * wx, fac * wy, fac * wz

    W = np.array([[0.0, -w2, w1], [w2, 0.0, -w0], [-w1, w0, 0.0]], dtype=np.float64)
    WW = W @ W
    I = np.eye(3, dtype=np.float64)

    if abs(sigma) < 1e-6:
        if theta < 1e-6:
            V = I + 0.5 * W + (1.0 / 6.0) * WW
        else:
            V = I + ((1.0 - math.cos(theta)) / (theta * theta)) * W + ((theta - math.sin(theta)) / (theta ** 3)) * WW
    else:
        if theta < 1e-6:
            A_c = (s - 1.0) / sigma
            B_c = (s * (sigma - 1.0) + 1.0) / (sigma * sigma)
            C_c = (s * (sigma * sigma - 2.0 * sigma + 2.0) - 2.0) / (sigma ** 3)
            V = A_c * I + B_c * W + C_c * WW
        else:
            denom = sigma * sigma + theta * theta
            a_c = (s - 1.0) / sigma
            b_c = (s * (sigma * math.sin(theta) - theta * math.cos(theta)) + theta) / (theta * denom)
            c_c = (a_c - (s * (sigma * math.cos(theta) + theta * math.sin(theta)) - sigma) / denom) / (theta * theta)
            V = a_c * I + b_c * W + c_c * WW

    v = np.linalg.solve(V, t)
    return np.array([v[0], v[1], v[2], w0, w1, w2, sigma], dtype=np.float64)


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
        self.gravity_priors: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}
        self.orientation_priors: Dict[int, Tuple[np.ndarray, float]] = {}
        self.altitude_priors: Dict[int, Tuple[float, np.ndarray, float]] = {}
        self.position_priors: Dict[int, Tuple[np.ndarray, float]] = {}
        self._next_inf_id: int = 0
        self.pending_updates: int = 0

    def add_altitude_prior(
        self,
        kf_id: int,
        target_rel_z_world: float,
        g_world: np.ndarray,
        weight: float = 0.55,
    ) -> None:
        """Barometer vertical-elevation prior pinning dot(t_k - t_0, g_world) to curb long-walk scale/height drift."""
        g = np.asarray(g_world, dtype=np.float64)
        gn = float(np.linalg.norm(g))
        if math.isfinite(target_rel_z_world) and gn > 1e-6:
            self.altitude_priors[kf_id] = (float(target_rel_z_world), g / gn, float(weight))
            self.pending_updates += 1

    def add_position_prior(
        self,
        kf_id: int,
        target_pos_world: np.ndarray,
        weight: float = 0.35,
    ) -> None:
        """Soft Huber-weighted 3D GNSS position prior curbing long-trajectory monocular scale & position drift."""
        p = np.asarray(target_pos_world, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(p)):
            self.position_priors[kf_id] = (p.copy(), float(weight))
            self.pending_updates += 1

    def add_orientation_prior(
        self,
        kf_id: int,
        R_target_world: np.ndarray,
        weight: float = 0.30,
    ) -> None:
        """Soft 3-DoF SO(3) attitude prior (from IMU azimuth/pitch/roll) guarding against glass/mirror flips."""
        R = np.asarray(R_target_world, dtype=np.float64)
        if R.shape == (3, 3) and np.all(np.isfinite(R)):
            self.orientation_priors[kf_id] = (R.copy(), float(weight))
            self.pending_updates += 1

    def add_gravity_prior(
        self,
        kf_id: int,
        u_cam: np.ndarray,
        g_world: np.ndarray,
        weight: float = 0.65,
    ) -> None:
        """Constrain keyframe tilt (pitch/roll) so R_k @ u_cam aligns with g_world (leaves yaw/scale/xyz free)."""
        u = np.asarray(u_cam, dtype=np.float64)
        g = np.asarray(g_world, dtype=np.float64)
        un, gn = float(np.linalg.norm(u)), float(np.linalg.norm(g))
        if un > 1e-6 and gn > 1e-6:
            self.gravity_priors[kf_id] = (u / un, g / gn, float(weight))
            self.pending_updates += 1

    def allocate_inference_id(self) -> int:
        wid = self._next_inf_id
        self._next_inf_id += 1
        self.log_betas[wid] = 0.0
        return wid

    def add_keyframe(self, kf_id: int, pose_c2w: np.ndarray) -> None:
        self.poses[kf_id] = np.asarray(pose_c2w, dtype=np.float64).copy()

    def remove_keyframe(self, kf_id: int) -> None:
        """Cleanly purge a rolled-back poisoned keyframe and all incident edges/priors."""
        self.poses.pop(kf_id, None)
        self.gravity_priors.pop(kf_id, None)
        self.orientation_priors.pop(kf_id, None)
        self.altitude_priors.pop(kf_id, None)
        self.position_priors.pop(kf_id, None)
        self.edges = [e for e in self.edges if e.i != kf_id and e.j != kf_id]
        self._edge_pairs = {(min(e.i, e.j), max(e.i, e.j)) for e in self.edges}

    def has_edge(self, i: int, j: int) -> bool:
        return (min(i, j), max(i, j)) in self._edge_pairs

    def add_edge(self, edge: Sim3FactorEdge) -> None:
        if edge.inference_id not in self.log_betas:
            self.log_betas[edge.inference_id] = 0.0
        self.edges.append(edge)
        self._edge_pairs.add((min(edge.i, edge.j), max(edge.i, edge.j)))
        self.pending_updates += 1

    @staticmethod
    def _edge_residual_fast(
        Z_inv: np.ndarray,
        gamma_wi: float,
        gamma_wj: float,
        S_i_inv: np.ndarray,
        S_j: np.ndarray,
        log_beta: float,
    ) -> np.ndarray:
        beta = math.exp(max(-4.0, min(4.0, log_beta)))
        inv_si = 1.0 / max(gamma_wi * beta, 1e-12)
        sj = gamma_wj * beta
        # (S_i D_i)^{-1} (S_j D_j) = D_i^{-1} (S_i^{-1} S_j) D_j
        M = S_i_inv @ S_j
        M[:3, :3] *= (inv_si * sj)
        M[:3, 3] *= inv_si
        return _sim3_log_fast(Z_inv @ M)

    def edge_residual_norm(self, edge: Sim3FactorEdge) -> float:
        if edge.i not in self.poses or edge.j not in self.poses:
            return 0.0
        lb = self.log_betas.get(edge.inference_id, 0.0)
        r = self._edge_residual_fast(
            _sim3_inv_fast(edge.Z_ij),
            edge.gamma_wi,
            edge.gamma_wj,
            _sim3_inv_fast(self.poses[edge.i]),
            self.poses[edge.j],
            lb,
        )
        return float(np.linalg.norm(r))

    @staticmethod
    def _huber(norm: float, weight: float, delta: float) -> Tuple[float, float]:
        """Return IRLS weight for the normal equations and Huber loss for step acceptance."""
        if norm <= delta:
            return weight, 0.5 * weight * norm**2
        return weight * delta / norm, weight * delta * (norm - 0.5 * delta)

    def _prior_terms(
        self,
        kf_ids: List[int],
        poses: Dict[int, np.ndarray],
        origin: np.ndarray,
    ) -> Iterator[Tuple[int, np.ndarray, np.ndarray, float, float]]:
        """Share residuals, right-perturbation Jacobians, weights and thresholds across both LM evaluations."""
        for idx, kid in enumerate(kf_ids[1:], start=1):
            A = poses[kid][:3, :3]
            t = poses[kid][:3, 3]
            if kid in self.gravity_priors or kid in self.orientation_priors:
                R = A / math.sqrt(max(float(np.sum(A * A)) / 3.0, 1e-18))
                if kid in self.gravity_priors:
                    u_cam, up, weight = self.gravity_priors[kid]
                    # Tilt only, with free yaw around the vertical axis.
                    yield 7 * idx + 3, R @ u_cam - up, -R @ skew(u_cam), weight, 0.12
                if kid in self.orientation_priors:
                    target, weight = self.orientation_priors[kid]
                    delta = 0.45 if weight >= 1.0 else 0.20
                    yield 7 * idx + 3, so3_log(target.T @ R), np.eye(3), weight, delta

            # Right perturbation gives dt/dv = A for both position factors.
            if kid in self.altitude_priors:
                height, up, weight = self.altitude_priors[kid]
                residual = np.array([(t - origin) @ up - height])
                yield 7 * idx, residual, (up @ A)[None, :], weight, 0.35
            if kid in self.position_priors:
                target, weight = self.position_priors[kid]
                yield 7 * idx, t - target, A, weight, 0.60

    def optimize_window(self, window_kf_ids: List[int], max_iters: int = 6, tol: float = 1e-4) -> float:
        """O(1) constant-time sliding-window local PGO over the recent keyframes (pins window anchor)."""
        win_set = set(window_kf_ids)
        if len(win_set) <= 2:
            self.pending_updates = 0
            return 0.0
        sub_edges = [e for e in self.edges if e.i in win_set and e.j in win_set]
        if not sub_edges:
            self.pending_updates = 0
            return 0.0
        return self._run_lm(sorted(win_set), sub_edges, max_iters=max_iters, tol=tol)

    def optimize(self, max_iters: int = 12, tol: float = 1e-5) -> float:
        """Run fast Huber-weighted Levenberg-Marquardt optimization over the full graph."""
        kf_ids = sorted(self.poses.keys())
        return self._run_lm(kf_ids, self.edges, max_iters=max_iters, tol=tol)

    def _run_lm(
        self,
        kf_ids: List[int],
        edges: List[Sim3FactorEdge],
        max_iters: int = 12,
        tol: float = 1e-5,
    ) -> float:
        if len(kf_ids) <= 1 or not edges:
            self.pending_updates = 0
            return 0.0

        inf_ids = sorted({e.inference_id for e in edges})
        kf_to_idx = {kid: idx for idx, kid in enumerate(kf_ids)}
        inf_to_idx = {wid: idx for idx, wid in enumerate(inf_ids)}

        n_kf = len(kf_ids)
        n_inf = len(inf_ids)
        n_pose_vars = 7 * n_kf
        n_vars = n_pose_vars + n_inf

        # Precompute constant Z_ij^{-1} and the 7 constant right-perturbation basis transforms once
        eps_fd = 1e-5
        inv_eps = 1.0 / eps_fd
        dT_pos = []
        dT_inv = []
        for d in range(7):
            delta = np.zeros(7, dtype=np.float64)
            delta[d] = eps_fd
            dt = sim3_exp(delta)
            dT_pos.append(dt)
            dT_inv.append(_sim3_inv_fast(dt))

        active_edges = []
        for e in edges:
            if e.i in kf_to_idx and e.j in kf_to_idx:
                active_edges.append((
                    e.i, e.j, e.inference_id,
                    7 * kf_to_idx[e.i], 7 * kf_to_idx[e.j], n_pose_vars + inf_to_idx[e.inference_id],
                    _sim3_inv_fast(e.Z_ij), e.gamma_wi, e.gamma_wj, e.weight,
                ))

        use_dense = n_vars <= 1500
        # Barometer heights are relative to the first map keyframe, even after
        # the pinned optimization window has moved away from that keyframe.
        origin = self.poses[min(self.poses)][:3, 3]
        lam = 1e-3
        prev_cost = float("inf")

        for _it in range(max_iters):
            pose_invs = {kid: _sim3_inv_fast(self.poses[kid]) for kid in kf_ids}
            b = np.zeros(n_vars, dtype=np.float64)
            total_cost = 0.0

            if use_dense:
                H_dense = np.zeros((n_vars, n_vars), dtype=np.float64)
                H_dense[:7, :7] += 1e6 * np.eye(7, dtype=np.float64)
                for wid in inf_ids:
                    col_w = n_pose_vars + inf_to_idx[wid]
                    lb = self.log_betas[wid]
                    H_dense[col_w, col_w] += 0.5
                    b[col_w] -= 0.5 * lb
                    total_cost += 0.25 * (lb * lb)
            else:
                rows_l: List[np.ndarray] = []
                cols_l: List[np.ndarray] = []
                vals_l: List[np.ndarray] = []
                idx7 = np.arange(7)
                rows_l.append(idx7); cols_l.append(idx7); vals_l.append(np.full(7, 1e6))
                for wid in inf_ids:
                    col_w = n_pose_vars + inf_to_idx[wid]
                    lb = self.log_betas[wid]
                    rows_l.append(np.array([col_w])); cols_l.append(np.array([col_w])); vals_l.append(np.array([0.5]))
                    b[col_w] -= 0.5 * lb
                    total_cost += 0.25 * (lb * lb)

            for ei, ej, wid, ci, cj, cw, Z_inv, g_wi, g_wj, w_edge in active_edges:
                S_i_inv = pose_invs[ei]
                S_j = self.poses[ej]
                lb = self.log_betas[wid]

                r0 = self._edge_residual_fast(Z_inv, g_wi, g_wj, S_i_inv, S_j, lb)
                r_norm = float(np.linalg.norm(r0))
                w_eff, cost = self._huber(r_norm, w_edge, self.huber_delta)
                total_cost += cost

                Ji = np.empty((7, 7), dtype=np.float64)
                Jj = np.empty((7, 7), dtype=np.float64)
                for d in range(7):
                    # (S_i * dT)^{-1} = dT^{-1} * S_i^{-1}
                    Ji[:, d] = (self._edge_residual_fast(Z_inv, g_wi, g_wj, dT_inv[d] @ S_i_inv, S_j, lb) - r0) * inv_eps
                    Jj[:, d] = (self._edge_residual_fast(Z_inv, g_wi, g_wj, S_i_inv, S_j @ dT_pos[d], lb) - r0) * inv_eps
                Jw = (self._edge_residual_fast(Z_inv, g_wi, g_wj, S_i_inv, S_j, lb + eps_fd) - r0) * inv_eps

                wr = w_eff * r0
                b[ci : ci + 7] -= Ji.T @ wr
                b[cj : cj + 7] -= Jj.T @ wr
                b[cw] -= float(Jw @ wr)

                wJiT = w_eff * Ji.T
                wJjT = w_eff * Jj.T
                Hii = wJiT @ Ji
                Hjj = wJjT @ Jj
                Hij = wJiT @ Jj
                Hiw = wJiT @ Jw
                Hjw = wJjT @ Jw
                Hww = w_eff * float(Jw @ Jw)

                if use_dense:
                    H_dense[ci : ci + 7, ci : ci + 7] += Hii
                    H_dense[cj : cj + 7, cj : cj + 7] += Hjj
                    H_dense[ci : ci + 7, cj : cj + 7] += Hij
                    H_dense[cj : cj + 7, ci : ci + 7] += Hij.T
                    H_dense[ci : ci + 7, cw] += Hiw
                    H_dense[cw, ci : ci + 7] += Hiw
                    H_dense[cj : cj + 7, cw] += Hjw
                    H_dense[cw, cj : cj + 7] += Hjw
                    H_dense[cw, cw] += Hww
                else:
                    ri, ci_g = np.meshgrid(np.arange(ci, ci + 7), np.arange(ci, ci + 7), indexing="ij")
                    rj, cj_g = np.meshgrid(np.arange(cj, cj + 7), np.arange(cj, cj + 7), indexing="ij")
                    rij_r, rij_c = np.meshgrid(np.arange(ci, ci + 7), np.arange(cj, cj + 7), indexing="ij")
                    rows_l.extend([ri.ravel(), rj.ravel(), rij_r.ravel(), rij_c.ravel(), np.arange(ci, ci + 7), np.full(7, cw), np.arange(cj, cj + 7), np.full(7, cw), np.array([cw])])
                    cols_l.extend([ci_g.ravel(), cj_g.ravel(), rij_c.ravel(), rij_r.ravel(), np.full(7, cw), np.arange(ci, ci + 7), np.full(7, cw), np.arange(cj, cj + 7), np.array([cw])])
                    # Swapping row/column indices above already transposes the lower block.
                    vals_l.extend([Hii.ravel(), Hjj.ravel(), Hij.ravel(), Hij.ravel(), Hiw, Hiw, Hjw, Hjw, np.array([Hww])])

            for col, residual, J, weight, delta in self._prior_terms(kf_ids, self.poses, origin):
                w_eff, cost = self._huber(float(np.linalg.norm(residual)), weight, delta)
                total_cost += cost
                b[col : col + 3] -= w_eff * (J.T @ residual)
                block = w_eff * (J.T @ J)
                if use_dense:
                    H_dense[col : col + 3, col : col + 3] += block
                else:
                    idx = np.arange(col, col + 3)
                    rows_l.append(np.repeat(idx, 3))
                    cols_l.append(np.tile(idx, 3))
                    vals_l.append(block.ravel())

            try:
                if use_dense:
                    diag = np.maximum(np.diag(H_dense), 1e-6)
                    H_damped = H_dense.copy()
                    H_damped[np.arange(n_vars), np.arange(n_vars)] += lam * diag
                    dx = np.linalg.solve(H_damped, b)
                else:
                    H = sparse.coo_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n_vars, n_vars)).tocsc()
                    diag = np.maximum(H.diagonal().copy(), 1e-6)
                    H_damped = H + sparse.diags(lam * diag, format="csc")
                    dx = spsolve(H_damped, b)
            except Exception:
                lam *= 10.0
                continue

            if not np.all(np.isfinite(dx)):
                lam *= 10.0
                continue

            step_norm = float(np.linalg.norm(dx))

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

            new_invs = {kid: _sim3_inv_fast(new_poses[kid]) for kid in kf_ids}
            trial_cost = 0.0
            for wid in inf_ids:
                lb = new_betas[wid]
                trial_cost += 0.25 * (lb * lb)
            for ei, ej, wid, _ci, _cj, _cw, Z_inv, g_wi, g_wj, w_edge in active_edges:
                r = self._edge_residual_fast(Z_inv, g_wi, g_wj, new_invs[ei], new_poses[ej], new_betas[wid])
                rn = float(np.linalg.norm(r))
                trial_cost += self._huber(rn, w_edge, self.huber_delta)[1]
            for _, residual, _, weight, delta in self._prior_terms(kf_ids, new_poses, origin):
                trial_cost += self._huber(float(np.linalg.norm(residual)), weight, delta)[1]

            if trial_cost < total_cost:
                for kid, pose in new_poses.items():
                    self.poses[kid] = pose
                for wid, lb in new_betas.items():
                    self.log_betas[wid] = lb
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
