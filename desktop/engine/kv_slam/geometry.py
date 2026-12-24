# SPDX-License-Identifier: GPL-3.0-or-later
"""3D geometry, Lie group Sim(3), Umeyama alignment, and GPU iterative pointmap matching."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# SO(3) / SE(3) / Sim(3) Lie Group Utilities (NumPy float64 for PGO accuracy)
# ---------------------------------------------------------------------------

def skew(w: np.ndarray) -> np.ndarray:
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array(
        [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]],
        dtype=np.float64,
    )


def so3_exp(w: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(w))
    W = skew(w)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64) + W + 0.5 * (W @ W)
    return (
        np.eye(3, dtype=np.float64)
        + (math.sin(theta) / theta) * W
        + ((1.0 - math.cos(theta)) / (theta * theta)) * (W @ W)
    )


def so3_log(R: np.ndarray) -> np.ndarray:
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-7:
        return 0.5 * np.array(
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
            dtype=np.float64,
        )
    factor = theta / (2.0 * math.sin(theta))
    return factor * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
        dtype=np.float64,
    )


def sim3_from_sRt(s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = float(s) * np.asarray(R, dtype=np.float64)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def sim3_to_sRt(T: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    A = np.asarray(T[:3, :3], dtype=np.float64)
    # Robust scale extraction from Frobenius / determinant
    s = float(np.cbrt(max(abs(np.linalg.det(A)), 1e-18)))
    R = A / s
    # Re-orthonormalize via SVD to prevent drift
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    t = np.asarray(T[:3, 3], dtype=np.float64).copy()
    return s, R, t


def sim3_inv(T: np.ndarray) -> np.ndarray:
    s, R, t = sim3_to_sRt(T)
    inv_s = 1.0 / max(s, 1e-12)
    Rt = R.T
    return sim3_from_sRt(inv_s, Rt, -inv_s * (Rt @ t))


def sim3_scale_matrix(s: float) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = T[1, 1] = T[2, 2] = float(s)
    return T


def sim3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map from 7-vector [v(3), w(3), sigma(1)] -> 4x4 Sim(3)."""
    v = xi[:3]
    w = xi[3:6]
    sigma = float(np.clip(xi[6], -8.0, 8.0))
    s = math.exp(sigma)
    R = so3_exp(w)
    theta = float(np.linalg.norm(w))
    W = skew(w)
    I = np.eye(3, dtype=np.float64)

    if abs(sigma) < 1e-6:
        if theta < 1e-6:
            V = I + 0.5 * W + (1.0 / 6.0) * (W @ W)
        else:
            V = (
                I
                + ((1.0 - math.cos(theta)) / (theta * theta)) * W
                + ((theta - math.sin(theta)) / (theta ** 3)) * (W @ W)
            )
    else:
        if theta < 1e-6:
            A = (s - 1.0) / sigma
            B = (s * (sigma - 1.0) + 1.0) / (sigma * sigma)
            C = (s * (sigma * sigma - 2.0 * sigma + 2.0) - 2.0) / (sigma ** 3)
            V = A * I + B * W + C * (W @ W)
        else:
            denom = sigma * sigma + theta * theta
            a = (s - 1.0) / sigma
            b = (s * (sigma * math.sin(theta) - theta * math.cos(theta)) + theta) / (theta * denom)
            c = (
                a
                - (s * (sigma * math.cos(theta) + theta * math.sin(theta)) - sigma) / denom
            ) / (theta * theta)
            V = a * I + b * W + c * (W @ W)

    t = V @ v
    return sim3_from_sRt(s, R, t)


def sim3_log(T: np.ndarray) -> np.ndarray:
    """Logarithmic map from 4x4 Sim(3) -> 7-vector [v(3), w(3), sigma(1)]."""
    s, R, t = sim3_to_sRt(T)
    sigma = math.log(max(s, 1e-12))
    w = so3_log(R)
    theta = float(np.linalg.norm(w))
    W = skew(w)
    I = np.eye(3, dtype=np.float64)

    if abs(sigma) < 1e-6:
        if theta < 1e-6:
            V = I + 0.5 * W + (1.0 / 6.0) * (W @ W)
        else:
            V = (
                I
                + ((1.0 - math.cos(theta)) / (theta * theta)) * W
                + ((theta - math.sin(theta)) / (theta ** 3)) * (W @ W)
            )
    else:
        if theta < 1e-6:
            A = (s - 1.0) / sigma
            B = (s * (sigma - 1.0) + 1.0) / (sigma * sigma)
            C = (s * (sigma * sigma - 2.0 * sigma + 2.0) - 2.0) / (sigma ** 3)
            V = A * I + B * W + C * (W @ W)
        else:
            denom = sigma * sigma + theta * theta
            a = (s - 1.0) / sigma
            b = (s * (sigma * math.sin(theta) - theta * math.cos(theta)) + theta) / (theta * denom)
            c = (
                a
                - (s * (sigma * math.cos(theta) + theta * math.sin(theta)) - sigma) / denom
            ) / (theta * theta)
            V = a * I + b * W + c * (W @ W)

    v = np.linalg.solve(V, t)
    return np.concatenate([v, w, np.array([sigma], dtype=np.float64)])


# ---------------------------------------------------------------------------
# Umeyama Sim(3) Alignment (Sec. 3.2) & Collinearity Detection
# ---------------------------------------------------------------------------

def is_nearly_collinear(points: np.ndarray, ratio_thresh: float = 1e-2) -> bool:
    """Return True if 3D point set (< 3 pts or rank-deficient) is nearly collinear."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 3:
        return True
    centered = pts - pts.mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(centered, full_matrices=False)
    if sv[0] < 1e-6:
        return True
    return float(sv[1] / sv[0]) < ratio_thresh


def umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
    with_scale: bool = True,
    symmetric_scale: bool = False,
) -> np.ndarray:
    """Weighted Umeyama alignment finding T in Sim(3) minimizing || s R src + t - dst ||^2.

    When symmetric_scale=True, uses the unbiased orthogonal scale sqrt(Var_w(Y) / Var_w(X))
    to eliminate forward least-squares regression-dilution scale shrinkage over long SLAM sequences.
    """
    X = np.asarray(src, dtype=np.float64)
    Y = np.asarray(dst, dtype=np.float64)
    assert X.shape == Y.shape and X.shape[1] == 3
    n = X.shape[0]
    if n == 0:
        return np.eye(4, dtype=np.float64)
    if n == 1:
        return sim3_from_sRt(1.0, np.eye(3), Y[0] - X[0])

    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        w = np.maximum(w, 0.0)
        wsum = float(w.sum())
        w = w / wsum if wsum > 1e-12 else np.full(n, 1.0 / n, dtype=np.float64)

    mu_x = (w[:, None] * X).sum(axis=0)
    mu_y = (w[:, None] * Y).sum(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y

    var_x = float((w * (Xc * Xc).sum(axis=1)).sum())
    if var_x < 1e-12:
        return sim3_from_sRt(1.0, np.eye(3), mu_y - mu_x)

    cov = (Yc * w[:, None]).T @ Xc
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    if with_scale:
        if symmetric_scale:
            var_y = float((w * (Yc * Yc).sum(axis=1)).sum())
            s = math.sqrt(max(var_y, 1e-12) / var_x)
        else:
            s = float(np.trace(np.diag(D) @ S) / var_x)
        s = float(np.clip(s, 1e-4, 1e4))
    else:
        s = 1.0
    t = mu_y - s * (R @ mu_x)
    return sim3_from_sRt(s, R, t)


def ransac_umeyama_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
    inlier_thresh_m: float = 2.5,
    max_iters: int = 300,
) -> Tuple[np.ndarray, np.ndarray]:
    """Robust RANSAC + Umeyama Sim(3) for aligning visual SLAM poses to GNSS/Baro ENU."""
    X = np.asarray(src, dtype=np.float64)
    Y = np.asarray(dst, dtype=np.float64)
    n = X.shape[0]
    if n < 3:
        T = umeyama_sim3(X, Y, weights=weights, with_scale=(n >= 2))
        return T, np.ones(n, dtype=bool)

    rng = np.random.default_rng(42)
    best_inliers = np.zeros(n, dtype=bool)
    best_score = -1.0
    best_T = umeyama_sim3(X, Y, weights=weights)

    w_arr = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_arr = np.maximum(w_arr, 1e-6)

    for _ in range(min(max_iters, max(40, n * 4))):
        idx = rng.choice(n, size=3, replace=False)
        if is_nearly_collinear(X[idx], ratio_thresh=1e-3):
            continue
        T_cand = umeyama_sim3(X[idx], Y[idx], with_scale=True)
        X_proj = (T_cand[:3, :3] @ X.T).T + T_cand[:3, 3]
        errs = np.linalg.norm(X_proj - Y, axis=1)
        inliers = errs < inlier_thresh_m
        score = float(w_arr[inliers].sum())
        if score > best_score:
            best_score = score
            best_inliers = inliers
            best_T = T_cand

    if best_inliers.sum() >= 3:
        best_T = umeyama_sim3(X[best_inliers], Y[best_inliers], weights=w_arr[best_inliers], with_scale=True)
        X_proj = (best_T[:3, :3] @ X.T).T + best_T[:3, 3]
        errs = np.linalg.norm(X_proj - Y, axis=1)
        best_inliers = errs < inlier_thresh_m
        if best_inliers.sum() >= 3:
            best_T = umeyama_sim3(X[best_inliers], Y[best_inliers], weights=w_arr[best_inliers], with_scale=True)
    else:
        best_inliers = np.ones(n, dtype=bool)

    return best_T, best_inliers


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted median of positive 1D arrays (Sec. 3.5 & 3.6)."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(mask):
        return 1.0
    v = v[mask]
    w = w[mask]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cum = np.cumsum(w)
    idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


# ---------------------------------------------------------------------------
# Backprojection & Vectorized GPU Iterative Pointmap Matching (Sec. 3.2)
# ---------------------------------------------------------------------------

def backproject_depth_to_pointmap(
    depth: torch.Tensor,
    intrinsics: torch.Tensor,
) -> torch.Tensor:
    """Convert depth (..., H, W) and K (..., 3, 3) into camera-frame 3D pointmap (..., H, W, 3)."""
    H, W = depth.shape[-2], depth.shape[-1]
    device = depth.device
    dtype = depth.dtype
    ys = torch.arange(H, device=device, dtype=dtype) + 0.5
    xs = torch.arange(W, device=device, dtype=dtype) + 0.5
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    fx = intrinsics[..., 0, 0].unsqueeze(-1).unsqueeze(-1).clamp(min=1e-4)
    fy = intrinsics[..., 1, 1].unsqueeze(-1).unsqueeze(-1).clamp(min=1e-4)
    cx = intrinsics[..., 0, 2].unsqueeze(-1).unsqueeze(-1)
    cy = intrinsics[..., 1, 2].unsqueeze(-1).unsqueeze(-1)

    x = (gx - cx) / fx * depth
    y = (gy - cy) / fy * depth
    return torch.stack([x, y, depth], dim=-1)


def compute_match_stride(height: int, width: int, target_pixels: int = 5500) -> int:
    """Choose resolution-adaptive stride so iterative pointmap matching stays ~5.5k pts (<2ms)."""
    return max(2, int(round(math.sqrt(max(float(height * width), 1.0) / float(target_pixels)))))


class PreparedMatchTarget:
    """
    Zero-sync precomputed target-view ray + Jacobian + 3D pointmap grids.
    Keeps all bounds/tolerances as GPU scalar tensors to avoid Windows WDDM stream flushes.
    """

    def __init__(self, dst_pts: torch.Tensor, stride: int) -> None:
        self.device = dst_pts.device
        self.stride = stride
        d_pts = dst_pts[::stride, ::stride].float()
        self.Hs, self.Ws = d_pts.shape[0], d_pts.shape[1]

        dst_z = d_pts[..., 2].clamp(min=1e-4)
        dst_uv_ray = torch.stack([d_pts[..., 0] / dst_z, d_pts[..., 1] / dst_z], dim=-1)  # (Hs, Ws, 2)
        valid_d = torch.isfinite(d_pts).all(dim=-1) & (d_pts[..., 2] > 1e-4)

        # Compute min/max ray bounds on GPU with zero nonzero() / .item() syncs
        u_grid = dst_uv_ray[..., 0]
        v_grid = dst_uv_ray[..., 1]
        u_pos_inf = torch.where(valid_d, u_grid, torch.full_like(u_grid, 1e6))
        u_neg_inf = torch.where(valid_d, u_grid, torch.full_like(u_grid, -1e6))
        v_pos_inf = torch.where(valid_d, v_grid, torch.full_like(v_grid, 1e6))
        v_neg_inf = torch.where(valid_d, v_grid, torch.full_like(v_grid, -1e6))

        self.valid_count = valid_d.sum()
        self.u_min = u_pos_inf.amin()
        u_max = u_neg_inf.amax()
        self.v_min = v_pos_inf.amin()
        v_max = v_neg_inf.amax()
        self.du_span = (u_max - self.u_min).clamp(min=1e-3)
        self.dv_span = (v_max - self.v_min).clamp(min=1e-3)
        self.px_ray_tol = torch.maximum(
            self.du_span / float(max(self.Ws, 1)),
            self.dv_span / float(max(self.Hs, 1)),
        ) * 2.0

        # Precompute 6-channel [ray_u, ray_v, du/dgx, dv/dgx, du/dgy, dv/dgy] ONCE for dst
        ray_grid = dst_uv_ray.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, 2, Hs, Ws)
        dx_step = 2.0 / max(self.Ws - 1, 1)
        dy_step = 2.0 / max(self.Hs - 1, 1)

        dr_dx = torch.zeros_like(ray_grid)
        dr_dx[:, :, :, 1:-1] = (ray_grid[:, :, :, 2:] - ray_grid[:, :, :, :-2]) / (2.0 * dx_step)
        dr_dx[:, :, :, 0] = (ray_grid[:, :, :, 1] - ray_grid[:, :, :, 0]) / dx_step
        dr_dx[:, :, :, -1] = (ray_grid[:, :, :, -1] - ray_grid[:, :, :, -2]) / dx_step

        dr_dy = torch.zeros_like(ray_grid)
        dr_dy[:, :, 1:-1, :] = (ray_grid[:, :, 2:, :] - ray_grid[:, :, :-2, :]) / (2.0 * dy_step)
        dr_dy[:, :, 0, :] = (ray_grid[:, :, 1, :] - ray_grid[:, :, 0, :]) / dy_step
        dr_dy[:, :, -1, :] = (ray_grid[:, :, -1, :] - ray_grid[:, :, -2, :]) / dy_step

        self.ray_jac_grid = torch.cat([ray_grid, dr_dx, dr_dy], dim=1).contiguous()  # (1, 6, Hs, Ws)
        self.ray_pts_grid = torch.cat(
            [ray_grid, d_pts.permute(2, 0, 1).unsqueeze(0)], dim=1
        ).contiguous()  # (1, 5, Hs, Ws)


@torch.no_grad()
def batched_pointmap_match(
    src_pts_batch: torch.Tensor,
    src_conf_batch: torch.Tensor,
    T_dst_src_batch: torch.Tensor,
    prepared_dst: PreparedMatchTarget,
    tau_conf: float = 0.10,
    dist_rel_thresh: float = 0.08,
    n_iters: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Zero-sync batched GPU iterative pointmap matching across K keyframes in ONE kernel pass.

    Args:
        src_pts_batch:   (K, Hs_s, Ws_s, 3) float32 on device
        src_conf_batch:  (K, Hs_s, Ws_s) float32 on device
        T_dst_src_batch: (K, 4, 4) float32 on device
        prepared_dst:    PreparedMatchTarget for current view

    Returns (all on device, zero CPU syncs):
        p_all:           (K,) float32 fraction of confident src pixels matched
        q_all:           (K,) float32 fraction of dst grid covered
        reached_masks:   (K, Hs, Ws) bool
        max_conf_maps:   (K, Hs, Ws) float32
    """
    device = prepared_dst.device
    K = src_pts_batch.shape[0]
    Hs, Ws = prepared_dst.Hs, prepared_dst.Ws
    HW = Hs * Ws

    s_pts = src_pts_batch.float().reshape(K, -1, 3)
    s_conf = src_conf_batch.float().reshape(K, -1)
    N = s_pts.shape[1]

    s_valid = (
        torch.isfinite(s_pts).all(dim=-1)
        & torch.isfinite(s_conf)
        & (s_conf >= tau_conf)
        & (s_pts[..., 2] > 1e-4)
    )
    n_src_conf = s_valid.sum(dim=1)  # (K,)
    s_pts_clean = torch.where(s_valid.unsqueeze(-1), s_pts, 0.0)

    R = T_dst_src_batch[:, :3, :3].float()                      # (K, 3, 3)
    t = T_dst_src_batch[:, :3, 3].float().unsqueeze(1)          # (K, 1, 3)
    p_in_dst = torch.bmm(s_pts_clean, R.transpose(1, 2)) + t    # (K, N, 3)

    in_front = s_valid & (p_in_dst[..., 2] > 1e-3)
    z_safe = p_in_dst[..., 2].clamp(min=1e-3)
    target_u = p_in_dst[..., 0] / z_safe
    target_v = p_in_dst[..., 1] / z_safe

    gx = 2.0 * (target_u - prepared_dst.u_min) / prepared_dst.du_span - 1.0
    gy = 2.0 * (target_v - prepared_dst.v_min) / prepared_dst.dv_span - 1.0
    in_fov = in_front & (gx >= -1.3) & (gx <= 1.3) & (gy >= -1.3) & (gy <= 1.3)

    gx = gx.clamp(-1.0, 1.0)
    gy = gy.clamp(-1.0, 1.0)

    ray_jac_grid = prepared_dst.ray_jac_grid  # (1, 6, Hs, Ws)
    for _ in range(n_iters):
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)  # (1, K, N, 2)
        rj = F.grid_sample(ray_jac_grid, grid, mode="bilinear", padding_mode="border", align_corners=True)[0]  # (6, K, N)
        res0 = target_u - rj[0]
        res1 = target_v - rj[1]
        j00, j10, j01, j11 = rj[2], rj[3], rj[4], rj[5]

        det = j00 * j11 - j01 * j10
        safe_det = torch.where(det.abs() < 1e-6, torch.ones_like(det), det)
        dx = ((j11 * res0 - j01 * res1) / safe_det).clamp(-0.25, 0.25)
        dy = ((-j10 * res0 + j00 * res1) / safe_det).clamp(-0.25, 0.25)
        valid_step = in_fov & (det.abs() >= 1e-6)
        gx = torch.where(valid_step, (gx + dx).clamp(-1.05, 1.05), gx)
        gy = torch.where(valid_step, (gy + dy).clamp(-1.05, 1.05), gy)

    in_bounds = (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)
    gx_c = gx.clamp(-1.0, 1.0)
    gy_c = gy.clamp(-1.0, 1.0)
    grid = torch.stack([gx_c, gy_c], dim=-1).unsqueeze(0)  # (1, K, N, 2)
    rp = F.grid_sample(prepared_dst.ray_pts_grid, grid, mode="bilinear", padding_mode="border", align_corners=True)[0]  # (5, K, N)

    ray_err = torch.hypot(target_u - rp[0], target_v - rp[1])
    dx3 = p_in_dst[..., 0] - rp[2]
    dy3 = p_in_dst[..., 1] - rp[3]
    dz3 = p_in_dst[..., 2] - rp[4]
    dist_3d = torch.sqrt(dx3 * dx3 + dy3 * dy3 + dz3 * dz3 + 1e-12)
    ref_depth = p_in_dst[..., 2].clamp(min=0.1)
    dst_finite = torch.isfinite(rp[2]) & torch.isfinite(rp[3]) & torch.isfinite(rp[4])

    matched = (
        (prepared_dst.valid_count >= 16)
        & in_fov
        & in_bounds
        & (ray_err < prepared_dst.px_ray_tol)
        & (dist_3d < dist_rel_thresh * ref_depth + 0.05)
        & dst_finite
    )

    n_matched = matched.sum(dim=1)  # (K,)
    p_all = torch.where(
        n_src_conf > 0,
        n_matched.float() / n_src_conf.clamp(min=1).float(),
        torch.zeros(K, dtype=torch.float32, device=device),
    )

    ix = ((gx_c + 1.0) * 0.5 * (Ws - 1)).round().long().clamp(0, Ws - 1)
    iy = ((gy_c + 1.0) * 0.5 * (Hs - 1)).round().long().clamp(0, Hs - 1)
    flat_idx = iy * Ws + ix
    # Route unmatched pixels to trash bin HW with 0 confidence -> zero nonzero() syncs!
    flat_idx_safe = torch.where(matched, flat_idx, torch.full_like(flat_idx, HW))
    conf_safe = torch.where(matched, s_conf.clamp(min=1e-5), torch.zeros_like(s_conf))

    conf_flat = torch.zeros((K, HW + 1), dtype=torch.float32, device=device)
    conf_flat.scatter_reduce_(1, flat_idx_safe, conf_safe, reduce="amax", include_self=True)
    max_conf_maps = conf_flat[:, :HW].view(K, Hs, Ws)
    reached_masks = max_conf_maps > 0.0
    q_all = reached_masks.flatten(1).sum(dim=1).float() / float(HW)
    return p_all, q_all, reached_masks, max_conf_maps


@torch.no_grad()
def iterative_pointmap_match(
    src_pts: torch.Tensor,
    src_conf: torch.Tensor,
    dst_pts: torch.Tensor,
    dst_conf: torch.Tensor,
    T_dst_src: torch.Tensor,
    tau_conf: float = 0.10,
    dist_rel_thresh: float = 0.08,
    n_iters: int = 4,
    stride: Optional[int] = None,
    prepared_dst: Optional[PreparedMatchTarget] = None,
    src_already_strided: bool = False,
) -> Tuple[float, float, torch.Tensor, torch.Tensor]:
    """Single-pair wrapper over zero-sync batched_pointmap_match (kept for loop closure & tests)."""
    device = dst_pts.device
    H, W, _ = dst_pts.shape
    eff_stride = stride if stride is not None else compute_match_stride(H, W)
    if prepared_dst is None:
        prepared_dst = PreparedMatchTarget(dst_pts, eff_stride)

    if src_already_strided:
        s_pts = src_pts.to(device=device, dtype=torch.float32)
        s_conf = src_conf.to(device=device, dtype=torch.float32)
    else:
        s_pts = src_pts[::eff_stride, ::eff_stride].to(device=device, dtype=torch.float32)
        s_conf = src_conf[::eff_stride, ::eff_stride].to(device=device, dtype=torch.float32)

    p_all, q_all, masks, confs = batched_pointmap_match(
        src_pts_batch=s_pts.unsqueeze(0),
        src_conf_batch=s_conf.unsqueeze(0),
        T_dst_src_batch=T_dst_src.to(device=device, dtype=torch.float32).unsqueeze(0),
        prepared_dst=prepared_dst,
        tau_conf=tau_conf,
        dist_rel_thresh=dist_rel_thresh,
        n_iters=n_iters,
    )
    pq = torch.stack([p_all[0], q_all[0]]).cpu().tolist()
    return float(pq[0]), float(pq[1]), masks[0], confs[0]
