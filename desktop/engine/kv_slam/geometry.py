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
) -> np.ndarray:
    """Weighted Umeyama alignment finding T in Sim(3) minimizing || s R src + t - dst ||^2."""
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


@torch.no_grad()
def iterative_pointmap_match(
    src_pts: torch.Tensor,
    src_conf: torch.Tensor,
    dst_pts: torch.Tensor,
    dst_conf: torch.Tensor,
    T_dst_src: torch.Tensor,
    tau_conf: float = 0.10,
    dist_rel_thresh: float = 0.08,
    n_iters: int = 6,
    stride: int = 2,
) -> Tuple[float, float, torch.Tensor, torch.Tensor]:
    """
    GPU-accelerated vectorized iterative pointmap matching (MASt3R-SLAM / KV-SLAM Sec. 3.2).

    Matches confident pixels from reference keyframe `src` into target view `dst`
    using iterative Gauss-Newton ray alignment on `dst`'s camera-frame pointmap grid
    (requires NO camera intrinsics!).

    Returns:
        p_i: fraction of confident `src` pixels with valid matches
        q_i: fraction of `dst` pixels reached by matches
        reached_mask: bool tensor (H_s, W_s) on target grid (strided)
        max_conf_map: float tensor (H_s, W_s) highest matched source confidence a_i(u)
    """
    device = dst_pts.device
    H, W, _ = dst_pts.shape

    # Subsample grids by `stride` for real-time speed while keeping full spatial coverage
    s_pts = src_pts[::stride, ::stride].float()
    s_conf = src_conf[::stride, ::stride].float()
    d_pts = dst_pts[::stride, ::stride].float()
    d_conf = dst_conf[::stride, ::stride].float()
    Hs, Ws = d_pts.shape[0], d_pts.shape[1]

    # Confident valid source pixels
    s_valid = (
        torch.isfinite(s_pts).all(dim=-1)
        & torch.isfinite(s_conf)
        & (s_conf >= tau_conf)
        & (s_pts[..., 2] > 1e-4)
    )
    n_src_conf = int(s_valid.sum().item())
    empty_mask = torch.zeros((Hs, Ws), dtype=torch.bool, device=device)
    empty_conf = torch.zeros((Hs, Ws), dtype=torch.float32, device=device)
    if n_src_conf == 0:
        return 0.0, 0.0, empty_mask, empty_conf

    # Transform source points into dst camera coordinates
    R = T_dst_src[:3, :3].float().to(device)
    t = T_dst_src[:3, 3].float().to(device)
    p_src = s_pts[s_valid]          # (M, 3)
    c_src = s_conf[s_valid]         # (M,)
    p_in_dst = p_src @ R.T + t      # (M, 3)

    in_front = p_in_dst[:, 2] > 1e-3
    if not bool(in_front.any()):
        return 0.0, 0.0, empty_mask, empty_conf

    p_in_dst = p_in_dst[in_front]
    c_src = c_src[in_front]

    # Normalized target rays (u_ray = x/z, v_ray = y/z) for both projected src and dst grid
    dst_z = d_pts[..., 2].clamp(min=1e-4)
    dst_uv_ray = torch.stack([d_pts[..., 0] / dst_z, d_pts[..., 1] / dst_z], dim=-1)  # (Hs, Ws, 2)

    # Estimate linear initialization from dst grid's ray span
    valid_d = torch.isfinite(d_pts).all(dim=-1) & (d_pts[..., 2] > 1e-4)
    if int(valid_d.sum().item()) < 16:
        return 0.0, 0.0, empty_mask, empty_conf

    d_rays_valid = dst_uv_ray[valid_d]
    u_min, u_max = d_rays_valid[:, 0].min(), d_rays_valid[:, 0].max()
    v_min, v_max = d_rays_valid[:, 1].min(), d_rays_valid[:, 1].max()
    du_span = (u_max - u_min).clamp(min=1e-3)
    dv_span = (v_max - v_min).clamp(min=1e-3)

    target_ray = p_in_dst[:, :2] / p_in_dst[:, 2:3]  # (M, 2)
    # Initial normalized grid coords in [-1, 1] for grid_sample
    gx = 2.0 * (target_ray[:, 0] - u_min) / du_span - 1.0
    gy = 2.0 * (target_ray[:, 1] - v_min) / dv_span - 1.0

    # Filter points way outside the field of view before iterating
    in_fov = (gx >= -1.3) & (gx <= 1.3) & (gy >= -1.3) & (gy <= 1.3)
    if not bool(in_fov.any()):
        return 0.0, 0.0, empty_mask, empty_conf

    gx = gx[in_fov].clamp(-1.0, 1.0)
    gy = gy[in_fov].clamp(-1.0, 1.0)
    target_ray = target_ray[in_fov]
    p_in_dst = p_in_dst[in_fov]
    c_src = c_src[in_fov]

    # Precompute ray grid (1, 2, Hs, Ws) and spatial derivatives wrt normalized coords
    ray_grid = dst_uv_ray.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, 2, Hs, Ws)
    # Central finite differences wrt pixel step; scale to normalized [-1, 1] step (2 / (W-1))
    eps_x = 2.0 / max(Ws - 1, 1)
    eps_y = 2.0 / max(Hs - 1, 1)

    # Iterative Gauss-Newton ray projection (equivalent to MASt3R-SLAM iterative_proj)
    M = gx.shape[0]
    for _ in range(n_iters):
        grid = torch.stack([gx, gy], dim=-1).view(1, 1, M, 2)
        sampled = F.grid_sample(ray_grid, grid, mode="bilinear", padding_mode="border", align_corners=True)
        cur_ray = sampled[0, :, 0, :].T  # (M, 2)
        res = target_ray - cur_ray       # (M, 2)

        # Numerical Jacobian on ray grid
        grid_px = torch.stack([(gx + eps_x).clamp(-1.0, 1.0), gy], dim=-1).view(1, 1, M, 2)
        grid_py = torch.stack([gx, (gy + eps_y).clamp(-1.0, 1.0)], dim=-1).view(1, 1, M, 2)
        r_px = F.grid_sample(ray_grid, grid_px, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T
        r_py = F.grid_sample(ray_grid, grid_py, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T

        j00 = (r_px[:, 0] - cur_ray[:, 0]) / eps_x
        j10 = (r_px[:, 1] - cur_ray[:, 1]) / eps_x
        j01 = (r_py[:, 0] - cur_ray[:, 0]) / eps_y
        j11 = (r_py[:, 1] - cur_ray[:, 1]) / eps_y

        det = j00 * j11 - j01 * j10
        safe_det = torch.where(det.abs() < 1e-6, torch.ones_like(det), det)
        dx = (j11 * res[:, 0] - j01 * res[:, 1]) / safe_det
        dy = (-j10 * res[:, 0] + j00 * res[:, 1]) / safe_det

        # Clamp per-step update for stability
        dx = dx.clamp(-0.25, 0.25)
        dy = dy.clamp(-0.25, 0.25)
        valid_step = det.abs() >= 1e-6
        gx = torch.where(valid_step, (gx + dx).clamp(-1.05, 1.05), gx)
        gy = torch.where(valid_step, (gy + dy).clamp(-1.05, 1.05), gy)

    # Final convergence + bounds + 3D distance verification
    in_bounds = (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)
    grid = torch.stack([gx.clamp(-1.0, 1.0), gy.clamp(-1.0, 1.0)], dim=-1).view(1, 1, M, 2)
    final_ray = F.grid_sample(ray_grid, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T
    ray_err = (target_ray - final_ray).norm(dim=-1)

    # Sample dst 3D pointmap at matched pixel coordinates
    pts_grid = d_pts.permute(2, 0, 1).unsqueeze(0).contiguous()  # (1, 3, Hs, Ws)
    matched_dst_pts = F.grid_sample(pts_grid, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, :].T
    dist_3d = (p_in_dst - matched_dst_pts).norm(dim=-1)
    ref_depth = p_in_dst[:, 2].clamp(min=0.1)

    # Valid match passes convergence (ray error < 1.5 pixel ray equiv) and 3D relative distance test
    px_ray_tol = max(float(du_span.item()) / max(Ws, 1), float(dv_span.item()) / max(Hs, 1)) * 2.0
    matched = (
        in_bounds
        & (ray_err < px_ray_tol)
        & (dist_3d < dist_rel_thresh * ref_depth + 0.05)
        & torch.isfinite(matched_dst_pts).all(dim=-1)
    )

    n_matched = int(matched.sum().item())
    if n_matched == 0:
        return 0.0, 0.0, empty_mask, empty_conf

    p_i = float(n_matched) / float(n_src_conf)

    # Scatter matched pixels onto dst grid (Hs, Ws) to measure unique coverage U_{i->t} & max confidence a_i(u)
    ix = ((gx[matched] + 1.0) * 0.5 * (Ws - 1)).round().long().clamp(0, Ws - 1)
    iy = ((gy[matched] + 1.0) * 0.5 * (Hs - 1)).round().long().clamp(0, Hs - 1)
    flat_idx = iy * Ws + ix

    reached_flat = torch.zeros(Hs * Ws, dtype=torch.bool, device=device)
    reached_flat[flat_idx] = True
    reached_mask = reached_flat.view(Hs, Ws)

    conf_flat = torch.zeros(Hs * Ws, dtype=torch.float32, device=device)
    conf_flat.scatter_reduce_(0, flat_idx, c_src[matched], reduce="amax", include_self=True)
    max_conf_map = conf_flat.view(Hs, Ws)

    q_i = float(reached_mask.sum().item()) / float(Hs * Ws)
    return p_i, q_i, reached_mask, max_conf_map
