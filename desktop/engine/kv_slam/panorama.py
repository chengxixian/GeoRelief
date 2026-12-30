# SPDX-License-Identifier: GPL-3.0-or-later
"""
PanoVGGT 360-degree Equirectangular Panorama Reconstruction Pipeline for GeoRelief Desktop.

PanoVGGT predicts jointly scaled sliding windows of spherical (equirectangular 2:1) cameras
with camera-to-window SE(3) poses and per-pixel radial ranges (NOT pinhole Z depths).
This module implements:
  - Strict 2:1 equirectangular validation & patch_size=14 resolution planning (`pano_size`)
  - Exact PanoVGGT spherical ray projection / inverse equirectangular unprojection
  - VRAM-adaptive overlapping sliding-window inference with automatic OOM window backoff
  - Robust Sim(3) inter-window alignment (depth-ratio scale + SVD SO(3) + Huber pointmap refine)
  - Overlap spherical depth fusion & 360-degree multi-view free-space de-ghosting
  - Sim(3) pose graph smoothing + optional gravity & GeoRelief GNSS/Barometer ENU alignment
  - Live incremental 3D point cloud / trajectory / thumbnail streaming + pause/cancel support
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .backbones import create_backbone
from .config import KVSlamConfig
from .geometry import (
    sim3_from_sRt,
    sim3_inv,
    sim3_to_sRt,
    so3_exp,
    so3_log,
    umeyama_sim3,
    weighted_median,
)
from .georef import (
    GeorefAlignmentResult,
    ImuAttitudeModel,
    SurveyInputInfo,
    align_slam_to_georelief_enu,
)
from .pose_graph import Sim3FactorEdge, Sim3PoseGraph
from .postprocess import (
    build_dem_from_pointcloud,
    clean_point_cloud,
    clean_point_cloud_gpu,
    sample_cloud_uniformly,
)


PANO_PATCH_SIZE = 14
_ASPECT_TOL = 0.14  # Accept 2:1 equirectangular within [1.86, 2.14]


def pano_size(h: int, w: int, pixel_budget: int = 308, *, pixel_aspect: float = 1.0) -> Tuple[int, int]:
    """Validate 2:1 equirectangular dimensions and return PanoVGGT `(H, W)` multiples of 14.

    Mapping:
      - 224 -> (224, 448)   (16x32 patches, fast preview)
      - 308 -> (308, 616)   (22x44 patches, balanced default)
      - 512 -> (518, 1036)  (37x74 patches, native PanoVGGT high-res img_size=518)
    """
    if h <= 0 or w <= 0:
        raise ValueError(f"无效的全景图像尺寸: {w}×{h}")
    # Decoded MP4 rasters can have non-square samples, e.g. 1920x1080 SAR 9:8 displays at 2:1.
    aspect = float(w) * pixel_aspect / float(h)
    if not math.isfinite(aspect) or abs(aspect - 2.0) > _ASPECT_TOL:
        raise ValueError(
            f"PanoVGGT 仅支持已拼接的 2∶1 等距柱状全景视频/图片（编码尺寸 {w}×{h}，显示宽高比 {aspect:.2f}）。"
            "普通相机画面请切换回 DA3-Base 或 VGGT 模型。"
        )
    budget = int(pixel_budget or 308)
    if budget <= 252:
        target_h = 224
    elif budget <= 392:
        target_h = 308
    else:
        target_h = 518
    # Avoid excessive upscaling on very small inputs while keeping exact multiple of 14
    eff_h = min(target_h, max(112, ((h + PANO_PATCH_SIZE // 2) // PANO_PATCH_SIZE) * PANO_PATCH_SIZE))
    eff_h = max(112, int(round(eff_h / PANO_PATCH_SIZE)) * PANO_PATCH_SIZE)
    eff_w = eff_h * 2
    return eff_h, eff_w


def spherical_directions(h: int, w: int) -> np.ndarray:
    """Exact unit ray directions matching `PanoVGGTModel._get_direction_vectors` (OpenCV cam frame).

    +Z = forward (center u = W/2, phi = 0)
    +X = right   (u = 3W/4, phi = +pi/2)
    +Y = down    (v = H, theta = -pi/2)
    """
    u = np.arange(w, dtype=np.float32) + 0.5
    v = np.arange(h, dtype=np.float32) + 0.5
    phi = (u / float(w) - 0.5) * (2.0 * math.pi)
    theta = -(v / float(h) - 0.5) * math.pi
    grid_theta, grid_phi = np.meshgrid(theta, phi, indexing="ij")
    cos_t = np.cos(grid_theta)
    dir_x = cos_t * np.sin(grid_phi)
    dir_y = -np.sin(grid_theta)
    dir_z = cos_t * np.cos(grid_phi)
    return np.stack([dir_x, dir_y, dir_z], axis=-1).astype(np.float32)


def world_to_equirect(
    pts_cam: np.ndarray, h: int, w: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact inverse of `spherical_directions`: camera-frame `(N, 3)` -> `(u, v, radius)`.

    Pixel centers match OpenCV / PanoVGGT `(x + 0.5, y + 0.5)` convention:
      `u` in `[0, W)` (wraps modulo W across the 360-degree seam),
      `v` in `[0, H)`.
    """
    x = pts_cam[:, 0].astype(np.float64, copy=False)
    y = pts_cam[:, 1].astype(np.float64, copy=False)
    z = pts_cam[:, 2].astype(np.float64, copy=False)
    r = np.sqrt(x * x + y * y + z * z)
    inv_r = 1.0 / np.maximum(r, 1e-8)
    phi = np.arctan2(x, z)  # [-pi, +pi]
    theta = np.arcsin(np.clip(-y * inv_r, -1.0, 1.0))  # [-pi/2, +pi/2]
    u = np.mod((phi / (2.0 * math.pi) + 0.5) * float(w), float(w))
    v = np.clip((0.5 - theta / math.pi) * float(h), 0.0, float(h) - 1e-4)
    return u.astype(np.float32), v.astype(np.float32), r.astype(np.float32)


def _pano_depth_reliability(depth: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build per-pixel valid mask and soft confidence map for a 360-degree radial range image.

    Removes silhouette radial depth cliffs (with 360-degree horizontal wrap-around!) and slightly
    downweights extreme zenith/nadir pole pixels (<4 deg from poles) where handheld tripods/hands sit.
    """
    h, w = depth.shape
    d = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(d) & (d > 0.05) & (d < 80.0)
    if not np.any(valid):
        return valid, np.zeros((h, w), dtype=np.float32)

    med_d = float(np.median(d[valid]))
    d_max = min(max(med_d * 5.5, 4.0), 65.0)
    valid &= d <= d_max

    # Spherical radial cliff detector with true 360-degree horizontal wrap (x=0 <-> x=W-1)
    d_safe = np.maximum(d, 1e-4)
    d_right = np.roll(d, -1, axis=1)
    ds_right = np.roll(d_safe, -1, axis=1)
    dx = np.abs(d_right - d) / np.minimum(d_safe, ds_right)

    cliff = np.zeros_like(valid)
    dx_bad = dx > 0.24
    cliff |= dx_bad | np.roll(dx_bad, 1, axis=1)

    dy = np.abs(d[1:, :] - d[:-1, :]) / np.minimum(d_safe[1:, :], d_safe[:-1, :])
    dy_bad = dy > 0.24
    cliff[:-1, :] |= dy_bad
    cliff[1:, :] |= dy_bad
    valid &= ~cliff

    # Smooth latitude weight: cos(theta)^0.25 attenuates extreme pole singularities gently
    v = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
    theta = -(v - 0.5) * math.pi
    lat_w = np.clip(np.cos(theta), 0.05, 1.0) ** 0.25
    # Downweight extreme bottom 5% nadir (commonly selfie stick / tripod / operator head)
    nadir_cut = np.where(v > 0.94, 0.35, 1.0).astype(np.float32)
    conf = np.where(valid, (lat_w * nadir_cut)[:, None] * np.ones((1, w), dtype=np.float32), 0.0).astype(np.float32)
    return valid, conf


def _choose_window_size(
    cfg: KVSlamConfig,
    device: torch.device,
    image_size: Tuple[int, int],
) -> Tuple[int, int]:
    """Choose VRAM-safe `(window_size, overlap)` for joint PanoVGGT multi-frame inference."""
    h, w = image_size
    if cfg.cache_frames and cfg.cache_frames > 0:
        req = int(max(2, min(cfg.cache_frames, 12)))
    elif device.type != "cuda":
        req = 3
    else:
        # Empirically measured on 8 GB RTX 4070:
        #   224x448 S=4: 1.91 GB | 308x616 S=6: 2.10 GB | 518x1036 S=4: 2.37 GB
        free_gb = 4.0
        try:
            free_b, _ = torch.cuda.mem_get_info(device)
            free_gb = free_b / float(1 << 30)
        except Exception:
            pass
        if h >= 480:
            req = 4 if free_gb >= 3.2 else (3 if free_gb >= 2.2 else 2)
        elif h >= 280:
            req = 8 if free_gb >= 4.5 else (6 if free_gb >= 2.8 else 4)
        else:
            req = 10 if free_gb >= 4.0 else 6

    overlap = 2 if req >= 4 else 1
    return req, overlap


def _predict_with_oom_backoff(
    backbone,
    frames: List[np.ndarray],
    device: torch.device,
    max_window: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Run PanoVGGT window prediction, shrinking window size gracefully if VRAM is tight."""
    cur_n = min(len(frames), max(1, max_window))
    while True:
        sub = frames[:cur_n]
        try:
            poses, depths = backbone.predict(sub)
            return poses, depths, cur_n
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda" or cur_n <= 2:
                raise
            torch.cuda.empty_cache()
            cur_n = max(2, cur_n // 2)


def _align_window_sim3(
    ov_world_poses: List[np.ndarray],
    ov_old_depths: List[np.ndarray],
    ov_old_confs: List[np.ndarray],
    ov_win_poses: List[np.ndarray],
    ov_win_depths: List[np.ndarray],
    dirs: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Align a new PanoVGGT window to the existing world via overlapping spherical keyframes.

    Uses all overlapping spherical radial depths for unbiased scale recovery, SVD Procrustes on
    camera rotations, and Huber-weighted 3D overlapping pointmap alignment for millimeter-tight
    stitching — works reliably even during pure in-place rotation or single-frame overlap!
    """
    assert len(ov_world_poses) == len(ov_win_poses) and len(ov_world_poses) >= 1
    h, w = dirs.shape[:2]
    stride = max(2, int(round(math.sqrt(max(float(h * w), 1.0) / 1800.0))))
    dirs_s = dirs[::stride, ::stride].astype(np.float64)

    scale_ratios: List[np.ndarray] = []
    scale_weights: List[np.ndarray] = []
    pts_win_all: List[np.ndarray] = []
    pts_world_all: List[np.ndarray] = []
    pts_w_all: List[np.ndarray] = []
    M_rot = np.zeros((3, 3), dtype=np.float64)

    for T_w, d_old, c_old, T_loc, d_new in zip(
        ov_world_poses, ov_old_depths, ov_old_confs, ov_win_poses, ov_win_depths
    ):
        s_w, R_w, _ = sim3_to_sRt(T_w)
        s_l, R_l, _ = sim3_to_sRt(T_loc)
        M_rot += R_w @ R_l.T

        do = d_old[::stride, ::stride].astype(np.float64)
        dn = d_new[::stride, ::stride].astype(np.float64)
        co = c_old[::stride, ::stride].astype(np.float64)
        ok = np.isfinite(do) & np.isfinite(dn) & (do > 0.08) & (dn > 0.08) & (co > 0.1)
        if int(ok.sum()) < 24:
            continue

        # World radial depth = s_w * d_old; window radial depth = s_l * d_new
        r_ratio = (s_w * do[ok]) / np.maximum(s_l * dn[ok], 1e-6)
        good_r = (r_ratio > 0.1) & (r_ratio < 10.0)
        if int(good_r.sum()) >= 16:
            scale_ratios.append(r_ratio[good_r])
            scale_weights.append(co[ok][good_r])

        p_cam_old = dirs_s[ok] * do[ok, None]
        p_cam_new = dirs_s[ok] * dn[ok, None]
        p_world = (p_cam_old @ T_w[:3, :3].T) + T_w[:3, 3]
        p_win = (p_cam_new @ T_loc[:3, :3].T) + T_loc[:3, 3]
        pts_world_all.append(p_world)
        pts_win_all.append(p_win)
        pts_w_all.append(co[ok] / np.maximum(s_w * do[ok], 0.25))

    # 1. Rotation from overlapping camera frames (exact SO(3) Procrustes mean)
    U_r, _, Vt_r = np.linalg.svd(M_rot)
    R_cam = U_r @ Vt_r
    if np.linalg.det(R_cam) < 0:
        U_r[:, -1] *= -1.0
        R_cam = U_r @ Vt_r

    # 2. Unbiased median scale from spherical radial depths
    if scale_ratios:
        all_r = np.concatenate(scale_ratios)
        all_w = np.concatenate(scale_weights)
        s_depth = float(np.clip(weighted_median(all_r, all_w), 0.15, 8.0))
    else:
        s_depth = float(np.median([sim3_to_sRt(Tw)[0] / max(sim3_to_sRt(Tl)[0], 1e-6) for Tw, Tl in zip(ov_world_poses, ov_win_poses)]))

    # 3. Initial translation from overlapping camera centers
    t_cands = np.array([
        Tw[:3, 3] - s_depth * (R_cam @ Tl[:3, 3])
        for Tw, Tl in zip(ov_world_poses, ov_win_poses)
    ], dtype=np.float64)
    t_cam = np.median(t_cands, axis=0)
    T_est = sim3_from_sRt(s_depth, R_cam, t_cam)

    # 4. Huber IRLS refinement on overlapping 3D spherical pointmaps (tightens drift when multi-view)
    if pts_win_all:
        X = np.concatenate(pts_win_all, axis=0)
        Y = np.concatenate(pts_world_all, axis=0)
        W = np.concatenate(pts_w_all, axis=0)
        if len(X) >= 64:
            if len(X) > 4096:
                sub = np.linspace(0, len(X) - 1, 4096, dtype=int)
                X, Y, W = X[sub], Y[sub], W[sub]
            # Evaluate initial error
            X_init = (X @ T_est[:3, :3].T) + T_est[:3, 3]
            err_init = float(np.median(np.linalg.norm(X_init - Y, axis=1)))
            T_cur = T_est
            for _ in range(2):
                Xp = (X @ T_cur[:3, :3].T) + T_cur[:3, 3]
                res = np.linalg.norm(Xp - Y, axis=1)
                med = max(float(np.median(res)), 1e-3)
                hub = np.minimum(1.0, (1.8 * med) / np.maximum(res, 1e-6))
                T_try = umeyama_sim3(X, Y, weights=W * hub, with_scale=True, symmetric_scale=True)
                s_try, R_try, _ = sim3_to_sRt(T_try)
                rot_diff = math.degrees(float(np.linalg.norm(so3_log(R_cam.T @ R_try))))
                if (0.75 <= s_try / max(s_depth, 1e-6) <= 1.33) and rot_diff <= 8.0:
                    T_cur = T_try
                else:
                    break
            X_fin = (X @ T_cur[:3, :3].T) + T_cur[:3, 3]
            err_fin = float(np.median(np.linalg.norm(X_fin - Y, axis=1)))
            if err_fin <= err_init * 1.05:
                T_est = T_cur
                return T_est, err_fin
            return T_est, err_init

    return T_est, 0.0


def _filter_pano_multiview(
    kf_ids: List[int],
    keyframes: Dict[int, object],
    world_poses: Dict[int, np.ndarray],
    target_kid: int,
    pts_w: np.ndarray,
    conf_v: np.ndarray,
) -> np.ndarray:
    """360-degree spherical free-space multi-view consistency filter (removes double-wall ghosts)."""
    n = len(pts_w)
    if n == 0 or len(kf_ids) < 2:
        return np.ones(n, dtype=bool)

    t_pos = world_poses[target_kid][:3, 3]
    from .locality import visibility_radius
    centers = np.stack([world_poses[k][:3, 3] for k in kf_ids])
    depth = np.linalg.norm(pts_w[::64] - t_pos, axis=1)
    radius = visibility_radius(centers, kf_ids.index(target_kid), np.median(depth))
    others = [kf_ids[i] for i in np.flatnonzero(np.linalg.norm(centers - t_pos, axis=1) <= radius)
              if kf_ids[i] != target_kid]
    # Pick up to 4 spatially closest + 4 temporally separated views for cross-pass de-ghosting
    others_sp = sorted(others, key=lambda k: float(np.linalg.norm(world_poses[k][:3, 3] - t_pos)))[:4]
    others_tm = sorted(others, key=lambda k: -abs(k - target_kid))
    chosen = list(others_sp)
    for k in others_tm:
        if len(chosen) >= 8:
            break
        if k not in chosen:
            chosen.append(k)
    if not chosen:
        return np.ones(n, dtype=bool)

    support = np.zeros(n, dtype=np.int16)
    free_hits = np.zeros(n, dtype=np.int16)

    for nk in chosen:
        nkf = keyframes[nk]
        with nkf.lock:
            pm_n = nkf.pointmap.numpy()
            cf_n = nkf.confidence.numpy()
        hn, wn = pm_n.shape[:2]
        r_map = np.linalg.norm(pm_n, axis=-1)
        s_n, R_n, t_n = sim3_to_sRt(world_poses[nk])
        # World points in neighbor's camera metric frame
        pc = (pts_w - t_n[None, :]) @ R_n
        u, v, r_q = world_to_equirect(pc, hn, wn)
        ui = np.clip(np.floor(u).astype(np.int32), 0, wn - 1)
        vi = np.clip(np.floor(v).astype(np.int32), 0, hn - 1)
        r_obs = r_map[vi, ui] * float(s_n)
        c_obs = cf_n[vi, ui]
        obs_ok = np.isfinite(r_obs) & (r_obs > 0.08) & (c_obs >= 0.15) & (r_q > 0.08)
        if not np.any(obs_ok):
            continue
        rel_diff = np.abs(r_q - r_obs) / np.maximum(np.minimum(r_q, r_obs), 0.1)
        support += (obs_ok & (rel_diff <= 0.045)).astype(np.int16)
        # Neighbor ray passes cleanly PAST this point by >12% -> strong evidence point is a floating ghost!
        free_hits += (obs_ok & (r_q < r_obs * 0.88) & ((r_obs - r_q) > 0.06)).astype(np.int16)

    # Drop points contradicted by >=2 views of empty space with less physical support
    keep = ~((free_hits >= 2) & (free_hits > support))
    if int(keep.sum()) < max(64, n // 5):
        return np.ones(n, dtype=bool)
    return keep


def _sample_pano_preview(
    kf,
    pose_world: np.ndarray,
    max_pts: int = 3500,
) -> Tuple[List[float], List[int]]:
    """Sample crisp, uniformly distributed 360-degree spherical preview points for live UI streaming."""
    with kf.lock:
        pm = kf.pointmap.numpy()
        cf = kf.confidence.numpy()
    h, w = pm.shape[:2]
    stride = max(2, int(round(math.sqrt(max(float(h * w), 1.0) / float(max_pts * 1.4)))))
    pm_s = pm[::stride, ::stride]
    cf_s = cf[::stride, ::stride]
    rgb_s = (
        kf.image_rgb_01[:, ::stride, ::stride].permute(1, 2, 0).numpy() * 255.0
    ).clip(0, 255).astype(np.uint8)
    r_s = np.linalg.norm(pm_s, axis=-1)
    mask = np.isfinite(pm_s).all(axis=-1) & (r_s > 0.05) & (cf_s >= 0.15)
    if not np.any(mask):
        return [], []
    pts_w = (pm_s[mask] @ pose_world[:3, :3].T) + pose_world[:3, 3]
    rgb_m = rgb_s[mask]
    pts_w, rgb_m = sample_cloud_uniformly(pts_w, rgb_m, max_pts)
    return np.round(pts_w, 3).astype(np.float32).reshape(-1).tolist(), rgb_m.reshape(-1).tolist()


def run_panorama(
    pipeline,
    input_info: SurveyInputInfo,
    progress_dispatcher,
    preview_enabled: bool,
):
    """Execute full end-to-end 360-degree equirectangular reconstruction with PanoVGGT."""
    from .pipeline import (
        KeyframeRecord,
        PipelineProgress,
        PipelineResult,
        _frame_to_tensor,
        _iter_input_frames,
        _pose_to_mat12,
    )

    t0 = time.perf_counter()
    cfg = pipeline.cfg

    def _emit(prog: PipelineProgress, rgb_u8: Optional[np.ndarray] = None) -> None:
        progress_dispatcher.emit(prog, rgb_u8=rgb_u8, cloud_task=None)

    _emit(PipelineProgress(
        stage="loading", frame_idx=0, total_frames=0, fps=0.0,
        vram_mb=pipeline._vram_mb(), keyframe_count=0, active_cache_size=0,
        map_reuse_count=0, loop_closure_count=0, tracking_status="INIT",
        message="正在加载 PanoVGGT 360° 全景几何模型（MIT）...",
    ))

    # 1. Decode input frames & strictly validate 2:1 equirectangular aspect ratio
    decode_meta: dict = {}
    total_est, image_size, frame_iter = _iter_input_frames(
        input_info, cfg, decode_settings=decode_meta,
    )
    h_img, w_img = image_size
    dirs = spherical_directions(h_img, w_img)

    # 2. Load or reuse PanoVGGT backbone
    borrowed_backbone = pipeline.backbone is not None
    if pipeline.backbone is None:
        pipeline.backbone = create_backbone(
            model_id="panovggt",
            device=pipeline.device,
            dtype_name=cfg.dtype,
            hf_endpoint=cfg.hf_endpoint,
            allow_noncommercial=True,  # PanoVGGT is MIT licensed (GPL-3.0 compatible)
            enable_loop_vggt=cfg.enable_loop_vggt,
            loop_vggt_k=cfg.loop_vggt_k,
        )
    elif hasattr(pipeline.backbone, "set_loop_config"):
        from .backbones.loop_vggt import resolve_loop_config
        pipeline.backbone.set_loop_config(
            resolve_loop_config("panovggt", cfg.enable_loop_vggt, cfg.loop_vggt_k)
        )
    backbone = pipeline.backbone
    lcfg = getattr(backbone, "loop_config", None)
    if lcfg is not None and getattr(lcfg, "active", False) and "Loop" not in pipeline.device_label:
        pipeline.device_label = f"{pipeline.device_label} · Loop K={lcfg.stages}"

    win_size, overlap = _choose_window_size(cfg, pipeline.device, image_size)
    cfg.k = win_size

    # Collect sampled frames (panoramic scans use target_fps stride; keep bounded RGB buffer on CPU)
    frame_plan = decode_meta.get("plan")
    sampled_frames: List[Tuple[int, float, np.ndarray, Optional[int]]] = []
    try:
        for f_idx, t_ms, rgb_u8 in frame_iter:
            if pipeline._cancel_requested:
                break
            src_idx = frame_plan.source_index(f_idx) if frame_plan is not None else f_idx
            sampled_frames.append((f_idx, t_ms, rgb_u8, src_idx))
    finally:
        if hasattr(frame_iter, "close"):
            frame_iter.close()

    if not sampled_frames:
        raise RuntimeError("未能从全景输入中解码出有效帧，请检查文件完整性。")

    total_frames = len(sampled_frames)
    keyframes: Dict[int, KeyframeRecord] = {}
    kf_depths: Dict[int, np.ndarray] = {}
    kf_confs: Dict[int, np.ndarray] = {}
    world_poses: Dict[int, np.ndarray] = {}
    all_kf_ids: List[int] = []
    frame_timestamps_ms: List[float] = []
    frame_poses_world: List[np.ndarray] = []
    pose_graph = Sim3PoseGraph(huber_delta=cfg.huber_delta)

    t_infer_start = time.perf_counter()
    processed = 0
    cursor = 0

    try:
        while cursor < total_frames:
            if pipeline._cancel_requested:
                break
            if not pipeline._pause_event.is_set():
                _emit(PipelineProgress(
                    stage="paused", frame_idx=processed, total_frames=total_frames,
                    fps=processed / max(time.perf_counter() - t_infer_start, 1e-4),
                    vram_mb=pipeline._vram_mb(), keyframe_count=len(all_kf_ids),
                    active_cache_size=win_size, map_reuse_count=0, loop_closure_count=0,
                    tracking_status="PAUSED", is_paused=True, cache_limit=win_size,
                    message=f"已暂停全景重建（已完成 {processed}/{total_frames} 帧），点击继续恢复。",
                ))
                pipeline._pause_event.wait()
            if pipeline._cancel_requested:
                break

            if cursor == 0:
                ov_indices: List[int] = []
                win_start = 0
                win_end = min(total_frames, win_size)
            else:
                eff_ov = min(overlap, len(all_kf_ids), max(1, win_size - 1))
                win_start = max(0, cursor - eff_ov)
                ov_indices = list(range(win_start, cursor))
                win_end = min(total_frames, win_start + win_size)

            batch_items = sampled_frames[win_start:win_end]
            batch_rgbs = [item[2] for item in batch_items]

            # Single-frame panorama fallback: duplicate once if needed so camera head gets stable pair
            if len(batch_rgbs) == 1:
                poses_w, depths_w, used_n = _predict_with_oom_backoff(
                    backbone, [batch_rgbs[0], batch_rgbs[0]], pipeline.device, max_window=2,
                )
                poses_w = poses_w[:1]
                depths_w = depths_w[:1]
                used_n = 1
            else:
                poses_w, depths_w, used_n = _predict_with_oom_backoff(
                    backbone, batch_rgbs, pipeline.device, max_window=win_size,
                )
                if used_n < len(batch_rgbs):
                    # Backed off due to VRAM: adjust effective window for subsequent steps too
                    win_size = max(2, used_n)
                    overlap = min(overlap, max(1, win_size - 1))
                    cfg.k = win_size
                    batch_items = batch_items[:used_n]
                    batch_rgbs = batch_rgbs[:used_n]
                    if cursor > 0 and len(ov_indices) >= used_n:
                        # Guarantee forward progress of at least 1 new frame
                        ov_indices = ov_indices[-(used_n - 1) :]
                        win_start = ov_indices[0]
                        batch_items = sampled_frames[win_start : win_start + used_n]
                        batch_rgbs = [item[2] for item in batch_items]
                        poses_w, depths_w, used_n = _predict_with_oom_backoff(
                            backbone, batch_rgbs, pipeline.device, max_window=used_n,
                        )

            # Normalize first window so frame 0 sits cleanly at world origin I_4
            if not all_kf_ids:
                T_world_win = sim3_inv(poses_w[0])
                align_err = 0.0
            else:
                n_ov = len(ov_indices)
                ov_kids = [all_kf_ids[idx_o] for idx_o in ov_indices]
                T_world_win, align_err = _align_window_sim3(
                    ov_world_poses=[world_poses[k] for k in ov_kids],
                    ov_old_depths=[kf_depths[k] for k in ov_kids],
                    ov_old_confs=[kf_confs[k] for k in ov_kids],
                    ov_win_poses=[poses_w[j] for j in range(n_ov)],
                    ov_win_depths=[depths_w[j] for j in range(n_ov)],
                    dirs=dirs,
                )

            wid = pose_graph.allocate_inference_id()
            win_kids: List[int] = []
            s_ww, _, _ = sim3_to_sRt(T_world_win)

            for j in range(used_n):
                global_i = win_start + j
                f_idx, t_ms, rgb_u8, src_idx = batch_items[j]
                pose_world = T_world_win @ poses_w[j]
                d_j = depths_w[j].astype(np.float32)
                valid_j, conf_j = _pano_depth_reliability(d_j)
                d_clean = np.where(valid_j, d_j, 0.0).astype(np.float32)

                if global_i < len(all_kf_ids):
                    # Overlap keyframe: blend radial depth consistently into existing spherical keyframe
                    kid = all_kf_ids[global_i]
                    win_kids.append(kid)
                    s_old, _, _ = sim3_to_sRt(world_poses[kid])
                    s_rel = s_ww / max(s_old, 1e-6)
                    old_d = kf_depths[kid]
                    old_c = kf_confs[kid]
                    d_scaled = d_clean * float(s_rel)
                    agree = (
                        (old_d > 0.05) & (d_scaled > 0.05)
                        & (np.abs(d_scaled - old_d) <= 0.20 * np.maximum(old_d, 1e-4))
                    )
                    fill = (old_d <= 0.05) & (d_scaled > 0.05)
                    new_d = old_d.copy()
                    new_c = old_c.copy()
                    if np.any(agree):
                        w_sum = old_c[agree] + conf_j[agree]
                        new_d[agree] = (old_c[agree] * old_d[agree] + conf_j[agree] * d_scaled[agree]) / np.maximum(w_sum, 1e-6)
                        new_c[agree] = np.minimum(1.0, 0.5 * (old_c[agree] + conf_j[agree]) + 0.1)
                    if np.any(fill):
                        new_d[fill] = d_scaled[fill]
                        new_c[fill] = conf_j[fill]
                    kf_depths[kid] = new_d
                    kf_confs[kid] = new_c
                    pm_upd = dirs * new_d[..., None]
                    kf_rec = keyframes[kid]
                    with kf_rec.lock:
                        kf_rec.pointmap = torch.from_numpy(pm_upd)
                        kf_rec.confidence = torch.from_numpy(new_c)
                        kf_rec.weight_sum = kf_rec.weight_sum + torch.from_numpy(conf_j)
                        obs_np = kf_rec.obs_count.numpy()
                        obs_np[agree | fill] = np.minimum(obs_np[agree | fill].astype(np.int32) + 1, 32000).astype(np.int16)
                        kf_rec.obs_count = torch.from_numpy(obs_np)
                else:
                    # Brand-new panoramic keyframe!
                    kid = len(all_kf_ids)
                    win_kids.append(kid)
                    all_kf_ids.append(kid)
                    world_poses[kid] = pose_world.copy()
                    kf_depths[kid] = d_clean
                    kf_confs[kid] = conf_j
                    pm_cam = dirs * d_clean[..., None]
                    kf = KeyframeRecord(
                        kf_id=kid,
                        frame_idx=f_idx,
                        timestamp_ms=t_ms,
                        image_rgb_01=_frame_to_tensor(rgb_u8),
                        pointmap=torch.from_numpy(pm_cam),
                        confidence=torch.from_numpy(conf_j),
                        weight_sum=torch.from_numpy(conf_j.copy()),
                        obs_count=torch.ones((h_img, w_img), dtype=torch.int16),
                        intrinsic=None,
                        descriptor=torch.zeros(1, dtype=torch.float32),
                        source_frame_idx=src_idx,
                    )
                    keyframes[kid] = kf
                    pose_graph.add_keyframe(kid, pose_world)
                    frame_timestamps_ms.append(t_ms)
                    frame_poses_world.append(pose_world.copy())
                    processed += 1

                    # Emit live incremental 360-degree point cloud + synced panorama thumbnail
                    if preview_enabled:
                        px, pr = _sample_pano_preview(kf, pose_world, max_pts=3500)
                        elapsed = max(time.perf_counter() - t_infer_start, 1e-4)
                        fps = processed / elapsed
                        _emit(
                            PipelineProgress(
                                stage="mapping",
                                frame_idx=processed,
                                total_frames=total_frames,
                                fps=fps,
                                vram_mb=pipeline._vram_mb(),
                                keyframe_count=len(all_kf_ids),
                                active_cache_size=used_n,
                                map_reuse_count=0,
                                loop_closure_count=0,
                                tracking_status="LOCAL_MAP" if cursor > 0 else "INIT",
                                message=(
                                    f"PanoVGGT 360° 全景重建：帧 {processed}/{total_frames}"
                                    f" · 窗长 {used_n} · 球面重叠误差 {align_err:.3f}"
                                ),
                                latest_pose=pose_world[:3, 3].tolist(),
                                keyframe_pose=pose_world[:3, 3].tolist(),
                                latest_pose_mat=_pose_to_mat12(pose_world),
                                # Rectilinear forward view of the middle 90° of the panorama.
                                preview_focal=[0.5, 1.0],
                                keyframe_pose_mat=_pose_to_mat12(pose_world),
                                point_batch_xyz=px,
                                point_batch_rgb=pr,
                                cache_limit=win_size,
                            ),
                            rgb_u8=rgb_u8,
                        )

            # Register intra-window relative Sim(3) edges in pose graph with exact window-scale gamma
            # so (S_i D(gamma_wi))^{-1} S_j D(gamma_wj) matches SE(3) Z_ij with zero scale bias!
            for a_i in range(len(win_kids) - 1):
                k1, k2 = win_kids[a_i], win_kids[a_i + 1]
                s_k1 = sim3_to_sRt(world_poses[k1])[0]
                s_k2 = sim3_to_sRt(world_poses[k2])[0]
                g1 = float(s_ww / max(s_k1, 1e-6))
                g2 = float(s_ww / max(s_k2, 1e-6))
                Z_12 = sim3_inv(poses_w[a_i]) @ poses_w[a_i + 1]
                pose_graph.add_edge(Sim3FactorEdge(
                    i=k1, j=k2, inference_id=wid, Z_ij=Z_12, gamma_wi=g1, gamma_wj=g2,
                ))
            if len(win_kids) >= 3:
                k0, klast = win_kids[0], win_kids[-1]
                s_k0 = sim3_to_sRt(world_poses[k0])[0]
                s_kl = sim3_to_sRt(world_poses[klast])[0]
                g0 = float(s_ww / max(s_k0, 1e-6))
                gl = float(s_ww / max(s_kl, 1e-6))
                Z_span = sim3_inv(poses_w[0]) @ poses_w[len(win_kids) - 1]
                pose_graph.add_edge(Sim3FactorEdge(
                    i=k0, j=klast, inference_id=wid, Z_ij=Z_span, gamma_wi=g0, gamma_wj=gl, weight=0.6,
                ))

            next_cursor = win_start + used_n
            if next_cursor <= cursor:
                next_cursor = cursor + 1
            cursor = next_cursor

            if pipeline.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        if not borrowed_backbone:
            pipeline.backbone = None
        if pipeline.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    t_slam_end = time.perf_counter()

    # 3. Optional IMU Gravity Prior + Pose Graph Smoothing
    imu_attitude = ImuAttitudeModel(
        input_info.telemetry, high_rate_imu=input_info.high_rate_imu, manifest=input_info.manifest
    )
    if imu_attitude.has_data and len(all_kf_ids) >= 4:
        cal_ids = all_kf_ids[: min(len(all_kf_ids), 16)]
        if imu_attitude.calibrate(
            [keyframes[k].timestamp_ms for k in cal_ids],
            [sim3_to_sRt(world_poses[k])[1] for k in cal_ids],
        ):
            g_w = imu_attitude.g_world.copy()
            for k in all_kf_ids[1:]:
                g_c = imu_attitude.query_cam_gravity(keyframes[k].timestamp_ms)
                if g_c is not None:
                    pose_graph.add_gravity_prior(k, g_c, g_w, weight=3.5)

    if len(all_kf_ids) >= 3 and pose_graph.pending_updates > 0 and not pipeline._cancel_requested:
        _emit(PipelineProgress(
            stage="optimizing", frame_idx=processed, total_frames=total_frames,
            fps=processed / max(t_slam_end - t_infer_start, 1e-4),
            vram_mb=pipeline._vram_mb(), keyframe_count=len(all_kf_ids),
            active_cache_size=win_size, map_reuse_count=0, loop_closure_count=0,
            tracking_status="TRACKING", message="正在执行全景位姿图平滑优化...", cache_limit=win_size,
        ))
        backup = {k: v.copy() for k, v in pose_graph.poses.items()}
        pose_graph.optimize(max_iters=10)
        ok_pgo = True
        for kid, opt_pose in pose_graph.poses.items():
            if not np.isfinite(opt_pose).all():
                ok_pgo = False
                break
            s_o, _, _ = sim3_to_sRt(backup[kid])
            s_n, _, _ = sim3_to_sRt(opt_pose)
            if not (0.65 <= s_n / max(s_o, 1e-6) <= 1.55):
                ok_pgo = False
                break
        if ok_pgo:
            for kid, opt_pose in pose_graph.poses.items():
                world_poses[kid] = opt_pose.copy()
            frame_poses_world = [world_poses[k].copy() for k in all_kf_ids]

    # 4. GeoRelief GNSS + Barometer ENU/WGS84 Alignment (when telemetry exists)
    if cfg.enable_georef and input_info.telemetry and len(all_kf_ids) >= 4:
        _emit(PipelineProgress(
            stage="georef", frame_idx=processed, total_frames=total_frames,
            fps=processed / max(time.perf_counter() - t_infer_start, 1e-4),
            vram_mb=pipeline._vram_mb(), keyframe_count=len(all_kf_ids),
            active_cache_size=win_size, map_reuse_count=0, loop_closure_count=0,
            tracking_status="TRACKING", message="正在与 GeoRelief GNSS/气压遥测进行地理配准...",
            cache_limit=win_size,
        ))
        imu_dt = imu_attitude._tel_query_time(0.0) if imu_attitude.calibrated else 0.0
        georef = align_slam_to_georelief_enu(
            kf_timestamps_ms={k: keyframes[k].timestamp_ms for k in all_kf_ids},
            kf_poses_slam=world_poses,
            telemetry=input_info.telemetry,
            origin_lat=input_info.origin_lat,
            origin_lon=input_info.origin_lon,
            time_offset_ms=imu_dt,
        )
    else:
        georef = GeorefAlignmentResult(
            aligned=False,
            T_enu_slam=np.eye(4, dtype=np.float64),
            scale_m_per_unit=1.0,
            rmse_m=0.0,
            inlier_count=0,
            total_pairs=0,
            origin_lat=input_info.origin_lat,
            origin_lon=input_info.origin_lon,
            message="360° 全景视觉局部坐标系（PanoVGGT）",
        )

    if georef.aligned:
        T_geo = georef.T_enu_slam
        for kid in list(world_poses.keys()):
            world_poses[kid] = T_geo @ world_poses[kid]
        frame_poses_world = [T_geo @ T for T in frame_poses_world]

    # 5. Fuse & Clean 360-degree Spherical Dense Point Cloud (with Spherical Multi-View De-Ghosting)
    _emit(PipelineProgress(
        stage="postprocess", frame_idx=processed, total_frames=total_frames,
        fps=processed / max(time.perf_counter() - t_infer_start, 1e-4),
        vram_mb=pipeline._vram_mb(), keyframe_count=len(all_kf_ids),
        active_cache_size=win_size, map_reuse_count=0, loop_closure_count=0,
        tracking_status="TRACKING", message="正在执行 360° 球面多视角去重影并融合稠密点云...",
        cache_limit=win_size,
    ))

    stride_fuse = 1 if len(all_kf_ids) <= 48 else 2
    raw_point_count = 0
    valid_point_count = 0
    all_xyz: List[np.ndarray] = []
    all_rgb: List[np.ndarray] = []

    for kid in all_kf_ids:
        kf = keyframes[kid]
        T_w = world_poses[kid]
        pm_full = kf.pointmap.numpy()
        r_full = np.linalg.norm(pm_full, axis=-1)
        raw_point_count += int(np.count_nonzero(np.isfinite(pm_full).all(axis=-1) & (r_full > 1e-4)))

        pm_s = pm_full[::stride_fuse, ::stride_fuse]
        cf_s = kf.confidence.numpy()[::stride_fuse, ::stride_fuse]
        rgb_s = (
            kf.image_rgb_01[:, ::stride_fuse, ::stride_fuse].permute(1, 2, 0).numpy() * 255.0
        ).clip(0, 255).astype(np.uint8)
        r_s = r_full[::stride_fuse, ::stride_fuse]
        valid = np.isfinite(pm_s).all(axis=-1) & (r_s > 0.05) & (cf_s >= 0.15)
        if not np.any(valid):
            continue
        pts_w = (pm_s[valid].astype(np.float64) @ T_w[:3, :3].T) + T_w[:3, 3]
        rgb_v = rgb_s[valid]
        cf_v = cf_s[valid]
        valid_point_count += len(pts_w)
        if len(all_kf_ids) >= 2:
            keep = _filter_pano_multiview(all_kf_ids, keyframes, world_poses, kid, pts_w, cf_v)
            pts_w = pts_w[keep]
            rgb_v = rgb_v[keep]
        if len(pts_w) > 0:
            all_xyz.append(pts_w.astype(np.float32))
            all_rgb.append(rgb_v)

    if all_xyz:
        raw_xyz = np.concatenate(all_xyz, axis=0)
        raw_rgb = np.concatenate(all_rgb, axis=0)
        if pipeline.device.type == "cuda" and torch.cuda.is_available():
            pts_clean, rgb_clean = clean_point_cloud_gpu(
                torch.from_numpy(raw_xyz).to(pipeline.device),
                torch.from_numpy(raw_rgb).to(pipeline.device),
                max_points=1_200_000,
            )
            torch.cuda.empty_cache()
        else:
            pts_clean, rgb_clean = clean_point_cloud(raw_xyz, raw_rgb, max_points=1_200_000)
    else:
        pts_clean = np.zeros((0, 3), dtype=np.float32)
        rgb_clean = np.zeros((0, 3), dtype=np.uint8)

    dem = build_dem_from_pointcloud(
        pts_clean,
        cell_size=cfg.dem_cell_size_m,
        z_axis=2 if georef.aligned else 1,
    )

    total_elapsed = max(time.perf_counter() - t0, 1e-4)
    avg_fps = processed / max(t_slam_end - t_infer_start, 1e-4)
    final_stage = "cancelled" if pipeline._cancel_requested else "done"
    _emit(PipelineProgress(
        stage=final_stage, frame_idx=processed, total_frames=total_frames,
        fps=avg_fps, vram_mb=pipeline._vram_mb(), keyframe_count=len(all_kf_ids),
        active_cache_size=win_size, map_reuse_count=0, loop_closure_count=0,
        tracking_status="TRACKING", cache_limit=win_size,
        message=f"PanoVGGT 360° 重建完成：{len(pts_clean):,} 点 · {len(all_kf_ids)} 全景帧 · {georef.message}",
    ))

    eff_rot = int(decode_meta.get(
        "rotation",
        ((input_info.video_rotation_override_deg or 0) + int(getattr(cfg, "video_rotation_deg", 0) or 0)) % 360
        if input_info.video_rotation_override_deg is not None
        else (int(getattr(cfg, "video_rotation_deg", 0) or 0) % 360),
    ))
    eff_fps = float(input_info.video_fps or 30.0)
    if eff_fps <= 0.1 or eff_fps > 240.0:
        eff_fps = 30.0
    eff_stride = int(decode_meta.get("stride", max(1, int(round(eff_fps / cfg.target_fps))) if cfg.target_fps > 0 else 1))

    return PipelineResult(
        session_name=input_info.session_name,
        image_size=image_size,
        total_frames_processed=processed,
        elapsed_sec=total_elapsed,
        avg_fps=avg_fps,
        keyframe_count=len(all_kf_ids),
        map_reuse_count=0,
        loop_closure_count=0,
        keyframes=keyframes,
        keyframe_poses_world=world_poses,
        frame_timestamps_ms=frame_timestamps_ms,
        frame_poses_world=frame_poses_world,
        georef=georef,
        points_xyz=pts_clean,
        colors_rgb=rgb_clean,
        dem=dem,
        compute_device=pipeline.device_label,
        source_video_path=input_info.video_path,
        source_image_paths=list(input_info.image_paths) if input_info.image_paths else None,
        effective_video_rotation_deg=eff_rot,
        video_frame_times_ms=list(input_info.video_frame_times_ms) if input_info.video_frame_times_ms else None,
        video_stride=eff_stride,
        video_auto_orientation=bool(decode_meta.get("auto", True)),
        survey_points_enu=[
            [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]
            for p in input_info.survey_points_enu
        ] if georef.aligned else [],
        projection="equirectangular",
        raw_point_count=raw_point_count,
        valid_point_count=valid_point_count,
        cache_limit=win_size,
    )
