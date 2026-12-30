# SPDX-License-Identifier: GPL-3.0-or-later
"""
Full KV-SLAM Real-Time Monocular Dense SLAM Pipeline (arXiv:2612.00050v1)
integrated with GeoRelief GNSS/Baro georeferencing and 8 GB VRAM CPU offloading.
"""

from __future__ import annotations

import base64
import copy
from collections import deque
import math
import queue
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .backbones import GeometryBackbone, KVCache, create_backbone
from .cache_window import CacheWindow
from .compute import resolve_compute_device, is_hip
from .reprojection import refine_poses
from .config import KVSlamConfig
from .geometry import (
    compute_match_stride,
    is_nearly_collinear,
    iterative_pointmap_match,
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
    video_pixel_aspect,
)
from .loop_closure import LoopClosureDetector
from .pose_graph import Sim3FactorEdge, Sim3PoseGraph
from .multiview import MultiViewFilter
from .frame_plan import VideoFramePlan
from .postprocess import (
    DemGridResult, build_dem_from_pointcloud, raw_depth_mask,
    sample_cloud_uniformly,
)
from .locality import local_candidates, local_radius, near_pose, plausible_recovery
from .selector import (
    evaluate_geometric_support,
    evaluate_geometric_support_batch,
    select_historical_support_views,
)


@dataclass
class KeyframeRecord:
    kf_id: int
    frame_idx: int
    timestamp_ms: float
    image_rgb_01: torch.Tensor          # CPU float32 (3, H, W)
    pointmap: torch.Tensor              # CPU float32 (H, W, 3) camera-frame
    confidence: torch.Tensor            # CPU float32 (H, W) mean accepted confidence w_i
    weight_sum: torch.Tensor            # CPU float32 (H, W) accumulated W_i (Eq. 7)
    obs_count: torch.Tensor             # CPU int16 (H, W) number of fused observations
    intrinsic: Optional[np.ndarray]     # (3, 3) or None
    descriptor: torch.Tensor            # CPU float32 (D,)
    match_pts_dev: Optional[torch.Tensor] = None   # Pre-strided GPU float16/32 (Hs, Ws, 3) (~80KB)
    match_conf_dev: Optional[torch.Tensor] = None  # Pre-strided GPU float16/32 (Hs, Ws)
    pending_match_cpu: Optional[Tuple[torch.Tensor, torch.Tensor]] = None  # Produced by CPU async fusion worker
    source_frame_idx: Optional[int] = None  # Native video frame, even inside a full-rate replay.
    dense_extra_frames: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


@dataclass
class PipelineProgress:
    stage: str                          # loading | tracking | mapping | optimizing | georef | postprocess | done | cancelled | error
    frame_idx: int
    total_frames: int
    fps: float
    vram_mb: float
    keyframe_count: int
    active_cache_size: int
    map_reuse_count: int
    loop_closure_count: int
    tracking_status: str                # INIT | TRACKING | MAP_REUSE | LOCAL_MAP | LOST
    message: str = ""
    compute_device: str = ""
    latest_pose: Optional[List[float]] = None     # [x, y, z]
    keyframe_pose: Optional[List[float]] = None   # [x, y, z] when a new keyframe is committed
    latest_pose_mat: Optional[List[float]] = None # 12-float orthonormal c2w [r00..tx, r10..ty, r20..tz]
    # fx/width and fy/height for the preview frame, independent of JPEG scaling.
    preview_focal: Optional[List[float]] = None
    keyframe_pose_mat: Optional[List[float]] = None
    point_batch_xyz: Optional[List[float]] = None # flattened [x,y,z,...] for incremental 3D view
    point_batch_rgb: Optional[List[int]] = None   # flattened [r,g,b,...]
    replace_cloud: bool = False                   # Atomic preview refresh after pose or depth updates
    all_keyframes: Optional[List[List[float]]] = None
    all_keyframe_mats: Optional[List[List[float]]] = None
    all_trajectory: Optional[List[List[float]]] = None
    preview_frame_jpeg_b64: Optional[str] = None  # Synchronized live input video frame (KV-SLAM paper split view)
    is_paused: bool = False
    cache_limit: int = 0
    dense_extra_frames: int = 0
    checkpoints: Optional[List[dict]] = None      # [{kf_id, index, frame_idx, time_s}, ...] for manual rewind


@dataclass
class PipelineResult:
    session_name: str
    image_size: Tuple[int, int]
    total_frames_processed: int
    elapsed_sec: float
    avg_fps: float
    keyframe_count: int
    map_reuse_count: int
    loop_closure_count: int
    keyframes: Dict[int, KeyframeRecord]
    keyframe_poses_world: Dict[int, np.ndarray]   # Aligned (ENU if georef.aligned else visual world)
    frame_timestamps_ms: List[float]
    frame_poses_world: List[np.ndarray]
    georef: GeorefAlignmentResult
    points_xyz: np.ndarray              # (N, 3) float32
    colors_rgb: np.ndarray              # (N, 3) uint8
    dem: Optional[DemGridResult] = None
    baked_mesh: Optional[object] = None # BakedMeshResult once auto-baked or manually baked
    compute_device: str = ""
    source_video_path: Optional[str] = None
    source_image_paths: Optional[List[str]] = None
    effective_video_rotation_deg: int = 0
    video_frame_times_ms: Optional[List[float]] = None
    video_stride: int = 1
    video_auto_orientation: bool = True
    survey_points_enu: List[List[float]] = field(default_factory=list)
    rejected_outlier_count: int = 0
    rollback_count: int = 0
    reloc_count: int = 0
    projection: str = "pinhole"
    refinement_stats: dict = field(default_factory=dict)
    raw_point_count: int = 0
    valid_point_count: int = 0
    cache_limit: int = 0
    dense_extra_frames: int = 0


def _sync_frame_poses(all_kf_ids, keyframes, world_poses, frame_timestamps_ms, frame_poses_world, tail_anchor):
    """Interpolate optimized keyframes and carry their correction into the tracking tail."""
    kf_sorted = sorted(all_kf_ids, key=lambda k: keyframes[k].timestamp_ms)
    kf_ts = np.array([keyframes[k].timestamp_ms for k in kf_sorted], dtype=np.float64)
    tail_id = kf_sorted[-1]
    tail_correction = world_poses[tail_id] @ sim3_inv(tail_anchor)
    synced_frames: List[np.ndarray] = []
    for f_t, f_pose in zip(frame_timestamps_ms, frame_poses_world):
        pos_i = int(np.searchsorted(kf_ts, f_t))
        if pos_i <= 0:
            synced_frames.append(world_poses[kf_sorted[0]].copy())
        elif pos_i >= len(kf_sorted):
            # Preserve the tracked motion relative to the corrected final keyframe.
            # Do not snap a long valid tail back to its start on reaching a fixed radius.
            corrected = tail_correction @ f_pose
            previous = synced_frames[-1] if synced_frames else world_poses[tail_id]
            if not near_pose(corrected, previous, 0.35):
                corrected = previous.copy()
            synced_frames.append(corrected)
        else:
            k0, k1 = kf_sorted[pos_i - 1], kf_sorted[pos_i]
            t0_k, t1_k = float(kf_ts[pos_i - 1]), float(kf_ts[pos_i])
            a = float(np.clip((f_t - t0_k) / max(t1_k - t0_k, 1e-6), 0.0, 1.0))
            s0, R0, p0 = sim3_to_sRt(world_poses[k0])
            s1, R1, p1 = sim3_to_sRt(world_poses[k1])
            s_i = s0 * ((s1 / max(s0, 1e-6)) ** a)
            R_i = R0 @ so3_exp(a * so3_log(R0.T @ R1))
            p_i = (1.0 - a) * p0 + a * p1
            synced_frames.append(sim3_from_sRt(s_i, R_i, p_i))
    return synced_frames


def _pgo_update_is_continuous(before, after, ids, *, loop: bool) -> bool:
    """Reject discontinuities at the pinned window boundary as well as unstable Sim(3) scales."""
    if before.keys() != after.keys() or any(k not in before for k in ids):
        return False
    for kid, updated in after.items():
        if not np.isfinite(updated).all():
            return False
        s_old, _, t_old = sim3_to_sRt(before[kid])
        s_new, _, t_new = sim3_to_sRt(updated)
        if not 0.65 <= s_new / max(s_old, 1e-6) <= 1.55:
            return False
        if not loop and np.linalg.norm(t_new - t_old) > 0.65:
            return False
    if len(ids) < 2:
        return True
    old_step = np.diff(np.array([before[k][:3, 3] for k in ids]), axis=0)
    new_step = np.diff(np.array([after[k][:3, 3] for k in ids]), axis=0)
    old_len = np.linalg.norm(old_step, axis=1)
    # Allow a coherent drift correction, including large global loop translations.
    # A single jump must not be hidden by small absolute per-pose displacements.
    typical = max(float(np.median(old_len)), 1e-4)
    limit = old_len * (2.0 if loop else 1.6) + 1.25 * typical
    return bool(np.all(np.linalg.norm(new_step, axis=1) <= limit))


def _fused_intrinsic(pointmap, intrinsic):
    """Recover effective focal lengths after averaging pointmaps with different intrinsics.

    Keep the original principal point. Only accept a coherent, well-supported
    pinhole fit that measurably improves the fused map's reprojection.
    """
    if intrinsic is None or not np.isfinite(intrinsic).all():
        return intrinsic
    K = np.array(intrinsic, dtype=np.float64, copy=True)
    h, w = pointmap.shape[:2]
    stride = max(1, min(h, w) // 60)
    pm = pointmap[::stride, ::stride]
    v, u = np.indices(pm.shape[:2]) * stride + 0.5
    valid = np.isfinite(pm).all(axis=2) & (pm[..., 2] > 0.05)
    for axis, pix, size in ((0, u, w), (1, v, h)):
        offset = pix - K[axis, 2]
        use = valid & (np.abs(offset) > 0.1 * size) & (np.abs(pm[..., axis]) > 1e-6)
        if np.count_nonzero(use) < 100 or K[axis, axis] <= 0:
            continue
        rays = pm[..., axis][use] / pm[..., 2][use]
        estimate = np.median(offset[use] / rays)
        if not 0.85 <= estimate / K[axis, axis] <= 1.15:
            continue
        old = np.median(np.abs(K[axis, axis] * rays - offset[use]))
        new = np.median(np.abs(estimate * rays - offset[use]))
        if new < 0.5 and new + 0.1 < old * 0.5:
            K[axis, axis] = estimate
    return K


def _height_agrees(visual_m: float, measured_m: float) -> bool:
    """A conflicting absolute altitude must not pull a local window off the visual map."""
    return abs(visual_m - measured_m) <= max(0.55, 0.4 * max(abs(visual_m), abs(measured_m)))


def _pose_to_mat12(T: np.ndarray) -> List[float]:
    """Serialize Sim(3)/SE(3) c2w pose into compact orthonormal 12-float [r00,r01,r02,tx, r10..ty, r20..tz]."""
    _, R, t = sim3_to_sRt(T)
    return [
        round(float(R[0, 0]), 5), round(float(R[0, 1]), 5), round(float(R[0, 2]), 5), round(float(t[0]), 4),
        round(float(R[1, 0]), 5), round(float(R[1, 1]), 5), round(float(R[1, 2]), 5), round(float(t[1]), 4),
        round(float(R[2, 0]), 5), round(float(R[2, 1]), 5), round(float(R[2, 2]), 5), round(float(t[2]), 4),
    ]


def compute_resized_dims(orig_h: int, orig_w: int, pixel_budget: int, patch_size: int = 14) -> Tuple[int, int]:
    """Preserve aspect ratio with target pixel budget (e.g. 308^2) rounded to multiples of 14 (Sec. 4 & 10.1)."""
    target_pixels = float(pixel_budget * pixel_budget)
    scale = math.sqrt(target_pixels / max(float(orig_h * orig_w), 1.0))
    new_h = max(patch_size * 4, int(round((orig_h * scale) / patch_size)) * patch_size)
    new_w = max(patch_size * 4, int(round((orig_w * scale) / patch_size)) * patch_size)
    return new_h, new_w


def _open_video_capture_smart(video_path: str) -> Tuple[cv2.VideoCapture, bool]:
    """Open video with Windows D3D11VA hardware decode (NVDEC/QuickSync/VCN) for >=1080p or HEVC/AV1,
    and fast software decode for small 720p H.264 (avoids GPU->CPU texture readback overhead on tiny frames).
    """
    probe = cv2.VideoCapture(video_path)
    if not probe.isOpened():
        raise RuntimeError(f"无法打开视频文件: {video_path}")
    orig_w = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc_int = int(probe.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).lower()
    want_hw = (orig_w * orig_h >= 1920 * 1080) or any(tag in fourcc for tag in ("hevc", "hvc1", "hev1", "h265", "av01"))
    if want_hw and hasattr(cv2, "CAP_PROP_HW_ACCELERATION") and hasattr(cv2, "VIDEO_ACCELERATION_D3D11"):
        try:
            hw_cap = cv2.VideoCapture(
                video_path,
                cv2.CAP_FFMPEG,
                [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_D3D11],
            )
            if hw_cap.isOpened() and hw_cap.get(cv2.CAP_PROP_HW_ACCELERATION) > 0:
                probe.release()
                return hw_cap, True
            hw_cap.release()
        except Exception:
            pass
    return probe, False


def _apply_cw_rotation(bgr: np.ndarray, rot_deg: int) -> np.ndarray:
    r = rot_deg % 360
    if r == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    if r == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if r == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return bgr


def _input_size(h: int, w: int, cfg: KVSlamConfig, *, pixel_aspect: float = 1.0):
    if cfg.backbone == "panovggt":
        from .panorama import pano_size
        return pano_size(h, w, cfg.pixel_budget, pixel_aspect=pixel_aspect)
    return compute_resized_dims(h, w, cfg.pixel_budget, cfg.patch_size)


def _iter_input_frames(
    input_info: SurveyInputInfo,
    cfg: KVSlamConfig,
    start_frame_idx: int = 0,
    decode_settings: Optional[dict] = None,
    *,
    after_raw: Optional[int] = None,
    skip_frames: int = 0,
    dense_seconds: int = 0,
) -> Tuple[int, Tuple[int, int], Iterator[Tuple[int, float, np.ndarray]]]:
    """Yield logical frame index, source timestamp and resized RGB from a video or image sequence."""
    start_idx = max(0, int(start_frame_idx))
    user_rot = int(getattr(cfg, "video_rotation_deg", 0) or 0) % 360
    if user_rot not in (0, 90, 180, 270):
        user_rot = 0
    if input_info.video_path:
        base_override = input_info.video_rotation_override_deg
        cap, _hw_active = _open_video_capture_smart(input_info.video_path)
        if base_override is not None and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0.0)
            final_rot = (base_override + user_rot) % 360
        else:
            final_rot = user_rot
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if final_rot in (90, 270):
            orig_w, orig_h = orig_h, orig_w
        fps = float(cap.get(cv2.CAP_PROP_FPS) or input_info.video_fps or 30.0)
        if fps <= 0.1 or fps > 240.0:
            fps = 30.0
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        stride = max(1, int(round(fps / cfg.target_fps))) if cfg.target_fps > 0 else 1
        plan = VideoFramePlan.create(
            start_idx, stride, fps, after_raw=after_raw, skip=skip_frames, dense_seconds=dense_seconds,
            timestamps=input_info.video_frame_times_ms, total_raw=total_raw,
        )
        if decode_settings is not None:
            decode_settings.update(rotation=final_rot, stride=stride, plan=plan,
                                   auto=base_override is None or not hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"))
        est_total = plan.total(total_raw)
        if cfg.max_frames > 0 and est_total > cfg.max_frames:
            est_total = cfg.max_frames
        try:
            sar = 1.0
            if cfg.backbone == "panovggt":
                # Prefer the inspection probe, as a hardware decoder may omit SAR.
                sar = input_info.video_pixel_aspect or video_pixel_aspect(cap, base_override)
                if user_rot in (90, 270):
                    sar = 1.0 / sar
            # Resize directly to the model's square-pixel grid once in the reader.
            new_h, new_w = _input_size(orig_h, orig_w, cfg, pixel_aspect=sar)
        except ValueError:
            cap.release()
            raise
        # FFmpeg seeks by average FPS even for VFR videos. It can silently return
        # the preceding image while POS_FRAMES reports the requested index.
        # Count decoded source frames from the start, without retrieving skipped RGB.

        def _gen():
            q: "queue.Queue[Optional[Tuple[int, float, np.ndarray]]]" = queue.Queue(maxsize=12)
            stop_ev = threading.Event()

            errors: List[Exception] = []

            def _reader() -> None:
                raw_idx = 0
                yielded = start_idx
                vf_times = input_info.video_frame_times_ms
                last_pts_ms = -1.0
                try:
                    while not stop_ev.is_set():
                        if (cfg.max_frames > 0 and yielded >= cfg.max_frames) or (total_raw > 0 and yielded >= est_total):
                            break
                        # Use cap.grab() on skipped stride frames so we avoid decoding/copying 2/3 of frames!
                        if raw_idx < plan.source_index(yielded):
                            if not cap.grab():
                                break
                            raw_idx += 1
                            continue
                        ok, bgr = cap.read()
                        if not ok:
                            break
                        if final_rot != 0:
                            bgr = _apply_cw_rotation(bgr, final_rot)
                        # Prefer exact Camera2 hardware exposure timestamp (v1.7.3+ video_frames.jsonl),
                        # then true MP4 container PTS (fixes Android VFR +25-40ms drift!), else raw_idx/fps.
                        t_ms: Optional[float] = None
                        if vf_times is not None and 0 <= raw_idx < len(vf_times):
                            t_ms = float(vf_times[raw_idx])
                        else:
                            pts_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                            if math.isfinite(pts_ms) and (raw_idx == 0 or pts_ms > max(0.0, last_pts_ms)):
                                t_ms = pts_ms
                        if t_ms is None:
                            t_ms = (raw_idx / fps) * 1000.0
                        last_pts_ms = t_ms
                        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                        if rgb.shape[0] != new_h or rgb.shape[1] != new_w:
                            rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
                        while not stop_ev.is_set():
                            try:
                                q.put((yielded, t_ms, rgb), timeout=0.2)
                                break
                            except queue.Full:
                                continue
                        yielded += 1
                        if cfg.max_frames > 0 and yielded >= cfg.max_frames:
                            break
                        raw_idx += 1
                    # A decoder can return False on allocation/IO failure, just like EOF.
                    # Only report EOF if the next requested sample is outside the source.
                    if (not stop_ev.is_set() and total_raw > 0 and yielded < est_total
                            and plan.source_index(yielded) < total_raw):
                        raise RuntimeError(
                            f"视频解码提前中断，源帧 {raw_idx + 1}/{total_raw}。请检查系统可用内存和视频完整性，"
                            "必要时调低缓存帧数后重试。"
                        )
                except Exception as exc:
                    errors.append(exc)
                finally:
                    cap.release()
                    # A pause near EOF can leave a full queue for minutes. Never lose the sentinel.
                    while not stop_ev.is_set():
                        try:
                            q.put(None, timeout=0.2)
                            break
                        except queue.Full:
                            continue

            th = threading.Thread(target=_reader, daemon=True, name="kvslam-video-prefetch")
            th.start()
            try:
                while True:
                    item = q.get()
                    if item is None:
                        if errors:
                            raise errors[0]
                        break
                    yield item
            finally:
                stop_ev.set()
                try:
                    while not q.empty():
                        q.get_nowait()
                except Exception:
                    pass
                th.join(timeout=1.0)

        return est_total, (new_h, new_w), _gen()

    # Image directory fallback
    paths = input_info.image_paths
    if cfg.max_frames > 0:
        paths = paths[: cfg.max_frames]
    if not paths:
        raise ValueError("未找到可以处理的视频或图片")
    first = cv2.imread(paths[0])
    if first is None:
        raise RuntimeError(f"无法读取首帧图像: {paths[0]}")
    if user_rot != 0:
        first = _apply_cw_rotation(first, user_rot)
    new_h, new_w = _input_size(first.shape[0], first.shape[1], cfg)

    def _gen_imgs():
        for idx in range(start_idx, len(paths)):
            img_path = paths[idx]
            bgr = cv2.imread(img_path)
            if bgr is None:
                if cfg.backbone == "panovggt":
                    raise ValueError(f"全景图片读取失败 {img_path}")
                continue
            if user_rot != 0:
                bgr = _apply_cw_rotation(bgr, user_rot)
            if cfg.backbone == "panovggt":
                _input_size(bgr.shape[0], bgr.shape[1], cfg)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[0] != new_h or rgb.shape[1] != new_w:
                rgb = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            yield idx, idx * 100.0, rgb

    return len(paths), (new_h, new_w), _gen_imgs()


def _frame_to_tensor(rgb_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(rgb_u8).permute(2, 0, 1).float().div_(255.0)


def _encode_preview_jpeg(rgb_u8: np.ndarray, max_width: int = 440) -> Optional[str]:
    """Encode current RGB frame to lightweight JPEG base64 (~12 KB, <0.5 ms) for synced split view."""
    try:
        h, w = rgb_u8.shape[:2]
        if w > max_width and w > 0:
            nh = max(2, int(round(h * (max_width / float(w)))))
            small = cv2.resize(rgb_u8, (max_width, nh), interpolation=cv2.INTER_AREA)
        else:
            small = rgb_u8
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 74])
        if ok:
            return base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception:
        pass
    return None


class _CpuPointmapFusionWorker:
    """Dedicated CPU background worker for Eq. (7) ray-consistent historical pointmap fusion.

    Overlaps CPU fusion with the next network inference. Geometric matching
    consumes the complete update after drain().
    """

    def __init__(self, fusion_depth_rel: float, fusion_ray_deg: float) -> None:
        self._depth_rel = float(fusion_depth_rel)
        self._cos2 = float(math.cos(math.radians(fusion_ray_deg)) ** 2)
        self._q: "queue.Queue[Optional[Tuple[KeyframeRecord, torch.Tensor, torch.Tensor, float]]]" = queue.Queue(maxsize=64)
        self._th = threading.Thread(target=self._run, daemon=True, name="kvslam-cpu-fusion")
        self._th.start()

    def submit(
        self,
        kf: KeyframeRecord,
        new_pts_cpu: torch.Tensor,
        new_conf_cpu: torch.Tensor,
        scale_ratio: float,
    ) -> None:
        self._q.put((kf, new_pts_cpu, new_conf_cpu, float(scale_ratio)))

    def drain(self) -> None:
        """Wait for a complete set of support maps before matching."""
        self._q.join()

    def close(self) -> None:
        self.drain()
        self._q.put(None)
        self._th.join(timeout=2.0)

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            try:
                kf, new_pts_cpu, new_conf_cpu, s_i = item
                self._fuse_one(kf, new_pts_cpu, new_conf_cpu, s_i)
            except Exception:
                pass
            finally:
                self._q.task_done()

    def _fuse_one(
        self,
        kf: KeyframeRecord,
        new_pts_cpu: torch.Tensor,
        new_conf_cpu: torch.Tensor,
        s_i: float,
    ) -> None:
        with kf.lock:
            old_p = kf.pointmap.numpy().copy()
            old_w = kf.confidence.numpy().copy()
            W_acc = kf.weight_sum.numpy().copy()
            obs_arr = kf.obs_count.numpy().copy()

        new_p = new_pts_cpu.numpy()
        new_w = new_conf_cpu.numpy()
        z_old = old_p[..., 2]
        z_new = new_p[..., 2]
        valid = (
            np.isfinite(z_old) & np.isfinite(z_new)
            & (z_old > 1e-3) & (z_new > 1e-3)
            & (old_w > 0) & (new_w > 0)
        )
        if not np.any(valid):
            return

        scaled_new = new_p * np.float32(s_i)
        depth_ok = np.abs(scaled_new[..., 2] - z_old) <= np.float32(self._depth_rel) * np.maximum(z_old, np.float32(1e-4))
        # Avoid three full H×W×3 temporaries and repeated boolean gathers.
        # Accumulate in XYZ order, matching the original float32 reductions.
        def dot(a, b):
            return a[...,0]*b[...,0] + a[...,1]*b[...,1] + a[...,2]*b[...,2]
        dot_p = dot(old_p, scaled_new)
        sq_old = dot(old_p, old_p)
        sq_new = dot(scaled_new, scaled_new)
        ray_ok = (dot_p > 0.0) & (dot_p * dot_p >= np.float32(self._cos2) * sq_old * sq_new)
        accept = valid & depth_ok & ray_ok
        if not np.any(accept):
            return

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            w_total = W_acc + new_w
            denom = np.maximum(w_total, np.float32(1e-6))
            count_f = obs_arr.astype(np.float32)
            for channel in range(3):
                prev = old_p[..., channel]
                mixed = W_acc * prev + new_w * scaled_new[..., channel]
                np.divide(mixed, denom, out=prev, where=accept)
            np.copyto(W_acc, w_total, where=accept)
            np.divide(old_w * count_f + new_w, count_f + 1.0, out=old_w, where=accept)
            np.copyto(obs_arr, np.minimum(count_f + 1, 32000).astype(np.int16), where=accept)

        pts_t = torch.from_numpy(old_p)
        conf_t = torch.from_numpy(old_w)
        H, W = pts_t.shape[0], pts_t.shape[1]
        ms = compute_match_stride(H, W)
        match_cpu = (pts_t[::ms, ::ms].contiguous(), conf_t[::ms, ::ms].contiguous())

        with kf.lock:
            kf.pointmap = pts_t
            kf.weight_sum = torch.from_numpy(W_acc)
            kf.confidence = conf_t
            kf.obs_count = torch.from_numpy(obs_arr)
            kf.pending_match_cpu = match_cpu


class _AsyncProgressDispatcher:
    """Dedicated CPU background worker for JPEG preview encoding, point sampling & WebSocket emission.

    Eliminates JPEG compression, NumPy point-batch sampling, and JSON callback latency from
    the GPU inference loop while guaranteeing keyframes/cloud updates are never dropped.
    """

    def __init__(
        self,
        callback: Optional[Callable[[PipelineProgress], None]],
        get_device_label: Callable[[], str],
        tau_conf: float,
    ) -> None:
        self._cb = callback
        self._get_device_label = get_device_label
        self._tau_conf = float(tau_conf)
        self._q: "queue.Queue[Optional[Tuple[PipelineProgress, Optional[np.ndarray], Optional[Tuple[str, object]]]]]" = queue.Queue(maxsize=48)
        self._closed = False
        self._last_noncrit_ts = 0.0
        self._th = threading.Thread(target=self._run, daemon=True, name="kvslam-preview-stream") if callback is not None else None
        if self._th is not None:
            self._th.start()

    def emit(
        self,
        prog: PipelineProgress,
        rgb_u8: Optional[np.ndarray] = None,
        cloud_task: Optional[Tuple[str, object]] = None,
    ) -> None:
        if self._cb is None or self._closed:
            return
        if not prog.compute_device:
            prog.compute_device = self._get_device_label()
        # Coalesce pure-tracking/LOST previews (>=120ms interval) so WebSocket & Flutter UI never lag;
        # NEVER drop keyframes, cloud updates, pause/rewind events, or stage transitions!
        is_critical = (
            (cloud_task is not None)
            or (prog.keyframe_pose is not None)
            or prog.replace_cloud
            or prog.is_paused
            or (prog.stage != "tracking")
        )
        if not is_critical:
            now = time.perf_counter()
            if self._q.qsize() >= 3 or (now - self._last_noncrit_ts) < 1.0 / 24:
                return
            self._last_noncrit_ts = now
        rgb_copy = rgb_u8.copy() if rgb_u8 is not None else None
        self._q.put((prog, rgb_copy, cloud_task))

    def close(self) -> None:
        if self._th is not None and not self._closed:
            self._closed = True
            self._q.join()
            self._q.put(None)
            self._th.join(timeout=2.0)

    def _run(self) -> None:
        assert self._cb is not None
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            try:
                prog, rgb_u8, cloud_task = item
                if rgb_u8 is not None and prog.preview_frame_jpeg_b64 is None:
                    prog.preview_frame_jpeg_b64 = _encode_preview_jpeg(rgb_u8)
                if cloud_task is not None:
                    kind, payload = cloud_task
                    if kind == "kf_sample":
                        ids, kf_map, wp_map = payload  # type: ignore[misc]
                        kid = ids[-1]
                        visibility = MultiViewFilter(ids, kf_map, wp_map, self._tau_conf)
                        px, pr = KVSlamPipeline._sample_keyframe_preview_points(
                            kf_map[kid], wp_map[kid], self._tau_conf, visibility=visibility,
                        )
                        prog.point_batch_xyz = px
                        prog.point_batch_rgb = pr
                    elif kind == "full_snap":
                        kf_ids, kf_map, wp_map = payload  # type: ignore[misc]
                        px, pr = KVSlamPipeline._build_live_cloud_snapshot(kf_ids, kf_map, wp_map, self._tau_conf)
                        prog.point_batch_xyz = px
                        prog.point_batch_rgb = pr
                self._cb(prog)
            except Exception:
                pass
            finally:
                self._q.task_done()


def _frame_sharpness(rgb_u8: np.ndarray) -> float:
    """Fast Laplacian variance sharpness proxy to reject heavy whip-pan motion blur keyframes."""
    gray = cv2.cvtColor(rgb_u8[::2, ::2], cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _estimate_intrinsics_from_pointmap(pts_hw3: np.ndarray, conf_hw: np.ndarray, tau_conf: float) -> Tuple[float, float, float, float]:
    """Recover pinhole (fx, fy, cx, cy) directly from a camera-frame 3D pointmap when K is absent."""
    H, W = pts_hw3.shape[0], pts_hw3.shape[1]
    step = max(2, int(round(math.sqrt(max(float(H * W), 1.0) / 800.0))))
    P = pts_hw3[::step, ::step].astype(np.float64)
    C = conf_hw[::step, ::step].astype(np.float64)
    ys, xs = np.mgrid[0:H:step, 0:W:step]
    z = P[..., 2]
    ok = np.isfinite(P).all(axis=-1) & (z > 0.08) & (C >= tau_conf)
    if int(ok.sum()) < 24:
        f_def = 0.9 * max(H, W)
        return f_def, f_def, 0.5 * W, 0.5 * H
    rx = P[..., 0][ok] / z[ok]
    ry = P[..., 1][ok] / z[ok]
    u = xs[ok].astype(np.float64) + 0.5
    v = ys[ok].astype(np.float64) + 0.5
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    vx = float(np.dot(rx_c, rx_c))
    vy = float(np.dot(ry_c, ry_c))
    if vx < 1e-6 or vy < 1e-6:
        f_def = 0.9 * max(H, W)
        return f_def, f_def, 0.5 * W, 0.5 * H
    fx = float(np.clip(np.dot(rx_c, u - u.mean()) / vx, 0.25 * W, 4.0 * W))
    fy = float(np.clip(np.dot(ry_c, v - v.mean()) / vy, 0.25 * H, 4.0 * H))
    cx = float(u.mean() - fx * rx.mean())
    cy = float(v.mean() - fy * ry.mean())
    return fx, fy, cx, cy


def _validated_intrinsics(pts: torch.Tensor, conf: torch.Tensor, tau_conf: float) -> Optional[np.ndarray]:
    """For backbones without K, enable reprojection only for a verifiable pinhole fit."""
    points, weights = pts.numpy(), conf.numpy()
    fx, fy, cx, cy = _estimate_intrinsics_from_pointmap(points, weights, tau_conf)
    h, w = weights.shape
    step = max(1, int(math.sqrt(h * w / 800)))
    v, u = np.mgrid[0:h:step, 0:w:step]
    p = points[::step, ::step]
    ok = np.isfinite(p).all(axis=-1) & (p[..., 2] > 0.08) & (weights[::step, ::step] >= tau_conf)
    if int(ok.sum()) < 24:
        return None
    x, y, z = p[ok].T
    error = np.hypot(fx * x / z + cx - u[ok] - 0.5, fy * y / z + cy - v[ok] - 0.5)
    if np.percentile(error, 90) > 1.0:
        return None
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)


def _align_translation_known_rotation(
    ref_pts_hw3: np.ndarray,
    ref_conf_hw: np.ndarray,
    ref_K: Optional[np.ndarray],
    cur_pts_hw3: np.ndarray,
    cur_conf_hw: np.ndarray,
    dR_ref_from_cur: np.ndarray,
    dt_inits: List[np.ndarray],
    s_init: float = 1.0,
    tau_conf: float = 0.10,
    max_iters: int = 6,
    estimate_scale: bool = False,
    max_rot_refine_deg: float = 4.5,
) -> Tuple[float, np.ndarray, np.ndarray, float, float]:
    """
    Fast (<2 ms), explosion-proof Bounded-Rotation 3D Pointmap Alignment.

    Phase 1: With relative rotation `dR_ref_from_cur` FIXED by recorded phone IMU, solves 3-DoF
    translation `dt_cam` via projective correspondence + Huber weighted median (impossible to explode!).
    Phase 2: When strong 3D overlap exists (>= 16%), refines SE(3) rotation strictly inside a tight
    `<= max_rot_refine_deg` safety cage around `dR_ref_from_cur` to eliminate residual IMU phase-lag
    double-wall blur while keeping orientation 100% bounded to recorded sensors!

    Returns:
        (s_rel, dt_cam, dR_refined, overlap_frac, median_rel_err)
    """
    H, W = ref_pts_hw3.shape[0], ref_pts_hw3.shape[1]
    if ref_K is not None and ref_K.shape == (3, 3) and np.all(np.isfinite(ref_K)):
        fx, fy = float(ref_K[0, 0]), float(ref_K[1, 1])
        cx, cy = float(ref_K[0, 2]), float(ref_K[1, 2])
    else:
        fx, fy, cx, cy = _estimate_intrinsics_from_pointmap(ref_pts_hw3, ref_conf_hw, tau_conf)

    ref_z_all = ref_pts_hw3[..., 2]
    ref_val = np.isfinite(ref_z_all) & (ref_z_all > 0.08) & (ref_conf_hw >= tau_conf)
    if int(ref_val.sum()) < 40:
        return 1.0, dt_inits[0].copy() if dt_inits else np.zeros(3, dtype=np.float64), dR_ref_from_cur.copy(), 0.0, 99.0
    med_z_ref = float(np.median(ref_z_all[ref_val]))
    z_ref_max = max(med_z_ref * 4.2, 2.0)

    # Subsample current camera-frame pointmap (~1600 valid points)
    Hc, Wc = cur_pts_hw3.shape[0], cur_pts_hw3.shape[1]
    step = max(2, int(round(math.sqrt(max(float(Hc * Wc), 1.0) / 1600.0))))
    P_c = cur_pts_hw3[::step, ::step].reshape(-1, 3).astype(np.float64)
    C_c = cur_conf_hw[::step, ::step].reshape(-1).astype(np.float64)
    z_c = P_c[:, 2]
    ok_c = np.isfinite(P_c).all(axis=1) & (z_c > 0.08) & (C_c >= tau_conf)
    if int(ok_c.sum()) < 32:
        return 1.0, dt_inits[0].copy() if dt_inits else np.zeros(3, dtype=np.float64), dR_ref_from_cur.copy(), 0.0, 99.0
    med_z_cur = float(np.median(z_c[ok_c]))
    ok_c = ok_c & (z_c <= max(med_z_cur * 4.2, 2.0))
    if int(ok_c.sum()) < 32:
        return 1.0, dt_inits[0].copy() if dt_inits else np.zeros(3, dtype=np.float64), dR_ref_from_cur.copy(), 0.0, 99.0

    P_sub = P_c[ok_c]
    C_sub = C_c[ok_c]
    # Rotate current points ONCE into reference camera orientation using exact recorded IMU dR!
    Q = (dR_ref_from_cur @ P_sub.T).T  # (M, 3)
    n_q = len(Q)

    best_score = -1.0
    best_out: Tuple[float, np.ndarray, np.ndarray, float, float] = (
        float(np.clip(s_init, 0.78, 1.28)),
        dt_inits[0].copy() if dt_inits else np.zeros(3, dtype=np.float64),
        dR_ref_from_cur.copy(),
        0.0,
        99.0,
    )

    for dt0 in dt_inits:
        s_rel = float(np.clip(s_init, 0.78, 1.28))
        dt = np.asarray(dt0, dtype=np.float64).reshape(3).copy()
        last_ov = 0.0
        last_err = 99.0

        for it in range(max_iters):
            P_proj = s_rel * Q + dt[None, :]
            zp = P_proj[:, 2]
            in_front = zp > 0.08
            inv_z = np.where(in_front, 1.0 / np.maximum(zp, 1e-4), 0.0)
            # Pointmaps use pixel centers (i + 0.5, j + 0.5).
            u = np.floor(fx * P_proj[:, 0] * inv_z + cx).astype(np.int32)
            v = np.floor(fy * P_proj[:, 1] * inv_z + cy).astype(np.int32)
            in_img = in_front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if int(in_img.sum()) < 24:
                break

            idx_m = np.flatnonzero(in_img)
            P_r = ref_pts_hw3[v[idx_m], u[idx_m]].astype(np.float64)
            C_r = ref_conf_hw[v[idx_m], u[idx_m]].astype(np.float64)
            ok_r = np.isfinite(P_r).all(axis=1) & (P_r[:, 2] > 0.08) & (P_r[:, 2] <= z_ref_max) & (C_r >= tau_conf)
            if int(ok_r.sum()) < 24:
                break

            idx_ok = idx_m[ok_r]
            Q_m = Q[idx_ok]
            P_rm = P_r[ok_r]
            w_m = np.sqrt(np.maximum(C_sub[idx_ok] * C_r[ok_r], 1e-6))

            pred_m = s_rel * Q_m + dt[None, :]
            res_rel = np.linalg.norm(pred_m - P_rm, axis=1) / np.maximum(P_rm[:, 2], 0.1)
            med_r = float(np.median(res_rel))
            inl = res_rel <= max(2.2 * med_r, 0.22)
            if int(inl.sum()) < 20:
                inl = np.ones(len(res_rel), dtype=bool)

            Q_i = Q_m[inl]
            P_i = P_rm[inl]
            w_i = w_m[inl]

            # Optional regularized scale update (disabled when cur_pts already shares joint infer_pair scale -> zero scale drift!)
            if estimate_scale and it >= 1 and len(Q_i) >= 40:
                w_n = w_i / max(float(w_i.sum()), 1e-9)
                mu_q = (w_n[:, None] * Q_i).sum(axis=0)
                mu_p = (w_n[:, None] * P_i).sum(axis=0)
                dq = np.linalg.norm(Q_i - mu_q[None, :], axis=1)
                dp = np.linalg.norm(P_i - mu_p[None, :], axis=1)
                sp_ok = (dq > 0.05) & (dp > 0.05)
                if int(sp_ok.sum()) >= 30:
                    s_obs = weighted_median(dp[sp_ok] / dq[sp_ok], w_i[sp_ok])
                    s_rel = float(np.clip(0.72 * s_obs + 0.28 * 1.0, 0.78, 1.28))

            diff = P_i - s_rel * Q_i
            dt_new = np.array([
                weighted_median(diff[:, 0], w_i),
                weighted_median(diff[:, 1], w_i),
                weighted_median(diff[:, 2], w_i),
            ], dtype=np.float64)
            step_delta = float(np.linalg.norm(dt_new - dt))
            dt = dt_new

            pred_f = s_rel * Q_m + dt[None, :]
            res_f = np.linalg.norm(pred_f - P_rm, axis=1) / np.maximum(P_rm[:, 2], 0.1)
            good_cnt = int(np.sum(res_f <= 0.22))
            last_ov = float(good_cnt) / float(max(n_q, 1))
            last_err = float(np.median(res_f[res_f <= 0.22])) if good_cnt >= 16 else float(np.median(res_f))
            if step_delta < 1e-3 and it >= 2:
                break

        score = last_ov / max(last_err + 0.05, 0.05)
        if last_ov >= 0.06 and score > best_score:
            best_score = score
            best_out = (s_rel, dt, dR_ref_from_cur.copy(), last_ov, last_err)

    # Phase 2: Bounded-Rotation SE(3) ICP Refinement (<= max_rot_refine_deg around recorded IMU!)
    # Eliminates 1-4 deg IMU timestamp/filter phase lag -> snaps overlapping walls razor-sharp!
    s_best, dt_best, dR_best, ov_best, err_best = best_out
    if max_rot_refine_deg > 0.2 and ov_best >= 0.16 and err_best <= 0.25:
        R_delta = np.eye(3, dtype=np.float64)
        dt_ref = dt_best.copy()
        max_rad = math.radians(max_rot_refine_deg)
        for _ in range(2):
            Q_cur = (R_delta @ Q.T).T
            P_proj = s_best * Q_cur + dt_ref[None, :]
            zp = P_proj[:, 2]
            in_front = zp > 0.08
            inv_z = np.where(in_front, 1.0 / np.maximum(zp, 1e-4), 0.0)
            # Pointmaps use pixel centers (i + 0.5, j + 0.5).
            u = np.floor(fx * P_proj[:, 0] * inv_z + cx).astype(np.int32)
            v = np.floor(fy * P_proj[:, 1] * inv_z + cy).astype(np.int32)
            in_img = in_front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if int(in_img.sum()) < 48:
                break
            idx_m = np.flatnonzero(in_img)
            P_r = ref_pts_hw3[v[idx_m], u[idx_m]].astype(np.float64)
            C_r = ref_conf_hw[v[idx_m], u[idx_m]].astype(np.float64)
            ok_r = np.isfinite(P_r).all(axis=1) & (P_r[:, 2] > 0.08) & (P_r[:, 2] <= z_ref_max) & (C_r >= tau_conf)
            if int(ok_r.sum()) < 48:
                break
            idx_ok = idx_m[ok_r]
            Q_m = Q[idx_ok] * s_best
            P_rm = P_r[ok_r]
            w_m = np.sqrt(np.maximum(C_sub[idx_ok] * C_r[ok_r], 1e-6))
            pred_m = (R_delta @ Q_m.T).T + dt_ref[None, :]
            res_m = np.linalg.norm(pred_m - P_rm, axis=1) / np.maximum(P_rm[:, 2], 0.1)
            inl = res_m <= max(1.8 * float(np.median(res_m)), 0.16)
            if int(inl.sum()) < 40:
                break
            T_se3 = umeyama_sim3(Q_m[inl], P_rm[inl], weights=w_m[inl], with_scale=False)
            _, R_cand, t_cand = sim3_to_sRt(T_se3)
            w_vec = so3_log(R_cand)
            w_norm = float(np.linalg.norm(w_vec))
            if w_norm > max_rad:
                R_cand = so3_exp(w_vec * (max_rad / w_norm))
                # Recompute optimal translation for clamped R_cand
                wi = w_m[inl] / max(float(w_m[inl].sum()), 1e-9)
                mu_q = (wi[:, None] * Q_m[inl]).sum(axis=0)
                mu_p = (wi[:, None] * P_rm[inl]).sum(axis=0)
                t_cand = mu_p - (R_cand @ mu_q)
            pred_new = (R_cand @ Q_m.T).T + t_cand[None, :]
            res_new = np.linalg.norm(pred_new - P_rm, axis=1) / np.maximum(P_rm[:, 2], 0.1)
            good_new = int(np.sum(res_new <= 0.22))
            ov_new = float(good_new) / float(max(n_q, 1))
            err_new = float(np.median(res_new[res_new <= 0.22])) if good_new >= 24 else float(np.median(res_new))
            if err_new <= err_best * 0.98 and ov_new >= ov_best * 0.92:
                R_delta = R_cand
                dt_ref = t_cand
                dR_best = R_delta @ dR_ref_from_cur
                dt_best = dt_ref
                ov_best = ov_new
                err_best = err_new
            else:
                break

    return s_best, dt_best, dR_best, ov_best, err_best


class KVSlamPipeline:
    """Implements KV-SLAM (Sec. 3 & 8) with GeoRelief georeferencing and streaming callbacks."""

    def __init__(self, cfg: KVSlamConfig, backbone: Optional[GeometryBackbone] = None) -> None:
        self.cfg = replace(cfg)
        self._initial_cache = cfg.k, cfg.n_pool
        if backbone is not None:
            self.device = backbone.device
        else:
            self.device = resolve_compute_device(cfg.device)
        if self.device.type == "cuda" and torch.cuda.is_available():
            backend = "ROCm" if is_hip() else "CUDA"
            self.device_label = f"GPU {backend} ({torch.cuda.get_device_name(0)})"
        else:
            self.device_label = "CPU"
        self.backbone = backbone
        self._cancel_requested = False
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._is_paused = False
        self._ctrl_lock = threading.Lock()
        self._pending_rewind: Optional[Tuple[int, int, int]] = None  # (target_kf_id, skip_frames, dense_seconds)
        self._checkpoints_snapshot: List[dict] = []

    @property
    def is_paused(self) -> bool:
        return self._is_paused

    def request_cancel(self) -> None:
        self._cancel_requested = True
        self._is_paused = False
        self._pause_event.set()

    def request_pause(self) -> None:
        with self._ctrl_lock:
            self._is_paused = True
            self._pause_event.clear()

    def request_resume(self) -> None:
        with self._ctrl_lock:
            self._is_paused = False
            self._pause_event.set()

    def request_rewind(self, target_kf_id: int, skip_frames: int = 0, dense_seconds: int = 0) -> None:
        """Schedule manual rewind to a healthy keyframe checkpoint (executes immediately even while paused!)."""
        with self._ctrl_lock:
            self._pending_rewind = (int(target_kf_id), max(0, int(skip_frames)), min(20, max(0, int(dense_seconds))))

    def get_checkpoints(self) -> List[dict]:
        with self._ctrl_lock:
            return list(self._checkpoints_snapshot)

    def _vram_mb(self) -> float:
        if self.device.type == "cuda" and torch.cuda.is_available():
            return float(torch.cuda.memory_allocated() / (1024 * 1024))
        return 0.0

    def _estimate_local_to_world(
        self,
        active_ids: List[int],
        local_poses: Dict[int, np.ndarray],
        local_pointmaps: Dict[int, torch.Tensor],
        world_poses: Dict[int, np.ndarray],
        keyframes: Dict[int, KeyframeRecord],
    ) -> Tuple[np.ndarray, float]:
        """
        Robust, unbiased Sim(3) local-to-world alignment using 3D scene pointmap correspondences
        across active support views with 2-iteration Huber IRLS, symmetric orthogonal scale
        (eliminating forward least-squares exponential scale collapse), and depth-scale guard.

        Returns:
            (T_world_local, normalized_alignment_error)
        """
        if not active_ids:
            return np.eye(4, dtype=np.float64), 0.0
        if len(active_ids) == 1:
            kid = active_ids[0]
            # A new pair inference may have a different depth unit even at the same camera.
            # Scale about the shared camera center, never the world origin.
            kf = keyframes[kid]
            with kf.lock:
                ref_z = kf.pointmap[..., 2].numpy()
                conf = kf.confidence.numpy()
            local_z = local_pointmaps[kid][..., 2].detach().float().cpu().numpy()
            valid = (np.isfinite(ref_z) & np.isfinite(local_z) & (ref_z > 0.05)
                     & (local_z > 0.05) & (conf >= self.cfg.tau_conf))
            anchor = world_poses[kid].copy()
            if np.count_nonzero(valid) < 32:
                return anchor @ sim3_inv(local_poses[kid]), float("inf")
            ratios = ref_z[valid] / local_z[valid]
            ratio = float(np.median(ratios))
            if not 0.35 <= ratio <= 3.0:
                return anchor @ sim3_inv(local_poses[kid]), float("inf")
            anchor[:3, :3] *= ratio
            error = float(np.median(np.abs(ratios / ratio - 1.0)))
            return anchor @ sim3_inv(local_poses[kid]), error

        src_3d: List[np.ndarray] = []
        dst_3d: List[np.ndarray] = []
        w_3d: List[np.ndarray] = []
        depths_w: List[np.ndarray] = []
        expected_scales: List[float] = []

        for kid in active_ids:
            kf = keyframes[kid]
            with kf.lock:
                kf_pm = kf.pointmap
                kf_cf = kf.confidence
            H_k, W_k = kf_pm.shape[0], kf_pm.shape[1]
            step = max(4, int(round(math.sqrt(max(float(H_k * W_k), 1.0) / 220.0))))
            p_loc = local_pointmaps[kid][::step, ::step].reshape(-1, 3).cpu().numpy().astype(np.float64)
            p_sto = kf_pm[::step, ::step].reshape(-1, 3).cpu().numpy().astype(np.float64)
            conf = kf_cf[::step, ::step].reshape(-1).cpu().numpy().astype(np.float64)

            z_loc = p_loc[:, 2]
            z_sto = p_sto[:, 2]
            valid = (
                np.isfinite(p_loc).all(axis=1)
                & np.isfinite(p_sto).all(axis=1)
                & (z_loc > 1e-3)
                & (z_sto > 1e-3)
                & (conf >= self.cfg.tau_conf)
            )
            if int(valid.sum()) < 8:
                continue

            # Reject far sky/background outliers (> 4x median depth) before Sim(3) fit
            med_z = float(np.median(z_sto[valid]))
            valid = valid & (z_sto <= med_z * 4.0) & (z_loc <= float(np.median(z_loc[valid])) * 4.0)
            if int(valid.sum()) < 8:
                continue

            # Glass / mirror / specular reflection guard:
            # Transparent glass & mirrors yield low confidence AND flip depth between reflection and
            # transmission across consecutive views. Keep top-60% confident pixels whose per-pixel
            # cross-view depth ratio stays within [0.72, 1.38] of the frame median!
            z_ratio_all = z_sto / np.maximum(z_loc, 1e-4)
            z_ratio = float(np.median(z_ratio_all[valid]))
            conf_floor = max(self.cfg.tau_conf, float(np.percentile(conf[valid], 40)))
            rigid_valid = (
                valid
                & (conf >= conf_floor)
                & (z_ratio_all >= 0.72 * z_ratio)
                & (z_ratio_all <= 1.38 * z_ratio)
            )
            if int(rigid_valid.sum()) >= 12:
                valid = rigid_valid
                z_ratio = float(np.median(z_ratio_all[valid]))

            T_loc = local_poses[kid]
            T_w = world_poses[kid]
            s_w, _, _ = sim3_to_sRt(T_w)
            s_loc, _, _ = sim3_to_sRt(T_loc)
            expected_scales.append(float(np.clip((s_w / max(s_loc, 1e-6)) * z_ratio, 1e-3, 1e3)))

            p_loc_g = (T_loc[:3, :3] @ p_loc[valid].T).T + T_loc[:3, 3]
            p_sto_w = (T_w[:3, :3] @ p_sto[valid].T).T + T_w[:3, 3]
            src_3d.append(p_loc_g)
            dst_3d.append(p_sto_w)
            w_3d.append(conf[valid])
            depths_w.append(np.maximum(z_sto[valid] * s_w, 0.1))

        if src_3d:
            X = np.concatenate(src_3d, axis=0)
            Y = np.concatenate(dst_3d, axis=0)
            W = np.concatenate(w_3d, axis=0)
            DW = np.concatenate(depths_w, axis=0)
            if len(X) >= 12:
                # 2-iteration Huber IRLS with UNBIASED symmetric scale sqrt(Var(Y)/Var(X))
                T_est = umeyama_sim3(X, Y, weights=W, with_scale=True, symmetric_scale=True)
                for _ in range(2):
                    X_proj = (T_est[:3, :3] @ X.T).T + T_est[:3, 3]
                    res = np.linalg.norm(X_proj - Y, axis=1)
                    med_res = max(float(np.median(res)), 1e-3)
                    huber_w = np.where(res <= 1.8 * med_res, 1.0, (1.8 * med_res) / np.maximum(res, 1e-6))
                    T_est = umeyama_sim3(X, Y, weights=W * huber_w, with_scale=True, symmetric_scale=True)

                # Scale consistency guard against log-symmetric expected depth scale
                if expected_scales:
                    s_exp = float(np.median(expected_scales))
                    s_est, _, _ = sim3_to_sRt(T_est)
                    if not (0.65 * s_exp <= s_est <= 1.55 * s_exp):
                        # Blend / clamp safely to expected depth scale to stop single-frame scale drift
                        s_safe = float(np.clip(s_est, 0.72 * s_exp, 1.38 * s_exp))
                        T_se3 = umeyama_sim3(X * s_safe, Y, weights=W, with_scale=False)
                        T_se3[:3, :3] *= s_safe
                        T_est = T_se3

                # Staircase / planar-wall anti-tilt guard:
                # On narrow 180-deg stairwell turns facing a close flat wall, pure 3D pointmap Umeyama
                # is ill-conditioned in roll/pitch. Anchor rotation to the Procrustes SO(3) consensus
                # of historical keyframes' camera orientations R_w[k] @ R_loc[k]^T!
                M_rot = np.zeros((3, 3), dtype=np.float64)
                for kid in active_ids:
                    _, R_w, _ = sim3_to_sRt(world_poses[kid])
                    _, R_l, _ = sim3_to_sRt(local_poses[kid])
                    M_rot += R_w @ R_l.T
                U_r, _, Vt_r = np.linalg.svd(M_rot)
                R_cam = U_r @ Vt_r
                if np.linalg.det(R_cam) < 0:
                    U_r[:, -1] *= -1.0
                    R_cam = U_r @ Vt_r

                s_cur, R_pts, _ = sim3_to_sRt(T_est)
                d_rot_vec = so3_log(R_pts.T @ R_cam)
                ang_deg = math.degrees(float(np.linalg.norm(d_rot_vec)))

                # Measure 3D planarity of centered overlap points X (small ratio => planar wall)
                X_c = X - np.mean(X, axis=0, keepdims=True)
                sv = np.linalg.svd(X_c[:: max(1, len(X_c) // 400)], compute_uv=False)
                planarity = float(sv[-1] / max(sv[0], 1e-6)) if len(sv) == 3 else 1.0

                if planarity < 0.22 or ang_deg > 2.5:
                    alpha = 0.85 if (planarity < 0.18 or ang_deg > 4.0) else 0.55
                    R_stab = R_pts @ so3_exp(alpha * d_rot_vec)
                    w_sum = max(float(np.sum(W)), 1e-9)
                    w_n = (W / w_sum)[:, None]
                    mu_x = np.sum(w_n * X, axis=0)
                    mu_y = np.sum(w_n * Y, axis=0)
                    t_stab = mu_y - s_cur * (R_stab @ mu_x)
                    T_est = sim3_from_sRt(s_cur, R_stab, t_stab)

                X_final = (T_est[:3, :3] @ X.T).T + T_est[:3, 3]
                rel_err = float(np.median(np.linalg.norm(X_final - Y, axis=1) / DW))
                return T_est, rel_err

        src_centers = np.stack([local_poses[k][:3, 3] for k in active_ids], axis=0)
        dst_centers = np.stack([world_poses[k][:3, 3] for k in active_ids], axis=0)
        return umeyama_sim3(src_centers, dst_centers, with_scale=True, symmetric_scale=True), 0.15

    def _fuse_historical_pointmap(
        self,
        kf: KeyframeRecord,
        new_pts_cpu: torch.Tensor,
        new_conf_cpu: torch.Tensor,
    ) -> float:
        """
        Sec. 3.5 Pointmap Fusion (Eq. 7):
          1. Scale s_i = weighted median of P_i^z / P_i^{new,z} with weights sqrt(w_i * w_i^{new})
          2. Fuse pixels agreeing within <= 20% depth and <= 5 deg ray angle
        Returns scale ratio s_i (also used as gamma_{wi} in Eq. 8).
        """
        old_p = kf.pointmap.numpy()
        old_w = kf.confidence.numpy()
        new_p = new_pts_cpu.numpy()
        new_w = new_conf_cpu.numpy()

        z_old = old_p[..., 2]
        z_new = new_p[..., 2]
        valid = (
            np.isfinite(z_old) & np.isfinite(z_new)
            & (z_old > 1e-3) & (z_new > 1e-3)
            & (old_w > 0) & (new_w > 0)
        )
        if not np.any(valid):
            return 1.0

        ratios = z_old[valid] / z_new[valid]
        w_med = np.sqrt(old_w[valid] * new_w[valid])
        # Subsample to <= 4096 elements for weighted_median (~4x faster sorting on CPU with <0.1% delta)
        sub_step = max(1, len(ratios) // 4096)
        s_i = float(np.clip(weighted_median(ratios[::sub_step], w_med[::sub_step]), 0.1, 10.0))

        # Fast float32 vectorized ray-consistency fusion (avoiding expensive float64 copies)
        scaled_new = new_p * np.float32(s_i)
        depth_ok = np.abs(scaled_new[..., 2] - z_old) <= np.float32(self.cfg.fusion_depth_rel) * np.maximum(z_old, np.float32(1e-4))

        dot_p = np.sum(old_p * scaled_new, axis=-1)
        sq_old = np.sum(old_p * old_p, axis=-1)
        sq_new = np.sum(scaled_new * scaled_new, axis=-1)
        cos_thresh = math.cos(math.radians(self.cfg.fusion_ray_deg))
        # Avoid two full-res sqrt + divisions: dot >= cos_thresh * sqrt(sq_old * sq_new) <=> dot > 0 & dot^2 >= cos^2 * sq_old * sq_new
        ray_ok = (dot_p > 0.0) & (dot_p * dot_p >= np.float32(cos_thresh * cos_thresh) * sq_old * sq_new)

        accept = valid & depth_ok & ray_ok
        if np.any(accept):
            W_acc = kf.weight_sum.numpy()
            cnt = kf.obs_count.numpy().astype(np.float32)

            w_n = new_w[accept]
            W_o = W_acc[accept]
            W_new = W_o + w_n
            kf_p_upd = (W_o[:, None] * old_p[accept] + w_n[:, None] * scaled_new[accept]) / np.maximum(W_new[:, None], 1e-6)

            old_p[accept] = kf_p_upd
            W_acc[accept] = W_new
            cnt_new = cnt[accept] + 1.0
            old_w[accept] = (old_w[accept] * cnt[accept] + w_n) / cnt_new

            kf.pointmap = torch.from_numpy(old_p)
            kf.weight_sum = torch.from_numpy(W_acc)
            kf.confidence = torch.from_numpy(old_w)
            obs_arr = kf.obs_count.numpy()
            obs_arr[accept] = np.minimum(obs_arr[accept].astype(np.int32) + 1, 32000).astype(np.int16)
            kf.obs_count = torch.from_numpy(obs_arr)
            # Refresh tiny pre-strided GPU match cache (~80 KB)
            if kf.match_pts_dev is not None:
                H, W = kf.pointmap.shape[0], kf.pointmap.shape[1]
                ms = compute_match_stride(H, W)
                kf.match_pts_dev = kf.pointmap[::ms, ::ms].to(device=self.device, non_blocking=True)
                kf.match_conf_dev = kf.confidence[::ms, ::ms].to(device=self.device, non_blocking=True)

        return s_i

    @staticmethod
    def _estimate_dominant_up_normal(
        pts_hw3: np.ndarray,
        conf_hw: np.ndarray,
        expected_up_cam: np.ndarray,
        tau_conf: float,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Detect a sharp horizontal plane (floor/stair tread/landing/ceiling) normal in camera space.

        Returns `(u_cam, weight)` only when a tight normal cluster (>=8% valid pixels within 10 deg,
        angular std < 7.5 deg) exists near `expected_up_cam` (within 22 deg), so sloped outdoor
        hillsides are never falsely flattened while multi-floor staircases stay level!
        """
        H, W = pts_hw3.shape[0], pts_hw3.shape[1]
        step = max(2, int(round(math.sqrt(max(float(H * W), 1.0) / 3600.0))))
        P = pts_hw3[::step, ::step].astype(np.float64)
        C = conf_hw[::step, ::step].astype(np.float64)
        if P.shape[0] < 6 or P.shape[1] < 6:
            return None

        p00 = P[:-2, :-2]
        dx = P[:-2, 2:] - p00
        dy = P[2:, :-2] - p00
        n = np.cross(dx, dy)
        nn = np.linalg.norm(n, axis=-1)
        z = p00[..., 2]
        valid = (
            np.isfinite(p00).all(axis=-1)
            & np.isfinite(nn)
            & (z > 0.1)
            & (z < 20.0)
            & (C[:-2, :-2] >= tau_conf)
            & (nn > 1e-7)
            & (np.linalg.norm(dx, axis=-1) < z * 0.25)
            & (np.linalg.norm(dy, axis=-1) < z * 0.25)
        )
        n_valid = int(np.sum(valid))
        if n_valid < 80:
            return None

        normals = n[valid] / nn[valid, None]
        exp_u = expected_up_cam / max(float(np.linalg.norm(expected_up_cam)), 1e-9)
        dots = normals @ exp_u
        # Flip normals to the same hemisphere as expected_up_cam (handles both floor & ceiling!)
        sign = np.where(dots >= 0.0, 1.0, -1.0)
        normals = normals * sign[:, None]
        dots = np.abs(dots)

        # Coarse cone: within 22 deg (cos(22 deg) ~ 0.927)
        coarse = dots >= 0.927
        if int(np.sum(coarse)) < max(30, int(0.10 * n_valid)):
            return None

        u_est = np.mean(normals[coarse], axis=0)
        u_norm = float(np.linalg.norm(u_est))
        if u_norm < 1e-6:
            return None
        u_est /= u_norm

        # Tight cone: within 10 deg (cos(10 deg) ~ 0.9848)
        d_tight = normals @ u_est
        tight = d_tight >= 0.9848
        frac = float(np.sum(tight)) / float(n_valid)
        if frac < 0.08:
            return None

        u_final = np.mean(normals[tight], axis=0)
        u_final /= max(float(np.linalg.norm(u_final)), 1e-9)
        ang_std_deg = math.degrees(float(np.sqrt(np.mean(np.arccos(np.clip(normals[tight] @ u_final, -1.0, 1.0)) ** 2))))
        if ang_std_deg > 7.5:
            return None

        weight = float(np.clip(0.45 + 1.2 * frac, 0.5, 0.95))
        return u_final, weight

    @staticmethod
    def _clean_pointmap_mask(pts_hw3: np.ndarray, conf_hw: np.ndarray, tau_conf: float) -> np.ndarray:
        """Filter invalid depths, far sky/background (>6x median z), and flying depth-edge discontinuities.

        Uses projective-invariant inverse-depth planarity (d = 1/Z is strictly linear on any 3D plane,
        so d[i+1] - 2*d[i] + d[i-1] == 0 on grazing-angle floors & ceilings!) so flat floors, ceilings,
        and corridors are preserved intact while true foreground/background flying pixels are rejected.
        """
        z = pts_hw3[..., 2]
        # Allow slightly softer confidence (0.5 * tau_conf) on smooth textureless planes (white ceilings/floors)
        soft_conf = max(0.03, 0.5 * tau_conf)
        valid = np.isfinite(pts_hw3).all(axis=-1) & (z > 0.05) & (z < 60.0) & np.isfinite(conf_hw) & (conf_hw >= soft_conf)
        if not np.any(valid):
            return valid
        med_z = float(np.median(z[valid]))
        z_max = min(max(med_z * 6.0, 2.0), 50.0)
        valid = valid & (z <= z_max)

        # Reject flying silhouette pixels while preserving smooth grazing-angle planes (floors/ceilings):
        # A flat plane at any angle satisfies 1/Z(u,v) = a*u + b*v + c => zero 2nd derivative of 1/Z!
        if z.shape[0] >= 3 and z.shape[1] >= 3:
            z_safe = np.maximum(z, 1e-4)
            inv_z = 1.0 / z_safe

            # 1st-order relative depth jumps across adjacent samples
            dx = np.abs(z[:, 1:] - z[:, :-1]) / np.minimum(z_safe[:, 1:], z_safe[:, :-1])
            dy = np.abs(z[1:, :] - z[:-1, :]) / np.minimum(z_safe[1:, :], z_safe[:-1, :])

            # 2nd-order inverse-depth curvature (0 on any flat floor/ceiling/wall, large on silhouette edges!)
            curv_x = np.zeros_like(z, dtype=np.float32)
            curv_y = np.zeros_like(z, dtype=np.float32)
            curv_x[:, 1:-1] = np.abs(inv_z[:, 2:] - 2.0 * inv_z[:, 1:-1] + inv_z[:, :-2]) / np.maximum(inv_z[:, 1:-1], 1e-4)
            curv_y[1:-1, :] = np.abs(inv_z[2:, :] - 2.0 * inv_z[1:-1, :] + inv_z[:-2, :]) / np.maximum(inv_z[1:-1, :], 1e-4)
            non_planar = (curv_x > 0.08) | (curv_y > 0.08)

            # Only require full tau_conf where surface is non-planar (textured/edges); keep low-texture smooth planes
            valid = valid & ((conf_hw >= tau_conf) | (~non_planar))

            # Extreme cliff (>32%) is always a discontinuity; moderate jump (15%-32%) only dropped if non-planar
            cliff = np.zeros_like(valid)
            cliff[:, :-1] |= dx > 0.32
            cliff[:, 1:] |= dx > 0.32
            cliff[:-1, :] |= dy > 0.32
            cliff[1:, :] |= dy > 0.32

            mod_jump = np.zeros_like(valid)
            mod_jump[:, :-1] |= dx > 0.15
            mod_jump[:, 1:] |= dx > 0.15
            mod_jump[:-1, :] |= dy > 0.15
            mod_jump[1:, :] |= dy > 0.15

            edge = cliff | (mod_jump & non_planar)
            valid = valid & (~edge)
        return valid

    @staticmethod
    @torch.no_grad()
    def _clean_pointmap_mask_torch(
        pts_hw3: torch.Tensor,
        conf_hw: torch.Tensor,
        tau_conf: float,
    ) -> torch.Tensor:
        """GPU-vectorized mirror of `_clean_pointmap_mask` (preserves grazing floors/ceilings)."""
        z = pts_hw3[..., 2]
        soft_conf = max(0.03, 0.5 * tau_conf)
        valid = torch.isfinite(pts_hw3).all(dim=-1) & (z > 0.05) & (z < 60.0) & torch.isfinite(conf_hw) & (conf_hw >= soft_conf)
        if not bool(valid.any().item()):
            return valid
        med_z = torch.median(z[valid])
        z_max = torch.clamp(med_z * 6.0, min=2.0, max=50.0)
        valid = valid & (z <= z_max)

        if z.shape[0] >= 3 and z.shape[1] >= 3:
            z_safe = z.clamp(min=1e-4)
            inv_z = 1.0 / z_safe
            dx = (z[:, 1:] - z[:, :-1]).abs() / torch.minimum(z_safe[:, 1:], z_safe[:, :-1])
            dy = (z[1:, :] - z[:-1, :]).abs() / torch.minimum(z_safe[1:, :], z_safe[:-1, :])

            curv_x = torch.zeros_like(z)
            curv_y = torch.zeros_like(z)
            curv_x[:, 1:-1] = (inv_z[:, 2:] - 2.0 * inv_z[:, 1:-1] + inv_z[:, :-2]).abs() / inv_z[:, 1:-1].clamp(min=1e-4)
            curv_y[1:-1, :] = (inv_z[2:, :] - 2.0 * inv_z[1:-1, :] + inv_z[:-2, :]).abs() / inv_z[1:-1, :].clamp(min=1e-4)
            non_planar = (curv_x > 0.08) | (curv_y > 0.08)

            valid = valid & ((conf_hw >= tau_conf) | (~non_planar))

            cliff = torch.zeros_like(valid)
            dx_c = dx > 0.32
            dy_c = dy > 0.32
            cliff[:, :-1] |= dx_c
            cliff[:, 1:] |= dx_c
            cliff[:-1, :] |= dy_c
            cliff[1:, :] |= dy_c

            mod_jump = torch.zeros_like(valid)
            dx_m = dx > 0.15
            dy_m = dy > 0.15
            mod_jump[:, :-1] |= dx_m
            mod_jump[:, 1:] |= dx_m
            mod_jump[:-1, :] |= dy_m
            mod_jump[1:, :] |= dy_m

            edge = cliff | (mod_jump & non_planar)
            valid = valid & (~edge)
        return valid

    @classmethod
    def _sample_keyframe_preview_points(
        cls,
        kf: KeyframeRecord,
        pose_world: np.ndarray,
        tau_conf: float,
        max_pts: int = 2000,
        visibility: Optional[MultiViewFilter] = None,
    ) -> Tuple[List[float], List[int]]:
        """Sample clean resolution-independent preview points (~2k/KF) without flying depth edges."""
        with kf.lock:
            pm = kf.pointmap
            cf = kf.confidence
            obs = kf.obs_count
        H, W = pm.shape[0], pm.shape[1]
        stride = max(2, int(round(math.sqrt(max(float(H * W), 1.0) / float(max_pts * 1.6)))))
        pts_hw = pm[::stride, ::stride].numpy()
        conf_hw = cf[::stride, ::stride].numpy()
        rgb_hw = (kf.image_rgb_01[:, ::stride, ::stride].permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.uint8)
        mask = cls._clean_pointmap_mask(pts_hw, conf_hw, tau_conf)
        if not np.any(mask):
            return [], []
        pts_m = pts_hw[mask]
        rgb_m = rgb_hw[mask]
        pts_w = (pose_world[:3, :3] @ pts_m.T).T + pose_world[:3, 3]
        if visibility is not None:
            keep = visibility.keep(kf.kf_id, pts_w, conf_hw[mask], obs[::stride, ::stride].numpy()[mask])
            pts_w, rgb_m = pts_w[keep], rgb_m[keep]
        pts_w, rgb_m = sample_cloud_uniformly(pts_w, rgb_m, max_pts)
        return np.round(pts_w, 3).astype(np.float32).reshape(-1).tolist(), rgb_m.reshape(-1).tolist()

    @classmethod
    def _build_live_cloud_snapshot(
        cls,
        all_kf_ids: List[int],
        keyframes: Dict[int, KeyframeRecord],
        world_poses: Dict[int, np.ndarray],
        tau_conf: float,
        max_total_pts: int = 36_000,
    ) -> Tuple[List[float], List[int]]:
        """Rebuild clean live preview point cloud in O(1) time (capped at <=80 strided KFs)."""
        if not all_kf_ids or max_total_pts <= 0:
            return [], []
        count = min(80, max_total_pts, len(all_kf_ids))
        indices = np.linspace(0, len(all_kf_ids) - 1, count, dtype=int) if count > 1 else [-1]
        sampled = [all_kf_ids[i] for i in indices]
        visibility = MultiViewFilter(sampled, keyframes, world_poses, tau_conf)
        xyz, rgb = [], []
        for kid in sampled:
            x, c = cls._sample_keyframe_preview_points(
                keyframes[kid], world_poses[kid], tau_conf, max_total_pts // count, visibility,
            )
            xyz.extend(x)
            rgb.extend(c)
        return xyz, rgb

    def run(
        self,
        input_info: SurveyInputInfo,
        progress_cb: Optional[Callable[[PipelineProgress], None]] = None,
    ) -> PipelineResult:
        self._cancel_requested = False
        dispatcher = _AsyncProgressDispatcher(progress_cb, lambda: self.device_label, self.cfg.tau_conf)
        try:
            if self.cfg.backbone == "panovggt":
                from .panorama import run_panorama
                return run_panorama(self, input_info, dispatcher, progress_cb is not None)
            return self._run_scan(input_info, dispatcher, progress_cb is not None)
        finally:
            # A failed decode must not leave a preview worker holding keyframes and callbacks.
            dispatcher.close()

    def _run_scan(
        self, input_info: SurveyInputInfo, progress_dispatcher: _AsyncProgressDispatcher,
        preview_enabled: bool,
    ) -> PipelineResult:
        t0 = time.perf_counter()
        dense_extra = 0

        def _emit(
            prog: PipelineProgress,
            rgb_u8: Optional[np.ndarray] = None,
            cloud_task: Optional[Tuple[str, object]] = None,
        ) -> None:
            if prog.latest_pose_mat is not None and rgb_u8 is not None and all_kf_ids:
                K = keyframes[all_kf_ids[-1]].intrinsic
                if K is not None and np.isfinite(K).all() and min(K[0, 0], K[1, 1]) > 0:
                    h, w = rgb_u8.shape[:2]
                    prog.preview_focal = [float(K[0, 0])/w, float(K[1, 1])/h]
            prog.cache_limit = self.cfg.k
            prog.dense_extra_frames = dense_extra
            progress_dispatcher.emit(prog, rgb_u8=rgb_u8, cloud_task=cloud_task)

        def _sync_pending_match_caches() -> bool:
            """Upload refined strided match caches after the fusion batch completes."""
            updated = False
            for kid in active_ids:
                kf = keyframes[kid]
                if kf.pending_match_cpu is not None:
                    with kf.lock:
                        pend = kf.pending_match_cpu
                        kf.pending_match_cpu = None
                    if pend is not None:
                        p_cpu, c_cpu = pend
                        kf.match_pts_dev = p_cpu.to(device=self.device, non_blocking=True)
                        kf.match_conf_dev = c_cpu.to(device=self.device, non_blocking=True)
                        all_match_pts[kid] = kf.match_pts_dev
                        all_match_confs[kid] = kf.match_conf_dev
                        updated = True
            return updated

        def _fast_depth_scale_ratios_gpu(
            kf_ids_h: List[int],
            new_pts_batch_gpu: torch.Tensor,
        ) -> List[float]:
            """Compute Eq. (7) median depth ratios s_i for ALL H_t views in ONE batched GPU sort (1 sync)."""
            H_n, W_n = new_pts_batch_gpu.shape[1], new_pts_batch_gpu.shape[2]
            ms = compute_match_stride(H_n, W_n)
            z_old_list: List[torch.Tensor] = []
            c_old_list: List[torch.Tensor] = []
            z_new_list: List[torch.Tensor] = []
            idx_map: List[int] = []
            out = [1.0] * len(kf_ids_h)
            for idx_h, kid in enumerate(kf_ids_h):
                kf = keyframes[kid]
                old_m = kf.match_pts_dev
                old_c = kf.match_conf_dev
                if old_m is not None and old_c is not None:
                    z_old = old_m[..., 2]
                    z_new = new_pts_batch_gpu[idx_h, ::ms, ::ms, 2].float()
                    if z_old.shape == z_new.shape:
                        z_old_list.append(z_old.reshape(-1))
                        c_old_list.append(old_c.reshape(-1))
                        z_new_list.append(z_new.reshape(-1))
                        idx_map.append(idx_h)
            if not idx_map:
                return out
            z_o = torch.stack(z_old_list, dim=0)  # (M, N)
            c_o = torch.stack(c_old_list, dim=0)
            z_n = torch.stack(z_new_list, dim=0)
            valid = torch.isfinite(z_o) & torch.isfinite(z_n) & (z_o > 1e-3) & (z_n > 1e-3) & (c_o > 0)
            cnt = valid.sum(dim=1)
            ratios = torch.where(valid, z_o / z_n.clamp(min=1e-4), torch.full_like(z_o, 1e9))
            sorted_r, _ = torch.sort(ratios, dim=1)
            mid_idx = (cnt // 2).clamp(max=ratios.shape[1] - 1).unsqueeze(1)
            meds = sorted_r.gather(1, mid_idx).squeeze(1)
            meds = torch.where(cnt >= 16, meds.clamp(0.1, 10.0), torch.ones_like(meds))
            vals = meds.cpu().tolist()
            for pos_m, idx_h in enumerate(idx_map):
                out[idx_h] = float(vals[pos_m])
            return out

        _emit(PipelineProgress(
            stage="loading", frame_idx=0, total_frames=0, fps=0.0,
            vram_mb=self._vram_mb(), keyframe_count=0, active_cache_size=0,
            map_reuse_count=0, loop_closure_count=0, tracking_status="INIT",
            message=f"正在加载几何基础模型 {self.cfg.backbone}（{self.device_label}）...",
        ))

        borrowed_backbone = self.backbone is not None
        if self.backbone is None:
            self.backbone = create_backbone(
                model_id=self.cfg.backbone,
                device=self.device,
                dtype_name=self.cfg.dtype,
                hf_endpoint=self.cfg.hf_endpoint,
                allow_noncommercial=self.cfg.allow_noncommercial_models,
                enable_loop_vggt=self.cfg.enable_loop_vggt,
                loop_vggt_k=self.cfg.loop_vggt_k,
            )
        elif hasattr(self.backbone, "set_loop_config"):
            from .backbones.loop_vggt import resolve_loop_config
            self.backbone.set_loop_config(
                resolve_loop_config(self.cfg.backbone, self.cfg.enable_loop_vggt, self.cfg.loop_vggt_k)
            )

        qmode = getattr(self.backbone, "quantization_mode", None)
        if qmode == "fp8_e4m3fn" and "FP8" not in self.device_label:
            self.device_label = f"{self.device_label} · FP8"
        lcfg = getattr(self.backbone, "loop_config", None)
        if lcfg is not None and getattr(lcfg, "active", False) and "Loop" not in self.device_label:
            self.device_label = f"{self.device_label} · Loop K={lcfg.stages}"

        self.cfg.k, self.cfg.n_pool = self._initial_cache
        # VGGT-Omega uses DINOv3 patch_size=16 (unlike DA3/VGGT-1B patch_size=14)
        if self.cfg.backbone == "vggt-omega":
            self.cfg.patch_size = 16

        decode_settings = {}
        total_est, image_size, frame_iter = _iter_input_frames(input_info, self.cfg, decode_settings=decode_settings)
        pose_graph = Sim3PoseGraph(huber_delta=self.cfg.huber_delta)
        window = CacheWindow(self.cfg, self.device, image_size)
        # Bootstrap is a joint solve pinned to the first camera, so keep its
        # length stable across a rewind and respect the initial memory budget.
        init_goal = max(2, min(self.cfg.init_keyframes, self.cfg.k))
        loop_detector = LoopClosureDetector(self.cfg, self.device)

        keyframes: Dict[int, KeyframeRecord] = {}
        all_kf_ids: List[int] = []
        all_match_pts: Dict[int, torch.Tensor] = {}
        all_match_confs: Dict[int, torch.Tensor] = {}
        active_ids: List[int] = []
        active_local_poses: Dict[int, np.ndarray] = {}
        active_local_pts: Dict[int, torch.Tensor] = {}
        world_poses: Dict[int, np.ndarray] = {}
        kv_cache: Optional[KVCache] = None
        T_world_local = np.eye(4, dtype=np.float64)

        initialized = False
        init_committed = False
        map_reuse_count = 0
        loop_closure_count = 0
        rejected_outlier_count = 0
        rollback_count = 0
        reloc_count = 0
        kfs_since_opt = 0
        consec_rejected = 0
        consec_blur_skips = 0
        sensor_lock_count = 0
        sensor_bridge_count = 0
        recent_sharpness: List[float] = []
        recent_kf_steps: List[float] = []
        v_world_ema = np.zeros(3, dtype=np.float64)
        live_m_per_unit: Optional[float] = None
        last_valid_pose = np.eye(4, dtype=np.float64)
        last_valid_t_ms = 0.0
        gravity_world: Optional[np.ndarray] = None
        imu_attitude = (
            ImuAttitudeModel(
                input_info.telemetry,
                high_rate_imu=input_info.high_rate_imu,
                manifest=input_info.manifest,
            )
            if (input_info.telemetry or input_info.high_rate_imu is not None)
            else None
        )
        anchor_enu_0: Optional[Tuple[float, float, float]] = None
        imu_bad_streak = 0
        imu_grav_reject_streak = 0
        imu_only_reject_streak = 0
        # Startup button-tap swing filter: if recording is >5s with steady landscape/portrait roll,
        # skip the first <=2.5s of extreme pocket/shoe-pointing swing before initializing Frame 0!
        startup_steady_roll: Optional[float] = None
        startup_tel_times: Optional[np.ndarray] = None
        startup_tel_rolls: Optional[np.ndarray] = None
        startup_tel_pitches: Optional[np.ndarray] = None
        if input_info.telemetry and len(input_info.telemetry) >= 12 and input_info.telemetry[-1].t_rel_ms > 5000.0:
            from .georef import resolve_imu_steady_roll_deg
            startup_steady_roll = resolve_imu_steady_roll_deg(input_info.telemetry)
            valid_st = [r for r in input_info.telemetry if r.orientation_valid]
            if startup_steady_roll is not None and len(valid_st) >= 8:
                startup_tel_times = np.array([r.t_rel_ms for r in valid_st], dtype=np.float64)
                startup_tel_rolls = np.array([r.roll_deg for r in valid_st], dtype=np.float64)
                startup_tel_pitches = np.array([r.pitch_deg for r in valid_st], dtype=np.float64)
        last_kf_ckpt: Optional[dict] = None
        frames_after_last_kf = 999
        post_kf_bad_streak = 0
        next_kf_id = 0
        def _maybe_defrag_vram() -> None:
            if self.device.type != "cuda":
                return
            # Keep reusable allocator blocks unless the device is genuinely under pressure.
            reserved = torch.cuda.memory_reserved(self.device)
            if (reserved > 0.80 * torch.cuda.get_device_properties(self.device).total_memory
                    and reserved - torch.cuda.memory_allocated(self.device) > 512 * 1024 ** 2):
                torch.cuda.empty_cache()

        def _build_window(ids: List[int], current: Optional[torch.Tensor] = None, *, ranked=False):
            def build(selected):
                images = [keyframes[k].image_rgb_01 for k in selected]
                if current is not None:
                    images.append(current)
                return self.backbone.build_cache(torch.stack(images, dim=0))

            return window.build(ids, build, append_current=current is not None, recent_first=ranked)

        frame_timestamps_ms: List[float] = []
        frame_poses_world: List[np.ndarray] = []
        processed = 0
        t_track_start = time.perf_counter()

        # Cached GPU tensors for zero-copy, single-sync batched support tracking
        active_gpu_dirty = True
        support_ids: List[int] = []
        active_ref_poses_gpu64: Optional[torch.Tensor] = None
        active_ref_pts_stack: Optional[torch.Tensor] = None
        active_ref_conf_stack: Optional[torch.Tensor] = None
        T_wl_gpu64: Optional[torch.Tensor] = None

        def _ensure_active_gpu_cache() -> None:
            nonlocal active_gpu_dirty, active_ref_poses_gpu64, active_ref_pts_stack, active_ref_conf_stack, T_wl_gpu64
            if not active_gpu_dirty or not active_ids:
                return
            # The KV cache can outlive a turn. Only local frames may vote to continue tracking.
            allowed = local_candidates(all_kf_ids, world_poses, self.cfg)
            support_ids[:] = [k for k in active_ids if k in allowed] or [all_kf_ids[-1]]
            active_ref_poses_gpu64 = torch.from_numpy(
                np.stack([world_poses[k] for k in support_ids], axis=0).astype(np.float64)
            ).to(device=self.device, non_blocking=True)
            active_ref_pts_stack = torch.stack([keyframes[k].match_pts_dev for k in support_ids], dim=0)
            active_ref_conf_stack = torch.stack([keyframes[k].match_conf_dev for k in support_ids], dim=0)
            T_wl_gpu64 = torch.from_numpy(T_world_local.astype(np.float64)).to(device=self.device, non_blocking=True)
            active_gpu_dirty = False

        def _add_kf_record(
            kf_id: int,
            f_idx: int,
            t_ms: float,
            img_cpu: torch.Tensor,
            pts_t: torch.Tensor,
            conf_t: torch.Tensor,
            intr_t: Optional[torch.Tensor],
            raw_desc: torch.Tensor,
            pts_cpu: Optional[torch.Tensor] = None,
            conf_cpu: Optional[torch.Tensor] = None,
            intr_np: Optional[np.ndarray] = None,
        ) -> KeyframeRecord:
            desc = loop_detector.compute_descriptor(img_cpu, raw_desc)
            H_kf, W_kf = pts_t.shape[0], pts_t.shape[1]
            ms = compute_match_stride(H_kf, W_kf)
            # A strided tensor view would keep the entire multi-frame GPU output alive.
            match_pts_dev = pts_t[::ms, ::ms].detach().float().contiguous().to(device=self.device, non_blocking=True)
            match_conf_dev = conf_t[::ms, ::ms].detach().float().contiguous().to(device=self.device, non_blocking=True)
            p_cpu = pts_cpu if pts_cpu is not None else pts_t.detach().float().cpu()
            c_cpu = conf_cpu if conf_cpu is not None else conf_t.detach().float().cpu()
            # A keyframe can outlive its support window. Never pin all the
            # other cameras' depth maps through a single row of a joint output.
            if p_cpu.untyped_storage().nbytes() > p_cpu.numel()*p_cpu.element_size():
                p_cpu = p_cpu.clone()
            if c_cpu.untyped_storage().nbytes() > c_cpu.numel()*c_cpu.element_size():
                c_cpu = c_cpu.clone()
            i_np = intr_np if intr_np is not None else (intr_t.detach().float().cpu().numpy() if intr_t is not None else None)
            if i_np is None:
                i_np = _validated_intrinsics(p_cpu, c_cpu, self.cfg.tau_conf)
            kf = KeyframeRecord(
                kf_id=kf_id,
                frame_idx=f_idx,
                source_frame_idx=decode_settings["plan"].source_index(f_idx) if input_info.video_path else f_idx,
                dense_extra_frames=dense_extra,
                timestamp_ms=t_ms,
                image_rgb_01=img_cpu.detach().float().cpu(),
                pointmap=p_cpu,
                confidence=c_cpu,
                weight_sum=c_cpu.clone(),
                obs_count=torch.ones_like(c_cpu, dtype=torch.int16),
                intrinsic=i_np,
                descriptor=desc,
                match_pts_dev=match_pts_dev,
                match_conf_dev=match_conf_dev,
            )
            keyframes[kf_id] = kf
            all_kf_ids.append(kf_id)
            all_match_pts[kf_id] = match_pts_dev
            all_match_confs[kf_id] = match_conf_dev
            loop_detector.register_keyframe(kf_id, desc)
            return kf

        def _preview_context(ids: List[int]):
            # The producer can rewind or reinitialize before dispatch. Freeze
            # the selected records and poses, sharing the immutable tensor data.
            if len(ids) > 80:
                ids = [ids[i] for i in np.linspace(0, len(ids) - 1, 80, dtype=int)]
            records = {}
            for k in ids:
                with keyframes[k].lock:
                    record = copy.copy(keyframes[k])
                    record.match_pts_dev = record.match_conf_dev = record.pending_match_cpu = None
                    records[k] = record
            return list(ids), records, {k: world_poses[k].copy() for k in ids}

        def _alloc_kf_id() -> int:
            nonlocal next_kf_id
            kid = next_kf_id
            next_kf_id += 1
            return kid

        def _is_sensor_auth() -> bool:
            return (
                imu_attitude is not None
                and imu_attitude.calibrated
                and (not getattr(imu_attitude, "yaw_corrupted", False))
            )

        def _authoritative_imu_rot(
            ref_pose_w: np.ndarray,
            ref_t_ms: float,
            cur_t_ms: float,
            visual_R_w: Optional[np.ndarray] = None,
            allow_micro_trim: bool = False,
        ) -> Optional[np.ndarray]:
            """Compute authoritative 3D camera rotation directly from recorded software IMU telemetry.

            - Gravity (pitch/roll) is strictly locked to recorded Earth-Up (0.0 deg vertical tilt drift!).
            - Horizontal heading follows recorded relative IMU delta anchored continuously to recorded
              absolute azimuth so turns/stairs/glass/blank walls can NEVER deviate or explode.
            - When visual overlap is crisp and agrees within <= 5 deg, allows at most +/- 2.0 deg pure
              yaw micro-trim for millimeter wall stitching without ever fighting recorded direction.
            """
            if imu_attitude is None or not imu_attitude.calibrated:
                return None
            yaw_clean = imu_attitude.query_is_yaw_clean(cur_t_ms)
            R_abs = imu_attitude.query_world_rot(cur_t_ms)
            dR_rel = imu_attitude.query_relative_rot(ref_t_ms, cur_t_ms)
            _, R_ref_w, _ = sim3_to_sRt(ref_pose_w)

            # When legacy compass yaw is corrupted (gimbal-lock or magnetometer spikes), NEVER feed
            # corrupted azimuth into orientation! Return visual yaw + exact gravity lock (or None).
            if not yaw_clean:
                if visual_R_w is not None:
                    return imu_attitude.lock_rot_to_gravity(visual_R_w, cur_t_ms)
                return None

            if R_abs is None and dR_rel is None:
                return None
            if R_abs is None:
                R_base = R_ref_w @ dR_rel  # type: ignore[operator]
            elif dR_rel is None:
                R_base = R_abs.copy()
            else:
                R_rel = R_ref_w @ dR_rel
                w_diff = so3_log(R_rel.T @ R_abs)
                diff_deg = math.degrees(float(np.linalg.norm(w_diff)))
                pull = (0.45 if imu_attitude.is_high_rate else 0.20) if diff_deg <= 12.0 else (0.75 if imu_attitude.is_high_rate else 0.45)
                R_base = R_rel @ so3_exp(pull * w_diff)

            # Enforce 0.0 deg gravity tilt error from recorded accelerometer/gyro!
            R_base = imu_attitude.lock_rot_to_gravity(R_base, cur_t_ms)

            if allow_micro_trim and visual_R_w is not None:
                # True VIO Complementary Fusion:
                # - 100 Hz raw 6-axis Game-RV has <1 ms lag -> tight +/- 2.5 deg visual wall-stitching trim.
                # - Legacy 15 Hz filtered telemetry has ~3 deg phase lag -> allow up to +/- 6.0 deg pure-yaw
                #   trim on clean overlapping multi-view frames so walls stay razor-sharp (0.1 deg) while
                #   still preventing ANY long-term drift or 15+ deg wrong turns!
                w_vis = so3_log(R_base.T @ visual_R_w)
                vis_deg = math.degrees(float(np.linalg.norm(w_vis)))
                max_accept = 6.0 if imu_attitude.is_high_rate else 11.0
                max_trim_deg = 2.5 if imu_attitude.is_high_rate else 6.0
                if vis_deg <= max_accept:
                    g_cam = imu_attitude.query_cam_gravity(cur_t_ms)
                    if g_cam is not None:
                        yaw_rad = float(np.dot(w_vis, g_cam))
                        max_trim = math.radians(max_trim_deg)
                        yaw_trim = float(np.clip(yaw_rad, -max_trim, max_trim))
                        R_base = R_base @ so3_exp(yaw_trim * g_cam)
            return R_base

        def _refresh_live_m_per_unit() -> Optional[float]:
            """Estimate live metric scale (meters per SLAM unit) from committed keyframes vs GNSS/Baro."""
            nonlocal live_m_per_unit
            if imu_attitude is None or not imu_attitude.calibrated or len(all_kf_ids) < 6:
                return live_m_per_unit
            ratios: List[float] = []
            sample_ids = all_kf_ids[:: max(1, len(all_kf_ids) // 24)]
            if sample_ids[-1] != all_kf_ids[-1]:
                sample_ids = list(sample_ids) + [all_kf_ids[-1]]
            pts_s: List[np.ndarray] = []
            pts_e: List[np.ndarray] = []
            haccs: List[float] = []
            for kid in sample_ids:
                pos_e = imu_attitude.query_sensor_pos_enu(keyframes[kid].timestamp_ms)
                if pos_e is None:
                    continue
                e, n, z, hacc, has_g = pos_e
                if not has_g:
                    continue
                pts_s.append(world_poses[kid][:3, 3])
                pts_e.append(np.array([e, n, z], dtype=np.float64))
                haccs.append(hacc)
            for i in range(len(pts_s)):
                for j in range(i + 2, len(pts_s)):
                    d_slam = float(np.linalg.norm(pts_s[j] - pts_s[i]))
                    if d_slam < 0.25:
                        continue
                    if max(haccs[i], haccs[j]) <= 7.5:
                        d_enu = float(np.linalg.norm(pts_e[j] - pts_e[i]))
                        if d_enu >= 2.5:
                            ratios.append(d_enu / d_slam)
                    else:
                        # Indoors: rely on high-precision barometric vertical displacement (stairs/ramps)
                        dz_baro = abs(float(pts_e[j][2] - pts_e[i][2]))
                        dz_slam = abs(float(np.dot(pts_s[j] - pts_s[i], imu_attitude.g_world)))
                        if dz_baro >= 1.5 and dz_slam >= 0.15:
                            ratios.append(dz_baro / dz_slam)
            if len(ratios) >= 4:
                med = float(np.median(ratios))
                if 0.05 <= med <= 50.0:
                    live_m_per_unit = med if live_m_per_unit is None else (0.7 * live_m_per_unit + 0.3 * med)
            return live_m_per_unit

        def _sensor_translation_prior_cam(
            ref_pose_w: np.ndarray,
            ref_t_ms: float,
            cur_t_ms: float,
            med_kf_s: float,
        ) -> np.ndarray:
            """Predict camera translation in `ref_pose_w`'s camera frame from recorded sensors + smooth velocity."""
            s_ref_l, R_ref_l, _ = sim3_to_sRt(ref_pose_w)
            dt_s = float(np.clip((cur_t_ms - ref_t_ms) / 1000.0, 0.02, 2.5))
            if imu_attitude is not None and imu_attitude.is_stationary(cur_t_ms):
                return np.zeros(3, dtype=np.float64)

            ang_spd = imu_attitude.query_angular_speed_deg_s(ref_t_ms, cur_t_ms) if imu_attitude is not None else 0.0
            # Humans slow translational velocity sharply during fast in-place turns (>35 deg/s)
            turn_damp = 0.15 if ang_spd > 40.0 else (0.40 if ang_spd > 20.0 else 0.60)
            dt_world = v_world_ema * (dt_s * turn_damp)
            max_step_w = max(med_kf_s * 1.15, 0.22)
            norm_v = float(np.linalg.norm(dt_world))
            if norm_v > max_step_w:
                dt_world = dt_world * (max_step_w / norm_v)

            if imu_attitude is not None and imu_attitude.calibrated:
                # Never inject noisy (+/-3-5m) raw smartphone GNSS horizontal jumps into single-frame
                # translation (causes multi-meter staircase/wall splits!); rely only on smooth barometer delta.
                m_per_u = _refresh_live_m_per_unit()
                p0 = imu_attitude.query_sensor_pos_enu(ref_t_ms)
                p1 = imu_attitude.query_sensor_pos_enu(cur_t_ms)
                if m_per_u is not None and p0 is not None and p1 is not None:
                    dz_m = p1[2] - p0[2]
                    if abs(dz_m) <= 2.2 * dt_s + 0.4:
                        g_u = imu_attitude.g_world
                        dt_horiz = dt_world - float(np.dot(dt_world, g_u)) * g_u
                        dt_world = dt_horiz + (dz_m / max(m_per_u, 1e-4)) * g_u

            return (R_ref_l.T @ dt_world) / max(s_ref_l, 1e-6)

        def _commit_sensor_guided_keyframe(
            cur_img_cpu: torch.Tensor,
            cur_f_idx: int,
            cur_t_ms: float,
            sharp_val: float,
            R_target_w: np.ndarray,
            med_kf_s: float,
            hint_dt_cam: Optional[np.ndarray] = None,
            hint_s_rel: float = 1.0,
        ) -> Tuple[KeyframeRecord, np.ndarray, str, str]:
            """Commit a 100% recorded-IMU-oriented keyframe when AI's multi-view pose head diverges.

            Uses Known-Rotation 3D Pointmap Alignment on a clean 2-view pair `(prev_kf, cur)` to recover
            exact translation & scale under fixed recorded `dR_imu`, or bridges cleanly with recorded
            sensor translation + refreshed single-view KV-Cache when rapid turns cause zero visual overlap.
            NEVER freezes or locks out point cloud generation, and NEVER lets AI flip the direction!
            """
            nonlocal kv_cache, active_ids, active_local_poses, active_local_pts, T_world_local
            nonlocal active_gpu_dirty, consec_rejected, consec_blur_skips, sensor_lock_count, sensor_bridge_count
            nonlocal last_kf_ckpt, frames_after_last_kf, post_kf_bad_streak, v_world_ema

            ref_kid = all_kf_ids[-1]
            ref_kf = keyframes[ref_kid]
            ref_pose_w = world_poses[ref_kid]
            ref_t_ms = ref_kf.timestamp_ms
            s_ref_l, R_ref_l, pos_ref_l = sim3_to_sRt(ref_pose_w)
            dR_imu = R_ref_l.T @ R_target_w

            # Clean 2-view inference against immediate previous healthy keyframe (~12ms on GPU)
            img_cur_b = cur_img_cpu.unsqueeze(0)
            pair_res = self.backbone.infer_pair(ref_kf.image_rgb_01.unsqueeze(0), img_cur_b)
            pair_poses_np = pair_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
            pair_pts_cpu = pair_res.pointmaps.detach().float().cpu()
            pair_conf_cpu = pair_res.confidences.detach().float().cpu()
            pair_intr_np = pair_res.intrinsics.detach().float().cpu().numpy() if pair_res.intrinsics is not None else None

            Z_pair = sim3_inv(pair_poses_np[0]) @ pair_poses_np[1]
            s_pair_rel, R_pair_rel, t_pair_rel = sim3_to_sRt(Z_pair)
            pair_rot_err_deg = math.degrees(float(np.linalg.norm(so3_log(dR_imu.T @ R_pair_rel))))

            # Compute scale factor between pair_res[0] and stored ref_kf pointmap so cur pointmap matches stored scale!
            with ref_kf.lock:
                ref_pm_np = ref_kf.pointmap.numpy().copy()
                ref_cf_np = ref_kf.confidence.numpy().copy()
                ref_K_np = ref_kf.intrinsic
            p0_z = pair_pts_cpu[0][..., 2].numpy()
            r0_z = ref_pm_np[..., 2]
            ok_z = np.isfinite(p0_z) & np.isfinite(r0_z) & (p0_z > 0.08) & (r0_z > 0.08) & (ref_cf_np >= self.cfg.tau_conf)
            if int(ok_z.sum()) >= 32:
                s_pair_to_ref = float(np.clip(np.median(r0_z[ok_z] / p0_z[ok_z]), 0.35, 3.0))
            else:
                s_pair_to_ref = 1.0

            cur_pm_np = pair_pts_cpu[1].numpy()
            cur_cf_np = pair_conf_cpu[1].numpy()

            # Build candidate translation initializations for Known-Rotation 3D alignment
            dt_prior = _sensor_translation_prior_cam(ref_pose_w, ref_t_ms, cur_t_ms, med_kf_s)
            dt_inits: List[np.ndarray] = [dt_prior, np.zeros(3, dtype=np.float64)]
            if pair_rot_err_deg <= 25.0:
                dt_inits.insert(0, t_pair_rel * s_pair_to_ref)
            if hint_dt_cam is not None:
                dt_inits.append(hint_dt_cam)

            s_rel, dt_cam, dR_ref_best, ov_frac, med_err = _align_translation_known_rotation(
                ref_pts_hw3=ref_pm_np,
                ref_conf_hw=ref_cf_np,
                ref_K=ref_K_np,
                cur_pts_hw3=cur_pm_np * np.float32(s_pair_to_ref),
                cur_conf_hw=cur_cf_np,
                dR_ref_from_cur=dR_imu,
                dt_inits=dt_inits,
                s_init=1.0,
                tau_conf=self.cfg.tau_conf,
                estimate_scale=False,
                max_rot_refine_deg=2.5 if (imu_attitude is not None and imu_attitude.is_high_rate) else 4.5,
            )

            max_step_cam = max(med_kf_s * 4.5, 0.32) / max(s_ref_l, 1e-4)
            aligned_ok = (ov_frac >= 0.08) and (med_err <= 0.28) and (float(np.linalg.norm(dt_cam)) <= max_step_cam)

            if aligned_ok:
                # Apply bounded ICP rotational snap (<=4.5 deg) while keeping recorded gravity 0.0 deg locked!
                R_final_w = R_ref_l @ dR_ref_best
                if imu_attitude is not None and imu_attitude.calibrated:
                    R_final_w = imu_attitude.lock_rot_to_gravity(R_final_w, cur_t_ms)
                R_target_w = R_final_w
                t_cur_w = pos_ref_l + s_ref_l * (R_ref_l @ dt_cam)
                # Normalize stored pointmap into ref scale so world scale stays smooth at s_ref_l * s_rel!
                cur_pts_scaled_cpu = pair_pts_cpu[1] * float(s_pair_to_ref)
                cur_pts_scaled_gpu = pair_res.pointmaps[1] * float(s_pair_to_ref)
                s_cur_w = s_ref_l * float(np.clip(s_rel, 0.78, 1.28))
                mode_tag = "SENSOR_LOCK"
                mode_note = f"传感器姿态锁定·点图对齐(重叠{ov_frac*100:.0f}%)"
                sensor_lock_count += 1
            else:
                # Zero-overlap rapid turn / blank wall / textureless ground tiles:
                # NEVER wildly extrapolate scale or large blind jumps; clamp translation tightly and
                # preserve multi-view anchor context so KV-Cache does not collapse to 1-2 views!
                del pair_res
                c1_res = self.backbone.build_cache(torch.cat([img_cur_b, img_cur_b], dim=0))
                c1_poses_np = c1_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
                c1_pts_cpu = c1_res.pointmaps[0].detach().float().cpu()
                c1_conf_cpu = c1_res.confidences[0].detach().float().cpu()
                c1_intr_np = c1_res.intrinsics[0].detach().float().cpu().numpy() if c1_res.intrinsics is not None else None
                # Freeze metric scale conservatively during zero-overlap bridges (prevents ground-tile scale blowup)
                s_cur_w = s_ref_l
                dt_blind = dt_prior.copy()
                blind_cap = max(med_kf_s * 0.35, 0.08) / max(s_ref_l, 1e-4)
                dt_blind_n = float(np.linalg.norm(dt_blind))
                if dt_blind_n > blind_cap:
                    dt_blind = dt_blind * (blind_cap / dt_blind_n)
                t_cur_w = pos_ref_l + s_ref_l * (R_ref_l @ dt_blind)
                new_pose_w = sim3_from_sRt(s_cur_w, R_target_w, t_cur_w)

                new_kid = _alloc_kf_id()
                prev_active_snap = list(active_ids)
                world_poses[new_kid] = new_pose_w.copy()
                kf_new = _add_kf_record(
                    new_kid, cur_f_idx, cur_t_ms, cur_img_cpu, c1_res.pointmaps[0], c1_res.confidences[0],
                    None, c1_res.descriptors[0],
                    pts_cpu=c1_pts_cpu, conf_cpu=c1_conf_cpu, intr_np=c1_intr_np,
                )
                # Try retaining recent healthy anchors alongside new_kid so active_ids stays multi-view (>=3)
                rebuilt_mv = False
                if len(all_kf_ids) >= 3:
                    nearby = local_candidates(all_kf_ids, world_poses, self.cfg, view=world_poses[new_kid])
                    cand_anchors = [k for k in all_kf_ids[-self.cfg.k:-1] if k in nearby]
                    if len(cand_anchors) >= 2:
                        try:
                            mv_ids = cand_anchors + [new_kid]
                            mv_ids, mv_res = _build_window(mv_ids)
                            mv_poses = mv_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
                            mv_pts = mv_res.pointmaps.detach().float().cpu()
                            mv_loc_p = {k: mv_poses[i] for i, k in enumerate(mv_ids)}
                            mv_loc_pts = {k: mv_pts[i] for i, k in enumerate(mv_ids)}
                            T_mv_wl, mv_err = self._estimate_local_to_world(
                                mv_ids, mv_loc_p, mv_loc_pts, world_poses, keyframes
                            )
                            if mv_err <= 0.32:
                                kv_cache = mv_res.kv_cache
                                active_ids = list(mv_ids)
                                active_local_poses = mv_loc_p
                                active_local_pts = mv_loc_pts
                                T_world_local = T_mv_wl
                                rebuilt_mv = True
                        except Exception:
                            rebuilt_mv = False
                if not rebuilt_mv:
                    kv_cache = c1_res.kv_cache
                    active_ids = [new_kid]
                    active_local_poses = {new_kid: c1_poses_np[0]}
                    active_local_pts = {new_kid: c1_pts_cpu}
                    T_world_local = new_pose_w @ sim3_inv(c1_poses_np[0])
                active_gpu_dirty = True
                consec_rejected = 0
                consec_blur_skips = 0
                sensor_bridge_count += 1
                recent_sharpness.append(sharp_val)
                step_w = float(np.linalg.norm(t_cur_w - pos_ref_l))
                if step_w > 1e-4:
                    recent_kf_steps.append(step_w)
                last_kf_ckpt = {"committed_kid": new_kid, "prev_active_ids": prev_active_snap}
                frames_after_last_kf = 0
                post_kf_bad_streak = 0

                wid = pose_graph.allocate_inference_id()
                pose_graph.add_keyframe(new_kid, new_pose_w)
                Z_bridge = sim3_inv(ref_pose_w) @ new_pose_w
                pose_graph.add_edge(Sim3FactorEdge(
                    i=ref_kid, j=new_kid, inference_id=wid, Z_ij=Z_bridge,
                    gamma_wi=1.0, gamma_wj=1.0, weight=0.6,
                ))
                if imu_attitude is not None and imu_attitude.calibrated:
                    g_c = imu_attitude.query_cam_gravity(cur_t_ms)
                    if g_c is not None and gravity_world is not None:
                        pose_graph.add_gravity_prior(new_kid, g_c, gravity_world, weight=4.5)
                    pose_graph.add_orientation_prior(new_kid, R_target_w, weight=3.5)
                return kf_new, new_pose_w, "SENSOR_BRIDGE", "传感器位姿桥接·连续建图"

            # Aligned cleanly under fixed recorded IMU rotation!
            new_pose_w = sim3_from_sRt(s_cur_w, R_target_w, t_cur_w)
            new_kid = _alloc_kf_id()
            prev_active_snap = list(active_ids)
            world_poses[new_kid] = new_pose_w.copy()
            kf_new = _add_kf_record(
                new_kid, cur_f_idx, cur_t_ms, cur_img_cpu, cur_pts_scaled_gpu, pair_res.confidences[1],
                None, pair_res.descriptors[1],
                pts_cpu=cur_pts_scaled_cpu, conf_cpu=pair_conf_cpu[1],
                intr_np=pair_intr_np[1] if pair_intr_np is not None else None,
            )

            # Prefer rebuilding a rich multi-view KV-Cache (4-6 anchors + new_kid) instead of collapsing
            # active_ids down to 2 views, which causes scale instability on textureless floors/stairs!
            rebuilt_mv_lock = False
            if len(all_kf_ids) >= 3:
                nearby = local_candidates(all_kf_ids, world_poses, self.cfg, view=world_poses[new_kid])
                cand_anchors = [k for k in all_kf_ids[-self.cfg.k:-1] if k in nearby]
                if len(cand_anchors) >= 2:
                    try:
                        mv_ids = cand_anchors + [new_kid]
                        mv_ids, mv_res = _build_window(mv_ids)
                        mv_poses = mv_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
                        mv_pts = mv_res.pointmaps.detach().float().cpu()
                        mv_loc_p = {k: mv_poses[i] for i, k in enumerate(mv_ids)}
                        mv_loc_pts = {k: mv_pts[i] for i, k in enumerate(mv_ids)}
                        T_mv_wl, mv_err = self._estimate_local_to_world(
                            mv_ids, mv_loc_p, mv_loc_pts, world_poses, keyframes
                        )
                        if mv_err <= 0.28:
                            kv_cache = mv_res.kv_cache
                            active_ids = list(mv_ids)
                            active_local_poses = mv_loc_p
                            active_local_pts = mv_loc_pts
                            T_world_local = T_mv_wl
                            rebuilt_mv_lock = True
                    except Exception:
                        rebuilt_mv_lock = False

            if not rebuilt_mv_lock:
                # Fallback: reuse 2-view KV-Cache when pair_res rotation wasn't wildly corrupted
                if pair_rot_err_deg <= 16.0:
                    kv_cache = pair_res.kv_cache
                    active_ids = [ref_kid, new_kid]
                    active_local_poses = {ref_kid: pair_poses_np[0], new_kid: pair_poses_np[1]}
                    active_local_pts = {ref_kid: pair_pts_cpu[0], new_kid: pair_pts_cpu[1]}
                    # pair_res local pointmaps are in unscaled pair units; include s_pair_to_ref in T_world_local!
                    T_world_local = sim3_from_sRt(s_cur_w * s_pair_to_ref, R_target_w, t_cur_w) @ sim3_inv(pair_poses_np[1])
                else:
                    del pair_res
                    c1_res = self.backbone.build_cache(torch.cat([img_cur_b, img_cur_b], dim=0))
                    c1_p0 = c1_res.poses_c2w[0].detach().float().cpu().numpy().astype(np.float64)
                    c1_pm0 = c1_res.pointmaps[0].detach().float().cpu()
                    z_a = cur_pts_scaled_cpu[..., 2].numpy()
                    z_b = c1_pm0[..., 2].numpy()
                    ok_ab = np.isfinite(z_a) & np.isfinite(z_b) & (z_a > 0.08) & (z_b > 0.08)
                    s_c1_to_kf = float(np.clip(np.median(z_a[ok_ab] / z_b[ok_ab]), 0.35, 3.0)) if int(ok_ab.sum()) >= 32 else 1.0
                    kv_cache = c1_res.kv_cache
                    active_ids = [new_kid]
                    active_local_poses = {new_kid: c1_p0}
                    active_local_pts = {new_kid: c1_pm0}
                    T_world_local = sim3_from_sRt(s_cur_w * s_c1_to_kf, R_target_w, t_cur_w) @ sim3_inv(c1_p0)

            active_gpu_dirty = True
            consec_rejected = 0
            consec_blur_skips = 0
            recent_sharpness.append(sharp_val)
            step_w = float(np.linalg.norm(t_cur_w - pos_ref_l))
            recent_kf_steps.append(step_w)
            dt_s_v = max((cur_t_ms - ref_t_ms) / 1000.0, 0.05)
            v_inst = (t_cur_w - pos_ref_l) / dt_s_v
            v_world_ema = 0.65 * v_world_ema + 0.35 * v_inst
            last_kf_ckpt = {"committed_kid": new_kid, "prev_active_ids": prev_active_snap}
            frames_after_last_kf = 0
            post_kf_bad_streak = 0

            wid = pose_graph.allocate_inference_id()
            pose_graph.add_keyframe(new_kid, new_pose_w)
            Z_locked = sim3_inv(ref_pose_w) @ new_pose_w
            pose_graph.add_edge(Sim3FactorEdge(
                i=ref_kid, j=new_kid, inference_id=wid, Z_ij=Z_locked,
                gamma_wi=1.0, gamma_wj=1.0, weight=1.0,
            ))
            if imu_attitude is not None and imu_attitude.calibrated:
                g_c = imu_attitude.query_cam_gravity(cur_t_ms)
                if g_c is not None and gravity_world is not None:
                    pose_graph.add_gravity_prior(new_kid, g_c, gravity_world, weight=4.5)
                pose_graph.add_orientation_prior(new_kid, R_target_w, weight=3.5)
            return kf_new, new_pose_w, mode_tag, mode_note

        def _check_imu_3axis_gate(
            ref_pose_w: np.ndarray,
            ref_t_ms: float,
            cand_pose_w: np.ndarray,
            cur_t_ms: float,
            yaw_limit_deg: float = 22.0,
            tilt_limit_deg: float = 16.0,
            total_limit_deg: float = 26.0,
            abs_grav_limit_deg: float = 18.0,
            check_abs_grav: bool = True,
        ) -> Tuple[bool, Optional[Tuple[float, float, float]], str]:
            """3-axis IMU horizontal (Yaw) + vertical (Pitch/Roll) hard orientation gate (drift-adaptive)."""
            nonlocal imu_grav_reject_streak, gravity_world
            if imu_attitude is None or not imu_attitude.calibrated:
                return True, None, ""
            _, R_ref, _ = sim3_to_sRt(ref_pose_w)
            _, R_cand, _ = sim3_to_sRt(cand_pose_w)
            dt_s = abs(cur_t_ms - ref_t_ms) / 1000.0
            disc = None
            yaw_ok_src = imu_attitude.query_is_yaw_clean(cur_t_ms) and imu_attitude.query_is_yaw_clean(ref_t_ms)
            if dt_s <= 12.0:
                disc = imu_attitude.rotation_discrepancy_deg(
                    R_ref, R_cand, ref_t_ms, cur_t_ms, gravity_world=gravity_world
                )
                if disc is not None:
                    tot_d, yaw_d, tilt_d = disc
                    eff_yaw = yaw_limit_deg + 2.5 * min(dt_s, 8.0)
                    eff_tilt = tilt_limit_deg + 1.2 * min(dt_s, 8.0)
                    eff_tot = total_limit_deg + 2.8 * min(dt_s, 8.0)
                    if yaw_ok_src:
                        if yaw_d > eff_yaw or tilt_d > eff_tilt or tot_d > eff_tot:
                            return False, disc, f"IMU方向拦截(水平偏{yaw_d:.0f}°/竖直偏{tilt_d:.0f}°)"
                    else:
                        if tilt_d > eff_tilt:
                            return False, disc, f"IMU重力倾角突变拦截(竖直偏{tilt_d:.0f}°)"
            if check_abs_grav and gravity_world is not None:
                g_cam = imu_attitude.query_cam_gravity(cur_t_ms)
                if g_cam is not None:
                    g_ang = math.degrees(
                        math.acos(np.clip(float((R_cand @ g_cam) @ gravity_world), -1.0, 1.0))
                    )
                    if g_ang > abs_grav_limit_deg:
                        imu_grav_reject_streak += 1
                        if imu_grav_reject_streak >= 6 and (disc is not None and disc[0] < 16.0):
                            # Long-sequence gradual visual tilt exceeded static frame-0 gravity_world -> re-anchor!
                            gravity_world = R_cand @ g_cam
                            gravity_world /= max(float(np.linalg.norm(gravity_world)), 1e-9)
                            imu_grav_reject_streak = 0
                            return True, disc, ""
                        return False, disc, f"IMU重力倾角拦截({g_ang:.0f}°)"
                    else:
                        imu_grav_reject_streak = 0
            return True, disc, ""

        def _rollback_last_keyframe() -> bool:
            """Undo a freshly committed keyframe if immediate subsequent frames prove it poisoned the map."""
            nonlocal last_kf_ckpt, active_ids, T_world_local, active_local_poses, active_local_pts
            nonlocal kv_cache, active_gpu_dirty, last_valid_pose, last_valid_t_ms
            nonlocal rollback_count, post_kf_bad_streak, frames_after_last_kf, consec_rejected
            if last_kf_ckpt is None or len(all_kf_ids) <= init_goal:
                return False
            bad_kid = int(last_kf_ckpt["committed_kid"])
            if bad_kid not in keyframes or all_kf_ids[-1] != bad_kid:
                last_kf_ckpt = None
                return False

            # Purge bad keyframe cleanly from all state structures & backend pose graph
            all_kf_ids.pop()
            keyframes.pop(bad_kid, None)
            world_poses.pop(bad_kid, None)
            all_match_pts.pop(bad_kid, None)
            all_match_confs.pop(bad_kid, None)
            pose_graph.remove_keyframe(bad_kid)
            loop_detector.unregister_keyframe(bad_kid)

            prev_active = [k for k in last_kf_ckpt["prev_active_ids"] if k in keyframes]
            if not prev_active:
                prev_active = list(all_kf_ids[-min(len(all_kf_ids), self.cfg.k) :])
            prev_active, rb_res = _build_window(prev_active)
            rb_poses_np = rb_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
            rb_pts_cpu = rb_res.pointmaps.detach().float().cpu()
            rb_loc_poses = {k: rb_poses_np[i] for i, k in enumerate(prev_active)}
            rb_loc_pts = {k: rb_pts_cpu[i] for i, k in enumerate(prev_active)}
            T_rb, _ = self._estimate_local_to_world(prev_active, rb_loc_poses, rb_loc_pts, world_poses, keyframes)

            kv_cache = rb_res.kv_cache
            active_ids = list(prev_active)
            active_local_poses = rb_loc_poses
            active_local_pts = rb_loc_pts
            T_world_local = T_rb
            active_gpu_dirty = True
            last_healthy = all_kf_ids[-1]
            last_valid_pose = world_poses[last_healthy].copy()
            last_valid_t_ms = keyframes[last_healthy].timestamp_ms
            last_kf_ckpt = None
            post_kf_bad_streak = 0
            frames_after_last_kf = 999
            consec_rejected = 1
            rollback_count += 1
            return True

        def _attempt_relocalization(
            cur_img_cpu: torch.Tensor,
            cur_desc: torch.Tensor,
            cur_t_ms: float,
            cur_f_idx: int,
            sharp_val: float,
            max_cands: int = 2,
            min_score: float = 0.20,
        ) -> Optional[Tuple[KeyframeRecord, np.ndarray]]:
            """When LOST, match against healthy historical keyframes & rebuild a clean KV-Cache."""
            nonlocal kv_cache, active_ids, active_local_poses, active_local_pts, T_world_local
            nonlocal active_gpu_dirty, consec_rejected, reloc_count, last_kf_ckpt, frames_after_last_kf, post_kf_bad_streak
            if not init_committed or len(all_kf_ids) < 3 or self.backbone is None:
                return None

            allowed = local_candidates(all_kf_ids, world_poses, self.cfg)
            cand_ids: List[int] = []
            for kid in loop_detector.retrieve_reloc_candidates(cur_desc, top_k=2, allowed_ids=allowed):
                if kid in keyframes and kid not in cand_ids:
                    cand_ids.append(kid)
            for kid in reversed(all_kf_ids[-2:]):
                if kid in allowed and kid in keyframes and kid not in cand_ids:
                    cand_ids.append(kid)
            if not cand_ids:
                return None

            img_cur_b = cur_img_cpu.unsqueeze(0)
            best_anchor: Optional[int] = None
            best_score = 0.0
            for anchor_id in cand_ids[:max_cands]:
                img_a = keyframes[anchor_id].image_rgb_01.unsqueeze(0)
                pair_res = self.backbone.infer_pair(img_a, img_cur_b)
                T_a = pair_res.poses_c2w[0].detach().float().cpu().numpy().astype(np.float64)
                T_b = pair_res.poses_c2w[1].detach().float().cpu().numpy().astype(np.float64)
                Z_ab = sim3_inv(T_a) @ T_b
                Z_ba = sim3_inv(Z_ab)
                cand_pose_est = world_poses[anchor_id] @ Z_ab

                # Verify 3-axis IMU consistency if available BEFORE expensive bidirectional match
                ok_imu, _, _ = _check_imu_3axis_gate(
                    world_poses[anchor_id],
                    keyframes[anchor_id].timestamp_ms,
                    cand_pose_est,
                    cur_t_ms,
                    yaw_limit_deg=26.0,
                    tilt_limit_deg=18.0,
                    total_limit_deg=30.0,
                    abs_grav_limit_deg=22.0,
                    check_abs_grav=(imu_grav_reject_streak < 4),
                )
                if not ok_imu:
                    del pair_res
                    continue

                T_ba_t = torch.from_numpy(Z_ba).to(device=self.device, dtype=torch.float32)
                p_ab, q_ab, _, _ = iterative_pointmap_match(
                    pair_res.pointmaps[0], pair_res.confidences[0],
                    pair_res.pointmaps[1], pair_res.confidences[1],
                    T_ba_t,
                    tau_conf=self.cfg.tau_conf,
                    dist_rel_thresh=self.cfg.match_dist_rel_thresh,
                    n_iters=self.cfg.match_gn_iters,
                )
                del pair_res
                score = min(p_ab, q_ab)
                if score >= min_score and score > best_score:
                    best_score = score
                    best_anchor = anchor_id

            if best_anchor is None:
                return None

            # Gather up to k-1 nearest healthy keyframes around best_anchor and rebuild a clean KV-Cache!
            c_anch = world_poses[best_anchor][:3, 3]
            radius = local_radius(all_kf_ids, world_poses, self.cfg.r_sp)
            sorted_near = sorted(
                (k for k in allowed if near_pose(world_poses[k], world_poses[best_anchor], radius, .1)),
                key=lambda k: float(np.linalg.norm(world_poses[k][:3, 3] - c_anch)),
            )
            H_reloc = sorted_near[: max(2, min(self.cfg.k - 1, len(sorted_near)))]
            if best_anchor not in H_reloc:
                H_reloc[0] = best_anchor

            H_reloc, r_res = _build_window(H_reloc, cur_img_cpu, ranked=True)
            r_poses_np = r_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
            r_pts_cpu = r_res.pointmaps.detach().float().cpu()
            r_conf_cpu = r_res.confidences.detach().float().cpu()
            r_intr_np = r_res.intrinsics.detach().float().cpu().numpy() if r_res.intrinsics is not None else None
            r_loc_poses = {k: r_poses_np[i] for i, k in enumerate(H_reloc)}
            r_loc_pts = {k: r_pts_cpu[i] for i, k in enumerate(H_reloc)}

            T_rl_wl, rl_err = self._estimate_local_to_world(H_reloc, r_loc_poses, r_loc_pts, world_poses, keyframes)
            last_i = len(H_reloc)
            p_new_loc = r_poses_np[last_i]
            reloc_pose_w = T_rl_wl @ p_new_loc

            ok_imu2, _, _ = _check_imu_3axis_gate(
                world_poses[best_anchor],
                keyframes[best_anchor].timestamp_ms,
                reloc_pose_w,
                cur_t_ms,
                yaw_limit_deg=25.0,
                tilt_limit_deg=18.0,
                total_limit_deg=28.0,
                abs_grav_limit_deg=18.0,
            )
            if (rl_err > 0.42 or not ok_imu2 or not plausible_recovery(
                    reloc_pose_w, last_valid_pose, all_kf_ids, world_poses, self.cfg, cur_t_ms-last_valid_t_ms)):
                return None

            new_kid = _alloc_kf_id()
            prev_active_snap = list(active_ids)
            kv_cache = r_res.kv_cache
            T_world_local = T_rl_wl
            world_poses[new_kid] = reloc_pose_w.copy()
            kf_new = _add_kf_record(
                new_kid, cur_f_idx, cur_t_ms, cur_img_cpu, r_res.pointmaps[last_i], r_res.confidences[last_i],
                None, r_res.descriptors[last_i],
                pts_cpu=r_pts_cpu[last_i], conf_cpu=r_conf_cpu[last_i],
                intr_np=r_intr_np[last_i] if r_intr_np is not None else None,
            )
            active_ids = list(H_reloc) + [new_kid]
            active_local_poses = dict(r_loc_poses)
            active_local_poses[new_kid] = p_new_loc
            active_local_pts = dict(r_loc_pts)
            active_local_pts[new_kid] = r_pts_cpu[last_i]
            active_gpu_dirty = True
            consec_rejected = 0
            recent_sharpness.append(sharp_val)
            reloc_count += 1
            last_kf_ckpt = {"committed_kid": new_kid, "prev_active_ids": prev_active_snap}
            frames_after_last_kf = 0
            post_kf_bad_streak = 0

            wid = pose_graph.allocate_inference_id()
            pose_graph.add_keyframe(new_kid, world_poses[new_kid])
            for k in H_reloc:
                Z_kt = sim3_inv(r_loc_poses[k]) @ p_new_loc
                edge = Sim3FactorEdge(i=k, j=new_kid, inference_id=wid, Z_ij=Z_kt, gamma_wi=1.0, gamma_wj=1.0)
                if pose_graph.edge_residual_norm(edge) < 0.35:
                    pose_graph.add_edge(edge)
            return kf_new, reloc_pose_w

        def _update_checkpoints_snapshot() -> List[dict]:
            snap = [
                {
                    "kf_id": int(kid),
                    "index": idx + 1,
                    "frame_idx": int(keyframes[kid].frame_idx),
                    "source_frame_idx": keyframes[kid].source_frame_idx,
                    "time_s": round(float(keyframes[kid].timestamp_ms) / 1000.0, 2),
                }
                for idx, kid in enumerate(all_kf_ids)
                if kid in keyframes
            ]
            with self._ctrl_lock:
                self._checkpoints_snapshot = snap
            return snap

        def _execute_manual_rewind(target_kf_id: int, skip_frames: int, dense_seconds: int) -> None:
            """Rewind pipeline state, KV-Cache, pose graph, 3D cloud, and video reader to a chosen healthy KF."""
            nonlocal all_kf_ids, active_ids, active_local_poses, active_local_pts, T_world_local
            nonlocal kv_cache, active_gpu_dirty, init_committed, last_valid_pose, last_valid_t_ms
            nonlocal frame_timestamps_ms, frame_poses_world, processed, frames_since_kf, consec_rejected
            nonlocal last_kf_ckpt, frames_after_last_kf, post_kf_bad_streak, frame_iter, iter_exhausted
            nonlocal total_est, dense_extra, ema_kf_gap, consec_blur_skips, kfs_since_opt, live_m_per_unit
            if target_kf_id not in all_kf_ids or self.backbone is None:
                return

            # Wait for any background CPU pointmap fusion tasks before purging keyframes
            fusion_worker.drain()

            pos = all_kf_ids.index(target_kf_id)
            chosen_kid = all_kf_ids[pos]

            for bad_kid in all_kf_ids[pos + 1 :]:
                keyframes.pop(bad_kid, None)
                world_poses.pop(bad_kid, None)
                all_match_pts.pop(bad_kid, None)
                all_match_confs.pop(bad_kid, None)
                pose_graph.remove_keyframe(bad_kid)
                loop_detector.unregister_keyframe(bad_kid)
            all_kf_ids = all_kf_ids[: pos + 1]

            target_kf = keyframes[chosen_kid]
            cutoff_ms = target_kf.timestamp_ms
            keep_n = 0
            for ts_v in frame_timestamps_ms:
                if ts_v <= cutoff_ms + 1.0:
                    keep_n += 1
                else:
                    break
            frame_timestamps_ms = frame_timestamps_ms[: max(keep_n, 1)]
            frame_poses_world = frame_poses_world[: max(keep_n, 1)]

            # Rebuild clean KV-Cache ending at chosen_kid
            allowed = local_candidates(all_kf_ids, world_poses, self.cfg, view=world_poses[chosen_kid])
            win_ids = [k for k in all_kf_ids[-self.cfg.k:] if k in allowed]
            if len(win_ids) == 1:
                k0 = win_ids[0]
                img0_b = keyframes[k0].image_rgb_01.unsqueeze(0)
                rb_res = self.backbone.build_cache(torch.cat([img0_b, img0_b], dim=0))
                p0_loc = rb_res.poses_c2w[0].detach().float().cpu().numpy().astype(np.float64)
                kv_cache = rb_res.kv_cache
                active_ids = [k0]
                active_local_poses = {k0: p0_loc}
                active_local_pts = {k0: rb_res.pointmaps[0].detach().float().cpu()}
                T_world_local, _ = self._estimate_local_to_world(
                    active_ids, active_local_poses, active_local_pts, world_poses, keyframes,
                )
            else:
                win_ids, rb_res = _build_window(win_ids)
                rb_poses_np = rb_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
                rb_pts_cpu = rb_res.pointmaps.detach().float().cpu()
                rb_loc_poses = {k: rb_poses_np[i] for i, k in enumerate(win_ids)}
                rb_loc_pts = {k: rb_pts_cpu[i] for i, k in enumerate(win_ids)}
                T_rb, _ = self._estimate_local_to_world(win_ids, rb_loc_poses, rb_loc_pts, world_poses, keyframes)
                kv_cache = rb_res.kv_cache
                active_ids = list(win_ids)
                active_local_poses = rb_loc_poses
                active_local_pts = rb_loc_pts
                T_world_local = T_rb

            init_committed = len(all_kf_ids) >= init_goal
            active_gpu_dirty = True
            consec_rejected = 0
            frames_since_kf = 0
            last_kf_ckpt = None
            frames_after_last_kf = 999
            post_kf_bad_streak = 0
            last_valid_pose = world_poses[chosen_kid].copy()
            last_valid_t_ms = target_kf.timestamp_ms

            # Do not let recent motion, blur or speculative frames from the discarded tail
            # immediately trigger the same failure when resuming at the selected anchor.
            recent_kf_steps[:] = [float(np.linalg.norm(world_poses[j][:3, 3] - world_poses[i][:3, 3]))
                                  for i, j in zip(all_kf_ids, all_kf_ids[1:])][-20:]
            recent_sharpness.clear()
            v_world_ema.fill(0)
            live_m_per_unit = None
            ema_kf_gap = 3.5
            consec_blur_skips = kfs_since_opt = 0
            dense_extra = target_kf.dense_extra_frames
            seek_idx = int(target_kf.frame_idx) + 1
            if not input_info.video_path:
                seek_idx += skip_frames
            if hasattr(frame_iter, "close"):
                frame_iter.close()
            pending_frames.clear()
            iter_exhausted = False
            total_est, _, frame_iter = _iter_input_frames(
                input_info, self.cfg, start_frame_idx=seek_idx, decode_settings=decode_settings,
                after_raw=target_kf.source_frame_idx, skip_frames=skip_frames, dense_seconds=dense_seconds,
            )
            processed = seek_idx

            ckpts = _update_checkpoints_snapshot()
            kf_rgb_u8 = (
                target_kf.image_rgb_01.permute(1, 2, 0).numpy() * 255.0
            ).clip(0, 255).astype(np.uint8)
            skip_txt = f"（恢复后跳过 +{skip_frames} 帧）" if skip_frames > 0 else ""
            if dense_seconds and input_info.video_path:
                skip_txt += (f" · 局部按原帧率处理 {dense_seconds} 秒" if decode_settings["stride"] > 1
                             else " · 当前已使用原视频全部帧")
            _emit(
                PipelineProgress(
                    stage="paused" if self._is_paused else "tracking",
                    frame_idx=processed,
                    total_frames=max(total_est, processed),
                    fps=processed / max(time.perf_counter() - t_track_start, 1e-4),
                    vram_mb=self._vram_mb(),
                    keyframe_count=len(all_kf_ids),
                    active_cache_size=len(active_ids),
                    map_reuse_count=map_reuse_count,
                    loop_closure_count=loop_closure_count,
                    tracking_status="PAUSED" if self._is_paused else "REWIND",
                    message=f"已回溯至健康关键帧 #{pos + 1}（源帧 {target_kf.source_frame_idx}）{skip_txt}",
                    latest_pose=last_valid_pose[:3, 3].tolist(),
                    latest_pose_mat=_pose_to_mat12(last_valid_pose),
                    replace_cloud=True,
                    all_keyframes=[world_poses[k][:3, 3].tolist() for k in all_kf_ids],
                    all_keyframe_mats=[_pose_to_mat12(world_poses[k]) for k in all_kf_ids],
                    all_trajectory=[p[:3, 3].tolist() for p in frame_poses_world],
                    is_paused=self._is_paused,
                    checkpoints=ckpts,
                ),
                rgb_u8=kf_rgb_u8,
                cloud_task=("full_snap", _preview_context(all_kf_ids)),
            )

        pending_frames: "deque[Tuple[int, float, np.ndarray]]" = deque()
        iter_exhausted = False
        frames_since_kf = 0
        ema_kf_gap = 3.5

        def _pop_frame_batch(target_b: int) -> List[Tuple[int, float, np.ndarray]]:
            nonlocal iter_exhausted
            while len(pending_frames) < target_b and not iter_exhausted:
                try:
                    pending_frames.append(next(frame_iter))
                except StopIteration:
                    iter_exhausted = True
                    break
            avail = len(pending_frames)
            if avail == 0:
                return []
            # Keep speculative batch size strictly in {1, 2, 4} so we never capture odd tail CUDA graphs (e.g. B=3)
            if target_b >= 4 and avail >= 4:
                take = 4
            elif target_b >= 2 and avail >= 2:
                take = 2
            else:
                take = 1
            return [pending_frames.popleft() for _ in range(take)]

        fusion_worker = _CpuPointmapFusionWorker(self.cfg.fusion_depth_rel, self.cfg.fusion_ray_deg)
        try:
          while not self._cancel_requested:
            # Handle any queued manual rewind request immediately (even while running)
            req_rw: Optional[Tuple[int, int, int]] = None
            with self._ctrl_lock:
                if self._pending_rewind is not None:
                    req_rw = self._pending_rewind
                    self._pending_rewind = None
            if req_rw is not None and initialized:
                _execute_manual_rewind(*req_rw)

            # Handle interactive Pause state cleanly (0% GPU usage while paused; executes rewind live!)
            if not self._pause_event.is_set() and initialized:
                t_pause_begin = time.perf_counter()
                ckpts = _update_checkpoints_snapshot()
                _emit(PipelineProgress(
                    stage="paused",
                    frame_idx=processed,
                    total_frames=max(total_est, processed),
                    fps=processed / max(t_pause_begin - t_track_start, 1e-4),
                    vram_mb=self._vram_mb(),
                    keyframe_count=len(all_kf_ids),
                    active_cache_size=len(active_ids),
                    map_reuse_count=map_reuse_count,
                    loop_closure_count=loop_closure_count,
                    tracking_status="PAUSED",
                    message=f"已暂停（共 {len(all_kf_ids)} 个健康关键帧）· 可在下方回溯至任意正确位置后继续重建",
                    latest_pose=last_valid_pose[:3, 3].tolist(),
                    latest_pose_mat=_pose_to_mat12(last_valid_pose),
                    is_paused=True,
                    checkpoints=ckpts,
                ))
                while not self._pause_event.is_set() and not self._cancel_requested:
                    rw_in_pause: Optional[Tuple[int, int, int]] = None
                    with self._ctrl_lock:
                        if self._pending_rewind is not None:
                            rw_in_pause = self._pending_rewind
                            self._pending_rewind = None
                    if rw_in_pause is not None:
                        _execute_manual_rewind(*rw_in_pause)
                    time.sleep(0.05)
                t_track_start += (time.perf_counter() - t_pause_begin)
                # Resume can race the control poll. Consume a queued rewind before decoding.
                continue

            # --- Sec. 8 Initialisation: Frame 0 builds (I_0, I_0) cache with S_0 = I ---
            if not initialized:
                batch0 = _pop_frame_batch(1)
                if not batch0:
                    break
                f_idx, t_ms, rgb_u8 = batch0[0]
                processed += 1
                # Skip initial <=2.5s button-tap swing (e.g. phone pointed at ground / rotating into landscape)
                if (
                    startup_steady_roll is not None
                    and startup_tel_times is not None
                    and startup_tel_rolls is not None
                    and startup_tel_pitches is not None
                    and t_ms < 2500.0
                ):
                    s_idx = int(np.clip(np.searchsorted(startup_tel_times, t_ms), 0, len(startup_tel_times) - 1))
                    d_roll = abs(((float(startup_tel_rolls[s_idx]) - startup_steady_roll + 180.0) % 360.0) - 180.0)
                    cur_pitch = float(startup_tel_pitches[s_idx])
                    if d_roll > 28.0 or cur_pitch < -60.0:
                        continue
                img_cpu = _frame_to_tensor(rgb_u8)
                img_batch = img_cpu.unsqueeze(0)

                res0 = self.backbone.build_cache(torch.cat([img_batch, img_batch], dim=0))
                kv_cache = res0.kv_cache
                pose0_loc = res0.poses_c2w[0].detach().float().cpu().numpy().astype(np.float64)
                pts0_cpu = res0.pointmaps[0].detach().float().cpu()
                conf0_cpu = res0.confidences[0].detach().float().cpu()
                intr0_np = res0.intrinsics[0].detach().float().cpu().numpy() if res0.intrinsics is not None else None
                T_world_local = sim3_inv(pose0_loc)
                kf0_id = _alloc_kf_id()
                world_poses[kf0_id] = np.eye(4, dtype=np.float64)
                active_ids = [kf0_id]
                active_local_poses = {kf0_id: pose0_loc}
                active_local_pts = {kf0_id: pts0_cpu}
                _add_kf_record(
                    kf0_id, f_idx, t_ms, img_cpu, res0.pointmaps[0], res0.confidences[0],
                    None, res0.descriptors[0],
                    pts_cpu=pts0_cpu, conf_cpu=conf0_cpu, intr_np=intr0_np,
                )
                pose_graph.add_keyframe(kf0_id, world_poses[kf0_id])
                del res0
                frame_timestamps_ms.append(t_ms)
                frame_poses_world.append(world_poses[kf0_id].copy())
                last_valid_pose = world_poses[kf0_id].copy()
                last_valid_t_ms = t_ms
                recent_sharpness.append(_frame_sharpness(rgb_u8))
                initialized = True
                active_gpu_dirty = True

                _emit(PipelineProgress(
                    stage="tracking", frame_idx=processed, total_frames=max(total_est, processed),
                    fps=0.0, vram_mb=self._vram_mb(), keyframe_count=len(all_kf_ids),
                    active_cache_size=len(active_ids), map_reuse_count=0, loop_closure_count=0,
                    tracking_status="INIT", message="已完成首帧 KV-Cache 初始化",
                    latest_pose=world_poses[kf0_id][:3, 3].tolist(),
                    keyframe_pose=world_poses[kf0_id][:3, 3].tolist(),
                    latest_pose_mat=_pose_to_mat12(world_poses[kf0_id]),
                    keyframe_pose_mat=_pose_to_mat12(world_poses[kf0_id]),
                    checkpoints=_update_checkpoints_snapshot(),
                ), rgb_u8=rgb_u8, cloud_task=("kf_sample", _preview_context([kf0_id])))
                continue

            # Choose adaptive speculative batch size B in {1, 2, 4} to saturate GPU Tensor Cores
            # with near-zero wasted speculative frames near predicted keyframe boundaries!
            can_spec_batch = (
                init_committed
                and self.device.type == "cuda"
                and self.cfg.pixel_budget < 512
                and self.cfg.backbone in ("da3-small", "da3-base", "vggt-omega")
                and kv_cache is not None
                and kv_cache.num_ref_views >= 3
                and consec_rejected == 0
            )
            if can_spec_batch:
                rem_est = ema_kf_gap - float(frames_since_kf)
                # Use B=4 only on long smooth spans (high 4/4 hit rate); use B=2 right after KFs;
                # drop cleanly to B=1 near predicted KF boundaries for near-zero wasted speculative frames!
                if ema_kf_gap >= 7.5 and rem_est >= 5.0:
                    target_b = 4
                elif ema_kf_gap >= 3.0 and rem_est >= 2.2:
                    target_b = 2
                else:
                    target_b = 1
            else:
                target_b = 1

            frame_batch = _pop_frame_batch(target_b)
            if not frame_batch:
                break

            # --- Sec. 3.2 Local KV Tracking (Adaptive Speculative Batch B in {1, 2, 4}) ---
            assert kv_cache is not None
            imgs_cpu_list = [_frame_to_tensor(item[2]) for item in frame_batch]
            imgs_batch_tensor = torch.stack(imgs_cpu_list, dim=0)
            q_batch = self.backbone.query_cache_batch(imgs_batch_tensor, kv_cache)

            # Run inference concurrently with CPU fusion. Before geometric matching
            # publish a complete update, never a timing-dependent subset of views.
            fusion_worker.drain()
            if _sync_pending_match_caches():
                active_gpu_dirty = True
            _ensure_active_gpu_cache()
            assert active_ref_poses_gpu64 is not None and active_ref_pts_stack is not None
            assert active_ref_conf_stack is not None and T_wl_gpu64 is not None

            # Evaluate geometric support for ALL B frames back-to-back on GPU -> 1 single WDDM sync!
            poses_loc_gpu = torch.stack([q.pose_c2w for q in q_batch], dim=0)
            batch_poses_world, batch_sups = evaluate_geometric_support_batch(
                ref_kf_ids=support_ids,
                ref_poses_world_gpu64=active_ref_poses_gpu64,
                ref_pts_stack=active_ref_pts_stack,
                ref_conf_stack=active_ref_conf_stack,
                T_world_local_gpu64=T_wl_gpu64,
                cur_poses_local_gpu=poses_loc_gpu,
                cur_pts_list=[q.pointmap for q in q_batch],
                cur_conf_list=[q.confidence for q in q_batch],
                cfg=self.cfg,
                device=self.device,
            )

            for b_idx, (f_idx, t_ms, rgb_u8) in enumerate(frame_batch):
                if self._cancel_requested:
                    break
                img_cpu = imgs_cpu_list[b_idx]
                img_batch = img_cpu.unsqueeze(0)
                plan = decode_settings.get("plan")
                dense_now = plan is not None and plan.is_dense(f_idx)
                if dense_now and plan.source_index(f_idx) % plan.stride:
                    dense_extra += 1
                processed += 1

                cur_pose_world = batch_poses_world[b_idx]
                cur_pts = q_batch[b_idx].pointmap
                cur_conf = q_batch[b_idx].confidence
                sup = batch_sups[b_idx]

                status = "TRACKING"
                status_note = ""
                cloud_task: Optional[Tuple[str, object]] = None
                new_kf_pose_list: Optional[List[float]] = None
                new_kf_mat12: Optional[List[float]] = None
                replace_cloud = False
                all_kfs_snap: Optional[List[List[float]]] = None
                all_kf_mats_snap: Optional[List[List[float]]] = None
                all_traj_snap: Optional[List[List[float]]] = None

                # Guard against single-frame tracking teleport spikes AND 3-axis horizontal/vertical orientation flips!
                # In Sensor-Authoritative Mode (recorded GeoRelief IMU calibrated): NEVER freeze in LOST lockout;
                # clamp small tracking drift directly to recorded IMU rotation, and trigger immediate sensor-guided
                # keyframe mapping whenever AI diverges!
                tracking_outlier = False
                need_sensor_kf = False
                if frame_poses_world:
                    tr_step = float(np.linalg.norm(cur_pose_world[:3, 3] - last_valid_pose[:3, 3]))
                    med_kf_s = float(np.median(recent_kf_steps[-20:])) if len(recent_kf_steps) >= 4 else 0.25
                    tr_step_huge = tr_step > max(med_kf_s * 5.0, 0.32 if len(recent_kf_steps) >= 4 else 0.85)
                    if init_committed and len(all_kf_ids) >= 5:
                        tr_step_huge |= not plausible_recovery(cur_pose_world, last_valid_pose, all_kf_ids,
                                                               world_poses, self.cfg, t_ms-last_valid_t_ms)

                    if _is_sensor_auth() and init_committed:
                        R_imu_tr = _authoritative_imu_rot(
                            last_valid_pose,
                            last_valid_t_ms,
                            t_ms,
                            visual_R_w=sim3_to_sRt(cur_pose_world)[1],
                            allow_micro_trim=sup.is_sufficient and (not tr_step_huge),
                        )
                        if R_imu_tr is not None:
                            s_tr, R_vis_tr, t_tr = sim3_to_sRt(cur_pose_world)
                            tr_imu_err = math.degrees(float(np.linalg.norm(so3_log(R_imu_tr.T @ R_vis_tr))))
                            # Legacy 15Hz magnetometer near steel rebar/railings has larger heading bias than 100Hz 6-axis
                            tr_err_lim = 14.0 if (imu_attitude is not None and imu_attitude.is_high_rate) else 24.0
                            if (not tr_step_huge) and tr_imu_err <= tr_err_lim:
                                # Lock live camera frustum & tracking trajectory cleanly to recorded orientation!
                                # Normal coverage drops (not sup.is_sufficient) flow cleanly into multi-view LOCAL_MAP.
                                cur_pose_world = sim3_from_sRt(s_tr, R_imu_tr, t_tr)
                            else:
                                # Clamp runaway single-frame spike to last_valid_pose (prevents skyward blue zig-zags!)
                                # and let multi-view H_t LOCAL_MAP re-anchor cleanly.
                                need_sensor_kf = True
                                cur_pose_world = sim3_from_sRt(
                                    sim3_to_sRt(last_valid_pose)[0] if tr_step_huge else s_tr,
                                    R_imu_tr,
                                    last_valid_pose[:3, 3] if tr_step_huge else t_tr,
                                )
                        elif tr_step_huge:
                            need_sensor_kf = True
                            cur_pose_world = last_valid_pose.copy()
                    else:
                        if sup.is_sufficient and tr_step_huge:
                            tracking_outlier = True
                            status_note = "平移跳变拦截"
                        elif sup.is_sufficient and init_committed:
                            strong_visual = (sup.joint_coverage >= 0.42) and (sup.best_pairwise >= 0.50)
                            ok_tr_imu, _, imu_reason = _check_imu_3axis_gate(
                                last_valid_pose,
                                last_valid_t_ms,
                                cur_pose_world,
                                t_ms,
                                yaw_limit_deg=26.0,
                                tilt_limit_deg=20.0,
                                total_limit_deg=30.0,
                                abs_grav_limit_deg=22.0,
                                check_abs_grav=(not strong_visual),
                            )
                            if not ok_tr_imu:
                                tracking_outlier = True
                                status_note = imu_reason
                            else:
                                dt_step = max(t_ms - last_valid_t_ms, 1.0)
                                if dt_step < 450.0:
                                    _, R_lv, _ = sim3_to_sRt(last_valid_pose)
                                    _, R_cw, _ = sim3_to_sRt(cur_pose_world)
                                    vis_rot_deg = math.degrees(float(np.linalg.norm(so3_log(R_lv.T @ R_cw))))
                                    if vis_rot_deg > 58.0:
                                        tracking_outlier = True
                                        status_note = f"视觉旋转跳变拦截({vis_rot_deg:.0f}°)"
                        if tracking_outlier:
                            cur_pose_world = last_valid_pose.copy()
                            status = "LOST"
                            rejected_outlier_count += 1
                            consec_rejected += 1

                cache_changed = False
                if not sup.is_sufficient or tracking_outlier or need_sensor_kf:
                    # Initialisation phase (Sec. 8): joint solve on the bootstrap window.
                    if not init_committed:
                        if tracking_outlier:
                            pass
                        else:
                            new_kid = _alloc_kf_id()
                            joint_imgs = torch.stack([keyframes[k].image_rgb_01 for k in active_ids] + [img_cpu], dim=0)
                            m_res = self.backbone.build_cache(joint_imgs)
                            kv_cache = m_res.kv_cache

                            # Single batched GPU -> CPU readback for all views
                            m_poses_np = m_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
                            m_pts_cpu = m_res.pointmaps.detach().float().cpu()
                            m_conf_cpu = m_res.confidences.detach().float().cpu()
                            m_intr_np = m_res.intrinsics.detach().float().cpu().numpy() if m_res.intrinsics is not None else None

                            new_active = list(active_ids) + [new_kid]
                            p0_loc = m_poses_np[0]
                            T_world_local = sim3_inv(p0_loc)
                            active_local_poses = {}
                            active_local_pts = {}

                            for idx_a, kid in enumerate(active_ids):
                                p_loc = m_poses_np[idx_a]
                                active_local_poses[kid] = p_loc
                                pts_a = m_pts_cpu[idx_a]
                                conf_a = m_conf_cpu[idx_a]
                                active_local_pts[kid] = pts_a
                                world_poses[kid] = T_world_local @ p_loc
                                kf_a = keyframes[kid]
                                kf_a.pointmap = pts_a
                                kf_a.confidence = conf_a
                                kf_a.weight_sum = conf_a.clone()
                                kf_a.obs_count = torch.ones_like(conf_a, dtype=torch.int16)
                                kf_a.intrinsic = (
                                    m_intr_np[idx_a] if m_intr_np is not None
                                    else _validated_intrinsics(pts_a, conf_a, self.cfg.tau_conf)
                                )
                                H_a, W_a = pts_a.shape[0], pts_a.shape[1]
                                ms_a = compute_match_stride(H_a, W_a)
                                kf_a.match_pts_dev = m_res.pointmaps[idx_a, ::ms_a, ::ms_a].detach().float().contiguous().to(device=self.device, non_blocking=True)
                                kf_a.match_conf_dev = m_res.confidences[idx_a, ::ms_a, ::ms_a].detach().float().contiguous().to(device=self.device, non_blocking=True)
                                all_match_pts[kid] = kf_a.match_pts_dev
                                all_match_confs[kid] = kf_a.match_conf_dev

                            last_i = len(active_ids)
                            p_new_loc = m_poses_np[last_i]
                            active_local_poses[new_kid] = p_new_loc
                            active_local_pts[new_kid] = m_pts_cpu[last_i]
                            cur_pose_world = T_world_local @ p_new_loc
                            world_poses[new_kid] = cur_pose_world.copy()
                            _add_kf_record(
                                new_kid, f_idx, t_ms, img_cpu, m_res.pointmaps[last_i], m_res.confidences[last_i],
                                None, m_res.descriptors[last_i],
                                pts_cpu=m_pts_cpu[last_i], conf_cpu=m_conf_cpu[last_i],
                                intr_np=m_intr_np[last_i] if m_intr_np is not None else None,
                            )
                            active_ids = new_active
                            active_gpu_dirty = True
                            cache_changed = True
                            status = "INIT"
                            replace_cloud = True

                            if len(active_ids) >= init_goal:
                                wid = pose_graph.allocate_inference_id()
                                for kid in active_ids:
                                    pose_graph.add_keyframe(kid, world_poses[kid])
                                for a_i in range(len(active_ids) - 1):
                                    k1, k2 = active_ids[a_i], active_ids[a_i + 1]
                                    Z_12 = sim3_inv(active_local_poses[k1]) @ active_local_poses[k2]
                                    pose_graph.add_edge(Sim3FactorEdge(
                                        i=k1, j=k2, inference_id=wid, Z_ij=Z_12, gamma_wi=1.0, gamma_wj=1.0
                                    ))
                                imu_ready = False
                                if imu_attitude is not None and imu_attitude.has_data:
                                    init_ts = [keyframes[kid].timestamp_ms for kid in active_ids]
                                    init_Rs = [sim3_to_sRt(world_poses[kid])[1] for kid in active_ids]
                                    if imu_attitude.calibrate(init_ts, init_Rs):
                                        gravity_world = imu_attitude.g_world.copy()
                                        imu_ready = True
                                        for kid in active_ids[1:]:
                                            g_cam = imu_attitude.query_cam_gravity(keyframes[kid].timestamp_ms)
                                            if g_cam is not None:
                                                _, R_k, _ = sim3_to_sRt(world_poses[kid])
                                                g_ang = math.degrees(math.acos(np.clip(float((R_k @ g_cam) @ gravity_world), -1.0, 1.0)))
                                                if g_ang <= 12.0:
                                                    pose_graph.add_gravity_prior(kid, g_cam, gravity_world, weight=4.5)
                                            if imu_attitude.query_is_yaw_clean(keyframes[kid].timestamp_ms):
                                                R_im_k = imu_attitude.query_world_rot(keyframes[kid].timestamp_ms)
                                                if R_im_k is not None:
                                                    pose_graph.add_orientation_prior(kid, R_im_k, weight=3.5)
                                if not imu_ready:
                                    init_ups: List[np.ndarray] = []
                                    cam_ups: List[np.ndarray] = []
                                    for kid in active_ids:
                                        _, R_k, _ = sim3_to_sRt(world_poses[kid])
                                        cam_up_w = R_k @ np.array([0.0, -1.0, 0.0], dtype=np.float64)
                                        cam_ups.append(cam_up_w)
                                        dom = self._estimate_dominant_up_normal(
                                            keyframes[kid].pointmap.numpy(),
                                            keyframes[kid].confidence.numpy(),
                                            np.array([0.0, -1.0, 0.0], dtype=np.float64),
                                            self.cfg.tau_conf,
                                        )
                                        if dom is not None:
                                            init_ups.append(R_k @ dom[0])
                                    g_raw = np.mean(init_ups if len(init_ups) >= 2 else cam_ups, axis=0)
                                    g_n = float(np.linalg.norm(g_raw))
                                    if g_n > 1e-6:
                                        gravity_world = g_raw / g_n
                                init_committed = True
                                frames_since_kf = 0
                    else:
                        sharp = _frame_sharpness(rgb_u8)
                        med_sharp = float(np.median(recent_sharpness[-24:])) if len(recent_sharpness) >= 5 else sharp
                        is_blurred = (med_sharp > 20.0) and (sharp < 0.14 * med_sharp)
                        sensor_auth = _is_sensor_auth()

                        # In Pure-Visual mode, rollback freshly committed keyframe if immediate tracking collapses;
                        # in Sensor-Authoritative mode, orientations come from recorded IMU so never rollback-loop!
                        if (not sensor_auth) and frames_after_last_kf <= 3 and (tracking_outlier or sup.joint_coverage < 0.15):
                            post_kf_bad_streak += 1
                            if post_kf_bad_streak >= 2 and _rollback_last_keyframe():
                                status = "ROLLBACK"
                                status_note = "已自动回滚异常关键帧，恢复健康地图"
                                cur_pose_world = last_valid_pose.copy()
                                cache_changed = True
                                replace_cloud = True

                        # Pure-visual recovery branch (NEVER used to freeze Sensor-Authoritative mode!)
                        tried_reloc_branch = False
                        if (not sensor_auth) and status != "ROLLBACK" and (consec_rejected >= 2 or tracking_outlier):
                            if is_blurred and consec_blur_skips < 3:
                                tried_reloc_branch = True
                                consec_blur_skips += 1
                                consec_rejected += 1
                                status = "LOST"
                                cur_pose_world = last_valid_pose.copy()
                                status_note = "跳过运动模糊帧（防爆点云）"
                            elif (consec_rejected % 3 == 2) or (tracking_outlier and consec_rejected <= 2):
                                tried_reloc_branch = True
                                reloc_res = _attempt_relocalization(
                                    img_cpu,
                                    q_batch[b_idx].descriptor,
                                    t_ms,
                                    f_idx,
                                    sharp,
                                    max_cands=2,
                                    min_score=0.20,
                                )
                                if reloc_res is not None:
                                    _, reloc_pose_w = reloc_res
                                    cur_pose_world = reloc_pose_w
                                    cache_changed = True
                                    consec_blur_skips = 0
                                    status = "RELOC"
                                    status_note = f"重定位成功(#{reloc_count})，已接回健康地图"
                                    new_kf_pose_list = cur_pose_world[:3, 3].tolist()
                                    new_kf_mat12 = _pose_to_mat12(cur_pose_world)
                                else:
                                    consec_rejected += 1
                                    status = "LOST"
                                    cur_pose_world = last_valid_pose.copy()
                                    if not status_note:
                                        status_note = f"等待重定位({consec_rejected}) · 寻找重叠视图"
                            elif consec_rejected >= 10 and (not is_blurred):
                                # Only bridge a visual gap with verified overlap and a shared depth scale.
                                # A fresh single-frame map has no known pose in the existing world.
                                tried_reloc_branch = True
                                ref_kid_pv = all_kf_ids[-1]
                                ref_kf_pv = keyframes[ref_kid_pv]
                                ref_pose_pv = world_poses[ref_kid_pv]
                                pair_pv = self.backbone.infer_pair(ref_kf_pv.image_rgb_01.unsqueeze(0), img_batch)
                                T_a_pv = pair_pv.poses_c2w[0].detach().float().cpu().numpy().astype(np.float64)
                                T_b_pv = pair_pv.poses_c2w[1].detach().float().cpu().numpy().astype(np.float64)
                                Z_pv = sim3_inv(T_a_pv) @ T_b_pv
                                p_pv, q_pv, _, _ = iterative_pointmap_match(
                                    pair_pv.pointmaps[0], pair_pv.confidences[0],
                                    pair_pv.pointmaps[1], pair_pv.confidences[1],
                                    torch.from_numpy(sim3_inv(Z_pv)).to(device=self.device, dtype=torch.float32),
                                    tau_conf=self.cfg.tau_conf,
                                    dist_rel_thresh=self.cfg.match_dist_rel_thresh,
                                    n_iters=self.cfg.match_gn_iters,
                                )
                                s_zpv, _, _ = sim3_to_sRt(Z_pv)
                                pv_pts_cpu = pair_pv.pointmaps.detach().float().cpu()
                                pv_conf_cpu = pair_pv.confidences.detach().float().cpu()
                                pv_intr_np = pair_pv.intrinsics.detach().float().cpu().numpy() if pair_pv.intrinsics is not None else None
                                pair_to_world, pair_err = self._estimate_local_to_world(
                                    [ref_kid_pv], {ref_kid_pv: T_a_pv}, {ref_kid_pv: pv_pts_cpu[0]},
                                    world_poses, keyframes,
                                )
                                bridge_pose_w = pair_to_world @ T_b_pv
                                if (min(p_pv, q_pv) >= 0.12 and 0.65 <= s_zpv <= 1.55 and pair_err <= 0.15
                                        and plausible_recovery(bridge_pose_w, last_valid_pose, all_kf_ids,
                                                               world_poses, self.cfg, t_ms-last_valid_t_ms)):
                                    kv_cache = pair_pv.kv_cache
                                    new_kid_pv = _alloc_kf_id()
                                    world_poses[new_kid_pv] = bridge_pose_w.copy()
                                    _add_kf_record(
                                        new_kid_pv, f_idx, t_ms, img_cpu, pair_pv.pointmaps[1], pair_pv.confidences[1],
                                        None, pair_pv.descriptors[1],
                                        pts_cpu=pv_pts_cpu[1], conf_cpu=pv_conf_cpu[1],
                                        intr_np=pv_intr_np[1] if pv_intr_np is not None else None,
                                    )
                                    active_ids = [ref_kid_pv, new_kid_pv]
                                    active_local_poses = {ref_kid_pv: T_a_pv, new_kid_pv: T_b_pv}
                                    active_local_pts = {ref_kid_pv: pv_pts_cpu[0], new_kid_pv: pv_pts_cpu[1]}
                                    T_world_local = pair_to_world
                                    active_gpu_dirty = True
                                    cache_changed = True
                                    consec_rejected = 0
                                    consec_blur_skips = 0
                                    cur_pose_world = bridge_pose_w
                                    reloc_count += 1
                                    status = "RELOC"
                                    status_note = "纯视觉桥接恢复，继续建图"
                                    new_kf_pose_list = cur_pose_world[:3, 3].tolist()
                                    new_kf_mat12 = _pose_to_mat12(cur_pose_world)
                                    wid = pose_graph.allocate_inference_id()
                                    pose_graph.add_keyframe(new_kid_pv, bridge_pose_w)
                                    pose_graph.add_edge(Sim3FactorEdge(
                                        i=ref_kid_pv, j=new_kid_pv, inference_id=wid,
                                        Z_ij=sim3_inv(ref_pose_pv) @ bridge_pose_w,
                                        gamma_wi=1.0, gamma_wj=1.0, weight=0.6,
                                    ))
                                else:
                                    del pair_pv
                                    consec_rejected += 1
                                    status = "LOST"
                                    cur_pose_world = last_valid_pose.copy()
                            elif consec_rejected % 2 == 0:
                                tried_reloc_branch = True
                                consec_rejected += 1
                                status = "LOST"
                                cur_pose_world = last_valid_pose.copy()
                                if not status_note:
                                    status_note = f"防爆点云保护中({consec_rejected}) · 等待恢复"

                        if status != "ROLLBACK" and not tried_reloc_branch:
                            # Skip at most 2 consecutive severely motion-blurred frames in sensor-auth mode
                            if is_blurred and (consec_blur_skips < (2 if sensor_auth else 4)):
                                consec_blur_skips += 1
                                consec_rejected += 1
                                rejected_outlier_count += 1
                                cur_pose_world = last_valid_pose.copy()
                                status = "LOST"
                                status_note = "跳过运动模糊帧"
                                continue_local_map = False
                            else:
                                consec_blur_skips = 0
                                continue_local_map = True

                            if continue_local_map:
                                # --- Sec. 3.3 Historical Support View Selection ---
                                window.refresh()
                                H_t, cov_h, pair_h = select_historical_support_views(
                                    active_ids=active_ids,
                                    all_kf_ids=all_kf_ids,
                                    kf_poses_world=world_poses,
                                    kf_pointmaps=all_match_pts,
                                    kf_confs=all_match_confs,
                                    cur_pose_world=cur_pose_world,
                                    cur_pts=cur_pts,
                                    cur_conf=cur_conf,
                                    cfg=self.cfg,
                                    device=self.device,
                                    ref_already_strided=True,
                                    precomputed_active=sup,
                                )

                                # --- Sec. 3.4 Map Reuse Attempt ---
                                reused = False
                                if (
                                    self.cfg.enable_map_reuse
                                    and (not need_sensor_kf)
                                    and len(H_t) >= 2
                                    and cov_h >= self.cfg.tau_cov
                                    and pair_h >= self.cfg.tau_pair
                                ):
                                    H_t, cand_res = _build_window(H_t, ranked=True)
                                    cand_poses_np = cand_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
                                    cand_pts_cpu = cand_res.pointmaps.detach().float().cpu()
                                    cand_loc_poses = {k: cand_poses_np[idx_h] for idx_h, k in enumerate(H_t)}
                                    cand_loc_pts = {k: cand_pts_cpu[idx_h] for idx_h, k in enumerate(H_t)}
                                    T_cand_wl, cand_err = self._estimate_local_to_world(
                                        H_t, cand_loc_poses, cand_loc_pts, world_poses, keyframes
                                    )
                                    retrack = self.backbone.query_cache(img_batch, cand_res.kv_cache)
                                    re_pose_w = T_cand_wl @ retrack.pose_c2w.detach().float().cpu().numpy().astype(np.float64)
                                    h_pts = {k: all_match_pts[k] for k in H_t}
                                    h_conf = {k: all_match_confs[k] for k in H_t}
                                    val_sup = evaluate_geometric_support(
                                        ref_kf_ids=H_t,
                                        ref_poses_world=world_poses,
                                        ref_pointmaps=h_pts,
                                        ref_confs=h_conf,
                                        cur_pose_world=re_pose_w,
                                        cur_pts=retrack.pointmap,
                                        cur_conf=retrack.confidence,
                                        cfg=self.cfg,
                                        device=self.device,
                                        ref_already_strided=True,
                                    )
                                    ok_reuse_imu, _, _ = _check_imu_3axis_gate(
                                        last_valid_pose, last_valid_t_ms, re_pose_w, t_ms,
                                        yaw_limit_deg=20.0, tilt_limit_deg=14.0, total_limit_deg=22.0,
                                    )
                                    if (
                                        cand_err < 0.30
                                        and ok_reuse_imu
                                        and plausible_recovery(re_pose_w, last_valid_pose, all_kf_ids,
                                                               world_poses, self.cfg, t_ms-last_valid_t_ms)
                                        and val_sup.joint_coverage >= self.cfg.tau_cov
                                        and val_sup.best_pairwise >= self.cfg.tau_pair
                                    ):
                                        if sensor_auth:
                                            s_re, R_re, t_re = sim3_to_sRt(re_pose_w)
                                            R_im_re = _authoritative_imu_rot(
                                                last_valid_pose, last_valid_t_ms, t_ms,
                                                visual_R_w=R_re, allow_micro_trim=True,
                                            )
                                            if R_im_re is not None:
                                                re_pose_w = sim3_from_sRt(s_re, R_im_re, t_re)
                                        kv_cache = cand_res.kv_cache
                                        active_ids = list(H_t)
                                        active_local_poses = cand_loc_poses
                                        active_local_pts = cand_loc_pts
                                        T_world_local = T_cand_wl
                                        cur_pose_world = re_pose_w
                                        map_reuse_count += 1
                                        consec_rejected = 0
                                        reused = True
                                        active_gpu_dirty = True
                                        cache_changed = True
                                        status = "MAP_REUSE"
                                    del cand_res

                                # --- Sec. 3.5 Local Mapping (Sensor-Authoritative IMU Lock + Known-Rotation Recovery!) ---
                                if not reused:
                                    ref_kid = all_kf_ids[-1]
                                    ref_pose_w = world_poses[ref_kid]
                                    ref_t_ms = keyframes[ref_kid].timestamp_ms
                                    s_ref, R_ref_w, prev_kf_pos = sim3_to_sRt(ref_pose_w)
                                    med_kf_s = float(np.median(recent_kf_steps[-20:])) if len(recent_kf_steps) >= 4 else 0.30

                                    # Always attempt full multi-view H_t build_cache FIRST (much stronger than 2-view pair!)
                                    # and only fall back to _commit_sensor_guided_keyframe if multi-view alignment fails.
                                    direct_sensor_fallback = False

                                    if not direct_sensor_fallback:
                                        H_t, m_res = _build_window(H_t, img_cpu, ranked=True)

                                        g_depths = _fast_depth_scale_ratios_gpu(H_t, m_res.pointmaps)
                                        m_poses_np = m_res.poses_c2w.detach().float().cpu().numpy().astype(np.float64)
                                        m_pts_cpu = m_res.pointmaps.detach().float().cpu()
                                        m_conf_cpu = m_res.confidences.detach().float().cpu()
                                        m_intr_np = m_res.intrinsics.detach().float().cpu().numpy() if m_res.intrinsics is not None else None

                                        h_loc_poses = {k: m_poses_np[idx_h] for idx_h, k in enumerate(H_t)}
                                        h_loc_pts = {k: m_pts_cpu[idx_h] for idx_h, k in enumerate(H_t)}
                                        T_cand_wl, align_err = self._estimate_local_to_world(
                                            H_t, h_loc_poses, h_loc_pts, world_poses, keyframes
                                        )
                                        last_i = len(H_t)
                                        p_new_loc = m_poses_np[last_i]
                                        cand_pose_world = T_cand_wl @ p_new_loc

                                        s_cand, R_cand_w, cand_pos = sim3_to_sRt(cand_pose_world)
                                        cand_step = float(np.linalg.norm(cand_pos - prev_kf_pos))
                                        scale_ratio = s_cand / max(s_ref, 1e-6)
                                        dt_kf_ms = max(t_ms - ref_t_ms, 1.0)
                                        vis_rot_deg = math.degrees(float(np.linalg.norm(so3_log(R_ref_w.T @ R_cand_w))))

                                        bad_align = align_err > 0.40
                                        wild_jump = len(recent_kf_steps) >= 4 and (
                                            cand_step > max(med_kf_s * 5.0, 0.32)
                                            or not plausible_recovery(cand_pose_world, last_valid_pose, all_kf_ids,
                                                                      world_poses, self.cfg, t_ms-last_valid_t_ms)
                                        )
                                        scale_shock = not (0.68 <= scale_ratio <= 1.48)
                                        wild_vis_rot = ((dt_kf_ms < 600.0) and (vis_rot_deg > 58.0)) or (vis_rot_deg > 115.0)

                                        if sensor_auth:
                                            # Recorded software IMU is AUTHORITATIVE for camera orientation!
                                            R_target_w = _authoritative_imu_rot(
                                                ref_pose_w,
                                                ref_t_ms,
                                                t_ms,
                                                visual_R_w=R_cand_w,
                                                allow_micro_trim=(not bad_align and not scale_shock and not wild_jump),
                                            )
                                            imu_err_deg = (
                                                math.degrees(float(np.linalg.norm(so3_log(R_target_w.T @ R_cand_w))))
                                                if R_target_w is not None
                                                else 0.0
                                            )
                                            is_hi_rate = bool(imu_attitude is not None and imu_attitude.is_high_rate)
                                            imu_agree_lim = 14.0 if is_hi_rate else 24.0
                                            # On legacy 15Hz magnetometer scans (near steel stair railings/concrete rebar),
                                            # if multi-view geometry alignment is tight & smooth, trust visual yaw + exact
                                            # IMU gravity instead of letting magnetometer interference split the staircase!
                                            strong_mv_visual = (
                                                (not is_hi_rate)
                                                and (align_err <= 0.16)
                                                and (not wild_jump)
                                                and (not scale_shock)
                                                and (not wild_vis_rot)
                                                and (len(H_t) >= 3)
                                            )
                                            visual_agrees_with_imu = (
                                                (not bad_align)
                                                and (not wild_jump)
                                                and (not scale_shock)
                                                and (imu_err_deg <= imu_agree_lim)
                                            )
                                            if strong_mv_visual and (not visual_agrees_with_imu) and imu_attitude is not None:
                                                R_grav_locked = imu_attitude.lock_rot_to_gravity(R_cand_w, t_ms)
                                                cand_pose_world = sim3_from_sRt(s_cand, R_grav_locked, cand_pos)
                                                R_cand_w = R_grav_locked
                                                accept_visual_kf = True
                                                reject_reason = ""
                                            elif visual_agrees_with_imu and R_target_w is not None:
                                                # Lock rotation cleanly to recorded IMU while keeping crisp visual translation!
                                                if imu_err_deg > 2.5:
                                                    # Re-anchor translation cleanly under fixed R_target_w so walls stay sharp
                                                    hint_dt = (R_ref_w.T @ (cand_pos - prev_kf_pos)) / max(s_ref, 1e-6)
                                                    ref_kf_r = keyframes[ref_kid]
                                                    with ref_kf_r.lock:
                                                        r_pm = ref_kf_r.pointmap.numpy().copy()
                                                        r_cf = ref_kf_r.confidence.numpy().copy()
                                                        r_K = ref_kf_r.intrinsic
                                                    s_a, dt_a, dR_a, ov_a, err_a = _align_translation_known_rotation(
                                                        ref_pts_hw3=r_pm,
                                                        ref_conf_hw=r_cf,
                                                        ref_K=r_K,
                                                        cur_pts_hw3=m_pts_cpu[last_i].numpy() * np.float32(scale_ratio),
                                                        cur_conf_hw=m_conf_cpu[last_i].numpy(),
                                                        dR_ref_from_cur=R_ref_w.T @ R_target_w,
                                                        dt_inits=[hint_dt],
                                                        s_init=1.0,
                                                        tau_conf=self.cfg.tau_conf,
                                                        max_iters=4,
                                                        max_rot_refine_deg=3.0,
                                                    )
                                                    if ov_a >= 0.12 and err_a <= 0.24:
                                                        cand_pos = prev_kf_pos + s_ref * (R_ref_w @ dt_a)
                                                        cand_step = float(np.linalg.norm(cand_pos - prev_kf_pos))
                                                        R_target_w = R_ref_w @ dR_a
                                                        if imu_attitude is not None:
                                                            R_target_w = imu_attitude.lock_rot_to_gravity(R_target_w, t_ms)
                                                cand_pose_world = sim3_from_sRt(s_cand, R_target_w, cand_pos)
                                                R_cand_w = R_target_w
                                                accept_visual_kf = True
                                                reject_reason = ""
                                            elif R_target_w is not None:
                                                # AI pose head disagreed with recorded IMU (e.g. turn/wall/glass) ->
                                                # DO NOT REJECT & FREEZE! Lock orientation to recorded IMU & solve exact translation!
                                                del m_res
                                                hint_dt = (
                                                    (R_ref_w.T @ (cand_pos - prev_kf_pos)) / max(s_ref, 1e-6)
                                                    if (not wild_jump and not bad_align)
                                                    else None
                                                )
                                                _, pose_sg, tag_sg, note_sg = _commit_sensor_guided_keyframe(
                                                    cur_img_cpu=img_cpu,
                                                    cur_f_idx=f_idx,
                                                    cur_t_ms=t_ms,
                                                    sharp_val=sharp,
                                                    R_target_w=R_target_w,
                                                    med_kf_s=med_kf_s,
                                                    hint_dt_cam=hint_dt,
                                                    hint_s_rel=scale_ratio if (not scale_shock) else 1.0,
                                                )
                                                cur_pose_world = pose_sg
                                                cache_changed = True
                                                status = tag_sg
                                                status_note = note_sg
                                                new_kf_pose_list = cur_pose_world[:3, 3].tolist()
                                                new_kf_mat12 = _pose_to_mat12(cur_pose_world)
                                                accept_visual_kf = False
                                                reject_reason = ""
                                            else:
                                                accept_visual_kf = not (bad_align or wild_jump or scale_shock or wild_vis_rot)
                                                reject_reason = "IMU样本缺失"
                                        else:
                                            # Pure-Visual (or pre-IMU calibration) strict anti-explosion gate
                                            ok_imu_dir, imu_disc, imu_msg = _check_imu_3axis_gate(
                                                ref_pose_w, ref_t_ms, cand_pose_world, t_ms,
                                                yaw_limit_deg=22.0,
                                                tilt_limit_deg=16.0,
                                                total_limit_deg=26.0,
                                                abs_grav_limit_deg=18.0,
                                            )
                                            if bad_align or wild_jump or scale_shock or wild_vis_rot or (not ok_imu_dir):
                                                accept_visual_kf = False
                                                if not ok_imu_dir:
                                                    reject_reason = imu_msg
                                                elif bad_align:
                                                    reject_reason = f"点图对齐残差过高({align_err:.2f})"
                                                elif scale_shock:
                                                    reject_reason = f"尺度突变拦截({scale_ratio:.2f}x)"
                                                elif wild_vis_rot:
                                                    reject_reason = f"旋转突变拦截({vis_rot_deg:.0f}°)"
                                                else:
                                                    reject_reason = f"位移突变拦截({cand_step:.2f})"
                                            else:
                                                accept_visual_kf = True
                                                reject_reason = ""

                                        if (not accept_visual_kf) and (not cache_changed):
                                            consec_rejected += 1
                                            rejected_outlier_count += 1
                                            cur_pose_world = last_valid_pose.copy()
                                            status = "LOST"
                                            status_note = reject_reason
                                        elif accept_visual_kf:
                                            imu_only_reject_streak = 0
                                            new_kid = _alloc_kf_id()
                                            prev_active_snap = list(active_ids)
                                            consec_rejected = 0
                                            consec_blur_skips = 0
                                            recent_sharpness.append(sharp)
                                            recent_kf_steps.append(cand_step)
                                            dt_s_v = max(dt_kf_ms / 1000.0, 0.05)
                                            v_world_ema = 0.65 * v_world_ema + 0.35 * ((cand_pos - prev_kf_pos) / dt_s_v)
                                            kv_cache = m_res.kv_cache
                                            T_world_local = T_cand_wl
                                            cur_pose_world = cand_pose_world
                                            world_poses[new_kid] = cur_pose_world.copy()

                                            s_wl, _, _ = sim3_to_sRt(T_world_local)
                                            gammas: Dict[int, float] = {}
                                            for idx_h, k in enumerate(H_t):
                                                g_depth = g_depths[idx_h]
                                                fusion_worker.submit(
                                                    keyframes[k],
                                                    m_pts_cpu[idx_h],
                                                    m_conf_cpu[idx_h],
                                                    g_depth,
                                                )
                                                s_k, _, _ = sim3_to_sRt(world_poses[k])
                                                g_pose = float(np.clip(s_wl / max(s_k, 1e-6), 0.4, 2.5))
                                                gammas[k] = 0.7 * g_pose + 0.3 * float(np.clip(g_depth, 0.4, 2.5))

                                            kf_new = _add_kf_record(
                                                new_kid, f_idx, t_ms, img_cpu, m_res.pointmaps[last_i], m_res.confidences[last_i],
                                                None, m_res.descriptors[last_i],
                                                pts_cpu=m_pts_cpu[last_i], conf_cpu=m_conf_cpu[last_i],
                                                intr_np=m_intr_np[last_i] if m_intr_np is not None else None,
                                            )

                                            active_ids = list(H_t) + [new_kid]
                                            active_local_poses = dict(h_loc_poses)
                                            active_local_poses[new_kid] = p_new_loc
                                            active_local_pts = dict(h_loc_pts)
                                            active_local_pts[new_kid] = m_pts_cpu[last_i]
                                            active_gpu_dirty = True
                                            cache_changed = True
                                            last_kf_ckpt = {"committed_kid": new_kid, "prev_active_ids": prev_active_snap}
                                            frames_after_last_kf = 0
                                            post_kf_bad_streak = 0

                                            wid = pose_graph.allocate_inference_id()
                                            if (
                                                imu_attitude is not None
                                                and imu_attitude.has_data
                                                and (not imu_attitude.calibrated)
                                                and len(all_kf_ids) in (8, 10, 12, 16, 20, 28, 36)
                                            ):
                                                cal_ids = all_kf_ids[-12:]
                                                cal_ts = [keyframes[k].timestamp_ms for k in cal_ids]
                                                cal_Rs = [sim3_to_sRt(world_poses[k])[1] for k in cal_ids]
                                                if imu_attitude.calibrate(cal_ts, cal_Rs):
                                                    gravity_world = imu_attitude.g_world.copy()
                                                    imu_bad_streak = 0
                                                    for k in cal_ids[1:]:
                                                        g_c = imu_attitude.query_cam_gravity(keyframes[k].timestamp_ms)
                                                        if g_c is not None:
                                                            pose_graph.add_gravity_prior(k, g_c, gravity_world, weight=4.5)
                                                        if imu_attitude.query_is_yaw_clean(keyframes[k].timestamp_ms):
                                                            R_im_c = imu_attitude.query_world_rot(keyframes[k].timestamp_ms)
                                                            if R_im_c is not None:
                                                                pose_graph.add_orientation_prior(k, R_im_c, weight=3.5)

                                            used_imu_grav = False
                                            if imu_attitude is not None and imu_attitude.calibrated and gravity_world is not None:
                                                # Online 5 ms time-offset refinement once enough real turns exist!
                                                if (not imu_attitude.exact_frame_sync) and len(all_kf_ids) in (16, 28):
                                                    ref_ids = all_kf_ids[-min(len(all_kf_ids), 24) :]
                                                    imu_attitude.refine_time_offset(
                                                        [keyframes[k].timestamp_ms for k in ref_ids],
                                                        [sim3_to_sRt(world_poses[k])[1] for k in ref_ids],
                                                    )
                                                g_cam_imu = imu_attitude.query_cam_gravity(t_ms)
                                                if g_cam_imu is not None:
                                                    pose_graph.add_gravity_prior(new_kid, g_cam_imu, gravity_world, weight=4.5)
                                                    used_imu_grav = True
                                                if imu_attitude.query_is_yaw_clean(t_ms):
                                                    R_imu_w = _authoritative_imu_rot(ref_pose_w, ref_t_ms, t_ms)
                                                    if R_imu_w is not None:
                                                        # Stronger prior for zero-lag 100 Hz 6-axis; gentle anti-drift prior for 15 Hz
                                                        w_ori = 3.5 if imu_attitude.is_high_rate else 0.85
                                                        pose_graph.add_orientation_prior(new_kid, R_imu_w, weight=w_ori)

                                                # In-graph Barometer altitude prior only (smooth +/-0.15m vertical lock).
                                                # Never pull mid-SLAM PGO vertices with noisy (+/-4m) raw smartphone GNSS
                                                # (global RANSAC-Umeyama aligns cleanly at sequence end without tearing walls!).
                                                if anchor_enu_0 is None and all_kf_ids:
                                                    p0_e = imu_attitude.query_sensor_pos_enu(keyframes[all_kf_ids[0]].timestamp_ms)
                                                    if p0_e is not None:
                                                        anchor_enu_0 = (p0_e[0], p0_e[1], p0_e[2])
                                                m_u = _refresh_live_m_per_unit()
                                                if m_u is not None and anchor_enu_0 is not None:
                                                    pk_e = imu_attitude.query_sensor_pos_enu(t_ms)
                                                    if pk_e is not None:
                                                        _, _, zk, _, _ = pk_e
                                                        dz_w = (zk - anchor_enu_0[2]) / max(m_u, 1e-4)
                                                        offset = world_poses[new_kid][:3, 3] - world_poses[all_kf_ids[0]][:3, 3]
                                                        visual_m = float(offset @ gravity_world) * m_u
                                                        if _height_agrees(visual_m, zk - anchor_enu_0[2]):
                                                            pose_graph.add_altitude_prior(new_kid, dz_w, gravity_world, weight=0.55)
                                            if not used_imu_grav and gravity_world is not None:
                                                _, R_new_w, _ = sim3_to_sRt(world_poses[new_kid])
                                                exp_up_cam = R_new_w.T @ gravity_world
                                                dom_up = self._estimate_dominant_up_normal(
                                                    kf_new.pointmap.numpy(),
                                                    kf_new.confidence.numpy(),
                                                    exp_up_cam,
                                                    self.cfg.tau_conf,
                                                )
                                                if dom_up is not None:
                                                    pose_graph.add_gravity_prior(new_kid, dom_up[0], gravity_world, weight=dom_up[1])
                                            pose_graph.add_keyframe(new_kid, world_poses[new_kid])
                                            for k in H_t:
                                                Z_kt = sim3_inv(h_loc_poses[k]) @ p_new_loc
                                                edge = Sim3FactorEdge(
                                                    i=k, j=new_kid, inference_id=wid, Z_ij=Z_kt,
                                                    gamma_wi=gammas.get(k, 1.0), gamma_wj=1.0,
                                                )
                                                if pose_graph.edge_residual_norm(edge) < 0.30:
                                                    pose_graph.add_edge(edge)

                                            kfs_since_opt += 1
                                            status = "LOCAL_MAP"

                                            # --- Sec. 3.6 Loop Closure Retrieval & Verification ---
                                            # True revisits can be arbitrarily old, but must be spatially local.
                                            loop_radius = local_radius(all_kf_ids, world_poses, self.cfg.r_sp)
                                            loop_found = loop_detector.detect_and_verify(
                                                spatial_check=lambda k: near_pose(
                                                    world_poses[k], world_poses[new_kid], loop_radius, .1),
                                                cur_kf_id=new_kid,
                                                cur_img=img_cpu,
                                                cur_pts=kf_new.pointmap,
                                                cur_conf=kf_new.confidence,
                                                cur_desc=kf_new.descriptor,
                                                kf_images={k: keyframes[k].image_rgb_01 for k in all_kf_ids},
                                                kf_pointmaps={k: keyframes[k].pointmap for k in all_kf_ids},
                                                kf_confs={k: keyframes[k].confidence for k in all_kf_ids},
                                                has_edge_fn=pose_graph.has_edge,
                                                backbone=self.backbone,
                                            )
                                            if loop_found is not None:
                                                lwid = pose_graph.allocate_inference_id()
                                                pose_graph.add_edge(Sim3FactorEdge(
                                                    i=loop_found.i, j=loop_found.j, inference_id=lwid,
                                                    Z_ij=loop_found.Z_ij, gamma_wi=loop_found.gamma_wi,
                                                    gamma_wj=loop_found.gamma_wj, weight=2.0, is_loop=True,
                                                ))
                                                loop_closure_count += 1

                                            poses_updated = False
                                            if loop_found is not None or kfs_since_opt >= self.cfg.n_opt:
                                                backup_poses = {k: v.copy() for k, v in pose_graph.poses.items()}
                                                backup_betas = dict(pose_graph.log_betas)
                                                if loop_found is not None:
                                                    pose_graph.optimize(max_iters=10)
                                                else:
                                                    pose_graph.optimize_window(all_kf_ids[-36:], max_iters=6)

                                                pgo_sane = _pgo_update_is_continuous(
                                                    backup_poses, pose_graph.poses, all_kf_ids, loop=loop_found is not None
                                                )
                                                if pgo_sane:
                                                    for kid, opt_pose in pose_graph.poses.items():
                                                        if sensor_auth and imu_attitude is not None:
                                                            s_o, R_o, t_o = sim3_to_sRt(opt_pose)
                                                            R_o = imu_attitude.lock_rot_to_gravity(R_o, keyframes[kid].timestamp_ms)
                                                            opt_pose = sim3_from_sRt(s_o, R_o, t_o)
                                                            pose_graph.poses[kid] = opt_pose
                                                        world_poses[kid] = opt_pose.copy()
                                                    fusion_worker.drain()
                                                    T_world_local, _ = self._estimate_local_to_world(
                                                        active_ids, active_local_poses, active_local_pts, world_poses, keyframes
                                                    )
                                                    cur_pose_world = world_poses[new_kid].copy()
                                                    poses_updated = True
                                                else:
                                                    pose_graph.poses = backup_poses
                                                    pose_graph.log_betas = backup_betas
                                                kfs_since_opt = 0
                                            _maybe_defrag_vram()

                                            if poses_updated:
                                                replace_cloud = True
                                            else:
                                                new_kf_pose_list = cur_pose_world[:3, 3].tolist()
                                                new_kf_mat12 = _pose_to_mat12(cur_pose_world)

                # The active KV cache already has its own reference. Do not keep
                # rejected builds, full-resolution predictions or a second KV alive.
                m_res = None
                # Changed poses invalidate old preview points. Refresh periodically
                # as new observations also refine previously emitted keyframes.
                periodic_refresh = new_kf_pose_list is not None and len(all_kf_ids) % 16 == 0
                if preview_enabled and (replace_cloud or periodic_refresh):
                    new_kf_pose_list = new_kf_mat12 = None
                    all_kfs_snap = [world_poses[k][:3, 3].tolist() for k in all_kf_ids]
                    all_kf_mats_snap = [_pose_to_mat12(world_poses[k]) for k in all_kf_ids]
                    if replace_cloud:
                        all_traj_snap = list(all_kfs_snap)
                    replace_cloud = True
                    cloud_task = ("full_snap", _preview_context(all_kf_ids))
                elif preview_enabled and new_kf_pose_list is not None:
                    cloud_task = ("kf_sample", _preview_context(all_kf_ids[-9:]))

                if status not in ("LOST", "ROLLBACK"):
                    last_valid_pose = cur_pose_world.copy()
                    last_valid_t_ms = t_ms
                    if status == "TRACKING":
                        consec_rejected = 0
                        frames_after_last_kf += 1
                        post_kf_bad_streak = 0
                frame_timestamps_ms.append(t_ms)
                frame_poses_world.append(cur_pose_world.copy())

                if cache_changed:
                    if status in ("LOCAL_MAP", "MAP_REUSE", "RELOC", "SENSOR_LOCK", "SENSOR_BRIDGE"):
                        ema_kf_gap = 0.7 * ema_kf_gap + 0.3 * float(max(frames_since_kf + 1, 1))
                    frames_since_kf = 0
                else:
                    frames_since_kf += 1

                elapsed = max(time.perf_counter() - t_track_start, 1e-4)
                fps = processed / elapsed
                if preview_enabled:
                    base_msg = f"帧 {processed}/{max(total_est, processed)} · {len(all_kf_ids)} 关键帧 · 复用 {map_reuse_count} · 闭环 {loop_closure_count}"
                    if dense_now:
                        base_msg += f" · 局部逐帧纠错（额外 {dense_extra} 帧）"
                    if status_note:
                        base_msg = f"{base_msg} · {status_note}"
                    _emit(PipelineProgress(
                        stage="mapping" if status in ("LOCAL_MAP", "RELOC", "SENSOR_LOCK", "SENSOR_BRIDGE") else "tracking",
                        frame_idx=processed,
                        total_frames=max(total_est, processed),
                        fps=fps,
                        vram_mb=self._vram_mb(),
                        keyframe_count=len(all_kf_ids),
                        active_cache_size=len(active_ids),
                        map_reuse_count=map_reuse_count,
                        loop_closure_count=loop_closure_count,
                        tracking_status=status,
                        message=base_msg,
                        latest_pose=cur_pose_world[:3, 3].tolist(),
                        keyframe_pose=new_kf_pose_list,
                        latest_pose_mat=_pose_to_mat12(cur_pose_world),
                        keyframe_pose_mat=new_kf_mat12,
                        replace_cloud=replace_cloud,
                        all_keyframes=all_kfs_snap,
                        all_keyframe_mats=all_kf_mats_snap,
                        all_trajectory=all_traj_snap,
                        is_paused=self._is_paused,
                        checkpoints=_update_checkpoints_snapshot() if (new_kf_pose_list is not None or replace_cloud) else None,
                    ), rgb_u8=rgb_u8, cloud_task=cloud_task)

                # If this frame changed the KV cache (or was rejected/lost), return remaining speculative
                # frames to the front of pending_frames so they are re-queried against the right state!
                if cache_changed or (not sup.is_sufficient) or tracking_outlier or need_sensor_kf:
                    if b_idx + 1 < len(frame_batch):
                        for rem_item in reversed(frame_batch[b_idx + 1 :]):
                            pending_frames.appendleft(rem_item)
                    break
        finally:
            if hasattr(frame_iter, "close"):
                frame_iter.close()
            fusion_worker.close()
            # Release per-run GPU caches (KV tensors, active stacks, per-KF match caches, SALAD) immediately
            # so switching models or finishing a job never leaks GPU VRAM!
            kv_cache = None
            active_ref_poses_gpu64 = None
            active_ref_pts_stack = None
            active_ref_conf_stack = None
            T_wl_gpu64 = None
            all_match_pts.clear()
            all_match_confs.clear()
            for kf_rec in keyframes.values():
                kf_rec.match_pts_dev = None
                kf_rec.match_conf_dev = None
                kf_rec.pending_match_cpu = None
            if getattr(loop_detector, "_salad_model", None) is not None:
                loop_detector._salad_model = None
            if not borrowed_backbone:
                # Registry singleton remains the sole owner of the cached backbone;
                # never keep a dangling strong ref on KVSlamPipeline across jobs!
                self.backbone = None
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        t_slam_end = time.perf_counter()

        # Frames beyond the last keyframe are still in the live SLAM coordinate frame.
        tail_id = max(all_kf_ids, key=lambda k: keyframes[k].timestamp_ms) if all_kf_ids else None
        tail_anchor = world_poses[tail_id].copy() if tail_id is not None else None

        # --- Final Global Optimisation at sequence end ONLY when loops exist (or O(1) window refine) ---
        if init_committed and pose_graph.pending_updates > 0 and not self._cancel_requested:
            _emit(PipelineProgress(
                stage="optimizing", frame_idx=processed, total_frames=max(total_est, processed),
                fps=processed / max(t_slam_end - t_track_start, 1e-4),
                vram_mb=self._vram_mb(), keyframe_count=len(all_kf_ids),
                active_cache_size=len(active_ids), map_reuse_count=map_reuse_count,
                loop_closure_count=loop_closure_count, tracking_status="TRACKING",
                message="正在执行位姿图收尾平滑优化...",
            ))
            backup_poses = {k: v.copy() for k, v in pose_graph.poses.items()}
            if loop_closure_count > 0:
                pose_graph.optimize(max_iters=12)
            else:
                pose_graph.optimize_window(all_kf_ids[-36:], max_iters=6)
            pgo_ok = _pgo_update_is_continuous(
                backup_poses, pose_graph.poses, all_kf_ids, loop=loop_closure_count > 0
            )
            if pgo_ok:
                for kid, opt_pose in pose_graph.poses.items():
                    if _is_sensor_auth() and kid in keyframes:
                        s_o, R_o, t_o = sim3_to_sRt(opt_pose)
                        R_o = imu_attitude.lock_rot_to_gravity(R_o, keyframes[kid].timestamp_ms)
                        opt_pose = sim3_from_sRt(s_o, R_o, t_o)
                    world_poses[kid] = opt_pose.copy()

        for kf in keyframes.values():
            kf.intrinsic = _fused_intrinsic(kf.pointmap.numpy(), kf.intrinsic)
        refinement_stats = {}
        if self.cfg.refine_poses and len(all_kf_ids) >= 3 and not self._cancel_requested:
            _emit(PipelineProgress(
                stage="optimizing", frame_idx=processed, total_frames=max(total_est, processed),
                fps=processed / max(t_slam_end - t_track_start, 1e-4),
                vram_mb=self._vram_mb(), keyframe_count=len(all_kf_ids),
                active_cache_size=len(active_ids), map_reuse_count=map_reuse_count,
                loop_closure_count=loop_closure_count, tracking_status="TRACKING",
                message="正在用相邻图像与深度交叉校正相机位姿...",
            ))
            try:
                proposed, refinement_stats = refine_poses(
                    all_kf_ids, keyframes, world_poses, self.cfg.tau_conf,
                    gravity=gravity_world, cancelled=lambda: self._cancel_requested,
                )
                if proposed and _pgo_update_is_continuous(world_poses, proposed, all_kf_ids, loop=False):
                    world_poses.update(proposed)
                elif refinement_stats:
                    refinement_stats["accepted"] = False
            except (cv2.error, np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
                refinement_stats = {"accepted": False, "reason": type(exc).__name__}

        # Synchronize dense per-frame trajectory cleanly to final optimized keyframes (eliminates PGO
        # drift gaps & runaway tracking tails shooting off from the orange keyframe frustums!)
        if len(all_kf_ids) >= 2 and frame_poses_world:
            frame_poses_world = _sync_frame_poses(
                all_kf_ids, keyframes, world_poses, frame_timestamps_ms, frame_poses_world, tail_anchor,
            )

        # --- GeoRelief GNSS + Barometer ENU/WGS84 Alignment ---
        # Prefer keyframes when >= 6; otherwise use all tracked frames so even short/high-reuse scans georeference cleanly
        if len(all_kf_ids) >= 6:
            geo_ts_map = {kid: keyframes[kid].timestamp_ms for kid in all_kf_ids}
            geo_poses_map = world_poses
        else:
            geo_ts_map = {idx: ts for idx, ts in enumerate(frame_timestamps_ms)}
            geo_poses_map = {idx: pose for idx, pose in enumerate(frame_poses_world)}
        if self.cfg.enable_georef and input_info.telemetry:
            _emit(PipelineProgress(
                stage="georef", frame_idx=processed, total_frames=max(total_est, processed),
                fps=processed / max(time.perf_counter() - t_track_start, 1e-4),
                vram_mb=self._vram_mb(), keyframe_count=len(all_kf_ids),
                active_cache_size=len(active_ids), map_reuse_count=map_reuse_count,
                loop_closure_count=loop_closure_count, tracking_status="TRACKING",
                message="正在与 GeoRelief GNSS/气压遥测进行地理配准...",
            ))
            imu_dt = imu_attitude._tel_query_time(0.0) if (imu_attitude is not None and imu_attitude.calibrated) else 0.0
            georef = align_slam_to_georelief_enu(
                kf_timestamps_ms=geo_ts_map,
                kf_poses_slam=geo_poses_map,
                telemetry=input_info.telemetry,
                origin_lat=input_info.origin_lat,
                origin_lon=input_info.origin_lon,
                time_offset_ms=imu_dt,
                gravity_world=imu_attitude.g_world if imu_attitude is not None and imu_attitude.calibrated else None,
            )
            if imu_attitude is not None and imu_attitude.calibrated:
                if imu_attitude.is_high_rate:
                    rate_tag = "100Hz无磁6轴"
                elif getattr(imu_attitude, "yaw_corrupted", False):
                    rate_tag = "重力防歪(已剔除旧版罗盘跳变)"
                else:
                    rate_tag = "VIO互补融合"
                georef.message = (
                    f"{georef.message} · {rate_tag}(Δt={imu_attitude.time_offset_ms:+.0f}ms, "
                    f"重力误差{imu_attitude.init_grav_error_deg:.1f}°, 锁定{sensor_lock_count}/桥接{sensor_bridge_count})"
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
                message="纯视觉局部坐标系（未提供 GNSS 遥测）",
            )

        if georef.aligned:
            T_geo = georef.T_enu_slam
            for kid in list(world_poses.keys()):
                world_poses[kid] = T_geo @ world_poses[kid]
            frame_poses_world = [T_geo @ T for T in frame_poses_world]

        # --- Fuse & Clean Dense Point Cloud + High-Res DEM ---
        _emit(PipelineProgress(
            stage="postprocess", frame_idx=processed, total_frames=max(total_est, processed),
            fps=processed / max(time.perf_counter() - t_track_start, 1e-4),
            vram_mb=self._vram_mb(), keyframe_count=len(all_kf_ids),
            active_cache_size=len(active_ids), map_reuse_count=map_reuse_count,
            loop_closure_count=loop_closure_count, tracking_status="TRACKING",
            message="正在融合去噪稠密点云并生成高精度 DEM...",
        ))

        pts_clean, rgb_clean = self._fuse_dense_cloud(all_kf_ids, keyframes, world_poses)
        dem = build_dem_from_pointcloud(
            pts_clean,
            cell_size=self.cfg.dem_cell_size_m,
            z_axis=2 if georef.aligned else 1,
        )

        total_elapsed = max(time.perf_counter() - t0, 1e-4)
        avg_fps = processed / max(t_slam_end - t_track_start, 1e-4)
        final_stage = "cancelled" if self._cancel_requested else "done"
        _emit(PipelineProgress(
            stage=final_stage, frame_idx=processed, total_frames=max(total_est, processed),
            fps=avg_fps, vram_mb=self._vram_mb(), keyframe_count=len(all_kf_ids),
            active_cache_size=len(active_ids), map_reuse_count=map_reuse_count,
            loop_closure_count=loop_closure_count, tracking_status="TRACKING",
            message=f"重建完成：{len(pts_clean):,} 点 · {len(all_kf_ids)} 关键帧 · {georef.message}",
        ))

        # Record source media metadata so Auto-Baker can project native full-HD frames!
        eff_rot = decode_settings.get("rotation", int(self.cfg.video_rotation_deg or 0) % 360)
        eff_stride = decode_settings.get("stride", 1)

        return PipelineResult(
            session_name=input_info.session_name,
            image_size=image_size,
            total_frames_processed=processed,
            elapsed_sec=total_elapsed,
            avg_fps=avg_fps,
            keyframe_count=len(all_kf_ids),
            map_reuse_count=map_reuse_count,
            loop_closure_count=loop_closure_count,
            keyframes=keyframes,
            keyframe_poses_world=world_poses,
            frame_timestamps_ms=frame_timestamps_ms,
            frame_poses_world=frame_poses_world,
            georef=georef,
            points_xyz=pts_clean,
            colors_rgb=rgb_clean,
            dem=dem,
            compute_device=self.device_label,
            source_video_path=input_info.video_path,
            source_image_paths=list(input_info.image_paths) if input_info.image_paths else None,
            effective_video_rotation_deg=eff_rot,
            video_frame_times_ms=list(input_info.video_frame_times_ms) if input_info.video_frame_times_ms else None,
            video_stride=eff_stride,
            video_auto_orientation=decode_settings.get("auto", True),
            survey_points_enu=[[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in input_info.survey_points_enu] if georef.aligned else [],
            rejected_outlier_count=rejected_outlier_count,
            rollback_count=rollback_count,
            reloc_count=reloc_count,
            dense_extra_frames=dense_extra,
            cache_limit=self.cfg.k,
            refinement_stats=refinement_stats,
            raw_point_count=self.raw_point_count,
            valid_point_count=self.valid_point_count,
        )

    def _fuse_dense_cloud(
        self,
        all_kf_ids: List[int],
        keyframes: Dict[int, KeyframeRecord],
        world_poses: Dict[int, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Keep every pixel surviving the geometric checks, regardless of scan length.

        Transfer one keyframe at a time so CUDA memory stays bounded by the
        current pointmap and its visibility neighbors, not the whole scan.
        """
        self.raw_point_count = self.valid_point_count = 0
        chunks = []
        gpu = self.device.type == "cuda"
        visibility = MultiViewFilter(
            all_kf_ids, keyframes, world_poses, self.cfg.tau_conf, self.device if gpu else None,
        )
        for kid in all_kf_ids:
            kf = keyframes[kid]
            T = world_poses[kid]
            pm = kf.pointmap.numpy()
            self.raw_point_count += int(np.count_nonzero(raw_depth_mask(pm)))
            if gpu:
                xyz = kf.pointmap.to(self.device, dtype=torch.float32)
                cf = kf.confidence.to(self.device, dtype=torch.float32)
                mask = self._clean_pointmap_mask_torch(xyz, cf, self.cfg.tau_conf)
                # Resolve each dynamic-size mask just once to avoid repeated device synchronization.
                indices = torch.nonzero(mask.flatten(), as_tuple=True)[0]
                self.valid_point_count += len(indices)
                if not len(indices):
                    continue
                pose = torch.as_tensor(T, device=self.device, dtype=torch.float64)
                world = xyz.reshape(-1, 3)[indices].double() @ pose[:3, :3].T + pose[:3, 3]
                if len(all_kf_ids) > 1:
                    obs = kf.obs_count.to(self.device).flatten()[indices]
                    keep = visibility.keep(kid, world, cf.flatten()[indices], obs)
                    selected = torch.nonzero(keep, as_tuple=True)[0]
                    world, indices = world[selected], indices[selected]
                rgb = kf.image_rgb_01.to(self.device).reshape(3, -1).T[indices]
                coords = world.float().cpu().numpy()
                colors = rgb.mul(255).round().clamp(0, 255).byte().cpu().numpy()
            else:
                cf = kf.confidence.numpy()
                mask = self._clean_pointmap_mask(pm, cf, self.cfg.tau_conf)
                world = pm[mask] @ T[:3, :3].T + T[:3, 3]
                self.valid_point_count += len(world)
                if not len(world):
                    continue
                rgb = kf.image_rgb_01.permute(1, 2, 0).numpy()[mask]
                if len(all_kf_ids) > 1:
                    keep = visibility.keep(kid, world, cf[mask], kf.obs_count.numpy()[mask])
                    world, rgb = world[keep], rgb[keep]
                coords = world.astype(np.float32)
                colors = np.rint(rgb * 255).clip(0, 255).astype(np.uint8)
            if len(coords):
                chunks.append((coords, colors))

        n = sum(len(pts) for pts, _ in chunks)
        points = np.empty((n, 3), dtype=np.float32)
        colors = np.empty((n, 3), dtype=np.uint8)
        # Release the per-view buffers as the contiguous result fills.
        while chunks:
            pts, rgb = chunks.pop()
            start = n - len(pts)
            points[start:n], colors[start:n] = pts, rgb
            n = start
        return points, colors
