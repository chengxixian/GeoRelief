# SPDX-License-Identifier: GPL-3.0-or-later
"""GeoRelief ZIP v2 / Video / Image-Folder ingestion and GNSS+Baro metric georeferencing."""

from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .geometry import ransac_umeyama_sim3, sim3_to_sRt


# Exact WGS84 local ENU projection matching GeoRelief Android GeoProjection.kt
WGS84_A = 6378137.0
WGS84_E2 = 6.69437999014e-3


def enu_to_latlon(east_m: float, north_m: float, origin_lat: float, origin_lon: float) -> Tuple[float, float]:
    lat_rad = math.radians(origin_lat)
    sin_lat = math.sin(lat_rad)
    denom = math.sqrt(max(1.0 - WGS84_E2 * sin_lat * sin_lat, 1e-12))
    r_n = WGS84_A / denom
    r_m = WGS84_A * (1.0 - WGS84_E2) / (denom ** 3)
    d_lat = north_m / max(r_m, 1.0)
    d_lon = east_m / max(r_n * max(math.cos(lat_rad), 1e-6), 1.0)
    return origin_lat + math.degrees(d_lat), origin_lon + math.degrees(d_lon)


@dataclass
class TelemetryRecord:
    t_rel_ms: float
    t_utc_ms: int
    has_gnss: bool
    lat: float
    lon: float
    east_m: float
    north_m: float
    fused_alt_m: float
    h_acc_m: float
    v_acc_m: float
    is_stationary: bool
    azimuth_deg: float
    pitch_deg: float
    roll_deg: float


@dataclass
class SurveyInputInfo:
    source_path: str
    source_type: str  # "georelief_zip" | "video" | "image_dir"
    session_name: str
    video_path: Optional[str] = None
    image_paths: List[str] = field(default_factory=list)
    slam_captures: List[dict] = field(default_factory=list)
    selected_slam_dir: Optional[str] = None
    point_count: int = 0
    photo_count: int = 0
    telemetry_count: int = 0
    has_gnss_anchor: bool = False
    origin_lat: float = 0.0
    origin_lon: float = 0.0
    video_width: int = 0
    video_height: int = 0
    video_fps: float = 30.0
    video_frame_count: int = 0
    intrinsics: Optional[dict] = None
    extracted_dir: Optional[str] = None
    telemetry: List[TelemetryRecord] = field(default_factory=list)
    survey_points_enu: List[Tuple[float, float, float]] = field(default_factory=list)


@dataclass
class GeorefAlignmentResult:
    aligned: bool
    T_enu_slam: np.ndarray        # 4x4 Sim(3) transform mapping SLAM world -> metric ENU (X=E, Y=N, Z=MSL)
    scale_m_per_unit: float
    rmse_m: float
    inlier_count: int
    total_pairs: int
    origin_lat: float
    origin_lon: float
    message: str


def _parse_telemetry_jsonl(path: Path) -> List[TelemetryRecord]:
    records: List[TelemetryRecord] = []
    if not path.is_file():
        return records
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                records.append(
                    TelemetryRecord(
                        t_rel_ms=float(obj.get("t_rel_ms", 0.0)),
                        t_utc_ms=int(obj.get("t_utc_ms", 0)),
                        has_gnss=bool(obj.get("has_gnss", False)),
                        lat=float(obj.get("lat", 0.0)),
                        lon=float(obj.get("lon", 0.0)),
                        east_m=float(obj.get("east_m", 0.0)),
                        north_m=float(obj.get("north_m", 0.0)),
                        fused_alt_m=float(obj.get("fused_alt_m", 0.0)),
                        h_acc_m=float(obj.get("h_acc_m", 99.0)),
                        v_acc_m=float(obj.get("v_acc_m", 99.0)),
                        is_stationary=bool(obj.get("is_stationary", False)),
                        azimuth_deg=float(obj.get("azimuth_deg", 0.0)),
                        pitch_deg=float(obj.get("pitch_deg", 0.0)),
                        roll_deg=float(obj.get("roll_deg", 0.0)),
                    )
                )
            except Exception:
                continue
    records.sort(key=lambda r: r.t_rel_ms)
    return records


def _parse_survey_csv(path: Path) -> Tuple[List[Tuple[float, float, float]], float, float]:
    pts: List[Tuple[float, float, float]] = []
    origin_lat, origin_lon = 0.0, 0.0
    if not path.is_file():
        return pts, origin_lat, origin_lon
    with open(path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            try:
                e = float(row["east_m"])
                n = float(row["north_m"])
                z = float(row["fused_msl_alt_m"])
                pts.append((e, n, z))
                if idx == 0:
                    origin_lat = float(row.get("latitude", 0.0) or 0.0)
                    origin_lon = float(row.get("longitude", 0.0) or 0.0)
            except Exception:
                continue
    return pts, origin_lat, origin_lon


def _probe_video(video_path: Path) -> Tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0, 30.0, 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.1 or fps > 240.0:
        fps = 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, fps, n_frames


def inspect_and_load_input(
    source_path: str,
    extract_root: Optional[Path] = None,
    slam_capture_name: Optional[str] = None,
) -> SurveyInputInfo:
    """Inspect a GeoRelief ZIP v1/v2, MP4/MOV video, or image folder."""
    p = Path(source_path)
    if not p.exists():
        raise FileNotFoundError(f"输入路径不存在: {source_path}")

    # Case 1: GeoRelief ZIP bundle
    if p.is_file() and p.suffix.lower() == ".zip":
        if extract_root is None:
            extract_root = p.parent / f".georelief_work_{p.stem}"
        extract_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(p, "r") as zf:
            zf.extractall(extract_root)

        session_name = p.stem
        geojson_path = extract_root / "survey.geojson"
        if geojson_path.is_file():
            try:
                gj = json.loads(geojson_path.read_text(encoding="utf-8"))
                session_name = str(gj.get("name") or session_name)
            except Exception:
                pass

        pts_enu, origin_lat, origin_lon = _parse_survey_csv(extract_root / "survey.csv")
        photos_dir = extract_root / "photos"
        photo_files = sorted(
            [str(f) for f in photos_dir.glob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
        ) if photos_dir.is_dir() else []

        slam_root = extract_root / "slam"
        slam_captures: List[dict] = []
        if slam_root.is_dir():
            for sub in sorted(slam_root.iterdir()):
                if not sub.is_dir():
                    continue
                vid = sub / "video.mp4"
                if not vid.is_file():
                    continue
                man_path = sub / "manifest.json"
                man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else {}
                w, h, fps, n_fr = _probe_video(vid)
                slam_captures.append({
                    "dir_name": sub.name,
                    "dir_path": str(sub),
                    "capture_code": man.get("capture_code", sub.name),
                    "video_path": str(vid),
                    "width": w or man.get("width", 0),
                    "height": h or man.get("height", 0),
                    "fps": fps or man.get("fps", 30.0),
                    "frame_count": n_fr,
                    "duration_ms": man.get("duration_ms", int(n_fr / max(fps, 1.0) * 1000)),
                    "telemetry_samples": man.get("telemetry_sample_count", 0),
                    "has_gnss_anchor": bool(man.get("has_gnss_anchor", False)),
                })

        info = SurveyInputInfo(
            source_path=str(p),
            source_type="georelief_zip",
            session_name=session_name,
            slam_captures=slam_captures,
            point_count=len(pts_enu),
            photo_count=len(photo_files),
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            extracted_dir=str(extract_root),
            survey_points_enu=pts_enu,
        )

        if slam_captures:
            chosen = slam_captures[0]
            if slam_capture_name:
                for sc in slam_captures:
                    if sc["dir_name"] == slam_capture_name or sc["capture_code"] == slam_capture_name:
                        chosen = sc
                        break
            sub_dir = Path(chosen["dir_path"])
            info.selected_slam_dir = str(sub_dir)
            info.video_path = chosen["video_path"]
            info.video_width = chosen["width"]
            info.video_height = chosen["height"]
            info.video_fps = chosen["fps"]
            info.video_frame_count = chosen["frame_count"]
            intr_path = sub_dir / "camera_intrinsics.json"
            if intr_path.is_file():
                info.intrinsics = json.loads(intr_path.read_text(encoding="utf-8"))
                if info.origin_lat == 0.0 and info.origin_lon == 0.0:
                    info.origin_lat = float(info.intrinsics.get("origin_lat", 0.0))
                    info.origin_lon = float(info.intrinsics.get("origin_lon", 0.0))
            info.telemetry = _parse_telemetry_jsonl(sub_dir / "telemetry.jsonl")
            info.telemetry_count = len(info.telemetry)
            info.has_gnss_anchor = any(t.has_gnss for t in info.telemetry)
        elif photo_files:
            # Fallback: allow reconstructing directly from GeoRelief oriented survey photos
            info.image_paths = photo_files
        return info

    # Case 2: Standalone video file
    if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
        w, h, fps, n_fr = _probe_video(p)
        # Also detect sibling telemetry.jsonl & camera_intrinsics.json if opened directly from a slam/ folder
        telemetry = _parse_telemetry_jsonl(p.parent / "telemetry.jsonl")
        intr_path = p.parent / "camera_intrinsics.json"
        intr = json.loads(intr_path.read_text(encoding="utf-8")) if intr_path.is_file() else None
        return SurveyInputInfo(
            source_path=str(p),
            source_type="video",
            session_name=p.stem,
            video_path=str(p),
            video_width=w,
            video_height=h,
            video_fps=fps,
            video_frame_count=n_fr,
            telemetry=telemetry,
            telemetry_count=len(telemetry),
            has_gnss_anchor=any(t.has_gnss for t in telemetry),
            intrinsics=intr,
            origin_lat=float(intr.get("origin_lat", 0.0)) if intr else 0.0,
            origin_lon=float(intr.get("origin_lon", 0.0)) if intr else 0.0,
        )

    # Case 3: Image directory (or unpacked slam directory)
    if p.is_dir():
        if (p / "video.mp4").is_file():
            return inspect_and_load_input(str(p / "video.mp4"), extract_root=extract_root)
        imgs = sorted(
            [str(f) for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
        )
        if not imgs:
            raise ValueError(f"文件夹中未找到支持的图像或视频: {source_path}")
        return SurveyInputInfo(
            source_path=str(p),
            source_type="image_dir",
            session_name=p.name,
            image_paths=imgs,
            photo_count=len(imgs),
        )

    raise ValueError(f"不支持的输入格式: {source_path}")


def interpolate_telemetry_at(records: List[TelemetryRecord], t_rel_ms: float) -> Optional[TelemetryRecord]:
    """Find linearly interpolated GNSS/Baro ENU record near t_rel_ms (within 1.5s)."""
    gnss_recs = [r for r in records if r.has_gnss]
    if not gnss_recs:
        return None
    times = np.array([r.t_rel_ms for r in gnss_recs], dtype=np.float64)
    idx = int(np.searchsorted(times, t_rel_ms))
    if idx == 0:
        r = gnss_recs[0]
        return r if abs(r.t_rel_ms - t_rel_ms) <= 1500.0 else None
    if idx >= len(gnss_recs):
        r = gnss_recs[-1]
        return r if abs(r.t_rel_ms - t_rel_ms) <= 1500.0 else None

    r0 = gnss_recs[idx - 1]
    r1 = gnss_recs[idx]
    dt = r1.t_rel_ms - r0.t_rel_ms
    if dt > 3000.0 or dt <= 1e-6:
        nearest = r0 if abs(t_rel_ms - r0.t_rel_ms) <= abs(t_rel_ms - r1.t_rel_ms) else r1
        return nearest if abs(nearest.t_rel_ms - t_rel_ms) <= 1500.0 else None

    alpha = float(np.clip((t_rel_ms - r0.t_rel_ms) / dt, 0.0, 1.0))
    return TelemetryRecord(
        t_rel_ms=t_rel_ms,
        t_utc_ms=int(round(r0.t_utc_ms + alpha * (r1.t_utc_ms - r0.t_utc_ms))),
        has_gnss=True,
        lat=r0.lat + alpha * (r1.lat - r0.lat),
        lon=r0.lon + alpha * (r1.lon - r0.lon),
        east_m=r0.east_m + alpha * (r1.east_m - r0.east_m),
        north_m=r0.north_m + alpha * (r1.north_m - r0.north_m),
        fused_alt_m=r0.fused_alt_m + alpha * (r1.fused_alt_m - r0.fused_alt_m),
        h_acc_m=max(r0.h_acc_m, r1.h_acc_m),
        v_acc_m=max(r0.v_acc_m, r1.v_acc_m),
        is_stationary=r0.is_stationary and r1.is_stationary,
        azimuth_deg=r0.azimuth_deg,
        pitch_deg=r0.pitch_deg,
        roll_deg=r0.roll_deg,
    )


def align_slam_to_georelief_enu(
    kf_timestamps_ms: Dict[int, float],
    kf_poses_slam: Dict[int, np.ndarray],
    telemetry: List[TelemetryRecord],
    origin_lat: float,
    origin_lon: float,
) -> GeorefAlignmentResult:
    """
    Solve Sim(3) alignment from arbitrary monocular KV-SLAM coordinates into GeoRelief's
    metric ENU (East, North, MSL Altitude) frame via RANSAC + accuracy-weighted Umeyama.
    """
    src_pts: List[np.ndarray] = []
    dst_pts: List[np.ndarray] = []
    weights: List[float] = []

    for kid in sorted(kf_poses_slam.keys()):
        t_ms = kf_timestamps_ms.get(kid)
        if t_ms is None:
            continue
        rec = interpolate_telemetry_at(telemetry, t_ms)
        if rec is None or not rec.has_gnss:
            continue
        src_pts.append(kf_poses_slam[kid][:3, 3].copy())
        dst_pts.append(np.array([rec.east_m, rec.north_m, rec.fused_alt_m], dtype=np.float64))
        sigma2 = max(rec.h_acc_m * rec.h_acc_m + rec.v_acc_m * rec.v_acc_m, 0.25)
        weights.append(1.0 / sigma2)

    if len(src_pts) < 3:
        return GeorefAlignmentResult(
            aligned=False,
            T_enu_slam=np.eye(4, dtype=np.float64),
            scale_m_per_unit=1.0,
            rmse_m=0.0,
            inlier_count=len(src_pts),
            total_pairs=len(src_pts),
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            message="有效 GNSS 锚点不足 3 帧，保留纯视觉局部坐标系",
        )

    X = np.stack(src_pts, axis=0)
    Y = np.stack(dst_pts, axis=0)
    W = np.asarray(weights, dtype=np.float64)

    # Check if camera actually moved enough (> 1.5 m) to constrain absolute scale/heading
    span_m = float(np.linalg.norm(Y.max(axis=0) - Y.min(axis=0)))
    if span_m < 1.0:
        return GeorefAlignmentResult(
            aligned=False,
            T_enu_slam=np.eye(4, dtype=np.float64),
            scale_m_per_unit=1.0,
            rmse_m=0.0,
            inlier_count=len(src_pts),
            total_pairs=len(src_pts),
            origin_lat=origin_lat,
            origin_lon=origin_lon,
            message=f"GNSS 轨迹跨度过小 ({span_m:.2f}m < 1.0m)，保留视觉尺度",
        )

    T_enu, inliers = ransac_umeyama_sim3(X, Y, weights=W, inlier_thresh_m=3.0)
    s, _, _ = sim3_to_sRt(T_enu)
    X_aligned = (T_enu[:3, :3] @ X.T).T + T_enu[:3, 3]
    errs = np.linalg.norm(X_aligned[inliers] - Y[inliers], axis=1)
    rmse = float(np.sqrt(np.mean(errs ** 2))) if len(errs) > 0 else 0.0

    return GeorefAlignmentResult(
        aligned=True,
        T_enu_slam=T_enu,
        scale_m_per_unit=s,
        rmse_m=rmse,
        inlier_count=int(inliers.sum()),
        total_pairs=len(src_pts),
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        message=f"已配准至 GeoRelief ENU/WGS84 (内点 {int(inliers.sum())}/{len(src_pts)}, RMSE={rmse:.2f}m, 尺度={s:.3f}m/u)",
    )
