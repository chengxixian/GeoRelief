# SPDX-License-Identifier: GPL-3.0-or-later
"""GeoRelief ZIP v2 / Video / Image-Folder ingestion and GNSS+Baro metric georeferencing."""

from __future__ import annotations

import base64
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

from .geometry import ransac_umeyama_sim3, sim3_to_sRt, so3_exp, so3_log, weighted_median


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
    orientation_valid: bool = True
    gnss_update_ms: int = 0
    speed_mps: float = 0.0
    bearing_deg: float = 0.0


@dataclass
class HighRateImuStream:
    """100 Hz raw hardware-timestamped IMU quaternions from GeoRelief v1.7.3+ `imu.jsonl`."""
    game_times_ms: np.ndarray     # (N,) float64 relative to first video frame (or capture start)
    game_rots_enu: List[np.ndarray]  # 6-axis gyro+accel R_enu_cam (100% magnetometer-free!)
    rot_times_ms: np.ndarray      # (M,) float64
    rot_rots_enu: List[np.ndarray]   # 9-axis true-North R_enu_cam
    ref_mono_ns: int = 0
    exact_frame_sync: bool = False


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
    video_rotation_override_deg: Optional[int] = None
    preview_jpeg_b64: Optional[str] = None
    intrinsics: Optional[dict] = None
    extracted_dir: Optional[str] = None
    telemetry: List[TelemetryRecord] = field(default_factory=list)
    survey_points_enu: List[Tuple[float, float, float]] = field(default_factory=list)
    video_frame_times_ms: Optional[List[float]] = None
    high_rate_imu: Optional[HighRateImuStream] = None
    manifest: Optional[dict] = None
    video_pixel_aspect: Optional[float] = None  # pixel width/height after automatic orientation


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
                        orientation_valid=bool(obj.get("orientation_valid", True)),
                        gnss_update_ms=int(obj.get("gnss_update_ms", 0) or 0),
                        speed_mps=float(obj.get("speed_mps", 0.0) or 0.0),
                        bearing_deg=float(obj.get("bearing_deg", 0.0) or 0.0),
                    )
                )
            except Exception:
                continue
    records.sort(key=lambda r: r.t_rel_ms)
    return records


def _android_quat_to_cam_enu(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    """Convert Android sensor quaternion [x,y,z,w] (device->ENU) to OpenCV back-camera->ENU 3x3 matrix.

    Android device axes: +X right, +Y top, +Z out of screen.
    OpenCV back-camera axes: +X_cam = +X_dev, +Y_cam = -Y_dev (down), +Z_cam = -Z_dev (forward).
    """
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    R_dev = np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)
    # R_enu_cam = R_enu_dev @ diag(1, -1, -1)
    R_cam = R_dev.copy()
    R_cam[:, 1] *= -1.0
    R_cam[:, 2] *= -1.0
    return R_cam


def _parse_video_frames_jsonl(path: Path) -> Tuple[Optional[List[float]], int]:
    """Parse exact Camera2 per-frame hardware exposure timestamps from `video_frames.jsonl`."""
    if not path.is_file():
        return None, 0
    times_ms: List[float] = []
    first_mono_ns = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                t_mono = int(obj.get("t_mono_ns", 0) or 0)
                if first_mono_ns == 0 and t_mono > 0:
                    first_mono_ns = t_mono
                if t_mono > 0 and first_mono_ns > 0:
                    times_ms.append((t_mono - first_mono_ns) / 1_000_000.0)
                elif "t_ms" in obj:
                    times_ms.append(float(obj["t_ms"]))
            except Exception:
                continue
    return (times_ms if len(times_ms) >= 5 else None), first_mono_ns


def _parse_high_rate_imu_jsonl(
    path: Path,
    manifest: Optional[dict],
    first_frame_mono_ns: int = 0,
) -> Optional[HighRateImuStream]:
    """Parse 100 Hz raw `imu.jsonl` aligned directly to Camera2 `first_frame_mono_ns` (<1 ms sync!)."""
    if not path.is_file():
        return None
    man = manifest or {}
    ref_ns = int(first_frame_mono_ns or man.get("first_frame_mono_ns", 0) or 0)
    exact_sync = ref_ns > 0
    if ref_ns <= 0:
        ref_ns = int(man.get("recorder_started_mono_ns", 0) or man.get("started_mono_ns", 0) or 0)

    g_ts: List[int] = []
    g_qs: List[Tuple[float, float, float, float]] = []
    r_ts: List[int] = []
    r_qs: List[Tuple[float, float, float, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                k = obj.get("k")
                if k not in ("g", "r"):
                    continue
                t_ns = int(obj.get("t_mono_ns", 0) or 0)
                v = obj.get("v")
                if t_ns <= 0 or not isinstance(v, list) or len(v) < 4:
                    continue
                q = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
                if k == "g":
                    g_ts.append(t_ns)
                    g_qs.append(q)
                else:
                    r_ts.append(t_ns)
                    r_qs.append(q)
            except Exception:
                continue
    if len(g_ts) < 20 and len(r_ts) < 20:
        return None
    if ref_ns <= 0:
        ref_ns = g_ts[0] if g_ts else r_ts[0]

    def _build(ts_list: List[int], q_list: List[Tuple[float, float, float, float]]) -> Tuple[np.ndarray, List[np.ndarray]]:
        if not ts_list:
            return np.zeros(0, dtype=np.float64), []
        order = np.argsort(np.asarray(ts_list, dtype=np.int64))
        t_arr = np.array([(ts_list[i] - ref_ns) / 1_000_000.0 for i in order], dtype=np.float64)
        rots = [_android_quat_to_cam_enu(*q_list[i]) for i in order]
        return t_arr, rots

    gt, gr = _build(g_ts, g_qs)
    rt, rr = _build(r_ts, r_qs)
    return HighRateImuStream(
        game_times_ms=gt,
        game_rots_enu=gr,
        rot_times_ms=rt,
        rot_rots_enu=rr,
        ref_mono_ns=ref_ns,
        exact_frame_sync=exact_sync,
    )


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


def resolve_imu_steady_roll_deg(telemetry: List[TelemetryRecord]) -> Optional[float]:
    """Compute steady recording circular-mean roll angle (deg) skipping initial 2s button-tap swing."""
    valid = [r for r in telemetry if r.orientation_valid]
    if len(valid) < 8:
        return None
    max_t = valid[-1].t_rel_ms
    body = [r for r in valid if r.t_rel_ms >= 2000.0] if max_t > 5000.0 else valid
    if len(body) < 5:
        body = valid
    rad = np.radians([r.roll_deg for r in body])
    return math.degrees(math.atan2(float(np.mean(np.sin(rad))), float(np.mean(np.cos(rad)))))


def resolve_imu_upright_rotation_deg(
    telemetry: List[TelemetryRecord],
    intrinsics: Optional[dict],
) -> Optional[int]:
    """Determine true CW display rotation (0/90/180/270) of raw camera sensor pixels from IMU roll.

    Fixes Android MediaRecorder stale orientation hints (e.g. tapping Record while pitched down
    stamps rotate=90 portrait metadata onto a video actually filmed in landscape roll=+90 deg).
    """
    med_roll = resolve_imu_steady_roll_deg(telemetry)
    if med_roll is None:
        return None
    sensor_ori = int((intrinsics or {}).get("sensor_orientation_deg", 90)) % 360

    if 45.0 <= med_roll <= 135.0:
        # Landscape-Left (phone top facing left, standard horizontal hold -> dev=270)
        return (sensor_ori - 90) % 360
    if -45.0 < med_roll < 45.0:
        # Upright Portrait (dev=0)
        return sensor_ori % 360
    if -135.0 <= med_roll <= -45.0:
        # Landscape-Right (dev=90)
        return (sensor_ori + 90) % 360
    # Upside-down Portrait (dev=180)
    return (sensor_ori + 180) % 360


def video_pixel_aspect(cap, rotation_override_deg=None) -> float:
    """Read sample aspect ratio (SAR) in the same orientation as the reported dimensions."""
    if not hasattr(cv2, "CAP_PROP_SAR_NUM") or not hasattr(cv2, "CAP_PROP_SAR_DEN"):
        return 1.0
    num = cap.get(cv2.CAP_PROP_SAR_NUM)
    den = cap.get(cv2.CAP_PROP_SAR_DEN)
    if not (math.isfinite(num) and math.isfinite(den) and num > 0 and den > 0):
        return 1.0
    if num == den:
        return 1.0
    rotation = rotation_override_deg
    if rotation is None and hasattr(cv2, "CAP_PROP_ORIENTATION_META") and cap.get(cv2.CAP_PROP_ORIENTATION_AUTO):
        rotation = cap.get(cv2.CAP_PROP_ORIENTATION_META)
    return den / num if rotation is not None and rotation % 180 == 90 else num / den


def _extract_preview_jpeg_b64(
    video_path: Optional[Path] = None,
    image_path: Optional[Path] = None,
    rotation_override_deg: Optional[int] = None,
    max_side: int = 320,
    pixel_aspect: float = 1.0,
) -> Optional[str]:
    """Extract a lightweight upright preview thumbnail JPEG (base64) for orientation check before SLAM."""
    bgr: Optional[np.ndarray] = None
    if video_path is not None and video_path.is_file():
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            try:
                if rotation_override_deg is not None and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0.0)
                n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                # Pick a representative frame ~2s in (skips initial button-tap / fade-in frame 0)
                target_fr = min(60, max(0, n_fr // 5)) if n_fr > 10 else 0
                if target_fr > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(target_fr))
                ok, frame = cap.read()
                if not ok and target_fr > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                    ok, frame = cap.read()
                if ok and frame is not None:
                    if rotation_override_deg == 90:
                        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
                    elif rotation_override_deg == 180:
                        frame = cv2.rotate(frame, cv2.ROTATE_180)
                    elif rotation_override_deg == 270:
                        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
                    bgr = frame
            finally:
                cap.release()
    elif image_path is not None and image_path.is_file():
        bgr = cv2.imread(str(image_path))

    if bgr is None or bgr.size == 0:
        return None
    h, w = bgr.shape[:2]
    w = max(1, round(w * pixel_aspect))
    scale = min(1.0, float(max_side) / float(max(h, w, 1)))
    if scale < 0.99 or pixel_aspect != 1.0:
        bgr = cv2.resize(bgr, (max(16, int(round(w * scale))), max(16, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 76])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _probe_video(video_path: Path, rotation_override_deg: Optional[int] = None) -> Tuple[int, int, float, int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0, 30.0, 0, 1.0
    if rotation_override_deg is not None and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if rotation_override_deg in (90, 270):
        w, h = h, w
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.1 or fps > 240.0:
        fps = 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sar = video_pixel_aspect(cap, rotation_override_deg)
    cap.release()
    return w, h, fps, n_frames, sar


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
                intr_sub_path = sub / "camera_intrinsics.json"
                intr_sub = json.loads(intr_sub_path.read_text(encoding="utf-8")) if intr_sub_path.is_file() else None
                tel_sub = _parse_telemetry_jsonl(sub / "telemetry.jsonl")
                rot_override = resolve_imu_upright_rotation_deg(tel_sub, intr_sub)
                w, h, fps, n_fr, sar = _probe_video(vid, rotation_override_deg=rot_override)
                slam_captures.append({
                    "dir_name": sub.name,
                    "dir_path": str(sub),
                    "capture_code": man.get("capture_code", sub.name),
                    "video_path": str(vid),
                    "width": w or man.get("width", 0),
                    "height": h or man.get("height", 0),
                    "pixel_aspect": sar,
                    "fps": fps or man.get("fps", 30.0),
                    "frame_count": n_fr,
                    "duration_ms": man.get("duration_ms", int(n_fr / max(fps, 1.0) * 1000)),
                    "telemetry_samples": man.get("telemetry_sample_count", 0),
                    "has_gnss_anchor": bool(man.get("has_gnss_anchor", False)),
                    "rotation_override_deg": rot_override,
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
            info.video_pixel_aspect = chosen["pixel_aspect"]
            info.video_fps = chosen["fps"]
            info.video_frame_count = chosen["frame_count"]
            info.video_rotation_override_deg = chosen.get("rotation_override_deg")
            info.preview_jpeg_b64 = _extract_preview_jpeg_b64(
                video_path=Path(chosen["video_path"]),
                rotation_override_deg=info.video_rotation_override_deg,
                pixel_aspect=info.video_pixel_aspect,
            )
            intr_path = sub_dir / "camera_intrinsics.json"
            if intr_path.is_file():
                info.intrinsics = json.loads(intr_path.read_text(encoding="utf-8"))
                if info.origin_lat == 0.0 and info.origin_lon == 0.0:
                    info.origin_lat = float(info.intrinsics.get("origin_lat", 0.0))
                    info.origin_lon = float(info.intrinsics.get("origin_lon", 0.0))
            info.telemetry = _parse_telemetry_jsonl(sub_dir / "telemetry.jsonl")
            info.telemetry_count = len(info.telemetry)
            info.has_gnss_anchor = any(t.has_gnss for t in info.telemetry)
            man_p = sub_dir / "manifest.json"
            if man_p.is_file():
                try:
                    info.manifest = json.loads(man_p.read_text(encoding="utf-8"))
                except Exception:
                    info.manifest = None
            vf_ms, first_mono_ns = _parse_video_frames_jsonl(sub_dir / "video_frames.jsonl")
            info.video_frame_times_ms = vf_ms
            info.high_rate_imu = _parse_high_rate_imu_jsonl(sub_dir / "imu.jsonl", info.manifest, first_mono_ns)
        elif photo_files:
            # Fallback: allow reconstructing directly from GeoRelief oriented survey photos
            info.image_paths = photo_files
            info.preview_jpeg_b64 = _extract_preview_jpeg_b64(image_path=Path(photo_files[0]))
        return info

    # Case 2: Standalone video file
    if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
        # Also detect sibling telemetry.jsonl, <stem>.telemetry.jsonl, or <stem>.jsonl
        telemetry: List[TelemetryRecord] = []
        for t_cand in (
            p.parent / f"{p.stem}.telemetry.jsonl",
            p.parent / f"{p.stem}.jsonl",
            p.parent / "telemetry.jsonl",
        ):
            if t_cand.is_file():
                telemetry = _parse_telemetry_jsonl(t_cand)
                if telemetry:
                    break
        intr_path = p.parent / "camera_intrinsics.json"
        intr = json.loads(intr_path.read_text(encoding="utf-8")) if intr_path.is_file() else None
        man_path = p.parent / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else None
        vf_ms, first_mono_ns = _parse_video_frames_jsonl(p.parent / "video_frames.jsonl")
        hr_imu = _parse_high_rate_imu_jsonl(p.parent / "imu.jsonl", man, first_mono_ns)
        rot_override = resolve_imu_upright_rotation_deg(telemetry, intr)
        w, h, fps, n_fr, sar = _probe_video(p, rotation_override_deg=rot_override)
        return SurveyInputInfo(
            source_path=str(p),
            source_type="video",
            session_name=p.stem,
            video_path=str(p),
            video_width=w,
            video_height=h,
            video_pixel_aspect=sar,
            video_fps=fps,
            video_frame_count=n_fr,
            video_rotation_override_deg=rot_override,
            preview_jpeg_b64=_extract_preview_jpeg_b64(video_path=p, rotation_override_deg=rot_override, pixel_aspect=sar),
            telemetry=telemetry,
            telemetry_count=len(telemetry),
            has_gnss_anchor=any(t.has_gnss for t in telemetry),
            intrinsics=intr,
            origin_lat=float(intr.get("origin_lat", 0.0)) if intr else 0.0,
            origin_lon=float(intr.get("origin_lon", 0.0)) if intr else 0.0,
            video_frame_times_ms=vf_ms,
            high_rate_imu=hr_imu,
            manifest=man,
        )

    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
        return SurveyInputInfo(
            source_path=str(p), source_type="image_dir", session_name=p.stem,
            image_paths=[str(p)], photo_count=1,
            preview_jpeg_b64=_extract_preview_jpeg_b64(image_path=p),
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
            preview_jpeg_b64=_extract_preview_jpeg_b64(image_path=Path(imgs[0])),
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


def _align_with_gravity(
    src: np.ndarray,
    dst: np.ndarray,
    up: np.ndarray,
    accuracies: np.ndarray,
    inlier_thresh_m: float,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Fit horizontal similarity and a separate height offset, preserving calibrated up."""
    # Choose a well-conditioned horizontal basis even when up is exactly -Z.
    horizontal = np.cross(np.eye(3)[np.argmin(np.abs(up))], up)
    horizontal /= np.linalg.norm(horizontal)
    level = np.stack((horizontal, np.cross(up, horizontal), up))
    local = src @ level.T
    x, y = local[:, :2], dst[:, :2]
    # A straight walk constrains yaw from two distinct horizontal positions.
    # A free 3D rotation would let noisy altitude twist the map about the walk.
    _, mask = cv2.estimateAffinePartial2D(
        x - x[0], y - y[0], method=cv2.RANSAC, ransacReprojThreshold=inlier_thresh_m,
        maxIters=300, refineIters=0,
    )
    if mask is None:
        return None
    keep = mask.ravel().astype(bool)
    wh, wv = (1.0 / np.maximum(accuracies ** 2, 0.25)).T
    for _ in range(3):
        if np.count_nonzero(keep) < 3:
            return None
        # Weighted 2D similarity [[a, -b], [b, a]] gives scale and yaw together.
        w = wh[keep]
        cx = np.average(x[keep], axis=0, weights=w)
        cy = np.average(y[keep], axis=0, weights=w)
        dx, dy = x[keep] - cx, y[keep] - cy
        energy = float(w @ (dx ** 2).sum(axis=1))
        if energy <= 1e-12:
            return None
        a = float(w @ (dx * dy).sum(axis=1)) / energy
        b = float(w @ (dx[:, 0] * dy[:, 1] - dx[:, 1] * dy[:, 0])) / energy
        scale = math.hypot(a, b)
        # Reject a stationary / vertical trajectory even if its GNSS fixes jitter.
        span = float(np.linalg.norm(np.ptp(dx, axis=0))) * scale
        if not 1e-4 <= scale <= 1e4 or span < max(1.0, 2.0 * np.median(accuracies[keep, 0])):
            return None
        A = np.array([[a, -b], [b, a]])
        shift = cy - A @ cx
        residual = x @ A.T + shift - y
        refined = np.linalg.norm(residual, axis=1) < inlier_thresh_m
        if np.array_equal(keep, refined):
            break
        keep = refined

    if np.count_nonzero(keep) < 3:
        return None
    T = np.eye(4)
    T[:3, :3] = np.array([[a, -b, 0.0], [b, a, 0.0], [0.0, 0.0, scale]]) @ level
    T[:2, 3] = shift
    T[2, 3] = weighted_median(dst[keep, 2] - scale * local[keep, 2], wv[keep])
    # Retain the existing 3D inlier and RMSE semantics for the exported statistics.
    errors = np.linalg.norm(src @ T[:3, :3].T + T[:3, 3] - dst, axis=1)
    inliers = errors < inlier_thresh_m
    return (T, inliers) if np.count_nonzero(inliers) >= 3 else None


def align_slam_to_georelief_enu(
    kf_timestamps_ms: Dict[int, float],
    kf_poses_slam: Dict[int, np.ndarray],
    telemetry: List[TelemetryRecord],
    origin_lat: float,
    origin_lon: float,
    time_offset_ms: float = 0.0,
    gravity_world: Optional[np.ndarray] = None,
) -> GeorefAlignmentResult:
    """
    Solve Sim(3) alignment from arbitrary monocular KV-SLAM coordinates into GeoRelief's
    metric ENU (East, North, MSL Altitude) frame. When supplied, gravity_world
    is the calibrated Earth-up direction expressed in the SLAM world frame.
    """
    src_pts: List[np.ndarray] = []
    dst_pts: List[np.ndarray] = []
    weights: List[float] = []
    accuracies: List[Tuple[float, float]] = []

    for kid in sorted(kf_poses_slam.keys()):
        t_ms = kf_timestamps_ms.get(kid)
        if t_ms is None:
            continue
        rec = interpolate_telemetry_at(telemetry, t_ms + time_offset_ms)
        if rec is None or not rec.has_gnss:
            continue
        if not np.isfinite([rec.east_m, rec.north_m, rec.fused_alt_m, rec.h_acc_m, rec.v_acc_m]).all():
            continue
        src_pts.append(kf_poses_slam[kid][:3, 3].copy())
        dst_pts.append(np.array([rec.east_m, rec.north_m, rec.fused_alt_m], dtype=np.float64))
        sigma2 = max(rec.h_acc_m * rec.h_acc_m + rec.v_acc_m * rec.v_acc_m, 0.25)
        weights.append(1.0 / sigma2)
        accuracies.append((rec.h_acc_m, rec.v_acc_m))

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

    # Check for at least one metre of GNSS motion before solving.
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

    up = np.asarray(gravity_world, dtype=np.float64) if gravity_world is not None else None
    constrained = up is not None and up.shape == (3,) and np.isfinite(up).all() and np.linalg.norm(up) > 1e-8
    if constrained:
        fit = _align_with_gravity(X, Y, up / np.linalg.norm(up), np.asarray(accuracies), 3.0)
        if fit is None:
            return GeorefAlignmentResult(
                aligned=False, T_enu_slam=np.eye(4), scale_m_per_unit=1.0, rmse_m=0.0,
                inlier_count=0, total_pairs=len(src_pts), origin_lat=origin_lat, origin_lon=origin_lon,
                message="重力约束配准的有效水平基线或内点不足，保留视觉尺度",
            )
        T_enu, inliers = fit
    else:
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
        message=f"已配准至 GeoRelief ENU/WGS84 ({'重力约束, ' if constrained else ''}内点 {int(inliers.sum())}/{len(src_pts)}, RMSE={rmse:.2f}m, 尺度={s:.3f}m/u)",
    )



def attitude_to_enu_rot(azimuth_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Convert GeoRelief Android (azimuth, pitch, roll) to OpenCV camera-to-ENU 3x3 rotation.

    Exact geometric inverse of Android `OrientationMath.computeCameraAttitude`:
      +Z_cam = back-camera optical axis in ENU [E, N, U]
      +X_cam = horizon right rotated by rollDeg around +Z_cam
      +Y_cam = +Z_cam x +X_cam (OpenCV image-down axis)
    """
    az = math.radians(azimuth_deg)
    pt = math.radians(max(-89.0, min(89.0, pitch_deg)))
    rl = math.radians(roll_deg)

    cp, sp = math.cos(pt), math.sin(pt)
    sa, ca = math.sin(az), math.cos(az)
    cr, sr = math.cos(rl), math.sin(rl)

    z_enu = np.array([cp * sa, cp * ca, sp], dtype=np.float64)
    h_right = np.array([ca, -sa, 0.0], dtype=np.float64)
    h_up = np.array([-sa * sp, -ca * sp, cp], dtype=np.float64)

    x_enu = cr * h_right + sr * h_up
    x_enu /= max(float(np.linalg.norm(x_enu)), 1e-9)
    y_enu = np.cross(z_enu, x_enu)
    y_enu /= max(float(np.linalg.norm(y_enu)), 1e-9)

    return np.stack([x_enu, y_enu, z_enu], axis=1)


class ImuAttitudeModel:
    """GeoRelief 100 Hz Raw 6-Axis Game-RV / 15-30 Hz Attitude & GNSS/Baro sensor driver."""

    def __init__(
        self,
        telemetry: List[TelemetryRecord],
        high_rate_imu: Optional[HighRateImuStream] = None,
        manifest: Optional[dict] = None,
    ) -> None:
        self.is_high_rate: bool = False
        self.exact_frame_sync: bool = False
        self._tel_clock_shift_ms: float = 0.0

        # Prefer 100 Hz magnetometer-free 6-axis TYPE_GAME_ROTATION_VECTOR when present (v1.7.3+)!
        if high_rate_imu is not None and len(high_rate_imu.game_times_ms) >= 20:
            self._times = high_rate_imu.game_times_ms
            self._rots = high_rate_imu.game_rots_enu
            self.is_high_rate = True
            self.exact_frame_sync = high_rate_imu.exact_frame_sync
            if manifest and high_rate_imu.ref_mono_ns > 0:
                s_ns = int(manifest.get("started_mono_ns", 0) or 0)
                if s_ns > 0:
                    self._tel_clock_shift_ms = (high_rate_imu.ref_mono_ns - s_ns) / 1_000_000.0
        elif high_rate_imu is not None and len(high_rate_imu.rot_times_ms) >= 20:
            self._times = high_rate_imu.rot_times_ms
            self._rots = high_rate_imu.rot_rots_enu
            self.is_high_rate = True
            self.exact_frame_sync = high_rate_imu.exact_frame_sync
            if manifest and high_rate_imu.ref_mono_ns > 0:
                s_ns = int(manifest.get("started_mono_ns", 0) or 0)
                if s_ns > 0:
                    self._tel_clock_shift_ms = (high_rate_imu.ref_mono_ns - s_ns) / 1_000_000.0
        else:
            valid = [r for r in telemetry if r.orientation_valid]
            self._times = np.array([r.t_rel_ms for r in valid], dtype=np.float64)
            self._rots = [attitude_to_enu_rot(r.azimuth_deg, r.pitch_deg, r.roll_deg) for r in valid]

        # Detect magnetic/compass yaw jump anomalies AND landscape Euler roll=+/-90deg gimbal-lock flips!
        # Old Android getOrientation() Euler angles flip azimuth by 90-180 deg whenever roll crosses +/-90 deg.
        self._yaw_clean = np.ones(len(self._times), dtype=bool)
        self.yaw_corrupted: bool = False
        if (not self.is_high_rate) and len(self._times) >= 3:
            e_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            glitch_ts: List[float] = []
            spikes_90 = 0
            spikes_120 = 0
            valid_steps = 0
            for idx_r in range(1, len(self._rots)):
                dt_s = max((float(self._times[idx_r]) - float(self._times[idx_r - 1])) / 1000.0, 1e-3)
                if dt_s > 0.5:
                    continue
                valid_steps += 1
                w_enu = so3_log(self._rots[idx_r] @ self._rots[idx_r - 1].T)
                yaw_rate_dps = abs(math.degrees(float(np.dot(w_enu, e_up)))) / dt_s
                if yaw_rate_dps > 90.0:
                    spikes_90 += 1
                if yaw_rate_dps > 120.0:
                    spikes_120 += 1
                if yaw_rate_dps > 180.0:
                    glitch_ts.append(float(self._times[idx_r]))

            rolls_abs = np.array([abs(r.roll_deg) for r in valid], dtype=np.float64) if valid else np.zeros(0)
            near_gimbal_frac = float(np.mean(np.abs(rolls_abs - 90.0) < 12.0)) if len(rolls_abs) > 0 else 0.0
            frac_90 = float(spikes_90) / float(max(valid_steps, 1))
            if (spikes_120 >= 3) or (frac_90 >= 0.08) or (near_gimbal_frac >= 0.40 and spikes_90 >= 2):
                # Entire legacy compass yaw channel is corrupted by magnetic/gimbal-lock flips:
                # disable compass yaw globally while preserving exact gravity (pitch/roll) & barometer!
                self.yaw_corrupted = True
                self._yaw_clean[:] = False
            elif glitch_ts:
                g_arr = np.asarray(glitch_ts, dtype=np.float64)
                for idx_r in range(len(self._times)):
                    if float(np.min(np.abs(g_arr - float(self._times[idx_r])))) <= 800.0:
                        self._yaw_clean[idx_r] = False

        # Full telemetry streams for stationary detection, barometer altitude & fresh GNSS fixes
        self._all_times = np.array([r.t_rel_ms for r in telemetry], dtype=np.float64)
        self._stationary = np.array([r.is_stationary for r in telemetry], dtype=bool)
        self._all_alt = np.array([r.fused_alt_m for r in telemetry], dtype=np.float64)
        self._all_east = np.array([r.east_m for r in telemetry], dtype=np.float64)
        self._all_north = np.array([r.north_m for r in telemetry], dtype=np.float64)
        self._all_hacc = np.array([r.h_acc_m for r in telemetry], dtype=np.float64)
        self._all_has_gnss = np.array([r.has_gnss for r in telemetry], dtype=bool)
        self._all_gnss_upd = np.array([r.gnss_update_ms for r in telemetry], dtype=np.int64)
        self.calibrated: bool = False
        self.R_world_enu: np.ndarray = np.eye(3, dtype=np.float64)
        self.R_mount: np.ndarray = np.eye(3, dtype=np.float64)
        self.g_world: np.ndarray = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        self.time_offset_ms: float = 0.0
        self.init_error_deg: float = 999.0
        self.init_grav_error_deg: float = 999.0

    @property
    def has_data(self) -> bool:
        return len(self._times) >= 5

    def query_is_yaw_clean(self, t_ms: float) -> bool:
        """Return True unless legacy magnetometer yaw jumped >180 deg/s around `t_ms` (always True for 100 Hz 6-axis)."""
        if self.is_high_rate or len(self._times) == 0:
            return True
        idx = int(np.clip(np.searchsorted(self._times, t_ms + self.time_offset_ms), 0, len(self._yaw_clean) - 1))
        return bool(self._yaw_clean[idx])

    def _tel_query_time(self, t_ms: float) -> float:
        if self.is_high_rate:
            return t_ms + self.time_offset_ms + self._tel_clock_shift_ms
        return t_ms + self.time_offset_ms

    def query_sensor_pos_enu(self, t_ms: float) -> Optional[Tuple[float, float, float, float, bool]]:
        """Interpolate recorded (east_m, north_m, fused_alt_m, h_acc_m, has_gnss) at synchronized video time."""
        if len(self._all_times) == 0:
            return None
        t_q = self._tel_query_time(t_ms)
        idx = int(np.searchsorted(self._all_times, t_q))
        if idx <= 0:
            if abs(self._all_times[0] - t_q) > 1500.0:
                return None
            return (
                float(self._all_east[0]),
                float(self._all_north[0]),
                float(self._all_alt[0]),
                float(self._all_hacc[0]),
                bool(self._all_has_gnss[0]),
            )
        if idx >= len(self._all_times):
            if abs(self._all_times[-1] - t_q) > 1500.0:
                return None
            return (
                float(self._all_east[-1]),
                float(self._all_north[-1]),
                float(self._all_alt[-1]),
                float(self._all_hacc[-1]),
                bool(self._all_has_gnss[-1]),
            )
        t0, t1 = float(self._all_times[idx - 1]), float(self._all_times[idx])
        dt = t1 - t0
        if dt <= 1e-6 or dt > 3000.0:
            i_n = idx - 1 if abs(t_q - t0) <= abs(t_q - t1) else idx
            return (
                float(self._all_east[i_n]),
                float(self._all_north[i_n]),
                float(self._all_alt[i_n]),
                float(self._all_hacc[i_n]),
                bool(self._all_has_gnss[i_n]),
            )
        a = float(np.clip((t_q - t0) / dt, 0.0, 1.0))
        e = float(self._all_east[idx - 1] + a * (self._all_east[idx] - self._all_east[idx - 1]))
        n = float(self._all_north[idx - 1] + a * (self._all_north[idx] - self._all_north[idx - 1]))
        z = float(self._all_alt[idx - 1] + a * (self._all_alt[idx] - self._all_alt[idx - 1]))
        hacc = float(max(self._all_hacc[idx - 1], self._all_hacc[idx]))
        has_g = bool(self._all_has_gnss[idx - 1] and self._all_has_gnss[idx])
        return e, n, z, hacc, has_g

    def query_angular_speed_deg_s(self, t_prev_ms: float, t_cur_ms: float) -> float:
        """Mean angular speed (deg/s) between two timestamps directly from recorded IMU."""
        dR = self.query_relative_rot(t_prev_ms, t_cur_ms)
        dt_s = abs(t_cur_ms - t_prev_ms) / 1000.0
        if dR is None or dt_s < 1e-3:
            return 0.0
        return math.degrees(float(np.linalg.norm(so3_log(dR)))) / dt_s

    def lock_rot_to_gravity(self, R_world: np.ndarray, t_ms: float) -> np.ndarray:
        """Project a 3x3 world rotation onto exact recorded gravity (0.0 deg vertical tilt error, preserves yaw)."""
        g_cam = self.query_cam_gravity(t_ms)
        if g_cam is None:
            return R_world
        cur_up = R_world @ g_cam
        cur_up /= max(float(np.linalg.norm(cur_up)), 1e-9)
        target_up = self.g_world
        c = float(np.clip(np.dot(cur_up, target_up), -1.0, 1.0))
        if c > 0.999999:
            return R_world
        axis = np.cross(cur_up, target_up)
        s = float(np.linalg.norm(axis))
        if s < 1e-8:
            return R_world
        ang = math.atan2(s, c)
        R_fix = so3_exp((axis / s) * ang)
        return R_fix @ R_world

    def _query_enu_rot_raw(self, t_tel_ms: float) -> Optional[np.ndarray]:
        if len(self._times) == 0:
            return None
        idx = int(np.searchsorted(self._times, t_tel_ms))
        if idx <= 0:
            if abs(self._times[0] - t_tel_ms) > 350.0:
                return None
            return self._rots[0].copy()
        if idx >= len(self._times):
            if abs(self._times[-1] - t_tel_ms) > 350.0:
                return None
            return self._rots[-1].copy()
        t0, t1 = float(self._times[idx - 1]), float(self._times[idx])
        if (t1 - t0) > 1000.0:
            return None
        alpha = (t_tel_ms - t0) / max(t1 - t0, 1e-6)
        R0, R1 = self._rots[idx - 1], self._rots[idx]
        return R0 @ so3_exp(alpha * so3_log(R0.T @ R1))

    def query_enu_rot(self, t_ms: float) -> Optional[np.ndarray]:
        return self._query_enu_rot_raw(t_ms + self.time_offset_ms)

    def is_stationary(self, t_ms: float) -> bool:
        if len(self._all_times) == 0:
            return False
        idx = int(np.clip(np.searchsorted(self._all_times, self._tel_query_time(t_ms)), 0, len(self._stationary) - 1))
        return bool(self._stationary[idx])

    def _fit_at_offset(
        self,
        kf_times_ms: List[float],
        kf_world_rots: List[np.ndarray],
        dt_ms: float,
    ) -> Optional[Tuple[float, float, np.ndarray, np.ndarray]]:
        pairs: List[Tuple[np.ndarray, np.ndarray]] = []
        paired_ts: List[float] = []
        for t_ms, R_w in zip(kf_times_ms, kf_world_rots):
            R_e = self._query_enu_rot_raw(t_ms + dt_ms)
            if R_e is not None:
                pairs.append((R_e, R_w))
                paired_ts.append(t_ms)
        if len(pairs) < max(5, int(math.ceil(len(kf_times_ms) * 0.70))):
            return None
        if (max(paired_ts) - min(paired_ts)) < 500.0:
            return None

        best_rot_err = float("inf")
        best_grav_err = float("inf")
        best_Rw = np.eye(3, dtype=np.float64)
        best_Rm = np.eye(3, dtype=np.float64)
        e_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        for deg in (0.0, 90.0, 180.0, 270.0):
            ang = math.radians(deg)
            c, s = math.cos(ang), math.sin(ang)
            R_m = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            M = np.zeros((3, 3), dtype=np.float64)
            for R_e, R_w in pairs:
                M += R_w @ (R_e @ R_m).T
            U, _, Vt = np.linalg.svd(M)
            R_we = U @ Vt
            if np.linalg.det(R_we) < 0:
                U[:, -1] *= -1.0
                R_we = U @ Vt
            errs = [
                math.degrees(float(np.linalg.norm(so3_log((R_we @ R_e @ R_m).T @ R_w))))
                for R_e, R_w in pairs
            ]
            med_err = float(np.median(errs))
            if med_err < best_rot_err:
                g_w = R_we @ e_up
                g_w /= max(float(np.linalg.norm(g_w)), 1e-9)
                g_errs = [
                    math.degrees(math.acos(np.clip(float((R_w @ ((R_e @ R_m).T @ e_up)) @ g_w), -1.0, 1.0)))
                    for R_e, R_w in pairs
                ]
                best_rot_err = med_err
                best_grav_err = float(np.median(g_errs))
                best_Rw = R_we
                best_Rm = R_m
        return best_rot_err, best_grav_err, best_Rw, best_Rm

    def calibrate(self, kf_times_ms: List[float], kf_world_rots: List[np.ndarray]) -> bool:
        """Self-calibrate (time_offset_ms, R_world_enu, R_mount) to 5 ms precision (0 ms when hardware-synced)."""
        if not self.has_data or len(kf_times_ms) < 4:
            return False

        if self.exact_frame_sync:
            # Camera2 onCaptureStarted & SensorEvent share exact elapsedRealtimeNanos clock (<1 ms)!
            coarse_dts = [0.0, -20.0, 20.0, -40.0, 40.0]
        else:
            # Coarse sweep covering MediaRecorder startup delay (typically +400ms .. +1400ms on Android)
            t0_hint = float(self._times[0])
            coarse_dts = sorted(set([
                0.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1200.0, 1400.0, 1600.0,
                max(0.0, t0_hint), max(0.0, t0_hint + 200.0), max(0.0, t0_hint + 400.0),
            ]))
        best_dt = 0.0
        best_fit: Optional[Tuple[float, float, np.ndarray, np.ndarray]] = None
        for dt in coarse_dts:
            fit = self._fit_at_offset(kf_times_ms, kf_world_rots, dt)
            if fit is not None and (best_fit is None or fit[0] < best_fit[0]):
                best_fit = fit
                best_dt = dt
        if best_fit is None:
            return False

        # Multi-scale refinement: 50 ms -> 10 ms -> 5 ms (eliminates 3-5 deg phase lag during turns!)
        for step_list in (
            (-150.0, -100.0, -50.0, 50.0, 100.0, 150.0),
            (-40.0, -30.0, -20.0, -10.0, 10.0, 20.0, 30.0, 40.0),
            (-5.0, 5.0),
        ):
            base_dt = best_dt
            for delta in step_list:
                cand_dt = max(-400.0, base_dt + delta)
                fit = self._fit_at_offset(kf_times_ms, kf_world_rots, cand_dt)
                if fit is not None and fit[0] < best_fit[0]:
                    best_fit = fit
                    best_dt = cand_dt

        rot_err, grav_err, best_Rw, best_Rm = best_fit
        if rot_err > 8.5 or grav_err > 4.5:
            return False

        self.time_offset_ms = best_dt
        self.R_world_enu = best_Rw
        self.R_mount = best_Rm
        g_w = best_Rw @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.g_world = g_w / max(float(np.linalg.norm(g_w)), 1e-9)
        self.init_error_deg = rot_err
        self.init_grav_error_deg = grav_err
        self.calibrated = True
        return True

    def refine_time_offset(self, kf_times_ms: List[float], kf_world_rots: List[np.ndarray]) -> bool:
        """Online 5 ms clock-offset refinement using relative turns across committed keyframes."""
        if not self.calibrated or self.exact_frame_sync or len(kf_times_ms) < 10:
            return False
        cur_dt = self.time_offset_ms

        def _score(dt_cand: float) -> float:
            errs: List[float] = []
            for idx_k in range(1, len(kf_times_ms)):
                R0 = self._query_enu_rot_raw(kf_times_ms[idx_k - 1] + dt_cand)
                R1 = self._query_enu_rot_raw(kf_times_ms[idx_k] + dt_cand)
                if R0 is None or R1 is None:
                    continue
                dR_im = (R0 @ self.R_mount).T @ (R1 @ self.R_mount)
                dR_vis = kf_world_rots[idx_k - 1].T @ kf_world_rots[idx_k]
                if math.degrees(float(np.linalg.norm(so3_log(dR_vis)))) < 1.5:
                    continue
                errs.append(math.degrees(float(np.linalg.norm(so3_log(dR_im.T @ dR_vis)))))
            return float(np.median(errs)) if len(errs) >= 5 else 999.0

        best_dt = cur_dt
        best_sc = _score(cur_dt)
        for step_list in ((-120.0, -80.0, -40.0, 40.0, 80.0, 120.0), (-25.0, -15.0, -5.0, 5.0, 15.0, 25.0)):
            base_dt = best_dt
            for d in step_list:
                cand = max(-400.0, base_dt + d)
                sc = _score(cand)
                if sc < best_sc - 0.05:
                    best_sc = sc
                    best_dt = cand
        if abs(best_dt - cur_dt) >= 5.0 and best_sc < 5.0:
            self.time_offset_ms = best_dt
            return True
        return False

    def query_world_rot(self, t_ms: float) -> Optional[np.ndarray]:
        if not self.calibrated:
            return None
        R_e = self.query_enu_rot(t_ms)
        if R_e is None:
            return None
        return self.R_world_enu @ R_e @ self.R_mount

    def query_cam_gravity(self, t_ms: float) -> Optional[np.ndarray]:
        """Exact Earth-Up unit vector in camera frame from accelerometer/gyro (compass-free!)."""
        if not self.calibrated:
            return None
        R_e = self.query_enu_rot(t_ms)
        if R_e is None:
            return None
        u_cam = (R_e @ self.R_mount).T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return u_cam / max(float(np.linalg.norm(u_cam)), 1e-9)

    def query_relative_rot(self, t_prev_ms: float, t_cur_ms: float) -> Optional[np.ndarray]:
        """Short-baseline 3-DoF relative camera rotation dR_imu = R_cam(prev)^T @ R_cam(cur).

        Over short spans (0.1s - 3s), phone gyro/rotation-vector relative yaw & pitch/roll is
        accurate to ~1 deg and completely immune to global magnetic North offset, blank walls,
        and glass/mirror visual reflections.
        """
        if not self.calibrated:
            return None
        R0 = self.query_enu_rot(t_prev_ms)
        R1 = self.query_enu_rot(t_cur_ms)
        if R0 is None or R1 is None:
            return None
        Rm = self.R_mount
        return (R0 @ Rm).T @ (R1 @ Rm)

    def rotation_discrepancy_deg(
        self,
        R_prev_world: np.ndarray,
        R_cur_world: np.ndarray,
        t_prev_ms: float,
        t_cur_ms: float,
        gravity_world: Optional[np.ndarray] = None,
    ) -> Optional[Tuple[float, float, float]]:
        """Decompose visual-vs-IMU relative rotation error into (total_deg, yaw_deg, tilt_deg).

        - yaw_deg:  horizontal heading discrepancy around Earth vertical g_world
        - tilt_deg: vertical pitch/roll discrepancy perpendicular to g_world
        """
        dR_imu = self.query_relative_rot(t_prev_ms, t_cur_ms)
        if dR_imu is None:
            return None
        R_expected = R_prev_world @ dR_imu
        # World-frame rotation error vector: R_cur_world = exp(w_err) @ R_expected
        R_err_w = R_cur_world @ R_expected.T
        w_err = so3_log(R_err_w)
        total_deg = math.degrees(float(np.linalg.norm(w_err)))
        g_w = self.g_world if gravity_world is None else gravity_world
        g_norm = float(np.linalg.norm(g_w))
        if g_norm > 1e-6:
            g_u = g_w / g_norm
            yaw_rad = abs(float(np.dot(w_err, g_u)))
            tilt_vec = w_err - float(np.dot(w_err, g_u)) * g_u
            tilt_rad = float(np.linalg.norm(tilt_vec))
            return total_deg, math.degrees(yaw_rad), math.degrees(tilt_rad)
        return total_deg, total_deg, total_deg
