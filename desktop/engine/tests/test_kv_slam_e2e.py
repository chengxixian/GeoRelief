# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end verification suite for GeoRelief KV-SLAM engine on CUDA, ROCm or CPU."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

ENGINE_ROOT = Path(__file__).resolve().parents[1]
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

from kv_slam.config import KVSlamConfig
from kv_slam.geometry import (
    iterative_pointmap_match,
    ransac_umeyama_sim3,
    sim3_exp,
    sim3_from_sRt,
    sim3_inv,
    sim3_log,
    so3_exp,
    umeyama_sim3,
)
from kv_slam.georef import inspect_and_load_input
from kv_slam.pipeline import KVSlamPipeline
from kv_slam.pose_graph import Sim3FactorEdge, Sim3PoseGraph
from kv_slam.postprocess import (
    export_colmap_sparse,
    export_esri_asc_dem,
    export_mesh_obj_glb,
    export_ply,
    export_trajectory_geojson,
    export_trajectory_tum,
    export_xyz,
    save_kvmap_archive,
)


def test_sim3_lie_and_pose_graph() -> None:
    print("[Test 1] Sim(3) Lie exp/log, Umeyama, and Huber LM Pose Graph...")
    xi = np.array([0.4, -0.3, 1.2, 0.12, -0.08, 0.25, 0.15], dtype=np.float64)
    T = sim3_exp(xi)
    xi_rec = sim3_log(T)
    assert np.allclose(xi, xi_rec, atol=1e-5), f"Sim3 exp/log mismatch: {xi} vs {xi_rec}"

    # Ground-truth closed loop of 8 keyframes in Sim(3)
    gt_poses = {}
    for k in range(8):
        ang = 2.0 * math.pi * k / 8.0
        R = so3_exp(np.array([0.0, 0.0, ang]))
        t = np.array([5.0 * math.cos(ang), 5.0 * math.sin(ang), 0.3 * math.sin(2 * ang)])
        gt_poses[k] = sim3_from_sRt(1.0, R, t)

    pg = Sim3PoseGraph(huber_delta=0.05)
    rng = np.random.default_rng(7)
    for k in range(8):
        if k == 0:
            pg.add_keyframe(k, gt_poses[0])
        else:
            noise = sim3_exp(rng.normal(0.0, 0.08, size=7))
            pg.add_keyframe(k, gt_poses[k] @ noise)

    wid = pg.allocate_inference_id()
    for k in range(7):
        Z = sim3_inv(gt_poses[k]) @ gt_poses[k + 1]
        pg.add_edge(Sim3FactorEdge(i=k, j=k + 1, inference_id=wid, Z_ij=Z, gamma_wi=1.0, gamma_wj=1.0))
    # Loop edge 7 -> 0
    lwid = pg.allocate_inference_id()
    Z_loop = sim3_inv(gt_poses[7]) @ gt_poses[0]
    pg.add_edge(Sim3FactorEdge(i=7, j=0, inference_id=lwid, Z_ij=Z_loop, gamma_wi=1.0, gamma_wj=1.0, weight=2.0, is_loop=True))

    final_cost = pg.optimize(max_iters=20)
    max_pos_err = max(float(np.linalg.norm(pg.poses[k][:3, 3] - gt_poses[k][:3, 3])) for k in range(8))
    print(f"  PGO final cost={final_cost:.2e}, max_pos_err={max_pos_err:.4f}m")
    assert max_pos_err < 1e-2, f"Pose graph failed to converge: {max_pos_err}"


def test_gpu_iterative_pointmap_matching() -> None:
    print("[Test 2] GPU vectorized iterative pointmap matching...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H, W = 112, 140
    ys, xs = torch.meshgrid(
        torch.linspace(-0.5, 0.5, H, device=device),
        torch.linspace(-0.6, 0.6, W, device=device),
        indexing="ij",
    )
    z = 3.0 + 0.3 * torch.sin(xs * 4.0) + 0.2 * torch.cos(ys * 4.0)
    src_pts = torch.stack([xs * z, ys * z, z], dim=-1)
    src_conf = torch.full((H, W), 0.85, device=device)

    # Small camera motion between src and dst
    T_dst_src = torch.eye(4, device=device, dtype=torch.float32)
    T_dst_src[0, 3] = 0.08
    T_dst_src[2, 3] = -0.05
    # Generate consistent dst pointmap by rendering a slightly shifted plane
    z_dst = 3.0 - 0.05 + 0.3 * torch.sin((xs - 0.08 / 3.0) * 4.0) + 0.2 * torch.cos(ys * 4.0)
    dst_pts = torch.stack([xs * z_dst, ys * z_dst, z_dst], dim=-1)
    dst_conf = torch.full((H, W), 0.85, device=device)

    p_i, q_i, mask, _ = iterative_pointmap_match(src_pts, src_conf, dst_pts, dst_conf, T_dst_src)
    print(f"  device={device} | p_i={p_i:.3f}, q_i={q_i:.3f}, matched_px={int(mask.sum())}")
    assert p_i > 0.70 and q_i > 0.70, f"Matching coverage unexpectedly low: p={p_i}, q={q_i}"


def create_synthetic_georelief_zip(work_dir: Path, n_frames: int = 36) -> Path:
    """Create a realistic GeoRelief v2 Survey ZIP containing a textured 3D walkthrough MP4 + GNSS telemetry."""
    slam_dir = work_dir / "slam_src" / "S001_20261224_150000"
    slam_dir.mkdir(parents=True, exist_ok=True)
    video_path = slam_dir / "video.mp4"

    W, H, fps = 640, 480, 15
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(video_path), fourcc, fps, (W, H))

    # Build a rich textured panorama canvas and render smooth pan+zoom+parallax views
    rng = np.random.default_rng(123)
    canvas_h, canvas_w = 1200, 2400
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    # Sky & terrain gradient
    for y in range(canvas_h):
        t = y / canvas_h
        canvas[y, :, 0] = int(60 + 110 * (1 - t))
        canvas[y, :, 1] = int(90 + 90 * math.sin(t * math.pi))
        canvas[y, :, 2] = int(75 + 100 * t)
    # Draw crisp geometric landmarks (checkerboard blocks, ridges, circles) for strong multi-view features
    for _ in range(180):
        cx, cy = int(rng.integers(50, canvas_w - 50)), int(rng.integers(50, canvas_h - 50))
        rw, rh = int(rng.integers(25, 110)), int(rng.integers(25, 110))
        col = tuple(int(c) for c in rng.integers(30, 240, size=3))
        cv2.rectangle(canvas, (cx - rw // 2, cy - rh // 2), (cx + rw // 2, cy + rh // 2), col, -1)
        cv2.rectangle(canvas, (cx - rw // 2, cy - rh // 2), (cx + rw // 2, cy + rh // 2), (20, 20, 20), 2)
    for _ in range(80):
        cx, cy = int(rng.integers(80, canvas_w - 80)), int(rng.integers(80, canvas_h - 80))
        rad = int(rng.integers(15, 55))
        col = tuple(int(c) for c in rng.integers(40, 245, size=3))
        cv2.circle(canvas, (cx, cy), rad, col, -1)

    telemetry_lines = []
    for i in range(n_frames):
        # Smooth forward + revisit trajectory (tests tracking + local mapping + map reuse!)
        phase = i / max(n_frames - 1, 1)
        # Leave room for the return sweep so the final crops stay full-width.
        x_off = int(340 + 680 * math.sin(phase * math.pi * 1.15))
        y_off = int(260 + 120 * math.sin(phase * 2.0 * math.pi))
        crop = canvas[y_off : y_off + H, x_off : x_off + W]
        vw.write(crop)

        t_ms = int(round(i * (1000.0 / fps)))
        east = 10.0 * math.sin(phase * math.pi * 1.15)
        north = 12.0 * phase
        alt = 125.0 + 1.8 * math.sin(phase * math.pi)
        telemetry_lines.append(
            json.dumps({
                "t_rel_ms": t_ms,
                "t_mono_ns": 1_000_000_000 + t_ms * 1_000_000,
                "t_utc_ms": 1_766_559_000_000 + t_ms,
                "has_gnss": True,
                "lat": 30.25 + north / 111320.0,
                "lon": 120.16 + east / 96400.0,
                "east_m": round(east, 4),
                "north_m": round(north, 4),
                "fused_alt_m": round(alt, 4),
                "raw_gnss_alt_m": round(alt + 0.2, 4),
                "ellipsoid_alt_m": round(alt + 8.5, 4),
                "h_acc_m": 1.5,
                "v_acc_m": 0.4,
                "is_stationary": False,
                "fix_quality": "GNSS_SINGLE",
                "azimuth_deg": 45.0,
                "pitch_deg": -5.0,
                "roll_deg": 0.0,
                "orientation_valid": True,
                "focal_mm": 6.8,
            })
        )
    vw.release()

    (slam_dir / "telemetry.jsonl").write_text("\n".join(telemetry_lines) + "\n", encoding="utf-8")
    (slam_dir / "camera_intrinsics.json").write_text(
        json.dumps({
            "schema_version": 1,
            "capture_code": "S001",
            "session_id": 1,
            "session_name": "E2E_Synthetic_Hill",
            "origin_lat": 30.25,
            "origin_lon": 120.16,
            "video_width": W,
            "video_height": H,
            "fps": fps,
        }, indent=2),
        encoding="utf-8",
    )
    (slam_dir / "manifest.json").write_text(
        json.dumps({
            "schema_version": 1,
            "format": "georelief-kvslam-capture",
            "capture_code": "S001",
            "width": W,
            "height": H,
            "fps": fps,
            "duration_ms": int(n_frames / fps * 1000),
            "telemetry_sample_count": n_frames,
            "has_gnss_anchor": True,
            "video_size_bytes": video_path.stat().st_size,
        }, indent=2),
        encoding="utf-8",
    )

    zip_path = work_dir / "GeoRelief_E2E_Test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "survey.csv",
            "id,timestamp_iso,latitude,longitude,east_m,north_m,fused_msl_alt_m,raw_gnss_msl_m,ellipsoid_alt_m,geoid_offset_m,baro_alt_m,pressure_hpa,h_acc_m,v_acc_m,hdop,satellites_used,avg_cn0_dbhz,fix_quality,is_control_point,note\n"
            "1,2026-12-24T15:00:00.000+0800,30.25000000,120.16000000,0.000,0.000,125.000,125.100,133.500,-8.500,125.000,1001.20,1.50,0.40,0.90,18,38.0,GNSS_SINGLE,1,\"Origin\"\n",
        )
        zf.writestr("survey.geojson", json.dumps({"type": "FeatureCollection", "name": "E2E_Synthetic_Hill", "features": []}))
        for f in slam_dir.iterdir():
            zf.write(f, f"slam/{slam_dir.name}/{f.name}")
    return zip_path


def test_full_kv_slam_da3_gpu() -> None:
    print("[Test 3] End-to-End KV-SLAM (DA3-Small) + exports on", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    with tempfile.TemporaryDirectory(prefix="georelief_e2e_") as tmp:
        tmp_dir = Path(tmp)
        zip_path = create_synthetic_georelief_zip(tmp_dir, n_frames=32)
        info = inspect_and_load_input(str(zip_path), extract_root=tmp_dir / "unpacked")
        assert info.source_type == "georelief_zip"
        assert info.has_gnss_anchor and info.telemetry_count == 32

        cfg = KVSlamConfig(
            backbone="da3-small",
            pixel_budget=224,
            target_fps=15.0,
            enable_map_reuse=True,
            enable_loop_closure=True,
            enable_georef=True,
            hf_endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"),
        )
        pipe = KVSlamPipeline(cfg)
        snapshots = []
        res = pipe.run(info, lambda p: snapshots.append(p) if p.replace_cloud else None)

        print(
            f"  DONE | frames={res.total_frames_processed} | avg_fps={res.avg_fps:.2f} | "
            f"kfs={res.keyframe_count} | reuse={res.map_reuse_count} | loops={res.loop_closure_count} | "
            f"pts={len(res.points_xyz):,} | georef={res.georef.message}"
        )
        assert res.total_frames_processed == 32
        assert res.keyframe_count >= 2
        assert snapshots and snapshots[0].keyframe_count == 2
        for snap in snapshots:
            assert len(snap.all_keyframe_mats) == snap.keyframe_count
            assert 0 < len(snap.point_batch_xyz) == len(snap.point_batch_rgb) <= 36_000 * 3
        assert len(res.points_xyz) > 500
        assert res.dem is not None

        # Verify ALL export formats
        out = tmp_dir / "exports"
        out.mkdir()
        p_ply = export_ply(out / "cloud.ply", res.points_xyz, res.colors_rgb)
        p_xyz = export_xyz(out / "cloud.xyz", res.points_xyz, res.colors_rgb)
        p_asc = export_esri_asc_dem(out / "dem.asc", res.dem, res.georef.origin_lat, res.georef.origin_lon)
        p_tum = export_trajectory_tum(out / "traj.tum", [t / 1000.0 for t in res.frame_timestamps_ms], res.frame_poses_world)
        p_gj = export_trajectory_geojson(out / "traj.geojson", res.session_name, res.frame_poses_world, res.georef)
        kf_ids = sorted(res.keyframes.keys())
        p_col = export_colmap_sparse(
            out / "colmap", kf_ids, res.keyframe_poses_world,
            {k: res.keyframes[k].intrinsic for k in kf_ids},
            res.image_size, res.points_xyz, res.colors_rgb,
        )
        p_kv = save_kvmap_archive(out / "scene.kvmap", {"name": res.session_name}, res.keyframe_poses_world, res.points_xyz, res.colors_rgb)
        mesh_files = export_mesh_obj_glb(res.points_xyz[:15000], res.colors_rgb[:15000], out / "mesh.obj", out / "mesh.glb", poisson_depth=6)

        for fp in [p_ply, p_xyz, p_asc, p_tum, p_gj, p_kv, p_col / "cameras.txt", p_col / "images.txt", p_col / "points3D.txt"]:
            assert fp.is_file() and fp.stat().st_size > 0, f"Missing export: {fp}"
        assert "obj" in mesh_files and "glb" in mesh_files
        print("  ALL EXPORTS VERIFIED: PLY, XYZ, OBJ, GLB, ASC DEM, TUM, GeoJSON, COLMAP, KVMAP!")


if __name__ == "__main__":
    test_sim3_lie_and_pose_graph()
    test_gpu_iterative_pointmap_matching()
    test_full_kv_slam_da3_gpu()
    print("=== ALL KV-SLAM ENGINE E2E TESTS PASSED ===")
