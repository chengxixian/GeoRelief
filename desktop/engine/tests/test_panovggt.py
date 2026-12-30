# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and integration tests for 360-degree equirectangular PanoVGGT support."""

from __future__ import annotations

import math
import tempfile
import threading
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import torch
import trimesh

from kv_slam.baker import bake_textured_mesh, export_baked_glb
from kv_slam.config import KVSlamConfig
from kv_slam.geometry import sim3_from_sRt, sim3_to_sRt, so3_exp, so3_log
from kv_slam.georef import SurveyInputInfo, video_pixel_aspect
from kv_slam.panorama import (
    _align_window_sim3,
    _pano_depth_reliability,
    pano_size,
    spherical_directions,
    world_to_equirect,
)
from kv_slam.pipeline import KVSlamPipeline, KeyframeRecord, PipelineResult
from kv_slam.postprocess import export_colmap_sparse, export_raw_ply, raw_depth_mask


def render_room_equirect(
    pose_c2w: np.ndarray,
    h: int,
    w: int,
    room_half: Tuple_f3 = (3.0, 1.5, 2.5),
) -> tuple[np.ndarray, np.ndarray]:
    """Raytrace a crisp 360-degree equirectangular RGB + radial depth inside a patterned 3D box room.

    Coordinate frame: OpenCV (+X right, +Y down, +Z forward).
    Room spans X in [-hx, +hx], Y in [-hy, +hy], Z in [-hz, +hz] with a central vertical pillar.
    """
    hx, hy, hz = room_half
    dirs_cam = spherical_directions(h, w).astype(np.float64)
    R = pose_c2w[:3, :3].astype(np.float64)
    o = pose_c2w[:3, 3].astype(np.float64)
    d_w = dirs_cam @ R.T  # (H, W, 3) unit rays in world

    # Intersect with 6 axis-aligned walls
    t_best = np.full((h, w), 1e6, dtype=np.float64)
    face_id = np.zeros((h, w), dtype=np.int32)

    planes = [
        (0, -hx, 0),  # -X left wall
        (0, +hx, 1),  # +X right wall
        (1, -hy, 2),  # -Y ceiling
        (1, +hy, 3),  # +Y floor
        (2, -hz, 4),  # -Z back wall
        (2, +hz, 5),  # +Z front wall
    ]
    for axis, coord, fid in planes:
        da = d_w[..., axis]
        valid = np.abs(da) > 1e-6
        t = np.where(valid, (coord - o[axis]) / np.where(valid, da, 1.0), 1e6)
        hit = (t > 0.05) & (t < t_best)
        t_best = np.where(hit, t, t_best)
        face_id = np.where(hit, fid, face_id)

    # Intersect with a vertical box pillar at X in [0.9, 1.45], Z in [0.5, 1.05]
    p_min = np.array([0.90, -hy, 0.50])
    p_max = np.array([1.45, +hy, 1.05])
    inv_d = np.where(np.abs(d_w) > 1e-8, 1.0 / np.where(np.abs(d_w) > 1e-8, d_w, 1.0), 1e9)
    t1 = (p_min - o) * inv_d
    t2 = (p_max - o) * inv_d
    tmin = np.max(np.minimum(t1, t2), axis=-1)
    tmax = np.min(np.maximum(t1, t2), axis=-1)
    pillar_hit = (tmax > np.maximum(tmin, 0.05)) & (tmin > 0.05) & (tmin < t_best)
    t_best = np.where(pillar_hit, tmin, t_best)
    face_id = np.where(pillar_hit, 6, face_id)

    pts = o[None, None, :] + d_w * t_best[..., None]
    px, py, pz = pts[..., 0], pts[..., 1], pts[..., 2]

    # Distinct colorful checkerboard + stripe textures per wall for unmistakable 360-degree cues
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    chk_xy = ((np.floor(px * 2.0).astype(np.int32) + np.floor(py * 2.0).astype(np.int32)) & 1) == 0
    chk_zy = ((np.floor(pz * 2.0).astype(np.int32) + np.floor(py * 2.0).astype(np.int32)) & 1) == 0
    chk_xz = ((np.floor(px * 2.5).astype(np.int32) + np.floor(pz * 2.5).astype(np.int32)) & 1) == 0

    # -X wall: terracotta / cream
    m = face_id == 0
    rgb[m] = np.where(chk_zy[m, None], [210, 95, 70], [235, 215, 185])
    # +X wall: teal / mint
    m = face_id == 1
    rgb[m] = np.where(chk_zy[m, None], [45, 155, 150], [190, 230, 220])
    # -Y ceiling: pale sky / light grey
    m = face_id == 2
    rgb[m] = np.where(chk_xz[m, None], [225, 232, 242], [190, 200, 215])
    # +Y floor: warm wood checkerboard
    m = face_id == 3
    rgb[m] = np.where(chk_xz[m, None], [160, 118, 72], [110, 78, 46])
    # -Z back wall: cobalt blue / sand
    m = face_id == 4
    rgb[m] = np.where(chk_xy[m, None], [65, 110, 205], [225, 220, 195])
    # +Z front wall: forest green / ochre
    m = face_id == 5
    rgb[m] = np.where(chk_xy[m, None], [60, 150, 85], [228, 196, 112])
    # Central pillar: crimson / ivory stripes
    m = face_id == 6
    stripe = (np.floor(py * 4.0).astype(np.int32) & 1) == 0
    rgb[m] = np.where(stripe[m, None], [200, 50, 65], [242, 238, 225])

    return rgb, t_best.astype(np.float32)


Tuple_f3 = tuple[float, float, float]


class _FakePanoBackbone:
    """Deterministic multi-window PanoVGGT stub returning exact GT poses/depths with scale shifts."""

    model_id = "panovggt"

    def __init__(self, gt_poses: list[np.ndarray], gt_depths: list[np.ndarray], window_scales: list[float]):
        self.gt_poses = gt_poses
        self.gt_depths = gt_depths
        self.window_scales = window_scales
        self.call_count = 0
        self._frame_lookup: dict[bytes, int] = {}

    def register_frames(self, frames: list[np.ndarray]) -> None:
        for i, fr in enumerate(frames):
            self._frame_lookup[fr.tobytes()] = i

    def predict(self, frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        win_idx = self.call_count
        self.call_count += 1
        s_win = self.window_scales[min(win_idx, len(self.window_scales) - 1)]
        idxs = [self._frame_lookup[fr.tobytes()] for fr in frames]

        # Express window poses relative to window's first camera and divide metric scale by s_win
        T0_inv = np.linalg.inv(self.gt_poses[idxs[0]])
        poses = []
        depths = []
        for idx in idxs:
            rel = T0_inv @ self.gt_poses[idx]
            rel_scaled = rel.copy()
            rel_scaled[:3, 3] = rel[:3, 3] / s_win
            poses.append(rel_scaled)
            depths.append((self.gt_depths[idx] / s_win).astype(np.float32))
        return np.stack(poses, axis=0), np.stack(depths, axis=0)


class PanoVGGTTests(unittest.TestCase):
    def test_pano_size_mapping_and_aspect_rejection(self):
        self.assertEqual(pano_size(1000, 2000, 224), (224, 448))
        self.assertEqual(pano_size(1000, 2000, 308), (308, 616))
        self.assertEqual(pano_size(1000, 2000, 512), (518, 1036))

        # Small 2:1 input stays exact multiple of 14 and W == 2*H
        sh, sw = pano_size(196, 392, 512)
        self.assertEqual(sw, sh * 2)
        self.assertEqual(sh % 14, 0)
        self.assertEqual(sh, 196)

        # Reject non-2:1 inputs (16:9, 4:3, portrait)
        for bad_h, bad_w in [(720, 1280), (960, 1280), (2000, 1000), (1080, 1080)]:
            with self.assertRaises(ValueError):
                pano_size(bad_h, bad_w, 308)

    def test_video_sar_changes_display_aspect_without_relaxing_ordinary_video_check(self):
        cap = Mock()
        params = {cv2.CAP_PROP_SAR_NUM: 9., cv2.CAP_PROP_SAR_DEN: 8.,
                  cv2.CAP_PROP_ORIENTATION_AUTO: 1., cv2.CAP_PROP_ORIENTATION_META: 0.}
        cap.get.side_effect = params.get
        self.assertEqual(video_pixel_aspect(cap), 9/8)
        self.assertEqual(pano_size(1080, 1920, pixel_aspect=video_pixel_aspect(cap)), (308, 616))
        params[cv2.CAP_PROP_ORIENTATION_META] = 90.
        self.assertAlmostEqual(video_pixel_aspect(cap), 8/9)
        self.assertEqual(video_pixel_aspect(cap, 180), 9/8)
        with self.assertRaises(ValueError):
            pano_size(1920, 1080, pixel_aspect=video_pixel_aspect(cap))
        params[cv2.CAP_PROP_SAR_DEN] = 0.
        self.assertEqual(video_pixel_aspect(cap), 1.)
        with self.assertRaises(ValueError):
            pano_size(1080, 1920, pixel_aspect=video_pixel_aspect(cap))

    def test_sky_rejection_only_changes_zenith_connected_blue_regions(self):
        from kv_slam.pano_baker import sky_mask
        rgb = torch.full((3, 112, 224), .25)
        rgb[:, :25] = torch.tensor([.6, .7, .9])[:, None, None]
        rgb[:, 36:46] = rgb[:, :10]
        rgb[:, -12:] = rgb[:, :12]
        frame = SimpleNamespace(image_rgb_01=rgb)
        mask = sky_mask(frame, (112, 224))
        self.assertTrue(mask[:24].all())
        self.assertFalse(mask[26:].any())
        rgb.fill_(.99)
        self.assertFalse(sky_mask(frame, (112, 224)).any())

    def test_long_pano_bakes_both_ends_of_corridor_with_inconsistent_world_scale(self):
        h, w = 112, 224
        dirs = spherical_directions(h, w)
        poses, frames, clouds = {}, {}, []
        for i, x in enumerate(np.linspace(-20., 20., 65)):
            pose = np.eye(4)
            pose[:3, 3] = (x, 0., 1.)
            img, depth = render_room_equirect(pose, h, w, room_half=(23., 2., 4.))
            scale = 1. + i / 32.
            pm = dirs * depth[..., None]
            clouds.append(pm[::16, ::16].reshape(-1, 3) + pose[:3, 3])
            pose[:3, :3] *= scale
            poses[i] = pose
            frames[i] = SimpleNamespace(
                lock=threading.Lock(), pointmap=torch.from_numpy(pm / scale),
                confidence=torch.ones(h, w),
                image_rgb_01=torch.from_numpy(img).permute(2, 0, 1).float()/255.,
                frame_idx=i,
            )
        pts = np.concatenate(clouds)
        result = bake_textured_mesh(
            pts, np.zeros_like(pts, dtype=np.uint8), frames, poses, (h, w),
            texture_size=512, target_triangles=24000, projection="equirectangular")
        self.assertGreater(result.triangle_count, 2000)
        self.assertLess(result.vertices_world[:, 0].min(), -18.)
        self.assertGreater(result.vertices_world[:, 0].max(), 18.)
        self.assertTrue(np.isfinite(result.vertices_world).all())
        self.assertTrue(np.isfinite(result.uvs).all())
        self.assertTrue(((result.uvs >= 0.) & (result.uvs <= 1.)).all())
        self.assertGreater(result.texture_rgb.std(), 20.)
        self.assertLess(result.triangles.max(), result.vertex_count)
        self.assertGreater(result.used_keyframes, 6)

    def test_spherical_projection_roundtrip_and_seam(self):
        h, w = 112, 224
        dirs = spherical_directions(h, w)
        norms = np.linalg.norm(dirs, axis=-1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

        # OpenCV convention checks: center -> +Z, right (3W/4) -> +X, near-bottom -> +Y
        self.assertGreater(dirs[h // 2, w // 2, 2], 0.99)
        self.assertGreater(dirs[h // 2, (3 * w) // 4, 0], 0.99)
        self.assertGreater(dirs[h - 1, w // 2, 1], 0.99)

        # Exact roundtrip across full 360-degree azimuth including +-180 seam & poles
        rng = np.random.default_rng(7)
        radii = rng.uniform(0.5, 12.0, size=(h, w)).astype(np.float32)
        pts = (dirs * radii[..., None]).reshape(-1, 3)
        u, v, r = world_to_equirect(pts, h, w)

        u_exp, v_exp = np.meshgrid(
            np.arange(w, dtype=np.float32) + 0.5,
            np.arange(h, dtype=np.float32) + 0.5,
            indexing="xy",
        )
        du = np.abs(u - u_exp.reshape(-1))
        du = np.minimum(du, w - du)  # circular 360-degree wrap distance
        dv = np.abs(v - v_exp.reshape(-1))
        self.assertLess(float(np.max(du)), 1e-3)
        self.assertLess(float(np.max(dv)), 1e-3)
        np.testing.assert_allclose(r, radii.reshape(-1), rtol=1e-4, atol=1e-4)

    def test_align_window_sim3_exact_recovery(self):
        h, w = 112, 224
        dirs = spherical_directions(h, w)
        T0 = np.eye(4, dtype=np.float64)
        T1 = np.eye(4, dtype=np.float64)
        T1[:3, :3] = so3_exp(np.deg2rad([4.0, 18.0, -3.0]))
        T1[:3, 3] = np.array([0.45, -0.05, 0.35])

        _, d0 = render_room_equirect(T0, h, w)
        _, d1 = render_room_equirect(T1, h, w)
        _, c0 = _pano_depth_reliability(d0)
        _, c1 = _pano_depth_reliability(d1)

        # Synthetic window-to-world Sim(3) transform
        s_gt = 1.37
        R_gt = so3_exp(np.deg2rad([12.0, -25.0, 8.0]))
        t_gt = np.array([0.8, -0.4, 1.1])
        T_world_win_gt = sim3_from_sRt(s_gt, R_gt, t_gt)
        T_win_world = np.linalg.inv(T_world_win_gt)

        # Local window poses & depths (with subtle 0.4% depth noise)
        rng = np.random.default_rng(42)
        T0_loc = T_win_world @ T0
        T1_loc = T_win_world @ T1
        # Normalize local SE(3) poses (scale=1) and scale radial depths by 1/s_gt
        _, R0_l, t0_l = sim3_to_sRt(T0_loc)
        _, R1_l, t1_l = sim3_to_sRt(T1_loc)
        T0_se3 = sim3_from_sRt(1.0, R0_l, t0_l)
        T1_se3 = sim3_from_sRt(1.0, R1_l, t1_l)
        d0_loc = (d0 / s_gt) * (1.0 + rng.normal(0.0, 0.004, size=d0.shape)).astype(np.float32)
        d1_loc = (d1 / s_gt) * (1.0 + rng.normal(0.0, 0.004, size=d1.shape)).astype(np.float32)

        T_est, err = _align_window_sim3(
            ov_world_poses=[T0, T1],
            ov_old_depths=[d0, d1],
            ov_old_confs=[c0, c1],
            ov_win_poses=[T0_se3, T1_se3],
            ov_win_depths=[d0_loc, d1_loc],
            dirs=dirs,
        )
        s_est, R_est, t_est = sim3_to_sRt(T_est)
        rot_err_deg = math.degrees(float(np.linalg.norm(so3_log(R_gt.T @ R_est))))
        self.assertLess(abs(s_est - s_gt) / s_gt, 0.01)
        self.assertLess(rot_err_deg, 0.3)
        self.assertLess(float(np.linalg.norm(t_est - t_gt)), 0.025)
        self.assertLess(err, 0.03)

    def test_raw_depth_mask_and_exports_preserve_back_hemisphere(self):
        h, w = 56, 112
        dirs = spherical_directions(h, w)
        pm = dirs * 2.5  # full 360-degree sphere: ~50% have z <= 0!
        pin_mask = raw_depth_mask(pm, projection="pinhole")
        eq_mask = raw_depth_mask(pm, projection="equirectangular")
        self.assertLess(float(pin_mask.mean()), 0.52)
        self.assertGreater(float(eq_mask.mean()), 0.99)

        kf = KeyframeRecord(
            kf_id=0,
            frame_idx=0,
            timestamp_ms=0.0,
            image_rgb_01=torch.full((3, h, w), 0.5, dtype=torch.float32),
            pointmap=torch.from_numpy(pm.astype(np.float32)),
            confidence=torch.ones((h, w), dtype=torch.float32),
            weight_sum=torch.ones((h, w), dtype=torch.float32),
            obs_count=torch.ones((h, w), dtype=torch.int16),
            intrinsic=None,
            descriptor=torch.zeros(1, dtype=torch.float32),
        )
        res = PipelineResult(
            session_name="pano_unit",
            image_size=(h, w),
            total_frames_processed=1,
            elapsed_sec=0.1,
            avg_fps=10.0,
            keyframe_count=1,
            map_reuse_count=0,
            loop_closure_count=0,
            keyframes={0: kf},
            keyframe_poses_world={0: np.eye(4, dtype=np.float64)},
            frame_timestamps_ms=[0.0],
            frame_poses_world=[np.eye(4, dtype=np.float64)],
            georef=None,
            points_xyz=pm.reshape(-1, 3).astype(np.float32),
            colors_rgb=np.full((h * w, 3), 128, dtype=np.uint8),
            dem=None,
            projection="equirectangular",
            raw_point_count=h * w,
        )

        with tempfile.TemporaryDirectory() as tmp:
            raw_ply = Path(tmp) / "raw.ply"
            out_path = export_raw_ply(raw_ply, res)
            self.assertEqual(Path(out_path), raw_ply)
            loaded = trimesh.load(str(raw_ply))
            self.assertEqual(len(loaded.vertices), h * w)
            zs = np.asarray(loaded.vertices)[:, 2]
            self.assertLess(float(zs.min()), -2.0)
            self.assertGreater(float(zs.max()), 2.0)

            colmap_dir = Path(tmp) / "colmap"
            export_colmap_sparse(
                colmap_dir,
                [0],
                res.keyframe_poses_world,
                {0: None},
                res.image_size,
                res.points_xyz,
                res.colors_rgb,
                projection="equirectangular",
            )
            cam_txt = (colmap_dir / "cameras.txt").read_text(encoding="utf-8")
            self.assertIn("equirectangular", cam_txt.lower())
            self.assertTrue((colmap_dir / "images.txt").exists())
            self.assertTrue((colmap_dir / "points3D.txt").exists())

    def test_run_panorama_multiwindow_and_equirect_tsdf_bake(self):
        # Save native 280x560 panoramas while pixel_budget=224 runs at 224x448 -> tests true HD texture projection!
        h_src, w_src = 280, 560
        h, w = 224, 448
        # 7 frames moving smoothly in a curved arc inside the 6m x 3m x 5m room
        gt_poses: list[np.ndarray] = []
        gt_src_frames: list[np.ndarray] = []
        gt_model_frames: list[np.ndarray] = []
        gt_depths: list[np.ndarray] = []
        for i in range(7):
            T = np.eye(4, dtype=np.float64)
            yaw = math.radians(-18.0 + 7.0 * i)
            T[:3, :3] = so3_exp(np.array([0.0, yaw, 0.0]))
            T[:3, 3] = np.array([-0.9 + 0.30 * i, 0.05 * math.sin(i), -0.6 + 0.22 * i])
            rgb_src, _ = render_room_equirect(T, h_src, w_src)
            rgb_mod = cv2.resize(rgb_src, (w, h), interpolation=cv2.INTER_AREA)
            _, depth_mod = render_room_equirect(T, h, w)
            gt_poses.append(T)
            gt_src_frames.append(rgb_src)
            gt_model_frames.append(rgb_mod)
            gt_depths.append(depth_mod)

        # Normalize GT poses to start at origin for comparison
        T0_inv = np.linalg.inv(gt_poses[0])
        gt_rel = [T0_inv @ T for T in gt_poses]

        with tempfile.TemporaryDirectory() as tmp:
            img_paths: list[str] = []
            for i, rgb in enumerate(gt_src_frames):
                p = Path(tmp) / f"pano_{i:03d}.png"
                cv2.imwrite(str(p), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                img_paths.append(str(p))

            # Window size 4, overlap 2 -> 3 windows: [0..3], [2..5], [4..6] with differing raw scales!
            fake_bb = _FakePanoBackbone(gt_poses, gt_depths, window_scales=[1.0, 1.32, 0.84])
            fake_bb.register_frames(gt_model_frames)

            cfg = KVSlamConfig(
                backbone="panovggt",
                device="cpu",
                pixel_budget=224,
                cache_frames=4,
                enable_georef=False,
            )
            pipe = KVSlamPipeline(cfg)
            pipe.backbone = fake_bb

            info = SurveyInputInfo(
                source_path=tmp,
                source_type="images",
                session_name="pano_room_test",
                image_paths=img_paths,
            )
            res = pipe.run(info)

            self.assertEqual(res.projection, "equirectangular")
            self.assertEqual(res.keyframe_count, 7)
            self.assertGreaterEqual(fake_bb.call_count, 3)

            # Verify multi-window Sim(3) alignment + PGO recovers exact trajectory despite 1.32x & 0.84x scale shifts
            for i in range(7):
                t_est = res.keyframe_poses_world[i][:3, 3]
                t_gt = gt_rel[i][:3, 3]
                self.assertLess(
                    float(np.linalg.norm(t_est - t_gt)),
                    0.04,
                    msg=f"Pose {i} drifted: est={t_est}, gt={t_gt}",
                )

            # Verify 360-degree point cloud spans BOTH front (+Z) and back (-Z) walls
            self.assertGreater(len(res.points_xyz), 20_000)
            self.assertLess(float(res.points_xyz[:, 2].min()), -1.5)
            self.assertGreater(float(res.points_xyz[:, 2].max()), 1.5)
            self.assertLess(float(res.points_xyz[:, 0].min()), -1.8)
            self.assertGreater(float(res.points_xyz[:, 0].max()), 1.8)

            # Verify 6-face cube-map VoxelBlockGrid TSDF + spherical raycast 360-degree HD texture bake!
            baked = bake_textured_mesh(
                points_xyz=res.points_xyz,
                colors_rgb=res.colors_rgb,
                keyframes=res.keyframes,
                keyframe_poses_world=res.keyframe_poses_world,
                image_size=res.image_size,
                georef_aligned=False,
                texture_size=512,
                target_triangles=40_000,
                method="tsdf",
                projection="equirectangular",
                source_image_paths=img_paths,
            )
            self.assertEqual(baked.method, "tsdf")
            self.assertGreater(baked.triangle_count, 500)
            self.assertGreater(baked.hd_coverage_pct, 55.0)
            self.assertEqual(baked.used_keyframes, 7)

            glb_path = Path(tmp) / "pano_room.glb"
            export_baked_glb(baked, glb_path)
            self.assertGreater(glb_path.stat().st_size, 10_000)
            scene = trimesh.load(str(glb_path))
            geoms = list(scene.geometry.values()) if isinstance(scene, trimesh.Scene) else [scene]
            self.assertTrue(len(geoms) >= 1)
            verts = np.concatenate([np.asarray(g.vertices) for g in geoms], axis=0)
            # Verify baked 360-degree room spans full width & depth (all 4 walls reconstructed!)
            self.assertGreater(float(verts[:, 0].max() - verts[:, 0].min()), 4.5)
            self.assertGreater(float(verts[:, 2].max() - verts[:, 2].min()), 3.5)


if __name__ == "__main__":
    unittest.main()
