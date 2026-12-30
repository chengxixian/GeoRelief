# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for the path from optimized poses to the TSDF and its textured mesh."""
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_slam.baker import _apply_primitives_to_mesh, _remove_free_space_faces, bake_textured_mesh
from kv_slam.geometry_fit import DetectedPlane
from kv_slam.pipeline import _fused_intrinsic, _height_agrees, _pgo_update_is_continuous


class BakeConsistency(unittest.TestCase):
    def test_optimization_cannot_split_a_pinned_window(self):
        poses = {k: np.eye(4) for k in range(74)}
        for k, T in poses.items():
            T[0, 3] = 0.075 * k
        updated = {k: T.copy() for k, T in poses.items()}
        for k in range(39, 74):
            updated[k][2, 3] -= 0.54
        for loop in (False, True):
            self.assertFalse(_pgo_update_is_continuous(poses, updated, list(poses), loop=loop))
        for k in range(39, 74):
            updated[k][2, 3] = 0.01 * (k - 38)
        self.assertTrue(_pgo_update_is_continuous(poses, updated, list(poses), loop=False))
        self.assertTrue(_height_agrees(0.08, -0.07))
        self.assertFalse(_height_agrees(3.42, -1.5))

    def test_fused_focal_length_requires_consistent_rays(self):
        v, u = np.indices((64, 96), dtype=float) + 0.5
        K = np.array([[100., 0, 48], [0, 100., 32], [0, 0, 1.]])
        pm = np.stack([(u - 48) / 105, (v - 32) / 97, np.ones_like(u)], axis=-1)
        pm[::7] = np.nan
        out = _fused_intrinsic(pm, K)
        np.testing.assert_allclose(np.diag(out), [105., 97., 1.])
        np.testing.assert_equal(np.diag(K), [100., 100., 1.])
        pm[:, :, :2] *= 4.0
        np.testing.assert_equal(_fused_intrinsic(pm, K), K)
        np.testing.assert_equal(_fused_intrinsic(pm[:2, :2], K), K)

    def test_no_snap_on_a_distant_coplanar_surface(self):
        import open3d as o3d
        m = o3d.geometry.TriangleMesh()
        triangle = np.array([[0, 0, 0.005], [0.03, 0, 0.005], [0, 0.03, 0.005]])
        m.vertices = o3d.utility.Vector3dVector(np.vstack([triangle, triangle + [3, 0, 0]]))
        m.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [3, 4, 5]])
        points = triangle * [1, 1, 0]
        plane = DetectedPlane(np.array([0, 0, 1.]), 0., np.arange(3))
        locked = _apply_primitives_to_mesh(m, [plane], [], 10., points)
        self.assertTrue(locked[:3].all())
        self.assertFalse(locked[3:].any())
        np.testing.assert_allclose(np.asarray(m.vertices)[:, 2], [0, 0, 0, .005, .005, .005])

    def test_opposite_views_carve_only_free_space(self):
        import open3d as o3d
        K = np.array([[16., 0., 12.], [0., 16., 12.], [0., 0., 1.]])
        pm = torch.zeros(24, 24, 3)
        pm[..., 2] = 1.0
        kfs = {i: SimpleNamespace(intrinsic=K, pointmap=pm, confidence=torch.ones(24, 24))
               for i in range(2)}
        # Two cameras measure a wall at 2 m, so a fragment at 1 m is unsupported.
        # A second wall at 3 m is occluded, with no evidence for removal.
        poses = {i: np.diag([2., 2., 2., 1.]) for i in kfs}
        triangle = np.array([[0., 0., 0.], [0.02, 0., 0.], [0., 0.02, 0.]])
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(np.vstack([triangle + [0., 0., z] for z in (1., 2., 3.)]))
        mesh.triangles = o3d.utility.Vector3iVector(np.arange(9).reshape(3, 3))
        # A broad set of supporting views must protect a real thin feature.
        protected = o3d.geometry.TriangleMesh(mesh)
        supporting = {i: SimpleNamespace(intrinsic=K, pointmap=pm * 0.5, confidence=torch.ones(24, 24))
                      for i in range(2, 7)}
        _remove_free_space_faces(protected, {**kfs, **supporting}, {i: poses[0] for i in range(7)})
        self.assertEqual(len(protected.triangles), 3)
        _remove_free_space_faces(mesh, kfs, poses)
        np.testing.assert_equal(np.unique(np.asarray(mesh.vertices)[:, 2]), [2., 3.])

    def test_offset_layer_rejected_with_mixed_sim3_scales(self):
        h, w = 72, 96
        y, x = np.indices((h, w), dtype=np.float32)
        rays = np.stack([(x + .5 - w / 2) / 105, (y + .5 - h / 2) / 105, np.ones_like(x)], axis=2)
        K = np.array([[105., 0, w / 2], [0, 105., h / 2], [0, 0, 1.]])
        kfs, poses = {}, {}
        for k, scale in enumerate([0.7, 1., 1.8, 1.1]):
            pose = np.eye(4)
            pose[:3, :3] *= scale
            pose[0, 3] = (k - 1) * 0.015
            poses[k] = pose
            z = 1.8 if k != 3 else 1.65
            kfs[k] = SimpleNamespace(
                pointmap=torch.from_numpy(rays * float(z / scale)), intrinsic=K, lock=threading.Lock(),
                confidence=torch.full((h, w), .9), obs_count=torch.ones(h, w, dtype=torch.int16),
                image_rgb_01=torch.full((3, h, w), .6), frame_idx=k)
        points = (rays * 1.8).reshape(-1, 3)
        out = bake_textured_mesh(points, np.full_like(points, 153, dtype=np.uint8),
                                 kfs, poses, (h, w), texture_size=512, target_triangles=12000)
        self.assertEqual(out.method, 'tsdf')
        self.assertGreater(len(out.triangles), 100)
        self.assertLess(np.max(abs(out.vertices_world[:, 2] - 1.8)), 0.01)
        self.assertGreater(np.ptp(out.vertices_world[:, 0]), 1.4)
        self.assertEqual(out.hd_coverage_pct, 0.)
        self.assertTrue(np.isfinite(out.uvs).all())
        np.testing.assert_array_equal(K[:2, 2], [w / 2, h / 2])

