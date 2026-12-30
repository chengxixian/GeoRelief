# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kv_slam import compute
from kv_slam.backbones.vggt_kv import _supports_hardware_fp8
from kv_slam.reprojection import _features, _project, _recover_isolated, refine_poses
from kv_slam.postprocess import build_dem_from_pointcloud


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        compute.probe.cache_clear()
        self.addCleanup(compute.probe.cache_clear)

    def test_rocm_does_not_enter_cuda_only_paths(self):
        props = SimpleNamespace(name="AMD Radeon 780M", total_memory=8*2**30, gcnArchName="gfx1103:sramecc-")
        with (patch.object(torch.version, "hip", "7.17"), patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "get_device_properties", return_value=props),
              patch.object(compute, "_prepare_hip_cache"), patch.object(compute, "_check_ops") as ops):
            self.assertTrue(compute.probe()["rocm_available"])
            self.assertFalse(compute.probe()["cuda_available"])
            self.assertEqual(compute.probe()["gpu_arch"], "gfx1103")
            self.assertEqual(compute.resolve_compute_device("auto"), torch.device("cuda"))
            self.assertEqual(compute.resolve_compute_device("rocm"), torch.device("cuda"))
            self.assertFalse(_supports_hardware_fp8(torch.device("cuda")))
            with self.assertRaises(RuntimeError):
                compute.resolve_compute_device("cuda")
            self.assertEqual(ops.call_count, 2)

    def test_broken_hip_kernels_only_fall_back_in_auto(self):
        props = SimpleNamespace(name="Radeon", total_memory=8*2**30, gcnArchName="gfx1103")
        with (patch.object(torch.version, "hip", "7"), patch.object(torch.cuda, "is_available", return_value=True),
              patch.object(torch.cuda, "get_device_properties", return_value=props),
              patch.object(compute, "_prepare_hip_cache"), patch.object(compute, "_check_ops", side_effect=RuntimeError("MIOpen"))):
            self.assertEqual(compute.resolve_compute_device("auto").type, "cpu")
            with self.assertRaisesRegex(RuntimeError, "MIOpen"):
                compute.resolve_compute_device("rocm")

    def test_cpu_does_not_initialize_a_driver(self):
        with patch.object(compute, "probe", side_effect=AssertionError):
            self.assertEqual(compute.resolve_compute_device("cpu").type, "cpu")
            with self.assertRaises(ValueError):
                compute.resolve_compute_device("bogus")


class ReprojectionTests(unittest.TestCase):
    def test_both_camera_jacobians_match_finite_difference(self):
        K = np.array([[400.,0.,190.],[0.,395.,125.],[0.,0.,1.]])
        A, B = np.eye(4), np.eye(4)
        A[:3,:3] = Rotation.from_rotvec([.02,.03,.01]).as_matrix() * 1.2
        B[:3,:3] *= 0.8
        B[0,3] = .12
        X = np.array([[.3,.2,1.2],[-.2,.14,2.2]])
        r, J = _project(A, B, X, 0., K, True)
        for j in range(12):
            a, b = A.copy(), B.copy()
            target = b if j >= 6 else a
            eps = 1e-7
            if j%6<3:
                target[j%3,3] += eps
            else:
                d = Rotation.from_rotvec(eps*np.eye(3)[j%3]).as_matrix()
                target[:3,:3] = d @ target[:3,:3]
            dr = (_project(a, b, X, 0., K, True)[0]-r)/eps
            np.testing.assert_allclose(dr, J[:,:,j], atol=1e-4)

    def test_textured_plane_reduces_error_without_scale_or_gravity_drift(self):
        h, w = 180, 256
        buf = np.random.default_rng(7).integers(0, 255, (h,w+32), dtype=np.uint8)
        K = np.array([[220.,0.,128.],[0.,220.,90.],[0.,0.,1.]])
        poses, kfs = {}, {}
        depth = torch.full((h,w,3), 2.)
        for i, offset in enumerate([0., 1.7, -.7, 1., -1.4]):
            image = cv2.GaussianBlur(buf[:, 5*i:5*i+w], (3,3), 0)
            kfs[i] = SimpleNamespace(pointmap=depth, confidence=torch.ones(h,w), intrinsic=K,
                image_rgb_01=torch.from_numpy(image).float()[None].expand(3,-1,-1)/255)
            poses[i]=np.eye(4)
            poses[i][0,3] = (i*5+offset)*2/220
        g = np.array([0.,1.,0.])
        new, stats = refine_poses(list(kfs), kfs, poses, gravity=g)
        self.assertTrue(stats.get("accepted"), stats)
        self.assertLess(stats["after"], .4*stats["before"])
        np.testing.assert_array_equal(new[0], poses[0])
        for T in new.values():
            np.testing.assert_allclose(T[:3,:3] @ g, g, atol=1.e-10)
            self.assertAlmostEqual(np.linalg.det(T[:3,:3]), 1.)
        self.assertEqual(refine_poses(list(kfs), kfs, poses, cancelled=lambda:True), ({},{}))
        for k in kfs.values():
            k.image_rgb_01 = torch.zeros(3,h,w)
        self.assertEqual(refine_poses(list(kfs), kfs, poses), ({},{}))

    def test_wide_baseline_recovery_respects_gravity_and_rejects_unrelated_images(self):
        rng = np.random.default_rng(49)
        h, w = 220, 320
        K = np.array([[250.,0.,160.], [0.,250.,110.], [0.,0.,1.]])
        def features():
            image = rng.integers(0, 255, (h,w), dtype=np.uint8)
            frame = SimpleNamespace(pointmap=torch.full((h,w,3), 2.), confidence=torch.ones(h,w),
                intrinsic=K, image_rgb_01=torch.from_numpy(image).float()[None].expand(3,-1,-1)/255)
            return _features(frame, .1)
        a = features()
        A, B = np.eye(4), np.eye(4)
        B[0,3] = .21
        g = np.array([0.,1.,0.])
        pose = _recover_isolated(a, a, A, B, g)
        np.testing.assert_allclose(pose, A, atol=1.e-5)
        self.assertIsNone(_recover_isolated(a, features(), A, B, g))
        self.assertIsNone(_recover_isolated(a, a, A, A, g))

    def test_tiled_dem_handles_both_vertical_axes(self):
        p = np.random.default_rng(2).uniform(-1.,1., (300007,3)).astype(np.float32)
        A = build_dem_from_pointcloud(p,z_axis=1)
        q = p[:,[0,2,1]].copy()
        q[:,2] *= -1
        B = build_dem_from_pointcloud(q,z_axis=2)
        np.testing.assert_array_equal(A.elev,B.elev)
