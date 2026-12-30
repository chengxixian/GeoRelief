# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic geometry checks for live previews and final point cloud fusion."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_slam.config import KVSlamConfig
from kv_slam.geometry import backproject_depth_to_pointmap
from kv_slam.multiview import MultiViewFilter
from kv_slam.pipeline import (
    KeyframeRecord, KVSlamPipeline, _align_translation_known_rotation, _validated_intrinsics,
)


def plane(kid, depth, confidence, size=24):
    K = torch.tensor([[size, 0, size / 2], [0, size, size / 2], [0, 0, 1]], dtype=torch.float32)
    z = torch.full((size, size), float(depth))
    c = torch.full_like(z, confidence)
    color = torch.zeros((3, size, size))
    color[kid % 3] = 1
    return KeyframeRecord(
        kid, kid, float(kid), color, backproject_depth_to_pointmap(z, K), c, c.clone(),
        torch.ones_like(z, dtype=torch.int16), K.numpy(), torch.zeros(1),
    )


def masks(views, poses, kid, device):
    kf = views[kid]
    T = poses[kid]
    xyz = kf.pointmap.numpy().reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    cf, obs = kf.confidence.numpy().reshape(-1), kf.obs_count.numpy().reshape(-1)
    check = MultiViewFilter(list(views), views, poses, 0.10, device)
    if device is None:
        return check.keep(kid, xyz, cf, obs)
    return check.keep(kid, *(torch.as_tensor(x, device=device) for x in (xyz, cf, obs))).cpu().numpy()


class MultiViewTests(unittest.TestCase):
    def assert_visibility(self, views, kid, expected, poses=None):
        if poses is None:
            poses = {k: np.eye(4) for k in views}
        devices = [None, torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            with self.subTest(device=device, kid=kid):
                actual = masks(views, poses, kid, device)
                np.testing.assert_array_equal(actual, np.broadcast_to(expected, actual.shape))

    def test_identical_frames_no_pixel_shift(self):
        kf = plane(0, 2, 0.8, 120)
        p = kf.pointmap.double().numpy()
        # Use exact float64 pixel centers to catch round-to-even on half pixels.
        v, u = np.mgrid[:120, :120]
        p[..., 0], p[..., 1] = (u + 0.5 - 60) / 60, (v + 0.5 - 60) / 60
        c = kf.confidence.numpy()
        _, t, R, overlap, err = _align_translation_known_rotation(
            p, c, kf.intrinsic, p, c, np.eye(3), [np.zeros(3)],
        )
        np.testing.assert_allclose(t, 0, atol=1e-10)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-10)
        self.assertEqual(overlap, 1)
        self.assertLess(err, 1e-10)

    def test_local_evidence_and_last_pixel_on_sim3(self):
        views = {0: plane(0, 2, 0.8), 1: plane(1, 1.06, 0.8)}
        poses = {k: np.eye(4) for k in views}
        poses[1][:3, :3] *= 2
        for T in poses.values():
            T[:3, 3] = [10000, -30000, 125]
        views[0].obs_count[::2, ::2] = 5
        expected = views[0].obs_count.numpy().ravel() > 1
        self.assert_visibility(views, 0, expected, poses)
        self.assert_visibility(views, 1, ~expected, poses)

    def test_consensus_beats_isolated_high_confidence_layer(self):
        views = {0: plane(0, 2, 0.7), 1: plane(1, 2.01, 0.7), 2: plane(2, 2.12, 0.95)}
        self.assert_visibility(views, 0, True)
        self.assert_visibility(views, 1, True)
        self.assert_visibility(views, 2, False)

    def test_equal_size_layers_choose_one(self):
        views = {i: plane(i, z, 0.8) for i, z in enumerate([2, 2, 2.12, 2.12])}
        for i in views:
            self.assert_visibility(views, i, i >= 2)

    def test_batched_votes_match_individual_views_including_last_short_batch(self):
        views = {i: plane(i, 2 + .06 * (i % 4), .80) for i in range(15)}
        poses = {k: np.eye(4) for k in views}
        check = MultiViewFilter(list(views), views, poses, .10, torch.device("cpu"))
        neighbors = check._neighbors(0)
        kf = views[0]
        args = (0, kf.pointmap.reshape(-1, 3).double(), kf.confidence.flatten(),
                kf.obs_count.flatten(), neighbors)
        ref = check._vote(*args, 1)
        for batch in (2, 5, 11, 12):
            self.assertTrue(torch.equal(check._vote(*args, batch), ref))

    def test_oom_retries_same_neighbors_with_smaller_batches(self):
        views = {i: plane(i, 2, .80) for i in range(6)}
        check = MultiViewFilter(list(views), views, {k: np.eye(4) for k in views}, .10, torch.device("cuda"))
        with patch.object(check, "_vote", side_effect=[torch.cuda.OutOfMemoryError(), True, True]) as vote, \
                patch.object(torch.cuda, "empty_cache"):
            for _ in range(2):
                self.assertTrue(check.keep(0, np.zeros((128,3)), None, None))
        self.assertEqual([c.args[-1] for c in vote.call_args_list], [5,2,2])
        self.assertEqual(vote.call_args_list[0].args[-2], vote.call_args_list[1].args[-2])

    def test_occlusion_unobserved_and_unreliable_depth(self):
        views = {0: plane(0, 3, 0.8), 1: plane(1, 1.5, 0.8)}
        self.assert_visibility(views, 0, True)
        self.assert_visibility(views, 1, False)
        views[0].confidence.fill_(0.01)
        self.assert_visibility(views, 1, True)
        views[0].confidence.fill_(0.8)
        poses = {k: np.eye(4) for k in views}
        poses[0][0, 3] = 10
        self.assert_visibility(views, 1, True, poses)
        views[0].pointmap[:, :, 2] = float("nan")
        self.assert_visibility(views, 1, True)

    def test_all_rejected_frame_is_absent_from_preview_and_export(self):
        views = {0: plane(0, 2, 0.5), 1: plane(1, 2.12, 0.9)}
        poses = {k: np.eye(4) for k in views}
        x, c = KVSlamPipeline._build_live_cloud_snapshot(list(views), views, poses, 0.1)
        clouds = [(np.reshape(x, (-1, 3)), np.reshape(c, (-1, 3)))]
        with patch.dict(sys.modules, {"open3d": None}):
            for device in (["cpu", "auto"] if torch.cuda.is_available() else ["cpu"]):
                pipe = KVSlamPipeline(KVSlamConfig(device=device))
                clouds.append(pipe._fuse_dense_cloud(list(views), views, poses))
        for xyz, rgb in clouds:
            self.assertGreater(len(xyz), 0)
            self.assertEqual(xyz.shape, rgb.shape)
            np.testing.assert_allclose(xyz[:, 2], 2.12, atol=1e-5)
            np.testing.assert_array_equal(rgb, np.broadcast_to([0, 255, 0], rgb.shape))

    def test_single_anchor_corrects_scale_about_camera(self):
        kf = plane(0, 2, 0.8)
        local, world = np.eye(4), np.eye(4)
        local[:3, 3], world[:3, 3] = [1, 0, -2], [100, -3, 9]
        world[:3, :3] *= 3
        pipe = KVSlamPipeline(KVSlamConfig(device="cpu"))
        transform, err = pipe._estimate_local_to_world(
            [0], {0: local}, {0: kf.pointmap / 2}, {0: world}, {0: kf},
        )
        np.testing.assert_allclose((transform @ local)[:3, 3], world[:3, 3])
        np.testing.assert_allclose(transform[:3, :3], 6 * np.eye(3))
        self.assertLess(err, 1e-6)

    def test_only_accept_verified_intrinsics(self):
        kf = plane(0, 2, 0.8, 96)
        fitted = _validated_intrinsics(kf.pointmap, kf.confidence, 0.1)
        np.testing.assert_allclose(fitted, kf.intrinsic, atol=1e-4)
        kf.pointmap[..., :2] = 0
        self.assertIsNone(_validated_intrinsics(kf.pointmap, kf.confidence, 0.1))


if __name__ == "__main__":
    unittest.main()
