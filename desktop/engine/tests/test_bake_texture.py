# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from kv_slam.baker import (
    _TextureCandidates,
    _accumulate_texture_view,
    _depth_visible,
    _load_hd_keyframe_images,
    _sample_rgb8,
)


class BakeTextureTests(unittest.TestCase):
    def test_hd_frame_matches_tracking_with_stale_rotation_and_truncated_timestamps(self):
        source = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        kfs = {3: SimpleNamespace(frame_idx=4, timestamp_ms=400)}
        with patch.object(cv2, "VideoCapture") as capture:
            cap = capture.return_value
            cap.read.return_value = True, source
            frames = _load_hd_keyframe_images(
                [3], kfs, __file__, None, 0, [0, 33, 66], 3, video_auto_orientation=False
            )
            cap.set.assert_any_call(cv2.CAP_PROP_ORIENTATION_AUTO, 0.0)
            self.assertEqual(cap.grab.call_count, 12)
            cap.read.assert_called_once()
            cap.release.assert_called_once()
            np.testing.assert_array_equal(frames[3], source[:, :, ::-1])

            cap.reset_mock()
            frames = _load_hd_keyframe_images([3], kfs, __file__, None, 90, None, 3)
            cap.set.assert_not_called()
            self.assertEqual(cap.grab.call_count, 12)
            cap.read.assert_called_once()
            np.testing.assert_array_equal(frames[3], np.rot90(source[:, :, ::-1], -1))

    def test_half_pixel_sampling_and_large_coordinate_batches(self):
        img = np.zeros((4, 5, 3), dtype=np.uint8)
        img[1, 2] = (20, 90, 180)
        samples = _sample_rgb8(img, np.full(40_000, 2.5), np.full(40_000, 1.5))
        np.testing.assert_array_equal(samples, np.broadcast_to(img[1, 2], (40_000, 3)))
        half = _sample_rgb8(img, np.array([3.0]), np.array([1.5]))
        np.testing.assert_array_equal(half, [[10, 45, 90]])

    def test_depth_gate_rejects_occluded_or_missing_rays_but_accepts_slopes(self):
        visible = _depth_visible(
            np.array([2, 2, 2, 2, 2]),
            np.array([2, np.inf, 1.96, 2, 2]),
            np.array([2, 2, 1.96, 1.96, 1.98]),
            np.array([1, 1, 1, 1, 0.4]),
            400,
        )
        np.testing.assert_array_equal(visible, [True, False, False, False, True])

    def test_best_pair_rejects_displaced_edges_and_blends_consistent_views(self):
        bank = _TextureCandidates(4)
        ids = np.arange(3)
        for _ in range(25):
            bank.add(ids, np.full((3, 3), 20, np.uint8), np.full(3, 0.3), False)
        bank.add(ids, np.full((3, 3), 188, np.uint8), np.full(3, 0.9), False)
        bank.add(ids, np.array([[16]*3, [200]*3, [30]*3], np.uint8), np.array([1.0, 1.0, 0.6]), True)
        texture = np.full((4, 3), 0.4, np.float32)
        self.assertEqual(bank.blend_into(texture), 50.0)
        self.assertLess(texture[0, 0] * 255, 17)
        self.assertTrue(190 < texture[1, 0] * 255 < 199)
        self.assertAlmostEqual(texture[2, 0] * 255, 188.0, places=3)
        np.testing.assert_allclose(texture[3], 0.4)

    def test_projection_favors_center_and_rejects_hidden_or_backfacing_points(self):
        points = np.array([[0, 0, 1], [0, 0, 1.04], [0, 0, 1], [-0.45, 0, 1]], np.float32)
        normals = np.array([[0, 0, -1], [0, 0, -1], [0, 0, 1], [0, 0, -1]], np.float32)
        bank = _TextureCandidates(len(points))
        base = np.full_like(points, 0.5)
        image = np.full((64, 64, 3), 128, np.uint8)
        depth = np.ones((64, 64), dtype=np.float32)
        self.assertTrue(_accumulate_texture_view(
            bank, points, normals, base, image, True, 150.0, 8.0,
            (64, 64, 32, 32), np.eye(4), np.zeros(3), depth,
        ))
        self.assertGreater(bank.score[0, 0], bank.score[0, 3])
        self.assertGreater(bank.score[0, 3], 0.0)
        np.testing.assert_array_equal(bank.score[0, 1:3], [0, 0])

    def test_resolution_focus_and_angle_influence_view_selection(self):
        def score(size, focus, cosine):
            bank = _TextureCandidates(1)
            _accumulate_texture_view(
                bank, np.array([[0, 0, 1]], np.float32),
                np.array([[np.sqrt(1 - cosine**2), 0, -cosine]], np.float32),
                np.full((1, 3), 0.5, np.float32), np.full((size, size, 3), 128, np.uint8),
                True, focus, 5.0, (size, size, size / 2, size / 2),
                np.eye(4), np.zeros(3), np.ones((64, 64), np.float32),
            )
            return bank.score[0, 0]

        clear = score(256, 160, 1.0)
        self.assertGreater(clear, score(64, 160, 1.0))
        self.assertGreater(clear, score(256, 20, 1.0))
        self.assertGreater(clear, score(256, 160, 0.5))
