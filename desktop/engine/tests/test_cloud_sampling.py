# SPDX-License-Identifier: GPL-3.0-or-later
"""Cloud limits must preserve late keyframes on both NumPy and Torch paths."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kv_slam.postprocess import clean_point_cloud, clean_point_cloud_gpu


class CloudSamplingTest(unittest.TestCase):
    def _check_cloud(self, count: int, limit: int) -> None:
        xyz = np.zeros((count, 3), dtype=np.float32)
        xyz[:, 0] = np.arange(count, dtype=np.float32)
        rgb = np.zeros((count, 3), dtype=np.uint8)
        rgb[:, 0] = np.arange(count, dtype=np.uint8)
        rgb[:, 2] = 255
        with patch.dict(sys.modules, {"open3d": None}):
            cpu = clean_point_cloud(xyz, rgb, remove_outliers=False, max_points=limit)
        # CPU tensors exercise the same indexing code without a CUDA dependency.
        tensors = clean_point_cloud_gpu(
            torch.from_numpy(xyz), torch.from_numpy(rgb), remove_outliers=False, max_points=limit,
        )
        for pts, colors in (cpu, tensors):
            ids = pts[:, 0].astype(np.int64)
            self.assertEqual(len(ids), min(limit, count))
            np.testing.assert_array_equal(colors, rgb[ids])
            if len(ids) > 1:
                target = np.linspace(0, count - 1, len(ids))
                # Allow half a row per pass, rescaled to the original cloud.
                tol = 0.5 if count <= 550_000 else 0.5 + 0.5 * (count - 1) / 549_999
                np.testing.assert_allclose(ids, target, atol=tol, rtol=0)
                self.assertEqual((ids[0], ids[-1]), (0, count - 1))
                self.assertTrue(np.all(np.diff(ids) > 0))

    def test_final_limit(self):
        for limit in (1, 7, 13, 17, 30):
            with self.subTest(limit=limit):
                self._check_cloud(17, limit)

    def test_pre_limit_and_final_limit(self):
        self._check_cloud(1_300_002, 73)


if __name__ == "__main__":
    unittest.main()
