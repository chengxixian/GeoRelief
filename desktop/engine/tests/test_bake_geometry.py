# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU regressions for measured planes, disconnected objects and SDF support."""

import unittest

import numpy as np

from kv_slam.geometry_fit import prune_floating_clusters, regularize_scene_geometry
from kv_slam.neural_sdf import _surface_blocks, _supported_voxel_weights


def _wall(angle_deg):
    x, z = np.mgrid[-0.8:0.8:50j, -2:2:125j].reshape(2, -1)
    angle = np.radians(angle_deg)
    pts = np.column_stack((x, z * np.sin(angle), z * np.cos(angle)))
    normal = np.array([0.0, np.cos(angle), -np.sin(angle)])
    return pts, normal


class BakeGeometryTest(unittest.TestCase):
    def test_regularization_preserves_measured_tilt(self):
        pts, normal = _wall(5)
        result, _, _, report = regularize_scene_geometry(
            pts, np.zeros_like(pts), np.tile(normal, (len(pts), 1)), enable_cylinder_snap=False,
        )
        self.assertEqual(len(report.planes), 1)
        self.assertGreater(abs(report.planes[0].normal @ normal), 0.99999)
        np.testing.assert_allclose(result, pts, atol=1e-6)

    def test_plane_indices_still_reference_output_after_ghost_removal(self):
        wall, normal = _wall(0)
        ghost = wall[::40] + normal * 0.05
        pts = np.vstack((ghost, wall))
        result, _, _, report = regularize_scene_geometry(
            pts, np.zeros_like(pts), np.tile(normal, (len(pts), 1)), enable_cylinder_snap=False,
        )
        self.assertEqual(len(report.planes), 1)
        self.assertGreater(report.removed_ghost_layer_pts, 0)
        indices = report.planes[0].inlier_indices
        np.testing.assert_array_equal(indices, np.flatnonzero(report.plane_mask))
        np.testing.assert_allclose(result[indices], wall, atol=1e-6)

    def test_keep_separate_panels_while_removing_isolated_specks(self):
        x, y = np.mgrid[0:0.5:25j, 0:0.5:25j].reshape(2, -1)
        panels = np.vstack([np.column_stack((x + i, y, np.zeros_like(y))) for i in range(5)])
        specks = np.tile([1.75, 0.25, 0.0], (16, 1))
        pts = np.vstack((panels, specks))
        result, colors, mask = prune_floating_clusters(pts, pts, keep_top_k=3)
        np.testing.assert_array_equal(result, panels)
        np.testing.assert_array_equal(colors, pts[mask])

    def test_neural_block_budget_never_returns_a_spatial_prefix(self):
        pts = np.array([[-1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        self.assertIsNone(_surface_blocks(pts, 1.0, budget=1))
        self.assertIsNone(_surface_blocks(pts, 1.0, budget=53))
        blocks = _surface_blocks(pts, 1.0, budget=54)
        self.assertEqual(blocks.shape, (54, 3))
        self.assertEqual(blocks[:, 0].min(), -2)
        self.assertEqual(blocks[:, 0].max(), 3)

    def test_neural_weights_require_nearby_measurements_and_a_finite_sdf(self):
        pts = np.array([[0.0, 0.0, 0.0]])
        xyz = np.zeros((5, 3))
        xyz[:, 2] = [0.0, 0.02, 0.04, 0.0, 0.0]
        sdf = np.array([0.0, -0.02, 0.0, np.nan, 0.05])
        weights = _supported_voxel_weights(pts, xyz, sdf, voxel_size=0.01)
        np.testing.assert_array_equal(weights, [2.0, 2.0, 0.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
