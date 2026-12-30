# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only checks for gravity-preserving SLAM to ENU alignment."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_slam.geometry import ransac_umeyama_sim3, sim3_to_sRt, so3_exp
from kv_slam.georef import TelemetryRecord, align_slam_to_georelief_enu


def align(x, y, up=None, h_acc=0.7):
    """Simulate a capture with a 700 ms recorder startup delay."""
    poses, times, records = {}, {}, []
    for i, (p, (e, n, z)) in enumerate(zip(x, y)):
        poses[i] = np.eye(4)
        poses[i][:3, 3] = p
        times[i] = i * 200.0
        records.append(TelemetryRecord(
            t_rel_ms=times[i] + 700.0, t_utc_ms=0, has_gnss=True, lat=0.0, lon=0.0,
            east_m=e, north_m=n, fused_alt_m=z, h_acc_m=h_acc, v_acc_m=0.8,
            is_stationary=False, azimuth_deg=0.0, pitch_deg=0.0, roll_deg=0.0,
        ))
    return align_slam_to_georelief_enu(
        times, poses, records, 0.0, 0.0, time_offset_ms=700.0, gravity_world=up,
    )


class GravityAlignmentTests(unittest.TestCase):
    def setUp(self):
        t = np.linspace(0.0, 1.0, 41)
        self.y = np.column_stack((70 - 23 * t, -8 + 2 * t ** 2, 160 + 2 * np.clip(4 * t - 1, 0, 1)))
        self.translation = np.array([60.0, -3.0, 160.0])
        self.rotation = so3_exp(np.array([1.4, -0.6, 0.3]))
        self.scale = 3.2
        self.x = (self.y - self.translation) @ self.rotation / self.scale
        self.up = self.rotation[2]

    def test_wrong_altitude_trend_cannot_tilt_stairs_or_change_scale(self):
        dst = self.y.copy()
        dst[:, 2] = 320.0 - dst[:, 2]
        result = align(self.x, dst, self.up * 9.81)
        self.assertTrue(result.aligned)
        scale, rot, shift = sim3_to_sRt(result.T_enu_slam)
        np.testing.assert_allclose(rot, self.rotation, atol=1e-9)
        np.testing.assert_allclose(shift[:2], self.translation[:2], atol=1e-9)
        self.assertAlmostEqual(scale, self.scale)
        projected = self.x @ result.T_enu_slam[:3, :3].T + shift
        self.assertAlmostEqual(projected[-1, 2] - projected[0, 2], 2.0)
        errors = np.linalg.norm(projected - dst, axis=1)
        self.assertEqual(result.inlier_count, np.count_nonzero(errors < 3.0))
        self.assertAlmostEqual(result.rmse_m, np.sqrt(np.mean(errors[errors < 3.0] ** 2)))

    def test_straight_walk_and_antiparallel_up(self):
        t = np.arange(17.0)
        x = np.column_stack((t, t * 0, t * 0))
        y = np.column_stack((t * 0 + 2, 50 - 2 * t, t * 0 + 120))
        result = align(x, y, np.array([0.0, 0.0, -1.0]))
        self.assertTrue(result.aligned)
        s, R, shift = sim3_to_sRt(result.T_enu_slam)
        self.assertAlmostEqual(s, 2.0)
        self.assertAlmostEqual(np.linalg.det(R), 1.0)
        np.testing.assert_allclose(R @ [0, 0, -1], [0, 0, 1], atol=1e-9)
        np.testing.assert_allclose(s * x @ R.T + shift, y, atol=1e-9)

    def test_horizontal_and_vertical_outliers_are_rejected(self):
        dst = self.y.copy()
        dst[::7, :2] += [16, -11]
        dst[3::7, 2] += 45
        result = align(self.x, dst, self.up)
        self.assertTrue(result.aligned)
        self.assertEqual(result.inlier_count, len(dst) - 12)
        self.assertAlmostEqual(result.rmse_m, 0.0)
        s, R, t = sim3_to_sRt(result.T_enu_slam)
        self.assertAlmostEqual(s, self.scale)
        np.testing.assert_allclose(R, self.rotation, atol=1e-9)
        np.testing.assert_allclose(t, self.translation, atol=1e-9)

    def test_vertical_motion_and_poor_horizontal_accuracy_are_insufficient(self):
        y = self.y.copy()
        y[:, :2] = [10, 25]
        y[:, 2] = np.arange(len(y))
        for x, dst, acc in ((y, y, 0.5), (self.y, y, 0.5), (self.y, self.y, 20.0)):
            result = align(x, dst, np.array([0.0, 0.0, 1.0]), h_acc=acc)
            self.assertFalse(result.aligned)
            np.testing.assert_array_equal(result.T_enu_slam, np.eye(4))

    def test_missing_or_invalid_up_keeps_unconstrained_fit(self):
        expected, _ = ransac_umeyama_sim3(self.x, self.y, inlier_thresh_m=3.0)
        for up in (None, np.zeros(3), np.array([0.0, np.nan, 1.0])):
            result = align(self.x, self.y, up)
            self.assertTrue(result.aligned)
            np.testing.assert_allclose(result.T_enu_slam, expected, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
