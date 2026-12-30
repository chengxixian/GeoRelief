# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only regressions for sliding-window and sparse pose graph optimization."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_slam import pose_graph
from kv_slam.geometry import sim3_inv, so3_exp
from kv_slam.pose_graph import Sim3FactorEdge, Sim3PoseGraph


class PoseGraphPriorTests(unittest.TestCase):
    def test_window_preserves_global_barometer_origin(self):
        graph = Sim3PoseGraph()
        up = np.array([0.0, -1.0, 0.0])
        for kid in range(4):
            pose = np.eye(4)
            pose[:3, 3] = np.array([3.0, 5.0, 0.0]) + kid * up
            graph.add_keyframe(kid, pose)
            graph.add_altitude_prior(kid, kid, up)
            if kid:
                relative = sim3_inv(graph.poses[kid - 1]) @ pose
                graph.add_edge(Sim3FactorEdge(kid - 1, kid, 0, relative, 1.0, 1.0))

        before = np.stack(list(graph.poses.values()))
        cost = graph.optimize_window([1, 2, 3])
        np.testing.assert_allclose(np.stack(list(graph.poses.values())), before, atol=1e-9)
        self.assertAlmostEqual(cost, 0.0)

    def test_trial_cost_includes_all_priors_with_matching_huber_thresholds(self):
        graph = Sim3PoseGraph()
        graph.add_keyframe(0, np.eye(4))
        graph.add_keyframe(1, np.eye(4))
        graph.add_edge(Sim3FactorEdge(0, 1, 0, np.eye(4), 1.0, 1.0))
        graph.add_orientation_prior(1, so3_exp(np.array([0.3, 0.0, 0.0])), weight=2.0)
        graph.add_altitude_prior(1, 0.2, np.array([0.0, 0.0, 1.0]), weight=1.0)
        graph.add_position_prior(1, np.array([0.4, 0.0, 0.0]), weight=1.0)
        # A null update must cost exactly the same as the linearization point.
        solve = np.linalg.solve

        def zero_step(matrix, rhs):
            return np.zeros_like(rhs) if rhs.size == 15 else solve(matrix, rhs)

        with patch.object(np.linalg, "solve", side_effect=zero_step):
            cost = graph.optimize(max_iters=1)
        self.assertAlmostEqual(cost, 0.5 * (2.0 * 0.3**2 + 0.2**2 + 0.4**2))

    def test_sparse_normal_matrix_is_symmetric(self):
        graph = Sim3PoseGraph()
        # More than 1500 variables selects the sparse path. A nonzero baseline
        # makes the off-diagonal cross block itself non-symmetric.
        for kid in range(215):
            pose = np.eye(4)
            pose[0, 3] = kid
            graph.add_keyframe(kid, pose)
        graph.add_edge(Sim3FactorEdge(0, 1, 0, graph.poses[1], 1.0, 1.0))
        with patch.object(pose_graph, "spsolve", wraps=pose_graph.spsolve) as solver:
            graph.optimize(max_iters=1)
        solver.assert_called_once()
        matrix = solver.call_args.args[0]
        np.testing.assert_allclose((matrix - matrix.T).data, 0.0, atol=1e-10)

    def test_legacy_gimbal_lock_compass_flips_disable_yaw_globally(self):
        from kv_slam.georef import ImuAttitudeModel, TelemetryRecord

        # Simulate legacy 15Hz landscape (roll ~ 90 deg) Euler telemetry flipping +/-180 deg
        recs = []
        for i in range(40):
            az = 270.0 if (i // 4) % 2 == 0 else 75.0
            recs.append(
                TelemetryRecord(
                    t_rel_ms=float(i * 100),
                    t_utc_ms=1700000000000 + i * 100,
                    has_gnss=False,
                    lat=0.0,
                    lon=0.0,
                    east_m=0.0,
                    north_m=0.0,
                    fused_alt_m=100.0,
                    h_acc_m=10.0,
                    v_acc_m=1.0,
                    is_stationary=False,
                    azimuth_deg=az,
                    pitch_deg=-10.0,
                    roll_deg=89.5 + (i % 3) * 0.6,
                    orientation_valid=True,
                )
            )
        imu = ImuAttitudeModel(recs)
        self.assertTrue(imu.yaw_corrupted)
        for i in range(40):
            self.assertFalse(imu.query_is_yaw_clean(float(i * 100)))


if __name__ == "__main__":
    unittest.main()
