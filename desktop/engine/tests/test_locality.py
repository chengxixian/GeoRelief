# SPDX-License-Identifier: GPL-3.0-or-later
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kv_slam.config import KVSlamConfig
from kv_slam.locality import local_candidates, local_radius, near_pose, plausible_recovery, visibility_radius
from kv_slam.loop_closure import LoopClosureDetector
from kv_slam.pipeline import _sync_frame_poses
from kv_slam.selector import select_historical_support_views, SupportEvalResult


def pose(x, yaw=0.):
    t = np.eye(4)
    t[0, 3] = x
    t[:3, :3] = [[np.cos(yaw),0.,np.sin(yaw)], [0.,1.,0.], [-np.sin(yaw),0.,np.cos(yaw)]]
    return t


class LocalSearchTests(unittest.TestCase):
    def setUp(self):
        self.cfg = KVSlamConfig(k=16, n_pool=32)
        self.ids = list(range(45))
        self.poses = {i: pose((i-44)*.05) for i in self.ids}
        self.poses[0] = pose(.01)  # genuine old revisit
        self.poses[42] = pose(4.)  # one bad anchor surrounded by good ones
        self.poses[41] = pose(.01, np.pi)

    def test_active_and_fallback_cannot_bypass_locality(self):
        with patch("kv_slam.selector.evaluate_geometric_support",
                   return_value=SupportEvalResult(0., 0., {}, {}, {}, {}, False)) as check:
            result, _, _ = select_historical_support_views(
                [0, 1, 41, 42], self.ids, self.poses, {}, {}, pose(.01), torch.empty(0),
                torch.empty(0), self.cfg, torch.device("cpu"))
            pool = check.call_args.kwargs["ref_kf_ids"]
        self.assertFalse({0, 1, 41, 42}.intersection(pool))
        self.assertTrue(set(result).issubset(set(pool)))
        self.assertIn(44, result)

    def test_outlier_does_not_expand_radius_or_move_search_center(self):
        r = local_radius(self.ids, self.poses, 5.)
        self.assertAlmostEqual(r, .3)
        self.assertTrue(near_pose(self.poses[0], self.poses[44], r, .1))
        self.assertFalse(near_pose(self.poses[42], self.poses[44], r, .1))
        self.assertEqual(local_candidates(self.ids, self.poses, self.cfg, view=pose(4.)), {44})
        self.assertTrue(plausible_recovery(pose(.08), pose(0.), self.ids, self.poses, self.cfg, 100))
        self.assertFalse(plausible_recovery(pose(3.), pose(0.), self.ids, self.poses, self.cfg, 5000))
        self.assertFalse(plausible_recovery(pose(np.nan), pose(0.), self.ids, self.poses, self.cfg, 100))

    def test_relocalization_excludes_far_lookalikes_before_ranking(self):
        detector = LoopClosureDetector(self.cfg, torch.device("cpu"))
        for i,d in [(0,[1.,0.]),(4,[1.,0.01]),(10,[.98,.2]),(12,[.7,.7])]:
            detector.register_keyframe(i,torch.tensor(d))
        query = torch.tensor([1., 0.])
        with patch("torch.linalg.norm", wraps=torch.linalg.norm) as score:
            self.assertEqual(detector.retrieve_reloc_candidates(query, top_k=2, allowed_ids={10, 12}), [10, 12])
            self.assertEqual(score.call_args.args[0].shape[0], 2)
        detector.unregister_keyframe(10)
        self.assertEqual(detector.retrieve_reloc_candidates(query, allowed_ids={10, 12}), [12])
        self.assertEqual(detector.retrieve_reloc_candidates(query, allowed_ids={10}), [])

    def test_final_pose_update_carries_rotation_scale_and_translation_into_tail(self):
        frames = {3: SimpleNamespace(timestamp_ms=100.), 1: SimpleNamespace(timestamp_ms=0.)}
        last = pose(12., np.pi / 2)
        last[:3, :3] *= 2.
        corrected = _sync_frame_poses([3, 1], frames, {1: pose(10.), 3: last},
                                      [0, 50, 100, 200, 300, 400, 500],
                                      [pose(x) for x in [0., .5, 1., 1.1, 1.2, 9., 1.3]], pose(1.))
        self.assertAlmostEqual(corrected[1][0, 3], 11.)
        np.testing.assert_allclose(corrected[2], last, atol=1e-8)
        for step, result in zip([.1, .2, .2, .3], corrected[3:]):
            np.testing.assert_allclose(result, last @ pose(step), atol=1e-8)

    def test_visibility_radius_scales_with_scene_even_after_georeferencing(self):
        centers = np.stack([self.poses[i][:3,3] for i in self.ids])
        r = visibility_radius(centers, 40, 1.)
        self.assertLess(r, .85)
        self.assertAlmostEqual(visibility_radius(centers*20+1e5, 40, 20.), 20*r)
        self.assertGreater(visibility_radius(np.zeros((6,3)), 4, 2.), 0.)
