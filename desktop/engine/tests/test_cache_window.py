# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only checks for KV window sizing and transactional CUDA retry."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_slam.cache_window import CacheWindow
from kv_slam.config import KVSlamConfig
from kv_slam.pipeline import KVSlamPipeline
from kv_slam.selector import SupportEvalResult, select_historical_support_views


class CacheWindowTests(unittest.TestCase):
    def setUp(self):
        self.commit = None
        mock = patch("kv_slam.cache_window._commit_headroom_mb", lambda: self.commit)
        mock.start()
        self.addCleanup(mock.stop)
        self.free = 6200
        self.total = 8192
        self.allocated = 1400
        self.reserved = 1400
        for name, call in (
            ("mem_get_info", lambda dev: (self.free << 20, self.total << 20)),
            ("memory_allocated", lambda dev: self.allocated << 20),
            ("memory_reserved", lambda dev: self.reserved << 20),
            ("empty_cache", lambda: None),
        ):
            mock = patch.object(torch.cuda, name, call)
            mock.start()
            self.addCleanup(mock.stop)

    def window(self, requested=0):
        cfg = KVSlamConfig(backbone="vggt-omega", pixel_budget=512, cache_frames=requested)
        return CacheWindow(cfg, torch.device("cuda"), (384, 688))

    def test_automatic_window_tracks_free_vram_and_pool(self):
        w = self.window()
        self.assertEqual((w.cfg.k, w.cfg.n_pool), (15, 30))
        self.free = 6850
        w.refresh()
        self.assertEqual((w.cfg.k, w.cfg.n_pool), (16, 32))
        self.free = 3100
        w.refresh()
        self.assertLessEqual(w.cfg.k, 6)
        self.reserved += 3000
        w.refresh()
        self.assertEqual(w.cfg.k, 12)
        self.total = 6144
        self.free = 4352
        self.reserved = self.allocated
        w.refresh()
        self.assertEqual(w.cfg.k, 6)

    def test_small_model_uses_its_own_commit_budget(self):
        self.commit = 1500
        cfg = KVSlamConfig(backbone="da3-small", pixel_budget=224)
        w = CacheWindow(cfg, torch.device("cuda"), (168, 294))
        self.assertEqual(w.cfg.k, 16)
        self.commit = 1024
        w.refresh()
        self.assertEqual(w.cfg.k, 6)

    def test_low_system_commit_also_limits_growth(self):
        w = self.window(12)
        self.commit = 1800
        w.refresh()
        self.assertEqual(w.cfg.k, 3)
        self.commit = 6400
        w.refresh()
        self.assertEqual(w.cfg.k, 12)

    def test_requested_is_a_ceiling(self):
        w = self.window(8)
        self.assertEqual(w.cfg.k, 8)
        self.free = 3000
        w.refresh()
        self.assertLess(w.cfg.k, 8)
        self.total = 16384
        self.free = 13000
        self.assertEqual(self.window().cfg.k, 16)
        self.assertEqual(self.window(6).cfg.k, 6)
        self.assertEqual(self.window(24).cfg.k, 24)
        self.assertEqual(self.window(100).cfg.k, 24)

    def test_cpu_preserves_legacy_limit_and_caller_config(self):
        cfg = KVSlamConfig(device="cpu", backbone="vggt-omega", cache_frames=16)
        p = KVSlamPipeline(cfg)
        CacheWindow(p.cfg, p.device, (384, 688))
        self.assertEqual((p.cfg.k, p.cfg.n_pool), (6, 12))
        self.assertEqual((cfg.k, cfg.n_pool), (10, 18))

    def test_oom_keeps_rank_order_reserves_query_and_sticks_for_job(self):
        w = self.window(12)
        calls = []

        def build(ids):
            calls.append(ids)
            if len(calls) == 1:
                raise torch.cuda.OutOfMemoryError("mock")
            return len(ids) + 1

        ids = list(range(15))
        selected, views = w.build(ids, build, append_current=True, recent_first=True)
        self.assertEqual(calls, [ids[:11], ids[:5]])
        self.assertEqual((selected, views), (ids[:5], 6))
        w.refresh()
        self.assertEqual(w.cfg.k, 6)
        self.assertEqual(self.window().cfg.k, 15)
        # A chronological rebuild keeps the most recent IDs, including the selected checkpoint.
        chosen, _ = w.build(ids, list, append_current=False, recent_first=False)
        self.assertEqual(chosen, ids[-6:])

    def test_unrelated_errors_are_not_masked(self):
        def fail(ids):
            raise ValueError("misaligned")

        with self.assertRaisesRegex(ValueError, "misaligned"):
            self.window().build([1, 2], fail, append_current=True, recent_first=True)


class ExpandedSupportSelectionTests(unittest.TestCase):
    def select(self, qualified, backbone="vggt-omega", reverse=0.8):
        ids = list(range(16))
        scores = {i: 0.8 if i < qualified else 0.0 for i in ids}
        maps = {i: torch.full((3, 3), p) for i, p in scores.items()}
        masks = {i: score > 0 for i, score in maps.items()}
        ev = SupportEvalResult(1., .8, {i: reverse for i in ids}, scores, maps, masks, True)
        with patch("kv_slam.selector.evaluate_geometric_support", return_value=ev):
            chosen, _, _ = select_historical_support_views(
                ids, ids, {}, {}, {}, np.eye(4), torch.empty(0), torch.empty(0),
                KVSlamConfig(k=16, n_pool=32, backbone=backbone), torch.device("cpu"))
        return chosen

    def test_weak_overlap_does_not_grow_fallback(self):
        self.assertEqual(self.select(0), [14, 15])
        self.assertEqual(self.select(1), [0, 15])
        self.assertEqual(self.select(0, "da3-base"), [12, 13, 14, 15])
        self.assertEqual(self.select(3), [0, 1, 2])

    def test_expanded_window_requires_bidirectional_overlap(self):
        self.assertEqual(len(self.select(12, reverse=0.08)), 2)
        self.assertEqual(len(self.select(12, "da3-small", reverse=0.08)), 4)

    def test_extra_capacity_is_used_when_support_is_available(self):
        self.assertEqual(self.select(12), list(range(7)))
