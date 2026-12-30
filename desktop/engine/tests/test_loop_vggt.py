# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for training-free LoopVGGT (arXiv:2611.38227) damped-Euler inference."""

from __future__ import annotations

import unittest

import torch

from kv_slam.backbones.loop_vggt import (
    LOOP_VGGT_PRESETS,
    LoopVGGTConfig,
    damped_euler_loop,
    resolve_loop_config,
)


class LoopVGGTUnitTests(unittest.TestCase):
    def test_presets_match_paper_main_table(self):
        v = resolve_loop_config("vggt-1b", enabled=True)
        self.assertTrue(v.active)
        self.assertEqual((v.start, v.end, v.stages, v.token_scope, v.anchor_beta), (5, 8, 4, "all", 0.0))

        om = resolve_loop_config("vggt-omega", enabled=True)
        self.assertTrue(om.active)
        self.assertEqual((om.start, om.end, om.stages, om.token_scope, om.anchor_beta), (8, 9, 4, "patch", 0.125))

        p3 = resolve_loop_config("pi3x", enabled=True)
        self.assertEqual((p3.start, p3.end, p3.stages, p3.token_scope, p3.anchor_beta), (4, 8, 3, "all", 0.0))

        pano = resolve_loop_config("panovggt", enabled=True)
        self.assertEqual((pano.start, pano.end, pano.stages, pano.token_scope, pano.anchor_beta), (4, 8, 3, "all", 0.0))

        da3 = resolve_loop_config("da3-base", enabled=True)
        self.assertEqual((da3.start, da3.end, da3.stages, da3.unit), (2, 2, 3, "block"))

        # Disabled & K=1 override both disable looping cleanly
        self.assertFalse(resolve_loop_config("vggt-1b", enabled=False).active)
        self.assertFalse(resolve_loop_config("vggt-1b", enabled=True, stages_override=1).active)

        # Custom K override preserves model window/scope/anchor
        om5 = resolve_loop_config("vggt-omega", enabled=True, stages_override=5)
        self.assertEqual((om5.start, om5.end, om5.stages, om5.token_scope, om5.anchor_beta), (8, 9, 5, "patch", 0.125))

    def test_damped_euler_exact_equivalence_all_and_patch_anchor(self):
        torch.manual_seed(2026)
        x0 = torch.randn(1, 2, 24, 16)
        w = torch.randn(16, 16) * 0.15 + torch.eye(16) * 0.92
        b = torch.randn(16) * 0.05

        def g(h: torch.Tensor) -> torch.Tensor:
            return torch.tanh(h @ w + b) + 0.5 * h

        anchor = g(x0)

        # 1. K=1 must return exact anchor without extra window evaluations
        calls_k1 = []
        out_k1 = damped_euler_loop(x0, anchor, lambda h, last: (calls_k1.append(last), g(h))[1], stages=1)
        self.assertEqual(calls_k1, [])
        torch.testing.assert_close(out_k1, anchor, rtol=0, atol=0)

        # 2. All-token K=4 damped Euler reference check (VGGT-1B mode)
        ref = x0 + (anchor - x0) / 4.0
        for _ in range(1, 4):
            ref = ref + (g(ref) - ref) / 4.0

        seen_last = []
        def replay_all(h: torch.Tensor, is_last: bool) -> torch.Tensor:
            seen_last.append(is_last)
            return g(h)

        actual = damped_euler_loop(x0, anchor, replay_all, stages=4, token_scope="all", anchor_beta=0.0)
        self.assertEqual(seen_last, [False, False, True])
        torch.testing.assert_close(actual, ref, rtol=1e-6, atol=1e-6)

        # 3. Patch-scoped + anchor_beta=0.125 reference check (VGGT-Omega mode)
        ps = 17
        mask = torch.zeros(1, 1, 24, 1, dtype=torch.bool)
        mask[:, :, ps:] = True

        ref_om = torch.where(mask, x0 + (anchor - x0) / 4.0, anchor)
        for _ in range(1, 4):
            ref_om = torch.where(mask, ref_om + (g(ref_om) - ref_om) / 4.0, anchor)
        ref_om = torch.where(mask, 0.125 * anchor + 0.875 * ref_om, anchor)

        actual_om = damped_euler_loop(
            x0,
            anchor,
            lambda h, _last: g(h),
            stages=4,
            token_scope="patch",
            anchor_beta=0.125,
            patch_token_start=ps,
        )
        torch.testing.assert_close(actual_om, ref_om, rtol=1e-6, atol=1e-6)
        # Camera + register tokens [:17] must remain strictly identical to 1-pass anchor!
        torch.testing.assert_close(actual_om[:, :, :ps], anchor[:, :, :ps], rtol=0, atol=0)
        # Patch tokens [17:] must actually change vs 1-pass anchor!
        self.assertGreater(float((actual_om[:, :, ps:] - anchor[:, :, ps:]).abs().max()), 1e-3)

    def test_kv_capture_only_records_final_converged_replay(self):
        torch.manual_seed(7)
        x0 = torch.randn(1, 2, 10, 8)
        captured: list[torch.Tensor] = []

        def g(h: torch.Tensor) -> torch.Tensor:
            return h * 0.9 + 0.1

        anchor = g(x0)

        def replay(h: torch.Tensor, is_last: bool) -> torch.Tensor:
            out = g(h)
            if is_last:
                captured.append(out.clone())
            return out

        _ = damped_euler_loop(x0, anchor, replay, stages=3)
        self.assertEqual(len(captured), 1)
        # Must differ from 1-pass anchor (it came from stage 2, not pass 0)
        self.assertGreater(float((captured[0] - anchor).abs().max()), 1e-4)

    def test_loop_config_label_formatting(self):
        self.assertEqual(LoopVGGTConfig().label(), "off")
        self.assertIn("[8,9]×K4", LOOP_VGGT_PRESETS["vggt-omega"].label())
        self.assertIn("β=0.125", LOOP_VGGT_PRESETS["vggt-omega"].label())


if __name__ == "__main__":
    unittest.main()
