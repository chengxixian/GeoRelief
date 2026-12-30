# SPDX-License-Identifier: GPL-3.0-or-later
"""Preserve native source frames, timestamps, and full-resolution point clouds."""
import asyncio
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kv_slam.baker import _load_hd_keyframe_images
from kv_slam.config import KVSlamConfig
from kv_slam.frame_plan import VideoFramePlan
from kv_slam.georef import SurveyInputInfo
from kv_slam.multiview import MultiViewFilter
from kv_slam.pipeline import KVSlamPipeline, _iter_input_frames
from kv_slam.postprocess import export_raw_ply, export_ply
from test_multiview import plane


class DenseReplayTests(unittest.TestCase):
    def test_plan_normal_dense_skip_and_vfr(self):
        p = VideoFramePlan.create(3, 3, 30, after_raw=6, dense_seconds=1, total_raw=120)
        self.assertEqual(p.total(120), 60)
        self.assertEqual([p.source_index(i) for i in range(3, 35)], list(range(7, 37)) + [39, 42])
        second = VideoFramePlan.create(5, 3, 30, after_raw=8, skip=5, dense_seconds=1)
        self.assertEqual(second.source_index(5), 24)
        self.assertEqual(second.source_index(35), 54)
        full = VideoFramePlan.create(3, 1, 30, after_raw=2, dense_seconds=1)
        self.assertFalse(full.is_dense(3))
        self.assertEqual(full.total(120), 120)
        vfr = VideoFramePlan.create(1, 3, 30, after_raw=0, dense_seconds=1,
                                    timestamps=np.arange(40) * 40.0, total_raw=40)
        self.assertEqual(vfr.dense_end, 26)
        self.assertEqual(vfr.source_index(26), 27)

    def test_exact_source_images_and_hd_bake_after_rewind(self):
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "frames.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), 30, (96, 64))
            self.assertTrue(writer.isOpened())
            for i in range(61):
                writer.write(np.full((64, 96, 3), 3 * i, np.uint8))
            writer.release()
            # Compare with the decoded sequence, including the MJPEG codec's colour rounding.
            cap = cv2.VideoCapture(path)
            decoded = [cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB) for _ in range(61)]
            cap.release()
            info = SurveyInputInfo(path, "video", "frames", video_path=path)
            cfg = KVSlamConfig(target_fps=10, pixel_budget=112)
            total, _, frames = _iter_input_frames(info, cfg, 3, after_raw=6, dense_seconds=1)
            rows = list(frames)
            indices = list(range(7, 37)) + list(range(39, 61, 3))
            self.assertEqual(total, len(indices) + 3)
            self.assertEqual([f[0] for f in rows], list(range(3, total)))
            np.testing.assert_allclose([f[1] for f in rows], np.array(indices) * 1000 / 30, atol=1)
            for row, source in zip(rows, indices):
                h, w = row[2].shape[:2]
                np.testing.assert_array_equal(row[2], cv2.resize(decoded[source], (w, h), interpolation=cv2.INTER_AREA))
            ks = {i: SimpleNamespace(frame_idx=i + 3, source_frame_idx=indices[i]) for i in (33, 2, 19)}
            imgs = _load_hd_keyframe_images(list(ks), ks, path, None, 0, None, 3)
            for i in ks:
                np.testing.assert_array_equal(imgs[i], decoded[indices[i]])

    def test_premature_decoder_eof_is_not_a_successful_scan(self):
        info = SurveyInputInfo("x", "video", "broken", video_path="x")
        with patch("kv_slam.pipeline._open_video_capture_smart") as opener:
            cap = opener.return_value = (unittest.mock.Mock(), False)
            cap[0].get.side_effect = lambda prop: {cv2.CAP_PROP_FRAME_WIDTH: 128,
                cv2.CAP_PROP_FRAME_HEIGHT: 96, cv2.CAP_PROP_FPS: 30, cv2.CAP_PROP_FRAME_COUNT: 30}[prop]
            cap[0].read.return_value = False, None
            _, _, frames = _iter_input_frames(info, KVSlamConfig())
            with self.assertRaisesRegex(RuntimeError, "解码提前中断"):
                list(frames)
            cap[0].release.assert_called_once()


class FullPointCloudTests(unittest.TestCase):
    def test_all_pixels_across_121_views_and_over_1_2_million(self):
        view = plane(0, 2, .9, size=104)
        views = {i: view for i in range(121)}
        poses = {i: np.eye(4) for i in views}
        p = KVSlamPipeline(KVSlamConfig(device="cpu"))
        with patch.object(MultiViewFilter, "keep", side_effect=lambda kid, world, *_: np.ones(len(world), bool)):
            xyz, rgb = p._fuse_dense_cloud(list(views), views, poses)
        count = 104 * 104 * len(views)
        self.assertEqual((p.raw_point_count, p.valid_point_count, len(xyz), len(rgb)), (count,) * 4)
        np.testing.assert_array_equal(xyz[-104*104:], view.pointmap.numpy().reshape(-1, 3))

    def test_raw_ply_positive_finite_depth_aligned_and_rgb(self):
        v = plane(1, 2, 0.001, size=3)
        v.pointmap[0, :, 2] = torch.tensor([float("nan"), 0.0, -1.0])
        pose = np.diag([2., 2., 2., 1.])
        pose[:3, 3] = [0.25, -1.5, 8.0]
        result = SimpleNamespace(keyframes={1: v}, keyframe_poses_world={1: pose}, raw_point_count=6)
        with tempfile.TemporaryDirectory() as temp:
            path = export_raw_ply(Path(temp) / "raw.ply", result)
            header, body = path.read_bytes().split(b"end_header\n", 1)
            self.assertIn(b"element vertex 6\n", header)
            data = np.frombuffer(body, dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
            np.testing.assert_array_equal(data["rgb"], np.tile([0, 255, 0], (6, 1)))
            np.testing.assert_allclose(data["xyz"], v.pointmap.numpy()[1:].reshape(-1,3)*2 + pose[:3, 3])
            self.assertEqual(path.read_bytes(), export_ply(Path(temp) / "final.ply", data["xyz"], data["rgb"]).read_bytes())

    def test_stream_preserves_all_xyz_and_rgb(self):
        from server import app as server
        n = 1_500_013
        xyz = np.arange(3*n, dtype=np.float32).reshape(-1, 3)
        rgb = np.arange(3*n, dtype=np.uint8).reshape(-1, 3)
        result = SimpleNamespace(points_xyz=xyz, colors_rgb=rgb, frame_poses_world=[],
                                 keyframe_poses_world={}, georef=SimpleNamespace(aligned=False))
        async def get(limit):
            response = server.api_get_pointcloud_bin("dense-test", limit)
            data = b"".join([part async for part in response.body_iterator])
            self.assertEqual(int(response.headers["content-length"]), len(data))
            self.assertEqual(data[:4], b"GRPC")
            length, = struct.unpack_from("<I", data, 4)
            meta = json.loads(data[8:8+length])
            self.assertEqual(meta["total_point_count"], n)
            self.assertEqual(meta["point_count"], limit or n)
            if not limit:
                offset = 8 + (length+3)//4*4
                self.assertEqual(data[offset:offset+12*n], xyz.tobytes())
                self.assertEqual(data[offset+12*n:], rgb.tobytes())
        with patch.dict(server._JOBS, {"dense-test": SimpleNamespace(result=result)}):
            asyncio.run(get(0))
            asyncio.run(get(800))
