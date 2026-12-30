# SPDX-License-Identifier: GPL-3.0-or-later
from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import trimesh

from kv_slam.baker import (
    bake_textured_mesh,
    export_baked_glb,
    export_baked_obj,
    serialize_baked_mesh_binary,
)


def _make_synthetic_sphere_scan(n_pts: int = 8000):
    rng = np.random.default_rng(42)
    # Unit sphere points + slight scan noise
    v = rng.normal(size=(n_pts, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    pts = (v * 0.8 + rng.normal(scale=0.005, size=(n_pts, 3))).astype(np.float32)
    # Color gradient by direction
    cols = np.clip((v * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    # 6 cameras orbiting the sphere looking at origin
    keyframes = {}
    poses = {}
    H, W = 160, 240
    K = np.array([[180.0, 0.0, W * 0.5], [0.0, 180.0, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    for idx, az in enumerate(np.linspace(0, 2 * np.pi, 6, endpoint=False)):
        cam_pos = np.array([2.2 * np.cos(az), 2.2 * np.sin(az), 0.2], dtype=np.float64)
        fwd = -cam_pos / np.linalg.norm(cam_pos)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(fwd, world_up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R_c2w = np.column_stack([right, down, fwd])
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R_c2w
        T[:3, 3] = cam_pos
        poses[idx] = T

        # Rich patterned RGB image so Laplacian sharpness passes cleanly
        yy, xx = np.mgrid[0:H, 0:W]
        img = np.stack([
            ((xx * 3 + idx * 35) % 255) / 255.0,
            ((yy * 4 + xx) % 255) / 255.0,
            (((xx ^ yy) * 2) % 255) / 255.0,
        ], axis=0).astype(np.float32)
        keyframes[idx] = SimpleNamespace(
            image_rgb_01=torch.from_numpy(img),
            intrinsic=K,
        )
    return pts, cols, keyframes, poses, (H, W)


def test_bake_textured_mesh_and_grbm_and_exports(tmp_path: Path):
    pts, cols, kfs, poses, img_sz = _make_synthetic_sphere_scan()
    prog_events = []

    baked = bake_textured_mesh(
        points_xyz=pts,
        colors_rgb=cols,
        keyframes=kfs,
        keyframe_poses_world=poses,
        image_size=img_sz,
        georef_aligned=True,
        texture_size=512,
        target_triangles=12_000,
        poisson_depth=6,
        progress_cb=lambda f, m: prog_events.append((f, m)),
    )

    assert baked.vertex_count >= 100
    assert baked.triangle_count >= 100
    assert baked.vertices_world.dtype == np.float32
    assert baked.normals_world.shape == baked.vertices_world.shape
    assert baked.uvs.shape == (baked.vertex_count, 2)
    assert baked.vertex_colors_rgb.shape == (baked.vertex_count, 3)
    assert baked.texture_rgb.shape == (baked.tex_size, baked.tex_size, 3)
    assert len(baked.texture_png_bytes) > 100
    assert len(prog_events) >= 3
    assert prog_events[-1][0] == 1.0

    # Verify binary GRBM header & alignment
    blob = serialize_baked_mesh_binary(baked)
    assert blob[:4] == b"GRBM"
    meta_len = struct.unpack("<I", blob[4:8])[0]
    meta = json.loads(blob[8 : 8 + meta_len].decode("utf-8"))
    assert meta["vertex_count"] == baked.vertex_count
    assert meta["triangle_count"] == baked.triangle_count
    assert meta["png_len"] == len(baked.texture_png_bytes)
    assert meta["z_is_up"] is True

    # Verify GLB export reloads cleanly via trimesh with embedded texture
    glb_path = export_baked_glb(baked, tmp_path / "sphere_baked.glb")
    assert glb_path.exists() and glb_path.stat().st_size > 1000
    reloaded = trimesh.load(str(glb_path))
    if isinstance(reloaded, trimesh.Scene):
        mesh_g = next(iter(reloaded.geometry.values()))
    else:
        mesh_g = reloaded
    assert len(mesh_g.faces) == baked.triangle_count
    assert mesh_g.visual.material.baseColorTexture is not None

    # Verify OBJ + MTL + albedo PNG export
    obj_out = export_baked_obj(baked, tmp_path / "sphere_baked.obj")
    assert Path(obj_out["obj"]).exists()
    assert Path(obj_out["mtl"]).exists()
    assert Path(obj_out["albedo"]).exists()
