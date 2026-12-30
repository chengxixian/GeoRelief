# SPDX-License-Identifier: GPL-3.0-or-later
"""Surface reconstruction, local primitive fitting, UV packing and visibility-tested texturing."""

from __future__ import annotations

import io
import json
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .geometry import sim3_to_sRt
from .geometry_fit import (
    DetectedCylinder,
    DetectedPlane,
    regularize_scene_geometry,
)
from .postprocess import sample_cloud_uniformly


ProgressFn = Optional[Callable[[float, str], None]]


@dataclass
class BakedMeshResult:
    """Self-contained baked textured mesh aligned 1:1 with the KV-SLAM world point cloud."""

    vertices_world: np.ndarray     # (V, 3) float32 — exact same world space as points_xyz!
    normals_world: np.ndarray      # (V, 3) float32 — smooth outward unit normals
    uvs: np.ndarray                # (V, 2) float32 — [0, 1] OpenGL/glTF UV (v=1 top, v=0 bottom)
    vertex_colors_rgb: np.ndarray  # (V, 3) uint8   — crisp vertex colors (also CPU fallback)
    triangles: np.ndarray          # (T, 3) uint32  — clean triangle indices
    texture_rgb: np.ndarray        # (H, W, 3) uint8 — baked sRGB albedo atlas
    texture_png_bytes: bytes       # Lossless PNG bytes of texture_rgb
    z_is_up: bool                  # True when ENU georef-aligned, False when OpenCV visual world
    elapsed_sec: float
    tex_size: int
    used_keyframes: int
    hd_coverage_pct: float
    method: str = "tsdf"     # "neural_sdf" | "tsdf" | "poisson_hi"
    snapped_planes: int = 0
    snapped_cylinders: int = 0
    removed_floating_pts: int = 0
    removed_ghost_pts: int = 0

    @property
    def vertex_count(self) -> int:
        return int(len(self.vertices_world))

    @property
    def triangle_count(self) -> int:
        return int(len(self.triangles))

    def summary_dict(self) -> dict:
        return {
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "tex_size": int(self.tex_size),
            "elapsed_sec": round(float(self.elapsed_sec), 2),
            "used_keyframes": int(self.used_keyframes),
            "hd_coverage_pct": round(float(self.hd_coverage_pct), 1),
            "z_is_up": bool(self.z_is_up),
            "method": self.method,
            "snapped_planes": int(self.snapped_planes),
            "snapped_cylinders": int(self.snapped_cylinders),
            "removed_floating_pts": int(self.removed_floating_pts),
            "removed_ghost_pts": int(self.removed_ghost_pts),
        }


def _encode_png_bytes(rgb_u8: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="PNG", optimize=False, compress_level=3)
    return buf.getvalue()


def _orient_normals_visibility(
    pts: np.ndarray,
    normals: np.ndarray,
    kf_poses: Dict[int, np.ndarray],
    image_size: Tuple[int, int],
    projection: str = "pinhole",
) -> np.ndarray:
    """Orient point normals strictly toward cameras that actually observe each point (Z-buffer visible).

    Prevents the classic indoor-room bug where averaging nearest cameras on opposite sides of a
    central object/wall flips adjacent normals inside-out and turns Poisson into Swiss cheese.
    """
    out = normals.copy()
    if not kf_poses:
        center = np.median(pts, axis=0)
        flip = np.sum(out * (pts - center), axis=1) < 0.0
        out[flip] *= -1.0
        return out

    n = len(pts)
    ray_sum = np.zeros((n, 3), dtype=np.float64)
    kf_ids = sorted(kf_poses.keys())
    if len(kf_ids) > 48:
        sel = np.linspace(0, len(kf_ids) - 1, 48, dtype=int)
        kf_ids = [kf_ids[i] for i in sel]

    is_equirect = projection == "equirectangular"
    if is_equirect:
        from .panorama import world_to_equirect

        ws, hs = 240, 120
    else:
        H, W = max(64, int(image_size[0])), max(64, int(image_size[1]))
        # Coarse 160px-wide depth buffer for fast visibility gating (~2ms per view!)
        scale_s = 160.0 / float(max(W, 1))
        ws = max(48, int(round(W * scale_s)))
        hs = max(36, int(round(H * scale_s)))
        fx = fy = float(max(ws, hs)) * 0.85
        cx, cy = ws * 0.5, hs * 0.5

    cam_centers = []
    for kid in kf_ids:
        _, R_c2w, t_c2w = sim3_to_sRt(np.asarray(kf_poses[kid], dtype=np.float64))
        cam_centers.append(t_c2w)
        R_w2c = R_c2w.T
        t_w2c = -R_w2c @ t_c2w
        pc = pts @ R_w2c.T + t_w2c
        if is_equirect:
            uf, vf, rf = world_to_equirect(pc, hs, ws)
            in_i = rf > 0.08
            idx_v = np.nonzero(in_i)[0]
            if len(idx_v) == 0:
                continue
            ui = np.clip(np.floor(uf[in_i]).astype(np.int32), 0, ws - 1)
            vi = np.clip(np.floor(vf[in_i]).astype(np.int32), 0, hs - 1)
            zv = rf[in_i].astype(np.float32)
        else:
            z = pc[:, 2]
            front = z > 0.08
            idx_f = np.nonzero(front)[0]
            if len(idx_f) == 0:
                continue
            zf = z[idx_f]
            uf = (pc[idx_f, 0] / zf) * fx + cx
            vf = (pc[idx_f, 1] / zf) * fy + cy
            in_i = (uf >= 0) & (uf < ws) & (vf >= 0) & (vf < hs)
            idx_v = idx_f[in_i]
            if len(idx_v) == 0:
                continue
            ui = uf[in_i].astype(np.int32)
            vi = vf[in_i].astype(np.int32)
            zv = zf[in_i].astype(np.float32)

        zbuf = np.full((hs, ws), 1e9, dtype=np.float32)
        np.minimum.at(zbuf, (vi, ui), zv)
        zbuf_min = cv2.erode(zbuf, np.ones((3, 3), np.uint8))

        vis = zv <= (zbuf_min[vi, ui] * 1.06 + 0.04)
        idx_vis = idx_v[vis]
        if len(idx_vis) == 0:
            continue
        rays = t_c2w[None, :] - pts[idx_vis]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True) + 1e-9
        ray_sum[idx_vis] += rays

    # Use camera-visibility ray when observed; fallback to nearest camera only for unobserved points
    ray_norm = np.linalg.norm(ray_sum, axis=1)
    has_vis = ray_norm > 0.25
    if np.any(has_vis):
        flip_vis = np.sum(out[has_vis] * ray_sum[has_vis], axis=1) < 0.0
        idx_h = np.nonzero(has_vis)[0]
        out[idx_h[flip_vis]] *= -1.0

    if not np.all(has_vis) and cam_centers:
        from scipy.spatial import cKDTree

        unobs = np.nonzero(~has_vis)[0]
        ct = cKDTree(np.asarray(cam_centers, dtype=np.float64))
        _, ci = ct.query(pts[unobs], k=1, workers=-1)
        fallback_rays = np.asarray(cam_centers, dtype=np.float64)[ci] - pts[unobs]
        flip_u = np.sum(out[unobs] * fallback_rays, axis=1) < 0.0
        out[unobs[flip_u]] *= -1.0

    # Mild KNN normal sign consensus (k=12) eliminates isolated single-point sign flips
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    _, knn = tree.query(pts, k=min(12, len(pts)), workers=-1)
    if knn.ndim == 2:
        nb_mean = out[knn].mean(axis=1)
        flip_k = np.sum(out * nb_mean, axis=1) < -0.15
        out[flip_k] *= -1.0
    return out


def _apply_primitives_to_mesh(
    mesh,
    planes: List[DetectedPlane],
    cylinders: List[DetectedCylinder],
    diag: float,
    points: np.ndarray,
) -> np.ndarray:
    """Make one bounded adjustment where the fitted patch actually has inliers."""
    from scipy.spatial import cKDTree

    verts = np.asarray(mesh.vertices)
    mesh.compute_vertex_normals()
    normals = np.asarray(mesh.vertex_normals)
    locked = np.zeros(len(verts), dtype=bool)
    radius = float(np.clip(diag * 0.006, 0.025, 0.075))
    limit = float(np.clip(diag * 0.002, 0.004, 0.015))

    def supported(mask, indices):
        ids = np.flatnonzero(mask & ~locked)
        if not len(ids) or not len(indices):
            return ids[:0]
        d, _ = cKDTree(points[indices]).query(verts[ids], distance_upper_bound=radius)
        return ids[np.isfinite(d)]

    for plane in planes:
        dist = verts @ plane.normal + plane.offset
        near = (np.abs(dist) <= limit) & (np.abs(normals @ plane.normal) >= 0.93)
        ids = supported(near, plane.inlier_indices)
        weight = np.clip(2 * (1 - np.abs(dist[ids]) / limit), 0, 1)
        verts[ids] -= (weight * dist[ids])[:, None] * plane.normal
        locked[ids] = True
    for cyl in cylinders:
        rel = verts - cyl.axis_point
        radial = rel - (rel @ cyl.axis_dir)[:, None] * cyl.axis_dir
        length = np.linalg.norm(radial, axis=1)
        radial /= np.maximum(length[:, None], 1e-8)
        error = length - cyl.radius
        near = (np.abs(error) <= limit) & (np.abs(np.einsum("ij,ij->i", normals, radial)) >= 0.93)
        ids = supported(near, cyl.inlier_indices)
        weight = np.clip(2 * (1 - np.abs(error[ids]) / limit), 0, 1)
        verts[ids] -= (weight * error[ids])[:, None] * radial[ids]
        locked[ids] = True
    return locked


def _remove_free_space_faces(mesh, keyframes, poses, projection: str = "pinhole"):
    """Check the decimated mesh against depth from the whole path, including opposite views.

    Only a measurement further down a ray is evidence of empty space. Nearby
    occluders and missing data do not vote against a triangle.
    """
    faces = np.asarray(mesh.triangles)
    if not len(faces):
        return
    centers = np.asarray(mesh.vertices)[faces].mean(axis=1)
    support = np.zeros(len(faces), dtype=np.int32)
    free = np.zeros_like(support)
    ids = sorted(k for k in poses if k in keyframes)
    if len(ids) > 160:
        ids = [ids[i] for i in np.linspace(0, len(ids) - 1, 160, dtype=int)]
    is_equirect = projection == "equirectangular"
    if is_equirect:
        from .panorama import world_to_equirect

    for kid in ids:
        kf = keyframes[kid]
        if getattr(kf, "pointmap", None) is None or getattr(kf, "confidence", None) is None:
            continue
        scale, rot, translation = sim3_to_sRt(poses[kid])
        pm_np = kf.pointmap.detach().cpu().numpy()
        conf_np = kf.confidence.detach().cpu().numpy()
        h, w = pm_np.shape[:2]

        if is_equirect:
            pc = (centers - translation) @ rot
            u, v, r_q = world_to_equirect(pc, h, w)
            ids_in = np.flatnonzero((r_q > 0.05) & (r_q < 18.0))
            if not len(ids_in):
                continue
            cols = np.clip(np.floor(u[ids_in]).astype(int), 0, w - 1)
            rows = np.clip(np.floor(v[ids_in]).astype(int), 0, h - 1)
            d = np.linalg.norm(pm_np[rows, cols], axis=-1) * scale
            conf = conf_np[rows, cols]
            valid = np.isfinite(d) & (d > 0) & np.isfinite(conf)
            residual = (d - r_q[ids_in]) / np.maximum(r_q[ids_in], 1.0)
            support[ids_in] += valid & (np.abs(residual) < 0.05) & (conf > 0.35)
            free[ids_in] += valid & (residual > 0.10) & (conf > 0.55)
        else:
            K = getattr(kf, "intrinsic", None)
            if K is None or not np.isfinite(K).all():
                continue
            x, y, z = ((centers - translation) @ rot).T
            ids_in = np.flatnonzero((z > 0.05) & (z < 18.0))
            u = K[0, 0] * x[ids_in] / z[ids_in] + K[0, 2]
            v = K[1, 1] * y[ids_in] / z[ids_in] + K[1, 2]
            inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if not np.any(inside):
                continue
            ii = ids_in[inside]
            cols, rows = u[inside].astype(int), v[inside].astype(int)
            d = pm_np[..., 2][rows, cols] * scale
            conf = conf_np[rows, cols]
            valid = np.isfinite(d) & (d > 0) & np.isfinite(conf)
            residual = (d - z[ii]) / np.maximum(z[ii], 1.0)
            support[ii] += valid & (np.abs(residual) < 0.05) & (conf > 0.45)
            free[ii] += valid & (residual > 0.08) & (conf > 0.65)

    # Two strong contradictions can overrule sparse evidence. Where five or
    # more views agree, require at least as much contrary evidence. Otherwise
    # dense revisits can tear continuous treads apart at oblique angles.
    remove = (free >= 2) & ((support < 5) | (free >= support))
    if np.any(remove) and not np.all(remove):
        mesh.remove_triangles_by_mask(remove)
        mesh.remove_unreferenced_vertices()


def _prune_mesh_islands(mesh, support, diag):
    """Trim small detached debris, never cut through a continuous surface at sparse samples."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    faces = np.asarray(mesh.triangles)
    if len(faces) < 200:
        return
    verts = np.asarray(mesh.vertices)
    graph = coo_matrix((np.ones(2 * len(faces), dtype=np.uint8),
                        (faces[:, :2].ravel(), faces[:, 1:].ravel())),
                       shape=(len(verts), len(verts)))
    n, labels = connected_components(graph, directed=False)
    del graph
    face_labels = labels[faces[:, 0]]
    counts = np.bincount(face_labels, minlength=n)
    # Evaluate support on unmodified scan points, not the fitted subset.
    radius = float(np.clip(diag * 0.012, 0.025, 0.10))
    dist, _ = support.query(verts, k=1, distance_upper_bound=radius, workers=-1)
    fraction = np.bincount(labels, weights=np.isfinite(dist), minlength=n) / np.maximum(1, np.bincount(labels))
    # Small, well-observed patches survive independently of the size of the main surface.
    area = np.zeros(n)
    for i in range(0, len(faces), 100_000):
        batch = slice(i, i + 100_000)
        a, b, c = verts[faces[batch]].transpose(1, 0, 2)
        area += np.bincount(face_labels[batch], weights=0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1),
                            minlength=n)
    min_area = np.clip(diag * 0.008, 0.02, 0.15) ** 2
    drop = (counts < 24) | (area < min_area) | (fraction < 0.1) | ((fraction < 0.45) & (area < 6 * min_area))
    if np.any((counts > 0) & ~drop):
        mesh.remove_triangles_by_mask(drop[face_labels])
        mesh.remove_unreferenced_vertices()



def _selective_organic_smooth(mesh, locked_mask: np.ndarray, iterations: int = 3) -> None:
    """Apply gentle volume-preserving Taubin polish ONLY on organic non-primitive vertices!

    Keeps snapped architectural walls, floors, desks, 90-degree edges, and cylinders 100% razor-sharp!
    """
    import open3d as o3d

    if iterations <= 0 or len(mesh.vertices) == 0:
        return
    orig_verts = np.asarray(mesh.vertices, dtype=np.float64).copy()
    smoothed = mesh.filter_smooth_taubin(
        number_of_iterations=iterations,
        lambda_filter=0.40,
        mu=-0.42,
    )
    sm_verts = np.asarray(smoothed.vertices, dtype=np.float64)
    if len(sm_verts) == len(orig_verts) and len(locked_mask) == len(orig_verts):
        # Preserve exact snapped positions on locked geometric primitives!
        sm_verts[locked_mask] = orig_verts[locked_mask]
        mesh.vertices = o3d.utility.Vector3dVector(sm_verts)
        mesh.compute_vertex_normals()


def _consensus_depth(kid, neighbors, views, voxel):
    """Vote along the actual TSDF rays. Occlusion is not evidence of empty space."""
    z, K, R, t, quality = views[kid]
    if not neighbors:
        return z
    v, u = np.indices(z.shape, dtype=np.float32)
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    agree = np.zeros_like(z, dtype=np.int16)
    conflict = np.zeros_like(agree)
    correction = np.zeros_like(z)
    for other in neighbors:
        depth, Kj, Rj, tj, _ = views[other]
        # Relative transform in metric units, subtract large ENU origins before casting.
        A = (Rj.T @ R).astype(np.float32)
        b = (Rj.T @ (t - tj)).astype(np.float32)
        X, Y, Z = (a[0] * x + a[1] * y + a[2] * z + d for a, d in zip(A, b))
        inv = 1.0 / np.maximum(Z, 1e-4)
        obs = cv2.remap(depth, Kj[0, 0] * X * inv + Kj[0, 2], Kj[1, 1] * Y * inv + Kj[1, 2],
                        cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        good = (obs > 0) & (Z > 0) & (z > 0)
        delta = obs - Z
        tol = np.maximum(voxel * 1.75, Z * 0.028)
        same = good & (np.abs(delta) <= tol)
        agree += same
        # A much closer surface in the other view may simply occlude this one.
        conflict += good & ~same & (delta > -0.12 * Z)
        along = Z - b[2]
        usable = same & (along > 0.4 * Z)
        correction += np.where(usable, delta * z / np.maximum(along, 1e-4), 0.0)
    # A single unsupported layer facing multiple contradictions cannot enter the volume.
    reject = ((agree == 0) & (conflict >= 2)) | ((agree <= 1) & (conflict >= 4) & (quality < 0.75))
    reject |= (agree == 0) & (quality < 0.55) & (conflict > 0)
    shift = np.clip(correction / (agree + 1.0 + quality), -voxel, voxel)
    return np.where(reject, 0.0, z + shift).astype(np.float32)


def _reconstruct_mesh_tsdf(
    keyframes: Dict[int, Any],
    keyframe_poses_world: Dict[int, np.ndarray],
    image_size: Tuple[int, int],
    diag: float,
    tau_conf: float = 0.10,
    progress_cb: ProgressFn = None,
):
    """Fuse depth in world units with bounded memory, keeping coverage across the whole sequence."""
    import open3d as o3d
    import open3d.core as o3c
    from .multiview import MultiViewFilter
    from .pipeline import KVSlamPipeline

    ids = [k for k in sorted(keyframe_poses_world) if k in keyframes
           and all(getattr(keyframes[k], field, None) is not None
                   for field in ("pointmap", "intrinsic", "confidence", "obs_count"))]
    if len(ids) > 160:
        ids = [ids[i] for i in np.linspace(0, len(ids) - 1, 160, dtype=int)]
    views = {}
    footprints = []
    for kid in ids:
        kf = keyframes[kid]
        with kf.lock:
            pm = kf.pointmap.detach().cpu().numpy()
            cf = kf.confidence.detach().cpu().numpy()
            obs = kf.obs_count.detach().cpu().numpy()
            K = np.array(kf.intrinsic, dtype=np.float32, copy=True)
            K[:2, 2] -= 0.5  # Open3D depth and cv2.remap use integer pixel centers
        s, R, t = sim3_to_sRt(np.asarray(keyframe_poses_world[kid], dtype=np.float64))
        if (not np.isfinite(s) or s <= 1e-4 or not np.isfinite(K).all() or
                min(K[0, 0], K[1, 1]) <= 0 or pm.ndim != 3):
            continue
        good = KVSlamPipeline._clean_pointmap_mask(pm, cf, tau_conf) & (obs > 0)
        if good.sum() < 64:
            continue
        depth = pm[..., 2] * float(s)
        med = float(np.median(depth[good]))
        footprints.append(med / max(K[0, 0], K[1, 1]))
        good &= depth < min(max(3.5 * med, 3.0), np.clip(diag * 0.85, 4.0, 18.0))
        quality = np.clip(cf, 0, 1) + 0.02 * np.clip(obs, 1, 6).astype(np.float32)
        views[kid] = (np.where(good, depth, 0).astype(np.float32), K, R, t, quality)
    if len(views) < 2:
        return None

    visibility = MultiViewFilter(list(views), keyframes, keyframe_poses_world, tau_conf)
    # Choose detail from the near-field pixel footprint instead of the furthest outlier.
    voxel = float(np.clip(3.0 * np.median(footprints), 0.006, 0.026))
    frames = []
    for i, kid in enumerate(views):
        _, K, R, t, _ = views[kid]
        depth = _consensus_depth(kid, visibility._neighbors(kid)[:8], views, voxel)
        # Open3D samples every fourth pixel when allocating blocks. A rejected
        # outlier frame can have only a narrow border left after voting.
        if np.count_nonzero(depth) >= 64 and np.any(depth[::4, ::4] > 0):
            extr = np.eye(4)
            extr[:3, :3] = R.T
            extr[:3, 3] = -R.T @ t
            frames.append((o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(depth))),
                           o3c.Tensor(K.astype(np.float64)), o3c.Tensor(extr)))
        if progress_cb and (i + 1) % 12 == 0:
            progress_cb(0.22 + 0.15 * (i + 1) / len(views),
                        f"正在自动烘焙 (2/4)：多视角深度一致性检测 ({i + 1}/{len(views)})")
    if len(frames) < 2:
        return None
    del views, visibility
    # Use only distance/weight. Color is sampled from the original images after unwrapping.
    for attempt in range(4):
        grid = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight"), attr_dtypes=(o3c.float32, o3c.float32),
            attr_channels=((1,), (1,)), voxel_size=voxel, block_resolution=8, block_count=60_000,
            device=o3c.Device("CPU:0"),
        )
        if progress_cb:
            progress_cb(0.38, f"正在自动烘焙 (2/4)：融合 {len(frames)} 帧深度，体素边长 {voxel:.4f}")
        for depth, intr, extr in frames:
            params = dict(depth_scale=1.0, depth_max=18.0, trunc_voxel_multiplier=4.0)
            blocks = grid.compute_unique_block_coordinates(depth, intr, extr, **params)
            table = grid.hashmap()
            if table.size() + len(blocks) > 160_000:
                _, exists = table.find(blocks)
                if table.size() + len(blocks) - int(exists.numpy().sum()) > 160_000:
                    del table
                    break
            grid.integrate(blocks, depth, intr, extr, **params)
        else:
            # The ray vote above already removes contradicted singletons. Keep
            # surfaces with one clear observation at the edge of the camera path.
            mesh = grid.extract_triangle_mesh(weight_threshold=0.85).to_legacy()
            if len(mesh.vertices) >= 64 and len(mesh.triangles) >= 32:
                mesh.compute_vertex_normals()
                return mesh
            return None
        del grid
        voxel *= 1.4  # restart with every frame, never publish an incomplete prefix
    return None


def _reconstruct_mesh_tsdf_equirect(
    keyframes: Dict[int, Any],
    keyframe_poses_world: Dict[int, np.ndarray],
    image_size: Tuple[int, int],
    diag: float,
    tau_conf: float = 0.15,
    progress_cb: ProgressFn = None,
    *,
    local_depth: Optional[float] = None,
):
    """True 360-degree volumetric TSDF via 6-face 90-deg pinhole cube-map projection into VoxelBlockGrid."""
    import open3d as o3d
    import open3d.core as o3c
    from .panorama import world_to_equirect

    kf_ids = [
        k for k in sorted(keyframe_poses_world.keys())
        if k in keyframes and getattr(keyframes[k], "pointmap", None) is not None
    ]
    if not kf_ids:
        return None
    h_eq, w_eq = int(image_size[0]), int(image_size[1])
    face_sz = int(np.clip(h_eq // 2, 160, 288))
    f_cube = face_sz * 0.5
    K_cube = np.array([[f_cube, 0.0, f_cube], [0.0, f_cube, f_cube], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 6 orthonormal face->pano rotations (columns = [right, down, forward], all det == +1)
    cube_rots = [
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),   # +Z front
        np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64), # -Z back
        np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64),  # +X right
        np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64),  # -X left
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64),  # -Y up (ceiling)
        np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64),  # +Y down (floor)
    ]

    # Precompute equirectangular remap coordinates & radial->Z cosine factor for all 6 faces
    yy, xx = np.indices((face_sz, face_sz), dtype=np.float32)
    vx = (xx + 0.5 - f_cube) / f_cube
    vy = (yy + 0.5 - f_cube) / f_cube
    vz = np.ones_like(vx)
    inv_len = 1.0 / np.sqrt(vx * vx + vy * vy + 1.0)
    rays_face = np.stack([vx * inv_len, vy * inv_len, vz * inv_len], axis=-1).reshape(-1, 3)

    face_maps = []
    for R_f2p in cube_rots:
        rays_p = rays_face @ R_f2p.T
        u_f, v_f, _ = world_to_equirect(rays_p, h_eq, w_eq)
        face_maps.append((
            R_f2p,
            (u_f.reshape(face_sz, face_sz) - 0.5).astype(np.float32),
            (v_f.reshape(face_sz, face_sz) - 0.5).astype(np.float32),
        ))

    dev = o3c.Device("CPU:0")
    intr_t = o3c.Tensor(K_cube, device=dev)
    # Scale depth cap proportionally to scene diagonal (uncalibrated visual scenes can have diag >> 18)
    max_world_d = 2.35 * local_depth if local_depth else float(max(diag * 1.15, 4.0))

    cube_frames = []
    for idx_i, kid in enumerate(kf_ids):
        kf = keyframes[kid]
        with kf.lock:
            pm = kf.pointmap.detach().cpu().numpy().astype(np.float32)
            cf = kf.confidence.detach().cpu().numpy().astype(np.float32)
        if pm.ndim != 3 or pm.shape[:2] != (h_eq, w_eq):
            continue
        s_pose, R_c2w, t_c2w = sim3_to_sRt(np.asarray(keyframe_poses_world[kid], dtype=np.float64))
        if not np.isfinite(s_pose) or s_pose <= 1e-4:
            continue

        r_eq = np.linalg.norm(pm, axis=-1)
        valid = np.isfinite(r_eq) & (r_eq > 0.05) & (cf >= tau_conf)
        if local_depth:
            from .pano_baker import sky_mask
            valid &= ~sky_mask(kf, valid.shape)
        if not np.any(valid):
            continue
        r_metric = np.where(valid, r_eq * float(s_pose), 0.0).astype(np.float32)
        r_metric[r_metric > max_world_d] = 0.0
        # Pad 1 column horizontally so 360-deg seam wraps cleanly while top/bottom poles replicate safely
        r_pad = np.concatenate([r_metric[:, -1:], r_metric, r_metric[:, :1]], axis=1)

        for R_f2p, map_x, map_y in face_maps:
            mx_wrap = np.mod(map_x, float(w_eq)) + 1.0
            r_face = cv2.remap(r_pad, mx_wrap, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
            z_face = np.where(r_face > 0.05, r_face * inv_len, 0.0).astype(np.float32)
            if int(np.count_nonzero(z_face > 0.05)) < 64:
                continue
            T_f2w = np.eye(4, dtype=np.float64)
            T_f2w[:3, :3] = R_c2w @ R_f2p
            T_f2w[:3, 3] = t_c2w
            extr_t = o3c.Tensor(np.linalg.inv(T_f2w), device=dev)
            depth_t = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(z_face), device=dev))
            cube_frames.append((depth_t, intr_t, extr_t))

        if progress_cb is not None and (idx_i + 1) % 6 == 0:
            progress_cb(
                0.22 + 0.14 * ((idx_i + 1) / len(kf_ids)),
                f"正在自动烘焙 (2/4)：准备 360° 全景六面体 TSDF ({idx_i + 1}/{len(kf_ids)} 帧)...",
            )

    if not cube_frames:
        return None

    # Scale voxel size proportionally to scene diagonal (do NOT hard-cap at 0.032 when visual diag > 10,
    # otherwise truncation band shrinks below inter-view depth noise and splits walls into double layers!)
    voxel = local_depth / 32.0 if local_depth else float(max(diag / 260.0, 0.009))
    min_weight = 1.4 if len(kf_ids) >= 3 else 0.85
    for _ in range(4):
        grid = o3d.t.geometry.VoxelBlockGrid(
            ("tsdf", "weight"), (o3c.float32, o3c.float32), ((1,), (1,)),
            voxel_size=voxel, block_resolution=8, block_count=12_000 if local_depth else 60_000, device=dev,
        )
        for depth, intr, extr in cube_frames:
            params = dict(depth_scale=1.0, depth_max=max_world_d, trunc_voxel_multiplier=5.0)
            blocks = grid.compute_unique_block_coordinates(depth, intr, extr, **params)
            table = grid.hashmap()
            if table.size() + len(blocks) > 160_000:
                _, exists = table.find(blocks)
                if table.size() + len(blocks) - int(exists.numpy().sum()) > 160_000:
                    del table
                    break
            grid.integrate(blocks, depth, intr, extr, **params)
        else:
            mesh = grid.extract_triangle_mesh(weight_threshold=min_weight).to_legacy()
            if len(mesh.vertices) < 64 or len(mesh.triangles) < 32:
                mesh = grid.extract_triangle_mesh(weight_threshold=0.85).to_legacy()
            if len(mesh.vertices) >= 64 and len(mesh.triangles) >= 32:
                mesh.compute_vertex_normals()
                return mesh
            return None
        del grid
        voxel *= 1.4
    return None



def _dilate_uv_gutters(tex_rgb: np.ndarray, occupied_mask: np.ndarray, iters: int = 8) -> np.ndarray:
    """Push-pull bleed occupied UV island edge colors into empty gutter pixels (eliminates mipmap seams)."""
    cur_img = tex_rgb.copy()
    cur_m = occupied_mask.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        dil_m = cv2.dilate(cur_m, kernel)
        new_px = (dil_m == 1) & (cur_m == 0)
        if not np.any(new_px):
            break
        sum_rgb = cv2.boxFilter(cur_img.astype(np.float32), -1, (3, 3), normalize=False)
        cnt_m = cv2.boxFilter(cur_m.astype(np.float32), -1, (3, 3), normalize=False)
        avg = np.clip(sum_rgb / np.maximum(cnt_m[:, :, None], 1.0), 0.0, 255.0).astype(np.uint8)
        cur_img[new_px] = avg[new_px]
        cur_m = dil_m
    return cur_img


def _unsharp_texture(rgb_u8: np.ndarray, strength: float = 0.25) -> np.ndarray:
    """Subtle photographic micro-contrast sharpening so baked textures stay crisp."""
    if strength <= 0.0:
        return rgb_u8
    blur = cv2.GaussianBlur(rgb_u8, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(rgb_u8, 1.0 + strength, blur, -strength, 0.0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def _load_hd_keyframe_images(
    bake_kfs: List[int],
    keyframes: Dict[int, Any],
    source_video_path: Optional[str],
    source_image_paths: Optional[List[str]],
    video_rotation_deg: int,
    video_frame_times_ms: Optional[List[float]],
    video_stride: int,
    video_auto_orientation: bool = True,
    output_size: Optional[Tuple[int, int]] = None,
) -> Dict[int, np.ndarray]:
    """Decode the same frames as SLAM. Cache RGB8 and convert only sampled texels to float."""
    hd_imgs: Dict[int, np.ndarray] = {}

    def _rot_rgb(img: np.ndarray, deg: int) -> np.ndarray:
        r = deg % 360
        if r == 90:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        if r == 180:
            return cv2.rotate(img, cv2.ROTATE_180)
        if r == 270:
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return img

    if source_image_paths:
        for kid in bake_kfs:
            kf = keyframes.get(kid)
            fidx = int(getattr(kf, "frame_idx", -1)) if kf is not None else -1
            if 0 <= fidx < len(source_image_paths):
                bgr = cv2.imread(source_image_paths[fidx])
                if bgr is not None:
                    rgb = cv2.cvtColor(_rot_rgb(bgr, video_rotation_deg), cv2.COLOR_BGR2RGB)
                    hd_imgs[kid] = cv2.resize(rgb, output_size, interpolation=cv2.INTER_AREA) if output_size else rgb
        if hd_imgs:
            return hd_imgs

    if source_video_path and Path(source_video_path).is_file():
        cap = cv2.VideoCapture(source_video_path)
        if cap.isOpened():
            try:
                # A zero IMU override also supersedes stale portrait metadata on Android.
                if not video_auto_orientation and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
                    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0.0)
                vf_arr = np.asarray(video_frame_times_ms, dtype=np.float64) if video_frame_times_ms is not None else None
                stride = max(1, int(video_stride))
                by_source: Dict[int, List[int]] = {}
                for kid in bake_kfs:
                    kf = keyframes.get(kid)
                    if kf is None:
                        continue
                    t_ms = float(getattr(kf, "timestamp_ms", -1.0))
                    fidx = int(getattr(kf, "frame_idx", -1))
                    # Logical indices stop being a fixed multiple of stride after dense replay.
                    source_idx = getattr(kf, "source_frame_idx", None)
                    if source_idx is not None:
                        raw_idx = int(source_idx)
                    elif fidx >= 0:
                        raw_idx = fidx * stride
                    elif vf_arr is not None and vf_arr.size and t_ms >= 0.0:
                        raw_idx = int(np.argmin(np.abs(vf_arr - t_ms)))
                    else:
                        continue
                    if raw_idx >= 0:
                        by_source.setdefault(raw_idx, []).append(kid)
                # Use one ordered decode pass. Timestamp-based seeking via POS_FRAMES
                # can be off by one or more frames on variable-frame-rate captures.
                next_raw = 0
                for raw_idx, kids in sorted(by_source.items()):
                    while next_raw < raw_idx:
                        if not cap.grab():
                            return hd_imgs
                        next_raw += 1
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    next_raw += 1
                    if video_rotation_deg != 0:
                        bgr = _rot_rgb(bgr, video_rotation_deg)
                    # Cap ultra-high 4K/8K frames to 1920px wide for fast texture sampling without wasting RAM
                    hh, ww = bgr.shape[:2]
                    if output_size:
                        bgr = cv2.resize(bgr, output_size, interpolation=cv2.INTER_AREA)
                    elif max(hh, ww) > 1920:
                        sc = 1920.0 / float(max(hh, ww))
                        bgr = cv2.resize(bgr, (int(round(ww * sc)), int(round(hh * sc))), interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    for kid in kids:
                        hd_imgs[kid] = rgb
            finally:
                cap.release()
    return hd_imgs


_TEXEL_CHUNK = 196_608


class _TextureCandidates:
    """Keep the two best observations in 15 bytes per texel, independent of view count."""

    def __init__(self, count: int):
        self.score = np.zeros((2, count), dtype=np.float32)
        self.rgb = np.zeros((2, count, 3), dtype=np.uint8)
        self.primary_hd = np.zeros(count, dtype=bool)

    def add(self, ids: np.ndarray, rgb: np.ndarray, score: np.ndarray, hd: bool) -> None:
        # ids are distinct within a view. If the new view wins, demote the old winner.
        best, second = self.score
        win = score > best[ids]
        runner = (~win) & (score > second[ids])
        i, j = ids[win], ids[runner]
        second[i] = best[i]
        self.rgb[1, i] = self.rgb[0, i]
        best[i] = score[win]
        self.rgb[0, i] = rgb[win]
        self.primary_hd[i] = hd
        second[j] = score[runner]
        self.rgb[1, j] = rgb[runner]

    def blend_into(self, base: np.ndarray) -> float:
        """Blend near-tied compatible colors smoothly. Preserve edges when views disagree."""
        for start in range(0, len(base), _TEXEL_CHUNK):
            sl = slice(start, start + _TEXEL_CHUNK)
            first, second = self.rgb[:, sl].astype(np.float32) / 255.0
            q1, q2 = self.score[:, sl]
            delta = second - first
            gap2 = np.einsum("ij,ij->i", delta, delta)
            ratio = q2 / np.maximum(q1, 1e-8)
            mix = ratio**2 * np.exp(-gap2 / 0.045)
            color = first + delta * (mix / (1.0 + mix))[:, None]
            # Fade to the point cloud when the only samples graze the surface or image border.
            alpha = np.minimum(q1 / 0.035, 1.0)
            base[sl] += (color - base[sl]) * alpha[:, None]
        return 100.0 * np.count_nonzero(self.primary_hd & (self.score[0] > 0.005)) / max(1, len(base))


def _depth_visible(
    z: np.ndarray, center: np.ndarray, nearest: np.ndarray, facing: np.ndarray, focal: float
) -> np.ndarray:
    """Open3D pinhole rays have camera Z=1. Gate by pixel footprint, even in large scenes."""
    # Allow a 3x3 neighborhood on a sloped surface, bounded to avoid seeing through thin objects.
    slope = np.sqrt(np.maximum(0.0, 1.0 - facing**2)) / np.maximum(facing, 0.1)
    tol = z * (0.002 + np.minimum(0.015, 2.2 * slope / max(focal, 1.0)))
    return np.isfinite(center) & (np.abs(z - center) <= tol) & (z <= nearest + tol)


def _sample_rgb8(image: np.ndarray, u: np.ndarray, v: np.ndarray, *, wrap_x: bool = False) -> np.ndarray:
    """Bilinear lookup. SLAM unprojects centers at (x+.5, y+.5), OpenCV at (x, y)."""
    x = u.astype(np.float32, copy=False) - 0.5
    y = v.astype(np.float32, copy=False) - 0.5
    # Remap accepts only dimensions below 32767, so tile the flat coordinate arrays.
    width = 512
    pad = (-len(x)) % width
    map_x = np.pad(x, (0, pad)).reshape(-1, width)
    map_y = np.pad(y, (0, pad)).reshape(-1, width)
    if wrap_x:
        # Pad 1 wrapped column on left & right so 360-degree seam bilinear blends seamlessly!
        img_pad = np.concatenate([image[:, -1:, :], image, image[:, :1, :]], axis=1)
        map_x = np.mod(map_x, float(image.shape[1])) + 1.0
        return cv2.remap(
            img_pad, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ).reshape(-1, 3)[: len(x)]
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR).reshape(-1, 3)[: len(x)]


def _accumulate_texture_view_equirect(
    candidates: _TextureCandidates, points: np.ndarray, normals: np.ndarray,
    base: np.ndarray, image: np.ndarray, hd: bool, sharpness: float, scene_scale: float,
    world_to_camera: np.ndarray, camera_pos: np.ndarray, depth: np.ndarray,
) -> bool:
    """Project mesh texels onto a 360-degree equirectangular panorama with spherical Z-buffer gating."""
    import math
    from .panorama import world_to_equirect

    kh, kw = image.shape[:2]
    hz, wz = depth.shape
    sx, sy = wz / float(kw), hz / float(kh)
    # Wrap horizontal seam before 3x3 minimum erosion so seam pixels get accurate neighbor Z checks
    d_pad = np.concatenate([depth[:, -1:], depth, depth[:, :1]], axis=1)
    nearest = cv2.erode(d_pad, np.ones((3, 3), np.uint8))[:, 1:-1]
    rot = world_to_camera[:3, :3].astype(np.float32)
    offset = world_to_camera[:3, 3].astype(np.float32)
    eye = camera_pos.astype(np.float32)
    focus = float(np.sqrt(np.clip(sharpness / 120.0, 0.05, 4.0)))
    eq_focal = float(hz) / math.pi
    density = float(kh) * scene_scale / 1500.0
    contributed = False

    for start in range(0, len(points), _TEXEL_CHUNK):
        block = points[start:start + _TEXEL_CHUNK]
        camera = block @ rot.T + offset
        u, v, r = world_to_equirect(camera, kh, kw)
        idx = np.flatnonzero((r > 0.05) & (v >= 2.0) & (v < kh - 2.0))
        if idx.size == 0:
            continue

        direction = eye - block[idx]
        distance = np.sqrt(np.einsum("ij,ij->i", direction, direction))
        facing = np.einsum("ij,ij->i", normals[start + idx], direction) / np.maximum(distance, 1e-7)
        uz = np.clip(np.floor(u[idx] * sx).astype(np.int32), 0, wz - 1)
        vz = np.clip(np.floor(v[idx] * sy).astype(np.int32), 0, hz - 1)
        visible = (facing > 0.12) & _depth_visible(
            r[idx], depth[vz, uz], nearest[vz, uz], facing, eq_focal
        )
        idx = idx[visible]
        if idx.size == 0:
            continue

        ids = start + idx
        rgb = _sample_rgb8(image, u[idx], v[idx], wrap_x=True)
        difference = rgb.astype(np.float32) / 255.0 - base[ids]
        support = 0.35 + 0.65 / (1.0 + 8.0 * np.einsum("ij,ij->i", difference, difference))
        theta = -(v[idx] / float(kh) - 0.5) * math.pi
        lat_w = np.clip(np.cos(theta), 0.12, 1.0) ** 0.5
        resolution = density / (density + r[idx])
        score = (facing[visible] ** 3) * focus * lat_w * resolution * support
        candidates.add(ids, rgb, score, hd)
        contributed = True
    return contributed


def _accumulate_texture_view(
    candidates: _TextureCandidates, points: np.ndarray, normals: np.ndarray,
    base: np.ndarray, image: np.ndarray, hd: bool, sharpness: float, scene_scale: float,
    intrinsics: Tuple[float, float, float, float], world_to_camera: np.ndarray,
    camera_pos: np.ndarray, depth: np.ndarray,
) -> bool:
    """Project in bounded batches and retain views with the best local sampling quality."""
    fx, fy, cx, cy = intrinsics
    kh, kw = image.shape[:2]
    hz, wz = depth.shape
    sx, sy = wz / kw, hz / kh
    nearest = cv2.erode(depth, np.ones((3, 3), np.uint8))
    rot = world_to_camera[:3, :3].astype(np.float32)
    offset = world_to_camera[:3, 3].astype(np.float32)
    eye = camera_pos.astype(np.float32)
    focus = float(np.sqrt(np.clip(sharpness / 120.0, 0.05, 4.0)))
    # Relative projected density favors close, high-resolution views at any world scale.
    density = float(np.sqrt(fx * fy)) * scene_scale / 1500.0
    contributed = False
    for start in range(0, len(points), _TEXEL_CHUNK):
        block = points[start:start + _TEXEL_CHUNK]
        camera = block @ rot.T + offset
        z = camera[:, 2]
        inv_z = 1.0 / np.maximum(z, 1e-7)
        u = camera[:, 0] * inv_z * fx + cx
        v = camera[:, 1] * inv_z * fy + cy
        border = np.minimum(np.minimum(u, kw - u), np.minimum(v, kh - v))
        idx = np.flatnonzero((z > 1e-6) & (border >= 2.0))
        if idx.size == 0:
            continue

        direction = eye - block[idx]
        distance = np.sqrt(np.einsum("ij,ij->i", direction, direction))
        facing = np.einsum("ij,ij->i", normals[start + idx], direction) / np.maximum(distance, 1e-7)
        uz = (u[idx] * sx).astype(np.int32)
        vz = (v[idx] * sy).astype(np.int32)
        visible = (facing > 0.12) & _depth_visible(
            z[idx], depth[vz, uz], nearest[vz, uz], facing, min(fx * sx, fy * sy)
        )
        idx = idx[visible]
        if idx.size == 0:
            continue

        ids = start + idx
        rgb = _sample_rgb8(image, u[idx], v[idx])
        difference = rgb.astype(np.float32) / 255.0 - base[ids]
        # The cloud is low resolution. Use it as a soft prior so it cannot erase fine texture.
        support = 0.35 + 0.65 / (1.0 + 8.0 * np.einsum("ij,ij->i", difference, difference))
        edge = np.minimum((border[idx] - 1.0) / (0.12 * min(kh, kw)), 1.0)
        edge = edge * edge * (3.0 - 2.0 * edge)
        resolution = density / (density + z[idx])
        score = (facing[visible] ** 3) * focus * edge * resolution * support
        candidates.add(ids, rgb, score, hd)
        contributed = True
    return contributed


def _atlas_input(mesh):
    """Split pinched vertex fans and conflicting edge directions only for UV packing.

    UVAtlas assumes an orientable two-manifold. Join triangle corners across
    opposite half-edges, leaving every other boundary as a UV seam. Retain face
    ordering so the unwrapped corners map directly back onto the original mesh.
    """
    import open3d as o3d
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    idx = faces.ravel()
    nxt = np.roll(np.arange(len(idx)).reshape(-1, 3), -1, axis=1).ravel()
    lo = np.minimum(idx, idx[nxt]).astype(np.int64)
    hi = np.maximum(idx, idx[nxt])
    key = lo * len(verts) + hi
    order = np.argsort(key)
    sorted_keys = key[order]
    first = np.flatnonzero(np.diff(sorted_keys, prepend=-1))
    pairs = first[np.diff(first, append=len(order)) == 2]
    a, b = order[pairs], order[pairs + 1]
    valid = idx[a] != idx[b]
    a, b = a[valid], b[valid]
    rows, cols = np.r_[a, b], np.r_[nxt[b], nxt[a]]
    links = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(len(idx), len(idx)))
    count, component = connected_components(links, directed=False)
    remap = np.empty(count, np.int32)
    remap[component] = idx
    uv_mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(verts[remap]),
        o3d.utility.Vector3iVector(component.reshape(-1, 3)),
    )
    return o3d.t.geometry.TriangleMesh.from_legacy(uv_mesh)


def bake_textured_mesh(
    points_xyz: np.ndarray,
    colors_rgb: np.ndarray,
    keyframes: Dict[int, Any],
    keyframe_poses_world: Dict[int, np.ndarray],
    image_size: Tuple[int, int],
    georef_aligned: bool = False,
    texture_size: int = 2048,
    target_triangles: int = 260_000,
    poisson_depth: int = 10,
    method: str = "tsdf",
    projection: str = "pinhole",
    source_video_path: Optional[str] = None,
    source_image_paths: Optional[List[str]] = None,
    video_rotation_deg: int = 0,
    video_frame_times_ms: Optional[List[float]] = None,
    video_stride: int = 1,
    progress_cb: ProgressFn = None,
    video_auto_orientation: bool = True,
) -> BakedMeshResult:
    """Bake a textured mesh with depth fusion or a point-only reconstruction fallback."""
    import open3d as o3d
    from scipy.spatial import cKDTree

    t0 = time.perf_counter()

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(float(np.clip(frac, 0.0, 1.0)), msg)
            except Exception:
                pass

    if len(points_xyz) < 64:
        raise ValueError("稠密点云点数过少（< 64 点），无法执行自动烘焙。")

    tex_size = int(texture_size)
    if tex_size not in (512, 1024, 2048, 4096):
        tex_size = 2048
    target_triangles = int(np.clip(target_triangles, 12_000, 450_000))
    is_equirect = projection == "equirectangular"
    req_method = (method or "tsdf").strip().lower()

    def _route_bake():
        from .pano_baker import bake_route
        return bake_route(
            keyframes, keyframe_poses_world, image_size, target_triangles, tex_size,
            georef_aligned, _report, source_video_path=source_video_path,
            source_image_paths=source_image_paths, video_rotation_deg=video_rotation_deg,
            video_frame_times_ms=video_frame_times_ms, video_stride=video_stride,
            video_auto_orientation=video_auto_orientation,
        )

    # A global voxel size and a fixed frame budget collapse a long street to a few islands.
    # Bypass global normal fitting and UV unwrapping for these scans.
    long_pano = is_equirect and len(keyframe_poses_world) > 48 and any(
        k in keyframes and getattr(keyframes[k], "pointmap", None) is not None for k in keyframe_poses_world
    )
    if long_pano and req_method != "neural_sdf":
        return _route_bake()

    # ------------------------------------------------------------------
    # Stage 1: Floating Debris Pruning, Visibility Outward Normals & Geometric Primitive Fitting
    # ------------------------------------------------------------------
    _report(0.06, "正在自动烘焙 (1/4)：剔除悬浮噪点、去双层重影与拟合几何体...")
    pts_sub, cols_sub = sample_cloud_uniformly(points_xyz, colors_rgb, 420_000)
    pts = np.asarray(pts_sub, dtype=np.float64)
    cols = np.asarray(cols_sub, dtype=np.float64)
    if cols.max() > 1.0:
        cols = cols / 255.0
    finite = np.isfinite(pts).all(axis=1) & np.isfinite(cols).all(axis=1)
    pts = pts[finite]
    cols = np.clip(cols[finite], 0.0, 1.0)
    if len(pts) < 64:
        raise ValueError("有效点云点数不足，无法完成自动烘焙。")

    # Fast SOR before connected-component pruning
    pcd_init = o3d.geometry.PointCloud()
    pcd_init.points = o3d.utility.Vector3dVector(pts)
    pcd_init.colors = o3d.utility.Vector3dVector(cols)
    if len(pts) > 250:
        pcd_init, _ = pcd_init.remove_statistical_outlier(nb_neighbors=18, std_ratio=1.9)
        if len(pcd_init.points) >= 64:
            pts = np.asarray(pcd_init.points, dtype=np.float64)
            cols = np.asarray(pcd_init.colors, dtype=np.float64)

    q02 = np.percentile(pts, 2, axis=0)
    q98 = np.percentile(pts, 98, axis=0)
    diag = max(float(np.linalg.norm(q98 - q02)), 0.1)

    norm_r = max(diag * 0.018, 0.014)
    pcd_init.points = o3d.utility.Vector3dVector(pts)
    pcd_init.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=norm_r, max_nn=30)
    )
    normals = np.asarray(pcd_init.normals, dtype=np.float64)
    normals = _orient_normals_visibility(pts, normals, keyframe_poses_world, image_size, projection=projection)

    # Fit primitives only on supported patches.
    pts_reg, cols_reg, norms_reg, geom_rep = regularize_scene_geometry(
        pts,
        cols,
        normals,
        z_is_up=georef_aligned,
        enable_plane_snap=len(pts) >= 1500,
        enable_cylinder_snap=len(pts) >= 1500,
        max_planes=14,
    )
    pts = pts_reg
    cols = cols_reg
    normals = norms_reg
    q02 = np.percentile(pts, 2, axis=0)
    q98 = np.percentile(pts, 98, axis=0)
    diag = max(float(np.linalg.norm(q98 - q02)), 0.1)

    # ------------------------------------------------------------------
    # Stage 2: High-Res Surface Extraction (NeuralSDF AI | VoxelBlockGrid TSDF | High-Res Poisson)
    # ------------------------------------------------------------------
    _report(
        0.22,
        f"正在自动烘焙 (2/4)：已识别 {len(geom_rep.planes)} 个平面 / {len(geom_rep.cylinders)} 个柱体，开始高精度构网...",
    )
    mesh = None
    used_method = "poisson_hi"

    has_depth_kfs = any(
        k in keyframes
        and getattr(keyframes[k], "pointmap", None) is not None
        and (is_equirect or getattr(keyframes[k], "intrinsic", None) is not None)
        for k in keyframe_poses_world.keys()
    )

    # Optional learned reconstruction from point samples.
    if req_method == "neural_sdf" and len(pts) >= 512:
        try:
            from .neural_sdf import reconstruct_mesh_neural_sdf

            mesh = reconstruct_mesh_neural_sdf(
                pts=pts,
                normals=normals,
                keyframe_poses_world=keyframe_poses_world,
                diag=diag,
                progress_cb=progress_cb,
            )
            if mesh is not None:
                used_method = "neural_sdf"
        except Exception as exc:
            _report(0.28, f"构网失败，正在切换备用算法。{type(exc).__name__}: {exc}")
            mesh = None

    # Depth fusion can also recover from neural extraction exceeding the memory budget.
    if mesh is None and long_pano:
        return _route_bake()
    if mesh is None and has_depth_kfs:
        try:
            if is_equirect:
                mesh = _reconstruct_mesh_tsdf_equirect(
                    keyframes=keyframes,
                    keyframe_poses_world=keyframe_poses_world,
                    image_size=image_size,
                    diag=diag,
                    progress_cb=progress_cb,
                )
            else:
                mesh = _reconstruct_mesh_tsdf(
                    keyframes=keyframes,
                    keyframe_poses_world=keyframe_poses_world,
                    image_size=image_size,
                    diag=diag,
                    progress_cb=progress_cb,
                )
            if mesh is not None:
                used_method = "tsdf"
        except Exception as exc:
            _report(0.28, f"构网失败，正在切换备用算法。{type(exc).__name__}: {exc}")
            mesh = None

    tree_pts = cKDTree(pts)

    if mesh is None:
        used_method = "poisson_hi"
        _report(0.28, "正在自动烘焙 (2/4)：高精度泊松三维构网与几何规整...")
        pcd_p = o3d.geometry.PointCloud()
        pcd_p.points = o3d.utility.Vector3dVector(pts)
        pcd_p.normals = o3d.utility.Vector3dVector(normals)

        # Fine voxel regularization preserves crisp edges while keeping Poisson fast
        voxel_sz = max(diag * 0.0018, 0.0025)
        if len(pts) > 150_000:
            pcd_p = pcd_p.voxel_down_sample(voxel_size=voxel_sz)
            if len(pcd_p.points) < 64:
                pcd_p = o3d.geometry.PointCloud()
                pcd_p.points = o3d.utility.Vector3dVector(pts)
                pcd_p.normals = o3d.utility.Vector3dVector(normals)
            else:
                # Re-normalize & drop degenerate zero-length normals created when opposing normals share a voxel
                p_dn = np.asarray(pcd_p.points, dtype=np.float64)
                n_dn = np.asarray(pcd_p.normals, dtype=np.float64)
                n_len = np.linalg.norm(n_dn, axis=1)
                good_n = np.isfinite(p_dn).all(axis=1) & np.isfinite(n_dn).all(axis=1) & (n_len > 0.25)
                if int(good_n.sum()) >= 64:
                    pcd_p.points = o3d.utility.Vector3dVector(p_dn[good_n])
                    pcd_p.normals = o3d.utility.Vector3dVector(n_dn[good_n] / n_len[good_n, None])

        eff_depth = int(poisson_depth) if len(pcd_p.points) >= 12_000 else max(7, int(poisson_depth) - 1)
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd_p, depth=eff_depth, width=0, scale=1.05, linear_fit=False
        )
        dens = np.asarray(densities, dtype=np.float64)
        verts_p = np.asarray(mesh.vertices, dtype=np.float64)
        if len(verts_p) == 0 or len(mesh.triangles) == 0:
            raise RuntimeError("泊松构网结果为空，无法生成烘焙模型。")

        # Clean trim: ONLY cut extrapolated empty-air shells far from real scan (never punch holes in flat walls!)
        dists_scan, _ = tree_pts.query(verts_p, k=1, workers=-1)
        max_dist = float(np.clip(diag * 0.015, 0.018, 0.065))
        dens_thr = float(np.quantile(dens, 0.018)) if len(dens) > 0 else 0.0
        remove_mask = (dists_scan > max_dist) | ((dens < dens_thr) & (dists_scan > max_dist * 0.55))
        if int((~remove_mask).sum()) >= 64:
            mesh.remove_vertices_by_mask(remove_mask)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    _report(0.46, "正在自动烘焙 (2/4)：检查连通表面的观测支持...")
    raw = np.asarray(points_xyz)
    _prune_mesh_islands(mesh, cKDTree(raw[np.isfinite(raw).all(axis=1)]), diag)
    _report(0.48, "正在自动烘焙 (2/4)：精简网格并保留局部细节...")

    if len(mesh.triangles) > 6 * target_triangles and used_method == "tsdf":
        # Group adjacent surface samples before the slower quadric pass.
        spacing = np.sqrt(2 * mesh.get_surface_area() / len(mesh.triangles))
        mesh = mesh.simplify_vertex_clustering(voxel_size=1.65 * spacing)
        mesh.remove_non_manifold_edges()
    if len(mesh.triangles) > target_triangles:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    # Open3D considers two opposite windings distinct. UVAtlas cannot
    # parameterize those back-to-back zero-thickness duplicate faces.
    faces = np.asarray(mesh.triangles)
    _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    duplicate = np.ones(len(faces), dtype=bool)
    duplicate[unique] = False
    mesh.remove_triangles_by_mask(duplicate)
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    locked = _apply_primitives_to_mesh(mesh, geom_rep.planes, geom_rep.cylinders, diag, pts)
    _selective_organic_smooth(mesh, locked, iterations=1 if used_method == "tsdf" else 2)
    if has_depth_kfs:
        _report(0.56, "正在自动烘焙 (2/4)：检查反向视角与错误遮挡...")
        _remove_free_space_faces(mesh, keyframes, keyframe_poses_world, projection=projection)
    mesh.compute_vertex_normals()
    verts_m = np.asarray(mesh.vertices, dtype=np.float64)
    tris_m = np.asarray(mesh.triangles, dtype=np.int32)
    norms_m = np.asarray(mesh.vertex_normals, dtype=np.float64)
    if is_equirect and has_depth_kfs and len(tris_m) < min(512, max(64, len(pts) // 100)):
        _report(.56, "全景网格过于稀疏，正在按局部深度重新构网…")
        return _route_bake()
    if len(verts_m) < 3 or len(tris_m) < 1:
        raise RuntimeError("精简后的网格面数为空，无法继续烘焙贴图。")

    # Crisp per-vertex base colors (prefer TSDF fused vertex colors if present, else sharp k=3 IDW)
    tsdf_vcols = np.asarray(mesh.vertex_colors, dtype=np.float64) if mesh.has_vertex_colors() else np.zeros((0, 3))
    if len(tsdf_vcols) == len(verts_m):
        vcols_f = np.clip(tsdf_vcols, 0.0, 1.0)
    else:
        dk_v, ik_v = tree_pts.query(verts_m, k=min(3, len(pts)), workers=-1)
        if dk_v.ndim == 1:
            dk_v = dk_v[:, None]
            ik_v = ik_v[:, None]
        wk_v = 1.0 / (dk_v + 5e-4) ** 2
        wk_v /= wk_v.sum(axis=1, keepdims=True)
        vcols_f = np.clip(np.sum(cols[ik_v] * wk_v[:, :, None], axis=1), 0.0, 1.0)

    # ------------------------------------------------------------------
    # Stage 3: Open3D UVAtlas Unwrapping & Crisp Multi-View Keyframe Texture Baking
    # ------------------------------------------------------------------
    _report(0.60, f"正在自动烘焙 (3/4)：UVAtlas 展平 ({tex_size}×{tex_size})...")
    tmesh = _atlas_input(mesh)
    uv_ok = False
    tri_uvs = None
    try:
        if hasattr(tmesh, "compute_uvatlas"):
            tmesh.compute_uvatlas(
                size=tex_size,
                gutter=3.0,
                max_stretch=0.25,
                parallel_partitions=24 if len(tris_m) > 100_000 else 8,
            )
            tri_uvs = tmesh.triangle.texture_uvs.numpy().astype(np.float64)
            uv_ok = tri_uvs is not None and tri_uvs.shape == (len(tris_m), 3, 2)
    except Exception:
        uv_ok = False

    used_kfs = 0
    hd_cov_pct = 0.0

    if not uv_ok or not np.isfinite(tri_uvs).all():
        raise RuntimeError("无法展开有效的 UV 贴图，请降低目标面数后重试。")

    _report(0.70, "正在自动烘焙 (3/4)：多视角关键帧高清贴图重投影...")
    tri_id_rgb = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    uv_px = np.empty_like(tri_uvs)
    uv_px[:, :, 0] = tri_uvs[:, :, 0] * tex_size - 0.5
    uv_px[:, :, 1] = (1.0 - tri_uvs[:, :, 1]) * tex_size - 0.5
    uv_px_i = np.round(uv_px).astype(np.int32)

    for ti_idx in range(len(tris_m)):
        tid = ti_idx + 1
        cv2.fillConvexPoly(
            tri_id_rgb,
            uv_px_i[ti_idx],
            (tid & 255, (tid >> 8) & 255, (tid >> 16) & 255),
            lineType=cv2.LINE_8,
        )

    tid_map = (
        tri_id_rgb[:, :, 0].astype(np.int32)
        | (tri_id_rgb[:, :, 1].astype(np.int32) << 8)
        | (tri_id_rgb[:, :, 2].astype(np.int32) << 16)
    )
    valid_tex = tid_map > 0
    ty, tx = np.nonzero(valid_tex)
    tids = tid_map[ty, tx] - 1
    n_tex = len(tids)

    if n_tex == 0:
        raise RuntimeError("UV 贴图中没有有效的三角形。")
    del tri_id_rgb, tid_map, uv_px_i
    P_tex = np.empty((n_tex, 3), dtype=np.float32)
    N_tex = np.empty_like(P_tex)
    base_tex_col = np.empty_like(P_tex)
    # Bound the scratch space for a 4096 atlas. Interpolate scanned vertex colors
    # on the same triangle so a nearest-neighbor query cannot cross a thin wall.
    for i_tex in range(0, n_tex, _TEXEL_CHUNK):
        batch = slice(i_tex, i_tex + _TEXEL_CHUNK)
        idx = tids[batch]
        p0, p1, p2 = uv_px[idx].transpose(1, 0, 2)
        a = p1 - p0
        b = p2 - p0
        d = np.column_stack((tx[batch], ty[batch])) - p0
        denom = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
        sd = np.where(np.abs(denom) > 1e-8, denom, 1.0)
        w1 = (d[:, 0] * b[:, 1] - b[:, 0] * d[:, 1]) / sd
        w2 = (a[:, 0] * d[:, 1] - d[:, 0] * a[:, 1]) / sd
        weights = np.clip(np.stack([1.0 - w1 - w2, w1, w2], axis=1), 0, 1)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
        tri = tris_m[idx]
        for dest, data in ((P_tex, verts_m), (N_tex, norms_m), (base_tex_col, vcols_f)):
            dest[batch] = np.einsum("ij,ijk->ik", weights, data[tri])
        N_tex[batch] /= np.maximum(np.linalg.norm(N_tex[batch], axis=1, keepdims=True), 1e-9)
    del tids

    kf_ids = sorted(k for k in keyframe_poses_world.keys() if k in keyframes)
    if kf_ids and n_tex > 0:
        candidates = _TextureCandidates(n_tex)
        P_tex_f32 = P_tex.astype(np.float32, copy=False)
        N_tex_f32 = N_tex.astype(np.float32, copy=False)
        ray_scene = o3d.t.geometry.RaycastingScene()
        ray_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

        max_bake_kfs = 56
        if len(kf_ids) > max_bake_kfs:
            sel_idx = np.linspace(0, len(kf_ids) - 1, max_bake_kfs, dtype=int)
            bake_kfs = [kf_ids[i] for i in sel_idx]
        else:
            bake_kfs = kf_ids

        H_img, W_img = int(image_size[0]), int(image_size[1])
        first_K = next((keyframes[k].intrinsic for k in bake_kfs if keyframes[k].intrinsic is not None), None)
        if first_K is not None:
            default_fx, default_fy = float(first_K[0, 0]), float(first_K[1, 1])
            default_cx, default_cy = float(first_K[0, 2]), float(first_K[1, 2])
        else:
            default_fx = default_fy = float(max(W_img, H_img)) * 0.85
            default_cx, default_cy = W_img * 0.5, H_img * 0.5

        hd_frames = _load_hd_keyframe_images(
            bake_kfs=bake_kfs,
            keyframes=keyframes,
            source_video_path=source_video_path,
            source_image_paths=source_image_paths,
            video_rotation_deg=video_rotation_deg,
            video_frame_times_ms=video_frame_times_ms,
            video_stride=video_stride,
            video_auto_orientation=video_auto_orientation,
        )

        for idx_k_loop, kid in enumerate(bake_kfs):
            kf = keyframes[kid]
            img_rgb = hd_frames.pop(kid, None)
            from_source = img_rgb is not None
            if img_rgb is None:
                img_t = getattr(kf, "image_rgb_01", None)
                if img_t is None:
                    continue
                rgb_f = img_t.permute(1, 2, 0).detach().cpu().numpy()
                img_rgb = np.rint(np.clip(rgb_f, 0.0, 1.0) * 255.0).astype(np.uint8)
            kh, kw = img_rgb.shape[:2]
            if kh < 16 or kw < 16:
                continue

            scale = min(1.0, 384.0 / max(kw, kh))
            small = cv2.resize(img_rgb, (max(1, round(kw * scale)), max(1, round(kh * scale))),
                               interpolation=cv2.INTER_AREA)
            gray_s = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
            sharp = float(cv2.Laplacian(gray_s, cv2.CV_32F).var())

            K_kf = getattr(kf, "intrinsic", None)
            if K_kf is not None:
                fx, fy, cx, cy = float(K_kf[0, 0]), float(K_kf[1, 1]), float(K_kf[0, 2]), float(K_kf[1, 2])
            else:
                fx, fy, cx, cy = default_fx, default_fy, default_cx, default_cy
            # Scale intrinsics proportionally if we loaded native full-HD frame (e.g. 1280x720 vs 420x238)!
            if W_img > 0 and H_img > 0 and (kw != W_img or kh != H_img):
                sx_hd = float(kw) / float(W_img)
                sy_hd = float(kh) / float(H_img)
                fx *= sx_hd
                fy *= sy_hd
                cx *= sx_hd
                cy *= sy_hd

            _, R_c2w, t_c2w = sim3_to_sRt(np.asarray(keyframe_poses_world[kid], dtype=np.float64))
            T_c2w = np.eye(4, dtype=np.float64)
            T_c2w[:3, :3] = R_c2w
            T_c2w[:3, 3] = t_c2w
            T_w2c = np.linalg.inv(T_c2w)

            if is_equirect:
                from .panorama import spherical_directions

                wz = min(720, kw)
                hz = max(64, wz // 2)
                dirs_z = spherical_directions(hz, wz).reshape(-1, 3) @ R_c2w.T.astype(np.float32)
                orig_z = np.broadcast_to(t_c2w.astype(np.float32), dirs_z.shape)
                rays_arr = np.ascontiguousarray(np.concatenate([orig_z, dirs_z], axis=1), dtype=np.float32)
                t_hit = ray_scene.cast_rays(o3d.core.Tensor(rays_arr))["t_hit"].numpy().reshape(hz, wz)
                if _accumulate_texture_view_equirect(
                    candidates, P_tex_f32, N_tex_f32, base_tex_col, img_rgb,
                    from_source and kw * kh > W_img * H_img, sharp, diag,
                    T_w2c, t_c2w, t_hit,
                ):
                    used_kfs += 1
            else:
                z_scale = min(1.0, 720.0 / float(max(kw, kh)))
                wz = max(64, int(round(kw * z_scale)))
                hz = max(64, int(round(kh * z_scale)))
                sx_z = float(wz) / float(kw)
                sy_z = float(hz) / float(kh)
                K_z = np.array(
                    [[fx * sx_z, 0.0, cx * sx_z], [0.0, fy * sy_z, cy * sy_z], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                rays_z = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
                    intrinsic_matrix=o3d.core.Tensor(K_z, dtype=o3d.core.Dtype.Float64),
                    extrinsic_matrix=o3d.core.Tensor(T_w2c, dtype=o3d.core.Dtype.Float64),
                    width_px=wz,
                    height_px=hz,
                )
                t_hit = ray_scene.cast_rays(rays_z)["t_hit"].numpy()
                if _accumulate_texture_view(
                    candidates, P_tex_f32, N_tex_f32, base_tex_col, img_rgb,
                    from_source and kw * kh > W_img * H_img, sharp, diag,
                    (fx, fy, cx, cy), T_w2c, t_c2w, t_hit,
                ):
                    used_kfs += 1

            if (idx_k_loop + 1) % 14 == 0:
                frac_loop = 0.70 + 0.18 * ((idx_k_loop + 1) / max(len(bake_kfs), 1))
                _report(frac_loop, f"正在自动烘焙 (3/4)：融合第 {idx_k_loop + 1}/{len(bake_kfs)} 帧高清贴图...")

        hd_cov_pct = candidates.blend_into(base_tex_col)
        del candidates

    final_tex_col = base_tex_col

    tex_img = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    tex_img[ty, tx] = (final_tex_col * 255.0).clip(0, 255).astype(np.uint8)
    tex_padded = _dilate_uv_gutters(tex_img, valid_tex, iters=6)
    tex_padded = _unsharp_texture(tex_padded, strength=0.30)

    # ------------------------------------------------------------------
    # Stage 4: Unshare UV seam vertices & encode PNG atlas
    # ------------------------------------------------------------------
    _report(0.92, "正在自动烘焙 (4/4)：构建渲染网格与压缩贴图...")
    t_cnt = len(tris_m)
    flat_vidx = tris_m.reshape(-1)
    flat_uv = tri_uvs.reshape(-1, 2)
    uv_key = np.round(flat_uv * 100_000.0).astype(np.int64)
    keys_comb = np.column_stack([flat_vidx.astype(np.int64), uv_key])
    _, uniq_first, inv_map = np.unique(keys_comb, axis=0, return_index=True, return_inverse=True)

    v_out = verts_m[flat_vidx[uniq_first]].astype(np.float32)
    n_out = norms_m[flat_vidx[uniq_first]].astype(np.float32)
    uv_out = flat_uv[uniq_first].astype(np.float32)
    f_out = inv_map.reshape(t_cnt, 3).astype(np.uint32)

    pu_v = np.clip(np.round(uv_out[:, 0] * tex_size - 0.5).astype(np.int32), 0, tex_size - 1)
    pv_v = np.clip(np.round((1.0 - uv_out[:, 1]) * tex_size - 0.5).astype(np.int32), 0, tex_size - 1)
    vc_out = tex_padded[pv_v, pu_v].astype(np.uint8)

    png_bytes = _encode_png_bytes(tex_padded)
    elapsed = time.perf_counter() - t0
    geom_note = (
        f" · 几何套合 {len(geom_rep.planes)}平面/{len(geom_rep.cylinders)}柱体"
        if (geom_rep.planes or geom_rep.cylinders)
        else ""
    )
    _report(1.0, f"自动烘焙完成：{len(f_out):,} 面 · {tex_size}² 贴图{geom_note}（{elapsed:.1f}s）")

    return BakedMeshResult(
        vertices_world=v_out,
        normals_world=n_out,
        uvs=uv_out,
        vertex_colors_rgb=vc_out,
        triangles=f_out,
        texture_rgb=tex_padded,
        texture_png_bytes=png_bytes,
        z_is_up=georef_aligned,
        elapsed_sec=elapsed,
        tex_size=tex_size,
        used_keyframes=used_kfs,
        hd_coverage_pct=hd_cov_pct,
        method=used_method,
        snapped_planes=len(geom_rep.planes),
        snapped_cylinders=len(geom_rep.cylinders),
        removed_floating_pts=geom_rep.removed_floating_pts,
        removed_ghost_pts=geom_rep.removed_ghost_layer_pts,
    )


def serialize_baked_mesh_binary(baked: BakedMeshResult) -> bytes:
    """Pack BakedMeshResult into compact binary `GRBM` stream for instant localhost transfer to Flutter/D3D11."""
    meta = {
        "vertex_count": baked.vertex_count,
        "triangle_count": baked.triangle_count,
        "tex_w": int(baked.texture_rgb.shape[1]),
        "tex_h": int(baked.texture_rgb.shape[0]),
        "png_len": int(len(baked.texture_png_bytes)),
        "elapsed_sec": round(float(baked.elapsed_sec), 2),
        "hd_coverage_pct": round(float(baked.hd_coverage_pct), 1),
        "used_keyframes": int(baked.used_keyframes),
        "z_is_up": bool(baked.z_is_up),
    }
    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    meta_pad = (4 - (len(meta_bytes) % 4)) % 4

    v_bytes = np.ascontiguousarray(baked.vertices_world, dtype="<f4").tobytes()
    n_bytes = np.ascontiguousarray(baked.normals_world, dtype="<f4").tobytes()
    uv_bytes = np.ascontiguousarray(baked.uvs, dtype="<f4").tobytes()
    vc_bytes = np.ascontiguousarray(baked.vertex_colors_rgb, dtype=np.uint8).tobytes()
    vc_pad = (4 - (len(vc_bytes) % 4)) % 4
    idx_bytes = np.ascontiguousarray(baked.triangles, dtype="<u4").tobytes()

    out = bytearray()
    out += b"GRBM"
    out += struct.pack("<I", len(meta_bytes))
    out += meta_bytes
    if meta_pad:
        out += b"\x00" * meta_pad
    out += v_bytes
    out += n_bytes
    out += uv_bytes
    out += vc_bytes
    if vc_pad:
        out += b"\x00" * vc_pad
    out += idx_bytes
    out += baked.texture_png_bytes
    return bytes(out)


def export_baked_glb(baked: BakedMeshResult, path: Path) -> Path:
    """Export self-contained upright glTF 2.0 binary (.glb) with embedded PNG PBR texture."""
    import trimesh
    from PIL import Image

    verts = baked.vertices_world.astype(np.float64).copy()
    norms = baked.normals_world.astype(np.float64).copy()

    if baked.z_is_up:
        M = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    else:
        M = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    vg = verts @ M.T
    ng = norms @ M.T
    cx = 0.5 * (vg[:, 0].min() + vg[:, 0].max())
    cz = 0.5 * (vg[:, 2].min() + vg[:, 2].max())
    ymin = vg[:, 1].min()
    vg[:, 0] -= cx
    vg[:, 1] -= ymin
    vg[:, 2] -= cz

    tex_pil = Image.fromarray(baked.texture_rgb, mode="RGB")
    mat = trimesh.visual.material.PBRMaterial(
        name="GeoReliefBakedMaterial",
        baseColorTexture=tex_pil,
        metallicFactor=0.0,
        roughnessFactor=0.88,
        doubleSided=True,
    )
    tm = trimesh.Trimesh(
        vertices=vg,
        faces=baked.triangles,
        vertex_normals=ng,
        visual=trimesh.visual.TextureVisuals(uv=baked.uvs, material=mat),
        process=False,
    )
    glb_bytes = tm.export(file_type="glb")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(glb_bytes)
    return path


def export_baked_obj(baked: BakedMeshResult, path: Path) -> Dict[str, str]:
    """Export textured Wavefront .obj + .mtl + _albedo.png in exact world/ENU coordinates."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.stem
    mtl_path = path.with_suffix(".mtl")
    tex_path = path.with_name(f"{stem}_albedo.png")

    Image.fromarray(baked.texture_rgb, mode="RGB").save(tex_path)
    mtl_path.write_text(
        "newmtl GeoReliefBakedMaterial\n"
        "Ka 1.000 1.000 1.000\n"
        "Kd 1.000 1.000 1.000\n"
        "Ks 0.050 0.050 0.050\n"
        "Ns 20.0\n"
        "d 1.0\n"
        f"map_Kd {tex_path.name}\n",
        encoding="utf-8",
    )

    verts = baked.vertices_world
    uvs = baked.uvs
    norms = baked.normals_world
    faces = baked.triangles + 1
    with open(path, "w", encoding="utf-8") as f:
        f.write("# GeoRelief Desktop Auto-Baked Textured 3D Mesh\n")
        f.write(f"mtllib {mtl_path.name}\n")
        f.write("o GeoReliefBakedMesh\n")
        f.write("usemtl GeoReliefBakedMaterial\n")
        for vx, vy, vz in verts:
            f.write(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
        for u_, v_ in uvs:
            f.write(f"vt {u_:.6f} {v_:.6f}\n")
        for nx, ny, nz in norms:
            f.write(f"vn {nx:.5f} {ny:.5f} {nz:.5f}\n")
        for a, b_, c_ in faces:
            f.write(f"f {a}/{a}/{a} {b_}/{b_}/{b_} {c_}/{c_}/{c_}\n")

    return {
        "obj": str(path),
        "mtl": str(mtl_path),
        "albedo": str(tex_path),
    }
