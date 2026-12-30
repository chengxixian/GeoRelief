# SPDX-License-Identifier: GPL-3.0-or-later
"""Spatially tiled spherical depth fusion for long panorama captures."""
from __future__ import annotations

import math
import time

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .geometry import sim3_to_sRt
from .panorama import world_to_equirect


def sky_mask(frame, shape):
    """Suppress connected, blue-lit sky caps only in the moving-route depth bake."""
    mask = np.zeros(shape, dtype=bool)
    image = getattr(frame, "image_rgb_01", None)
    if image is None or tuple(image.shape[1:]) != tuple(shape):
        return mask
    h = shape[0] // 2
    r, g, b = image[:, :h].detach().cpu().numpy()
    blue = (b > .63) & (b - r > .06) & (g > r) & (b > g)
    bright = (r > .84) & (g > .87) & (b > .9) & (b >= r - .02)
    candidate = blue | bright
    # Require blue along the sky, not just a white ceiling. Stop at silhouettes.
    if candidate[:max(1,h//12)].mean() < .65 or blue.mean() < .06:
        return mask
    candidate = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN,
                                 np.ones((3,3), np.uint8))
    _, labels = cv2.connectedComponents(candidate)
    zenith = np.unique(labels[:max(1,h//12)])
    mask[:h] = np.isin(labels, zenith[zenith > 0])
    return mask


def _stations(keyframes, poses):
    """Skip near-identical stops; measure baseline and scene range in the same Sim(3) units."""
    valid, chosen = [], []
    for k in sorted(poses):
        if k not in keyframes or not np.isfinite(poses[k]).all():
            continue
        frame = keyframes[k]
        with frame.lock:
            pm = getattr(frame, "pointmap", None)
            if pm is None or getattr(frame, "confidence", None) is None:
                continue
            pm = pm.detach().cpu().numpy()
            h = pm.shape[0]
            # Avoid letting the zenith and the camera mount set the voxel size.
            band = np.linalg.norm(pm[h//5:3*h//4:8, ::8], axis=-1)
        depths = band[np.isfinite(band) & (band > .05)]
        if depths.size < max(8, band.size // 8):
            continue
        scale, _, c = sim3_to_sRt(poses[k])
        depth = float(np.median(depths)) * scale
        if not np.isfinite(depth) or depth < 1.e-6:
            continue
        valid.append((k, c, depth))
        if not chosen or np.linalg.norm(c - chosen[-1][1]) >= .085 * min(depth, chosen[-1][2]):
            chosen.append(valid[-1])
    if len(chosen) < 8 and len(valid) > len(chosen):
        # A stationary or very short panorama still needs repeated measurements.
        chosen = [valid[i] for i in np.linspace(0, len(valid)-1, min(32, len(valid)), dtype=int)]
    if not chosen:
        raise ValueError("全景关键帧没有可用于构网的有效球面深度。点云已保留。")
    return [v[0] for v in chosen], np.stack([v[1] for v in chosen]), np.array([v[2] for v in chosen])


def _trim(mesh, ownership, tree, tile, depth):
    """Clip overlapping volumes to disjoint sets of cameras; discard tiny fragments locally."""
    faces = np.asarray(mesh.triangles)
    if not len(faces):
        return
    verts = np.asarray(mesh.vertices)
    xyz = verts[faces].mean(axis=1)
    distances, closest = tree.query(xyz, workers=2)
    keep = (ownership[closest] == tile) & (distances < 1.85 * depth)
    sub = faces[keep]
    if len(sub):
        graph = coo_matrix((np.ones(2 * len(sub), dtype=np.uint8),
                            (sub[:, :2].ravel(), sub[:, 1:].ravel())),
                           shape=(len(verts), len(verts)))
        _, labels = connected_components(graph, directed=False)
        face_groups = labels[sub[:, 0]]
        sizes = np.bincount(face_groups)
        keep[keep] = sizes[face_groups] >= min(120, max(8, sizes.max() // 40))
    mesh.remove_triangles_by_mask(~keep)
    mesh.remove_unreferenced_vertices()


def _reduce(mesh, budget, depth):
    if len(mesh.triangles) > 6 * budget:
        clustered = mesh.simplify_vertex_clustering(voxel_size=depth / 15.)
        if len(clustered.triangles) > budget:
            mesh = clustered
    if len(mesh.triangles) > budget:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=budget)
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def _tiles(keyframes, poses, image_size, target, report):
    from .baker import _reconstruct_mesh_tsdf_equirect

    ids, centers, depths = _stations(keyframes, poses)
    tree = cKDTree(centers)
    groups = np.array_split(np.arange(len(ids)), math.ceil(len(ids) / 18))
    owner = np.zeros(len(ids), dtype=int)
    for index, group in enumerate(groups):
        owner[group] = index
    parts = []
    for index, core in enumerate(groups):
        start, stop = int(core[0]), int(core[-1]) + 1
        # Shared observations on both sides constrain streets that cross a tile boundary.
        selected = ids[max(0, start-5):stop+5]
        d = float(np.median(depths[core]))
        report(.05 + .68 * index/len(groups), f"全景局部 TSDF · 路段 {index+1}/{len(groups)} · 融合 {len(selected)} 帧")
        mesh = _reconstruct_mesh_tsdf_equirect(
            keyframes, {k: poses[k] for k in selected}, image_size, diag=d * 3., local_depth=d)
        if mesh is None:
            continue
        _trim(mesh, owner, tree, index, d)
        if len(mesh.triangles) < 32:
            continue
        mesh = _reduce(mesh, max(256, round(target * len(core)/len(ids))), d)
        if len(mesh.triangles) < 16:
            continue
        cameras = [ids[i] for i in np.linspace(start, stop-1, min(6, len(core)), dtype=int)]
        parts.append((mesh, cameras, d))

    count = sum(len(m.triangles) for m, _, _ in parts)
    if count < min(512, max(64, target//40)) or len(parts) * 2 < len(groups):
        raise RuntimeError(f"全景构网覆盖不足（{len(parts)}/{len(groups)} 段、{count} 面），已保留点云。")
    return parts


def _view_assignment(mesh, cameras, keyframes, poses, depth):
    """Choose a visible source per face. Never average images across a depth edge."""
    triangles = np.asarray(mesh.triangles)
    centers = np.asarray(mesh.vertices)[triangles].mean(axis=1)
    normals = np.asarray(mesh.triangle_normals)
    scores = []
    errors = []
    for kid in cameras:
        scale, rot, origin = sim3_to_sRt(poses[kid])
        pc = (centers - origin) @ rot
        frame = keyframes[kid]
        with frame.lock:
            points = frame.pointmap.detach().cpu().numpy()
            h, w = points.shape[:2]
            u, v, dist = world_to_equirect(pc, h, w)
            rows, cols = v.astype(int).clip(0, h-1), u.astype(int) % w
            observed = np.linalg.norm(points[rows, cols], axis=1) * scale
            sky = sky_mask(frame, (h, w))[rows, cols]
        facing = np.einsum("ij,ij->i", normals, origin - centers) / np.maximum(dist, 1.e-7)
        error = np.abs(observed - dist) / np.maximum(dist, depth * .35)
        error[~np.isfinite(error) | (observed <= 0) | sky] = 1.
        # Prefer the view that best agrees with the surface, then higher projected resolution.
        polar = np.sin(np.pi * v / h).clip(0., 1.)
        quality = (.1 + np.maximum(0., facing)) * (.1 + polar) / (.3 + dist / depth)
        scores.append(quality / (1. + np.square(12. * error)))
        errors.append(error)
    # Encourage coherent patches across neighboring triangles. Smooth only the
    # view preference, never the actual colors, and retain each face's visibility veto.
    scores = np.asarray(scores)
    preference = scores / np.maximum(scores.max(axis=0), 1.e-9)
    for _ in range(2):
        totals = np.zeros((len(mesh.vertices), len(cameras)), dtype=np.float32)
        for corner in triangles.T:
            np.add.at(totals, corner, preference.T)
        neighborhood = totals[triangles].sum(axis=1).T
        neighborhood /= np.maximum(neighborhood.max(axis=0), 1.e-9)
        preference = scores * (.15 + neighborhood)
        preference /= np.maximum(preference.max(axis=0), 1.e-9)
    best = np.argmax(preference, axis=0)
    return best, np.asarray(errors)[best, np.arange(len(best))]


def _texture(parts, keyframes, poses, size, report, source):
    from .baker import _load_hd_keyframe_images

    cameras = sorted({k for _, views, _ in parts for k in views})
    cols = max(1, int(math.ceil(math.sqrt(len(cameras) / 2.))))
    rows = math.ceil(len(cameras) / cols)
    tw, th = size // cols, size // rows
    pad = max(2, tw // 16)
    w, h = tw - 2*pad, th - 4
    if min(w, h) < 4:
        raise ValueError("路线过长，当前贴图尺寸不足，请使用更大的贴图或分段处理。")
    report(.75, f"读取 {len(cameras)} 张全景纹理，按路段检查可见性…")
    # One sequential decode. Keep only the atlas-sized rasters in memory.
    images = _load_hd_keyframe_images(cameras, keyframes, output_size=(w,h), **source)
    atlas = np.zeros((size, size, 3), dtype=np.uint8)
    offsets = {}
    for i, kid in enumerate(cameras):
        rgb = images.get(kid)
        if rgb is None:
            raw = keyframes[kid].image_rgb_01.permute(1,2,0).detach().cpu().numpy()
            rgb = np.rint(cv2.resize(raw, (w,h), interpolation=cv2.INTER_AREA).clip(0,1)*255).astype(np.uint8)
        x, y = (i % cols)*tw, (i // cols)*th
        # Wrap longitude, replicate latitude. This also protects mipmaps at cell boundaries.
        strip = np.pad(rgb, ((0,0), (pad,pad), (0,0)), mode='wrap')
        atlas[y:y+th, x:x+tw] = np.pad(strip, ((2,2), (0,0), (0,0)), mode='edge')
        offsets[kid] = (x+pad, y+2)

    positions, normals, coordinates, faces = [], [], [], []
    used = set()
    count = hd_count = 0
    for part, (mesh, views, depth) in enumerate(parts):
        report(.80 + .18*part/len(parts), f"按全景深度选取贴图 · 路段 {part+1}/{len(parts)}")
        vertices = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        assignment, errors = _view_assignment(mesh, views, keyframes, poses, depth)
        for index, k in enumerate(views):
            mask = assignment == index
            if not mask.any():
                continue
            used.add(k)
            if k in images:
                hd_count += int(np.count_nonzero(errors[mask] <= .15))
            _, rot, origin = sim3_to_sRt(poses[k])
            vi = tris[mask]
            ids, inv = np.unique(vi.ravel(), return_inverse=True)
            u, v, _ = world_to_equirect((vertices[ids]-origin) @ rot, h, w)
            u = u[inv].reshape(-1,3)
            seam = np.ptp(u, axis=1) > .5*w
            # Split vertices at the meridian instead of drawing a line across the panorama.
            wrap = (seam[:,None] & (u < .5*w)).ravel()
            codes = inv * 2 + wrap
            _, first, remap = np.unique(codes, return_index=True, return_inverse=True)
            vi_out = ids[inv[first]]
            x, y = offsets[k]
            px = x + np.minimum(u.ravel()[first] + wrap[first]*w, w + pad - 1)
            py = y + v[inv[first]]
            positions.append(vertices[vi_out])
            normals.append(np.asarray(mesh.vertex_normals)[vi_out])
            coordinates.append(np.stack([px/size, 1.-py/size], axis=1))
            faces.append(remap.reshape(-1,3) + count)
            count += len(vi_out)
    xyz, n, uv, f = [np.concatenate(a) for a in (positions, normals, coordinates, faces)]
    colors = atlas[np.clip(((1.-uv[:,1])*size).astype(int), 0, size-1),
                   np.clip((uv[:,0]*size).astype(int), 0, size-1)]
    return (xyz.astype(np.float32), n.astype(np.float32), uv.astype(np.float32), colors,
            f.astype(np.uint32), atlas, len(used), 100.*hd_count/len(f))


def bake_route(keyframes, poses, image_size, target, tex_size, georef, report, **source):
    from .baker import BakedMeshResult, _encode_png_bytes

    started = time.perf_counter()
    report(.02, "正在按全景深度与相机位置划分路段…")
    parts = _tiles(keyframes, poses, image_size, target, report)
    xyz, n, uv, rgb, f, tex, used, coverage = _texture(parts, keyframes, poses, tex_size, report, source)
    png = _encode_png_bytes(tex)
    elapsed = time.perf_counter()-started
    report(1., f"全景烘焙完成 · {len(parts)} 段 · {len(f):,} 面 · {tex_size}² 贴图")
    return BakedMeshResult(xyz, n, uv, rgb, f, tex, png, georef, elapsed, tex_size, used, coverage, method="tsdf")
