# SPDX-License-Identifier: GPL-3.0-or-later
"""Clean disconnected noise and regularize surfaces using locally supported observations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class DetectedPlane:
    normal: np.ndarray        # (3,) unit normal
    offset: float             # plane eq: dot(n, x) + offset = 0
    inlier_indices: np.ndarray
    is_horizontal: bool = False
    is_vertical: bool = False
    area_est: float = 0.0
    rmse: float = 0.0


@dataclass
class DetectedCylinder:
    axis_point: np.ndarray    # (3,) point on axis
    axis_dir: np.ndarray      # (3,) unit axis direction
    radius: float
    inlier_indices: np.ndarray
    rmse: float = 0.0


@dataclass
class GeometricRegularizationReport:
    removed_floating_pts: int = 0
    removed_ghost_layer_pts: int = 0
    planes: List[DetectedPlane] = field(default_factory=list)
    cylinders: List[DetectedCylinder] = field(default_factory=list)
    snapped_plane_pts: int = 0
    snapped_cylinder_pts: int = 0
    snapped_corner_pts: int = 0
    plane_mask: Optional[np.ndarray] = None  # bool mask over output points (True = snapped primitive)


def prune_floating_clusters(
    points_xyz: np.ndarray,
    colors_rgb: np.ndarray,
    diag: Optional[float] = None,
    min_component_ratio: float = 0.012,
    min_component_pts: int = 450,
    keep_top_k: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove disconnected mid-air floating noise clusters using fast 26-connected 3D voxel labeling.

    Keep all substantial components. The top k receive a more permissive threshold.
    Returns (pts_kept, cols_kept, keep_bool_mask).
    """
    from scipy.ndimage import label as cc_label

    n = len(points_xyz)
    if n < 200:
        return points_xyz, colors_rgb, np.ones(n, dtype=bool)

    pts = np.asarray(points_xyz, dtype=np.float64)
    if diag is None:
        q02 = np.percentile(pts, 2, axis=0)
        q98 = np.percentile(pts, 98, axis=0)
        diag = max(float(np.linalg.norm(q98 - q02)), 0.1)

    # Fine 3D voxel occupancy grid capped cleanly to <= 220 cells per axis for <80ms speed & <45 MB RAM
    p_min = np.percentile(pts, 0.5, axis=0) - 0.05
    p_max = np.percentile(pts, 99.5, axis=0) + 0.05
    span = np.maximum(p_max - p_min, 0.05)
    voxel_sz = max(diag * 0.012, float(span.max()) / 190.0, 0.022)

    grid_dims = np.ceil(span / voxel_sz).astype(np.int32) + 3
    grid_dims = np.clip(grid_dims, 4, 210)
    idx = np.floor((pts - p_min) / voxel_sz).astype(np.int32) + 1
    in_bounds = (
        (idx[:, 0] >= 0) & (idx[:, 0] < grid_dims[0])
        & (idx[:, 1] >= 0) & (idx[:, 1] < grid_dims[1])
        & (idx[:, 2] >= 0) & (idx[:, 2] < grid_dims[2])
    )
    if not np.any(in_bounds):
        return points_xyz, colors_rgb, np.ones(n, dtype=bool)

    occ = np.zeros(tuple(grid_dims), dtype=np.uint8)
    valid_idx = idx[in_bounds]
    occ[valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]] = 1

    # 26-connectivity in 3D bridges diagonal thin surfaces (stairs, legs, poles) while isolating floating puffs!
    struct26 = np.ones((3, 3, 3), dtype=np.uint8)
    comp_grid, n_comp = cc_label(occ, structure=struct26)
    if n_comp <= 1:
        return points_xyz[in_bounds], colors_rgb[in_bounds], in_bounds

    pt_comp = np.zeros(n, dtype=np.int32)
    pt_comp[in_bounds] = comp_grid[valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]]

    counts = np.bincount(pt_comp, minlength=n_comp + 1)
    counts[0] = 0
    order = np.argsort(-counts)
    largest = int(counts[order[0]])
    if largest < 64:
        return points_xyz, colors_rgb, np.ones(n, dtype=bool)

    # A dominant wall can contain hundreds of thousands of samples. Its size
    # should not suppress a separate railing or every object after the first k.
    min_keep = max(64, min(min_component_pts, int(n * min_component_ratio)))
    cells = np.bincount(comp_grid[occ != 0], minlength=n_comp + 1)
    keep = (counts >= min_keep) | ((counts >= 64) & (cells >= 8))
    top = order[:max(0, keep_top_k)]
    keep[top] |= counts[top] >= max(64, min_keep // 2)
    keep[order[0]] = True
    keep_mask = keep[pt_comp]
    # Sparse scans can fragment into many individually small but valid parts.
    if int(keep_mask.sum()) < max(128, int(n * 0.35)):
        keep_mask = in_bounds

    return points_xyz[keep_mask], colors_rgb[keep_mask], keep_mask


def _plane_basis(normal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = normal / (np.linalg.norm(normal) + 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u) + 1e-12
    v = np.cross(n, u)
    return u, v


def _filter_largest_2d_patches(
    pts_inlier: np.ndarray,
    normal: np.ndarray,
    cell_size: float,
    min_patch_pts: int,
) -> Tuple[np.ndarray, float]:
    """Keep only spatially contiguous 2D patches on a plane (prevents grabbing unrelated coplanar speckles!)."""
    from scipy.ndimage import label as cc_label

    if len(pts_inlier) < min_patch_pts:
        return np.zeros(len(pts_inlier), dtype=bool), 0.0

    u_ax, v_ax = _plane_basis(normal)
    u = pts_inlier @ u_ax
    v = pts_inlier @ v_ax
    u0, v0 = float(u.min()), float(v.min())
    iu = np.floor((u - u0) / cell_size).astype(np.int32) + 1
    iv = np.floor((v - v0) / cell_size).astype(np.int32) + 1
    w = int(iu.max()) + 2
    h = int(iv.max()) + 2
    if w > 800 or h > 800:
        scale_c = max(w, h) / 600.0
        cell_size *= scale_c
        iu = np.floor((u - u0) / cell_size).astype(np.int32) + 1
        iv = np.floor((v - v0) / cell_size).astype(np.int32) + 1
        w = int(iu.max()) + 2
        h = int(iv.max()) + 2

    grid = np.zeros((h, w), dtype=np.uint8)
    grid[iv, iu] = 1
    # 8-connectivity in 2D plane
    comp, n_comp = cc_label(grid, structure=np.ones((3, 3), dtype=np.uint8))
    pt_c = comp[iv, iu]
    counts = np.bincount(pt_c, minlength=n_comp + 1)
    counts[0] = 0
    keep_c = np.nonzero(counts >= min_patch_pts)[0]
    if len(keep_c) == 0:
        return np.zeros(len(pts_inlier), dtype=bool), 0.0
    keep_mask = np.isin(pt_c, keep_c)
    kept_cells = int(np.isin(comp, keep_c).sum())
    area_est = float(kept_cells) * (cell_size * cell_size)
    return keep_mask, area_est


def _prune_parallel_ghost_layers(
    pts: np.ndarray,
    normals: np.ndarray,
    planes: List[DetectedPlane],
    diag: float,
) -> np.ndarray:
    """Detect and mark thin sparse ghost layers hovering 2.5cm..22cm parallel to dominant walls/floors."""
    n = len(pts)
    ghost_mask = np.zeros(n, dtype=bool)
    if not planes or n < 500:
        return ghost_mask

    in_any_plane = np.zeros(n, dtype=bool)
    for pl in planes:
        in_any_plane[pl.inlier_indices] = True

    min_gap = max(diag * 0.005, 0.022)
    max_gap = min(max(diag * 0.055, 0.14), 0.28)
    cell_sz = max(diag * 0.022, 0.06)

    for pl in planes:
        if len(pl.inlier_indices) < 1200 or pl.area_est < 0.12:
            continue
        u_ax, v_ax = _plane_basis(pl.normal)
        p_in = pts[pl.inlier_indices]
        u_in = p_in @ u_ax
        v_in = p_in @ v_ax
        u0, v0 = float(u_in.min()) - cell_sz, float(v_in.min()) - cell_sz
        iu_in = np.floor((u_in - u0) / cell_sz).astype(np.int32)
        iv_in = np.floor((v_in - v0) / cell_sz).astype(np.int32)
        w = int(iu_in.max()) + 3
        h = int(iv_in.max()) + 3
        if w > 512 or h > 512 or w < 3 or h < 3:
            continue
        dom_cnt = np.zeros((h, w), dtype=np.int32)
        np.add.at(dom_cnt, (iv_in, iu_in), 1)

        # Candidate off-plane points hovering parallel to this dominant plane (and NOT belonging to another strong plane)
        signed_d = pts @ pl.normal + pl.offset
        abs_d = np.abs(signed_d)
        parallel_n = np.abs(normals @ pl.normal) >= 0.86
        cand = (~in_any_plane) & (~ghost_mask) & (abs_d >= min_gap) & (abs_d <= max_gap) & parallel_n
        c_idx = np.nonzero(cand)[0]
        if len(c_idx) < 30:
            continue

        pc = pts[c_idx]
        uc = np.floor((pc @ u_ax - u0) / cell_sz).astype(np.int32)
        vc = np.floor((pc @ v_ax - v0) / cell_sz).astype(np.int32)
        in_fp = (uc >= 0) & (uc < w) & (vc >= 0) & (vc < h)
        if not np.any(in_fp):
            continue
        c_fp = c_idx[in_fp]
        uc_f, vc_f = uc[in_fp], vc[in_fp]

        # Count how many off-plane points fall in each 2D footprint cell
        cand_cnt = np.zeros((h, w), dtype=np.int32)
        np.add.at(cand_cnt, (vc_f, uc_f), 1)

        # A cell is a ghost layer if the dominant plane is strong there (>= 6 pts) AND the hovering parallel layer
        # is significantly sparser (< 35% of dominant plane density) — real thick objects/tables are denser or non-parallel!
        dom_here = dom_cnt[vc_f, uc_f]
        cand_here = cand_cnt[vc_f, uc_f]
        is_ghost = (dom_here >= 6) & (cand_here <= np.maximum(3, (dom_here * 0.38).astype(np.int32)))
        ghost_mask[c_fp[is_ghost]] = True

    return ghost_mask


def _detect_and_snap_cylinders(
    pts: np.ndarray,
    normals: np.ndarray,
    free_mask: np.ndarray,
    diag: float,
    max_cylinders: int = 6,
) -> Tuple[List[DetectedCylinder], np.ndarray]:
    """Detect confident cylindrical structures (pillars, pipes, poles, bottles) in non-planar regions."""
    from scipy.ndimage import label as cc_label

    cylinders: List[DetectedCylinder] = []
    snapped = np.zeros(len(pts), dtype=bool)
    free_idx = np.nonzero(free_mask)[0]
    if len(free_idx) < 400:
        return cylinders, snapped

    # Segment remaining non-planar points into 3D connected clusters
    pf = pts[free_idx]
    p_min = pf.min(axis=0) - 0.02
    span = np.maximum(pf.max(axis=0) - p_min, 0.05)
    vox = max(diag * 0.009, float(span.max()) / 180.0, 0.018)
    dims = np.clip(np.ceil(span / vox).astype(np.int32) + 3, 4, 200)
    gi = np.floor((pf - p_min) / vox).astype(np.int32) + 1
    ok = (gi[:, 0] < dims[0]) & (gi[:, 1] < dims[1]) & (gi[:, 2] < dims[2])
    occ = np.zeros(tuple(dims), dtype=np.uint8)
    gi_ok = gi[ok]
    occ[gi_ok[:, 0], gi_ok[:, 1], gi_ok[:, 2]] = 1
    comp, n_comp = cc_label(occ, structure=np.ones((3, 3, 3), dtype=np.uint8))
    if n_comp == 0:
        return cylinders, snapped

    c_labels = np.zeros(len(pf), dtype=np.int32)
    c_labels[ok] = comp[gi_ok[:, 0], gi_ok[:, 1], gi_ok[:, 2]]
    counts = np.bincount(c_labels, minlength=n_comp + 1)
    counts[0] = 0

    for cid in np.argsort(-counts):
        if len(cylinders) >= max_cylinders:
            break
        cnt = int(counts[cid])
        if cnt < 250 or cnt > 30_000:
            continue
        loc = np.nonzero(c_labels == cid)[0]
        g_idx = free_idx[loc]
        pc = pts[g_idx]
        nc = normals[g_idx]

        # PCA to find elongated candidate cylinder axis
        ctr = pc.mean(axis=0)
        centered = pc - ctr
        cov = (centered.T @ centered) / max(len(pc), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        l0, l1, l2 = float(eigvals[0]), float(eigvals[1]), float(eigvals[2])
        if l1 <= 1e-7 or l2 / l1 < 2.4:
            continue  # Not elongated enough to be a clear cylinder/pillar/pipe

        axis = eigvecs[:, 2]
        axis /= np.linalg.norm(axis) + 1e-12
        # Normals on a cylinder must be roughly perpendicular to cylinder axis!
        axial_n = np.abs(nc @ axis)
        if float(np.median(axial_n)) > 0.28:
            continue

        # Project perpendicular to axis & perform algebraic circle fit: x^2 + y^2 = 2*cx*x + 2*cy*y + c
        u_ax, v_ax = _plane_basis(axis)
        ux = centered @ u_ax
        vy = centered @ v_ax
        A = np.column_stack([2.0 * ux, 2.0 * vy, np.ones_like(ux)])
        b = ux * ux + vy * vy
        try:
            sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        except Exception:
            continue
        cx_c, cy_c, c_val = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = cx_c * cx_c + cy_c * cy_c + c_val
        if r2 <= 1e-5:
            continue
        R = float(np.sqrt(r2))
        if R < 0.015 or R > min(0.45, diag * 0.14):
            continue

        du = ux - cx_c
        dv = vy - cy_c
        radii = np.sqrt(du * du + dv * dv)
        rad_err = np.abs(radii - R)
        tol = float(np.clip(R * 0.12, 0.008, 0.012))
        inliers_loc = (rad_err <= tol) & (axial_n <= 0.35)
        inlier_ratio = float(inliers_loc.mean())
        if inlier_ratio < 0.78 or int(inliers_loc.sum()) < 220:
            continue

        # Verify angular coverage around cylinder (>= 95 deg) and slenderness (length >= 1.5 * diameter)
        angles = np.sort(np.arctan2(dv[inliers_loc], du[inliers_loc]))
        gaps = np.diff(np.append(angles, angles[0] + 2.0 * np.pi))
        ang_cov_deg = float(np.degrees(2.0 * np.pi - gaps.max()))
        z_along = centered[inliers_loc] @ axis
        length = float(np.percentile(z_along, 97) - np.percentile(z_along, 3))
        if ang_cov_deg < 95.0 or length < 1.5 * (2.0 * R):
            continue

        # CONFIRMED CYLINDER! Snap inlier points onto exact mathematical cylinder surface & outward radial normal!
        axis_pt = ctr + cx_c * u_ax + cy_c * v_ax
        in_global = g_idx[inliers_loc]
        rel = pts[in_global] - axis_pt
        proj_a = (rel @ axis)[:, None] * axis[None, :]
        radial_vec = rel - proj_a
        r_len = np.linalg.norm(radial_vec, axis=1, keepdims=True) + 1e-9
        r_unit = radial_vec / r_len
        pts[in_global] = axis_pt + proj_a + R * r_unit
        # Preserve original sign of normal (inner vs outer cylinder wall) while aligning strictly radial
        n_sign = np.where(np.sum(normals[in_global] * r_unit, axis=1, keepdims=True) >= 0.0, 1.0, -1.0)
        normals[in_global] = r_unit * n_sign
        snapped[in_global] = True

        cylinders.append(
            DetectedCylinder(
                axis_point=axis_pt,
                axis_dir=axis,
                radius=R,
                inlier_indices=in_global,
                rmse=float(np.sqrt(np.mean(rad_err[inliers_loc] ** 2))),
            )
        )

    return cylinders, snapped


def regularize_scene_geometry(
    points_xyz: np.ndarray,
    colors_rgb: np.ndarray,
    normals: np.ndarray,
    z_is_up: bool = True,
    enable_plane_snap: bool = True,
    enable_cylinder_snap: bool = True,
    max_planes: int = 14,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, GeometricRegularizationReport]:
    """Full cleanup & geometric primitive snapping pipeline:
      1. Delete disconnected floating mid-air point clusters.
      2. Detect planar patches using local support and their measured orientation.
      3. Delete sparse parallel double-wall ghost layers hovering next to dominant planes.
      4. Reduce small deviations on verified planar inliers.
      5. Detect and snap confident cylinders (pillars, pipes, poles) on remaining clusters.
    """
    import open3d as o3d

    report = GeometricRegularizationReport()
    n0 = len(points_xyz)
    if n0 < 200:
        report.plane_mask = np.zeros(n0, dtype=bool)
        return points_xyz.copy(), colors_rgb.copy(), normals.copy(), report

    # 1. Remove floating disconnected debris clusters FIRST
    pts_c, cols_c, keep_cc = prune_floating_clusters(points_xyz, colors_rgb)
    norms_c = normals[keep_cc].copy()
    report.removed_floating_pts = int(n0 - len(pts_c))

    pts = np.asarray(pts_c, dtype=np.float64).copy()
    cols = np.asarray(cols_c).copy()
    norms = np.asarray(norms_c, dtype=np.float64).copy()
    norms /= np.linalg.norm(norms, axis=1, keepdims=True) + 1e-12

    n = len(pts)
    q02 = np.percentile(pts, 2, axis=0)
    q98 = np.percentile(pts, 98, axis=0)
    diag = max(float(np.linalg.norm(q98 - q02)), 0.1)

    if not enable_plane_snap or n < 800:
        report.plane_mask = np.zeros(n, dtype=bool)
        return pts, cols, norms, report

    # 2. Iterative RANSAC Multi-Plane Detection with strict normal & 2D patch coherence
    up_axis = np.array([0.0, 0.0, 1.0]) if z_is_up else np.array([0.0, -1.0, 0.0])
    plane_tol = float(np.clip(diag * 0.0075, 0.012, 0.028))
    patch_cell = max(plane_tol * 2.2, 0.04)
    min_plane_pts = max(750, int(n * 0.012))
    min_plane_area = max(0.05, (diag * 0.07) ** 2)

    remaining = np.ones(n, dtype=bool)
    detected_planes: List[DetectedPlane] = []

    for _ in range(max_planes):
        rem_idx = np.nonzero(remaining)[0]
        if len(rem_idx) < min_plane_pts:
            break

        # Subsample remaining points to <= 45,000 for blazing-fast ~15ms RANSAC!
        if len(rem_idx) > 45_000:
            step = len(rem_idx) // 45_000
            sub_idx = rem_idx[::step]
        else:
            sub_idx = rem_idx

        pcd_sub = o3d.geometry.PointCloud()
        pcd_sub.points = o3d.utility.Vector3dVector(pts[sub_idx])
        try:
            model, sub_inliers = pcd_sub.segment_plane(
                distance_threshold=plane_tol,
                ransac_n=3,
                num_iterations=600,
            )
        except Exception:
            break

        if len(sub_inliers) < max(120, int(len(sub_idx) * 0.02)):
            break

        a, b, c, d = [float(v) for v in model]
        n_vec = np.array([a, b, c], dtype=np.float64)
        n_len = float(np.linalg.norm(n_vec))
        if n_len < 1e-8:
            break
        n_vec /= n_len
        d /= n_len

        # Evaluate across ALL remaining points with BOTH distance & normal agreement!
        rem_pts = pts[rem_idx]
        rem_norms = norms[rem_idx]
        dists = np.abs(rem_pts @ n_vec + d)
        norm_ok = np.abs(rem_norms @ n_vec) >= 0.90  # within ~25 deg of plane normal
        cand_local = (dists <= plane_tol * 1.25) & norm_ok
        cand_global = rem_idx[cand_local]
        if len(cand_global) < min_plane_pts:
            # Mark sub_inliers consumed only if useless so we don't infinite-loop on same cluster
            if len(cand_global) < 100:
                break
            remaining[cand_global] = False
            continue

        # Keep only spatially contiguous 2D planar patches (never grab stray coplanar speckles!)
        patch_mask, area_est = _filter_largest_2d_patches(
            pts[cand_global], n_vec, cell_size=patch_cell, min_patch_pts=max(400, min_plane_pts // 2)
        )
        inliers = cand_global[patch_mask]
        if len(inliers) < min_plane_pts or area_est < min_plane_area:
            remaining[cand_global] = False
            continue

        # Refine exact plane via PCA least-squares on verified patch inliers
        p_in = pts[inliers]
        ctr = p_in.mean(axis=0)
        _, _, vt = np.linalg.svd(p_in - ctr, full_matrices=False)
        n_ref = vt[-1]
        n_ref /= np.linalg.norm(n_ref) + 1e-12
        # Match majority outward point normal sign!
        if float(np.mean(norms[inliers] @ n_ref)) < 0.0:
            n_ref = -n_ref
        d_ref = -float(np.dot(n_ref, ctr))
        resid = p_in @ n_ref + d_ref
        rmse = float(np.sqrt(np.mean(resid * resid)))

        # Reject curved/organic surfaces that barely scraped past RANSAC (e.g. human torso or foliage!)
        if rmse > plane_tol * 0.72:
            remaining[inliers] = False
            continue

        # A broad RANSAC band helps find walls but also includes raised trim
        # and edges. Only denoise samples close to the refined local plane.
        support = np.abs(resid) <= min(plane_tol * 0.5, max(2.5 * rmse, 0.001))
        if int(support.sum()) < min_plane_pts:
            remaining[inliers] = False
            continue

        is_horiz = abs(float(np.dot(n_ref, up_axis))) >= np.cos(np.radians(10.0))
        is_vert = abs(float(np.dot(n_ref, up_axis))) <= np.sin(np.radians(10.0))

        detected_planes.append(
            DetectedPlane(
                normal=n_ref,
                offset=d_ref,
                inlier_indices=inliers[support],
                is_horizontal=is_horiz,
                is_vertical=is_vert,
                area_est=area_est,
                rmse=rmse,
            )
        )
        remaining[inliers] = False

    # Gravity labels describe the patch. Rotating a measured plane even a few
    # degrees about its centroid can displace its ends by tens of centimetres.
    plane_mask = np.zeros(n, dtype=bool)
    if detected_planes:
        ghost_mask = _prune_parallel_ghost_layers(pts, norms, detected_planes, diag)
        report.removed_ghost_layer_pts = int(ghost_mask.sum())

        for pl in detected_planes:
            idx_p = pl.inlier_indices
            signed = pts[idx_p] @ pl.normal + pl.offset
            pts[idx_p] -= (0.5 * signed)[:, None] * pl.normal[None, :]
            n_sgn = np.where((norms[idx_p] @ pl.normal) >= 0.0, 1.0, -1.0)[:, None]
            norms[idx_p] = pl.normal[None, :] * n_sgn
            plane_mask[idx_p] = True
        report.snapped_plane_pts = int(plane_mask.sum())

        if report.removed_ghost_layer_pts:
            keep_ng = ~ghost_mask
            pts = pts[keep_ng]
            cols = cols[keep_ng]
            norms = norms[keep_ng]
            plane_mask = plane_mask[keep_ng]
            # Ghost detection excludes all inliers. Their new positions still
            # shift by the number of preceding removals.
            remap = np.cumsum(keep_ng, dtype=np.intp) - 1
            for pl in detected_planes:
                pl.inlier_indices = remap[pl.inlier_indices]
        report.planes = detected_planes

    # Detect cylinders on remaining non-planar regions.
    if enable_cylinder_snap and len(pts) >= 400:
        cyls, cyl_mask = _detect_and_snap_cylinders(pts, norms, ~plane_mask, diag)
        report.cylinders = cyls
        report.snapped_cylinder_pts = int(cyl_mask.sum())
        plane_mask = plane_mask | cyl_mask

    report.plane_mask = plane_mask
    return pts, cols, norms, report
