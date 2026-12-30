# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU hash-grid SDF fitted to oriented samples, with sparse Marching Cubes extraction."""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

ProgressFn = Optional[Callable[[float, str], None]]


def _surface_blocks(
    pts: np.ndarray, block_size: float, budget: int = 45_000,
) -> Optional[np.ndarray]:
    """Cover all observed blocks and their Marching Cubes halo, or request TSDF."""
    core = np.unique(np.floor(pts / block_size).astype(np.int32), axis=0)
    if len(core) > budget:
        return None
    offsets = np.indices((3, 3, 3), dtype=np.int32).reshape(3, -1).T - 1
    blocks = np.unique((core[:, None, :] + offsets).reshape(-1, 3), axis=0)
    return blocks if len(blocks) <= budget else None


def _supported_voxel_weights(
    pts: np.ndarray, xyz: np.ndarray, sdf: np.ndarray, voxel_size: float,
) -> np.ndarray:
    """Restrict isosurface extraction to observations within a local voxel band."""
    from scipy.spatial import cKDTree

    radius = 2.5 * voxel_size
    tree = cKDTree(pts)
    weights = np.zeros(len(sdf), dtype=np.float32)
    candidates = np.flatnonzero(np.isfinite(sdf) & (np.abs(sdf) <= radius))
    chunk = 262_144
    for start in range(0, len(candidates), chunk):
        idx = candidates[start:start + chunk]
        d, _ = tree.query(xyz[idx], k=1, distance_upper_bound=radius, workers=-1)
        weights[idx[np.isfinite(d)]] = 2.0
    return weights


def _build_neural_sdf_model(device):
    import torch
    import torch.nn as nn

    class MultiResHashSDF(nn.Module):
        """6-level multi-resolution 3D hash-grid + smooth Softplus SDF decoder."""

        def __init__(self) -> None:
            super().__init__()
            # Geometric progression covering global walls (16) down to ultra-fine details (384)
            self.resolutions = (16, 32, 64, 128, 224, 384)
            self.feat_dim = 2
            self.hash_size = 1 << 18  # 262,144 entries for high-res levels (~8 MB VRAM total)

            tables = []
            self.is_dense: List[bool] = []
            for r in self.resolutions:
                n_dense = r * r * r
                if n_dense <= self.hash_size:
                    t = nn.Parameter(torch.empty(n_dense, self.feat_dim).uniform_(-1e-3, 1e-3))
                    self.is_dense.append(True)
                else:
                    t = nn.Parameter(torch.empty(self.hash_size, self.feat_dim).uniform_(-1e-3, 1e-3))
                    self.is_dense.append(False)
                tables.append(t)
            self.tables = nn.ParameterList(tables)

            in_dim = len(self.resolutions) * self.feat_dim + 3
            hidden = 64
            self.fc1 = nn.Linear(in_dim, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.fc3 = nn.Linear(hidden, 1)
            self.act = nn.Softplus(beta=30.0)

            # Geometric initialization: calm initial field near 0
            nn.init.normal_(self.fc1.weight, 0.0, math.sqrt(2.0 / hidden))
            nn.init.zeros_(self.fc1.bias)
            nn.init.normal_(self.fc2.weight, 0.0, math.sqrt(2.0 / hidden))
            nn.init.zeros_(self.fc2.bias)
            nn.init.normal_(self.fc3.weight, 0.0, 1e-3)
            nn.init.zeros_(self.fc3.bias)

            # Corner offsets for vectorized 8-corner trilinear interpolation
            corners = torch.tensor(
                [
                    [0, 0, 0],
                    [1, 0, 0],
                    [0, 1, 0],
                    [1, 1, 0],
                    [0, 0, 1],
                    [1, 0, 1],
                    [0, 1, 1],
                    [1, 1, 1],
                ],
                dtype=torch.long,
            )
            self.register_buffer("corners", corners, persistent=False)

        def _query_level(self, x: "torch.Tensor", lvl: int) -> "torch.Tensor":
            r = self.resolutions[lvl]
            table = self.tables[lvl]
            scaled = (x * float(r - 1)).clamp(0.0, float(r - 1) - 1e-4)
            p0 = torch.floor(scaled).long()  # (B, 3)
            f = scaled - p0.to(x.dtype)      # (B, 3) keeps exact gradient wrt x!

            # 8 corner coordinates: (B, 8, 3)
            c = p0.unsqueeze(1) + self.corners.unsqueeze(0)
            cx = c[..., 0]
            cy = c[..., 1]
            cz = c[..., 2]

            if self.is_dense[lvl]:
                idx = cx + cy * r + cz * (r * r)
            else:
                idx = ((cx * 1) ^ (cy * 2654435761) ^ (cz * 805459861)) & (self.hash_size - 1)

            feats = table[idx]  # (B, 8, F)

            fx = f[:, 0:1]
            fy = f[:, 1:2]
            fz = f[:, 2:3]
            wx0, wx1 = 1.0 - fx, fx
            wy0, wy1 = 1.0 - fy, fy
            wz0, wz1 = 1.0 - fz, fz

            w = torch.cat(
                [
                    wx0 * wy0 * wz0,
                    wx1 * wy0 * wz0,
                    wx0 * wy1 * wz0,
                    wx1 * wy1 * wz0,
                    wx0 * wy0 * wz1,
                    wx1 * wy0 * wz1,
                    wx0 * wy1 * wz1,
                    wx1 * wy1 * wz1,
                ],
                dim=1,
            ).unsqueeze(-1)  # (B, 8, 1)
            return (feats * w).sum(dim=1)

        def forward(self, x: "torch.Tensor", level_weights: Optional["torch.Tensor"] = None) -> "torch.Tensor":
            feat_list = []
            for lvl in range(len(self.resolutions)):
                fl = self._query_level(x, lvl)
                if level_weights is not None:
                    fl = fl * level_weights[lvl]
                feat_list.append(fl)
            h = torch.cat([x] + feat_list, dim=-1)
            h = self.act(self.fc1(h))
            h = self.act(self.fc2(h)) + h
            return self.fc3(h).squeeze(-1)

    return MultiResHashSDF().to(device)


def reconstruct_mesh_neural_sdf(
    pts: np.ndarray,
    normals: np.ndarray,
    keyframe_poses_world: Dict[int, np.ndarray],
    diag: float,
    num_iters: int = 340,
    batch_size: int = 8192,
    voxel_div: float = 280.0,
    progress_cb: ProgressFn = None,
):
    """Fit a GPU Multi-Resolution Hash-Grid Neural SDF and extract a continuous Open3D mesh.

    Returns an `open3d.geometry.TriangleMesh` in world coordinates, or `None` if CUDA is unavailable
    or extraction produces too few triangles (caller falls back seamlessly to VoxelBlockGrid TSDF).
    """
    import open3d as o3d
    import open3d.core as o3c
    import torch
    import torch.nn.functional as F
    from scipy.spatial import cKDTree

    if len(pts) < 512 or not torch.cuda.is_available():
        return None

    t0 = time.perf_counter()

    def _report(frac: float, msg: str) -> None:
        if progress_cb is not None:
            try:
                progress_cb(float(np.clip(frac, 0.0, 1.0)), msg)
            except Exception:
                pass

    _report(0.22, "正在 AI 神经表面精修 (2/4)：初始化多分辨率哈希神经 SDF 场...")

    # Normalize coordinates isotropically into [0.05, 0.95]^3
    pts_f = np.asarray(pts, dtype=np.float32)
    norms_f = np.asarray(normals, dtype=np.float32)
    n_len = np.linalg.norm(norms_f, axis=1, keepdims=True)
    good = np.isfinite(pts_f).all(axis=1) & np.isfinite(norms_f).all(axis=1) & (n_len[:, 0] > 0.25)
    pts_f = pts_f[good]
    norms_f = norms_f[good] / n_len[good]
    if len(pts_f) < 512:
        return None

    # Check spatial coverage before training. Taking a prefix of sorted block
    # coordinates removes one whole side of large scenes.
    voxel_size = float(np.clip(diag / voxel_div, 0.009, 0.032))
    block_res = 8
    all_blocks = _surface_blocks(pts_f, voxel_size * block_res)
    if all_blocks is None:
        _report(0.22, "神经构网超过体素预算，切换至 TSDF 以保留完整扫描范围。")
        return None

    device = torch.device("cuda")
    p_min = pts_f.min(axis=0)
    p_max = pts_f.max(axis=0)
    extent = np.maximum(p_max - p_min, 1e-3)
    scale = float(extent.max()) / 0.90  # Maps max span into 0.90 of [0, 1] cube
    center = 0.5 * (p_min + p_max)
    origin_norm = center - 0.5 * scale

    pts_norm = (pts_f - origin_norm[None, :]) / scale
    pts_norm = np.clip(pts_norm, 0.01, 0.99).astype(np.float32)

    # Precompute camera centers for ray free-space carving (only cameras strictly in front of outward normal!)
    cam_centers_list = []
    for T in keyframe_poses_world.values():
        c = np.asarray(T[:3, 3], dtype=np.float32)
        if np.isfinite(c).all():
            cam_centers_list.append(c)

    has_rays = False
    ray_cam_norm_t = None
    if cam_centers_list:
        cams_np = np.asarray(cam_centers_list, dtype=np.float32)
        cam_tree = cKDTree(cams_np)
        _, nearest_cam_idx = cam_tree.query(pts_f, k=1, workers=-1)
        nearest_cams = cams_np[nearest_cam_idx]
        # Verify camera lies on outward normal side (prevents carving behind thin back-facing walls!)
        to_cam = nearest_cams - pts_f
        to_cam_d = np.linalg.norm(to_cam, axis=1) + 1e-6
        facing = np.sum((to_cam / to_cam_d[:, None]) * norms_f, axis=1) > 0.25
        # Only keep reasonably close cameras within the normalized domain
        cams_norm = (nearest_cams - origin_norm[None, :]) / scale
        in_box = (cams_norm >= 0.01).all(axis=1) & (cams_norm <= 0.99).all(axis=1) & facing & (to_cam_d > 0.12)
        if int(in_box.sum()) >= 256:
            has_rays = True
            ray_pts_t = torch.from_numpy(pts_norm[in_box]).to(device)
            ray_cam_norm_t = torch.from_numpy(cams_norm[in_box]).to(device)

    pts_t = torch.from_numpy(pts_norm).to(device)
    norms_t = torch.from_numpy(norms_f).to(device)
    n_pts = int(pts_t.shape[0])

    # Target world voxel resolution & normalized narrow-band width
    voxel_norm = voxel_size / scale
    band_norm = voxel_norm * 2.5
    free_margin = voxel_norm * 1.8

    model = _build_neural_sdf_model(device)
    opt = torch.optim.Adam(
        [
            {"params": list(model.tables.parameters()), "lr": 1.6e-2, "eps": 1e-15},
            {"params": list(model.fc1.parameters()) + list(model.fc2.parameters()) + list(model.fc3.parameters()), "lr": 4e-3, "eps": 1e-15},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=num_iters, eta_min=1.5e-3)

    n_lvl = len(model.resolutions)
    band_bs = max(batch_size // 2, 2048)
    free_bs = max(batch_size // 3, 1024)
    use_bf16 = not torch.version.hip and bool(torch.cuda.is_bf16_supported())

    model.train()
    for step in range(num_iters):
        # Progressive coarse-to-fine level activation (smooth walls first, crisp details second!)
        prog_lvl = 2.0 + (n_lvl - 2.0) * min(1.0, float(step) / float(max(1, int(num_iters * 0.38))))
        lvl_w = torch.tensor(
            [float(np.clip(prog_lvl - i, 0.0, 1.0)) for i in range(n_lvl)],
            dtype=torch.float32,
            device=device,
        )

        # 1. Surface batch (exact zero level + outward normal gradient alignment + Eikonal)
        idx_s = torch.randint(0, n_pts, (batch_size,), device=device)
        x_s = pts_t[idx_s].detach().requires_grad_(True)
        n_s = norms_t[idx_s]

        # 2. Narrow-band signed offset batch (sharp thin walls + metric Eikonal gradient)
        idx_b = torch.randint(0, n_pts, (band_bs,), device=device)
        delta = (torch.rand((band_bs, 1), device=device) * 2.0 - 1.0) * band_norm
        x_b = (pts_t[idx_b] + delta * norms_t[idx_b]).clamp(0.005, 0.995).detach().requires_grad_(True)

        # Combine surface + narrow-band for ONE joint forward + autograd pass!
        x_all = torch.cat([x_s, x_b], dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            sdf_all = model(x_all, level_weights=lvl_w).float()
        grad_all = torch.autograd.grad(
            outputs=sdf_all.sum(),
            inputs=x_all,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0].float()

        sdf_s = sdf_all[:batch_size]
        sdf_b = sdf_all[batch_size:]
        grad_s = grad_all[:batch_size]

        # Huber zero-surface loss ignores outlier specks while hugging clean multi-view walls
        loss_surf = F.smooth_l1_loss(sdf_s, torch.zeros_like(sdf_s), beta=voxel_norm * 0.6)
        # Signed narrow-band offset supervision locks wall thickness & sign cleanly
        loss_band = F.smooth_l1_loss(sdf_b, delta.squeeze(-1), beta=voxel_norm * 0.8)
        # Outward normal alignment
        grad_s_unit = F.normalize(grad_s, dim=-1, eps=1e-6)
        loss_norm = (1.0 - (grad_s_unit * n_s).sum(dim=-1)).mean()
        # Eikonal unit-gradient regularization (smooth continuous SDF across gaps!)
        grad_mag = torch.linalg.norm(grad_all, dim=-1)
        loss_eik = ((grad_mag - 1.0) ** 2).mean()

        loss = 18.0 * loss_surf + 8.0 * loss_band + 0.35 * loss_norm + 0.12 * loss_eik

        # 3. Camera-ray free-space carving loss (melts away double-wall ghost layers & mid-air floaters!)
        if has_rays and ray_cam_norm_t is not None:
            n_r = int(ray_pts_t.shape[0])
            idx_r = torch.randint(0, n_r, (free_bs,), device=device)
            p_r = ray_pts_t[idx_r]
            c_r = ray_cam_norm_t[idx_r]
            # Sample strictly in empty air along camera -> surface ray (staying > 2.5*voxel clear of surface)
            t_r = 0.20 + 0.65 * torch.rand((free_bs, 1), device=device)
            x_free = (c_r + t_r * (p_r - c_r)).clamp(0.005, 0.995)
            dist_to_surf = torch.linalg.norm(x_free - p_r, dim=-1)
            far_enough = dist_to_surf > (band_norm * 1.4)
            if bool(far_enough.any().item()):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    sdf_free = model(x_free[far_enough], level_weights=lvl_w).float()
                loss_free = F.relu(free_margin - sdf_free).mean()
                loss = loss + 3.5 * loss_free

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if (step + 1) % 85 == 0 or (step + 1) == num_iters:
            pct = 0.24 + 0.18 * ((step + 1) / float(num_iters))
            _report(
                pct,
                f"正在 AI 神经表面精修 (2/4)：训练多分辨率哈希 SDF ({step + 1}/{num_iters} 步)...",
            )

    # ------------------------------------------------------------------
    # Sparse Active-Block Marching Cubes via Open3D VoxelBlockGrid
    # ------------------------------------------------------------------
    _report(0.43, "正在 AI 神经表面精修 (2/4)：稀疏体素场等值面提取...")
    sdf_trunc = voxel_size * 4.5

    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight"),
        attr_dtypes=(o3c.float32, o3c.float32),
        attr_channels=((1,), (1,)),
        voxel_size=voxel_size,
        block_resolution=block_res,
        block_count=max(len(all_blocks) + 128, 256),
        device=o3c.Device("CPU:0"),
    )
    buf_idx, _ = vbg.hashmap().activate(o3c.Tensor(np.ascontiguousarray(all_blocks, dtype=np.int32)))
    v_coords_o3d, v_flat = vbg.voxel_coordinates_and_flattened_indices(buf_idx)
    v_xyz_world = v_coords_o3d.numpy().astype(np.float32)

    # Evaluate Neural SDF in fast GPU batches
    model.eval()
    n_vox = len(v_xyz_world)
    sdf_world = np.empty(n_vox, dtype=np.float32)
    eval_chunk = 262_144
    with torch.no_grad():
        for start in range(0, n_vox, eval_chunk):
            end = min(start + eval_chunk, n_vox)
            vx_norm = (v_xyz_world[start:end] - origin_norm[None, :]) / scale
            in_domain = (vx_norm >= 0.005).all(axis=1) & (vx_norm <= 0.995).all(axis=1)
            vx_clamped = np.clip(vx_norm, 0.005, 0.995)
            pred = model(torch.from_numpy(vx_clamped).to(device)).cpu().numpy() * scale
            pred[~in_domain] = sdf_trunc * 2.0
            sdf_world[start:end] = pred

    # Clean up GPU memory immediately
    del model, pts_t, norms_t, opt, sched
    if has_rays:
        del ray_pts_t, ray_cam_norm_t
    torch.cuda.empty_cache()

    weights = _supported_voxel_weights(pts_f, v_xyz_world, sdf_world, voxel_size)

    tsdf_clamped = np.clip(sdf_world / sdf_trunc, -1.0, 1.0).astype(np.float32)
    tsdf_attr = vbg.attribute("tsdf").reshape((-1,))
    w_attr = vbg.attribute("weight").reshape((-1,))
    tsdf_attr[v_flat] = o3c.Tensor(tsdf_clamped)
    w_attr[v_flat] = o3c.Tensor(weights)

    mesh = vbg.extract_triangle_mesh(weight_threshold=1.0).to_legacy()
    if len(mesh.vertices) < 64 or len(mesh.triangles) < 32:
        return None

    # Verify outward triangle winding against camera-visible point normals!
    mesh.compute_vertex_normals()
    v_m = np.asarray(mesh.vertices, dtype=np.float64)
    n_m = np.asarray(mesh.vertex_normals, dtype=np.float64)
    sub_step = max(1, len(v_m) // 8000)
    pt_tree_chk = cKDTree(pts_f)
    _, nn_idx = pt_tree_chk.query(v_m[::sub_step], k=1, workers=-1)
    align_dot = float(np.median(np.sum(n_m[::sub_step] * norms_f[nn_idx], axis=1)))
    if align_dot < 0.0:
        tris_flip = np.asarray(mesh.triangles, dtype=np.int32)[:, [0, 2, 1]]
        mesh.triangles = o3d.utility.Vector3iVector(tris_flip)
        mesh.compute_vertex_normals()

    _ = time.perf_counter() - t0
    return mesh
