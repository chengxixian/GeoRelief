# SPDX-License-Identifier: GPL-3.0-or-later
"""Configuration models matching KV-SLAM (arXiv:2612.00050v1) Sec. 9.2 defaults."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal, Optional


BackboneId = Literal["da3-small", "da3-base", "vggt-omega", "vggt-1b", "pi3x", "panovggt"]
ComputeDevice = Literal["auto", "cuda", "rocm", "cpu"]


@dataclass
class KVSlamConfig:
    # Backbone, compute device & resolution
    backbone: BackboneId = "da3-base"
    device: ComputeDevice = "auto"   # auto | cuda | rocm | cpu
    pixel_budget: int = 308          # 224 (fast) | 308 (default) | 512 (high-res)
    patch_size: int = 14
    dtype: str = "bfloat16"          # bfloat16 | float16 | float32
    offload_history_to_cpu: bool = True

    # Sec. 8 Initialisation
    init_keyframes: int = 6

    # Sec. 3.2 & 9.2 Local KV tracking & geometric support thresholds
    tau_conf: float = 0.10
    tau_strong: float = 0.42
    tau_cov: float = 0.80
    tau_pair: float = 0.25
    match_dist_rel_thresh: float = 0.05   # 3D relative distance threshold for valid match
    match_gn_iters: int = 3               # Iterative Gauss-Newton ray projection steps (precomputed Jacobian)

    # Sec. 3.3 Historical support view selection. k is the effective per-job budget.
    k: int = 10                      # Max active views in local mapping (incl. current frame)
    n_pool: int = 18                 # Max candidate pool size
    r_sp: float = 5.0                # Spatial search radius in world units
    min_cand_coverage: float = 0.03  # Candidate must cover >= 3% valid pixels
    tau_sel: float = 0.95            # Greedy submodular coverage target

    # Sec. 3.4 Map reuse
    enable_map_reuse: bool = True

    # Sec. 3.5 Pointmap fusion
    fusion_depth_rel: float = 0.20   # Max 20% depth discrepancy
    fusion_ray_deg: float = 5.0      # Max 5 deg viewing ray angle discrepancy

    # Sec. 3.6 Loop closure & global Sim(3) PGO
    enable_loop_closure: bool = True
    vpr_backend: str = "dinov2-gem"  # dinov2-gem (zero overhead) | salad (GPL-3.0)
    tau_ret: float = 1.0             # Max descriptor L2 distance for loop candidates
    tau_loop: float = 0.10           # Min bidirectional coverage for verified loop
    loop_top_k: int = 3
    n_opt: int = 32                  # Optimize pose graph every N committed keyframes
    huber_delta: float = 0.05

    # Video ingestion & GeoRelief fusion
    target_fps: float = 10.0         # Subsample 30fps handheld video to crisp stride (0 = all frames)
    max_frames: int = 0              # 0 = unlimited
    video_rotation_deg: int = 0      # User manual CW extra rotation: 0 (auto) | 90 | 180 | 270
    enable_georef: bool = True       # Align visual Sim(3) map to GeoRelief GNSS/Baro ENU
    enable_tsdf_mesh: bool = True    # Generate ghost-free mesh via Poisson/TSDF postprocessing
    enable_auto_bake: bool = True    # Automatically bake UV-textured 3D mesh after reconstruction finishes
    bake_method: str = "tsdf"        # "tsdf" (High-Res Sparse VoxelBlockGrid TSDF, default) | "neural_sdf" (AI Hole-Filling SDF)
    bake_texture_size: int = 2048    # Auto-bake UV atlas resolution: 1024 (fast) | 2048 (HD) | 4096 (4K Ultra)
    bake_target_triangles: int = 260_000
    dem_cell_size_m: float = 0.25    # High-resolution DEM cell size (meters)
    max_preview_points: int = 1_000_000

    # Download / cache settings
    hf_endpoint: Optional[str] = None
    allow_noncommercial_models: bool = False
    refine_poses: bool = True        # Final cross-checked RGB-D adjustment
    cache_frames: int = 0           # 0 = automatic, otherwise requested upper bound (including current frame)

    # LoopVGGT (arXiv:2611.38227) training-free damped-Euler block-window refinement
    enable_loop_vggt: bool = False
    loop_vggt_k: int = 0            # 0 = paper-optimal default K per backbone (4 for VGGT/VGGT-Omega, 3 for Pi3/Pano/DA3)

    def to_dict(self) -> dict:
        return asdict(self)
