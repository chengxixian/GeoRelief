# SPDX-License-Identifier: GPL-3.0-or-later
"""
Optional user-downloaded Pi3X (yyfz233/Pi3X, CC BY-NC 4.0 non-commercial weights)
backbone with exact 18-layer KV caching (KV-SLAM Sec. 3.1 Eq. 1 & 2).

Not bundled in GeoRelief GPL-3.0 releases; loaded only when user explicitly
downloads the upstream weights after accepting CC BY-NC 4.0 terms.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BackboneCacheResult, BackboneQueryResult, GeometryBackbone, KVCache
from .da3_kv import _gem_descriptor
from .loop_vggt import LoopVGGTConfig, damped_euler_loop


def _pi3x_global_block_kv(
    blk: nn.Module,
    x: torch.Tensor,
    xpos: torch.Tensor,
    kv_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    capture_kv: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Run Pi3X BlockRope global attention with post-RoPE KV caching."""
    attn = blk.attn
    x_norm = blk.norm1(x)
    B, N, C = x_norm.shape
    num_heads = attn.num_heads
    qkv = attn.qkv(x_norm).reshape(B, N, 3, num_heads, C // num_heads).transpose(1, 3)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    q = attn.q_norm(q).to(v.dtype)
    k = attn.k_norm(k).to(v.dtype)
    if attn.rope is not None:
        q = attn.rope(q, xpos)
        k = attn.rope(k, xpos)

    saved_kv = (k.detach(), v.detach()) if capture_kv else None
    if kv_in is not None:
        k_ref, v_ref = kv_in
        k_all = torch.cat([k_ref.to(dtype=k.dtype), k], dim=2)
        v_all = torch.cat([v_ref.to(dtype=v.dtype), v], dim=2)
        out = F.scaled_dot_product_attention(q, k_all, v_all)
    else:
        out = F.scaled_dot_product_attention(q, k, v)

    out = out.transpose(1, 2).reshape(B, N, C)
    out = attn.proj_drop(attn.proj(out))
    x = x + blk.ls1(out)
    x = x + blk.ls2(blk.mlp(blk.norm2(x)))
    return x, saved_kv


class Pi3XKVBackbone(GeometryBackbone):
    """Flexible KV-cached wrapper around Pi3X (18 global decoder layers, RGB-only)."""

    def __init__(self, model_dir: Path, device: torch.device, dtype: torch.dtype) -> None:
        self._device = device
        self._dtype = dtype

        try:
            from pi3.models.pi3x import Pi3X
        except ImportError as exc:
            raise ImportError(
                "未安装 Pi3 模型定义包。请先运行 `pip install git+https://github.com/yyfz/Pi3.git` "
                "或切换到默认的 Apache-2.0 Depth Anything 3 模型。"
            ) from exc

        self.model = Pi3X.from_pretrained(str(model_dir))
        # Drop unused multimodal depth/pose encoders to save ~3GB VRAM (essential on 8GB GPUs)
        self.model.disable_multimodal(free_cuda_cache=(self._device.type == "cuda"))
        self.model.to(device=self._device, dtype=self._dtype).eval()
        self._loop_cfg: LoopVGGTConfig = LoopVGGTConfig()

    def set_loop_config(self, cfg: Optional[LoopVGGTConfig]) -> None:
        self._loop_cfg = cfg if cfg is not None else LoopVGGTConfig()

    @property
    def name(self) -> str:
        return "pi3x"

    @property
    def device(self) -> torch.device:
        return self._device

    def _run_pi3x(
        self,
        imgs_01: torch.Tensor,
        kv_in: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        capture_kv: bool = False,
        fixed_metric: Optional[torch.Tensor] = None,
    ):
        m = self.model
        imgs = imgs_01.to(device=self._device, dtype=self._dtype)
        if imgs.ndim == 4:
            imgs = imgs.unsqueeze(0)  # (1, N, 3, H, W)
        B, N, _, H, W = imgs.shape
        patch_h, patch_w = H // 14, W // 14
        imgs_n = (imgs - m.image_mean.to(imgs.dtype)) / m.image_std.to(imgs.dtype)

        with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=(self._device.type == "cuda")):
            enc_hidden, _, _, _, _ = m.encode(imgs_n, with_prior=False)
            descriptors = _gem_descriptor(enc_hidden.reshape(B, N, -1, m.dec_embed_dim)[0])

            hidden = enc_hidden.reshape(B * N, -1, m.dec_embed_dim)
            reg = m.register_token.repeat(B, N, 1, 1).reshape(B * N, *m.register_token.shape[-2:])
            hidden = torch.cat([reg, hidden], dim=1)
            hw = hidden.shape[1]

            pos = m.position_getter(B * N, patch_h, patch_w, hidden.device)
            if m.patch_start_idx > 0:
                pos_patch = pos + 1
                pos_special = torch.zeros(B * N, m.patch_start_idx, 2, device=hidden.device, dtype=pos.dtype)
                pos = torch.cat([pos_special, pos_patch], dim=1)

            saved_kv_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            temp_features = None
            dec_len = len(m.decoder)
            loop = self._loop_cfg
            loop_b0 = 2 * loop.start
            loop_b1 = 2 * loop.end + 1
            can_loop = loop.active and loop_b1 < (dec_len - 2)

            def _run_pi3_block(h_in: torch.Tensor, b_idx: int, do_capture: bool) -> torch.Tensor:
                blk = m.decoder[b_idx]
                if b_idx % 2 == 0:
                    return blk(h_in.reshape(B * N, hw, -1), xpos=pos.reshape(B * N, hw, -1))
                h_g, saved = _pi3x_global_block_kv(
                    blk,
                    h_in.reshape(B, N * hw, -1),
                    xpos=pos.reshape(B, N * hw, -1),
                    kv_in=kv_in.get(b_idx) if kv_in is not None else None,
                    capture_kv=do_capture,
                )
                if saved is not None:
                    saved_kv_map[b_idx] = saved
                return h_g

            i = 0
            while i < dec_len:
                if can_loop and i == loop_b0:
                    x0 = hidden.reshape(B, N, hw, -1)
                    anchor = x0
                    for b_i in range(loop_b0, loop_b1 + 1):
                        anchor = _run_pi3_block(anchor, b_i, do_capture=False)
                    anchor = anchor.reshape(B, N, hw, -1)

                    def _replay_pi3(h: torch.Tensor, is_last: bool) -> torch.Tensor:
                        cur = h
                        for b_i in range(loop_b0, loop_b1 + 1):
                            cur = _run_pi3_block(cur, b_i, do_capture=(capture_kv and is_last))
                        return cur.reshape(B, N, hw, -1)

                    hidden = damped_euler_loop(
                        x0,
                        anchor,
                        _replay_pi3,
                        loop.stages,
                        token_scope=loop.token_scope,
                        anchor_beta=loop.anchor_beta,
                        patch_token_start=m.patch_start_idx,
                    )
                    i = loop_b1 + 1
                    continue

                hidden = _run_pi3_block(hidden, i, do_capture=capture_kv)
                if i == dec_len - 2:
                    temp_features = hidden.clone().reshape(B * N, hw, -1)
                i += 1

            concat = torch.cat((temp_features, hidden.reshape(B * N, hw, -1)), dim=-1)
            out = m.forward_head(concat, pos.reshape(B * N, hw, -1), B, N, H, W, patch_h, patch_w)

        metric = out["metric"].float()
        local_pts = out["local_points"][0].float()
        poses = out["camera_poses"][0].float()
        if fixed_metric is not None and float(metric[0].item()) > 1e-6:
            scale_corr = (fixed_metric / metric[0]).clamp(0.1, 10.0)
            local_pts = local_pts * scale_corr
            poses[:, :3, 3] = poses[:, :3, 3] * scale_corr

        conf = torch.sigmoid(out["conf"][0, ..., 0].float())
        return poses, local_pts, conf, descriptors, saved_kv_map, metric[0].detach()

    @torch.no_grad()
    def build_cache(self, images_rgb_01: torch.Tensor) -> BackboneCacheResult:
        poses, pts, conf, desc, kv_map, metric = self._run_pi3x(images_rgb_01, kv_in=None, capture_kv=True)
        N, _, H, W = images_rgb_01.shape
        cache = KVCache(layers=kv_map, num_ref_views=N, image_size=(H, W), extra={"metric": metric})
        return BackboneCacheResult(
            poses_c2w=poses,
            pointmaps=pts,
            confidences=conf,
            descriptors=desc,
            intrinsics=None,
            kv_cache=cache,
        )

    @torch.no_grad()
    def query_cache(self, image_rgb_01: torch.Tensor, kv_cache: KVCache) -> BackboneQueryResult:
        if image_rgb_01.ndim == 3:
            image_rgb_01 = image_rgb_01.unsqueeze(0)
        fixed_metric = kv_cache.extra.get("metric")
        poses, pts, conf, desc, _, _ = self._run_pi3x(
            image_rgb_01, kv_in=kv_cache.layers, capture_kv=False, fixed_metric=fixed_metric
        )
        return BackboneQueryResult(
            pose_c2w=poses[0],
            pointmap=pts[0],
            confidence=conf[0],
            descriptor=desc[0],
            intrinsic=None,
        )

    @torch.no_grad()
    def infer_pair(self, img_a: torch.Tensor, img_b: torch.Tensor) -> BackboneCacheResult:
        return self.build_cache(torch.cat([img_a, img_b], dim=0))

    def unload(self) -> None:
        import gc

        if self._device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.synchronize(self._device)
            except Exception:
                pass
        self.model = None  # type: ignore[assignment]
        gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if not torch.version.hip and hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
