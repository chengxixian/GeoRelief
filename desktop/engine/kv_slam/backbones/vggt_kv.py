# SPDX-License-Identifier: GPL-3.0-or-later
"""
Optional user-downloaded VGGT-1B (facebook/VGGT-1B, Meta VGGT License)
backbone with native flexible KV caching over all 24 global attention layers
(KV-SLAM Sec. 3.1 Eq. 1 & 2).

Not bundled in GeoRelief GPL-3.0 releases; dynamically imports the user-installed
`vggt` package and loads user-downloaded weights only after explicit license consent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load

from ..geometry import backproject_depth_to_pointmap
from .base import BackboneCacheResult, BackboneQueryResult, GeometryBackbone, KVCache
from .da3_kv import _gem_descriptor


def _vggt_global_block_kv(
    blk: nn.Module,
    x: torch.Tensor,
    pos: Optional[torch.Tensor],
    kv_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    capture_kv: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Run VGGT global attention Block with post-RoPE KV caching (Eq. 1 & 2)."""
    attn = blk.attn
    x_norm = blk.norm1(x)
    B, N, C = x_norm.shape
    num_heads = attn.num_heads
    head_dim = attn.head_dim

    qkv = attn.qkv(x_norm).reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q, k = attn.q_norm(q), attn.k_norm(k)
    if attn.rope is not None and pos is not None:
        q = attn.rope(q, pos)
        k = attn.rope(k, pos)

    saved_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = (k.detach(), v.detach()) if capture_kv else None
    if kv_in is not None:
        k_ref, v_ref = kv_in
        k_all = torch.cat([k_ref.to(dtype=k.dtype), k], dim=2)
        v_all = torch.cat([v_ref.to(dtype=v.dtype), v], dim=2)
        out = F.scaled_dot_product_attention(q, k_all, v_all, dropout_p=0.0)
    else:
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)

    out = out.transpose(1, 2).reshape(B, N, C)
    out = attn.proj_drop(attn.proj(out))
    x = x + blk.ls1(out)
    x = x + blk.ls2(blk.mlp(blk.norm2(x)))
    return x, saved_kv


class VGGTKVBackbone(GeometryBackbone):
    """VGGT-1B (Meta AI) with native 24-layer alternating global-attention KV caching."""

    def __init__(self, model_dir: Path, device: torch.device, dtype: torch.dtype) -> None:
        self._device = device
        self._dtype = dtype

        try:
            from vggt.models.vggt import VGGT
            from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        except ImportError as exc:
            raise ImportError(
                "未安装 VGGT 模型代码包。请在本地 Python 环境中执行：\n"
                "pip install --no-deps https://github.com/facebookresearch/vggt/archive/refs/heads/main.zip\n"
                "或切换到默认内置的 Apache-2.0 Depth Anything 3 模型。"
            ) from exc

        self._pose_encoding_to_extri_intri = pose_encoding_to_extri_intri

        # Disable unused point_head & track_head to save ~1.5 GB VRAM on 8 GB GPUs
        cfg_path = model_dir / "config.json"
        init_kwargs: dict = {
            "enable_camera": True,
            "enable_depth": True,
            "enable_point": False,
            "enable_track": False,
        }
        if cfg_path.is_file():
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    raw_cfg = json.load(f)
                for key in ("img_size", "patch_size", "embed_dim"):
                    if key in raw_cfg:
                        init_kwargs[key] = raw_cfg[key]
            except Exception:
                pass

        self.model = VGGT(**init_kwargs)

        wt_safe = model_dir / "model.safetensors"
        wt_pt = model_dir / "model.pt"
        if wt_safe.is_file():
            state = safetensors_load(str(wt_safe), device="cpu")
        elif wt_pt.is_file():
            state = torch.load(str(wt_pt), map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
        else:
            raise FileNotFoundError(f"未在 {model_dir} 找到 model.safetensors 或 model.pt")

        # Filter out disabled heads cleanly
        filtered = {
            k: v for k, v in state.items()
            if not k.startswith("point_head.") and not k.startswith("track_head.")
        }
        missing, _ = self.model.load_state_dict(filtered, strict=False)
        if len(missing) > 10:
            raise RuntimeError(f"VGGT checkpoint mismatch: {len(missing)} missing keys (e.g. {missing[:3]})")

        if self._device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.model.to(device=self._device, dtype=torch.float32).eval()
        # Keep aggregator in BF16/FP16 on CUDA (~2.0 GB VRAM instead of 4.0 GB!) and heads in FP32
        if self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16):
            self.model.aggregator.to(dtype=self._dtype)

    @property
    def name(self) -> str:
        return "vggt-1b"

    @property
    def device(self) -> torch.device:
        return self._device

    def _run_aggregator_kv(
        self,
        images_01: torch.Tensor,
        kv_in: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        capture_kv: bool = False,
    ) -> Tuple[List[Optional[torch.Tensor]], int, torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
        """Execute VGGT Aggregator with KV-SLAM Eq. (1) capture or Eq. (2) cached query."""
        agg = self.model.aggregator
        B, S, C_in, H, W = images_01.shape

        imgs_norm = (images_01 - agg._resnet_mean.to(images_01.dtype)) / agg._resnet_std.to(images_01.dtype)
        imgs_flat = imgs_norm.view(B * S, C_in, H, W)
        patch_tokens = agg.patch_embed(imgs_flat)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]

        # Extract zero-overhead DINOv2-ViT-L GeM descriptors per view
        descriptors = _gem_descriptor(patch_tokens.view(B, S, -1, patch_tokens.shape[-1])[0])

        # Special tokens: frame 0 uses reference token (idx=0); query or remaining frames use source token (idx=1)
        if kv_in is not None:
            cam_tok = agg.camera_token[:, 1:, ...].expand(B, S, *agg.camera_token.shape[2:]).reshape(B * S, -1, agg.camera_token.shape[-1])
            reg_tok = agg.register_token[:, 1:, ...].expand(B, S, *agg.register_token.shape[2:]).reshape(B * S, -1, agg.register_token.shape[-1])
        else:
            q_cam = agg.camera_token[:, 0:1, ...].expand(B, 1, *agg.camera_token.shape[2:])
            q_reg = agg.register_token[:, 0:1, ...].expand(B, 1, *agg.register_token.shape[2:])
            if S > 1:
                o_cam = agg.camera_token[:, 1:, ...].expand(B, S - 1, *agg.camera_token.shape[2:])
                o_reg = agg.register_token[:, 1:, ...].expand(B, S - 1, *agg.register_token.shape[2:])
                cam_tok = torch.cat([q_cam, o_cam], dim=1).reshape(B * S, -1, agg.camera_token.shape[-1])
                reg_tok = torch.cat([q_reg, o_reg], dim=1).reshape(B * S, -1, agg.register_token.shape[-1])
            else:
                cam_tok = q_cam.reshape(B * S, -1, agg.camera_token.shape[-1])
                reg_tok = q_reg.reshape(B * S, -1, agg.register_token.shape[-1])

        tokens = torch.cat([cam_tok, reg_tok, patch_tokens], dim=1)

        pos = None
        if agg.rope is not None:
            pos = agg.position_getter(B * S, H // agg.patch_size, W // agg.patch_size, device=images_01.device)
            if agg.patch_start_idx > 0:
                pos = pos + 1
                pos_special = torch.zeros(B * S, agg.patch_start_idx, 2, device=images_01.device, dtype=pos.dtype)
                pos = torch.cat([pos_special, pos], dim=1)

        _, P, C = tokens.shape
        frame_idx = 0
        global_idx = 0
        output_list: List[Optional[torch.Tensor]] = []
        saved_kv_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        cached_indices = getattr(agg, "cached_layer_indices", {4, 11, 17, agg.depth - 1})

        for _ in range(agg.aa_block_num):
            frame_inters: List[torch.Tensor] = []
            global_inters: List[torch.Tensor] = []
            for attn_type in agg.aa_order:
                if attn_type == "frame":
                    tokens = tokens.view(B * S, P, C)
                    pos_f = pos.view(B * S, P, 2) if pos is not None else None
                    for _ in range(agg.aa_block_size):
                        tokens = agg.frame_blocks[frame_idx](tokens, pos=pos_f)
                        frame_idx += 1
                        frame_inters.append(tokens.view(B, S, P, C))
                elif attn_type == "global":
                    tokens = tokens.view(B, S * P, C)
                    pos_g = pos.view(B, S * P, 2) if pos is not None else None
                    for _ in range(agg.aa_block_size):
                        layer_kv = kv_in.get(global_idx) if kv_in is not None else None
                        tokens, saved = _vggt_global_block_kv(
                            agg.global_blocks[global_idx],
                            tokens,
                            pos=pos_g,
                            kv_in=layer_kv,
                            capture_kv=capture_kv,
                        )
                        if saved is not None:
                            saved_kv_map[global_idx] = saved
                        global_idx += 1
                        global_inters.append(tokens.view(B, S, P, C))

            for i in range(len(frame_inters)):
                layer_idx = len(output_list)
                if layer_idx in cached_indices:
                    output_list.append(torch.cat([frame_inters[i], global_inters[i]], dim=-1))
                else:
                    output_list.append(None)

        return output_list, agg.patch_start_idx, descriptors, saved_kv_map

    def _decode_outputs(
        self,
        agg_tokens: List[Optional[torch.Tensor]],
        images_f32: torch.Tensor,
        patch_start_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        H, W = images_f32.shape[-2], images_f32.shape[-1]
        tokens_f32 = [t.float() if t is not None else None for t in agg_tokens]
        with torch.autocast(device_type=self._device.type, enabled=False):
            pose_enc = self.model.camera_head(tokens_f32)[-1]
            extrinsic_34, intrinsic = self._pose_encoding_to_extri_intri(pose_enc, (H, W))
            depth_raw, depth_conf_raw = self.model.depth_head(
                tokens_f32, images=images_f32, patch_start_idx=patch_start_idx
            )

            # Convert OpenCV w2c (S, 3, 4) -> homogeneous 4x4 -> c2w
            ext = extrinsic_34[0].float()  # (S, 3, 4)
            S = ext.shape[0]
            w2c = torch.eye(4, device=ext.device, dtype=torch.float32).unsqueeze(0).repeat(S, 1, 1)
            w2c[:, :3, :4] = ext
            poses_c2w = torch.linalg.inv(w2c)

            intr = intrinsic[0].float()    # (S, 3, 3)
            depth = depth_raw[0].squeeze(-1).float().clamp(min=1e-3, max=500.0)  # (S, H, W)
            conf = torch.nan_to_num(depth_conf_raw[0].float(), nan=1.0, posinf=1.0, neginf=1.0)
            # VGGT DPTHead uses conf_activation="expp1" (1 + exp(raw) >= 1):
            # (expp1(r) - 1) / expp1(r) == sigmoid(r) in (0, 1), properly filtering sky/low-conf pixels!
            conf = torch.where(
                conf.amin() < 0.0,
                torch.sigmoid(conf),
                ((conf - 1.0).clamp(min=0.0) / conf.clamp(min=1.0)).clamp(0.0, 1.0),
            )
            pointmaps = backproject_depth_to_pointmap(depth, intr)

        return poses_c2w, pointmaps, conf, intr

    @torch.no_grad()
    def build_cache(self, images_rgb_01: torch.Tensor) -> BackboneCacheResult:
        imgs_f32 = images_rgb_01.to(device=self._device, dtype=torch.float32, non_blocking=True).unsqueeze(0)
        imgs_in = imgs_f32.to(dtype=self._dtype) if (self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16)) else imgs_f32
        _, N, _, H, W = imgs_f32.shape

        with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=(self._device.type == "cuda")):
            agg_tokens, ps_idx, descriptors, kv_map = self._run_aggregator_kv(imgs_in, kv_in=None, capture_kv=True)

        poses_c2w, pointmaps, conf, intr = self._decode_outputs(agg_tokens, imgs_f32, ps_idx)
        cache = KVCache(layers=kv_map, num_ref_views=N, image_size=(H, W), extra={})
        return BackboneCacheResult(
            poses_c2w=poses_c2w,
            pointmaps=pointmaps,
            confidences=conf,
            descriptors=descriptors,
            intrinsics=intr,
            kv_cache=cache,
        )

    @torch.no_grad()
    def query_cache(self, image_rgb_01: torch.Tensor, kv_cache: KVCache) -> BackboneQueryResult:
        img = image_rgb_01.to(device=self._device, dtype=torch.float32, non_blocking=True)
        if img.ndim == 3:
            img = img.unsqueeze(0)
        imgs_f32 = img.unsqueeze(0)
        imgs_in = imgs_f32.to(dtype=self._dtype) if (self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16)) else imgs_f32

        with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=(self._device.type == "cuda")):
            agg_tokens, ps_idx, descriptors, _ = self._run_aggregator_kv(imgs_in, kv_in=kv_cache.layers, capture_kv=False)

        poses_c2w, pointmaps, conf, intr = self._decode_outputs(agg_tokens, imgs_f32, ps_idx)
        return BackboneQueryResult(
            pose_c2w=poses_c2w[0],
            pointmap=pointmaps[0],
            confidence=conf[0],
            descriptor=descriptors[0],
            intrinsic=intr[0],
        )

    @torch.no_grad()
    def infer_pair(self, img_a: torch.Tensor, img_b: torch.Tensor) -> BackboneCacheResult:
        return self.build_cache(torch.cat([img_a, img_b], dim=0))
