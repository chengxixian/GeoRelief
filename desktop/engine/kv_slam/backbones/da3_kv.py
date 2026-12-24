# SPDX-License-Identifier: GPL-3.0-or-later
"""
Flexible KV-Cached Depth Anything 3 (DA3-Small / DA3-Base, Apache-2.0) backbone.

Implements KV-SLAM Eq. (1) & (2) directly over DA3's alternating local/global
DinoVisionTransformer layers (global layers i >= alt_start and i % 2 == 1).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import load_file as safetensors_load

from ..geometry import backproject_depth_to_pointmap
from .base import BackboneCacheResult, BackboneQueryResult, GeometryBackbone, KVCache


def _imagenet_normalize(
    imgs_01: torch.Tensor,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mean is None:
        mean = torch.tensor([0.485, 0.456, 0.406], device=imgs_01.device, dtype=imgs_01.dtype).view(1, 3, 1, 1)
    if std is None:
        std = torch.tensor([0.229, 0.224, 0.225], device=imgs_01.device, dtype=imgs_01.dtype).view(1, 3, 1, 1)
    return (imgs_01 - mean) / std


def _gem_descriptor(patch_tokens: torch.Tensor, p: float = 3.0) -> torch.Tensor:
    """Compute L2-normalized Generalized Mean (GeM) descriptor from DINOv2 patch tokens (S, N_p, C)."""
    x = patch_tokens.float().clamp(min=-10.0, max=10.0)
    # Signed power pooling preserves negative activations cleanly
    gem = (x.abs().clamp(min=1e-6).pow(p) * x.sign()).mean(dim=1)
    gem = gem.abs().clamp(min=1e-6).pow(1.0 / p) * gem.sign()
    return F.normalize(gem, dim=-1)


def _da3_attn_with_kv(
    attn_mod: nn.Module,
    x: torch.Tensor,
    pos: Optional[torch.Tensor],
    kv_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    capture_kv: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """
    Execute DA3 Attention block with optional KV caching:
      - capture_kv=True  (Eq. 1): full bidirectional self-attention, returning cached post-RoPE (k, v)
      - kv_in != None    (Eq. 2): incoming frame attends to [K_cached, k_t] and [V_cached, v_t]
    """
    B, N, C = x.shape
    num_heads = attn_mod.num_heads
    qkv = attn_mod.qkv(x).reshape(B, N, 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    q, k = attn_mod.q_norm(q), attn_mod.k_norm(k)
    if attn_mod.rope is not None and pos is not None:
        q = attn_mod.rope(q, pos)
        k = attn_mod.rope(k, pos)

    saved_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    if capture_kv:
        saved_kv = (k.detach(), v.detach())

    if kv_in is not None:
        k_ref, v_ref = kv_in
        k_all = torch.cat([k_ref.to(dtype=k.dtype), k], dim=2)
        v_all = torch.cat([v_ref.to(dtype=v.dtype), v], dim=2)
        out = F.scaled_dot_product_attention(q, k_all, v_all, dropout_p=0.0)
    else:
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)

    out = out.transpose(1, 2).reshape(B, N, C)
    out = attn_mod.proj(out)
    out = attn_mod.proj_drop(out)
    return out, saved_kv


def _da3_block_with_kv(
    blk: nn.Module,
    x: torch.Tensor,
    pos: Optional[torch.Tensor],
    kv_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    capture_kv: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    attn_out, saved_kv = _da3_attn_with_kv(
        blk.attn, blk.norm1(x), pos=pos, kv_in=kv_in, capture_kv=capture_kv
    )
    x = x + blk.ls1(attn_out)
    x = x + blk.ls2(blk.mlp(blk.norm2(x)))
    return x, saved_kv


class DA3KVBackbone(GeometryBackbone):
    """Depth Anything 3 (DA3-Small / DA3-Base) with native KV-SLAM flexible KV caching."""

    def __init__(
        self,
        model_id: str,
        model_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._dtype = dtype

        from depth_anything_3.cfg import create_object
        from omegaconf import OmegaConf

        cfg_path = model_dir / "config.json"
        wt_path = model_dir / "model.safetensors"
        with open(cfg_path, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)

        model_cfg = raw_cfg["config"] if "config" in raw_cfg else raw_cfg
        self.net = create_object(OmegaConf.create(model_cfg))

        state = safetensors_load(str(wt_path), device="cpu")
        # Strip optional "model." prefix used in HuggingFace safetensors
        cleaned = {}
        for k, v in state.items():
            cleaned[k[6:] if k.startswith("model.") else k] = v
        missing, unexpected = self.net.load_state_dict(cleaned, strict=False)
        if len(missing) > 10:
            raise RuntimeError(f"DA3 checkpoint mismatch: {len(missing)} missing keys (e.g. {missing[:3]})")

        # Enable TF32 Tensor Cores & cuDNN FlashAttention SDPA on Ampere/Ada+ GPUs (zero accuracy loss)
        if self._device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(True)

        # Keep DualDPT/cam_dec in FP32 to avoid internal dtype mismatches,
        # and cast ViT directly to BF16/FP16 on CUDA to eliminate per-call weight casting overhead!
        self.net.to(device=self._device, dtype=torch.float32).eval()
        # Underlying DinoV2 wrapper & DinoVisionTransformer
        self.dino_wrapper = self.net.backbone
        self.vit = self.dino_wrapper.pretrained
        if self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16):
            self.vit.to(dtype=self._dtype)
        self.out_layers: List[int] = list(self.dino_wrapper.out_layers)
        self._norm_mean = torch.tensor([0.485, 0.456, 0.406], device=self._device, dtype=torch.float32).view(1, 3, 1, 1)
        self._norm_std = torch.tensor([0.229, 0.224, 0.225], device=self._device, dtype=torch.float32).view(1, 3, 1, 1)

    @property
    def name(self) -> str:
        return self._model_id

    @property
    def device(self) -> torch.device:
        return self._device

    def _run_vit_kv(
        self,
        x_norm: torch.Tensor,
        kv_in: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        capture_kv: bool = False,
    ) -> Tuple[Tuple[Tuple[torch.Tensor, torch.Tensor], ...], torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Run DA3's DinoVisionTransformer with either:
          - capture_kv=True (Eq. 1): S reference keyframes, view 0 gets reference camera token
          - kv_in!=None    (Eq. 2): S=1 query frame, gets source camera token and attends to cached KV
        """
        vit = self.vit
        B, S, _, H, W = x_norm.shape
        x = vit.prepare_tokens_with_masks(x_norm)
        pos, pos_nodiff = vit._prepare_rope(B, S, H, W, x.device)

        outputs = []
        saved_kv_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        blocks_to_take = set(self.out_layers)
        desc_tokens: Optional[torch.Tensor] = None
        local_x = x

        for i, blk in enumerate(vit.blocks):
            if i < vit.rope_start or vit.rope is None:
                g_pos, l_pos = None, None
            else:
                g_pos = pos_nodiff
                l_pos = pos

            if vit.alt_start != -1 and i == vit.alt_start:
                # Extract clean single-frame DINOv2 patch descriptor right before global mixing
                desc_tokens = x[:, :, 1 + vit.num_register_tokens :, :]
                if kv_in is not None:
                    # Query frame is a source view attending to the cached reference set
                    cam_token = vit.camera_token[:, 1:].expand(B, S, -1)
                else:
                    ref_token = vit.camera_token[:, :1].expand(B, 1, -1)
                    if S > 1:
                        src_token = vit.camera_token[:, 1:].expand(B, S - 1, -1)
                        cam_token = torch.cat([ref_token, src_token], dim=1)
                    else:
                        cam_token = ref_token
                x[:, :, 0] = cam_token

            is_global = (vit.alt_start != -1) and (i >= vit.alt_start) and (i % 2 == 1)
            if is_global:
                b_sz, s_sz, n_tok, _ = x.shape
                x_flat = rearrange(x, "b s n c -> b (s n) c")
                p_flat = rearrange(g_pos, "b s n c -> b (s n) c") if g_pos is not None else None
                layer_kv_in = kv_in.get(i) if kv_in is not None else None
                x_flat, saved_kv = _da3_block_with_kv(
                    blk, x_flat, pos=p_flat, kv_in=layer_kv_in, capture_kv=capture_kv
                )
                if saved_kv is not None:
                    saved_kv_map[i] = saved_kv
                x = rearrange(x_flat, "b (s n) c -> b s n c", b=b_sz, s=s_sz)
            else:
                x = vit.process_attention(x, blk, "local", pos=l_pos)
                local_x = x

            if i in blocks_to_take:
                out_x = torch.cat([local_x, x], dim=-1) if vit.cat_token else x
                outputs.append((out_x[:, :, 0], out_x))

        camera_tokens = [out[0] for out in outputs]
        if outputs[0][1].shape[-1] == vit.embed_dim:
            norm_outputs = [vit.norm(out[1]) for out in outputs]
        else:
            norm_outputs = [
                torch.cat(
                    [out[1][..., : vit.embed_dim], vit.norm(out[1][..., vit.embed_dim :])],
                    dim=-1,
                )
                for out in outputs
            ]
        norm_outputs = [out[..., 1 + vit.num_register_tokens :, :] for out in norm_outputs]
        feats = tuple(zip(norm_outputs, camera_tokens))

        if desc_tokens is None:
            desc_tokens = x[:, :, 1 + vit.num_register_tokens :, :]
        descriptors = _gem_descriptor(desc_tokens[0])  # (S, C)
        return feats, descriptors, saved_kv_map

    def _decode_outputs(
        self, feats: Tuple[Tuple[torch.Tensor, torch.Tensor], ...], H: int, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode DA3 features -> (poses_c2w, pointmaps, confidences, intrinsics)."""
        from depth_anything_3.utils.geometry import affine_inverse, as_homogeneous

        with torch.autocast(device_type=self._device.type, enabled=False):
            feats_f32 = tuple((f.float(), c.float()) for f, c in feats)
            out = self.net._process_depth_head(feats_f32, H, W)
            out = self.net._process_camera_estimation(feats_f32, H, W, out)

            depth = out.depth[0].float().clamp(min=1e-3, max=500.0)        # (S, H, W)
            conf = out.depth_conf[0].float()                               # (S, H, W)
            # Normalize DA3 confidence smoothly without CPU-GPU sync (.item())
            conf = torch.nan_to_num(conf, nan=0.0, posinf=0.0, neginf=0.0)
            conf = torch.where(conf.amin() < 0.0, torch.sigmoid(conf), conf / (conf + 1.0))

            extrinsics_w2c = as_homogeneous(out.extrinsics[0].float())     # (S, 4, 4)
            poses_c2w = affine_inverse(extrinsics_w2c)                     # (S, 4, 4)
            intrinsics = out.intrinsics[0].float()                         # (S, 3, 3)
            pointmaps = backproject_depth_to_pointmap(depth, intrinsics)   # (S, H, W, 3)

        return poses_c2w, pointmaps, conf, intrinsics

    @torch.no_grad()
    def build_cache(self, images_rgb_01: torch.Tensor) -> BackboneCacheResult:
        imgs = images_rgb_01.to(device=self._device, dtype=torch.float32, non_blocking=True)
        N, _, H, W = imgs.shape
        x_norm = _imagenet_normalize(imgs, self._norm_mean, self._norm_std).unsqueeze(0)  # (1, N, 3, H, W)
        if self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16):
            x_norm = x_norm.to(dtype=self._dtype)

        with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=(self._device.type == "cuda")):
            feats, descriptors, kv_map = self._run_vit_kv(x_norm, kv_in=None, capture_kv=True)

        poses_c2w, pointmaps, conf, intrinsics = self._decode_outputs(feats, H, W)
        cache = KVCache(layers=kv_map, num_ref_views=N, image_size=(H, W), extra={})
        return BackboneCacheResult(
            poses_c2w=poses_c2w,
            pointmaps=pointmaps,
            confidences=conf,
            descriptors=descriptors,
            intrinsics=intrinsics,
            kv_cache=cache,
        )

    @torch.no_grad()
    def query_cache(self, image_rgb_01: torch.Tensor, kv_cache: KVCache) -> BackboneQueryResult:
        img = image_rgb_01.to(device=self._device, dtype=torch.float32, non_blocking=True)
        if img.ndim == 3:
            img = img.unsqueeze(0)
        _, _, H, W = img.shape
        x_norm = _imagenet_normalize(img, self._norm_mean, self._norm_std).unsqueeze(0)  # (1, 1, 3, H, W)
        if self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16):
            x_norm = x_norm.to(dtype=self._dtype)

        with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=(self._device.type == "cuda")):
            feats, descriptors, _ = self._run_vit_kv(x_norm, kv_in=kv_cache.layers, capture_kv=False)

        poses_c2w, pointmaps, conf, intrinsics = self._decode_outputs(feats, H, W)
        return BackboneQueryResult(
            pose_c2w=poses_c2w[0],
            pointmap=pointmaps[0],
            confidence=conf[0],
            descriptor=descriptors[0],
            intrinsic=intrinsics[0],
        )

    @torch.no_grad()
    def infer_pair(self, img_a: torch.Tensor, img_b: torch.Tensor) -> BackboneCacheResult:
        pair = torch.cat([img_a, img_b], dim=0)
        return self.build_cache(pair)
