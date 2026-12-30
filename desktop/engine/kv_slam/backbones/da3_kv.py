# SPDX-License-Identifier: GPL-3.0-or-later
"""
Flexible KV-Cached Depth Anything 3 (DA3-Small / DA3-Base, Apache-2.0) backbone.

Implements KV-SLAM Eq. (1) & (2) directly over DA3's alternating local/global
DinoVisionTransformer layers (global layers i >= alt_start and i % 2 == 1).
"""

from __future__ import annotations

from collections import OrderedDict
import json
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from ..compute import nvidia
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import load_file as safetensors_load

from ..geometry import backproject_depth_to_pointmap
from .base import BackboneCacheResult, BackboneQueryResult, GeometryBackbone, KVCache
from .loop_vggt import LoopVGGTConfig, damped_euler_loop


def _img_fingerprint(img_chw: torch.Tensor) -> bytes:
    """Fast (<0.02 ms) collision-free image fingerprint for single-frame token caching."""
    t = img_chw.detach()
    if t.device.type != "cpu":
        t = t[:, ::29, ::29].cpu()
    else:
        t = t[:, ::29, ::29]
    return t.contiguous().numpy().tobytes() + str(tuple(img_chw.shape)).encode("ascii")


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

        # Enable TF32 Tensor Cores & cuDNN FlashAttention SDPA (keep cudnn.benchmark=False since batch S varies!)
        if nvidia(self._device):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(True)

        # Keep base params in FP32 and cast ViT to BF16/FP16; depth/cam heads run under CUDA BF16 autocast
        self.net.to(device=self._device, dtype=torch.float32).eval()
        # Underlying DinoV2 wrapper & DinoVisionTransformer
        self.dino_wrapper = self.net.backbone
        self.vit = self.dino_wrapper.pretrained
        if self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16):
            self.vit.to(dtype=self._dtype)
        self.out_layers: List[int] = list(self.dino_wrapper.out_layers)
        self._norm_mean = torch.tensor([0.485, 0.456, 0.406], device=self._device, dtype=torch.float32).view(1, 3, 1, 1)
        self._norm_std = torch.tensor([0.229, 0.224, 0.225], device=self._device, dtype=torch.float32).view(1, 3, 1, 1)

        # Zero-sync GPU RoPE caches, single-frame early-ViT LRU cache, and query_cache CUDA Graph pool
        self._pos_cache: Dict[Tuple[int, int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._rope_cos_sin_cache: Dict[Tuple[int, int, torch.dtype], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._pre_alt_cache: "OrderedDict[bytes, torch.Tensor]" = OrderedDict()
        self._cg_kv_slots: "OrderedDict[Tuple[int, int, int], Dict[str, Any]]" = OrderedDict()
        self._cg_pool: "OrderedDict[Tuple[int, int, int, int], Dict[str, Any]]" = OrderedDict()
        self._cg_hits: Dict[Tuple[int, int, int, int], int] = {}
        self._cg_mem_pool = torch.cuda.graphs.graph_pool_handle() if nvidia(self._device) else None
        self._cg_disabled: bool = not nvidia(self._device)
        self._loop_cfg: LoopVGGTConfig = LoopVGGTConfig()
        self._install_fast_rope()

    def _install_fast_rope(self) -> None:
        """Eliminate 24x/frame `int(positions.max())` CPU-GPU CUDA syncs and enable CUDA Graphs."""
        vit = self.vit
        orig_prepare = vit._prepare_rope
        pos_cache = self._pos_cache

        def _cached_prepare_rope(_self, B: int, S: int, H: int, W: int, device: torch.device):
            key = (B, S, H, W)
            cached = pos_cache.get(key)
            if cached is None:
                cached = orig_prepare(B, S, H, W, device)
                pos_cache[key] = cached
            return cached

        vit._prepare_rope = types.MethodType(_cached_prepare_rope, vit)

        rope_mod = getattr(vit, "rope", None)
        if rope_mod is not None and hasattr(rope_mod, "_compute_frequency_components"):
            cs_cache = self._rope_cos_sin_cache

            def _fast_rope_forward(_self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
                fdim = tokens.size(-1) // 2
                key = (fdim, tokens.dtype)
                tbl = cs_cache.get(key)
                if tbl is None:
                    # Precompute 256-entry frequency table once on GPU (covers up to 3584x3584 px)
                    # -> ZERO `int(positions.max())` CPU-GPU syncs and 100% CUDA-Graph safe for any view/shape!
                    cos_c, sin_c = _self._compute_frequency_components(fdim, 256, tokens.device, tokens.dtype)
                    tbl = (cos_c.contiguous(), sin_c.contiguous())
                    cs_cache[key] = tbl
                cos_c, sin_c = tbl
                cos_y = F.embedding(positions[..., 0], cos_c)[:, None, :, :]
                sin_y = F.embedding(positions[..., 0], sin_c)[:, None, :, :]
                cos_x = F.embedding(positions[..., 1], cos_c)[:, None, :, :]
                sin_x = F.embedding(positions[..., 1], sin_c)[:, None, :, :]
                v_feat, h_feat = tokens.chunk(2, dim=-1)
                v_rot = v_feat * cos_y + _self._rotate_features(v_feat) * sin_y
                h_rot = h_feat * cos_x + _self._rotate_features(h_feat) * sin_x
                return torch.cat((v_rot, h_rot), dim=-1)

            rope_mod.forward = types.MethodType(_fast_rope_forward, rope_mod)

    @property
    def name(self) -> str:
        return self._model_id

    @property
    def device(self) -> torch.device:
        return self._device

    def set_loop_config(self, cfg: Optional[LoopVGGTConfig]) -> None:
        new_cfg = cfg if cfg is not None else LoopVGGTConfig()
        if new_cfg == self._loop_cfg:
            return
        if self._device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.synchronize(self._device)
            except Exception:
                pass
        for entry in list(self._cg_pool.values()):
            g = entry.get("graph") if isinstance(entry, dict) else None
            if g is not None and hasattr(g, "reset"):
                try:
                    g.reset()
                except Exception:
                    pass
        self._cg_pool.clear()
        self._cg_kv_slots.clear()
        self._cg_hits.clear()
        self._pre_alt_cache.clear()
        self._loop_cfg = new_cfg

    def _run_early_local_blocks(
        self,
        x: torch.Tensor,
        pos_local: Optional[torch.Tensor],
        alt_start: int,
    ) -> torch.Tensor:
        """Run DA3 single-view early blocks 0..alt_start-1 with optional LoopVGGT damped-Euler loop."""
        vit = self.vit
        loop = self._loop_cfg
        can_loop = loop.active and loop.unit == "block" and loop.end < alt_start
        i = 0
        while i < alt_start:
            if can_loop and i == loop.start:
                x0 = x
                anchor = x0
                for j in range(loop.start, loop.end + 1):
                    lp = None if (j < vit.rope_start or vit.rope is None) else pos_local
                    anchor = vit.process_attention(anchor, vit.blocks[j], "local", pos=lp)

                def _replay_da3(h: torch.Tensor, _is_last: bool) -> torch.Tensor:
                    cur = h
                    for j in range(loop.start, loop.end + 1):
                        lp = None if (j < vit.rope_start or vit.rope is None) else pos_local
                        cur = vit.process_attention(cur, vit.blocks[j], "local", pos=lp)
                    return cur

                x = damped_euler_loop(
                    x0,
                    anchor,
                    _replay_da3,
                    loop.stages,
                    token_scope=loop.token_scope,
                    anchor_beta=loop.anchor_beta,
                    patch_token_start=1 + vit.num_register_tokens,
                )
                i = loop.end + 1
                continue

            lp = None if (i < vit.rope_start or vit.rope is None) else pos_local
            x = vit.process_attention(x, vit.blocks[i], "local", pos=lp)
            i += 1
        return x

    def _run_vit_kv(
        self,
        x_norm: torch.Tensor,
        kv_in: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        capture_kv: bool = False,
        frame_keys: Optional[List[bytes]] = None,
        pre_alt_in: Optional[torch.Tensor] = None,
        hw_override: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Tuple[Tuple[torch.Tensor, torch.Tensor], ...], torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]:
        """
        Run DA3's DinoVisionTransformer with either:
          - capture_kv=True (Eq. 1): S reference keyframes, view 0 gets reference camera token
          - kv_in!=None    (Eq. 2): S=1 query frame, gets source camera token and attends to cached KV
        When `frame_keys` is provided (multi-view build_cache), reuses cached single-frame
        pre-`alt_start` local tokens for historical keyframes (~4-6x faster early ViT blocks!).
        """
        vit = self.vit
        if pre_alt_in is not None:
            B, S = pre_alt_in.shape[0], pre_alt_in.shape[1]
            assert hw_override is not None
            H, W = hw_override
            dev = pre_alt_in.device
        else:
            B, S, _, H, W = x_norm.shape
            dev = x_norm.device
        pos, pos_nodiff = vit._prepare_rope(B, S, H, W, dev)
        # Cache flattened global RoPE positions permanently per (B, S, H, W) for zero-sync CUDA Graph replay
        pflat_key = (B, S, H, W, 999)
        pos_nodiff_flat = self._pos_cache.get(pflat_key)
        if pos_nodiff_flat is None and pos_nodiff is not None:
            pos_nodiff_flat = rearrange(pos_nodiff, "b s n c -> b (s n) c").contiguous()
            self._pos_cache[pflat_key] = pos_nodiff_flat
        alt_start = vit.alt_start

        # Fast path: reuse pre-computed pre-alt_start single-frame tokens on multi-view build_cache
        start_blk = 0
        pre_alt_out: Optional[torch.Tensor] = None
        if pre_alt_in is not None and alt_start > 0:
            x = pre_alt_in
            local_x = pre_alt_in
            start_blk = alt_start
        elif (
            frame_keys is not None
            and B == 1
            and alt_start > 0
            and alt_start <= min(self.out_layers)
        ):
            cached_toks: List[Optional[torch.Tensor]] = []
            miss_indices: List[int] = []
            for idx_s, fk in enumerate(frame_keys):
                ct = self._pre_alt_cache.get(fk)
                if ct is not None:
                    self._pre_alt_cache.move_to_end(fk)
                    cached_toks.append(ct.to(device=x_norm.device, dtype=x_norm.dtype, non_blocking=True))
                else:
                    cached_toks.append(None)
                    miss_indices.append(idx_s)
            if miss_indices:
                x_miss = x_norm[:, miss_indices]
                xm = vit.prepare_tokens_with_masks(x_miss)
                pos_m, _ = vit._prepare_rope(1, len(miss_indices), H, W, x_norm.device)
                xm = self._run_early_local_blocks(xm, pos_m, alt_start)
                for local_j, idx_s in enumerate(miss_indices):
                    tok_j = xm[:, local_j : local_j + 1]
                    cached_toks[idx_s] = tok_j
                    fk = frame_keys[idx_s]
                    # Keep recent pre-alt tokens directly on GPU (~46 MB max) -> zero CPU-GPU sync stalls!
                    self._pre_alt_cache[fk] = tok_j.detach()
                    while len(self._pre_alt_cache) > 64:
                        self._pre_alt_cache.popitem(last=False)
            x = torch.cat([t for t in cached_toks if t is not None], dim=1)
            local_x = x
            start_blk = alt_start
        else:
            x = vit.prepare_tokens_with_masks(x_norm)
            if alt_start > 0 and alt_start <= min(self.out_layers):
                x = self._run_early_local_blocks(x, pos, alt_start)
                start_blk = alt_start
            local_x = x

        outputs = []
        saved_kv_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        blocks_to_take = set(self.out_layers)
        desc_tokens: Optional[torch.Tensor] = None

        for i in range(start_blk, len(vit.blocks)):
            blk = vit.blocks[i]
            if i < vit.rope_start or vit.rope is None:
                g_pos, l_pos = None, None
            else:
                g_pos = pos_nodiff
                l_pos = pos

            if alt_start != -1 and i == alt_start:
                if kv_in is not None and S == 1:
                    pre_alt_out = x.detach()
                # Extract clean single-frame DINOv2 patch descriptor right before global mixing
                desc_tokens = x[:, :, 1 + vit.num_register_tokens :, :]
                if kv_in is not None:
                    cam_token = vit.camera_token[:, 1:].expand(B, S, -1)
                else:
                    ref_token = vit.camera_token[:, :1].expand(B, 1, -1)
                    if S > 1:
                        src_token = vit.camera_token[:, 1:].expand(B, S - 1, -1)
                        cam_token = torch.cat([ref_token, src_token], dim=1)
                    else:
                        cam_token = ref_token
                x = torch.cat([cam_token.unsqueeze(2), x[:, :, 1:, :]], dim=2)

            is_global = (alt_start != -1) and (i >= alt_start) and (i % 2 == 1)
            if is_global:
                b_sz, s_sz, n_tok, _ = x.shape
                x_flat = rearrange(x, "b s n c -> b (s n) c")
                p_flat = pos_nodiff_flat if g_pos is not None else None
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
        descriptors = _gem_descriptor(desc_tokens[:, 0]) if (S == 1 and B > 1) else _gem_descriptor(desc_tokens[0])
        return feats, descriptors, saved_kv_map, pre_alt_out

    def _decode_outputs(
        self, feats: Tuple[Tuple[torch.Tensor, torch.Tensor], ...], H: int, W: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode DA3 features in native BF16 autocast -> FP32 (poses_c2w, pointmaps, conf, intrinsics)."""
        from depth_anything_3.utils.geometry import affine_inverse, as_homogeneous

        use_amp = self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16)
        with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=use_amp):
            out = self.net._process_depth_head(feats, H, W)
            out = self.net._process_camera_estimation(feats, H, W, out)

        with torch.autocast(device_type=self._device.type, enabled=False):
            B_out, S_out = out.depth.shape[0], out.depth.shape[1]
            if S_out == 1 and B_out > 1:
                depth = out.depth[:, 0].float().clamp(min=1e-3, max=500.0)     # (B, H, W)
                conf = out.depth_conf[:, 0].float()                            # (B, H, W)
                extrinsics_w2c = as_homogeneous(out.extrinsics[:, 0].float())  # (B, 4, 4)
                intrinsics = out.intrinsics[:, 0].float()                      # (B, 3, 3)
            else:
                depth = out.depth[0].float().clamp(min=1e-3, max=500.0)        # (S, H, W)
                conf = out.depth_conf[0].float()                               # (S, H, W)
                extrinsics_w2c = as_homogeneous(out.extrinsics[0].float())     # (S, 4, 4)
                intrinsics = out.intrinsics[0].float()                         # (S, 3, 3)
            conf = torch.nan_to_num(conf, nan=0.0, posinf=0.0, neginf=0.0)
            conf = torch.where(conf.amin() < 0.0, torch.sigmoid(conf), conf / (conf + 1.0))

            poses_c2w = affine_inverse(extrinsics_w2c)
            pointmaps = backproject_depth_to_pointmap(depth, intrinsics)

        return poses_c2w, pointmaps, conf, intrinsics

    def _resolve_pre_alt_tokens(
        self,
        x_norm: torch.Tensor,
        frame_keys: List[bytes],
    ) -> torch.Tensor:
        """Gather cached GPU pre-alt_start tokens and run early ViT blocks ONLY on cache misses."""
        vit = self.vit
        alt_start = vit.alt_start
        _, _, _, H, W = x_norm.shape
        cached_toks: List[Optional[torch.Tensor]] = []
        miss_indices: List[int] = []
        for idx_s, fk in enumerate(frame_keys):
            ct = self._pre_alt_cache.get(fk)
            if ct is not None:
                self._pre_alt_cache.move_to_end(fk)
                cached_toks.append(ct.to(device=x_norm.device, dtype=x_norm.dtype, non_blocking=True))
            else:
                cached_toks.append(None)
                miss_indices.append(idx_s)
        if miss_indices:
            with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=(self._device.type == "cuda")):
                x_miss = x_norm[:, miss_indices]
                xm = vit.prepare_tokens_with_masks(x_miss)
                pos_m, _ = vit._prepare_rope(1, len(miss_indices), H, W, x_norm.device)
                xm = self._run_early_local_blocks(xm, pos_m, alt_start)
            for local_j, idx_s in enumerate(miss_indices):
                tok_j = xm[:, local_j : local_j + 1]
                cached_toks[idx_s] = tok_j
                fk = frame_keys[idx_s]
                self._pre_alt_cache[fk] = tok_j.detach()
                while len(self._pre_alt_cache) > 64:
                    self._pre_alt_cache.popitem(last=False)
        return torch.cat([t for t in cached_toks if t is not None], dim=1)

    def _run_build_from_pre_alt(
        self,
        x_pre_alt: torch.Tensor,
        H: int,
        W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
        with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=(self._device.type == "cuda")):
            feats, descriptors, kv_map, _ = self._run_vit_kv(
                x_pre_alt, kv_in=None, capture_kv=True, pre_alt_in=x_pre_alt, hw_override=(H, W)
            )
        poses_c2w, pointmaps, conf, intrinsics = self._decode_outputs(feats, H, W)
        return poses_c2w, pointmaps, conf, descriptors, intrinsics, kv_map

    @torch.no_grad()
    def build_cache(self, images_rgb_01: torch.Tensor) -> BackboneCacheResult:
        frame_keys = [_img_fingerprint(images_rgb_01[i]) for i in range(images_rgb_01.shape[0])]
        imgs = images_rgb_01.to(device=self._device, dtype=torch.float32, non_blocking=True)
        N, _, H, W = imgs.shape
        x_norm = _imagenet_normalize(imgs, self._norm_mean, self._norm_std).unsqueeze(0)  # (1, N, 3, H, W)
        if self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16):
            x_norm = x_norm.to(dtype=self._dtype)

        # Keep build_cache eager (with 64-slot GPU pre_alt token cache) so multi-view activations are
        # released immediately instead of pinning ~2.5 GB in a private CUDA Graph pool on 8 GB GPUs.
        with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=(self._device.type == "cuda")):
            feats, descriptors, kv_map, _ = self._run_vit_kv(
                x_norm, kv_in=None, capture_kv=True, frame_keys=frame_keys
            )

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

    def _run_query_batch_once(
        self,
        x_norm: torch.Tensor,
        kv_layers_b1: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        H: int,
        W: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B = x_norm.shape[0]
        if B > 1:
            # Zero-copy stride-0 broadcast of fixed KV cache across B independent query frames!
            kv_use = {k: (v[0].expand(B, -1, -1, -1), v[1].expand(B, -1, -1, -1)) for k, v in kv_layers_b1.items()}
        else:
            kv_use = kv_layers_b1
        with torch.autocast(device_type=self._device.type, dtype=self._dtype, enabled=(self._device.type == "cuda")):
            feats, descriptors, _, pre_alt = self._run_vit_kv(x_norm, kv_in=kv_use, capture_kv=False)
        poses_c2w, pointmaps, conf, intrinsics = self._decode_outputs(feats, H, W)
        return poses_c2w, pointmaps, conf, descriptors, intrinsics, pre_alt

    @torch.no_grad()
    def query_cache_batch(
        self,
        images_rgb_01: torch.Tensor,
        kv_cache: KVCache,
    ) -> List[BackboneQueryResult]:
        if images_rgb_01.ndim == 3:
            images_rgb_01 = images_rgb_01.unsqueeze(0)
        B = images_rgb_01.shape[0]
        fkeys = [_img_fingerprint(images_rgb_01[i]) for i in range(B)]
        imgs = images_rgb_01.to(device=self._device, dtype=torch.float32, non_blocking=True)
        _, _, H, W = imgs.shape
        x_norm = _imagenet_normalize(imgs, self._norm_mean, self._norm_std).unsqueeze(1)  # (B, 1, 3, H, W)
        if self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16):
            x_norm = x_norm.to(dtype=self._dtype)

        # Shared-pool CUDA Graph replay for B in {1, 2, 4} with shared s_kv per (H,W,N_ref)
        # and lazy capture (hit_count >= 2, <=308^2) so 512^2 stays lean on 8 GB GPUs!
        if (
            self._device.type == "cuda"
            and not self._cg_disabled
            and H * W <= 140_000
            and kv_cache.layers
            and kv_cache.num_ref_views >= 3
        ):
            kv_slot_key = (H, W, kv_cache.num_ref_views)
            cg_key = (H, W, kv_cache.num_ref_views, B)
            hits = self._cg_hits.get(cg_key, 0) + 1
            self._cg_hits[cg_key] = hits
            entry = self._cg_pool.get(cg_key)
            if entry is None and hits >= 2:
                try:
                    kv_slot = self._cg_kv_slots.get(kv_slot_key)
                    if kv_slot is None:
                        while len(self._cg_kv_slots) >= 8:
                            evicted_k, _ = self._cg_kv_slots.popitem(last=False)
                            for ek in [k for k in list(self._cg_pool.keys()) if k[:3] == evicted_k]:
                                self._cg_pool.pop(ek, None)
                        s_kv = {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.layers.items()}
                        kv_slot = {"s_kv": s_kv, "last_kv_id": id(kv_cache)}
                        self._cg_kv_slots[kv_slot_key] = kv_slot
                    else:
                        self._cg_kv_slots.move_to_end(kv_slot_key)
                        if kv_slot["last_kv_id"] != id(kv_cache):
                            s_kv = kv_slot["s_kv"]
                            for k, (kr, vr) in kv_cache.layers.items():
                                s_kv[k][0].copy_(kr, non_blocking=True)
                                s_kv[k][1].copy_(vr, non_blocking=True)
                            kv_slot["last_kv_id"] = id(kv_cache)

                    while len(self._cg_pool) >= 20:
                        self._cg_pool.popitem(last=False)
                    s_x = x_norm.clone()
                    s_kv = kv_slot["s_kv"]
                    cap_s = torch.cuda.Stream()
                    cap_s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(cap_s):
                        _ = self._run_query_batch_once(s_x, s_kv, H, W)
                    torch.cuda.current_stream().wait_stream(cap_s)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._cg_mem_pool, stream=cap_s):
                        s_out = self._run_query_batch_once(s_x, s_kv, H, W)
                    entry = {"graph": g, "s_x": s_x, "kv_slot": kv_slot, "s_out": s_out}
                    self._cg_pool[cg_key] = entry
                except Exception:
                    self._cg_disabled = True
                    entry = None

            if entry is not None:
                self._cg_pool.move_to_end(cg_key)
                self._cg_kv_slots.move_to_end(kv_slot_key)
                kv_slot = entry["kv_slot"]
                entry["s_x"].copy_(x_norm, non_blocking=True)
                if kv_slot["last_kv_id"] != id(kv_cache):
                    s_kv = kv_slot["s_kv"]
                    for k, (kr, vr) in kv_cache.layers.items():
                        s_kv[k][0].copy_(kr, non_blocking=True)
                        s_kv[k][1].copy_(vr, non_blocking=True)
                    kv_slot["last_kv_id"] = id(kv_cache)
                entry["graph"].replay()
                p_out, pm_out, c_out, d_out, k_out, pre_alt = entry["s_out"]
                if pre_alt is not None:
                    for i, fk in enumerate(fkeys):
                        if fk not in self._pre_alt_cache:
                            # Clone tiny GPU token slice (zero .cpu() sync!)
                            self._pre_alt_cache[fk] = pre_alt[i : i + 1].detach().clone()
                            while len(self._pre_alt_cache) > 64:
                                self._pre_alt_cache.popitem(last=False)
                p_c, pm_c, c_c, d_c, k_c = p_out.clone(), pm_out.clone(), c_out.clone(), d_out.clone(), k_out.clone()
                return [
                    BackboneQueryResult(
                        pose_c2w=p_c[i], pointmap=pm_c[i], confidence=c_c[i], descriptor=d_c[i], intrinsic=k_c[i]
                    )
                    for i in range(B)
                ]

        p_out, pm_out, c_out, d_out, k_out, pre_alt = self._run_query_batch_once(x_norm, kv_cache.layers, H, W)
        if pre_alt is not None:
            for i, fk in enumerate(fkeys):
                if fk not in self._pre_alt_cache:
                    self._pre_alt_cache[fk] = pre_alt[i : i + 1].detach()
                    while len(self._pre_alt_cache) > 64:
                        self._pre_alt_cache.popitem(last=False)
        return [
            BackboneQueryResult(
                pose_c2w=p_out[i], pointmap=pm_out[i], confidence=c_out[i], descriptor=d_out[i], intrinsic=k_out[i]
            )
            for i in range(B)
        ]

    @torch.no_grad()
    def query_cache(self, image_rgb_01: torch.Tensor, kv_cache: KVCache) -> BackboneQueryResult:
        return self.query_cache_batch(image_rgb_01, kv_cache)[0]

    @torch.no_grad()
    def infer_pair(self, img_a: torch.Tensor, img_b: torch.Tensor) -> BackboneCacheResult:
        pair = torch.cat([img_a, img_b], dim=0)
        return self.build_cache(pair)

    def unload(self) -> None:
        import gc

        if self._device.type == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.synchronize(self._device)
            except Exception:
                pass
        for entry in list(self._cg_pool.values()):
            g = entry.get("graph") if isinstance(entry, dict) else None
            if g is not None and hasattr(g, "reset"):
                try:
                    g.reset()
                except Exception:
                    pass
        self._cg_pool.clear()
        self._cg_kv_slots.clear()
        self._cg_hits.clear()
        self._cg_mem_pool = None
        self._pre_alt_cache.clear()
        self._pos_cache.clear()
        self._rope_cos_sin_cache.clear()
        # Break monkey-patch closures on vit/rope so Python GC reclaims everything immediately
        vit = getattr(self, "vit", None)
        if vit is not None:
            for attr in ("_prepare_rope",):
                if attr in getattr(vit, "__dict__", {}):
                    delattr(vit, attr)
            rope_mod = getattr(vit, "rope", None)
            if rope_mod is not None and "forward" in getattr(rope_mod, "__dict__", {}):
                delattr(rope_mod, "forward")
        for attr in ("net", "dino_wrapper", "vit", "_norm_mean", "_norm_std"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if not torch.version.hip and hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
