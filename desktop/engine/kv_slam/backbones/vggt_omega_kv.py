# SPDX-License-Identifier: GPL-3.0-or-later
"""
Optional user-downloaded VGGT-Omega (VGGT-Ω, FAIR Noncommercial Research License v1)
backbone with native flexible KV caching over all 24 inter-frame blocks
(19 global attention layers + 5 register attention layers) and CameraHead KV caching.

Not bundled in GeoRelief GPL-3.0 releases; dynamically imports the user-installed
`vggt_omega` package (`facebookresearch/vggt-omega`) and loads user-downloaded
weights only after explicit license consent.

Key Architecture & 8 GB GPU Optimizations:
  - Uses VGGT-Omega's native `patch_size = 16` (~21-24% fewer tokens than patch_size=14).
  - Supports both `"global"` (all tokens) and `"register"` (compact 17 camera+register
    tokens only, block indices [2, 6, 9, 14, 20]) inter-frame KV caching with zero RoPE
    overhead on inter-frame blocks.
  - Saves `ref_cam_reg_tokens` (1, N, 17, 2048) in `cache.extra` so `CameraHead` mixes
    query tokens with cached reference camera+register tokens cleanly (1-pass trunk).
  - Auto-enables native hardware FP8 (`float8_e4m3fn` via `torch._scaled_mm`) on
    SM >= 8.9 GPUs (RTX 40/50 series) across `aggregator` and `camera_head` Linears
    (preserving `LinearKMaskedBias` exactly), cutting model weights to ~1.2 GB VRAM.
  - Runs `DenseHead` in native BF16 with cached sinusoidal UV pos_embed (chunk_size=1),
    converting only the final logits to FP32 before `torch.exp`.
"""

from __future__ import annotations

from collections import OrderedDict
import os
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from ..compute import nvidia
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import backproject_depth_to_pointmap
from .base import BackboneCacheResult, BackboneQueryResult, GeometryBackbone, KVCache
from .da3_kv import _gem_descriptor, _img_fingerprint
from .loop_vggt import LoopVGGTConfig, damped_euler_loop
from .vggt_kv import (
    FP8Linear,
    _cast_non_fp8_to_dtype,
    _quantize_linears_fp8_cpu,
    _supports_hardware_fp8,
)


def _se3_inv_c2w_from_w2c(ext_34: torch.Tensor) -> torch.Tensor:
    """Closed-form SE(3) inverse converting OpenCV w2c (S, 3, 4) -> c2w (S, 4, 4)."""
    S = ext_34.shape[0]
    R = ext_34[:, :3, :3]
    t = ext_34[:, :3, 3:4]
    R_t = R.transpose(-1, -2)
    c2w = torch.eye(4, device=ext_34.device, dtype=torch.float32).unsqueeze(0).repeat(S, 1, 1)
    c2w[:, :3, :3] = R_t
    c2w[:, :3, 3] = -(R_t @ t).squeeze(-1)
    return c2w


def _omega_inter_frame_block_kv(
    blk: nn.Module,
    x: torch.Tensor,
    kv_in: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    capture_kv: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    """Run VGGT-Omega SelfAttentionBlock (rope=None) with KV caching (Eq. 1 & 2)."""
    attn = blk.attn
    x_norm = blk.norm1(x)
    B, N, C = x_norm.shape
    num_heads = attn.num_heads
    head_dim = C // num_heads

    qkv = attn.qkv(x_norm).reshape(B, N, 3, num_heads, head_dim)
    q, k, v = torch.unbind(qkv, 2)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if getattr(attn, "use_qk_norm", False):
        q = attn.q_norm(q)
        k = attn.k_norm(k)

    saved_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = (k.detach(), v.detach()) if capture_kv else None
    if kv_in is not None:
        k_ref, v_ref = kv_in
        if k_ref.dtype != k.dtype:
            k_ref = k_ref.to(dtype=k.dtype)
            v_ref = v_ref.to(dtype=v.dtype)
        k_all = torch.cat([k_ref, k], dim=2)
        v_all = torch.cat([v_ref, v], dim=2)
        out = F.scaled_dot_product_attention(q, k_all, v_all, dropout_p=0.0)
    else:
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)

    out = out.transpose(1, 2).reshape(B, N, C)
    out = attn.proj(out)
    x = x + blk.ls1(out)
    x = x + blk.ls2(blk.mlp(blk.norm2(x)))
    return x, saved_kv


def _cast_non_fp8_keep_rope_fp32(module: nn.Module, dtype: torch.dtype) -> None:
    """Cast non-FP8 parameters/buffers to `dtype`, preserving RoPE period buffers in float32."""
    for mod in module.modules():
        if isinstance(mod, FP8Linear):
            continue
        cls_name = type(mod).__name__
        if "Rope" in cls_name:
            continue
        for param in mod._parameters.values():
            if param is not None and param.is_floating_point():
                param.data = param.data.to(dtype=dtype)
        for buf_name, buf in mod._buffers.items():
            if buf is not None and buf.is_floating_point():
                mod._buffers[buf_name] = buf.to(dtype=dtype)


class VGGTOmegaKVBackbone(GeometryBackbone):
    """VGGT-Omega (Meta AI & Oxford VGG) with native Register+Global KV-Cache & hardware FP8."""

    def __init__(self, model_dir: Path, device: torch.device, dtype: torch.dtype) -> None:
        self._device = device
        self._dtype = dtype
        self._use_lowp = (self._device.type == "cuda" and self._dtype in (torch.bfloat16, torch.float16))
        self._frame_rope_cache: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._dense_pos_cache: Dict[Tuple[int, int, int, int, int, torch.dtype], torch.Tensor] = {}
        self._fp8_layers: List[FP8Linear] = []
        self._build_count: int = 0
        self._patch_cache: "OrderedDict[bytes, torch.Tensor]" = OrderedDict()
        self._cg_kv_slots: "OrderedDict[Tuple[int, int, int], Dict[str, Any]]" = OrderedDict()
        self._cg_pool: "OrderedDict[Tuple[int, int, int, int], Dict[str, Any]]" = OrderedDict()
        self._cg_hits: Dict[Tuple[int, int, int, int], int] = {}
        self._cg_mem_pool = torch.cuda.graphs.graph_pool_handle() if nvidia(self._device) else None
        self._cg_disabled: bool = not nvidia(self._device)
        self._loop_cfg: LoopVGGTConfig = LoopVGGTConfig()
        self.quantization_mode: str = "float32"

        try:
            from vggt_omega.models import VGGTOmega
            from vggt_omega.models.heads.camera_head import _apply_camera_activation
            from vggt_omega.models.heads.utils import create_uv_grid, position_grid_to_embed
            from vggt_omega.utils.pose_enc import encoding_to_camera
        except ImportError as exc:
            raise ImportError(
                "未安装 VGGT-Omega 模型代码包。请在本地 Python 环境中执行：\n"
                "pip install --no-deps https://github.com/facebookresearch/vggt-omega/archive/refs/heads/main.zip\n"
                "或切换到默认内置的 Apache-2.0 Depth Anything 3 模型。"
            ) from exc

        self._apply_camera_activation = _apply_camera_activation
        self._encoding_to_camera = encoding_to_camera
        self._create_uv_grid = create_uv_grid
        self._position_grid_to_embed = position_grid_to_embed

        # Locate downloaded checkpoint (.pt or .safetensors)
        wt_path: Optional[Path] = None
        for cand in ("vggt_omega_1b_512.pt", "model.pt", "model.safetensors", "vggt_omega_1b_416_reproduce.pt"):
            p = model_dir / cand
            if p.is_file():
                wt_path = p
                break
        if wt_path is None:
            pts = sorted(model_dir.glob("*.pt")) + sorted(model_dir.glob("*.safetensors"))
            if pts:
                wt_path = pts[0]
        if wt_path is None:
            raise FileNotFoundError(f"未在 {model_dir} 找到 VGGT-Omega 权重文件 (vggt_omega_1b_512.pt)")

        if nvidia(self._device):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = False
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(True)

        use_fp8 = self._use_lowp and self._dtype == torch.bfloat16 and _supports_hardware_fp8(self._device)
        fp8_cache_path = wt_path.with_name(wt_path.stem + ".fp8_bf16_v2.pt")

        loaded_from_fp8_cache = False
        if use_fp8 and fp8_cache_path.is_file():
            try:
                # Ultra-fast cold startup (~4.5s vs 27s): build on meta device + empty FP8 shells + exact buffer restore
                fp8_payload = torch.load(str(fp8_cache_path), map_location="cpu", weights_only=True)
                if isinstance(fp8_payload, dict) and fp8_payload.get("v") == 2:
                    with torch.device("meta"):
                        self.model = VGGTOmega(
                            patch_size=16,
                            embed_dim=1024,
                            enable_camera=True,
                            enable_depth=True,
                            enable_alignment=False,
                            use_checkpoint=False,
                            autocast=False,
                        )
                    self._fp8_layers = _quantize_linears_fp8_cpu(
                        self.model.aggregator, out_dtype=torch.bfloat16, empty_shell=True
                    )
                    if self.model.camera_head is not None:
                        self._fp8_layers.extend(
                            _quantize_linears_fp8_cpu(self.model.camera_head, out_dtype=torch.bfloat16, empty_shell=True)
                        )
                    self.model.to_empty(device="cpu")
                    self.model.load_state_dict(fp8_payload["state_dict"], strict=False, assign=True)
                    # Restore ALL buffers (including persistent=False like _resnet_mean/std & RoPE periods!)
                    saved_bufs = fp8_payload.get("buffers", {})
                    for full_name, buf_val in saved_bufs.items():
                        parts = full_name.split(".")
                        mod = self.model
                        for part in parts[:-1]:
                            mod = getattr(mod, part)
                        mod._buffers[parts[-1]] = buf_val
                    del fp8_payload, saved_bufs
                    for mod in self._fp8_layers:
                        mod._has_scale = False
                    self.model.eval()
                    self.quantization_mode = "fp8_e4m3fn"
                    loaded_from_fp8_cache = True
            except Exception:
                loaded_from_fp8_cache = False

        if not loaded_from_fp8_cache:
            self.model = VGGTOmega(
                patch_size=16,
                embed_dim=1024,
                enable_camera=True,
                enable_depth=True,
                enable_alignment=False,
                use_checkpoint=False,
                autocast=False,
            )
            self.model.eval()
            if wt_path.suffix == ".safetensors":
                from safetensors.torch import load_file as safetensors_load
                state = safetensors_load(str(wt_path), device="cpu")
            else:
                state = torch.load(str(wt_path), map_location="cpu", weights_only=True)
                if isinstance(state, dict):
                    for key in ("model", "state_dict"):
                        if key in state and isinstance(state[key], dict):
                            state = state[key]
                            break

            filtered = {
                k: v for k, v in state.items()
                if not k.startswith("text_alignment_head.")
            }
            missing, _ = self.model.load_state_dict(filtered, strict=False)
            del state, filtered
            if len(missing) > 10:
                raise RuntimeError(f"VGGT-Omega checkpoint mismatch: {len(missing)} missing keys (e.g. {missing[:3]})")

            if use_fp8:
                self._fp8_layers = _quantize_linears_fp8_cpu(self.model.aggregator, out_dtype=torch.bfloat16)
                if self.model.camera_head is not None:
                    self._fp8_layers.extend(_quantize_linears_fp8_cpu(self.model.camera_head, out_dtype=torch.bfloat16))
                _cast_non_fp8_keep_rope_fp32(self.model.aggregator, torch.bfloat16)
                if self.model.camera_head is not None:
                    _cast_non_fp8_to_dtype(self.model.camera_head, torch.bfloat16)
                if self.model.dense_head is not None:
                    self.model.dense_head.to(dtype=torch.bfloat16)
                self.quantization_mode = "fp8_e4m3fn"
                try:
                    # Save state_dict + ALL buffers (incl. persistent=False) atomically for ~4s cold restarts!
                    payload = {
                        "v": 2,
                        "state_dict": self.model.state_dict(),
                        "buffers": {k: v.detach().cpu() for k, v in self.model.named_buffers() if v is not None},
                    }
                    tmp_fp8 = fp8_cache_path.with_suffix(".tmp")
                    torch.save(payload, str(tmp_fp8))
                    os.replace(str(tmp_fp8), str(fp8_cache_path))
                    # Remove legacy v1 cache if present
                    legacy_v1 = wt_path.with_name(wt_path.stem + ".fp8_bf16.pt")
                    if legacy_v1.is_file():
                        legacy_v1.unlink(missing_ok=True)
                except Exception:
                    pass
            elif self._use_lowp:
                _cast_non_fp8_keep_rope_fp32(self.model.aggregator, self._dtype)
                if self.model.camera_head is not None:
                    self.model.camera_head.to(dtype=self._dtype)
                if self.model.dense_head is not None:
                    self.model.dense_head.to(dtype=self._dtype)
                self.quantization_mode = "bfloat16" if self._dtype == torch.bfloat16 else "float16"
            else:
                self.model.to(dtype=torch.float32)
                self.quantization_mode = "float32"

        if self.model.dense_head is not None:
            self._install_cached_dense_pos_embed(self.model.dense_head)

        self.model.to(device=self._device)
        if self._device.type == "cuda":
            torch.cuda.empty_cache()

    def _install_cached_dense_pos_embed(self, dense_head: nn.Module) -> None:
        pos_cache = self._dense_pos_cache
        create_uv = self._create_uv_grid
        grid_to_embed = self._position_grid_to_embed

        def _cached_apply_pos_embed(_self, x: torch.Tensor, width: int, height: int, ratio: float = 0.1) -> torch.Tensor:
            ph, pw, ch = x.shape[-2], x.shape[-1], x.shape[1]
            key = (ph, pw, ch, width, height, x.dtype)
            pe = pos_cache.get(key)
            if pe is None:
                uv = create_uv(pw, ph, aspect_ratio=width / height, dtype=torch.float32, device=x.device)
                pe = (grid_to_embed(uv, ch) * ratio).permute(2, 0, 1)[None].to(dtype=x.dtype).contiguous()
                pos_cache[key] = pe
            return x + pe

        dense_head._apply_pos_embed = types.MethodType(_cached_apply_pos_embed, dense_head)

    def _set_fp8_calibrating(self, flag: bool) -> None:
        for mod in self._fp8_layers:
            mod._calibrating = flag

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
        self._loop_cfg = new_cfg

    @property
    def name(self) -> str:
        return "vggt-omega"

    @property
    def device(self) -> torch.device:
        return self._device

    def _get_frame_rope(self, h_patches: int, w_patches: int) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (h_patches, w_patches)
        cached = self._frame_rope_cache.get(key)
        if cached is not None:
            return cached
        rope_sin, rope_cos = self.model.aggregator.rope_embed(H=h_patches, W=w_patches)
        res = (
            rope_sin.to(device=self._device, dtype=torch.float32).contiguous(),
            rope_cos.to(device=self._device, dtype=torch.float32).contiguous(),
        )
        self._frame_rope_cache[key] = res
        return res

    def _resolve_patch_tokens(
        self,
        images_01: torch.Tensor,
        frame_keys: List[bytes],
    ) -> torch.Tensor:
        """Gather cached GPU DINOv3 patch tokens and run patch_embed ONLY on cache misses."""
        agg = self.model.aggregator
        B, S, C_in, H, W = images_01.shape
        imgs_norm = (images_01 - agg._resnet_mean.to(images_01.dtype)) / agg._resnet_std.to(images_01.dtype)
        imgs_flat = imgs_norm.view(B * S, C_in, H, W)
        cached_list: List[Optional[torch.Tensor]] = []
        miss_idx: List[int] = []
        for idx_s, fk in enumerate(frame_keys):
            ct = self._patch_cache.get(fk)
            if ct is not None:
                self._patch_cache.move_to_end(fk)
                cached_list.append(ct.to(device=images_01.device, dtype=images_01.dtype, non_blocking=True))
            else:
                cached_list.append(None)
                miss_idx.append(idx_s)
        if miss_idx:
            miss_imgs = imgs_flat[miss_idx]
            if len(miss_idx) > 3 and H * W > 140_000:
                chunks = []
                for s0 in range(0, len(miss_idx), 2):
                    oc = agg.patch_embed(miss_imgs[s0 : s0 + 2])
                    if isinstance(oc, dict):
                        oc = oc["x_norm_patchtokens"]
                    chunks.append(oc)
                miss_toks = torch.cat(chunks, dim=0)
            else:
                miss_toks = agg.patch_embed(miss_imgs)
                if isinstance(miss_toks, dict):
                    miss_toks = miss_toks["x_norm_patchtokens"]
            for loc_j, idx_s in enumerate(miss_idx):
                tok_j = miss_toks[loc_j : loc_j + 1]
                cached_list[idx_s] = tok_j
                fk = frame_keys[idx_s]
                self._patch_cache[fk] = tok_j.detach()
                while len(self._patch_cache) > 64:
                    self._patch_cache.popitem(last=False)
        return torch.cat([t for t in cached_list if t is not None], dim=0)

    def _run_aggregator_kv(
        self,
        images_01: torch.Tensor,
        kv_in: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        capture_kv: bool = False,
        frame_keys: Optional[List[bytes]] = None,
        patch_tokens_in: Optional[torch.Tensor] = None,
        shape_override: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[List[Optional[torch.Tensor]], int, torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        """Run VGGT-Omega Aggregator with native Global + Register KV-Cache & single-frame DINOv3 cache."""
        agg = self.model.aggregator
        if patch_tokens_in is not None:
            assert shape_override is not None
            B, S, H, W = shape_override
            patch_tokens = patch_tokens_in
        else:
            B, S, C_in, H, W = images_01.shape
            if frame_keys is not None and B == 1:
                patch_tokens = self._resolve_patch_tokens(images_01, frame_keys)
            else:
                imgs_norm = (images_01 - agg._resnet_mean.to(images_01.dtype)) / agg._resnet_std.to(images_01.dtype)
                imgs_flat = imgs_norm.view(B * S, C_in, H, W)
                if B * S > 3 and H * W > 140_000:
                    pe_chunks = []
                    for s0 in range(0, B * S, 2):
                        out_c = agg.patch_embed(imgs_flat[s0 : s0 + 2])
                        if isinstance(out_c, dict):
                            out_c = out_c["x_norm_patchtokens"]
                        pe_chunks.append(out_c)
                    patch_tokens = torch.cat(pe_chunks, dim=0)
                else:
                    patch_tokens = agg.patch_embed(imgs_flat)
                    if isinstance(patch_tokens, dict):
                        patch_tokens = patch_tokens["x_norm_patchtokens"]

        # Extract zero-overhead DINOv3-ViT-L GeM descriptors per view
        pt_view = patch_tokens.view(B, S, -1, patch_tokens.shape[-1])
        descriptors = _gem_descriptor(pt_view[:, 0]) if (S == 1 and B > 1) else _gem_descriptor(pt_view[0])

        # Special tokens: frame 0 uses reference token (idx=0); query or remaining frames use source token (idx=1)
        if kv_in is not None:
            cam_tok = agg.camera_token[:, 1:].expand(B, S, *agg.camera_token.shape[2:]).reshape(B * S, -1, agg.camera_token.shape[-1])
            reg_tok = agg.register_token[:, 1:].expand(B, S, *agg.register_token.shape[2:]).reshape(B * S, -1, agg.register_token.shape[-1])
        else:
            q_cam = agg.camera_token[:, 0:1].expand(B, 1, *agg.camera_token.shape[2:])
            q_reg = agg.register_token[:, 0:1].expand(B, 1, *agg.register_token.shape[2:])
            if S > 1:
                o_cam = agg.camera_token[:, 1:].expand(B, S - 1, *agg.camera_token.shape[2:])
                o_reg = agg.register_token[:, 1:].expand(B, S - 1, *agg.register_token.shape[2:])
                cam_tok = torch.cat([q_cam, o_cam], dim=1).reshape(B * S, -1, agg.camera_token.shape[-1])
                reg_tok = torch.cat([q_reg, o_reg], dim=1).reshape(B * S, -1, agg.register_token.shape[-1])
            else:
                cam_tok = q_cam.reshape(B * S, -1, agg.camera_token.shape[-1])
                reg_tok = q_reg.reshape(B * S, -1, agg.register_token.shape[-1])

        tokens = torch.cat([cam_tok, reg_tok, patch_tokens], dim=1)
        _, P, C = tokens.shape
        patch_start = agg.patch_token_start
        frame_rope = self._get_frame_rope(H // agg.patch_size, W // agg.patch_size)

        outputs: List[Optional[torch.Tensor]] = []
        saved_kv_map: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        cached_indices = set(agg.cached_layer_indices)
        loop = self._loop_cfg
        can_loop = (
            loop.active
            and loop.end < agg.depth
            and not cached_indices.intersection(range(loop.start, loop.end + 1))
        )

        def _run_omega_pair(tok_in: torch.Tensor, b_idx: int, do_capture: bool) -> Tuple[torch.Tensor, torch.Tensor]:
            # 1. Intra-frame attention (with DINOv3 RoPE)
            tokens_f = agg.frame_blocks[b_idx](tok_in.reshape(B * S, P, C), frame_rope)
            frame_tokens = tokens_f.view(B, S, P, C)

            # 2. Inter-frame attention (Global OR Register Attention, rope=None) with KV-Cache
            attn_type = agg.inter_frame_attention_types[b_idx]
            layer_kv = kv_in.get(b_idx) if kv_in is not None else None
            if attn_type == "global":
                tokens_g, saved = _omega_inter_frame_block_kv(
                    agg.inter_frame_blocks[b_idx],
                    frame_tokens.reshape(B, S * P, C),
                    kv_in=layer_kv,
                    capture_kv=do_capture,
                )
                tok_out = tokens_g.view(B, S, P, C)
            else:
                cam_reg = frame_tokens[:, :, :patch_start].reshape(B, S * patch_start, C)
                p_toks = frame_tokens[:, :, patch_start:]
                cam_reg, saved = _omega_inter_frame_block_kv(
                    agg.inter_frame_blocks[b_idx],
                    cam_reg,
                    kv_in=layer_kv,
                    capture_kv=do_capture,
                )
                tok_out = torch.cat([cam_reg.view(B, S, patch_start, C), p_toks], dim=2)

            if saved is not None:
                saved_kv_map[b_idx] = saved
            return frame_tokens, tok_out

        blk_idx = 0
        while blk_idx < agg.depth:
            if can_loop and blk_idx == loop.start:
                x0 = tokens.view(B, S, P, C)
                anchor = x0
                for p_i in range(loop.start, loop.end + 1):
                    _, anchor = _run_omega_pair(anchor, p_i, do_capture=False)

                def _replay_omega(h: torch.Tensor, is_last: bool) -> torch.Tensor:
                    cur = h
                    for p_i in range(loop.start, loop.end + 1):
                        _, cur = _run_omega_pair(cur, p_i, do_capture=(capture_kv and is_last))
                    return cur

                tokens = damped_euler_loop(
                    x0,
                    anchor,
                    _replay_omega,
                    loop.stages,
                    token_scope=loop.token_scope,
                    anchor_beta=loop.anchor_beta,
                    patch_token_start=patch_start,
                )
                for _ in range(loop.start, loop.end + 1):
                    outputs.append(None)
                blk_idx = loop.end + 1
                continue

            frame_tokens, tokens = _run_omega_pair(tokens, blk_idx, do_capture=capture_kv)
            if blk_idx in cached_indices:
                outputs.append(torch.cat([frame_tokens, tokens], dim=-1))
            else:
                outputs.append(None)
            blk_idx += 1

        return outputs, patch_start, descriptors, saved_kv_map, patch_tokens

    def _run_camera_head_fast(
        self,
        cam_reg_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Run VGGT-Omega 1-pass CameraHead in native BF16/FP8 (avoiding slow FP32 upcast)."""
        ch = self.model.camera_head
        assert ch is not None
        B, S, P_cr, C = cam_reg_tokens.shape
        x = ch.token_norm(cam_reg_tokens)
        x = x.reshape(B, S * P_cr, C)
        for blk in ch.trunk:
            x = blk(x, None)
        x = x.reshape(B, S, P_cr, C)
        cam_tok = ch.trunk_norm(x[:, :, 0])
        raw_cam = ch.camera_branch(cam_tok).float()
        return self._apply_camera_activation(raw_cam)

    def _run_dense_head_fast(
        self,
        agg_tokens: List[Optional[torch.Tensor]],
        bshw: Tuple[int, int, int, int],
        patch_token_start: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run VGGT-Omega DenseHead in native BF16, casting final logits to FP32."""
        dh = self.model.dense_head
        assert dh is not None
        B, S, H, W = bshw
        patch_h, patch_w = H // dh.patch_size, W // dh.patch_size

        depth_chunks: List[torch.Tensor] = []
        conf_chunks: List[torch.Tensor] = []
        # Batch all S views in ONE DenseHead pass at 224/308 (1 at 512) -> maximizes GPU utilization!
        chunk_sz = 1 if (H * W > 140_000 or S == 1) else S
        for s0 in range(0, S, chunk_sz):
            s1 = min(s0 + chunk_sz, S)
            cur_s = s1 - s0
            ms_feats: List[torch.Tensor] = []
            for f_idx, layer_idx in enumerate(dh.intermediate_layer_idx):
                x = agg_tokens[layer_idx]
                assert x is not None
                x = x[:, s0:s1, patch_token_start:]
                x = x.reshape(B * cur_s, -1, x.shape[-1])
                x = dh.norm(x)
                x = x.permute(0, 2, 1).reshape(B * cur_s, x.shape[-1], patch_h, patch_w)
                x = dh.projects[f_idx](x)
                x = dh._apply_pos_embed(x, W, H)
                x = dh.resize_layers[f_idx](x)
                ms_feats.append(x)

            fused = dh.scratch_forward(ms_feats)
            fused = dh._apply_pos_embed(fused, W, H)

            d_logits = F.pixel_shuffle(dh.proj(fused), dh.final_shuffle_factor).permute(0, 2, 3, 1).float()
            c_logits = F.pixel_shuffle(dh.proj_conf(fused), dh.final_shuffle_factor).permute(0, 2, 3, 1).squeeze(-1).float()

            depth_s = torch.exp(d_logits).view(B, cur_s, *d_logits.shape[1:])
            conf_s = (1.0 + torch.exp(c_logits)).view(B, cur_s, *c_logits.shape[1:])
            depth_chunks.append(depth_s)
            conf_chunks.append(conf_s)

        return torch.cat(depth_chunks, dim=1), torch.cat(conf_chunks, dim=1)

    def _decode_outputs(
        self,
        agg_tokens: List[Optional[torch.Tensor]],
        bshw: Tuple[int, int, int, int],
        patch_token_start: int,
        ref_cam_reg_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B_in, S, H, W = bshw
        final_tok = agg_tokens[-1]
        assert final_tok is not None
        cur_cam_reg = final_tok[:, :, :patch_token_start]

        if ref_cam_reg_tokens is not None:
            cam_reg_all = torch.cat([ref_cam_reg_tokens.to(dtype=cur_cam_reg.dtype), cur_cam_reg], dim=1)
            pose_enc = self._run_camera_head_fast(cam_reg_all)[:, -S:, :]
        else:
            pose_enc = self._run_camera_head_fast(cur_cam_reg)

        depth_raw, depth_conf_raw = self._run_dense_head_fast(agg_tokens, bshw, patch_token_start)

        extrinsic_34, intrinsic = self._encoding_to_camera(pose_enc.float(), (H, W))
        if S == 1 and B_in > 1:
            poses_c2w = _se3_inv_c2w_from_w2c(extrinsic_34[:, 0].float())
            intr = intrinsic[:, 0].float()
            depth = depth_raw[:, 0].squeeze(-1).float().clamp(min=1e-3, max=500.0)
            conf = torch.nan_to_num(depth_conf_raw[:, 0].float(), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            poses_c2w = _se3_inv_c2w_from_w2c(extrinsic_34[0].float())
            intr = intrinsic[0].float()
            depth = depth_raw[0].squeeze(-1).float().clamp(min=1e-3, max=500.0)
            conf = torch.nan_to_num(depth_conf_raw[0].float(), nan=0.0, posinf=0.0, neginf=0.0)
        conf = torch.where(conf.amin() < 0.0, torch.sigmoid(conf), conf / (conf + 1.0))
        pointmaps = backproject_depth_to_pointmap(depth, intr)
        return poses_c2w, pointmaps, conf, intr

    @torch.no_grad()
    def build_cache(self, images_rgb_01: torch.Tensor) -> BackboneCacheResult:
        frame_keys = [_img_fingerprint(images_rgb_01[i]) for i in range(images_rgb_01.shape[0])]
        imgs_in = images_rgb_01.to(
            device=self._device,
            dtype=self._dtype if self._use_lowp else torch.float32,
            non_blocking=True,
        ).unsqueeze(0)
        _, N, _, H, W = imgs_in.shape

        # Keep build_cache eager (with 64-slot GPU patch_embed cache + batched DenseHead) so
        # its multi-view activations are freed immediately instead of pinned in a WDDM CUDA Graph pool.
        should_cal = bool(self._fp8_layers) and ((self._build_count < 3) or (self._build_count % 12 == 0))
        if self._fp8_layers:
            self._set_fp8_calibrating(should_cal)
        self._build_count += 1

        agg_tokens, ps_idx, descriptors, kv_map, _ = self._run_aggregator_kv(
            imgs_in, kv_in=None, capture_kv=True, frame_keys=frame_keys
        )

        assert agg_tokens[-1] is not None
        ref_cam_reg_tokens = agg_tokens[-1][:, :, :ps_idx].detach()
        poses_c2w, pointmaps, conf, intr = self._decode_outputs(
            agg_tokens, (1, N, H, W), ps_idx, ref_cam_reg_tokens=None
        )
        del agg_tokens
        cache = KVCache(
            layers=kv_map,
            num_ref_views=N,
            image_size=(H, W),
            extra={"ref_cam_reg_tokens": ref_cam_reg_tokens},
        )
        return BackboneCacheResult(
            poses_c2w=poses_c2w,
            pointmaps=pointmaps,
            confidences=conf,
            descriptors=descriptors,
            intrinsics=intr,
            kv_cache=cache,
        )

    def _run_query_batch_once(
        self,
        imgs_in: torch.Tensor,
        kv_layers_b1: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        ref_cam_reg_b1: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _, H, W = imgs_in.shape
        if B > 1:
            kv_use = {k: (v[0].expand(B, -1, -1, -1), v[1].expand(B, -1, -1, -1)) for k, v in kv_layers_b1.items()}
            ref_use = ref_cam_reg_b1.expand(B, -1, -1, -1) if ref_cam_reg_b1 is not None else None
        else:
            kv_use = kv_layers_b1
            ref_use = ref_cam_reg_b1
        agg_tokens, ps_idx, descriptors, _, patch_toks = self._run_aggregator_kv(
            imgs_in, kv_in=kv_use, capture_kv=False, frame_keys=None
        )
        poses_c2w, pointmaps, conf, intr = self._decode_outputs(
            agg_tokens, (B, S, H, W), ps_idx, ref_cam_reg_tokens=ref_use
        )
        return poses_c2w, pointmaps, conf, descriptors, intr, patch_toks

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
        imgs_in = images_rgb_01.to(
            device=self._device,
            dtype=self._dtype if self._use_lowp else torch.float32,
            non_blocking=True,
        ).unsqueeze(1)  # (B, 1, 3, H, W)
        _, _, _, H, W = imgs_in.shape

        if self._fp8_layers:
            self._set_fp8_calibrating(False)

        ref_cam_reg_tokens = kv_cache.extra.get("ref_cam_reg_tokens")
        # Shared-pool CUDA Graph replay for B in {1, 2, 4} with shared (s_kv, s_ref) per (H,W,N_ref)
        # and lazy capture (hit_count >= 2) so rare transient shapes never waste ~250ms capturing!
        if (
            self._device.type == "cuda"
            and not self._cg_disabled
            and H * W <= 140_000
            and kv_cache.layers
            and kv_cache.num_ref_views >= 3
            and isinstance(ref_cam_reg_tokens, torch.Tensor)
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
                        while len(self._cg_kv_slots) >= 6:
                            evicted_k, _ = self._cg_kv_slots.popitem(last=False)
                            for ek in [k for k in list(self._cg_pool.keys()) if k[:3] == evicted_k]:
                                self._cg_pool.pop(ek, None)
                        s_kv = {k: (v[0].clone(), v[1].clone()) for k, v in kv_cache.layers.items()}
                        s_ref = ref_cam_reg_tokens.clone()
                        kv_slot = {"s_kv": s_kv, "s_ref": s_ref, "last_kv_id": id(kv_cache)}
                        self._cg_kv_slots[kv_slot_key] = kv_slot
                    else:
                        self._cg_kv_slots.move_to_end(kv_slot_key)
                        if kv_slot["last_kv_id"] != id(kv_cache):
                            s_kv = kv_slot["s_kv"]
                            for k, (kr, vr) in kv_cache.layers.items():
                                s_kv[k][0].copy_(kr, non_blocking=True)
                                s_kv[k][1].copy_(vr, non_blocking=True)
                            kv_slot["s_ref"].copy_(ref_cam_reg_tokens, non_blocking=True)
                            kv_slot["last_kv_id"] = id(kv_cache)

                    while len(self._cg_pool) >= 20:
                        self._cg_pool.popitem(last=False)
                    s_img = imgs_in.clone()
                    s_kv = kv_slot["s_kv"]
                    s_ref = kv_slot["s_ref"]
                    cap_s = torch.cuda.Stream()
                    cap_s.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(cap_s):
                        _ = self._run_query_batch_once(s_img, s_kv, s_ref)
                    torch.cuda.current_stream().wait_stream(cap_s)
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=self._cg_mem_pool, stream=cap_s):
                        s_out = self._run_query_batch_once(s_img, s_kv, s_ref)
                    entry = {
                        "graph": g,
                        "s_img": s_img,
                        "kv_slot": kv_slot,
                        "s_out": s_out,
                    }
                    self._cg_pool[cg_key] = entry
                except Exception:
                    self._cg_disabled = True
                    entry = None

            if entry is not None:
                self._cg_pool.move_to_end(cg_key)
                self._cg_kv_slots.move_to_end(kv_slot_key)
                kv_slot = entry["kv_slot"]
                entry["s_img"].copy_(imgs_in, non_blocking=True)
                if kv_slot["last_kv_id"] != id(kv_cache):
                    s_kv = kv_slot["s_kv"]
                    for k, (kr, vr) in kv_cache.layers.items():
                        s_kv[k][0].copy_(kr, non_blocking=True)
                        s_kv[k][1].copy_(vr, non_blocking=True)
                    kv_slot["s_ref"].copy_(ref_cam_reg_tokens, non_blocking=True)
                    kv_slot["last_kv_id"] = id(kv_cache)
                entry["graph"].replay()
                p_out, pm_out, c_out, d_out, k_out, p_toks = entry["s_out"]
                for i, fk in enumerate(fkeys):
                    if fk not in self._patch_cache:
                        self._patch_cache[fk] = p_toks[i : i + 1].detach().clone()
                        while len(self._patch_cache) > 64:
                            self._patch_cache.popitem(last=False)
                p_c, pm_c, c_c, d_c, k_c = p_out.clone(), pm_out.clone(), c_out.clone(), d_out.clone(), k_out.clone()
                return [
                    BackboneQueryResult(
                        pose_c2w=p_c[i], pointmap=pm_c[i], confidence=c_c[i], descriptor=d_c[i], intrinsic=k_c[i]
                    )
                    for i in range(B)
                ]

        p_out, pm_out, c_out, d_out, k_out, p_toks = self._run_query_batch_once(
            imgs_in,
            kv_cache.layers,
            ref_cam_reg_tokens if isinstance(ref_cam_reg_tokens, torch.Tensor) else None,
        )
        for i, fk in enumerate(fkeys):
            if fk not in self._patch_cache:
                self._patch_cache[fk] = p_toks[i : i + 1].detach()
                while len(self._patch_cache) > 64:
                    self._patch_cache.popitem(last=False)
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
        return self.build_cache(torch.cat([img_a, img_b], dim=0))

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
        self._patch_cache.clear()
        self._frame_rope_cache.clear()
        self._dense_pos_cache.clear()
        self._fp8_layers.clear()
        model = getattr(self, "model", None)
        if model is not None:
            dh = getattr(model, "dense_head", None)
            if dh is not None and "_apply_pos_embed" in getattr(dh, "__dict__", {}):
                delattr(dh, "_apply_pos_embed")
        self.model = None  # type: ignore[assignment]
        gc.collect()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if not torch.version.hip and hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
