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

import types
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..geometry import backproject_depth_to_pointmap
from .base import BackboneCacheResult, BackboneQueryResult, GeometryBackbone, KVCache
from .da3_kv import _gem_descriptor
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

        self.model = VGGTOmega(
            patch_size=16,
            embed_dim=1024,
            enable_camera=True,
            enable_depth=True,
            enable_alignment=False,
            use_checkpoint=False,
            autocast=False,
        )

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

        if self._device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                torch.backends.cuda.enable_cudnn_sdp(True)

        self.model.eval()
        use_fp8 = self._use_lowp and self._dtype == torch.bfloat16 and _supports_hardware_fp8(self._device)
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

    def _run_aggregator_kv(
        self,
        images_01: torch.Tensor,
        kv_in: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
        capture_kv: bool = False,
    ) -> Tuple[List[Optional[torch.Tensor]], int, torch.Tensor, Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
        """Run VGGT-Omega Aggregator with native Global + Register Attention KV-Cache."""
        agg = self.model.aggregator
        B, S, C_in, H, W = images_01.shape

        imgs_norm = (images_01 - agg._resnet_mean.to(images_01.dtype)) / agg._resnet_std.to(images_01.dtype)
        imgs_flat = imgs_norm.view(B * S, C_in, H, W)

        # Chunk DINOv3 patch_embed on large high-res multi-view batches to bound peak VRAM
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
        descriptors = _gem_descriptor(patch_tokens.view(B, S, -1, patch_tokens.shape[-1])[0])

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

        for blk_idx in range(agg.depth):
            # 1. Intra-frame attention (with DINOv3 RoPE)
            tokens_f = tokens.view(B * S, P, C)
            tokens_f = agg.frame_blocks[blk_idx](tokens_f, frame_rope)
            frame_tokens = tokens_f.view(B, S, P, C)

            # 2. Inter-frame attention (Global OR Register Attention, rope=None) with KV-Cache
            attn_type = agg.inter_frame_attention_types[blk_idx]
            layer_kv = kv_in.get(blk_idx) if kv_in is not None else None
            if attn_type == "global":
                tokens_g = frame_tokens.view(B, S * P, C)
                tokens_g, saved = _omega_inter_frame_block_kv(
                    agg.inter_frame_blocks[blk_idx],
                    tokens_g,
                    kv_in=layer_kv,
                    capture_kv=capture_kv,
                )
                tokens = tokens_g.view(B, S, P, C)
            else:
                # Register Attention: ONLY the 17 camera+register tokens exchange cross-frame information!
                cam_reg = frame_tokens[:, :, :patch_start].reshape(B, S * patch_start, C)
                p_toks = frame_tokens[:, :, patch_start:]
                cam_reg, saved = _omega_inter_frame_block_kv(
                    agg.inter_frame_blocks[blk_idx],
                    cam_reg,
                    kv_in=layer_kv,
                    capture_kv=capture_kv,
                )
                cam_reg = cam_reg.view(B, S, patch_start, C)
                tokens = torch.cat([cam_reg, p_toks], dim=2)

            if saved is not None:
                saved_kv_map[blk_idx] = saved

            if blk_idx in agg.cached_layer_indices:
                outputs.append(torch.cat([frame_tokens, tokens], dim=-1))
            else:
                outputs.append(None)

        return outputs, patch_start, descriptors, saved_kv_map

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
        images_in: torch.Tensor,
        patch_token_start: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run VGGT-Omega DenseHead chunk_size=1 in native BF16, casting final logits to FP32."""
        dh = self.model.dense_head
        assert dh is not None
        B, S, _, H, W = images_in.shape
        patch_h, patch_w = H // dh.patch_size, W // dh.patch_size

        depth_chunks: List[torch.Tensor] = []
        conf_chunks: List[torch.Tensor] = []
        for s_idx in range(S):
            ms_feats: List[torch.Tensor] = []
            for f_idx, layer_idx in enumerate(dh.intermediate_layer_idx):
                x = agg_tokens[layer_idx]
                assert x is not None
                x = x[:, s_idx : s_idx + 1, patch_token_start:]
                x = x.reshape(B, -1, x.shape[-1])
                x = dh.norm(x)
                x = x.permute(0, 2, 1).reshape(B, x.shape[-1], patch_h, patch_w)
                x = dh.projects[f_idx](x)
                x = dh._apply_pos_embed(x, W, H)
                x = dh.resize_layers[f_idx](x)
                ms_feats.append(x)

            fused = dh.scratch_forward(ms_feats)
            fused = dh._apply_pos_embed(fused, W, H)

            d_logits = F.pixel_shuffle(dh.proj(fused), dh.final_shuffle_factor).permute(0, 2, 3, 1).float()
            c_logits = F.pixel_shuffle(dh.proj_conf(fused), dh.final_shuffle_factor).permute(0, 2, 3, 1).squeeze(-1).float()

            depth_s = torch.exp(d_logits).view(B, 1, *d_logits.shape[1:])
            conf_s = (1.0 + torch.exp(c_logits)).view(B, 1, *c_logits.shape[1:])
            depth_chunks.append(depth_s)
            conf_chunks.append(conf_s)

        return torch.cat(depth_chunks, dim=1), torch.cat(conf_chunks, dim=1)

    def _decode_outputs(
        self,
        agg_tokens: List[Optional[torch.Tensor]],
        images_in: torch.Tensor,
        patch_token_start: int,
        ref_cam_reg_tokens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        _, S, _, H, W = images_in.shape
        final_tok = agg_tokens[-1]
        assert final_tok is not None
        cur_cam_reg = final_tok[:, :, :patch_token_start]

        if ref_cam_reg_tokens is not None:
            cam_reg_all = torch.cat([ref_cam_reg_tokens.to(dtype=cur_cam_reg.dtype), cur_cam_reg], dim=1)
            pose_enc = self._run_camera_head_fast(cam_reg_all)[:, -S:, :]
        else:
            pose_enc = self._run_camera_head_fast(cur_cam_reg)

        depth_raw, depth_conf_raw = self._run_dense_head_fast(agg_tokens, images_in, patch_token_start)

        extrinsic_34, intrinsic = self._encoding_to_camera(pose_enc.float(), (H, W))
        poses_c2w = _se3_inv_c2w_from_w2c(extrinsic_34[0].float())
        intr = intrinsic[0].float()
        depth = depth_raw[0].squeeze(-1).float().clamp(min=1e-3, max=500.0)
        conf = torch.nan_to_num(depth_conf_raw[0].float(), nan=0.0, posinf=0.0, neginf=0.0)
        conf = torch.where(conf.amin() < 0.0, torch.sigmoid(conf), conf / (conf + 1.0))
        pointmaps = backproject_depth_to_pointmap(depth, intr)
        return poses_c2w, pointmaps, conf, intr

    @torch.no_grad()
    def build_cache(self, images_rgb_01: torch.Tensor) -> BackboneCacheResult:
        imgs_in = images_rgb_01.to(
            device=self._device,
            dtype=self._dtype if self._use_lowp else torch.float32,
            non_blocking=True,
        ).unsqueeze(0)
        _, N, _, H, W = imgs_in.shape

        if self._fp8_layers:
            self._set_fp8_calibrating(True)
        agg_tokens, ps_idx, descriptors, kv_map = self._run_aggregator_kv(imgs_in, kv_in=None, capture_kv=True)

        assert agg_tokens[-1] is not None
        ref_cam_reg_tokens = agg_tokens[-1][:, :, :ps_idx].detach()
        poses_c2w, pointmaps, conf, intr = self._decode_outputs(
            agg_tokens, imgs_in, ps_idx, ref_cam_reg_tokens=None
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

    @torch.no_grad()
    def query_cache(self, image_rgb_01: torch.Tensor, kv_cache: KVCache) -> BackboneQueryResult:
        img = image_rgb_01.to(
            device=self._device,
            dtype=self._dtype if self._use_lowp else torch.float32,
            non_blocking=True,
        )
        if img.ndim == 3:
            img = img.unsqueeze(0)
        imgs_in = img.unsqueeze(0)

        if self._fp8_layers:
            self._set_fp8_calibrating(False)
        agg_tokens, ps_idx, descriptors, _ = self._run_aggregator_kv(imgs_in, kv_in=kv_cache.layers, capture_kv=False)

        ref_cam_reg_tokens = kv_cache.extra.get("ref_cam_reg_tokens")
        poses_c2w, pointmaps, conf, intr = self._decode_outputs(
            agg_tokens, imgs_in, ps_idx, ref_cam_reg_tokens=ref_cam_reg_tokens
        )
        del agg_tokens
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
