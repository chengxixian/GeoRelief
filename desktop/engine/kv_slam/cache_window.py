# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-run KV window budget. Never modify the model registry or another scan's config."""

from __future__ import annotations

import sys

import torch

from .config import KVSlamConfig


_LARGE = ("vggt-omega", "vggt-1b", "pi3x")
_MIB = 1024 ** 2


def _commit_headroom_mb():
    """On Windows the display driver also needs system commit for GPU buffers."""
    if sys.platform != "win32":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total_phys", ctypes.c_uint64), ("available_phys", ctypes.c_uint64),
                    ("total_commit", ctypes.c_uint64), ("available_commit", ctypes.c_uint64),
                    ("total_virtual", ctypes.c_uint64), ("available_virtual", ctypes.c_uint64),
                    ("extended", ctypes.c_uint64)]

    status = Status()
    status.length = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return status.available_commit / _MIB
    return None


class CacheWindow:
    def __init__(self, cfg: KVSlamConfig, device: torch.device, image_size: tuple[int, int]):
        self.cfg = cfg
        self.device = device
        self.original_pool = cfg.n_pool
        self.legacy = max(2, min(cfg.k, 6) if cfg.backbone in _LARGE else cfg.k)
        # Preserve explicit k values supplied by older API clients and tests.
        requested = cfg.cache_frames or (cfg.k if cfg.k != 10 else 0)
        self.requested = min(24, max(2, requested)) if requested else 0
        self.ceiling = self.requested or 16
        # Include the cost of a new joint forward while the previous KV is
        # still active. The floor accounts for temporary decoder activations.
        pixels = image_size[0] * image_size[1]
        cost = {"vggt-omega": 300, "vggt-1b": 400, "pi3x": 400}.get(cfg.backbone, 200)
        if cfg.dtype == "float32":
            cost *= 2
        # Low-resolution DA3 uses much smaller KV tensors. The large-model floor
        # can otherwise restrict a 224px run to four frames with most VRAM free.
        floor = {"da3-small": 40., "da3-base": 72.}.get(cfg.backbone, 144.)
        self.per_view_mb = max(floor, cost * pixels / (512 * 512))
        self.refresh()

    def _capacity(self, free_mb: float, total_mb: float) -> int:
        reserve = max(1024., total_mb * 0.18)
        # A requested limit is still subject to the current free-memory check.
        # Grow to 16 on an 8 GB GPU when both the free and commit budgets allow it.
        # Longer windows remain opt-in since joint forward cost rises with view count.
        auto = 16 if total_mb >= 7 * 1024 else self.legacy
        available = int((free_mb - reserve) / self.per_view_mb)
        return min(self.ceiling, self.requested or auto, max(2, available))

    def _set(self, k: int) -> None:
        self.cfg.k = k
        self.cfg.n_pool = max(2 * k, min(self.original_pool, 12 if k <= 6 else self.original_pool))

    def refresh(self) -> None:
        if self.device.type != "cuda":
            self._set(min(self.legacy, self.ceiling))
            return
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            # CUDA reports PyTorch's own reusable cache as occupied. Count
            # only part of it, since fragmented blocks may not fit the next build.
            unused = max(0, torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device))
            budget = self._capacity((free + 0.75 * unused) / _MIB, total / _MIB)
            commit = _commit_headroom_mb()
            if commit is not None:
                # Leave headroom for video decode, CPU keyframes and final fusion.
                # PyTorch can reuse already committed buffers without extra backing.
                slots = int((commit - 768 + 0.75 * unused / _MIB) / self.per_view_mb)
                budget = min(budget, max(2, slots))
        except (RuntimeError, OSError):
            budget = min(self.legacy, self.ceiling)
        self._set(budget)

    def build(self, ids, build_fn, *, append_current: bool, recent_first: bool):
        """Retry an uncommitted cache build without losing the current frame or reordering IDs."""
        self.refresh()
        extra = int(append_current)
        while True:
            keep = max(1, self.cfg.k - extra)
            selected = list(ids[:keep] if recent_first else ids[-keep:])
            try:
                return selected, build_fn(selected)
            except torch.cuda.OutOfMemoryError:
                count = len(selected) + extra
                if self.device.type != "cuda" or count <= 2:
                    raise
            # Outside the handler the failed call's traceback and device tensors are gone.
            torch.cuda.empty_cache()
            self.ceiling = max(2, count // 2)
            self._set(self.ceiling)
