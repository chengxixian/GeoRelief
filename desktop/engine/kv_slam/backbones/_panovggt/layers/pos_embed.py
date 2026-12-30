# SPDX-License-Identifier: GPL-3.0-or-later
"""GeoRelief's 2D rotary embedding, using real-valued pairs for HIP and CUDA."""
import torch


class PositionGetter:
    def __call__(self, batch, height, width, device):
        linear = torch.arange(height * width, device=device)
        coords = torch.stack([linear // width, linear % width], dim=-1)
        return coords.unsqueeze(0).expand(batch, -1, -1)


class RoPE2D(torch.nn.Module):
    def __init__(self, freq):
        super().__init__()
        self.freq = float(freq)

    def forward(self, features, grid):
        # Per axis the first and second halves form the real and imaginary parts.
        width = features.shape[-1] // 4
        rates = self.freq ** (-torch.arange(width, device=features.device, dtype=torch.float32) / width)
        angles = (grid[:, None, :, :, None] * rates).to(features.dtype)
        cosine, sine = angles.cos(), angles.sin()
        real, imag = features.unflatten(-1, (2, 2, width)).unbind(-2)
        rotated = torch.stack((real*cosine - imag*sine, real*sine + imag*cosine), dim=-2)
        return rotated.flatten(-3)
