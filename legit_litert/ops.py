"""GPU-delegate friendly building blocks.

Rules followed everywhere in this package (they matter for the LiteRT / TFLite
GPU delegate, which only handles tensors up to rank 4 well and has no int64):

* no tensors of rank > 4 (no unflatten/unbind/stack tricks),
* no gather / embedding lookups (attribute tables are folded into constants),
* normalisation layers are written with MEAN / SUB / MUL / RSQRT only,
* nothing evaluates sin/cos of large arguments inside the graph (fp16!).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def channel_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm over dim 1 (channels) of a BCHW tensor, no affine."""
    d = x - x.mean(dim=1, keepdim=True)
    var = (d * d).mean(dim=1, keepdim=True)
    return d * torch.rsqrt(var + eps)


class ChannelLayerNorm(nn.Module):
    """nn.LayerNorm(C) applied to the channel axis of BCHW (affine)."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        y = channel_norm(x, self.eps)
        return y * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


# fp16 overflows at 65504, so ``d * d`` overflows once |d| >= 256.  The Vinca checkpoints (HF d79c39bf, after the
# ten-epoch continuation) carry "massive activations" in the residual stream (|x| up to ~400 from bottleneck.0 on);
# in fp16 the squared deviation became inf, the token's norm collapsed to 0 and the DiT output drifted by ~3 %
# (rel. L2).  Squaring a 1/16-scaled deviation (a power of two, exact in fp32) and scaling the *reduced* variance
# back up is mathematically identical but is safe up to |d| < 4096.
_SQ_SCALE = 1.0 / 16.0


def token_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm over the last dim of a (B, N, C) tensor, no affine."""
    d = x - x.mean(dim=-1, keepdim=True)
    ds = d * _SQ_SCALE
    var = (ds * ds).mean(dim=-1, keepdim=True) * (1.0 / (_SQ_SCALE * _SQ_SCALE))
    return d * torch.rsqrt(var + eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * weight


class GroupNormG(nn.Module):
    """GroupNorm built from rank-4 friendly ops.

    Per-channel spatial mean -> group average with a (C, C) 1x1 conv ->
    centred second moment -> group average again.  State dict keys are the same
    as ``nn.GroupNorm`` (``weight`` / ``bias``); ``avg`` is a non-persistent
    constant.
    """

    def __init__(self, groups: int, channels: int, eps: float = 1e-6):
        super().__init__()
        if channels % groups:
            raise ValueError("channels must be divisible by groups")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        gid = torch.arange(channels) // (channels // groups)
        avg = (gid[:, None] == gid[None, :]).float() / (channels // groups)
        self.register_buffer("avg", avg.view(channels, channels, 1, 1), persistent=False)

    # The centred input is pre-scaled by 1/8 (exact, power of two) before squaring: VAE
    # activations reach |x|~350, and 350^2 > 65504 would overflow an fp16 GPU kernel.
    PRESCALE = 0.125

    def forward(self, x):
        s = self.PRESCALE
        mean_c = x.mean(dim=(2, 3), keepdim=True)
        mean_g = F.conv2d(mean_c, self.avg)
        d = (x - mean_g) * s
        var_g = F.conv2d((d * d).mean(dim=(2, 3), keepdim=True), self.avg)       # = var * s^2
        # out = (x-m)/sqrt(var+eps)*w = d * rsqrt(var*s^2 + eps*s^2) * w
        scale = torch.rsqrt(var_g + self.eps * s * s) * self.weight.view(1, -1, 1, 1)
        return d * scale + self.bias.view(1, -1, 1, 1)


def time_features(value, dim: int = 256):
    """Sinusoidal features, identical to ``Conditions.time_features``.

    Computed on the host in float32 *outside* the LiteRT graph: the arguments
    reach 1000 rad, which an fp16 GPU kernel cannot represent.
    """
    import numpy as np

    half = dim // 2
    freq = (10000.0 ** (-np.arange(half, dtype=np.float32) / half)).astype(np.float32)
    v = np.asarray(value, dtype=np.float32).reshape(-1, 1)
    angles = (v * np.float32(1000)) * freq[None]
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)


def flow_schedule(steps: int, shift: float = 3.0):
    """Sampling times used by the distilled students (``qwq_dit.synthetic_distill.schedule``)."""
    import numpy as np

    u = np.linspace(1.0, 0.0, steps + 1, dtype=np.float32)
    return (shift * u / (1 + (shift - 1) * u)).astype(np.float32)
