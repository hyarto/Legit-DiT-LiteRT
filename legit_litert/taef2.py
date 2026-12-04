"""GPU-friendly TAEF2 (madebyollin/taef2, "Tiny AutoEncoder for FLUX.2") encoder + decoder.

TAEF2 uses the same *latent API* as the FLUX.2 VAE but is ~20x smaller (10.7 MB for both halves).
Its decoder / encoder operate directly on the **BN-normalised latent** (the diffusers wrapper in the
model card plugs in an identity BatchNorm), which is exactly the latent the Legit-DiT students
produce (32 channels, ``unpacked`` layout).  So - unlike ``legit-vae-decoder.tflite`` - there is no
BatchNorm affine to fold: ``latent (1,H,W,32) -> image (1,8H,8W,3)`` straight through.

Differences to ``taesd.py`` (all mathematically exact):

* NHWC in / out.  Decoder output is mapped to [-1, 1] (``2*y-1``, folded into the last conv) so it is a
  drop-in replacement for ``legit-vae-decoder.tflite``.  The model-card wrapper's ``clamp(-1, 1)`` is
  *not* in the graph (the demo clamps when it converts to 8 bit).
* ``Clamp`` = ``tanh(x/3)*3``: the ``*3`` is folded into the first conv (zero padding keeps this exact).
* The GroupNorm of the mid blocks (``nn.GroupNorm(4, 256)``) uses :class:`GroupNormG`
  (MEAN / SUB / MUL / RSQRT + 1x1 conv, no rank-5 reshapes).
* Stride-2 encoder convs use explicit symmetric ``PAD`` + VALID conv, so TFLite's SAME-padding rule
  (asymmetric for stride 2) cannot change the result.
* no in-place ops, no rank > 4 tensors, no int64, no gather.

State-dict keys are the *diffusers-style* ones of ``taef2.safetensors`` (``decoder.layers.N.*``, the
decoder index is shifted by one w.r.t. ``taesd.py`` because ``Clamp`` is layer 0 there).
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from .ops import GroupNormG

LATENT_CHANNELS = 32


def _conv(n_in, n_out, bias=True):
    return nn.Conv2d(n_in, n_out, 3, padding=1, bias=bias)


class DownConv(nn.Conv2d):
    """3x3 stride-2 conv with explicit symmetric padding 1 (same weights/keys as nn.Conv2d(.., padding=1))."""

    def __init__(self, n_in, n_out):
        super().__init__(n_in, n_out, 3, stride=2, padding=0, bias=False)

    def forward(self, x):
        return super().forward(F.pad(x, (1, 1, 1, 1)))


class UpNearest(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2.0, mode="nearest")


class ClampG(nn.Module):
    """``tanh(x/3)*3`` with the ``*3`` folded into the next conv (see ``TAEF2G.fold_``)."""

    def forward(self, x):
        return torch.tanh(x * (1.0 / 3.0))


class BlockG(nn.Module):
    def __init__(self, n_in, n_out, midblock_gn=False):
        super().__init__()
        self.conv = nn.Sequential(_conv(n_in, n_out), nn.ReLU(), _conv(n_out, n_out), nn.ReLU(), _conv(n_out, n_out))
        self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.fuse = nn.ReLU()
        self.pool = None
        if midblock_gn:
            n_gn = n_in * 4
            self.pool = nn.Sequential(
                nn.Conv2d(n_in, n_gn, 1, bias=False), GroupNormG(4, n_gn, eps=1e-5), nn.ReLU(),
                nn.Conv2d(n_gn, n_in, 1, bias=False))

    def forward(self, x):
        if self.pool is not None:
            x = x + self.pool(x)
        return self.fuse(self.conv(x) + self.skip(x))


def make_encoder(latent_channels=LATENT_CHANNELS, image_channels=3):
    mb = dict(midblock_gn=True)
    return nn.Sequential(
        _conv(image_channels, 64), BlockG(64, 64),
        DownConv(64, 64), BlockG(64, 64), BlockG(64, 64), BlockG(64, 64),
        DownConv(64, 64), BlockG(64, 64), BlockG(64, 64), BlockG(64, 64),
        DownConv(64, 64), BlockG(64, 64, **mb), BlockG(64, 64, **mb), BlockG(64, 64, **mb),
        _conv(64, latent_channels),
    )


def make_decoder(latent_channels=LATENT_CHANNELS, image_channels=3):
    mb = dict(midblock_gn=True)
    return nn.Sequential(
        ClampG(), _conv(latent_channels, 64), nn.ReLU(),
        BlockG(64, 64, **mb), BlockG(64, 64, **mb), BlockG(64, 64, **mb), UpNearest(), _conv(64, 64, bias=False),
        BlockG(64, 64), BlockG(64, 64), BlockG(64, 64), UpNearest(), _conv(64, 64, bias=False),
        BlockG(64, 64), BlockG(64, 64), BlockG(64, 64), UpNearest(), _conv(64, 64, bias=False),
        BlockG(64, 64), _conv(64, image_channels),
    )


class TAEF2G(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = make_encoder()
        self.decoder = make_decoder()

    @staticmethod
    def to_taesd_keys(sd):
        """diffusers-style (``decoder.layers.N``) -> ``taesd.py`` indices (decoder shifted by +1)."""
        out = {}
        for k, v in sd.items():
            part, _layers, idx, *rest = k.split(".")
            out[".".join([part, str(int(idx) + (1 if part == "decoder" else 0)), *rest])] = v
        return out

    def load(self, sd):
        sd = self.to_taesd_keys(sd)
        for part in ("encoder", "decoder"):
            sub = {k[len(part) + 1:]: v.float() for k, v in sd.items() if k.startswith(part + ".")}
            getattr(self, part).load_state_dict(sub, strict=True)
        return self

    def fold_(self):
        """Fold the Clamp's ``*3`` into conv_in and the ``[0,1] -> [-1,1]`` map into the last conv (exact)."""
        with torch.no_grad():
            self.decoder[1].weight.mul_(3.0)
            self.decoder[-1].weight.mul_(2.0)
            self.decoder[-1].bias.mul_(2.0).sub_(1.0)
        return self


TAEF2_WEIGHT_FILES = {"distill": "taef2-distill.safetensors", "base": "taef2.safetensors"}


def resolve_taef2(path, variant="distill") -> Path:
    """``path`` = a ``.safetensors`` file, or a directory containing ``TAEF2_WEIGHT_FILES[variant]``."""
    path = Path(path)
    return path / TAEF2_WEIGHT_FILES[variant] if path.is_dir() else path


def load_taef2(path, fold=True, variant="distill") -> TAEF2G:
    """``path`` = a taef2 ``.safetensors`` file, or a directory holding ``taef2-distill.safetensors`` (``variant="distill"``,
    our decoder fine-tuned on Legit-DiT data) / ``taef2.safetensors`` (``variant="base"``, the original madebyollin/taef2).

    Both have the same architecture and key names, so the same GPU-friendly graph / folding applies."""
    m = TAEF2G().load(load_file(str(resolve_taef2(path, variant))))
    if fold:
        m.fold_()
    return m.eval().requires_grad_(False)


class TAEF2DecoderStep(nn.Module):
    """NHWC normalised latent (1,H,W,32) -> NHWC RGB roughly in [-1,1] (1,8H,8W,3)."""

    def __init__(self, taef2: TAEF2G):
        super().__init__()
        self.decoder = taef2.decoder

    def forward(self, latent):
        return self.decoder(latent.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class TAEF2EncoderStep(nn.Module):
    """NHWC RGB in [-1,1] (1,8H,8W,3) -> NHWC normalised latent (1,H,W,32)."""

    def __init__(self, taef2: TAEF2G):
        super().__init__()
        self.encoder = taef2.encoder

    def forward(self, image):
        x = image.permute(0, 3, 1, 2) * 0.5 + 0.5      # padding happens after this map, so it can't be folded
        return self.encoder(x).permute(0, 2, 3, 1)
