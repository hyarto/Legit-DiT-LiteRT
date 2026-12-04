"""GPU-friendly FLUX.2 VAE (encoder + decoder) with diffusers-compatible state-dict keys.

The released VAE is ``AutoencoderKLFlux2`` (32 latent channels, 2x2 patching, BatchNorm
statistics applied *outside* the network).  The Legit-DiT latent convention is
(``qwq_dit.vae.Flux2VAE`` with layout="unpacked"):

    decode:  latents --pack--> *std + mean --unpack--> post_quant_conv -> decoder
    encode:  encoder -> quant_conv -> mean -> pack -> (x-mean)/std -> unpack

pack / unpack are pixel_(un)shuffle(2); since they are inverse permutations the
whole BN step is a per-pixel affine map ``x * scale + shift`` with constant
(1, 32, H, W) tensors, which is folded into the graph here (no 5D reshapes).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from .ops import GroupNormG


class ResnetG(nn.Module):
    def __init__(self, cin, cout, groups, eps=1e-6):
        super().__init__()
        self.norm1 = GroupNormG(groups, cin, eps)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = GroupNormG(groups, cout, eps)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return (x if self.conv_shortcut is None else self.conv_shortcut(x)) + h


class AttnG(nn.Module):
    """Single-head spatial self-attention of the VAE mid block."""

    def __init__(self, channels, groups, eps=1e-6):
        super().__init__()
        self.group_norm = GroupNormG(groups, channels, eps)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    def fold_scale_(self):
        """Fold the 1/sqrt(C) softmax scale into to_q (exact)."""
        s = self.to_q.weight.shape[0] ** -0.5
        with torch.no_grad():
            self.to_q.weight.mul_(s)
            self.to_q.bias.mul_(s)

    def forward(self, x):
        _, c, h, w = x.shape
        t = self.group_norm(x).reshape(1, c, h * w).transpose(1, 2)          # (1, N, C)
        q, k, v = self.to_q(t), self.to_k(t), self.to_v(t)
        attn = torch.softmax(torch.matmul(q, k.transpose(1, 2)), dim=-1)
        o = self.to_out[0](torch.matmul(attn, v))
        return x + o.transpose(1, 2).reshape(1, c, h, w)


class MidG(nn.Module):
    def __init__(self, channels, groups):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetG(channels, channels, groups), ResnetG(channels, channels, groups)])
        self.attentions = nn.ModuleList([AttnG(channels, groups)])

    def forward(self, x):
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        return self.resnets[1](x)


class _Down(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class _Up(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class _Block(nn.Module):
    def __init__(self, resnets, sampler_key=None, sampler=None):
        super().__init__()
        self.resnets = nn.ModuleList(resnets)
        if sampler is not None:
            setattr(self, sampler_key, nn.ModuleList([sampler]))
        self._key = sampler_key if sampler is not None else None

    def forward(self, x):
        for r in self.resnets:
            x = r(x)
        if self._key:
            x = getattr(self, self._key)[0](x)
        return x


class EncoderG(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        boc, g, n = cfg["block_out_channels"], cfg["norm_num_groups"], cfg["layers_per_block"]
        self.conv_in = nn.Conv2d(cfg["in_channels"], boc[0], 3, padding=1)
        blocks, out = [], boc[0]
        for i, c in enumerate(boc):
            cin, out = out, c
            res = [ResnetG(cin if j == 0 else out, out, g) for j in range(n)]
            last = i == len(boc) - 1
            blocks.append(_Block(res, None if last else "downsamplers", None if last else _Down(out)))
        self.down_blocks = nn.ModuleList(blocks)
        self.mid_block = MidG(boc[-1], g)
        self.conv_norm_out = GroupNormG(g, boc[-1], 1e-6)
        self.conv_out = nn.Conv2d(boc[-1], 2 * cfg["latent_channels"], 3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for b in self.down_blocks:
            x = b(x)
        x = self.mid_block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class DecoderG(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        boc, g, n = cfg["block_out_channels"], cfg["norm_num_groups"], cfg["layers_per_block"]
        rev = list(reversed(boc))
        self.conv_in = nn.Conv2d(cfg["latent_channels"], rev[0], 3, padding=1)
        self.mid_block = MidG(rev[0], g)
        blocks, out = [], rev[0]
        for i, c in enumerate(rev):
            cin, out = out, c
            res = [ResnetG(cin if j == 0 else out, out, g) for j in range(n + 1)]
            last = i == len(rev) - 1
            blocks.append(_Block(res, None if last else "upsamplers", None if last else _Up(out)))
        self.up_blocks = nn.ModuleList(blocks)
        self.conv_norm_out = GroupNormG(g, rev[-1], 1e-6)
        self.conv_out = nn.Conv2d(rev[-1], cfg["out_channels"], 3, padding=1)

    def forward(self, z):
        x = self.mid_block(self.conv_in(z))
        for b in self.up_blocks:
            x = b(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class FluxVAEG(nn.Module):
    """Container with diffusers' key layout (encoder.*, decoder.*, quant_conv, post_quant_conv)."""

    def __init__(self, cfg):
        super().__init__()
        lc = cfg["latent_channels"]
        self.encoder = EncoderG(cfg)
        self.decoder = DecoderG(cfg)
        self.quant_conv = nn.Conv2d(2 * lc, 2 * lc, 1)
        self.post_quant_conv = nn.Conv2d(lc, lc, 1)


def load_vae(path, fold=True):
    """Return (FluxVAEG, config, bn_mean(128), bn_std(128)) from a diffusers-format VAE directory."""
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    if tuple(cfg.get("patch_size", (2, 2))) != (2, 2) or cfg["latent_channels"] != 32 * 1:
        # the tiny test VAE keeps 32 latent channels as well; anything else is not Legit-DiT's VAE
        raise ValueError("Expected a FLUX.2 VAE with 32 latent channels and 2x2 patches")
    sd = load_file(str(path / "diffusion_pytorch_model.safetensors"))
    mean, var = sd.pop("bn.running_mean").float(), sd.pop("bn.running_var").float()
    sd.pop("bn.num_batches_tracked", None)
    model = FluxVAEG(cfg)
    model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
    if fold:
        for m in model.modules():
            if isinstance(m, AttnG):
                m.fold_scale_()
    std = (var + cfg.get("batch_norm_eps", 1e-4)).sqrt()
    return model.eval().requires_grad_(False), cfg, mean, std


def bn_affine(mean, std, latent_hw):
    """Per-pixel (scale, shift) of shape (1, 32, H, W) such that raw = normalised * scale + shift."""
    h, w = latent_hw
    m = mean.view(1, 128, 1, 1).expand(1, 128, h // 2, w // 2)
    s = std.view(1, 128, 1, 1).expand(1, 128, h // 2, w // 2)
    return F.pixel_shuffle(s, 2).contiguous(), F.pixel_shuffle(m, 2).contiguous()


class VAEDecoderStep(nn.Module):
    """NHWC normalised latent (1,H,W,32) -> NHWC RGB in [-1,1] (1,8H,8W,3)."""

    def __init__(self, vae: FluxVAEG, mean, std, latent_hw):
        super().__init__()
        self.post_quant_conv, self.decoder = vae.post_quant_conv, vae.decoder
        scale, shift = bn_affine(mean, std, latent_hw)
        self.register_buffer("scale", scale)
        self.register_buffer("shift", shift)

    def forward(self, latent):
        z = latent.permute(0, 3, 1, 2) * self.scale + self.shift
        return self.decoder(self.post_quant_conv(z)).permute(0, 2, 3, 1)


class VAEEncoderStep(nn.Module):
    """NHWC RGB in [-1,1] (1,8H,8W,3) -> NHWC normalised latent (1,H,W,32) (posterior mode)."""

    def __init__(self, vae: FluxVAEG, mean, std, latent_hw):
        super().__init__()
        self.encoder, self.quant_conv = vae.encoder, vae.quant_conv
        scale, shift = bn_affine(mean, std, latent_hw)
        self.register_buffer("inv_scale", 1.0 / scale)
        self.register_buffer("neg_shift", -shift / scale)
        self.latent_channels = vae.post_quant_conv.out_channels

    def forward(self, image):
        h = self.quant_conv(self.encoder(image.permute(0, 3, 1, 2)))[:, :self.latent_channels]
        return (h * self.inv_scale + self.neg_shift).permute(0, 2, 3, 1)
