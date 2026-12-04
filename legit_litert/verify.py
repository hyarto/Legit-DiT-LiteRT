"""Numerical verification: original PyTorch  vs  GPU-friendly PyTorch  vs  .tflite (CPU).

Also records activation ranges (fp16 overflow check) of the DiT in float32.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .dit import LegitDiTStep, read_checkpoint
from .ops import time_features
from .runtime import TFLiteModel


def _stats(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = np.abs(a - b)
    return dict(max_abs=float(d.max()), mean_abs=float(d.mean()),
                rel_l2=float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12)),
                ref_absmean=float(np.abs(a).mean()))


def _rand_mask(spec, seed):
    g = torch.Generator().manual_seed(seed)
    m = (torch.rand(1, 1, *spec.mask_hw, generator=g) > 0.5).float()
    return F.avg_pool2d(F.avg_pool2d(m, 9, 1, 4), 9, 1, 4)


def verify_dit(checkpoint, tflite, original_root, seeds=(0, 1), gelu_approx=False, check_range=True):
    from .reference import build_original_dit

    sd, run, _ = read_checkpoint(checkpoint)
    ref = build_original_dit(original_root, sd, run)
    mine = LegitDiTStep.from_state(sd, run, gelu_approx)
    sp = mine.spec
    tfl = TFLiteModel(tflite) if tflite else None
    report = {"cases": []}
    for seed in seeds:
        g = torch.Generator().manual_seed(100 + seed)
        x = torch.randn(1, sp.in_channels, *sp.latent_hw, generator=g)
        gid = [int(torch.randint(0, n, (1,), generator=g)) for n in sp.global_sizes]
        lid = [int(torch.randint(0, n, (1,), generator=g)) for n in sp.local_sizes]
        t = float(torch.rand(1, generator=g) * 0.9 + 0.1)
        dt = float(torch.rand(1, generator=g) * 0.2 + 0.05)
        for present in (False, True):
            mask = _rand_mask(sp, seed)
            with torch.no_grad():
                o = ref(x, torch.tensor([t]), torch.tensor([gid]), torch.tensor([lid]),
                        mask if present else None, torch.tensor([present]), step_size=torch.tensor([dt]))
                oh_g, oh_l = mine.onehots(gid, lid)
                tf, sf = time_features([t]), time_features([dt])
                args = (x, torch.from_numpy(tf), torch.from_numpy(sf), oh_g, oh_l,
                        mask if present else torch.zeros_like(mask), torch.tensor([float(present)]))
                m = mine(*args)
            case = {"seed": seed, "pose": present, "torch_gpu_friendly_vs_original": _stats(o.numpy(), m.numpy())}
            if tfl is not None:
                out = tfl(x=x.permute(0, 2, 3, 1).numpy(), time_feat=tf, step_feat=sf,
                          global_onehot=oh_g.numpy(), local_onehot=oh_l.numpy(),
                          pose_mask=args[5].permute(0, 2, 3, 1).numpy(), pose_present=np.array([float(present)]))
                case["tflite_vs_original"] = _stats(o.permute(0, 2, 3, 1).numpy(), out)
            report["cases"].append(case)
    if check_range:
        report["fp16_ranges"] = activation_ranges(mine, args)
    return report


@torch.no_grad()
def activation_ranges(model, args):
    """Max |activation| of every conv / linear output (float32).  fp16 overflows at 65504."""
    hooks, peaks = [], {}

    def make(name):
        def hook(_m, _i, out):
            peaks[name] = max(peaks.get(name, 0.0), float(out.abs().max()))
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)):
            hooks.append(mod.register_forward_hook(make(name)))
    model(*args)
    for h in hooks:
        h.remove()
    top = sorted(peaks.items(), key=lambda kv: -kv[1])[:5]
    return {"max_abs_activation": max(peaks.values()), "fp16_limit": 65504.0, "top5": top}


def verify_vae(vae_dir, dec_tflite=None, enc_tflite=None, latent_hw=(36, 24)):
    from .vae import VAEDecoderStep, VAEEncoderStep, load_vae
    from diffusers import AutoencoderKLFlux2

    ref = AutoencoderKLFlux2.from_pretrained(vae_dir, low_cpu_mem_usage=False).eval()
    vae, cfg, mean, std = load_vae(vae_dir)
    dec, enc = VAEDecoderStep(vae, mean, std, latent_hw), VAEEncoderStep(vae, mean, std, latent_hw)
    mu = ref.bn.running_mean.view(1, 128, 1, 1)
    sd_ = (ref.bn.running_var.view(1, 128, 1, 1) + ref.config.batch_norm_eps).sqrt()
    g = torch.Generator().manual_seed(7)
    h, w = latent_hw
    report = {}
    with torch.no_grad():
        lat = torch.randn(1, 32, h, w, generator=g)
        img_ref = ref.decode(F.pixel_shuffle(F.pixel_unshuffle(lat, 2) * sd_ + mu, 2)).sample
        img = dec(lat.permute(0, 2, 3, 1))
        report["decoder_torch_vs_diffusers"] = _stats(img_ref.permute(0, 2, 3, 1).numpy(), img.numpy())
        if dec_tflite:
            out = TFLiteModel(dec_tflite)(latent=lat.permute(0, 2, 3, 1).numpy())
            report["decoder_tflite_vs_diffusers"] = _stats(img_ref.permute(0, 2, 3, 1).numpy(), out)
        im = (img_ref.clamp(-1, 1) * 0.9 + 0.05 * torch.randn_like(img_ref)).clamp(-1, 1)
        z_ref = F.pixel_shuffle((F.pixel_unshuffle(ref.encode(im).latent_dist.mode(), 2) - mu) / sd_, 2)
        z = enc(im.permute(0, 2, 3, 1))
        report["encoder_torch_vs_diffusers"] = _stats(z_ref.permute(0, 2, 3, 1).numpy(), z.numpy())
        if enc_tflite:
            out = TFLiteModel(enc_tflite)(image=im.permute(0, 2, 3, 1).numpy())
            report["encoder_tflite_vs_diffusers"] = _stats(z_ref.permute(0, 2, 3, 1).numpy(), out)
    return report


@torch.no_grad()
def fp16_sim(checkpoint=None, vae_dir=None, latent_hw=(36, 24)):
    """Run the GPU-friendly PyTorch modules in float16 on CPU as a proxy for an fp16 GPU delegate.

    Catches overflow (inf/NaN) and gross precision loss.  Not a bit-exact GPU emulation.
    """
    import copy

    out = {}
    if checkpoint:
        m = LegitDiTStep.from_checkpoint(checkpoint)
        sp = m.spec
        g = torch.Generator().manual_seed(3)
        x = torch.randn(1, sp.in_channels, *sp.latent_hw, generator=g)
        oh_g, oh_l = m.onehots([1] * len(sp.global_sizes), [1] * len(sp.local_sizes))
        args = (x, torch.from_numpy(time_features([0.6])), torch.from_numpy(time_features([0.2])),
                oh_g, oh_l, _rand_mask(sp, 0), torch.ones(1))
        ref = m(*args)
        half = copy.deepcopy(m).half()(*[a.half() for a in args]).float()
        out["dit"] = dict(_stats(ref.numpy(), half.numpy()), finite=bool(torch.isfinite(half).all()))
    if vae_dir:
        from .vae import VAEDecoderStep, load_vae

        vae, _, mean, std = load_vae(vae_dir)
        dec = VAEDecoderStep(vae, mean, std, latent_hw)
        z = torch.randn(1, *latent_hw, 32, generator=torch.Generator().manual_seed(0))
        ref = dec(z)
        half = copy.deepcopy(dec).half()(z.half()).float()
        out["vae_decoder"] = dict(_stats(ref.numpy(), half.numpy()), finite=bool(torch.isfinite(half).all()),
                                  note="pixels live in [-1,1]; 1 LSB of 8-bit is 0.0078")
    return out
