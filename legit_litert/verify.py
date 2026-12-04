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


# ------------------------------------------------------------------- TAEF2
def verify_taef2(taef2_dir, dec_tflite=None, enc_tflite=None, latent_hw=(36, 24), vae_decoder=None, vae_encoder=None,
                 image=None, variant="distill", base_dec_tflite=None, latents=None):
    """TAEF2: tflite vs the original ``taesd.py`` implementation, fp16 simulation, and (optionally) quality
    against the FLUX.2 VAE tflite files on a *real* latent (``image`` -> FLUX.2 VAE encoder -> both decoders).

    Needs the weights of ``variant`` (``taef2-distill.safetensors`` / ``taef2.safetensors``) and ``taesd.py`` in
    ``taef2_dir`` (``python -m legit_litert.fetch --taef2``).

    ``base_dec_tflite`` (the *original* taef2 decoder) + ``latents`` (list of real normalised NHWC latents, e.g. DiT
    outputs) add a ``distill_vs_base`` section: both decoders against the FLUX.2 VAE decoder on the same latents.
    """
    import copy
    import importlib.util
    from pathlib import Path

    from safetensors.torch import load_file

    from .taef2 import TAEF2DecoderStep, TAEF2EncoderStep, TAEF2G, load_taef2, resolve_taef2

    d = Path(taef2_dir)
    spec = importlib.util.spec_from_file_location("taesd", d / "taesd.py")
    taesd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(taesd)
    ref = taesd.TAESD(encoder_path=None, decoder_path=None, latent_channels=32, arch_variant="flux_2").eval()
    conv = TAEF2G.to_taesd_keys(load_file(str(resolve_taef2(d, variant))))
    for part in ("encoder", "decoder"):
        getattr(ref, part).load_state_dict({k[len(part) + 1:]: v for k, v in conv.items() if k.startswith(part + ".")})
    mine = load_taef2(d, variant=variant)
    dec, enc = TAEF2DecoderStep(mine), TAEF2EncoderStep(mine)
    h, w = latent_hw
    g = torch.Generator().manual_seed(11)
    z = torch.randn(1, 32, h, w, generator=g)
    img = torch.rand(1, 3, h * 8, w * 8, generator=g) * 2 - 1
    report = {}
    with torch.no_grad():
        a = (ref.decoder(z) * 2 - 1).permute(0, 2, 3, 1)
        b = dec(z.permute(0, 2, 3, 1))
        report["decoder_torch_vs_taesd"] = _stats(a.numpy(), b.numpy())
        ea = ref.encoder(img * 0.5 + 0.5).permute(0, 2, 3, 1)
        eb = enc(img.permute(0, 2, 3, 1))
        report["encoder_torch_vs_taesd"] = _stats(ea.numpy(), eb.numpy())
        if dec_tflite:
            report["decoder_tflite_vs_taesd"] = _stats(a.numpy(), TFLiteModel(dec_tflite)(latent=z.permute(0, 2, 3, 1).numpy()))
        if enc_tflite:
            report["encoder_tflite_vs_taesd"] = _stats(ea.numpy(), TFLiteModel(enc_tflite)(image=img.permute(0, 2, 3, 1).numpy()))
        # fp16 proxy for an fp16 GPU delegate
        half = copy.deepcopy(dec).half()(z.permute(0, 2, 3, 1).half()).float()
        report["decoder_fp16_sim"] = dict(_stats(a.numpy(), half.numpy()), finite=bool(torch.isfinite(half).all()),
                                          note="pixels live in [-1,1]; 1 LSB of 8-bit is 0.0078")
        half = copy.deepcopy(enc).half()(img.permute(0, 2, 3, 1).half()).float()
        report["encoder_fp16_sim"] = dict(_stats(ea.numpy(), half.numpy()), finite=bool(torch.isfinite(half).all()))
    if dec_tflite and vae_decoder and vae_encoder and image is not None:
        x = np.asarray(image, np.float32)[None]                      # (1, 8h, 8w, 3) in [-1, 1]
        zr = TFLiteModel(vae_encoder)(image=x)                       # real, BN-normalised latent
        fl, ta = TFLiteModel(vae_decoder)(latent=zr), TFLiteModel(dec_tflite)(latent=zr)

        def psnr(p, q):
            p, q = (np.clip(p, -1, 1) + 1) * 127.5, (np.clip(q, -1, 1) + 1) * 127.5
            return float(10 * np.log10(255 ** 2 / np.mean((p - q) ** 2)))

        report["real_latent_psnr_db"] = {"flux_vae_vs_source": psnr(fl, x), "taef2_vs_source": psnr(ta, x),
                                         "taef2_vs_flux_vae": psnr(ta, fl)}
    if dec_tflite and base_dec_tflite and vae_decoder and latents is not None:
        # real DiT latents: FLUX.2 VAE decode is the reference, compare original vs distilled TAEF2 decoder
        dv, dd, db = TFLiteModel(vae_decoder), TFLiteModel(dec_tflite), TFLiteModel(base_dec_tflite)

        def psnr8(p, q):
            p, q = (np.clip(p, -1, 1) + 1) * 127.5, (np.clip(q, -1, 1) + 1) * 127.5
            return float(10 * np.log10(255 ** 2 / np.mean((p - q) ** 2)))

        rows = []
        for z in latents:
            z = np.asarray(z, np.float32).reshape(1, h, w, 32)
            fl = dv(latent=z)
            rows.append({"base_vs_flux_vae": psnr8(db(latent=z), fl), "distill_vs_flux_vae": psnr8(dd(latent=z), fl)})
        mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        report["distill_vs_base"] = {"n_latents": len(rows), "mean_psnr_db": mean, "per_latent": rows,
                                     "note": "PSNR (dB, 8-bit scale) of each TAEF2 decoder against the FLUX.2 VAE decoder, same DiT latent"}
    return report
