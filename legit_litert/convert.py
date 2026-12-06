"""PyTorch -> LiteRT (.tflite) conversion of the GPU-friendly modules."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from .dit import ChannelLastDiT, LegitDiTStep, read_checkpoint


def dit_sample_inputs(model: LegitDiTStep, batch: int | None = None):
    """Example inputs (NHWC latent / mask) used for tracing; their names become the tflite signature.

    ``batch`` (default: the model's own static batch) is the leading dimension of every input: a batched graph runs
    ``batch`` independent samples per call, each with its own t / dt / attributes / pose mask."""
    sp = model.spec
    b = batch or model.batch
    h, w = sp.latent_hw
    mh, mw = sp.mask_hw
    return dict(
        x=torch.randn(b, h, w, sp.in_channels),
        time_feat=torch.randn(b, sp.time_dim),
        step_feat=torch.randn(b, sp.time_dim),
        global_onehot=torch.zeros(b, len(sp.global_sizes), sp.global_pad),
        local_onehot=torch.zeros(b, len(sp.local_sizes), sp.local_pad),
        pose_mask=torch.zeros(b, mh, mw, 1),
        pose_present=torch.zeros(b),
    )


def _export(module, kwargs, out_path, lightweight=False, name="serving_default"):
    import litert_torch

    t0 = time.time()
    module = module.eval()
    with torch.no_grad():
        edge = litert_torch.Converter().signature(name, module, sample_kwargs=kwargs).convert(
            lightweight_conversion=lightweight)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    edge.export(str(out_path))
    print(f"  wrote {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s", flush=True)
    return out_path


def convert_dit(checkpoint, out_path, gelu_approx=False, lightweight=False, batch=1):
    sd, run, _ = read_checkpoint(checkpoint)
    model = LegitDiTStep.from_state(sd, run, gelu_approx, batch)
    del sd
    wrapped = ChannelLastDiT(model)
    return _export(wrapped, dit_sample_inputs(model), out_path, lightweight)


# ------------------------------------------------------------------------ VAE
def convert_vae(vae_dir, out_dir, latent_hw=(36, 24), parts=("decoder", "encoder"), lightweight=False):
    from .vae import VAEDecoderStep, VAEEncoderStep, load_vae

    vae, cfg, mean, std = load_vae(vae_dir)
    h, w = latent_hw
    outs = {}
    out_dir = Path(out_dir)
    if "decoder" in parts:
        dec = VAEDecoderStep(vae, mean, std, latent_hw)
        outs["decoder"] = _export(dec, dict(latent=torch.randn(1, h, w, 32)),
                                  out_dir / "legit-vae-decoder.tflite", lightweight)
    if "encoder" in parts:
        enc = VAEEncoderStep(vae, mean, std, latent_hw)
        outs["encoder"] = _export(enc, dict(image=torch.randn(1, h * 8, w * 8, 3).clamp(-1, 1)),
                                  out_dir / "legit-vae-encoder.tflite", lightweight)
    return outs


# ---------------------------------------------------------------- TAEF2 (tiny VAE)
def convert_taef2(taef2_path, out_dir, latent_hw=(36, 24), parts=("decoder", "encoder"), lightweight=False,
                  variant="distill", batch=1):
    """TAEF2 -> ``legit-taef2-{decoder,encoder}.tflite`` (same latent API as the FLUX.2 VAE).

    ``variant``: ``distill`` (decoder fine-tuned on Legit-DiT data, default) or ``base`` (madebyollin/taef2).
    ``batch`` > 1 writes ``legit-taef2-decoder-b<N>.tflite`` (N latents -> N images per call; all ops are per-sample)."""
    from .taef2 import TAEF2DecoderStep, TAEF2EncoderStep, load_taef2

    m = load_taef2(taef2_path, variant=variant)
    h, w = latent_hw
    out_dir, outs = Path(out_dir), {}
    sfx = f"-b{batch}" if batch > 1 else ""
    if "decoder" in parts:
        outs["decoder"] = _export(TAEF2DecoderStep(m), dict(latent=torch.randn(batch, h, w, 32)),
                                  out_dir / f"legit-taef2-decoder{sfx}.tflite", lightweight)
    if "encoder" in parts:
        outs["encoder"] = _export(TAEF2EncoderStep(m), dict(image=torch.rand(batch, h * 8, w * 8, 3) * 2 - 1),
                                  out_dir / f"legit-taef2-encoder{sfx}.tflite", lightweight)
    return outs


# --------------------------------------------------------------- fp16 weights
def to_fp16_weights(src, dst):
    """Weight-only fp16 (float casting) with ai-edge-quantizer; activations / I/O stay float32.

    Halves the file size.  GPU delegates upload fp16 weights directly, CPU dequantises on load.
    """
    from ai_edge_quantizer import quantizer, recipe

    q = quantizer.Quantizer(str(src))
    q.load_quantization_recipe(recipe.weight_only_fp16() if hasattr(recipe, "weight_only_fp16") else _fp16_recipe())
    result = q.quantize()
    Path(dst).write_bytes(result.quantized_model)
    print(f"  fp16 weights: {Path(src).stat().st_size / 1e6:.1f} MB -> {Path(dst).stat().st_size / 1e6:.1f} MB", flush=True)
    return Path(dst)


def _fp16_recipe():
    return [{
        "regex": ".*",
        "operation": "*",
        "algorithm_key": "float_casting",
        "op_config": {"weight_tensor_config": {"num_bits": 16, "dtype": "FLOAT"}, "compute_precision": "FLOAT",
                      "explicit_dequantize": True},
    }]
