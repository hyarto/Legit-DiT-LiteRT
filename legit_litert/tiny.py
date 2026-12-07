"""Tiny random checkpoints with the *same architecture / file layout* as the real ones.

Used to develop and test the conversion pipeline on machines that cannot hold
the real 250 MB DiT / 168 MB VAE comfortably (CI, small sandboxes).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file


TINY_DIT = dict(
    image_size=[288, 192], latent_shape=[32, 36, 24], mask_size=[144, 96],
    model=dict(widths=[32, 64, 96], depths=[1, 2, 2], cond_dim=64, heads=3, mlp_hidden=128,
               step_conditioning=True),
)
# Vinca-style architecture: DiT blocks (own head count / MLP width) at the middle resolution + rope_theta 100
TINY_VINCA = dict(
    image_size=[288, 192], latent_shape=[32, 36, 24], mask_size=[144, 96],
    model=dict(widths=[32, 64, 96], depths=[1, 1, 2], cond_dim=64, heads=3, mlp_hidden=128,
               middle_heads=4, middle_mlp_hidden=96, rope_theta=100.0, step_conditioning=True),
)
TINY_GLOBAL = [4, 9]
TINY_LOCAL = [5, 11, 7, 3, 4, 6]
TINY_FEAT = 48


def make_tiny_dit(path, original_root, seed: int = 0, noise: float = 0.08, config: dict | None = None):
    """Random PoseQwQDiT -> safetensors in the released ``qwq-high-inference-v1`` layout."""
    from .reference import _import_original

    ModelConfig, PoseQwQDiT = _import_original(original_root)
    g = torch.Generator().manual_seed(seed)
    config = config or TINY_DIT
    mc = ModelConfig(in_channels=32, **{k: (tuple(v) if isinstance(v, list) else v)
                                         for k, v in config["model"].items()})
    groups = {"global": [torch.randn(n, TINY_FEAT, generator=g) for n in TINY_GLOBAL],
              "local": [torch.randn(n, TINY_FEAT, generator=g) for n in TINY_LOCAL]}
    model = PoseQwQDiT(mc, TINY_GLOBAL, TINY_LOCAL, (groups, TINY_FEAT))
    with torch.no_grad():
        for name, p in model.named_parameters():       # undo zero-init so every path is exercised
            p.copy_(torch.randn(p.shape, generator=g) * (noise if p.ndim > 1 else noise / 2))
            if name.endswith(("q_norm.weight", "k_norm.weight", "output_norm.weight")):
                p.add_(1.0)
    sd = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    run = {"config": config, "schema": "tiny", "semantic_sha256": "tiny", "bn_sha256": "tiny",
           "distillation": {"stage": 8, "sampling_steps": [8], "guidance": 3.0, "pose_guidance": 1.5,
                            "trajectory": {"shift": 3.0}}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(path), metadata={"run": json.dumps(run), "format": "qwq-high-inference-v1",
                                       "checkpoint_step": "0"})
    return path


def make_tiny_vae(dirpath, seed: int = 0):
    """Random AutoencoderKLFlux2 (needs diffusers) with 8x downsampling, 32 latent ch, 8 GN groups."""
    from diffusers import AutoencoderKLFlux2

    torch.manual_seed(seed)
    vae = AutoencoderKLFlux2(
        block_out_channels=(16, 32, 32, 32), down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4, layers_per_block=1, norm_num_groups=8,
        latent_channels=32, patch_size=(2, 2))
    with torch.no_grad():
        vae.bn.running_mean.copy_(torch.randn(128) * 0.5)
        vae.bn.running_var.copy_(torch.rand(128) + 0.5)
        for p in vae.parameters():
            if p.ndim == 1 and p.abs().sum() == 0:
                p.copy_(torch.randn_like(p) * 0.05)
    vae.save_pretrained(dirpath, safe_serialization=True)
    return Path(dirpath)
