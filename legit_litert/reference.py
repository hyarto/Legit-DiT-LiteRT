"""Load the *original* PyTorch Legit-DiT code as a numerical reference.

The original sources (qwq_dit/model.py, qwq_high/model.py) are not vendored;
``python -m legit_litert.fetch`` downloads them next to the weights.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch


def _import_original(root: Path):
    root = str(Path(root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from qwq_dit.model import ModelConfig  # noqa: WPS433
    from qwq_high.model import PoseQwQDiT  # noqa: WPS433
    return ModelConfig, PoseQwQDiT


def build_original_dit(original_root, sd: dict, run: dict):
    """Instantiate PoseQwQDiT with the geometry stored in the checkpoint and load it."""
    ModelConfig, PoseQwQDiT = _import_original(original_root)
    cfg = run["config"]
    mc = ModelConfig(in_channels=cfg["latent_shape"][0],
                     **{k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg["model"].items()})
    gs, ls = [], []
    while f"conditions.global_fields.{len(gs)}.weight" in sd:
        gs.append(sd[f"conditions.global_fields.{len(gs)}.weight"].shape[0])
    while f"conditions.local_fields.{len(ls)}.weight" in sd:
        ls.append(sd[f"conditions.local_fields.{len(ls)}.weight"].shape[0])
    feat = sd["conditions.semantic_projection.weight"].shape[1]
    groups = {"global": [torch.zeros(n, feat) for n in gs], "local": [torch.zeros(n, feat) for n in ls]}
    model = PoseQwQDiT(mc, gs, ls, (groups, feat))
    model.load_state_dict(sd, strict=True)
    return model.eval().requires_grad_(False)
