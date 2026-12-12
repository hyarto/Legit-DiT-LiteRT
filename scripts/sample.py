#!/usr/bin/env python
"""End-to-end 8-step generation with the converted .tflite models (CPU reference runtime).

    python scripts/sample.py --dist dist --variant original \\
        --attributes Legit-DiT/condition.example.json --seed 42 --output out.png
    python scripts/sample.py --dist dist --variant maskrefine \\
        --attributes Legit-DiT/condition.example.json --pose-mask mask.png --output out_pose.png

This is also the reference for what an Android / iOS / web app has to do around the models:

  1. ids -> one-hot (attributes.json, fields sorted, values numbered from 1, 0 = unset)
  2. noise ~ N(0, I) of shape (1, 36, 24, 32)  (NHWC)
  3. for t_i, t_{i+1} in schedule(8, shift=3):  dt = t_i - t_{i+1}
         v = dit(x, time_feat(t_i), time_feat(dt), onehots, pose_mask, pose_present);  x -= dt * v
  4. image = vae_decoder(x) in [-1, 1]  ->  (img + 1) * 127.5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from legit_litert.attributes import Schema  # noqa: E402
from legit_litert.ops import flow_schedule, time_features  # noqa: E402
from legit_litert.runtime import TFLiteModel  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dist", type=Path, default=Path("dist"))
    p.add_argument("--variant", choices=["original", "maskrefine", "original-cfg4", "maskrefine-cfg4", "vinca", "vinca-cfg4", "anime-cfg6", "anime-cfg12"], default="original",
                   help="*-cfg4 = 4-step distilled students (default --steps 4).  maskrefine* use their own vocabulary "
                        "(attributes-maskrefine.json) - the condition JSON must use that vocabulary")
    p.add_argument("--decoder", choices=["vae", "taef2", "taef2-base"], default="vae",
                   help="taef2-base = the ORIGINAL madebyollin/taef2 (what the anime students are decoded with)")
    p.add_argument("--attributes", type=Path, required=True, help="condition JSON: {global:{..}, local:{..}}")
    p.add_argument("--pose-mask", type=Path, help="grayscale 2:3 mask, white silhouette on black")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--prefix", default="", help="e.g. 'tiny-' for the smoke-test models")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)

    if a.steps is None:
        a.steps = {"cfg4": 4, "cfg6": 6, "cfg12": 12}.get(a.variant.rsplit("-", 1)[-1], 8)
    manifest = json.loads((a.dist / "manifest.json").read_text())
    io = manifest.get("dit_variants", {}).get(a.variant, manifest["dit"])   # per-variant one-hot sizes
    schema = Schema.load(a.dist / io.get("attributes", "attributes.json"))
    labels = json.loads(a.attributes.read_text())
    g_oh = schema.onehot("global", labels.get("global", {}), io["global_onehot"][2])
    l_oh = schema.onehot("local", labels.get("local", {}), io["local_onehot"][2])

    dit_file = {"original": "original-cfg8", "maskrefine": "maskrefine-cfg8", "original-cfg4": "original-cfg4",
                "maskrefine-cfg4": "maskrefine-cfg4", "vinca": "vinca-cfg8", "vinca-cfg4": "vinca-cfg4", "anime-cfg6": "anime-cfg6", "anime-cfg12": "anime-cfg12"}[a.variant]
    dit = TFLiteModel(a.dist / f"{a.prefix}legit-dit-{dit_file}.tflite", a.threads)
    dec_name = "legit-taef2-base-decoder" if a.decoder == "taef2-base" else f"legit-{a.decoder}-decoder"
    dec = TFLiteModel(a.dist / f"{a.prefix}{dec_name}.tflite", a.threads)

    mh, mw = io["pose_mask_nhwc"][1:3]
    if a.pose_mask:
        m = Image.open(a.pose_mask).convert("L").resize((mw, mh), Image.BILINEAR)
        mask = (np.asarray(m, np.float32) / 255.0)[None, :, :, None]
        present = np.array([1.0], np.float32)
    else:
        mask, present = np.zeros((1, mh, mw, 1), np.float32), np.array([0.0], np.float32)

    x = np.random.default_rng(a.seed).standard_normal(io["latent_nhwc"]).astype(np.float32)
    times = flow_schedule(a.steps, 3.0)
    t0 = time.time()
    for t, nt in zip(times[:-1], times[1:]):
        dt = np.float32(t - nt)
        v = dit(x=x, time_feat=time_features([t]), step_feat=time_features([dt]), global_onehot=g_oh,
                local_onehot=l_oh, pose_mask=mask, pose_present=present)
        x = x - dt * v
        print(f"  t={t:.3f} dt={dt:.3f}  |v|={np.abs(v).mean():.3f}  ({time.time() - t0:.1f}s)", flush=True)
    img = dec(latent=x)[0]
    px = np.clip((img + 1) * 127.5, 0, 255).astype(np.uint8)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(px).save(a.output)
    print("saved", a.output, px.shape)


if __name__ == "__main__":
    main()
