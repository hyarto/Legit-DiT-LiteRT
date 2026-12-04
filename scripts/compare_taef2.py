#!/usr/bin/env python
"""Original vs distilled TAEF2 decoder on *real DiT latents* (FLUX.2 VAE decode = reference).

For N random (attributes, seed) pairs: run the DiT tflite (8 steps) -> normalised latent -> decode with
  * the FLUX.2 VAE decoder           (reference)
  * the original   taef2 decoder     (--base-decoder)
  * the distilled  taef2 decoder     (--distill-decoder)
and report the PSNR of both tiny decoders against the reference (8-bit scale, both clamped to [-1, 1]).

    python scripts/compare_taef2.py --dist dist-ref --base-decoder old/legit-taef2-decoder.tflite \\
        --distill-decoder dist/legit-taef2-decoder.tflite -n 8 --save-latents lat.npy --grid docs/taef2-distill-compare.png

``--dist`` must contain legit-dit-original-cfg8.tflite, legit-vae-decoder.tflite, attributes.json and manifest.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from legit_litert.attributes import Schema  # noqa: E402
from legit_litert.ops import flow_schedule, time_features  # noqa: E402
from legit_litert.runtime import TFLiteModel  # noqa: E402


def random_labels(schema: Schema, rng, p_global=0.8, p_local=0.35):
    out = {}
    for g, p in (("global", p_global), ("local", p_local)):
        out[g] = {f: str(rng.choice(list(vals))) for f, vals in schema.groups[g].items() if rng.random() < p}
    return out


def psnr8(a, b):
    a, b = (np.clip(a, -1, 1) + 1) * 127.5, (np.clip(b, -1, 1) + 1) * 127.5
    return float(10 * np.log10(255 ** 2 / np.mean((a - b) ** 2)))


def to_img(x):
    return Image.fromarray(np.clip((x[0] + 1) * 127.5, 0, 255).astype(np.uint8))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dist", type=Path, required=True)
    p.add_argument("--dit", default="legit-dit-original-cfg8.tflite")
    p.add_argument("--base-decoder", type=Path, required=True)
    p.add_argument("--distill-decoder", type=Path, required=True)
    p.add_argument("-n", type=int, default=8)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--save-latents", type=Path)
    p.add_argument("--grid", type=Path, help="PNG: columns FLUX.2 VAE | original taef2 | distilled taef2")
    p.add_argument("--json", type=Path, help="write the numbers here")
    a = p.parse_args(argv)

    io = json.loads((a.dist / "manifest.json").read_text())["dit"]
    schema = Schema.load(a.dist / "attributes.json")
    dit = TFLiteModel(a.dist / a.dit, a.threads)
    vae, base, dist = (TFLiteModel(f, a.threads) for f in (a.dist / "legit-vae-decoder.tflite", a.base_decoder, a.distill_decoder))
    mh, mw = io["pose_mask_nhwc"][1:3]
    mask, present = np.zeros((1, mh, mw, 1), np.float32), np.array([0.0], np.float32)
    rng = np.random.default_rng(a.seed)
    times = flow_schedule(a.steps, 3.0)

    rows, lats, tiles = [], [], []
    for i in range(a.n):
        labels, seed = random_labels(schema, rng), int(rng.integers(0, 2 ** 31 - 1))
        g_oh = schema.onehot("global", labels["global"], io["global_onehot"][2])
        l_oh = schema.onehot("local", labels["local"], io["local_onehot"][2])
        x = np.random.default_rng(seed).standard_normal(io["latent_nhwc"]).astype(np.float32)
        t0 = time.time()
        for t, nt in zip(times[:-1], times[1:]):
            dt = np.float32(t - nt)
            v = dit(x=x, time_feat=time_features([t]), step_feat=time_features([dt]), global_onehot=g_oh,
                    local_onehot=l_oh, pose_mask=mask, pose_present=present)
            x = x - dt * v
        ref, b, d = vae(latent=x), base(latent=x), dist(latent=x)
        r = {"seed": seed, "base_vs_flux_vae": psnr8(b, ref), "distill_vs_flux_vae": psnr8(d, ref)}
        r["gain_db"] = r["distill_vs_flux_vae"] - r["base_vs_flux_vae"]
        rows.append(r)
        lats.append(x[0])
        tiles.append([to_img(ref), to_img(b), to_img(d)])
        print(f"[{i + 1}/{a.n}] seed {seed:>10}  base {r['base_vs_flux_vae']:.2f} dB  distill {r['distill_vs_flux_vae']:.2f} dB  "
              f"({r['gain_db']:+.2f})  ({time.time() - t0:.0f}s)", flush=True)

    mean = {k: float(np.mean([r[k] for r in rows])) for k in ("base_vs_flux_vae", "distill_vs_flux_vae", "gain_db")}
    print("mean PSNR vs FLUX.2 VAE:", {k: round(v, 2) for k, v in mean.items()})
    if a.save_latents:
        np.save(a.save_latents, np.stack(lats))
    if a.json:
        a.json.write_text(json.dumps({"n": a.n, "steps": a.steps, "dit": a.dit, "mean": mean, "per_latent": rows}, indent=1))
    if a.grid:
        w, h = tiles[0][0].size
        pad, head = 4, 22
        k = min(4, len(tiles))                       # a few rows are enough for the picture
        sheet = Image.new("RGB", (3 * w + 4 * pad, head + k * (h + pad)), (20, 20, 20))
        dr = ImageDraw.Draw(sheet)
        for c, name in enumerate(("FLUX.2 VAE", "taef2 (original)", "taef2-distill")):
            dr.text((pad + c * (w + pad) + 4, 5), name, fill=(230, 230, 230))
        for rI in range(k):
            for c in range(3):
                sheet.paste(tiles[rI][c], (pad + c * (w + pad), head + rI * (h + pad)))
        a.grid.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(a.grid)
        print("grid ->", a.grid)


if __name__ == "__main__":
    main()
