#!/usr/bin/env python
"""Convert Legit-DiT (original + mask-refine, CFG 8 students) and the FLUX.2 VAE to LiteRT.

Examples
--------
Real models (needs ~4 GB RAM / swap)::

    python -m legit_litert.fetch --dest Legit-DiT
    python scripts/convert.py --source Legit-DiT --out dist

Pipeline smoke test with tiny random weights of the same architecture::

    python scripts/convert.py --tiny --source Legit-DiT --out dist-tiny
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from legit_litert import fetch  # noqa: E402
from legit_litert.attributes import Schema  # noqa: E402
from legit_litert.convert import convert_dit, convert_taef2, convert_vae, to_fp16_weights  # noqa: E402
from legit_litert.dit import DiTSpec, read_checkpoint  # noqa: E402

VARIANTS = {
    "original": ("cfg8.safetensors", "legit-dit-original-cfg8"),
    "maskrefine": ("mask-refine/cfg8.safetensors", "legit-dit-maskrefine-cfg8"),
    # 4-step distilled student (used by the web demo's endless-feed mode for fast previews)
    "original-cfg4": ("cfg4.safetensors", "legit-dit-original-cfg4"),
    # Feather Mix V2 students (expanded attribute vocabulary, see MASK_VARIANTS) - feed "mask guidance" mode
    "maskrefine-cfg4": ("mask-refine/cfg4.safetensors", "legit-dit-maskrefine-cfg4"),
    # Vinca (Oleander's dense student: DiT blocks at the middle resolution too; 76.8M params) - same I/O as mask-refine
    "vinca": ("vinca/cfg8.safetensors", "legit-dit-vinca-cfg8"),
    "vinca-cfg4": ("vinca/cfg4.safetensors", "legit-dit-vinca-cfg4"),
    # Anime Aspen Refine (HF bucket heyanzhuo/samples, train-anime-aspen-refine): 6-step / 12-step students, own vocabulary.
    # `python -m legit_litert.anime --dest Legit-DiT` downloads the ema.pt files and writes these safetensors.
    "anime-cfg6": ("anime/cfg6.safetensors", "legit-dit-anime-cfg6"),
    "anime-cfg12": ("anime/cfg12.safetensors", "legit-dit-anime-cfg12"),
}
DEFAULT_VARIANTS = ["original", "maskrefine"]  # cfg4 is opt-in:  --variants original-cfg4 maskrefine-cfg4 vinca vinca-cfg4
# number of sampling steps each variant is meant to be run with (the web demo reads this from the manifest)
VARIANT_STEPS = {"original": 8, "maskrefine": 8, "original-cfg4": 4, "maskrefine-cfg4": 4, "vinca": 8, "vinca-cfg4": 4,
                 "anime-cfg6": 6, "anime-cfg12": 12}
# model family of each variant (the web demo's "Aspen / Vinca" choice reads this from the manifest)
VARIANT_FAMILY = {"original": "original", "maskrefine": "aspen", "original-cfg4": "original", "maskrefine-cfg4": "aspen",
                  "vinca": "vinca", "vinca-cfg4": "vinca", "anime-cfg6": "anime", "anime-cfg12": "anime"}
# The mask-refine (Feather Mix V2) students ship their own, larger attribute vocabulary (mask-refine/cache/attributes.json):
# the one-hot sizes differ from the original students, so the web demo needs a separate attributes file + I/O spec.
MASK_VARIANTS = {"maskrefine", "maskrefine-cfg4", "vinca", "vinca-cfg4", "anime-cfg6", "anime-cfg12"}
MASK_ATTRIBUTES_SRC = "mask-refine/cache/attributes.json"
MASK_ATTRIBUTES_OUT = "attributes-maskrefine.json"


VINCA_ATTRIBUTES_SRC = "vinca/cache/attributes.json"
VINCA_ATTRIBUTES_OUT = "attributes-vinca.json"

ANIME_ATTRIBUTES_SRC = "anime/cache/attributes.json"
ANIME_ATTRIBUTES_OUT = "attributes-anime.json"


def attributes_out(variant, source: Path) -> str:
    """Vocabulary file a variant uses.  Vinca ships its own ``cache/attributes.json``; while it is byte-identical to the
    mask-refine one (true so far) both families share ``attributes-maskrefine.json`` - otherwise Vinca gets its own file."""
    if variant.startswith("anime"):
        return ANIME_ATTRIBUTES_OUT
    if variant.startswith("vinca"):
        a, b = source / VINCA_ATTRIBUTES_SRC, source / MASK_ATTRIBUTES_SRC
        if a.exists() and b.exists() and a.read_bytes() != b.read_bytes():
            return VINCA_ATTRIBUTES_OUT
    return MASK_ATTRIBUTES_OUT


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def dit_io(spec):
    return {
        "latent_nhwc": [1, *spec.latent_hw, spec.in_channels],
        "pose_mask_nhwc": [1, *spec.mask_hw, 1],
        "time_feat": [1, spec.time_dim], "step_feat": [1, spec.time_dim],
        "global_onehot": [1, len(spec.global_sizes), spec.global_pad],
        "local_onehot": [1, len(spec.local_sizes), spec.local_pad],
        "global_sizes": spec.global_sizes, "local_sizes": spec.local_sizes,
        "inputs": ["x", "time_feat", "step_feat", "global_onehot", "local_onehot",
                   "pose_mask", "pose_present"],
        "output": "velocity, NHWC like x;   x_next = x - dt * velocity",
        "sampling": {"steps": 8, "shift": 3.0,
                     "times": "3u/(1+2u), u = linspace(1,0,9);  dt = t_i - t_{i+1}",
                     "time_feat": "cat(cos(a), sin(a)), a = (v*1000) * 10000^(-k/128), k=0..127, v in {t, dt}"},
        "guidance": {"attribute_cfg": 3.0, "pose_guidance": 1.5, "note": "baked into the weights"},
        "batching": "files with a `batch` field in files{} have B as the leading dimension of every input / the output; "
                    "samples are independent (own t, dt, attributes, mask, pose_present)",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=Path("Legit-DiT"), help="local copy of the HF repo")
    p.add_argument("--out", type=Path, default=Path("dist"))
    p.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS, choices=list(VARIANTS))
    p.add_argument("--parts", nargs="+", default=["dit", "vae-decoder", "vae-encoder", "taef2-decoder", "taef2-encoder"],
                   choices=["dit", "vae-decoder", "vae-encoder", "taef2-decoder", "taef2-encoder"])
    p.add_argument("--taef2-variant", choices=["distill", "base"], default="distill",
                   help="TAEF2 weights: distill = decoder fine-tuned on Legit-DiT data (heyanzhuo/Legit-DiT, default), "
                        "base = original madebyollin/taef2")
    p.add_argument("--batch", nargs="+", type=int, default=[1], metavar="N",
                   help="static batch sizes to export.  1 = the normal file; N>1 writes <name>-b<N>.tflite (same weights, "
                        "N independent samples per call) for the web demo's batched feed; with the taef2 parts it writes "
                        "legit-taef2-decoder-b<N>.tflite.  Use --merge-manifest when exporting only N>1.")
    p.add_argument("--merge-manifest", action="store_true",
                   help="update an existing <out>/manifest.json instead of starting a new one "
                        "(e.g. `--parts taef2-decoder taef2-encoder --merge-manifest`)")
    p.add_argument("--tiny", action="store_true", help="use tiny random checkpoints (pipeline test)")
    p.add_argument("--fp16-weights", action="store_true", help="also write weight-only fp16 variants (*.fp16.tflite)")
    p.add_argument("--gelu-approx", action="store_true",
                   help="tanh-GELU instead of exact erf-GELU (only if your delegate lacks exact GELU)")
    p.add_argument("--lightweight", action="store_true", help="litert-torch lightweight_conversion (lower RAM)")
    p.add_argument("--no-download", action="store_true")
    a = p.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    prefix = "tiny-" if a.tiny else ""
    if a.tiny:
        from legit_litert.tiny import TINY_VINCA, make_tiny_dit, make_tiny_vae
        fetch.fetch(a.source, what=())
        src = a.out / "_tiny_src"
        ckpt = {"original": make_tiny_dit(src / "cfg8.safetensors", a.source, seed=1),
                "maskrefine": make_tiny_dit(src / "mask-refine" / "cfg8.safetensors", a.source, seed=2),
                "maskrefine-cfg4": make_tiny_dit(src / "mask-refine" / "cfg4.safetensors", a.source, seed=3),
                "vinca": make_tiny_dit(src / "vinca" / "cfg8.safetensors", a.source, seed=4, config=TINY_VINCA),
                "vinca-cfg4": make_tiny_dit(src / "vinca" / "cfg4.safetensors", a.source, seed=5, config=TINY_VINCA)}
        vae_dir = make_tiny_vae(src / "vae")
        schema_path = None
    else:
        if not a.no_download:
            fetch.fetch(a.source)
        ckpt = {k: a.source / v[0] for k, v in VARIANTS.items()}
        if not a.no_download:
            for v in a.variants:
                if v.startswith("anime"):
                    from legit_litert.anime import fetch_anime
                    fetch_anime(a.source, (v.split("-")[1],))
                else:
                    fetch.download(VARIANTS[v][0], a.source)
        vae_dir = a.source / "vae"
        schema_path = a.source / "cache" / "attributes.json"

    manifest = {"format": "legit-litert-v1", "tiny": a.tiny, "torch": torch.__version__, "files": {}}
    if a.merge_manifest and (a.out / "manifest.json").exists():
        manifest = json.loads((a.out / "manifest.json").read_text())
    t0 = time.time()

    if "dit" in a.parts:
        for v in a.variants:
            for B in a.batch:
                name = prefix + VARIANTS[v][1] + (f"-b{B}" if B > 1 else "")
                print(f"[dit:{v} batch {B}] {ckpt[v]}", flush=True)
                sd, run, md = read_checkpoint(ckpt[v])
                spec = DiTSpec.from_state(sd, run)
                n_params = sum(t.numel() for t in sd.values())
                del sd
                out = convert_dit(ckpt[v], a.out / f"{name}.tflite", a.gelu_approx, a.lightweight, batch=B)
                files = [out]
                if a.fp16_weights:
                    files.append(to_fp16_weights(out, a.out / f"{name}.fp16.tflite"))
                for f in files:
                    manifest["files"][f.name] = {"kind": "dit", "variant": v, "bytes": f.stat().st_size,
                                                 "sha256": sha256(f), "checkpoint_step": md.get("checkpoint_step"),
                                                 "steps": VARIANT_STEPS[v], "family": VARIANT_FAMILY[v]}
                    if B > 1:
                        manifest["files"][f.name]["batch"] = B
                    if v in MASK_VARIANTS:
                        manifest["files"][f.name]["attributes"] = attributes_out(v, a.source)
                if B > 1:
                    continue   # the I/O spec below is per-sample; a batched file only adds a leading dimension
                io = dit_io(spec)
                if v.startswith("anime"):
                    n = VARIANT_STEPS[v]
                    io["sampling"].update(steps=n, times=f"3u/(1+2u), u = linspace(1,0,{n + 1});  dt = t_i - t_{{i+1}}")
                    io["guidance"] = {"attribute_cfg": 3.0, "pose_guidance": 1.5,
                                      "note": "baked into the weights (the anime web feed runs without a silhouette: pose_present = 0)"}
                    m = manifest.setdefault("models", {}).setdefault("anime", {
                        "name": "Anime Aspen Refine", "hf": "bucket heyanzhuo/samples : train-anime-aspen-refine/{cfg6,cfg12}/ema.pt",
                        "note": "EMA of the refined anime students (HF bucket); 6-step (cfg6) and 12-step (cfg12), vocabulary attributes-anime.json, "
                                "decoded with the ORIGINAL TAEF2 (legit-taef2-base-decoder.tflite)",
                        "params": n_params, "source_sha256": {}})
                    m["source_sha256"][VARIANTS[v][0].split("/")[-1]] = md.get("source_sha256")
                    m["checkpoint_step"] = {**m.get("checkpoint_step", {}), VARIANTS[v][0].split("/")[-1]: md.get("checkpoint_step")}
                if v in MASK_VARIANTS:
                    # own vocabulary -> own I/O spec; the top-level "dit" keeps describing the original students
                    io["attributes"] = attributes_out(v, a.source)
                    manifest.setdefault("dit_variants", {})[v] = io
                    manifest.setdefault("dit", io)
                else:
                    manifest["dit"] = io
                    manifest.setdefault("dit_variants", {})[v] = io

    if any(x.startswith("taef2") for x in a.parts) and not a.tiny:
        from legit_litert.taef2 import resolve_taef2
        want = tuple(x.split("-")[1] for x in a.parts if x.startswith("taef2"))
        taef2_dir = (fetch.fetch_taef2(a.source / "taef2", reference_code=False, variants=(a.taef2_variant,))
                     if not a.no_download else a.source / "taef2")
        weights = resolve_taef2(taef2_dir, a.taef2_variant)
        spec_hw = manifest.get("dit", {}).get("latent_nhwc", [1, 36, 24, 32])[1:3]
        print(f"[taef2:{a.taef2_variant}]", weights, flush=True)
        for B in a.batch:
            for part, f in convert_taef2(taef2_dir, a.out, tuple(spec_hw), want, a.lightweight, a.taef2_variant, batch=B).items():
                if a.taef2_variant == "base":
                    # the original madebyollin/taef2 (used by the anime students) must never overwrite the distilled files
                    f = f.rename(f.with_name(f.name.replace("legit-taef2-", "legit-taef2-base-", 1)))
                manifest["files"][f.name] = {"kind": f"taef2-{part}", "bytes": f.stat().st_size, "sha256": sha256(f),
                                             "taef2_variant": a.taef2_variant, **({"batch": B} if B > 1 else {})}
        info = manifest.setdefault("taef2", {})
        if a.taef2_variant == "base":
            # keep the distilled TAEF2's description untouched, record the original one next to it
            # merge, don't overwrite: a decoder-only run (e.g. `--parts taef2-decoder --batch 2 4`) must keep the encoder's record
            prev = info.get("base", {}).get("weights", {})
            info["base"] = {"source": "https://huggingface.co/madebyollin/taef2 (MIT) - the ORIGINAL tiny autoencoder, used by the anime students",
                            "files": {"decoder": "legit-taef2-base-decoder.tflite", "encoder": "legit-taef2-base-encoder.tflite"},
                            "weights": {**prev, **{part: {"variant": "base", "file": weights.name, "sha256": sha256(weights)} for part in want}}}
            want = ()
        # a partial re-conversion (e.g. decoder only) must not claim the other half came from the same weights
        info.setdefault("weights", {})
        for part in want:
            info["weights"][part] = {"variant": a.taef2_variant, "file": weights.name, "sha256": sha256(weights)}
        if a.taef2_variant != "base":
          info.update({
              "source": ("heyanzhuo/Legit-DiT taef2-distill.safetensors (TAEF2 decoder fine-tuned on Legit-DiT data; "
                         "encoder weights identical to madebyollin/taef2, MIT)" if a.taef2_variant == "distill"
                         else "https://huggingface.co/madebyollin/taef2 (MIT)"),
              "decoder": {"input": "latent NHWC normalised (1,H,W,32) - same tensor the DiT outputs", "output": "RGB NHWC ~[-1,1] (not clamped)"},
              "encoder": {"input": "RGB NHWC in [-1,1]", "output": "normalised latent NHWC"},
              "note": "same latent API as the FLUX.2 VAE; no BatchNorm folding needed (taef2 is trained on the normalised latent)",
          })

    if a.parts and any(x.startswith("vae") for x in a.parts):
        want = tuple(x.split("-")[1] for x in a.parts if x.startswith("vae"))
        spec_hw = manifest.get("dit", {}).get("latent_nhwc", [1, 36, 24, 32])[1:3]
        print("[vae]", vae_dir, flush=True)
        outs = convert_vae(vae_dir, a.out, tuple(spec_hw), want, a.lightweight)
        for part, f in outs.items():
            files = [f]
            if a.fp16_weights:
                files.append(to_fp16_weights(f, f.with_name(prefix + f.stem + ".fp16.tflite")))
            if prefix:
                new = f.with_name(prefix + f.name)
                f.rename(new)
                files[0] = new
            for g in files:
                manifest["files"][g.name] = {"kind": f"vae-{part}", "bytes": g.stat().st_size, "sha256": sha256(g)}
        manifest["vae"] = {"decoder": {"input": "latent NHWC normalised (1,H,W,32)", "output": "RGB NHWC in [-1,1]"},
                           "encoder": {"input": "RGB NHWC in [-1,1]", "output": "normalised latent NHWC"},
                           "bn": "folded into the graph"}

    if schema_path and schema_path.exists():
        shutil.copy(schema_path, a.out / "attributes.json")
        manifest["attributes"] = Schema.load(schema_path).describe()
    anime_schema = a.source / ANIME_ATTRIBUTES_SRC
    if not a.tiny and any(v.startswith("anime") for v in a.variants) and anime_schema.exists():
        shutil.copy(anime_schema, a.out / ANIME_ATTRIBUTES_OUT)
    mask_schema = a.source / MASK_ATTRIBUTES_SRC
    if not a.tiny and any(v in MASK_VARIANTS for v in a.variants) and mask_schema.exists():
        shutil.copy(mask_schema, a.out / MASK_ATTRIBUTES_OUT)   # the vocabulary lives in that file, not in the manifest
    vinca_schema = a.source / VINCA_ATTRIBUTES_SRC
    if not a.tiny and any(v.startswith("vinca") for v in a.variants) and vinca_schema.exists() \
            and any(attributes_out(v, a.source) == VINCA_ATTRIBUTES_OUT for v in a.variants):
        shutil.copy(vinca_schema, a.out / VINCA_ATTRIBUTES_OUT)
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"done in {time.time() - t0:.0f}s ->", a.out)


if __name__ == "__main__":
    main()
