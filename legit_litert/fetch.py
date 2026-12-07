"""Download the pieces of heyanzhuo/Legit-DiT that the converter needs.

Only plain HTTPS is used (no huggingface_hub dependency).  Files are fetched
into ``--dest`` (default ``./Legit-DiT``) keeping the repo layout:

    Legit-DiT/
      cfg8.safetensors                   original    student, CFG 8
      mask-refine/cfg8.safetensors       mask-refine student (Feather Mix V2), CFG 8
      mask-refine/cfg4.safetensors       mask-refine student (Feather Mix V2), CFG 4 (4-step; feed mask mode)
      mask-refine/cache/attributes.json  mask-refine has its OWN (expanded) attribute vocabulary
      mask-refine/configs/student.json
      mask-refine/leg-mask/*             leg rig + feather mask generator (ported to web/src/lib/legrig.ts)
      cfg4.safetensors                   original    student, CFG 4 (4-step distilled; feed mode)
      vae/{config.json,diffusion_pytorch_model.safetensors}
      cache/attributes.json              attribute vocabulary
      configs/student.json
      vinca/cfg8.safetensors             Vinca (middle-resolution DiT blocks, 76.8M), CFG 8 / 8-step student
      vinca/cfg4.safetensors             Vinca CFG 4 / 4-step student
      vinca/cache/attributes.json        Vinca vocabulary (identical to mask-refine's at the time of writing)
      vinca/configs/student.json
      qwq_dit/model.py, qwq_high/model.py, qwq_high/student_capacity.py  (reference PyTorch code, parity tests only)
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

REPO = "heyanzhuo/Legit-DiT"
BASE = f"https://huggingface.co/{REPO}/resolve/main"

SMALL = [
    "configs/student.json",
    "cache/attributes.json",
    "vae/config.json",
    "qwq_dit/__init__.py",
    "qwq_dit/model.py",
    "qwq_high/__init__.py",
    "qwq_high/model.py",
    "qwq_high/student_capacity.py",
    "condition.example.json",
    "mask-refine/configs/student.json",
    "mask-refine/cache/attributes.json",
    "mask-refine/manifest.json",
    "mask-refine/leg-mask/README.md",
    "mask-refine/leg-mask/generate_mask.py",
    "mask-refine/leg-mask/leg_rig.py",
    "mask-refine/leg-mask/requirements.txt",
    "vinca/configs/student.json",
    "vinca/cache/attributes.json",
    "vinca/manifest.json",
]
WEIGHTS = {
    "original": "cfg8.safetensors",
    "mask-refine": "mask-refine/cfg8.safetensors",
    "mask-refine-cfg4": "mask-refine/cfg4.safetensors",
    "original-cfg4": "cfg4.safetensors",
    "vinca": "vinca/cfg8.safetensors",
    "vinca-cfg4": "vinca/cfg4.safetensors",
    "vae": "vae/diffusion_pytorch_model.safetensors",
}


def download(rel: str, dest: Path, token: str | None = None, force: bool = False) -> Path:
    out = dest / rel
    if out.exists() and out.stat().st_size > 0 and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"{BASE}/{rel}")
    token = token or os.environ.get("HF_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    tmp = out.with_suffix(out.suffix + ".part")
    print(f"downloading {rel} ...", flush=True)
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(out)
    return out


def fetch(dest: Path, what=("original", "mask-refine", "vae"), force: bool = False) -> Path:
    """``force`` re-downloads files that already exist (use it after the HF repo was updated)."""
    dest = Path(dest)
    for rel in SMALL:
        download(rel, dest, force=force)
    for key in what:
        download(WEIGHTS[key], dest, force=force)
    return dest


TAEF2_URL = "https://huggingface.co/madebyollin/taef2/resolve/main/taef2.safetensors"
# TAEF2 decoder fine-tuned on Legit-DiT's own data (encoder weights are identical to the original taef2)
TAEF2_DISTILL_URL = f"{BASE}/taef2-distill.safetensors"
TAESD_PY_URL = "https://raw.githubusercontent.com/madebyollin/taesd/refs/heads/main/taesd.py"
# variant -> (file name inside <dest>/taef2, url).  ``distill`` is what the web demo ships.
TAEF2_FILES = {
    "distill": ("taef2-distill.safetensors", TAEF2_DISTILL_URL),
    "base": ("taef2.safetensors", TAEF2_URL),
}


def fetch_taef2(dest: Path, reference_code: bool = True, variants=("distill",)) -> Path:
    """Download TAEF2 weights into ``dest``: ``distill`` = our fine-tuned decoder (heyanzhuo/Legit-DiT),
    ``base`` = the original madebyollin/taef2 (MIT).  Also ``taesd.py`` (only used for parity checks)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    todo = [TAEF2_FILES[v][::-1] for v in variants] + ([(TAESD_PY_URL, "taesd.py")] if reference_code else [])
    for url, name in todo:
        out = dest / name
        if out.exists() and out.stat().st_size > 0:
            continue
        print(f"downloading {url} ...", flush=True)
        tmp = out.with_suffix(out.suffix + ".part")
        req = urllib.request.Request(url)
        token = os.environ.get("HF_TOKEN") if "huggingface.co/heyanzhuo" in url else None
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(out)
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=Path("Legit-DiT"))
    p.add_argument("--what", nargs="+", default=["original", "mask-refine", "vae"],
                   choices=sorted(WEIGHTS))
    p.add_argument("--force", action="store_true", help="re-download files that already exist (HF repo updated)")
    p.add_argument("--taef2", action="store_true", help="only fetch TAEF2 weights into <dest>/taef2")
    p.add_argument("--taef2-variants", nargs="+", default=["distill", "base"], choices=sorted(TAEF2_FILES),
                   help="distill = fine-tuned decoder from heyanzhuo/Legit-DiT, base = madebyollin/taef2")
    a = p.parse_args(argv)
    if a.taef2:
        print(fetch_taef2(a.dest / "taef2", variants=tuple(a.taef2_variants)))
        return 0
    print(fetch(a.dest, a.what, force=a.force))


if __name__ == "__main__":
    sys.exit(main())
