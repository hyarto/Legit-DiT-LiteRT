"""Download the pieces of heyanzhuo/Legit-DiT that the converter needs.

Only plain HTTPS is used (no huggingface_hub dependency).  Files are fetched
into ``--dest`` (default ``./Legit-DiT``) keeping the repo layout:

    Legit-DiT/
      cfg8.safetensors                   original    student, CFG 8
      mask-refine/cfg8.safetensors       mask-refine student, CFG 8
      cfg4.safetensors                   original    student, CFG 4 (4-step distilled; feed mode)
      vae/{config.json,diffusion_pytorch_model.safetensors}
      cache/attributes.json              attribute vocabulary
      configs/student.json
      qwq_dit/model.py, qwq_high/model.py  (reference PyTorch code, parity tests only)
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
    "condition.example.json",
]
WEIGHTS = {
    "original": "cfg8.safetensors",
    "mask-refine": "mask-refine/cfg8.safetensors",
    "original-cfg4": "cfg4.safetensors",
    "vae": "vae/diffusion_pytorch_model.safetensors",
}


def download(rel: str, dest: Path, token: str | None = None) -> Path:
    out = dest / rel
    if out.exists() and out.stat().st_size > 0:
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


def fetch(dest: Path, what=("original", "mask-refine", "vae")) -> Path:
    dest = Path(dest)
    for rel in SMALL:
        download(rel, dest)
    for key in what:
        download(WEIGHTS[key], dest)
    return dest


TAEF2_URL = "https://huggingface.co/madebyollin/taef2/resolve/main/taef2.safetensors"
TAESD_PY_URL = "https://raw.githubusercontent.com/madebyollin/taesd/refs/heads/main/taesd.py"


def fetch_taef2(dest: Path, reference_code: bool = True) -> Path:
    """Download ``taef2.safetensors`` (MIT) into ``dest`` (+ the original ``taesd.py``, only for parity checks)."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for url, name in [(TAEF2_URL, "taef2.safetensors")] + ([(TAESD_PY_URL, "taesd.py")] if reference_code else []):
        out = dest / name
        if out.exists() and out.stat().st_size > 0:
            continue
        print(f"downloading {url} ...", flush=True)
        tmp = out.with_suffix(out.suffix + ".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(out)
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=Path("Legit-DiT"))
    p.add_argument("--what", nargs="+", default=["original", "mask-refine", "vae"],
                   choices=sorted(WEIGHTS))
    p.add_argument("--taef2", action="store_true", help="only fetch madebyollin/taef2 into <dest>/taef2")
    a = p.parse_args(argv)
    if a.taef2:
        print(fetch_taef2(a.dest / "taef2"))
        return 0
    print(fetch(a.dest, a.what))


if __name__ == "__main__":
    sys.exit(main())
