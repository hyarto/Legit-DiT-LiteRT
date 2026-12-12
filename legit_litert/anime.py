"""Anime Aspen Refine students (``heyanzhuo/samples`` HF *bucket*, ``train-anime-aspen-refine/{cfg6,cfg12}``).

The anime students have the same network family as the mask-refine Aspen (ConvNeXt at 18x12, DiT blocks at 9x6, same
I/O) but their own widths (208 / 416 / 704, depths 3 / 4 / 8, 11 heads, 88.6M params) and their own vocabulary
(``cache/attributes.json``: 3 global + 15 local fields).  They are shipped as a training checkpoint ``ema.pt``
(``{"model": state_dict, "run": {...config...}, "progress": (step, ...), "averaging": {...}}``) instead of a
``.safetensors`` file with the run config in its metadata, so this module

* downloads the files from the bucket (plain HTTPS, no ``huggingface_hub``),
* rewrites ``ema.pt`` as ``<dest>/anime/<name>.safetensors`` with ``run`` / ``checkpoint_step`` in the metadata - exactly the
  layout ``legit_litert.dit.read_checkpoint`` expects - so the normal converter / verifier work unchanged.

    python -m legit_litert.anime --dest Legit-DiT            # download + rewrite cfg6 and cfg12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BUCKET = "https://huggingface.co/buckets/heyanzhuo/samples/resolve/train-anime-aspen-refine"
NAMES = ("cfg6", "cfg12")
SMALL = ("config.json", "README.md", "cache/attributes.json", "pruning-report.json")
ATTRIBUTES_REL = "anime/cache/attributes.json"      # relative to the source dir (``Legit-DiT``)


def _get(url: str, out: Path, force=False) -> Path:
    if out.exists() and out.stat().st_size > 0 and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    print(f"downloading {url} ...", flush=True)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(out)
    return out


def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def pt_to_safetensors(pt: Path, out: Path, source: str = "") -> Path:
    """``ema.pt`` -> safetensors whose metadata carries the run config (``run`` JSON) and the optimiser step."""
    import torch
    from safetensors.torch import save_file

    ck = torch.load(str(pt), map_location="cpu", weights_only=False)
    sd = {k: v.detach().to(torch.float32).contiguous() for k, v in ck["model"].items()}
    run = ck["run"]
    step = ck.get("progress", (None,))[0]
    md = {"run": json.dumps(run, default=str), "checkpoint_step": str(step), "format": "pt-ema-converted",
          "source": source, "source_sha256": sha256(pt)}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out), metadata=md)
    print(f"  {pt.name} -> {out}  ({len(sd)} tensors, step {step})", flush=True)
    return out


def fetch_anime(dest: Path, names=NAMES, force=False) -> Path:
    """Download the ``ema.pt`` of each student (+ config / vocabulary) into ``<dest>/anime-src/<name>/`` and write
    ``<dest>/anime/<name>.safetensors`` + ``<dest>/anime/cache/attributes.json`` (the vocabulary is shared)."""
    dest = Path(dest)
    for n in names:
        src = dest / "anime-src" / n
        for rel in ("ema.pt", *SMALL):
            _get(f"{BUCKET}/{n}/{rel}", src / rel, force)
        st = dest / "anime" / f"{n}.safetensors"
        if force or not st.exists():
            pt_to_safetensors(src / "ema.pt", st, source=f"{BUCKET}/{n}/ema.pt")
    attrs = dest / ATTRIBUTES_REL
    attrs.parent.mkdir(parents=True, exist_ok=True)
    first = dest / "anime-src" / names[0] / "cache" / "attributes.json"
    for n in names[1:]:   # a vocabulary mismatch between the two students would make one of them unusable
        if (dest / "anime-src" / n / "cache" / "attributes.json").read_bytes() != first.read_bytes():
            raise SystemExit(f"{n}: attributes.json differs from {names[0]}'s")
    attrs.write_bytes(first.read_bytes())
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=Path("Legit-DiT"))
    p.add_argument("--names", nargs="+", default=list(NAMES), choices=list(NAMES))
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    print(fetch_anime(a.dest, tuple(a.names), a.force))


if __name__ == "__main__":
    sys.exit(main())
