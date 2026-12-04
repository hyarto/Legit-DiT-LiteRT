#!/usr/bin/env python
"""Verify converted models against the original PyTorch implementation (CPU) and audit them for GPU use.

    python scripts/verify.py --source Legit-DiT --out dist                # real
    python scripts/verify.py --tiny --source Legit-DiT --out dist-tiny    # smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from legit_litert.audit import audit  # noqa: E402
from legit_litert.verify import verify_dit, verify_vae  # noqa: E402

VARIANTS = {"original": ("cfg8.safetensors", "legit-dit-original-cfg8"),
            "maskrefine": ("mask-refine/cfg8.safetensors", "legit-dit-maskrefine-cfg8")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=Path("Legit-DiT"))
    p.add_argument("--out", type=Path, default=Path("dist"))
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--fp16-sim", action="store_true", help="also run the PyTorch modules in fp16 (GPU proxy)")
    p.add_argument("--skip-tflite", action="store_true", help="only compare the PyTorch re-implementation")
    a = p.parse_args(argv)
    prefix = "tiny-" if a.tiny else ""
    report = {}
    for v in a.variants:
        ckpt = (a.out / "_tiny_src" / VARIANTS[v][0]) if a.tiny else a.source / VARIANTS[v][0]
        tfl = None if a.skip_tflite else a.out / f"{prefix}{VARIANTS[v][1]}.tflite"
        print(f"[dit:{v}]", flush=True)
        report[f"dit-{v}"] = verify_dit(ckpt, tfl, a.source)
        if tfl:
            report[f"dit-{v}"]["audit"] = audit(str(tfl))
        for c in report[f"dit-{v}"]["cases"]:
            print("  seed", c["seed"], "pose", c["pose"], {k: round(x["max_abs"], 6) for k, x in c.items() if isinstance(x, dict)})
        print("  fp16 ranges:", report[f"dit-{v}"].get("fp16_ranges"))
    vae_dir = (a.out / "_tiny_src" / "vae") if a.tiny else a.source / "vae"
    dec = None if a.skip_tflite else a.out / f"{prefix}legit-vae-decoder.tflite"
    enc = None if a.skip_tflite else a.out / f"{prefix}legit-vae-encoder.tflite"
    print("[vae]", flush=True)
    report["vae"] = verify_vae(vae_dir, dec if dec and dec.exists() else None, enc if enc and enc.exists() else None)
    for k, x in report["vae"].items():
        print(" ", k, {m: round(val, 6) for m, val in x.items()})
    for f in (dec, enc):
        if f and f.exists():
            report[f"audit-{f.stem}"] = audit(str(f))
    if a.fp16_sim:
        from legit_litert.verify import fp16_sim
        first = a.variants[0]
        ckpt0 = (a.out / "_tiny_src" / VARIANTS[first][0]) if a.tiny else a.source / VARIANTS[first][0]
        report["fp16_sim"] = fp16_sim(ckpt0, vae_dir)
        print("fp16 sim:", {k: {m: (round(x, 5) if isinstance(x, float) else x) for m, x in v.items()}
                            for k, v in report["fp16_sim"].items()})
    (a.out / "verify_report.json").write_text(json.dumps(report, indent=1, default=str))
    print("report ->", a.out / "verify_report.json")


if __name__ == "__main__":
    main()
