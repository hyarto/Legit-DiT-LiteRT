#!/usr/bin/env python
"""Batched files vs the b1 file (parity + CPU throughput + activation-memory estimate).

    python scripts/verify_batch.py --single dist/legit-dit-original-cfg4.tflite --batched dist/legit-dit-original-cfg4-b4.tflite
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legit_litert.batching import act_peak_bytes, bench_cpu, verify_batched  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--single", required=True, type=Path)
    p.add_argument("--batched", nargs="+", required=True, type=Path)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, help="write the report as JSON")
    a = p.parse_args(argv)
    rep = {"single": {"file": a.single.name, "cpu": bench_cpu(a.single, a.runs, a.threads), "memory": act_peak_bytes(a.single)}, "batched": []}
    print(json.dumps(rep["single"], indent=1), flush=True)
    for f in a.batched:
        r = {"file": f.name, "parity": verify_batched(a.single, f, threads=a.threads), "cpu": bench_cpu(f, a.runs, a.threads), "memory": act_peak_bytes(f)}
        r["cpu"]["speedup_vs_b1"] = rep["single"]["cpu"]["ms_per_sample"] / r["cpu"]["ms_per_sample"]
        rep["batched"].append(r)
        print(json.dumps(r, indent=1), flush=True)
    if a.out:
        a.out.write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
