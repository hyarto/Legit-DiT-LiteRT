#!/usr/bin/env python
"""Write ``act_peak_bytes`` (peak live activation bytes of ONE sample, float32, from a liveness pass over the tflite graph)
into manifest.json for the files given.  The web demo's memory budget uses it (weights are the file size).

    python scripts/add_memory_to_manifest.py --manifest dist/manifest.json dist/*.tflite
A ``-b<N>`` file also fills in its b1 sibling when that has no entry yet (activations scale linearly with N – checked by verify_batch.py).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from legit_litert.batching import act_peak_bytes  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("files", nargs="+", type=Path)
    a = p.parse_args(argv)
    m = json.loads(a.manifest.read_text())
    for f in a.files:
        meta = m["files"].get(f.name)
        if meta is None:
            print("skip (not in manifest):", f.name); continue
        b = int(meta.get("batch", 1))
        per = act_peak_bytes(f)["peak"] // b
        meta["act_peak_bytes"] = per
        sib = re.sub(r"-b\d+\.tflite$", ".tflite", f.name)
        if sib != f.name and sib in m["files"] and "act_peak_bytes" not in m["files"][sib]:
            m["files"][sib]["act_peak_bytes"] = per
        print(f"{f.name}: {per / 1e6:.1f} MB per sample")
    a.manifest.write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
