#!/usr/bin/env python
"""Register the Real-ESRGAN x4v3 (t128, fp16 weights) super-resolution model in <dist>/manifest.json.

The model itself comes from  hyarto/depthpro2-litert-android  (tools/export_realesrgan.py, pre-release
`prerelease`).  That repo is private, so the file is mirrored as an asset of *this* repo's pre-release;
the browser then loads it through the same /api/asset edge proxy as every other weight.

    python scripts/add_esrgan_to_manifest.py --dist dist --model realesr-general-x4v3-t128-fp16.tflite \
        --info realesrgan-x4v3-t128-fp16.json
"""
import argparse, hashlib, json, shutil
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--dist", type=Path, default=Path("dist"))
p.add_argument("--model", type=Path, required=True)
p.add_argument("--info", type=Path, help="JSON report written by export_realesrgan.py")
a = p.parse_args()

dst = a.dist / a.model.name
if a.model.resolve() != dst.resolve():
    shutil.copy(a.model, dst)
m = json.loads((a.dist / "manifest.json").read_text())
info = json.loads(a.info.read_text()) if a.info else {}
m["files"][dst.name] = {"kind": "esrgan", "bytes": dst.stat().st_size, "sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}
m["esrgan"] = {
    "file": dst.name, "scale": info.get("scale", 4), "tile": info.get("tile", 128),
    "input": "NHWC float32 RGB in [0,1], shape (1,T,T,3)", "output": "NHWC float32 RGB ~[0,1], shape (1,4T,4T,3) (clamp on the host)",
    "source": "xinntao/Real-ESRGAN realesr-general-x4v3 (BSD-3) exported by depthpro2-litert-android/tools/export_realesrgan.py",
    "max_abs_err_vs_torch": info.get("max_abs_err_vs_torch"),
}
(a.dist / "manifest.json").write_text(json.dumps(m, indent=1))
print("registered", dst.name)
