"""Static GPU-delegate readiness audit of a .tflite file.

No GPU is needed.  It reports

* the op histogram and any op that is not in the (conservative) list of ops the
  LiteRT/TFLite GPU delegate (ML Drift / OpenCL / Metal / WebGPU) supports,
* tensors with rank > 4, int64/float64 tensors, and dynamic shapes
  (all of which usually force a CPU fallback or a partition split).

An op listed under "check" is not necessarily unsupported - the supported set
grows with each LiteRT release - but it is the first suspect when
``CompiledModel`` with ``Accelerator.GPU`` reports a fallback.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys

import numpy as np

GPU_OK = {
    "ADD", "SUB", "MUL", "DIV", "NEG", "ABS", "SQUARE", "SQRT", "RSQRT", "EXP", "LOG", "SIN", "COS",
    "POW", "MAXIMUM", "MINIMUM", "SQUARED_DIFFERENCE", "TANH", "LOGISTIC", "GELU", "HARD_SWISH", "RELU",
    "RELU6", "LEAKY_RELU", "PRELU", "ELU", "SOFTMAX", "MEAN", "SUM", "REDUCE_MAX",
    "CONV_2D", "DEPTHWISE_CONV_2D", "TRANSPOSE_CONV", "FULLY_CONNECTED", "BATCH_MATMUL",
    "AVERAGE_POOL_2D", "MAX_POOL_2D", "CONCATENATION", "PAD", "PADV2", "MIRROR_PAD",
    "RESHAPE", "SQUEEZE", "EXPAND_DIMS", "TRANSPOSE", "SLICE", "STRIDED_SLICE", "SPLIT",
    "RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR", "SPACE_TO_DEPTH", "DEPTH_TO_SPACE",
    "DEQUANTIZE", "QUANTIZE", "CAST",
}


def audit(path: str) -> dict:
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=path)
    ops = it._get_ops_details()
    hist = collections.Counter(o["op_name"] for o in ops)
    tensors = it.get_tensor_details()
    big_rank, wide, dynamic = [], [], []
    for t in tensors:
        shape = list(t["shape"])
        sig = list(t.get("shape_signature", shape))
        if len(shape) > 4:
            big_rank.append((t["name"], shape))
        if t["dtype"] in (np.int64, np.float64):
            wide.append((t["name"], str(np.dtype(t["dtype"]))))
        if any(s < 0 for s in sig):
            dynamic.append((t["name"], sig))
    check = {k: v for k, v in hist.items() if k not in GPU_OK}
    size = sum(int(np.prod(t["shape"])) * np.dtype(t["dtype"]).itemsize for t in tensors) / 1e6
    return dict(path=path, num_ops=len(ops), op_histogram=dict(sorted(hist.items(), key=lambda kv: -kv[1])),
                ops_to_check=check, rank_gt4=big_rank[:20], n_rank_gt4=len(big_rank),
                wide_dtype=wide[:20], dynamic_shape=dynamic[:20],
                inputs=[(d["name"], list(d["shape"]), str(np.dtype(d["dtype"]))) for d in it.get_input_details()],
                outputs=[(d["name"], list(d["shape"]), str(np.dtype(d["dtype"]))) for d in it.get_output_details()],
                tensor_mb=round(size, 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+")
    p.add_argument("--json", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit 1 if anything suspicious is found")
    a = p.parse_args(argv)
    bad = False
    for m in a.models:
        r = audit(m)
        if a.json:
            print(json.dumps(r, indent=1, default=str))
        else:
            print(f"== {m}")
            print(f"   ops: {r['num_ops']}   tensors: {r['tensor_mb']} MB")
            print("   histogram:", ", ".join(f"{k}x{v}" for k, v in r["op_histogram"].items()))
            print("   ops to check:", r["ops_to_check"] or "none")
            print("   rank>4 tensors:", r["n_rank_gt4"], r["rank_gt4"][:3])
            print("   int64/float64:", r["wide_dtype"] or "none")
            print("   dynamic shapes:", r["dynamic_shape"] or "none")
            print("   inputs :", r["inputs"])
            print("   outputs:", r["outputs"])
        bad |= bool(r["ops_to_check"] or r["n_rank_gt4"] or r["wide_dtype"] or r["dynamic_shape"])
    return 1 if (a.strict and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
