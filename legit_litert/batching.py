"""Batched-export helpers: parity (batched vs single), CPU throughput, activation-memory estimate.

A ``-b<N>`` file has the same weights as the b1 file but N independent samples per call (every input / the output has N as
its leading dimension: each sample has its own t, dt, attributes, pose mask and ``pose_present``).
"""
from __future__ import annotations

import time

import numpy as np

from .ops import time_features
from .runtime import TFLiteModel


def _rand_inputs(details: dict, seed: int):
    """Random but valid inputs for any signature of a DiT file (shapes taken from the model itself)."""
    r = np.random.default_rng(seed)
    out = {}
    b = next(iter(details.values()))["shape"][0]
    for k, d in details.items():
        shp = tuple(int(s) for s in d["shape"])
        if k in ("x", "latent"):
            out[k] = r.standard_normal(shp).astype(np.float32)
        elif k == "image":
            out[k] = (r.random(shp) * 2 - 1).astype(np.float32)
        elif k in ("time_feat", "step_feat"):
            v = r.uniform(0.05, 1.0, size=b) if k == "time_feat" else r.uniform(0.02, 0.3, size=b)
            out[k] = time_features(v)
        elif k.endswith("onehot"):
            a = np.zeros(shp, np.float32)
            for i in range(shp[0]):
                for f in range(shp[1]):
                    a[i, f, r.integers(0, max(2, shp[2] // 2))] = 1
            out[k] = a
        elif k == "pose_mask":
            m = (r.random(shp) > 0.5).astype(np.float32)
            out[k] = m
        elif k == "pose_present":
            out[k] = (r.random(shp) > 0.4).astype(np.float32)
        else:
            out[k] = r.standard_normal(shp).astype(np.float32)
    return out


def _slice(inp: dict, i: int):
    return {k: v[i:i + 1] for k, v in inp.items()}


def verify_batched(single_path, batched_path, seed: int = 0, threads: int = 2):
    """Run N distinct samples through the b1 file one by one and through the bN file at once; compare per slot."""
    one, many = TFLiteModel(single_path, threads), TFLiteModel(batched_path, threads)
    inp = _rand_inputs(many.inputs, seed)
    n = next(iter(inp.values())).shape[0]
    got = many(**inp)
    got = got if isinstance(got, np.ndarray) else next(iter(got.values()))
    diffs, refs = [], []
    for i in range(n):
        ref = one(**_slice(inp, i))
        ref = ref if isinstance(ref, np.ndarray) else next(iter(ref.values()))
        diffs.append(float(np.abs(got[i:i + 1] - ref).max()))
        refs.append(float(np.abs(ref).mean()))
    # slots must really be independent: swapping two samples swaps the outputs
    if n > 1:
        sw = {k: np.concatenate([v[1:2], v[0:1], v[2:]]) for k, v in inp.items()}
        g2 = many(**sw)
        g2 = g2 if isinstance(g2, np.ndarray) else next(iter(g2.values()))
        indep = float(max(np.abs(g2[0] - got[1]).max(), np.abs(g2[1] - got[0]).max()))
    else:
        indep = 0.0
    return {"batch": n, "max_abs_per_slot": diffs, "max_abs": max(diffs), "ref_absmean": float(np.mean(refs)),
            "swap_independence_max_abs": indep}


def bench_cpu(path, runs: int = 5, threads: int = 2, seed: int = 0):
    m = TFLiteModel(path, threads)
    inp = _rand_inputs(m.inputs, seed)
    n = next(iter(inp.values())).shape[0]
    m(**inp)  # warm-up
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); m(**inp); ts.append(time.perf_counter() - t)
    med = float(np.median(ts))
    return {"batch": n, "ms_per_call": med * 1e3, "ms_per_sample": med * 1e3 / n}


def act_peak_bytes(path) -> dict:
    """Peak bytes of simultaneously-live non-constant tensors (float32, in execution order) – an upper-ish bound of what a
    delegate needs for activations without any buffer sharing tricks beyond liveness.  Also the biggest single tensor."""
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(path))
    it.allocate_tensors()
    det = {d["index"]: d for d in it.get_tensor_details()}
    ops = it._get_ops_details()

    def nbytes(i):
        d = det[i]
        return int(np.prod(d["shape"])) * np.dtype(d["dtype"]).itemsize

    def is_const(i):
        # weights: tensors that have data in the flatbuffer are not reported by the API, but they are never the output of an op
        return i not in produced and i not in graph_inputs

    graph_inputs = {d["index"] for d in it.get_input_details()}
    graph_outputs = {d["index"] for d in it.get_output_details()}
    produced = {o for op in ops for o in op["outputs"] if o >= 0}
    first, last = {}, {}
    for k, op in enumerate(ops):
        for o in op["outputs"]:
            if o >= 0:
                first.setdefault(o, k); last[o] = max(last.get(o, k), k)
        for i in op["inputs"]:
            if i >= 0 and not is_const(i):
                last[i] = max(last.get(i, k), k)
                first.setdefault(i, 0)
    for i in graph_outputs:
        last[i] = len(ops)
    events = np.zeros(len(ops) + 2, np.int64)
    biggest = 0
    for i, f in first.items():
        sz = nbytes(i)
        biggest = max(biggest, sz)
        events[f] += sz
        events[last[i] + 1] -= sz
    return {"peak": int(np.cumsum(events).max()), "biggest_tensor": int(biggest), "ops": len(ops)}
