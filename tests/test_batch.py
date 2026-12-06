"""Batched export (tiny random weights, same architecture): the bN graph == N independent b1 runs, slots are independent."""
import os
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("LEGIT_ORIGINAL", "Legit-DiT"))
pytestmark = pytest.mark.skipif(not (ROOT / "qwq_high" / "model.py").exists(), reason="original reference code not downloaded")


def test_batched_dit_matches_single(tmp_path):
    from legit_litert.batching import verify_batched
    from legit_litert.convert import convert_dit
    from legit_litert.tiny import make_tiny_dit

    ckpt = make_tiny_dit(tmp_path / "dit.safetensors", ROOT, seed=1)
    b1 = convert_dit(ckpt, tmp_path / "b1.tflite")
    b3 = convert_dit(ckpt, tmp_path / "b3.tflite", batch=3)
    rep = verify_batched(b1, b3)
    assert rep["batch"] == 3
    assert rep["max_abs"] < 1e-4
    assert rep["swap_independence_max_abs"] < 1e-4
