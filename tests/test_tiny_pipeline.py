"""Smoke test: tiny random weights, same architecture.  Needs `python -m legit_litert.fetch` code files
(set LEGIT_ORIGINAL to the folder containing qwq_dit/ and qwq_high/, default ./Legit-DiT)."""
import os
from pathlib import Path

import pytest

ROOT = Path(os.environ.get("LEGIT_ORIGINAL", "Legit-DiT"))
pytestmark = pytest.mark.skipif(not (ROOT / "qwq_high" / "model.py").exists(),
                                reason="original reference code not downloaded")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from legit_litert.convert import convert_dit, convert_vae
    from legit_litert.tiny import make_tiny_dit, make_tiny_vae

    d = tmp_path_factory.mktemp("tiny")
    ckpt = make_tiny_dit(d / "dit.safetensors", ROOT, seed=1)
    vae = make_tiny_vae(d / "vae")
    tfl = convert_dit(ckpt, d / "dit.tflite")
    outs = convert_vae(vae, d, parts=("decoder", "encoder"))
    return ckpt, vae, tfl, outs


def test_dit_matches_original(tiny):
    from legit_litert.verify import verify_dit

    ckpt, _, tfl, _ = tiny
    rep = verify_dit(ckpt, tfl, ROOT)
    for c in rep["cases"]:
        assert c["torch_gpu_friendly_vs_original"]["max_abs"] < 1e-4
        assert c["tflite_vs_original"]["max_abs"] < 1e-3


def test_vae_matches_diffusers(tiny):
    from legit_litert.verify import verify_vae

    _, vae, _, outs = tiny
    rep = verify_vae(vae, outs["decoder"], outs["encoder"])
    assert all(v["max_abs"] < 1e-3 for v in rep.values())


def test_gpu_audit_clean(tiny):
    from legit_litert.audit import audit

    _, _, tfl, outs = tiny
    for f in (tfl, outs["decoder"], outs["encoder"]):
        r = audit(str(f))
        assert not r["ops_to_check"] and not r["n_rank_gt4"] and not r["wide_dtype"] and not r["dynamic_shape"]
