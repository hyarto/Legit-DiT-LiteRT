"""fp16 safety of the shared norms: residual streams with 'massive activations' (|x| > 256) must not overflow.

fp16 tops out at 65504, so a naive ``(x - mean) ** 2`` is inf as soon as |x - mean| >= 256.  The Vinca checkpoints
published after the ten-epoch continuation reach |x| ~ 400 from bottleneck.0 on; with the naive norm the fp16 DiT
output drifted by ~3 % (rel. L2) while the old weights were at 0.1 %.
"""
import torch

from legit_litert.ops import token_norm


def _reference(x, eps):
    x = x.double()
    d = x - x.mean(-1, keepdim=True)
    return d * torch.rsqrt((d * d).mean(-1, keepdim=True) + eps)


def test_token_norm_matches_plain_layernorm_fp32():
    x = torch.randn(2, 54, 768) * 3
    x[:, :, 5] += 350.0   # massive activation channel
    ref = torch.nn.functional.layer_norm(x.double(), (768,), eps=1e-6)
    assert (token_norm(x, 1e-6).double() - ref).abs().max() < 1e-5


def test_token_norm_fp16_survives_massive_activations():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 54, 768, generator=g) * 1.5
    x[:, :, 5] += 380.0
    x[:, 3, 100] -= 420.0
    out = token_norm(x.half(), 1e-6).float()
    assert torch.isfinite(out).all()
    ref = _reference(x, 1e-6).float()
    assert ((out - ref).norm() / ref.norm()) < 5e-3
