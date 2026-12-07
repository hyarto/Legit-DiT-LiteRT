"""GPU-friendly re-implementation of the distilled Legit-DiT student (one sampling step).

``LegitDiTStep`` computes exactly what the original

    PoseQwQDiT.forward(x, t, global_ids, local_ids, pose_mask, pose_present, step_size=dt)

computes, but

* attribute embeddings + semantic basis + local projection are folded into
  constant tables, so the graph takes one-hot float inputs instead of int ids,
* sinusoidal time features are inputs (computed on host, see ``ops.time_features``),
* 2D RoPE is converted to the split-half form by permuting the q/k projection rows
  (and q/k RMSNorm weights) once at load time -> no 5D tensors in the graph,
* the 1/sqrt(head_dim) attention scale is folded into the q RoPE tables,
* ``+1`` of adaLN scale, ``sqrt(.5)`` of the skip connections are folded into weights,
* everything is NCHW rank<=4 with 1x1 convs; the converter turns that into NHWC.

The *Vinca* students (``middle_heads`` in the config) additionally run DiT blocks (self-attention over the attribute
tokens + the 18x12 grid) at the middle resolution instead of ConvNeXt blocks, with their own attribute-token table
(``middle_local_projection``, folded into a constant like the bottleneck one) and ``rope_theta`` 100; both are handled
here with the same tricks (split-half RoPE, folded scale, one-hot inputs), so the graph is still rank<=4 / GPU friendly.

``LegitDiTStep.from_checkpoint`` builds the module straight from the released
``*.safetensors`` (sizes are inferred from tensor shapes, so a tiny
random checkpoint with the same layout works too).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from .ops import ChannelLayerNorm, channel_norm, rms_norm, token_norm


# --------------------------------------------------------------------------- spec
@dataclass
class DiTSpec:
    in_channels: int
    latent_hw: tuple
    mask_hw: tuple
    widths: tuple
    depths: tuple
    cond_dim: int
    heads: int
    mlp_hidden: int
    global_sizes: list = field(default_factory=list)
    local_sizes: list = field(default_factory=list)
    global_pad: int = 0
    local_pad: int = 0
    time_dim: int = 256
    meta: dict = field(default_factory=dict)
    rope_theta: float = 10000.0
    middle_heads: int | None = None          # set -> DiT blocks (not ConvNeXt) at the middle resolution (Vinca)
    middle_mlp_hidden: int | None = None

    @property
    def head_dim(self):
        return self.widths[2] // self.heads

    @property
    def has_middle_dit(self):
        return self.middle_heads is not None

    @property
    def middle_head_dim(self):
        return self.widths[1] // self.middle_heads

    @property
    def middle_grid(self):
        return self.latent_hw[0] // 2, self.latent_hw[1] // 2

    @property
    def token_grid(self):
        return self.latent_hw[0] // 4, self.latent_hw[1] // 4

    @classmethod
    def from_state(cls, sd: dict, run: dict) -> "DiTSpec":
        cfg = run["config"]
        m = cfg["model"]
        if not m.get("step_conditioning", False):
            raise ValueError("Only the distilled students (step_conditioning=True) are supported")
        gs, ls = [], []
        i = 0
        while f"conditions.global_fields.{i}.weight" in sd:
            gs.append(sd[f"conditions.global_fields.{i}.weight"].shape[0]); i += 1
        i = 0
        while f"conditions.local_fields.{i}.weight" in sd:
            ls.append(sd[f"conditions.local_fields.{i}.weight"].shape[0]); i += 1
        gp = sd["conditions.global_basis"].shape[1] if "conditions.global_basis" in sd else max(gs)
        lp = sd["conditions.local_basis"].shape[1] if "conditions.local_basis" in sd else max(ls)
        c, h, w = cfg["latent_shape"]
        for k in sd:
            if k.startswith(("attribute_ple.", "bottleneck.0.moe.")) or ".moe." in k:
                raise ValueError(f"Unsupported capacity extension in checkpoint ({k}); only dense students are supported")
        mh, mm = m.get("middle_heads"), m.get("middle_mlp_hidden")
        if (mh is None) != (mm is None):
            raise ValueError("middle_heads and middle_mlp_hidden must be set together")
        return cls(c, (h, w), tuple(cfg["mask_size"]), tuple(m["widths"]), tuple(m["depths"]),
                   m["cond_dim"], m["heads"], m["mlp_hidden"], gs, ls, gp, lp,
                   meta=run, rope_theta=float(m.get("rope_theta", 10000.0)), middle_heads=mh, middle_mlp_hidden=mm)


def read_checkpoint(path):
    path = str(path)
    sd = load_file(path)
    with safe_open(path, framework="pt") as f:
        md = f.metadata() or {}
    run = json.loads(md["run"])
    return sd, run, md


# ------------------------------------------------------------------------ blocks
def _gelu(approx: bool):
    return nn.GELU(approximate="tanh" if approx else "none")


class ConvNeXtG(nn.Module):
    def __init__(self, width, cond_dim, gelu_approx=False):
        super().__init__()
        self.dw = nn.Conv2d(width, width, 7, padding=3, groups=width)
        self.fc1 = nn.Conv2d(width, width * 4, 1)
        self.act = _gelu(gelu_approx)
        self.fc2 = nn.Conv2d(width * 4, width, 1)
        self.condition = nn.Linear(cond_dim, 3 * width)

    def forward(self, x, cond):
        shift, scale, gate = self.condition(cond)[:, :, None, None].chunk(3, dim=1)  # scale already +1
        h = channel_norm(self.dw(x), 1e-6)
        h = self.fc2(self.act(self.fc1(h * scale + shift)))
        return x + gate * h


def _rope(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class DiTBlockG(nn.Module):
    def __init__(self, width, heads, cond_dim, mlp_hidden, batch=1):
        super().__init__()
        self.batch = batch
        self.heads, self.head_dim = heads, width // heads
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.q_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm_w = nn.Parameter(torch.ones(self.head_dim))
        self.project = nn.Linear(width, width)
        self.gate_proj = nn.Linear(width, mlp_hidden)
        self.value_proj = nn.Linear(width, mlp_hidden)
        self.mlp_out = nn.Linear(mlp_hidden, width)
        self.condition = nn.Linear(cond_dim, width * 6)

    def forward(self, x, cond, rope):
        cos_q, sin_q, cos_k, sin_k = rope
        a_shift, a_scale, a_gate, m_shift, m_scale, m_gate = self.condition(cond)[:, None, :].chunk(6, dim=-1)
        b, n, h, d = self.batch, x.shape[1], self.heads, self.head_dim
        y = token_norm(x, 1e-6) * a_scale + a_shift
        q = self.q_proj(y).reshape(b, n, h, d).transpose(1, 2)
        k = self.k_proj(y).reshape(b, n, h, d).transpose(1, 2)
        v = self.v_proj(y).reshape(b, n, h, d).transpose(1, 2)
        q = _rope(rms_norm(q, self.q_norm_w, 1e-6), cos_q, sin_q)   # includes 1/sqrt(d)
        k = _rope(rms_norm(k, self.k_norm_w, 1e-6), cos_k, sin_k)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)), dim=-1)
        o = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, h * d)
        x = x + a_gate * self.project(o)
        y = token_norm(x, 1e-6) * m_scale + m_shift
        return x + m_gate * self.mlp_out(F.silu(self.gate_proj(y)) * self.value_proj(y))


class UpsampleG(nn.Module):
    def __init__(self, in_width, out_width):
        super().__init__()
        self.up = nn.Conv2d(in_width, out_width, 3, padding=1)
        self.fuse = nn.Conv2d(out_width * 2, out_width, 1)   # skip half pre-scaled by sqrt(.5)

    def forward(self, x, skip):
        x = self.up(F.interpolate(x, scale_factor=2.0, mode="nearest"))
        return self.fuse(torch.cat((x, skip), dim=1))


class PosePyramidG(nn.Module):
    """Same layers / state-dict keys as qwq_high.model.PosePyramid."""

    def __init__(self, widths):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(2, 32, 3, stride=2, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.SiLU())
        self.middle = nn.Sequential(nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.SiLU())
        self.low = nn.Sequential(nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.SiLU())
        self.encoder = nn.ModuleList(nn.Conv2d(a, b, 1) for a, b in zip((64, 96, 128), widths))
        self.up_middle = nn.Conv2d(96, widths[1], 1)
        self.up_high = nn.Conv2d(64, widths[0], 1)

    def forward(self, mask, active):
        edge = F.max_pool2d(mask, 3, 1, 1) + F.max_pool2d(-mask, 3, 1, 1)
        features = self.stem(torch.cat((mask, edge), dim=1))
        middle = self.middle(features)
        low = self.low(middle)
        raw = (features, middle, low)
        enc = tuple(layer(x) * active for layer, x in zip(self.encoder, raw))
        return enc, (self.up_middle(middle) * active, self.up_high(features) * active)


def rope_tables(grid, prefix, head_dim, theta):
    """(cos_q, sin_q, cos_k, sin_k), each (1,1,prefix+gh*gw,head_dim/2); the 1/sqrt(d) attention scale lives in q."""
    gh, gw = grid
    inv = theta ** (-torch.arange(0, head_dim // 2, 2, dtype=torch.float32) / (head_dim // 2))
    rows = torch.arange(gh).repeat_interleave(gw)
    cols = torch.arange(gw).repeat(gh)
    ang = torch.cat((rows[:, None] * inv, cols[:, None] * inv), dim=-1)
    ang = F.pad(ang, (0, 0, prefix, 0))
    cos, sin = ang.cos()[None, None], ang.sin()[None, None]
    s = head_dim ** -0.5
    return cos * s, sin * s, cos, sin


def run_stage(blocks, x, attrs, cond, rope, bs):
    """DiT blocks over [attribute tokens ; grid tokens] of an NCHW map; returns the NCHW map."""
    _, c, h, w = x.shape
    tokens = torch.cat((attrs, x.reshape(bs, c, h * w).transpose(1, 2)), dim=1)
    for blk in blocks:
        tokens = blk(tokens, cond, rope)
    return tokens[:, attrs.shape[1]:].transpose(1, 2).reshape(bs, c, h, w)


# -------------------------------------------------------------------------- model
class LegitDiTStep(nn.Module):
    """One velocity evaluation of a distilled student.  All tensors are NCHW here."""

    def __init__(self, spec: DiTSpec, gelu_approx: bool = False, batch: int = 1):
        super().__init__()
        self.spec = spec
        self.batch = batch      # static batch size of the traced graph (every sample has its own t / dt / attributes / mask)
        high, middle, low = spec.widths
        dh, dm, dl = spec.depths
        D = spec.cond_dim
        self.time = nn.Sequential(nn.Linear(spec.time_dim, D), nn.SiLU(), nn.Linear(D, D))
        self.step = nn.Sequential(nn.Linear(spec.time_dim, D), nn.SiLU(), nn.Linear(D, D))
        self.global_proj = nn.Linear(len(spec.global_sizes) * spec.global_pad, D, bias=False)
        self.register_buffer("attr_table",
                             torch.zeros(len(spec.local_sizes), spec.local_pad, low))
        self.pose = PosePyramidG(spec.widths)
        self.input = nn.Conv2d(spec.in_channels, high, 3, padding=1)
        self.enc_high = nn.ModuleList(ConvNeXtG(high, D, gelu_approx) for _ in range(dh))
        self.down_high = nn.Conv2d(high, middle, 2, stride=2)
        if spec.has_middle_dit:
            self.enc_middle = nn.ModuleList(DiTBlockG(middle, spec.middle_heads, D, spec.middle_mlp_hidden, batch)
                                            for _ in range(dm))
            self.register_buffer("attr_table_mid", torch.zeros(len(spec.local_sizes), spec.local_pad, middle))
        else:
            self.enc_middle = nn.ModuleList(ConvNeXtG(middle, D, gelu_approx) for _ in range(dm))
        self.down_middle = nn.Conv2d(middle, low, 2, stride=2)
        self.bottleneck = nn.ModuleList(DiTBlockG(low, spec.heads, D, spec.mlp_hidden, batch)
                                        for _ in range(spec.depths[2]))
        self.up_middle = UpsampleG(low, middle)
        if spec.has_middle_dit:
            self.dec_middle = nn.ModuleList(DiTBlockG(middle, spec.middle_heads, D, spec.middle_mlp_hidden, batch)
                                            for _ in range(dm))
        else:
            self.dec_middle = nn.ModuleList(ConvNeXtG(middle, D, gelu_approx) for _ in range(dm))
        self.up_high = UpsampleG(middle, high)
        self.dec_high = nn.ModuleList(ConvNeXtG(high, D, gelu_approx) for _ in range(dh))
        self.output_norm = ChannelLayerNorm(high, 1e-6)
        self.output = nn.Conv2d(high, spec.in_channels, 3, padding=1)

        # constant RoPE tables (attribute tokens first, then the spatial grid)
        prefix = len(spec.local_sizes)
        for name, val in zip(("cos_q", "sin_q", "cos_k", "sin_k"),
                             rope_tables(spec.token_grid, prefix, spec.head_dim, spec.rope_theta)):
            self.register_buffer(name, val.contiguous(), persistent=False)
        if spec.has_middle_dit:     # one table shared by the encoder and decoder middle stage
            for name, val in zip(("mcos_q", "msin_q", "mcos_k", "msin_k"),
                                 rope_tables(spec.middle_grid, prefix, spec.middle_head_dim, spec.rope_theta)):
                self.register_buffer(name, val.contiguous(), persistent=False)

    # ------------------------------------------------------------------ forward
    def forward(self, x, time_feat, step_feat, global_onehot, local_onehot, pose_mask, pose_present):
        """x (B,C,H,W); time_feat/step_feat (B,256); global_onehot (B,Fg,Sg);
        local_onehot (B,Fl,Sl); pose_mask (B,1,4H,4W); pose_present (B,)  – B = ``self.batch``."""
        bs = self.batch
        active = pose_present.reshape(bs, 1, 1, 1)
        pose_enc, pose_dec = self.pose(pose_mask, active)

        cond = self.time(time_feat) + self.step(step_feat) \
            + self.global_proj(global_onehot.reshape(bs, -1))
        cond = F.silu(cond)
        attrs = torch.matmul(local_onehot.transpose(0, 1), self.attr_table).transpose(0, 1)  # (B,Fl,low)

        high = self.input(x) + pose_enc[0]
        for blk in self.enc_high:
            high = blk(high, cond)
        middle = self.down_high(high) + pose_enc[1]
        if self.spec.has_middle_dit:
            mattrs = torch.matmul(local_onehot.transpose(0, 1), self.attr_table_mid).transpose(0, 1)  # (B,Fl,middle)
            mrope = (self.mcos_q, self.msin_q, self.mcos_k, self.msin_k)
            middle = run_stage(self.enc_middle, middle, mattrs, cond, mrope, bs)
        else:
            for blk in self.enc_middle:
                middle = blk(middle, cond)
        low = self.down_middle(middle) + pose_enc[2]
        _, c, h, w = low.shape
        tokens = torch.cat((attrs, low.reshape(bs, c, h * w).transpose(1, 2)), dim=1)
        rope = (self.cos_q, self.sin_q, self.cos_k, self.sin_k)
        for blk in self.bottleneck:
            tokens = blk(tokens, cond, rope)
        n_attr = attrs.shape[1]
        low = tokens[:, n_attr:].transpose(1, 2).reshape(bs, c, h, w)
        y = self.up_middle(low, middle) + pose_dec[0]
        if self.spec.has_middle_dit:
            y = run_stage(self.dec_middle, y, mattrs, cond, mrope, bs)
        else:
            for blk in self.dec_middle:
                y = blk(y, cond)
        y = self.up_high(y, high) + pose_dec[1]
        for blk in self.dec_high:
            y = blk(y, cond)
        return self.output(self.output_norm(y))

    # ------------------------------------------------------------- construction
    @classmethod
    def from_state(cls, sd: dict, run: dict, gelu_approx: bool = False, batch: int = 1) -> "LegitDiTStep":
        spec = DiTSpec.from_state(sd, run)
        model = cls(spec, gelu_approx, batch)
        converted = convert_state_dict(sd, spec)
        model.load_state_dict(converted, strict=True)
        return model.eval().requires_grad_(False)

    @classmethod
    def from_checkpoint(cls, path, gelu_approx: bool = False, batch: int = 1) -> "LegitDiTStep":
        sd, run, _ = read_checkpoint(path)
        return cls.from_state(sd, run, gelu_approx, batch)

    # ------------------------------------------------------------- host helpers
    def onehots(self, global_ids, local_ids):
        """int id lists -> (1,Fg,Sg), (1,Fl,Sl) float32 one-hot tensors."""
        sp = self.spec
        g = torch.zeros(1, len(sp.global_sizes), sp.global_pad)
        l = torch.zeros(1, len(sp.local_sizes), sp.local_pad)
        for i, v in enumerate(global_ids):
            g[0, i, int(v)] = 1
        for i, v in enumerate(local_ids):
            l[0, i, int(v)] = 1
        return g, l


def _even_odd_perm(heads, head_dim):
    """Row permutation turning interleaved RoPE pairs into split-half layout."""
    within = list(range(0, head_dim, 2)) + list(range(1, head_dim, 2))
    return torch.tensor([h * head_dim + j for h in range(heads) for j in within])


def convert_state_dict(sd: dict, spec: DiTSpec) -> dict:
    out = {}
    D, (high, middle, low) = spec.cond_dim, spec.widths
    sd = {k: v.detach().float() for k, v in sd.items()}

    for dst, src in (("time", "conditions.time"), ("step", "conditions.step")):
        for i in (0, 2):
            out[f"{dst}.{i}.weight"] = sd[f"{src}.{i}.weight"]
            out[f"{dst}.{i}.bias"] = sd[f"{src}.{i}.bias"]

    sem = sd.get("conditions.semantic_projection.weight")

    def field_table(group, i, size):
        t = sd[f"conditions.{group}_fields.{i}.weight"]
        if sem is not None:
            t = t + sd[f"conditions.{group}_basis"][i, :size] @ sem.T
        return t  # (size, D)

    # global context = mean over fields of (E_f[id] + semantic) -> one FC on flat one-hot
    Fg, Sg = len(spec.global_sizes), spec.global_pad
    flat = torch.zeros(Fg * Sg, D)
    for i, size in enumerate(spec.global_sizes):
        flat[i * Sg: i * Sg + size] = field_table("global", i, size)
    out["global_proj.weight"] = (flat / Fg).T.contiguous()

    # local tokens = local_projection(E_f[id] + semantic), padded to (Fl, Sl, low)
    Wp, bp = sd["conditions.local_projection.weight"], sd["conditions.local_projection.bias"]
    table = torch.zeros(len(spec.local_sizes), spec.local_pad, low)
    for i, size in enumerate(spec.local_sizes):
        table[i, :size] = field_table("local", i, size) @ Wp.T + bp
    out["attr_table"] = table
    if spec.has_middle_dit:
        Wm, bm = sd["conditions.middle_local_projection.weight"], sd["conditions.middle_local_projection.bias"]
        mtable = torch.zeros(len(spec.local_sizes), spec.local_pad, middle)
        for i, size in enumerate(spec.local_sizes):
            mtable[i, :size] = field_table("local", i, size) @ Wm.T + bm
        out["attr_table_mid"] = mtable

    for k, v in sd.items():
        if k.startswith(("pose.", "input.", "down_high.", "down_middle.", "output_norm.", "output.")):
            out[k] = v
        if k.endswith(("up.weight", "up.bias")) and k.startswith(("up_middle.", "up_high.")):
            out[k] = v

    stages = [("enc_high", high, spec.depths[0]), ("dec_high", high, spec.depths[0])]
    if not spec.has_middle_dit:
        stages += [("enc_middle", middle, spec.depths[1]), ("dec_middle", middle, spec.depths[1])]
    for name, width, depth in stages:
        for i in range(depth):
            p = f"{name}.{i}"
            out[f"{p}.dw.weight"] = sd[f"{p}.depthwise.weight"]
            out[f"{p}.dw.bias"] = sd[f"{p}.depthwise.bias"]
            out[f"{p}.fc1.weight"] = sd[f"{p}.mlp.0.weight"][:, :, None, None]
            out[f"{p}.fc1.bias"] = sd[f"{p}.mlp.0.bias"]
            out[f"{p}.fc2.weight"] = sd[f"{p}.mlp.2.weight"][:, :, None, None]
            out[f"{p}.fc2.bias"] = sd[f"{p}.mlp.2.bias"]
            out[f"{p}.condition.weight"] = sd[f"{p}.condition.weight"]
            b = sd[f"{p}.condition.bias"].clone()
            b[width:2 * width] += 1.0                     # modulate: x * (1 + scale) + shift
            out[f"{p}.condition.bias"] = b

    for up, width in (("up_middle", middle), ("up_high", high)):
        w = sd[f"{up}.fuse.weight"].clone()
        w[:, width:] *= math.sqrt(0.5)                    # skip * sqrt(.5)
        out[f"{up}.fuse.weight"] = w
        out[f"{up}.fuse.bias"] = sd[f"{up}.fuse.bias"]

    blocks = [(f"bottleneck.{i}", low, spec.heads, spec.mlp_hidden) for i in range(spec.depths[2])]
    if spec.has_middle_dit:
        for name in ("enc_middle", "dec_middle"):
            blocks += [(f"{name}.{i}", middle, spec.middle_heads, spec.middle_mlp_hidden) for i in range(spec.depths[1])]
    for p, C, heads, mh in blocks:
        hd = C // heads
        perm = _even_odd_perm(heads, hd)
        head_perm = perm[:hd]                  # head 0 -> permutation inside one head
        w, b = sd[f"{p}.qkv.weight"], sd[f"{p}.qkv.bias"]
        out[f"{p}.q_proj.weight"], out[f"{p}.q_proj.bias"] = w[:C][perm], b[:C][perm]
        out[f"{p}.k_proj.weight"], out[f"{p}.k_proj.bias"] = w[C:2 * C][perm], b[C:2 * C][perm]
        out[f"{p}.v_proj.weight"], out[f"{p}.v_proj.bias"] = w[2 * C:], b[2 * C:]
        out[f"{p}.q_norm_w"] = sd[f"{p}.q_norm.weight"][head_perm]
        out[f"{p}.k_norm_w"] = sd[f"{p}.k_norm.weight"][head_perm]
        out[f"{p}.project.weight"], out[f"{p}.project.bias"] = sd[f"{p}.project.weight"], sd[f"{p}.project.bias"]
        mw, mb = sd[f"{p}.mlp_in.weight"], sd[f"{p}.mlp_in.bias"]
        out[f"{p}.gate_proj.weight"], out[f"{p}.gate_proj.bias"] = mw[:mh], mb[:mh]
        out[f"{p}.value_proj.weight"], out[f"{p}.value_proj.bias"] = mw[mh:], mb[mh:]
        out[f"{p}.mlp_out.weight"], out[f"{p}.mlp_out.bias"] = sd[f"{p}.mlp_out.weight"], sd[f"{p}.mlp_out.bias"]
        out[f"{p}.condition.weight"] = sd[f"{p}.condition.weight"]
        cb = sd[f"{p}.condition.bias"].clone()
        cb[C:2 * C] += 1.0                                # attention scale
        cb[4 * C:5 * C] += 1.0                            # mlp scale
        out[f"{p}.condition.bias"] = cb
    return {k: v.contiguous() for k, v in out.items()}


class ChannelLastDiT(nn.Module):
    """NHWC I/O wrapper (what TFLite / GPU delegates prefer)."""

    def __init__(self, inner: LegitDiTStep):
        super().__init__()
        self.inner = inner

    def forward(self, x, time_feat, step_feat, global_onehot, local_onehot, pose_mask, pose_present):
        x = x.permute(0, 3, 1, 2)
        pose_mask = pose_mask.permute(0, 3, 1, 2)
        v = self.inner(x, time_feat, step_feat, global_onehot, local_onehot, pose_mask, pose_present)
        return v.permute(0, 2, 3, 1)
