"""Data recipe: attribute vocabulary + priors + constraints + prompt fragments, and the sampler built on it.

A *recipe* is one JSON file (``legit_datagen/recipes/*.json``).  It is the single source of truth for

* the attribute vocabulary in the Legit-DiT layout (``{"global": {field: [values]}, "local": {...}}``),
* how labels are drawn (per-value weights, ordering, cross-field constraints),
* how a label set becomes a text prompt for the image generator.

Sampling is a pure function of ``(recipe, seed, index)``, so a run can be sharded over GPUs and resumed.

Only the standard library is used here.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

RECIPE_DIR = Path(__file__).with_name("recipes")
DEFAULT_RECIPE = "anime_upper_body_v1"
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


class RecipeError(ValueError):
    pass


def resolve_recipe_path(name_or_path) -> Path:
    p = Path(name_or_path)
    if p.exists():
        return p
    for cand in (RECIPE_DIR / str(name_or_path), RECIPE_DIR / f"{name_or_path}.json"):
        if cand.exists():
            return cand
    raise RecipeError(f"recipe not found: {name_or_path!r} (looked in {RECIPE_DIR})")


@dataclass(frozen=True)
class Field:
    name: str
    group: str
    values: tuple          # value ids, recipe order (== Legit-DiT id order, ids start at 1)
    weights: tuple
    prompts: tuple
    inactive_when: dict    # {other_field: [values]} -> this field is left unset


class Recipe:
    def __init__(self, data: dict):
        self.data = data
        self.name = data["name"]
        self.version = data["version"]
        self.image = data["image"]
        self.qa = data.get("qa", {})
        self.background = data["background"]
        self.constraints = data.get("constraints", [])
        group_of = {f: g for g, fs in data["groups"].items() for f in fs}
        self.fields: dict[str, Field] = {}
        for name, spec in data["fields"].items():
            if name not in group_of:
                raise RecipeError(f"field {name!r} is not in any group")
            vals = spec["values"]
            self.fields[name] = Field(
                name=name, group=group_of[name], values=tuple(vals),
                weights=tuple(float(v.get("weight", 1.0)) for v in vals.values()),
                prompts=tuple(v.get("prompt", "") for v in vals.values()),
                inactive_when=spec.get("inactive_when", {}))
        self.order = list(data.get("order") or self.fields)
        self.parts = list(data["prompt"]["parts"])
        self.validate()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, name_or_path=DEFAULT_RECIPE) -> "Recipe":
        path = resolve_recipe_path(name_or_path)
        r = cls(json.loads(path.read_text(encoding="utf-8")))
        r.path = path
        return r

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    # ------------------------------------------------------------------ vocabulary
    def vocabulary(self) -> dict:
        """Legit-DiT ``attributes.json`` layout (fields sorted, values in id order starting at 1)."""
        out = {"global": {}, "local": {}}
        for name in sorted(self.fields):
            f = self.fields[name]
            out[f.group][name] = list(f.values)
        return out

    def pads(self) -> dict:
        """One-hot widths a model for this vocabulary needs (id 0 = unset, so ``len(values) + 1``)."""
        voc = self.vocabulary()
        return {g: {"fields": len(fs), "pad": max(len(v) for v in fs.values()) + 1} for g, fs in voc.items()}

    # ------------------------------------------------------------------ constraints
    @staticmethod
    def _hit(labels: dict, spec: dict):
        """None if some field in ``spec`` is still undecided, else True/False 'all fields match'."""
        ok = True
        for k, vals in spec.items():
            if k not in labels:
                return None
            ok &= labels[k] in vals
        return ok

    def violations(self, flat: dict) -> list:
        """``flat`` = {field: value-or-None}.  Only constraints whose fields are all decided are checked."""
        bad = []
        known = {k: v for k, v in flat.items() if v is not None}
        for i, c in enumerate(self.constraints):
            if "differ" in c:
                a, b = c["differ"]
                if a in known and b in known and known[a] == known[b]:
                    bad.append((i, c))
                continue
            when = self._hit(known, c["when"])
            if when is not True:
                continue
            for field, vals in c.get("require", {}).items():
                if field in known and known[field] not in vals:
                    bad.append((i, c))
            for field, vals in c.get("forbid", {}).items():
                if field in known and known[field] in vals:
                    bad.append((i, c))
        return bad

    # ------------------------------------------------------------------ sampling
    def sample(self, seed: int, index: int, flatten: float = 1.0, max_restarts: int = 50) -> dict:
        """Deterministic labels ``{"global": {...}, "local": {...}}`` for sample ``index``.

        Fields are drawn in ``order``; every candidate value that would violate a constraint with the
        fields decided so far is removed first, so constraints are satisfied by construction.
        ``flatten`` = exponent on the weights (1 = as written, 0 = uniform, flatter -> rarer values show up more).
        """
        rng = random.Random(f"{self.name}:{self.version}:{seed}:{index}")
        for _ in range(max_restarts):
            flat: dict = {}
            dead = False
            for name in self.order:
                f = self.fields[name]
                if f.inactive_when and any(flat.get(k) in v for k, v in f.inactive_when.items()):
                    flat[name] = None
                    continue
                cands, weights = [], []
                for v, w in zip(f.values, f.weights):
                    if w <= 0:
                        continue
                    if not self.violations({**flat, name: v}):
                        cands.append(v)
                        weights.append(w ** flatten)
                if not cands:
                    dead = True
                    break
                flat[name] = rng.choices(cands, weights)[0]
            if not dead:
                return self.nest(flat)
        raise RecipeError("constraints are unsatisfiable (sampler restarted too often)")

    def nest(self, flat: dict) -> dict:
        out = {"global": {}, "local": {}}
        for name in sorted(self.fields):
            v = flat.get(name)
            if v is not None:
                out[self.fields[name].group][name] = v
        return out

    def flatten_labels(self, labels: dict) -> dict:
        flat = {}
        for g in ("global", "local"):
            flat.update(labels.get(g, {}))
        return flat

    def check_labels(self, labels: dict) -> list:
        """Human-readable problems with a label set (unknown field / value, violated constraint)."""
        problems = []
        flat = self.flatten_labels(labels)
        for k, v in flat.items():
            if k not in self.fields:
                problems.append(f"unknown field {k}")
            elif v not in self.fields[k].values:
                problems.append(f"unknown value {k}={v}")
        problems += [f"constraint #{i}" for i, _ in self.violations(flat)] if not problems else []
        return problems

    # ------------------------------------------------------------------ prompt
    def _fragment(self, text: str, flat: dict, depth: int = 0) -> str:
        if depth > 6:
            raise RecipeError(f"placeholder recursion too deep in {text!r}")

        def sub(m):
            key = m.group(1)
            if key == "background":
                return self.background["prompt"]
            f = self.fields.get(key)
            if f is None:
                raise RecipeError(f"unknown placeholder {{{key}}}")
            v = flat.get(key)
            if v is None:
                return ""
            return self._fragment(f.prompts[f.values.index(v)], flat, depth + 1)

        return _PLACEHOLDER.sub(sub, text)

    def prompt(self, labels: dict) -> str:
        flat = self.flatten_labels(labels)
        sentences = []
        for part in self.parts:
            s = re.sub(r"\s+", " ", self._fragment(part, flat)).strip().rstrip(".,")
            if s:
                sentences.append(s[0].upper() + s[1:] + ".")
        return " ".join(sentences)

    # ------------------------------------------------------------------ validation
    def validate(self):
        refs_used, has_bg = set(), False

        def walk(text, seen):
            for key in _PLACEHOLDER.findall(text):
                if key == "background":
                    continue
                if key not in self.fields:
                    raise RecipeError(f"unknown placeholder {{{key}}} in {text!r}")
                if key in seen:
                    raise RecipeError(f"placeholder cycle through {key}")
                refs_used.add(key)
                for p in self.fields[key].prompts:
                    walk(p, seen | {key})

        for part in self.parts:
            has_bg |= "{background}" in part
            walk(part, frozenset())
        unused = set(self.fields) - refs_used
        if unused:
            raise RecipeError(f"fields never used by the prompt: {sorted(unused)}")
        if not has_bg:
            raise RecipeError("the prompt must contain {background} (gray backdrop is part of the recipe)")
        if sorted(self.order) != sorted(self.fields):
            raise RecipeError("'order' must list every field exactly once")
        pos = {n: i for i, n in enumerate(self.order)}
        for name, f in self.fields.items():
            if len(set(f.values)) != len(f.values):
                raise RecipeError(f"duplicate values in {name}")
            if not any(w > 0 for w in f.weights):
                raise RecipeError(f"{name}: no value has a positive weight")
            for dep, vals in f.inactive_when.items():
                if dep not in self.fields or pos[dep] >= pos[name]:
                    raise RecipeError(f"{name}.inactive_when: {dep} must be sampled before {name}")
                bad = set(vals) - set(self.fields[dep].values)
                if bad:
                    raise RecipeError(f"{name}.inactive_when: unknown values {sorted(bad)} of {dep}")
        for i, c in enumerate(self.constraints):
            specs = [c["differ"]] if "differ" in c else [c["when"], c.get("require", {}), c.get("forbid", {})]
            for spec in specs:
                for k in (spec if isinstance(spec, list) else spec):
                    if k not in self.fields:
                        raise RecipeError(f"constraint #{i}: unknown field {k}")
            if "differ" not in c:
                for spec in specs:
                    for k, vals in spec.items():
                        bad = set(vals) - set(self.fields[k].values)
                        if bad:
                            raise RecipeError(f"constraint #{i}: unknown values {sorted(bad)} of {k}")
        # the sampler must be able to run; a deterministic smoke test catches dead recipes early
        for i in range(64):
            self.sample(0, i)
