"""Attribute vocabulary -> ids / one-hot inputs (mirrors ``qwq_dit.data.AttributeSchema``).

Fields are sorted alphabetically, values are numbered from 1, and 0 means "not set".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class Schema:
    def __init__(self, vocab: dict):
        self.groups = {g: {f: {v: i for i, v in enumerate(vals, start=1)} for f, vals in sorted(vocab[g].items())}
                       for g in ("global", "local")}

    @classmethod
    def load(cls, path) -> "Schema":
        return cls(json.loads(Path(path).read_text()))

    def sizes(self, group):
        return [len(v) + 1 for v in self.groups[group].values()]

    def fields(self, group):
        return list(self.groups[group])

    def encode(self, group, labels: dict) -> list:
        fields = self.groups[group]
        unknown = set(labels) - set(fields)
        if unknown:
            raise ValueError(f"Unknown {group} fields: {sorted(unknown)}")
        ids = []
        for field, values in fields.items():
            value = labels.get(field)
            if value is not None and value not in values:
                raise ValueError(f"Unknown value for {group}.{field}: {value!r}")
            ids.append(0 if value is None else values[value])
        return ids

    def onehot(self, group, labels, pad: int) -> np.ndarray:
        ids = self.encode(group, labels)
        out = np.zeros((1, len(ids), pad), dtype=np.float32)
        out[0, np.arange(len(ids)), ids] = 1
        return out

    def describe(self) -> dict:
        return {g: [{"field": f, "values": list(vals)} for f, vals in fields.items()]
                for g, fields in self.groups.items()}
