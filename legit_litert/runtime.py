"""Thin wrapper to run the produced .tflite files on CPU with ai-edge-litert (for tests / demo)."""
from __future__ import annotations

import numpy as np


class TFLiteModel:
    def __init__(self, path, num_threads: int = 2, signature: str = "serving_default"):
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter = Interpreter(model_path=str(path), num_threads=num_threads)
        self.runner = self.interpreter.get_signature_runner(signature)
        self.inputs = {k: v for k, v in self.runner.get_input_details().items()}

    def __call__(self, **kwargs):
        feeds = {k: np.ascontiguousarray(v, dtype=self.inputs[k]["dtype"]) for k, v in kwargs.items()}
        out = self.runner(**feeds)
        return next(iter(out.values())) if len(out) == 1 else out
