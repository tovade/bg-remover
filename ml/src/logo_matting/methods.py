"""Background-removal methods that the evaluation can run, by name.

A method takes RGB (H, W, 3) float32 in [0, 1] and returns (alpha (H, W), foreground RGB (H, W, 3)).
Trained models: pass a checkpoint (.pt), a training run folder or an exported .onnx file as the method name.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from .baseline import remove_background

Method = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def _baseline(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    result = remove_background(rgb)
    return result.alpha, result.fg


def _opaque(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Does nothing (everything kept). A floor for reading the other scores."""
    return np.ones(rgb.shape[:2], dtype=np.float32), rgb


METHODS: dict[str, Method] = {
    "baseline": _baseline,
    "opaque": _opaque,
}


def get_method(name: str, max_side: int | None = None, pad_multiple: int = 0, pad_canvas: int = 0,
               min_side: int | None = None) -> Method:
    """A built-in method by name, or a trained model: a checkpoint (.pt), a training run folder or an
    exported .onnx file (run on the CPU). ``max_side``: the long side models run at (default 1024).
    ``pad_multiple`` / ``pad_canvas`` (checkpoints only): pad the network input, see ``infer.padded_size``.
    ``min_side``: pad smaller network inputs up to it (default 512, 0 = off), see ``onnx_infer.centre_pad``."""
    if name in METHODS:
        return METHODS[name]
    path = Path(name)
    if path.is_dir():
        path = path / "model.pt"
    kwargs = {"max_side": max_side} if max_side else {}
    if min_side is not None:
        kwargs["min_side"] = min_side
    if path.suffix == ".pt" and path.is_file():
        from .infer import load_predictor

        return load_predictor(path, pad_multiple=pad_multiple, pad_canvas=pad_canvas, **kwargs)
    if path.suffix == ".onnx" and path.is_file():
        from .onnx_infer import OnnxPredictor

        return OnnxPredictor(path, **kwargs)
    raise SystemExit(f"Unknown method {name!r}. Available: {', '.join(METHODS)}, a checkpoint / run folder, "
                     "or an .onnx file")


def method_label(name: str) -> str:
    """A short, file-name-safe label: the run folder's name for checkpoints."""
    if name in METHODS:
        return name
    path = Path(name)
    if path.suffix == ".onnx":
        return path.stem
    return (path.parent.name if path.suffix == ".pt" else path.name) or "model"
