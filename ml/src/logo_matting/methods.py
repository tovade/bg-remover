"""Background-removal methods that the evaluation can run, by name.

A method takes RGB (H, W, 3) float32 in [0, 1] and returns (alpha (H, W), foreground RGB (H, W, 3)).
Trained models: pass a checkpoint (.pt) or a training run folder as the method name.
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


def get_method(name: str) -> Method:
    """A built-in method by name, or a trained model: a checkpoint (.pt) or a training run folder."""
    if name in METHODS:
        return METHODS[name]
    path = Path(name)
    if path.is_dir():
        path = path / "model.pt"
    if path.suffix == ".pt" and path.is_file():
        from .infer import load_predictor

        return load_predictor(path)
    raise SystemExit(f"Unknown method {name!r}. Available: {', '.join(METHODS)}, or a checkpoint / run folder")


def method_label(name: str) -> str:
    """A short, file-name-safe label: the run folder's name for checkpoints."""
    if name in METHODS:
        return name
    path = Path(name)
    return (path.parent.name if path.suffix == ".pt" else path.name) or "model"
