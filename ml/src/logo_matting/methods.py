"""Background-removal methods that the evaluation can run, by name.

A method takes RGB (H, W, 3) float32 in [0, 1] and returns (alpha (H, W), foreground RGB (H, W, 3)).
Trained models (PyTorch checkpoint, ONNX) get registered here in Phases 3–4.
"""

from __future__ import annotations

from collections.abc import Callable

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
    try:
        return METHODS[name]
    except KeyError:
        raise SystemExit(f"Unknown method {name!r}. Available: {', '.join(METHODS)}") from None
