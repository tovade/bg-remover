"""Evaluation metrics for alpha mattes. Every function takes float arrays in [0, 1].

Reported scales (chosen so the numbers are readable and independent of image size):
- ``mae``, ``mse``, ``grad``: mean over pixels, multiplied by 1000. Lower is better.
- ``iou``, ``boundary_f``, ``hole_acc``: 0..1. Higher is better.
- ``edge_comp``: mean error in 8-bit levels (0..255) of the composite in the edge band. Lower is better.

The standard "connectivity" matting metric is left out on purpose: it assumes one connected
foreground object, and logos are usually several separate parts (letters, marks).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

THRESHOLD = 0.5


def _f64(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.abs(_f64(pred) - _f64(gt))) * 1e3)


def mse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean((_f64(pred) - _f64(gt)) ** 2) * 1e3)


def gradient_error(pred: np.ndarray, gt: np.ndarray, sigma: float = 1.4) -> float:
    """Squared difference of Gaussian gradient magnitudes. Penalises blurry or jagged edges."""

    def magnitude(a: np.ndarray) -> np.ndarray:
        a = _f64(a)
        gx = ndimage.gaussian_filter(a, sigma, order=(0, 1))
        gy = ndimage.gaussian_filter(a, sigma, order=(1, 0))
        return np.hypot(gx, gy)

    return float(np.mean((magnitude(pred) - magnitude(gt)) ** 2) * 1e3)


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred >= THRESHOLD, gt >= THRESHOLD
    union = np.count_nonzero(p | g)
    return 1.0 if union == 0 else np.count_nonzero(p & g) / union


def _boundary(mask: np.ndarray) -> np.ndarray:
    # border_value=1: the image edge is not counted as a boundary when the logo touches it.
    return mask & ~ndimage.binary_erosion(mask, border_value=1)


def boundary_f(pred: np.ndarray, gt: np.ndarray, tol: float = 2.0) -> float:
    """F-score of the predicted outline against the true one, within ``tol`` pixels."""
    pb, gb = _boundary(pred >= THRESHOLD), _boundary(gt >= THRESHOLD)
    if not pb.any() and not gb.any():
        return 1.0
    if not pb.any() or not gb.any():
        return 0.0
    precision = np.mean(ndimage.distance_transform_edt(~gb)[pb] <= tol)
    recall = np.mean(ndimage.distance_transform_edt(~pb)[gb] <= tol)
    return 0.0 if precision + recall == 0 else float(2 * precision * recall / (precision + recall))


def hole_mask(gt: np.ndarray) -> np.ndarray:
    """Background regions enclosed by the logo (inside of "o", rings...): not connected to the image edge."""
    bg = gt < THRESHOLD
    labels, _ = ndimage.label(bg)  # 4-connectivity: diagonal gaps don't leak out
    edge_labels = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return bg & ~np.isin(labels, edge_labels)


def hole_accuracy(pred: np.ndarray, gt: np.ndarray) -> float:
    """Share of enclosed-hole pixels predicted transparent. NaN when the logo has no holes."""
    holes = hole_mask(gt)
    if not holes.any():
        return float("nan")
    return float(np.mean(pred[holes] < THRESHOLD))


def edge_band(gt: np.ndarray, width: int = 3) -> np.ndarray:
    """Pixels on or near the logo outline, plus every semi-transparent pixel."""
    outline = _boundary(gt >= THRESHOLD)
    soft = (gt > 0.02) & (gt < 0.98)
    return ndimage.binary_dilation(outline | soft, iterations=width)


def edge_composite_error(
    pred_alpha: np.ndarray, pred_fg: np.ndarray, gt_alpha: np.ndarray, gt_fg: np.ndarray
) -> float:
    """How wrong the edges look when the cut-out is placed on black and on white.

    Catches colour fringing (background colour left in edge pixels) as well as alpha errors.
    """
    band = edge_band(gt_alpha)
    if not band.any():
        return float("nan")
    errors = []
    for bg in (0.0, 1.0):
        pa, ga = _f64(pred_alpha)[..., None], _f64(gt_alpha)[..., None]
        comp_pred = _f64(pred_fg) * pa + bg * (1 - pa)
        comp_gt = _f64(gt_fg) * ga + bg * (1 - ga)
        errors.append(np.abs(comp_pred - comp_gt)[band].mean())
    return float(np.mean(errors) * 255)


def evaluate(
    pred_alpha: np.ndarray,
    gt_alpha: np.ndarray,
    pred_fg: np.ndarray | None = None,
    gt_fg: np.ndarray | None = None,
) -> dict[str, float]:
    if pred_alpha.shape != gt_alpha.shape:
        raise ValueError(f"shape mismatch: pred {pred_alpha.shape} vs gt {gt_alpha.shape}")
    has_fg = pred_fg is not None and gt_fg is not None
    return {
        "mae": mae(pred_alpha, gt_alpha),
        "mse": mse(pred_alpha, gt_alpha),
        "grad": gradient_error(pred_alpha, gt_alpha),
        "iou": iou(pred_alpha, gt_alpha),
        "boundary_f": boundary_f(pred_alpha, gt_alpha),
        "hole_acc": hole_accuracy(pred_alpha, gt_alpha),
        "edge_comp": (
            edge_composite_error(pred_alpha, pred_fg, gt_alpha, gt_fg) if has_fg else float("nan")
        ),
    }
