import math

import numpy as np

from logo_matting import metrics


def ring(size=64, r_out=24, r_in=12) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    d = np.hypot(yy - size / 2, xx - size / 2)
    return ((d <= r_out) & (d >= r_in)).astype(np.float32)


def test_perfect_prediction_scores_perfectly():
    gt = ring()
    fg = np.full((*gt.shape, 3), 0.3, np.float32)
    s = metrics.evaluate(gt, gt, fg, fg)
    assert s["mae"] == s["mse"] == s["grad"] == 0
    assert s["iou"] == s["boundary_f"] == s["hole_acc"] == 1
    assert s["edge_comp"] == 0


def test_hole_mask_finds_enclosed_background_only():
    gt = ring()
    holes = metrics.hole_mask(gt)
    assert holes[32, 32]  # centre of the ring
    assert not holes[0, 0]  # outside background
    assert not holes[gt >= 0.5].any()


def test_filled_hole_is_penalised():
    gt = ring()
    filled = np.maximum(gt, metrics.hole_mask(gt).astype(np.float32))
    assert metrics.hole_accuracy(filled, gt) == 0
    assert metrics.iou(filled, gt) < 1


def test_no_holes_gives_nan():
    gt = np.zeros((32, 32), np.float32)
    gt[8:24, 8:24] = 1
    assert math.isnan(metrics.hole_accuracy(gt, gt))


def test_boundary_f_tolerates_small_shifts_only():
    gt = ring()
    assert metrics.boundary_f(np.roll(gt, 1, axis=1), gt) == 1.0
    assert metrics.boundary_f(np.roll(gt, 6, axis=1), gt) < 0.6


def test_colour_fringe_shows_in_edge_comp():
    gt = ring()
    true_fg = np.zeros((*gt.shape, 3), np.float32)  # black logo
    fringed = true_fg.copy()
    fringed[metrics.edge_band(gt)] = 1.0  # white background colour left in edge pixels
    assert metrics.edge_composite_error(gt, fringed, gt, true_fg) > 10
