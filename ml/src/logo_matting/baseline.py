"""Classical baseline: no learning. The model has to beat this.

1. Fit a smooth background model (constant or quadratic gradient) to the image border.
2. Measure each pixel's colour distance to the background (CIELAB, perceptual).
3. Far pixels are logo ("core"), near pixels are background.
4. Pixels in between are mixed: alpha comes from un-mixing the pixel colour along the line
   between the background colour and the nearest core logo colour. That gives soft edges and
   edge colours without background fringing.

Works on flat and gradient backgrounds. It fails by design on textured/photo backgrounds and
when the logo itself contains the background colour (it makes those parts transparent).
Strokes only 1–2 px wide keep some colour fringe (no solid interior to take the true colour from).
Light shadows/glows become soft black/white alpha; dark ones are treated as solid logo (a dark
translucent shadow and a solid grey shape look the same pixel by pixel). JPEG colour smearing
thickens edges slightly.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage


@dataclass
class BaselineResult:
    alpha: np.ndarray  # (H, W) float32
    fg: np.ndarray  # (H, W, 3) float32, background colour removed from edge pixels
    background: np.ndarray  # (H, W, 3) fitted background model
    bg_uniformity: float  # share of border pixels that fit the background model (confidence)
    t_lo: float  # Lab distance below which a pixel is background
    t_hi: float  # Lab distance above which a pixel is core logo


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB float [0, 1] (..., 3) → CIELAB (L 0..100)."""
    rgb = np.asarray(rgb, dtype=np.float32)
    shape = rgb.shape
    return cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2Lab).reshape(shape)


def _design(ys: np.ndarray, xs: np.ndarray, h: int, w: int) -> np.ndarray:
    u = xs / max(w - 1, 1) * 2 - 1
    v = ys / max(h - 1, 1) * 2 - 1
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=-1)


def fit_background(rgb: np.ndarray, ring: int = 3) -> tuple[np.ndarray, float, float]:
    """Robustly fit a quadratic colour surface to the image border.

    Returns (background image, share of border pixels that fit it, noise level in Lab units).
    """
    h, w, _ = rgb.shape
    ring = max(1, min(ring, h // 4, w // 4))
    border = np.zeros((h, w), dtype=bool)
    border[:ring], border[-ring:], border[:, :ring], border[:, -ring:] = True, True, True, True
    ys, xs = np.nonzero(border)
    colours = rgb[ys, xs].astype(np.float64)
    lab = to_lab(colours)
    sides = [ys < ring, ys >= h - ring, xs < ring, xs >= w - ring]
    design = _design(ys.astype(np.float64), xs.astype(np.float64), h, w)

    def refine(inliers: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        coef, noise = np.zeros((6, 3)), 1.0
        for _ in range(4):
            if inliers.sum() < 3:
                break
            # A surface is only safe to fit when background is visible on every side;
            # otherwise it extrapolates wildly. Fall back to one colour.
            if inliers.sum() >= 12 and all(inliers[s].mean() >= 0.25 for s in sides):
                coef, *_ = np.linalg.lstsq(design[inliers], colours[inliers], rcond=None)
            else:
                coef = np.zeros((6, 3))
                coef[0] = np.median(colours[inliers], axis=0)
            dist = np.linalg.norm(to_lab(design @ coef) - lab, axis=1)
            noise = max(1.4826 * float(np.median(dist[inliers])), 0.5)
            inliers = dist < max(6.0, 3 * noise)
        return coef, inliers, noise

    # Two starting points; keep whichever explains more of the border:
    # - the most common border colour (robust when the logo covers much of the edge)
    # - all border pixels (works for gradients, where no single colour dominates)
    bins = np.floor(lab / 4).astype(np.int32)
    _, inverse, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
    seed = lab[inverse.ravel() == counts.argmax()].mean(axis=0)
    candidates = [refine(np.linalg.norm(lab - seed, axis=1) < 8.0), refine(np.ones(len(lab), bool))]
    coef, inliers, noise = max(candidates, key=lambda c: c[1].sum())

    yy, xx = np.mgrid[0:h, 0:w]
    bg = (_design(yy.ravel().astype(np.float64), xx.ravel().astype(np.float64), h, w) @ coef)
    bg = np.clip(bg.reshape(h, w, 3), 0, 1).astype(np.float32)
    return bg, float(inliers.mean()), noise


def remove_background(rgb: np.ndarray) -> BaselineResult:
    rgb = np.asarray(rgb, dtype=np.float32)
    bg, uniformity, noise = fit_background(rgb)
    dist = np.linalg.norm(to_lab(rgb) - to_lab(bg), axis=-1)

    t_lo = float(np.clip(3 * noise, 2.5, 12.0))
    t_hi = float(max(2 * t_lo, min(30.0, 0.6 * float(np.percentile(dist, 99)))))
    core = dist >= t_hi

    if not core.any():
        alpha = np.clip((dist - t_lo) / (t_hi - t_lo), 0, 1).astype(np.float32)
        return BaselineResult(alpha, rgb.copy(), bg, uniformity, t_lo, t_hi)

    # "Solid" logo pixels: core pixels whose neighbours are core too, so their colour isn't
    # mixed with the background. Their colour is the reference F for un-mixing nearby pixels.
    solid = ndimage.binary_erosion(core, border_value=1)
    if not solid.any():
        solid = core
    solid_dist, (sy, sx) = ndimage.distance_transform_edt(~solid, return_indices=True)
    cy, cx = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
    # Thin strokes have no solid pixels nearby: fall back to the nearest core pixel.
    near_solid = solid_dist <= 3
    nearest_fg = np.where(near_solid[..., None], rgb[sy, sx], rgb[cy, cx])

    diff = rgb - bg

    def unmix(partner: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """pixel = a * F + (1 - a) * B  →  a = (C - B)·(F - B) / |F - B|². Returns (a, fit residual)."""
        span = partner - bg
        norm2 = np.sum(span * span, axis=-1)
        a = np.sum(diff * span, axis=-1) / np.maximum(norm2, 1e-4)
        res = np.linalg.norm(diff - np.clip(a, 0, 1)[..., None] * span, axis=-1)
        res[norm2 < 0.01] = np.inf  # partner ≈ background: can't explain anything
        return a, res

    unmixed, residual = unmix(nearest_fg)

    # Mixed pixels may blend with the logo colour, or with black/white (drop shadows, glows).
    # Black/white must fit well AND at least twice as well as the logo colour: faint logo edges
    # on light backgrounds also lie roughly on the line towards black.
    partner = nearest_fg.copy()
    best_a, best_res = unmixed.copy(), residual.copy()
    for colour in (0.0, 1.0):
        flat_partner = np.full_like(rgb, colour)
        a, res = unmix(flat_partner)
        better = (res < 0.03) & (res < 0.5 * best_res)
        best_a[better], best_res[better] = a[better], res[better]
        partner[better] = colour

    alpha = np.zeros(dist.shape, dtype=np.float32)
    mixed = (dist > t_lo) & ~core
    alpha[mixed] = np.clip(best_a[mixed], 0, 1)
    alpha[core] = 1.0
    # Core pixels on the outline that are really a logo/background blend (high-contrast edges).
    # The residual check keeps boundaries between two logo colours opaque.
    edge_core = core & ~solid & near_solid & (residual < 0.06)
    alpha[edge_core] = np.clip(unmixed[edge_core], 0, 1)

    keep_own = core & ~edge_core
    fg = np.where(keep_own[..., None], rgb, np.where(mixed[..., None], partner, nearest_fg))
    fg = fg.astype(np.float32)
    return BaselineResult(alpha, fg, bg, uniformity, t_lo, t_hi)
