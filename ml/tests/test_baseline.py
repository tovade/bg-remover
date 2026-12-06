import numpy as np

from logo_matting import metrics, synth
from logo_matting.baseline import fit_background, remove_background


def composite(fg, alpha, bg):
    return fg * alpha[..., None] + bg * (1 - alpha[..., None])


def test_flat_background_logo_is_cut_out_cleanly():
    rng = np.random.default_rng(0)
    fg, alpha = synth.render_logo(rng, 256, 192, [np.array([0.8, 0.1, 0.1], np.float32)])
    bg = np.ones((192, 256, 3), np.float32)
    res = remove_background(composite(fg, alpha, bg))
    assert metrics.iou(res.alpha, alpha) > 0.97
    assert metrics.mae(res.alpha, alpha) < 10  # ×1000 scale
    assert res.bg_uniformity > 0.9


def test_gradient_background_is_modelled():
    rng = np.random.default_rng(1)
    h, w = 160, 240
    bg = synth.gradient_background(rng, h, w, np.array([0.9, 0.9, 1.0], np.float32),
                                   np.array([0.6, 0.7, 0.9], np.float32))
    fitted, uniformity, _ = fit_background(bg)
    assert np.abs(fitted - bg).max() < 0.03
    assert uniformity > 0.95


def test_holes_become_transparent():
    yy, xx = np.mgrid[0:128, 0:128]
    d = np.hypot(yy - 64, xx - 64)
    alpha = ((d <= 50) & (d >= 25)).astype(np.float32)
    fg = np.zeros((128, 128, 3), np.float32)
    res = remove_background(composite(fg, alpha, np.ones_like(fg)))
    assert metrics.hole_accuracy(res.alpha, alpha) == 1.0


def test_edge_colours_are_decontaminated():
    # A blue disc on white: edge pixels are blue/white mixes. The recovered fg must be blue.
    rng = np.random.default_rng(2)
    blue = np.array([0.1, 0.2, 0.9], np.float32)
    fg, alpha = synth.render_logo(rng, 200, 200, [blue])
    res = remove_background(composite(fg, alpha, np.ones((200, 200, 3), np.float32)))
    edge = (alpha > 0.1) & (alpha < 0.9)
    error = np.abs(res.fg[edge] - blue).max(axis=-1)
    # Known limit: strokes too thin to have a solid interior keep some fringe.
    assert np.mean(error < 0.05) > 0.95


def test_drop_shadow_is_soft_black_alpha():
    # A light shadow ramp on white: true alpha = ramp, true colour = black.
    # (Dark shadows are ambiguous with solid grey logo parts: the baseline treats them as logo.)
    h, w = 64, 128
    alpha = np.zeros((h, w), np.float32)
    alpha[8:56, 32:96] = np.linspace(0.05, 0.25, 64)[None, :]  # away from the border
    alpha[16:48, 40:88] = 1.0  # the logo itself, dark red
    fg = np.zeros((h, w, 3), np.float32)
    fg[16:48, 40:88] = [0.6, 0.0, 0.1]
    res = remove_background(composite(fg, alpha, np.ones((h, w, 3), np.float32)))
    shadow = (alpha > 0.1) & (alpha < 0.6)
    assert np.abs(res.alpha[shadow] - alpha[shadow]).mean() < 0.03
    assert np.abs(res.fg[shadow]).max() < 0.05


def test_every_category_generates():
    for i, cat in enumerate(synth.CATEGORIES):
        s = synth.make_sample(np.random.default_rng(i), cat)
        assert s.image.dtype == np.uint8 and s.image.shape[:2] == s.alpha.shape
        assert 0 < s.alpha.mean() < 1
