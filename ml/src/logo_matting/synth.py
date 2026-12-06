"""Procedural logos and backgrounds with exact ground truth.

Phase 1 uses this for the synthetic smoke eval set. Phase 2 grows it into the training data
pipeline (more shapes, fonts, effects, real foreground sources).

Logos are drawn at 4× resolution and box-downsampled in premultiplied space, so the edges are
anti-aliased like real rasterised logos, and the true alpha and colour are known exactly.
"""

from __future__ import annotations

import functools
import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .baseline import to_lab

SUPERSAMPLE = 4
CATEGORIES = ("flat", "gradient", "textured", "low_contrast", "bg_inside")
COUNTER_CHARS = "ABDOPQRabdegopq08"  # letters with enclosed holes
OTHER_CHARS = "CEFGHIJKLMNSTUVWXYZcfhkmnrstuvwxyz&"


@dataclass
class Sample:
    image: np.ndarray  # (H, W, 3) uint8, what the model sees (possibly JPEG-compressed)
    alpha: np.ndarray  # (H, W) float32, ground truth
    fg: np.ndarray  # (H, W, 3) float32, true logo colours
    meta: dict


# --- colours -------------------------------------------------------------------------------------


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float32)
    return np.clip(cv2.cvtColor(lab.reshape(-1, 1, 3), cv2.COLOR_Lab2RGB).reshape(lab.shape), 0, 1)


def delta_e(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(to_lab(np.asarray(a)) - to_lab(np.asarray(b))))


def random_colour(rng: np.random.Generator, avoid=(), min_de: float = 30.0) -> np.ndarray:
    colour = rng.random(3).astype(np.float32)
    for _ in range(300):
        colour = rng.random(3).astype(np.float32)
        if rng.random() < 0.4:  # saturated brand-like colours
            colour[rng.integers(3)] = rng.choice([0.0, 1.0])
        if all(delta_e(colour, a) >= min_de for a in avoid):
            break
    return colour


def background_colour(rng: np.random.Generator) -> np.ndarray:
    r = rng.random()
    if r < 0.4:
        return np.full(3, rng.uniform(0.94, 1.0), dtype=np.float32)  # white-ish
    if r < 0.5:
        return np.full(3, rng.uniform(0.0, 0.08), dtype=np.float32)  # black-ish
    return rng.random(3).astype(np.float32)


def shifted_colour(rng: np.random.Generator, colour: np.ndarray, de: float) -> np.ndarray:
    """A colour about ``de`` Lab units away from ``colour``."""
    lab = to_lab(colour)
    for _ in range(100):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        out = lab_to_rgb(lab + direction * de)
        if abs(delta_e(out, colour) - de) < 3:
            return out
    return out


# --- logo drawing --------------------------------------------------------------------------------


@functools.lru_cache(maxsize=512)
def _font(size: int, path: str | None = None) -> ImageFont.FreeTypeFont:
    """A TrueType font file, or Pillow's bundled font when no path is given."""
    size = max(size, 8)
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)


def _text_mask(rng, w, h, box, text=None, fonts: Sequence[str] | None = None) -> Image.Image:
    x0, y0, x1, y1 = box
    font_path = str(fonts[int(rng.integers(len(fonts)))]) if fonts else None
    if text is None:
        n = int(rng.integers(1, 7))
        chars = [rng.choice(list(COUNTER_CHARS))] + list(rng.choice(list(OTHER_CHARS + COUNTER_CHARS), n - 1))
        rng.shuffle(chars)
        text = "".join(chars)
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    size = int((y1 - y0) * 0.9)
    font = _font(size, font_path)
    tb = d.textbbox((0, 0), text, font=font)
    scale = min((x1 - x0) / max(tb[2] - tb[0], 1), (y1 - y0) / max(tb[3] - tb[1], 1))
    font = _font(int(size * min(scale, 1.0)), font_path)
    tb = d.textbbox((0, 0), text, font=font)
    tx = x0 + ((x1 - x0) - (tb[2] - tb[0])) / 2 - tb[0]
    ty = y0 + ((y1 - y0) - (tb[3] - tb[1])) / 2 - tb[1]
    d.text((tx, ty), text, font=font, fill=255)
    return m


def _shape_mask(rng, w, h, box, kind=None) -> Image.Image:
    kind = kind or rng.choice(["circle", "ring", "rounded_rect", "polygon", "star", "stripes"])
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    x0, y0, x1, y1 = box
    side = min(x1 - x0, y1 - y0)
    if kind in ("circle", "ring", "polygon", "star"):  # keep these round-ish: square box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x0, y0, x1, y1 = cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2
    if kind == "circle":
        d.ellipse((x0, y0, x1, y1), fill=255)
    elif kind == "ring":
        d.ellipse((x0, y0, x1, y1), outline=255, width=max(2, int(side * rng.uniform(0.06, 0.2))))
    elif kind == "rounded_rect":
        d.rounded_rectangle((x0, y0, x1, y1), radius=int(side * rng.uniform(0, 0.3)), fill=255)
    elif kind in ("polygon", "star"):
        n = int(rng.integers(3, 9))
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, side / 2
        rot = rng.uniform(0, 2 * math.pi)
        pts = []
        for i in range(n * (2 if kind == "star" else 1)):
            rr = r if (kind != "star" or i % 2 == 0) else r * rng.uniform(0.35, 0.6)
            ang = rot + i * math.pi * (1 if kind == "star" else 2) / n
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
        d.polygon(pts, fill=255)
    else:  # stripes
        k = int(rng.integers(2, 5))
        bar = (y1 - y0) / (2 * k - 1)
        for i in range(k):
            d.rectangle((x0, y0 + 2 * i * bar, x1, y0 + (2 * i + 1) * bar), fill=255)
    return m


def _sub_box(rng, region):
    x0, y0, x1, y1 = region
    bw = (x1 - x0) * rng.uniform(0.35, 1.0)
    bh = (y1 - y0) * rng.uniform(0.35, 1.0)
    bx = x0 + rng.uniform(0, (x1 - x0) - bw)
    by = y0 + rng.uniform(0, (y1 - y0) - bh)
    return bx, by, bx + bw, by + bh


def render_logo(
    rng: np.random.Generator,
    width: int,
    height: int,
    colours: list[np.ndarray],
    knockout: np.ndarray | None = None,
    fonts: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a random logo. Returns (fg RGB, alpha) at (height, width).

    ``knockout``: draw a badge with text in this colour on top (used for the bg_inside category,
    where the text has the same colour as the background but is still part of the logo).
    """
    W, H = width * SUPERSAMPLE, height * SUPERSAMPLE
    margin = rng.uniform(0.08, 0.2)
    region = (W * margin, H * margin, W * (1 - margin), H * (1 - margin))

    layers: list[tuple[Image.Image, np.ndarray]] = []
    if knockout is not None:
        badge = _shape_mask(rng, W, H, region, kind=rng.choice(["circle", "rounded_rect"]))
        x0, y0, x1, y1 = region
        side = min(x1 - x0, y1 - y0) * 0.55
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        text_box = (cx - side, cy - side / 2.5, cx + side, cy + side / 2.5)
        layers += [(badge, colours[0]), (_text_mask(rng, W, H, text_box, fonts=fonts), knockout)]
    else:
        for i in range(int(rng.integers(1, 4))):
            box = _sub_box(rng, region)
            mask = _text_mask(rng, W, H, box, fonts=fonts) if rng.random() < 0.5 else _shape_mask(rng, W, H, box)
            layers.append((mask, colours[i % len(colours)]))

    # Each shape is anti-aliased on its own (drawn at 4×, then box-downsampled), then the shapes
    # are layered at the final size. That's also how vector renderers draw overlapping shapes,
    # and ~16× cheaper than layering at 4× size.
    premul = np.zeros((height, width, 3), np.float32)
    alpha = np.zeros((height, width), np.float32)
    for mask, colour in layers:
        m = cv2.resize(np.asarray(mask, np.float32) / 255, (width, height), interpolation=cv2.INTER_AREA)
        premul = colour * m[..., None] + premul * (1 - m[..., None])
        alpha = m + alpha * (1 - m)

    if rng.random() < 0.15 and knockout is None:  # soft drop shadow underneath
        off = max(1, int(rng.uniform(0.01, 0.03) * width))
        shadow = np.roll(alpha, (off, off), axis=(0, 1))
        shadow = cv2.GaussianBlur(shadow, (0, 0), sigmaX=off * 0.8 + 1) * rng.uniform(0.25, 0.5)
        alpha = alpha + shadow * (1 - alpha)  # shadow is black: premul colour unchanged

    fg = np.where(alpha[..., None] > 1e-4, premul / np.maximum(alpha[..., None], 1e-4), 0)
    return np.clip(fg, 0, 1).astype(np.float32), np.clip(alpha, 0, 1).astype(np.float32)


# --- backgrounds ---------------------------------------------------------------------------------


def gradient_background(rng, h, w, c1, c2) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if rng.random() < 0.3:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        t = np.hypot(xx - cx, yy - cy)
    else:
        ang = rng.uniform(0, 2 * math.pi)
        t = xx * math.cos(ang) + yy * math.sin(ang)
    t = (t - t.min()) / max(float(t.max() - t.min()), 1e-6)
    return (c1 * (1 - t[..., None]) + c2 * t[..., None]).astype(np.float32)


def textured_background(rng, h, w, base) -> np.ndarray:
    noise = np.zeros((h, w), np.float32)
    amp = 1.0
    for octave in range(5):
        cells = 2 ** (octave + 2)
        layer = rng.random((cells, max(2, cells * w // h))).astype(np.float32)
        noise += amp * cv2.resize(layer, (w, h), interpolation=cv2.INTER_CUBIC)
        amp *= 0.55
    noise = (noise - noise.mean()) / max(float(noise.std()), 1e-6)
    img = base + noise[..., None] * rng.uniform(0.04, 0.12) * rng.uniform(0.5, 1.5, 3).astype(np.float32)
    if rng.random() < 0.4:  # stripes or checks on top
        p = int(rng.integers(6, 40))
        yy, xx = np.mgrid[0:h, 0:w]
        pattern = ((xx // p + yy // p) % 2) if rng.random() < 0.5 else ((xx + yy) // p % 2)
        img = img + (pattern[..., None] - 0.5) * rng.uniform(0.05, 0.15)
    img = img + rng.normal(0, rng.uniform(0, 0.02), img.shape)  # sensor/paper grain
    return np.clip(img, 0, 1).astype(np.float32)


# --- degradation ---------------------------------------------------------------------------------


def degrade(rng, image: np.ndarray, extra: bool = False) -> tuple[np.ndarray, dict]:
    """Resampling blur and JPEG compression, like logos found on the web.

    ``extra`` (training) adds sensor noise and slight blur. Off by default so eval sets don't change.
    """
    h, w, _ = image.shape
    meta = {}
    if extra and rng.random() < 0.15:
        image = image + rng.normal(0, rng.uniform(0.005, 0.03), image.shape).astype(np.float32)
        meta["noise"] = True
    if extra and rng.random() < 0.1:
        image = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigmaX=rng.uniform(0.4, 1.0))
        meta["blur"] = True
    img = np.clip(np.rint(image * 255), 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        s = rng.uniform(0.5, 0.85)
        small = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        meta["rescale"] = round(s, 2)
    if rng.random() < 0.7:
        q = int(rng.integers(35, 96))
        ok, buf = cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q])
        assert ok
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
        meta["jpeg_quality"] = q
    return np.ascontiguousarray(img), meta


# --- samples -------------------------------------------------------------------------------------


def random_size(rng) -> tuple[int, int]:
    long_side = int(rng.integers(256, 1025))
    aspect = rng.choice([1.0, 1.0, 4 / 3, 3 / 2, 2.0, 3.0])
    short = max(96, int(long_side / aspect))
    return (long_side, short) if rng.random() < 0.75 else (short, long_side)


def make_sample(
    rng: np.random.Generator,
    category: str,
    size: tuple[int, int] | None = None,
    extra_degrade: bool = False,
    fonts: Sequence[str] | None = None,
    bg_images: Sequence | None = None,
) -> Sample:
    """Procedural logo on a background of the given category. ``size`` is (width, height)."""
    w, h = size if size is not None else random_size(rng)
    n_colours = int(rng.integers(1, 4))
    knockout = None

    if category == "flat":
        bg_c = background_colour(rng)
        bg = np.broadcast_to(bg_c, (h, w, 3)).astype(np.float32)
        colours = [random_colour(rng, [bg_c]) for _ in range(n_colours)]
    elif category == "gradient":
        c1 = background_colour(rng)
        c2 = shifted_colour(rng, c1, rng.uniform(10, 40))
        bg = gradient_background(rng, h, w, c1, c2)
        colours = [random_colour(rng, [c1, c2]) for _ in range(n_colours)]
    elif category == "textured":
        if bg_images and rng.random() < 0.5:
            bg = _image_background(rng, bg_images[int(rng.integers(len(bg_images)))], w, h)
            base = bg.reshape(-1, 3).mean(axis=0)  # logo colours stand out from the photo's average
        else:
            base = background_colour(rng)
            bg = textured_background(rng, h, w, base)
        colours = [random_colour(rng, [base], min_de=40) for _ in range(n_colours)]
    elif category == "low_contrast":
        bg_c = background_colour(rng)
        bg = np.broadcast_to(bg_c, (h, w, 3)).astype(np.float32)
        colours = [shifted_colour(rng, bg_c, rng.uniform(8, 15)) for _ in range(n_colours)]
    elif category == "bg_inside":
        bg_c = background_colour(rng)
        bg = np.broadcast_to(bg_c, (h, w, 3)).astype(np.float32)
        colours = [random_colour(rng, [bg_c])]
        knockout = bg_c
    else:
        raise ValueError(f"unknown category {category!r}")

    fg, alpha = render_logo(rng, w, h, colours, knockout=knockout, fonts=fonts)
    if category in ("flat", "low_contrast", "bg_inside"):  # solid backgrounds
        alpha, enclosed = settle_bg_coloured(fg, alpha, bg[0, 0])
        if category == "bg_inside" and enclosed < 16:
            category = "flat"  # the text ended up outside the badge: nothing enclosed is left
    composite = fg * alpha[..., None] + bg * (1 - alpha[..., None])
    image, meta = degrade(rng, composite, extra=extra_degrade)
    meta.update(category=category, size=f"{w}x{h}", colours=len(colours), source="procedural")
    return Sample(image=image, alpha=alpha, fg=fg, meta=meta)


# --- real logos (transparent PNGs) ---------------------------------------------------------------


def split_of(name: str, val_percent: int = 15) -> str:
    """Stable train/val split by file name: a logo is never in both."""
    return "val" if zlib.crc32(name.encode("utf-8")) % 100 < val_percent else "train"


def resize_rgba(fg: np.ndarray, alpha: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Resize in premultiplied space so transparent pixels don't bleed colour into the edges."""
    shrink = w < alpha.shape[1]
    interp = cv2.INTER_AREA if shrink else cv2.INTER_CUBIC
    premul = cv2.resize(fg * alpha[..., None], (w, h), interpolation=interp)
    a = np.clip(cv2.resize(alpha, (w, h), interpolation=interp), 0, 1)
    out = np.where(a[..., None] > 1e-4, premul / np.maximum(a[..., None], 1e-4), 0)
    return np.clip(out, 0, 1).astype(np.float32), a.astype(np.float32)


def load_logo_rgba8(path, max_side: int = 768) -> np.ndarray:
    """Load a transparent logo cropped to its visible pixels, at most ``max_side``: uint8 RGBA.

    Compact enough to cache (≈1 MB at 512 px)."""
    with Image.open(path) as im:
        rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255
    alpha = rgba[..., 3]
    ys, xs = np.nonzero(alpha > 0.01)
    if len(ys) == 0:
        raise ValueError(f"{path}: fully transparent")
    crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    fg, alpha = rgba[crop][..., :3], alpha[crop]
    scale = max_side / max(alpha.shape)
    if scale < 1:
        fg, alpha = resize_rgba(fg, alpha, max(1, round(alpha.shape[1] * scale)), max(1, round(alpha.shape[0] * scale)))
    return np.clip(np.rint(np.dstack([fg, alpha]) * 255), 0, 255).astype(np.uint8)


def split_rgba8(rgba8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rgba = rgba8.astype(np.float32) / 255
    return np.ascontiguousarray(rgba[..., :3]), np.ascontiguousarray(rgba[..., 3])


def load_logo(path, max_side: int = 768) -> tuple[np.ndarray, np.ndarray]:
    """Load a transparent logo, cropped to its visible pixels. Returns (fg RGB, alpha)."""
    return split_rgba8(load_logo_rgba8(path, max_side))


def recolour(rng, fg: np.ndarray) -> np.ndarray:
    """Colour variety: logos commonly exist in single-colour versions and in other palettes."""
    r = rng.random()
    if r < 0.2:  # single-colour version
        return np.broadcast_to(random_colour(rng, min_de=0), fg.shape).astype(np.float32).copy()
    if r < 0.35:  # palette shift
        hsv = cv2.cvtColor(fg.astype(np.float32), cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(0, 360)) % 360
        return np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), 0, 1)
    return fg


def place_logo(
    rng, fg: np.ndarray, alpha: np.ndarray, width: int, height: int, fill=(0.35, 0.95), crop_chance: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """Scale/rotate/position a logo on a transparent canvas of (height, width)."""
    if rng.random() < 0.15:  # small rotation
        lh, lw = alpha.shape
        pad = int(0.1 * max(lh, lw))
        fg = cv2.copyMakeBorder(fg, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        alpha = cv2.copyMakeBorder(alpha, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        m = cv2.getRotationMatrix2D((fg.shape[1] / 2, fg.shape[0] / 2), rng.uniform(-8, 8), 1.0)
        size = (fg.shape[1], fg.shape[0])
        premul = cv2.warpAffine(fg * alpha[..., None], m, size, flags=cv2.INTER_LINEAR)
        alpha = cv2.warpAffine(alpha, m, size, flags=cv2.INTER_LINEAR)
        fg = np.where(alpha[..., None] > 1e-4, premul / np.maximum(alpha[..., None], 1e-4), 0).astype(np.float32)
        ys, xs = np.nonzero(alpha > 0.01)
        fg, alpha = fg[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], alpha[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    lh, lw = alpha.shape
    scale = rng.uniform(*fill) * min(width / lw, height / lh)
    nw, nh = max(4, round(lw * scale)), max(4, round(lh * scale))
    fg, alpha = resize_rgba(fg, alpha, nw, nh)

    if rng.random() < crop_chance:  # partly out of frame, like a tight screenshot crop
        x = int(rng.uniform(-0.2 * nw, width - 0.8 * nw))
        y = int(rng.uniform(-0.2 * nh, height - 0.8 * nh))
    else:
        x = int(rng.uniform(0, max(width - nw, 0) + 1))
        y = int(rng.uniform(0, max(height - nh, 0) + 1))

    out_fg = np.zeros((height, width, 3), np.float32)
    out_a = np.zeros((height, width), np.float32)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + nw, width), min(y + nh, height)
    if x1 > x0 and y1 > y0:
        out_fg[y0:y1, x0:x1] = fg[y0 - y : y1 - y, x0 - x : x1 - x]
        out_a[y0:y1, x0:x1] = alpha[y0 - y : y1 - y, x0 - x : x1 - x]
    return out_fg, out_a


def _far_colour(rng, labs: np.ndarray, min_de: float, pick=background_colour) -> np.ndarray:
    """A background colour that at least 95% of the logo's colours stand out from."""
    colour = pick(rng)
    for _ in range(200):
        if (np.linalg.norm(labs - to_lab(colour), axis=1) >= min_de).mean() >= 0.95:
            break
        colour = pick(rng)
    return colour


# Below this colour difference (CIELAB ΔE) a logo pixel can't be told apart from a solid background.
SAME_AS_BG_DE = 6.0


def settle_bg_coloured(fg: np.ndarray, alpha: np.ndarray, bg_colour: np.ndarray) -> tuple[np.ndarray, int]:
    """Make the ground truth decidable on a solid background.

    Logo parts with the background's colour are invisible. They count as logo (opaque) only when other
    logo parts enclose them, like white text on a red badge on white. If they connect to the open
    background (blue letters on the same blue, running into the surroundings), nothing in the image
    says they exist: they become transparent.

    Returns (alpha, enclosed): the corrected alpha and how many opaque background-coloured pixels are
    enclosed (and so stay opaque).
    """
    bg_colour = np.asarray(bg_colour, np.float32)
    composite = fg * alpha[..., None] + bg_colour * (1 - alpha[..., None])
    de = np.linalg.norm(to_lab(composite) - to_lab(bg_colour), axis=-1)
    same = (de < SAME_AS_BG_DE).astype(np.uint8)
    _, labels = cv2.connectedComponents(same, connectivity=8)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    open_bg = np.isin(labels, border[border > 0]) & (same > 0)
    enclosed = int(((same > 0) & ~open_bg & (alpha > 0.5)).sum())
    return np.where(open_bg, 0.0, alpha).astype(np.float32), enclosed


def make_real_sample(
    rng: np.random.Generator,
    category: str,
    fg: np.ndarray,
    alpha: np.ndarray,
    size: tuple[int, int] | None = None,
    bg_images: list | None = None,
    extra_degrade: bool = False,
) -> Sample:
    """A real transparent logo on a background of the given category. ``size`` is (width, height)."""
    w, h = size if size is not None else random_size(rng)
    fg, alpha = place_logo(rng, fg, alpha, w, h)

    opaque = alpha > 0.9
    if opaque.sum() < 16:
        opaque = alpha > 0.3
    pix = fg[opaque]
    pix = pix[rng.integers(0, len(pix), min(256, len(pix)))] if len(pix) else np.zeros((1, 3), np.float32)
    labs = to_lab(pix)

    if category == "bg_inside":
        # Background = a colour that appears in the logo but doesn't cover all of it (white text on
        # a red badge, on white). Those parts stay opaque in the ground truth, but only where other
        # logo parts enclose them (see settle_bg_coloured).
        choice, tries = None, 0
        min_enclosed = max(16, int(0.01 * (alpha > 0.5).sum()))
        for idx in rng.permutation(len(pix))[:32]:
            share = (np.linalg.norm(labs - labs[idx], axis=1) < 10).mean()
            if not 0.05 <= share <= 0.6:
                continue
            settled, enclosed = settle_bg_coloured(fg, alpha, pix[idx])
            if enclosed >= min_enclosed:
                choice, alpha = pix[idx], settled
                break
            tries += 1
            if tries >= 8:
                break
        if choice is None:
            category = "flat"  # no logo colour that the rest of the logo encloses
        else:
            bg = np.broadcast_to(choice, (h, w, 3)).astype(np.float32)

    if category == "flat":
        bg_c = _far_colour(rng, labs, 25)
        alpha, _ = settle_bg_coloured(fg, alpha, bg_c)  # the few logo colours near bg_c
        bg = np.broadcast_to(bg_c, (h, w, 3)).astype(np.float32)
    elif category == "gradient":
        c1 = _far_colour(rng, labs, 25)
        c2 = shifted_colour(rng, c1, rng.uniform(10, 40))
        bg = gradient_background(rng, h, w, c1, c2)
    elif category == "textured":
        if bg_images and rng.random() < 0.5:
            bg = _image_background(rng, bg_images[int(rng.integers(len(bg_images)))], w, h)
        else:
            bg = textured_background(rng, h, w, _far_colour(rng, labs, 35))
    elif category == "low_contrast":
        base = pix[int(rng.integers(len(pix)))]
        bg_c = shifted_colour(rng, base, rng.uniform(8, 15))
        alpha, _ = settle_bg_coloured(fg, alpha, bg_c)
        bg = np.broadcast_to(bg_c, (h, w, 3)).astype(np.float32)
    elif category != "bg_inside":
        raise ValueError(f"unknown category {category!r}")

    composite = fg * alpha[..., None] + bg * (1 - alpha[..., None])
    image, meta = degrade(rng, composite, extra=extra_degrade)
    meta.update(category=category, size=f"{w}x{h}", source="real")
    return Sample(image=image, alpha=alpha, fg=fg, meta=meta)


def _image_background(rng, path, w: int, h: int) -> np.ndarray:
    """Random crop of a photo/texture, resized to cover (w, h)."""
    with Image.open(path) as im:
        im.draft("RGB", (w * 2, h * 2))  # JPEG: decode at reduced resolution directly (much faster)
        img = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih) * rng.uniform(1.0, 1.6)
    img = cv2.resize(img, (max(w, round(iw * scale)), max(h, round(ih * scale))), interpolation=cv2.INTER_AREA)
    y = int(rng.integers(0, img.shape[0] - h + 1))
    x = int(rng.integers(0, img.shape[1] - w + 1))
    return np.ascontiguousarray(img[y : y + h, x : x + w])
