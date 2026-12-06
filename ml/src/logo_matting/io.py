"""Image loading/saving. Arrays are float32 in [0, 1]: RGB is (H, W, 3), alpha is (H, W)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: str | Path, flatten_on: float = 1.0) -> np.ndarray:
    """Load an image as RGB. Transparent images are flattened onto a grey level (white by default)."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255
            a = rgba[..., 3:]
            return rgba[..., :3] * a + flatten_on * (1 - a)
        return np.asarray(im.convert("RGB"), dtype=np.float32) / 255


def load_alpha(path: str | Path) -> np.ndarray:
    """Load a matte: the alpha channel if the file has one, else the grey levels."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA", "PA"):
            return np.asarray(im.getchannel("A"), dtype=np.float32) / 255
        return np.asarray(im.convert("L"), dtype=np.float32) / 255


def to_u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(x) * 255), 0, 255).astype(np.uint8)


def save_rgb(path: str | Path, rgb: np.ndarray, quality: int | None = None) -> None:
    im = Image.fromarray(to_u8(rgb), "RGB")
    if quality is not None:
        im.save(path, quality=quality)
    else:
        im.save(path)


def save_alpha(path: str | Path, alpha: np.ndarray) -> None:
    Image.fromarray(to_u8(alpha), "L").save(path)


def save_rgba(path: str | Path, rgb: np.ndarray, alpha: np.ndarray) -> None:
    rgba = np.concatenate([to_u8(rgb), to_u8(alpha)[..., None]], axis=-1)
    Image.fromarray(rgba, "RGBA").save(path)
