"""PyTorch dataset: an unlimited stream of composited logo images with exact ground truth.

Every item is generated on the fly: a logo (real transparent PNG or procedural) placed on a
background of a random category, then degraded (JPEG, resampling, noise). The model sees
image → predicts alpha + foreground colour.

Train/val use disjoint real logos (stable split by file name, see ``synth.split_of``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import synth

# Sampling weights per background category. The hard cases (textured, bg_inside) are
# over-represented compared to real life, where most logos sit on white.
CATEGORY_WEIGHTS = {
    "flat": 0.30,
    "gradient": 0.15,
    "textured": 0.25,
    "low_contrast": 0.12,
    "bg_inside": 0.18,
}

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
FONT_EXTS = (".ttf", ".otf")

# Default data folders, relative to ml/ (see ml/data/README.md).
DEFAULT_LOGO_DIRS = ("data/sources/wikimedia_pd_textlogo",)
DEFAULT_BG_DIRS = ("data/sources/wikimedia_cc0_photos",)
DEFAULT_FONT_DIRS = ("data/sources/fonts",)


def find_logos(dirs: Sequence[str | Path], split: str) -> list[Path]:
    return sorted(
        p for d in dirs for p in Path(d).glob("*.png") if synth.split_of(p.name) == split
    )


def find_images(dirs: Sequence[str | Path], split: str | None = None) -> list[Path]:
    """Background photos. With ``split``, only that side of the stable train/val split."""
    return sorted(
        p for d in dirs for p in Path(d).rglob("*")
        if p.suffix.lower() in IMAGE_EXTS and (split is None or synth.split_of(p.name) == split)
    )


def find_fonts(dirs: Sequence[str | Path]) -> list[str]:
    return sorted(str(p) for d in dirs for p in Path(d).rglob("*") if p.suffix.lower() in FONT_EXTS)


class LogoMattingDataset(Dataset):
    """
    Args:
        logo_dirs: folders of transparent logo PNGs (e.g. data/sources/wikimedia_pd_textlogo).
        split: "train" or "val": which half of the real logos to use.
        size: square crop size in pixels.
        length: items per epoch (generation is unlimited; this only sets the epoch length).
        real_ratio: share of items that use a real logo (the rest are procedural).
        bg_dirs: folders of photos used for half of the "textured" backgrounds (split like logos).
        font_dirs: folders of .ttf/.otf fonts for procedural wordmarks (default: Pillow's own font).
        deterministic: same item for the same index every time (use for validation).
        cache_size: decoded logos kept per worker process (≈0.6 MB each at 512 px). With 8 workers,
            600 is ≈3 GB in total; without a cap, 2,500+ logos would need ≈15 GB.
    """

    def __init__(
        self,
        logo_dirs: Sequence[str | Path] = (),
        split: str = "train",
        size: int = 512,
        length: int = 20_000,
        real_ratio: float = 0.6,
        bg_dirs: Sequence[str | Path] = (),
        font_dirs: Sequence[str | Path] = (),
        weights: dict[str, float] | None = None,
        deterministic: bool = False,
        seed: int = 0,
        cache_size: int = 600,
    ):
        self.logos = find_logos(logo_dirs, split)
        self.bg_images = find_images(bg_dirs, split)
        self.fonts = find_fonts(font_dirs)
        self.size = size
        self.length = length
        self.real_ratio = real_ratio if self.logos else 0.0
        w = weights or CATEGORY_WEIGHTS
        self.categories = list(w)
        self.probs = np.array([w[c] for c in self.categories], dtype=np.float64)
        self.probs /= self.probs.sum()
        self.deterministic = deterministic
        self.seed = seed
        self.split = split
        # Decoded logos, per worker process, oldest dropped first beyond cache_size.
        self._cache: dict[Path, np.ndarray] = {}
        self.cache_size = cache_size

    def _logo(self, path: Path) -> tuple[np.ndarray, np.ndarray]:
        if path not in self._cache:
            if len(self._cache) >= self.cache_size:
                del self._cache[next(iter(self._cache))]  # dicts keep insertion order: oldest first
            # A logo is never placed larger than the canvas: no need to keep more pixels.
            self._cache[path] = synth.load_logo_rgba8(path, max_side=self.size)
        return synth.split_rgba8(self._cache[path])

    def __len__(self) -> int:
        return self.length

    def sample(self, index: int) -> synth.Sample:
        rng = np.random.default_rng([self.seed, index]) if self.deterministic else np.random.default_rng()
        category = str(rng.choice(self.categories, p=self.probs))
        size = (self.size, self.size)
        extra = self.split == "train"
        if self.logos and rng.random() < self.real_ratio:
            path = self.logos[int(rng.integers(len(self.logos)))]
            fg, alpha = self._logo(path)
            fg = synth.recolour(rng, fg)
            s = synth.make_real_sample(rng, category, fg, alpha, size, self.bg_images, extra_degrade=extra)
            s.meta["logo"] = path.name
            return s
        return synth.make_sample(rng, category, size=size, extra_degrade=extra, fonts=self.fonts,
                                 bg_images=self.bg_images)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        s = self.sample(index)
        return {
            "image": torch.from_numpy(s.image).permute(2, 0, 1).float().div_(255),  # (3, H, W) in [0, 1]
            "alpha": torch.from_numpy(s.alpha)[None].float(),  # (1, H, W)
            "fg": torch.from_numpy(np.ascontiguousarray(s.fg)).permute(2, 0, 1).float(),  # (3, H, W)
        }
