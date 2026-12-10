"""PyTorch dataset: an unlimited stream of composited logo images with exact ground truth.

Every item is generated on the fly: a logo (real transparent PNG or procedural) placed on a
background of a random category, then degraded (JPEG, resampling, noise). The model sees
image → predicts alpha + foreground colour.

Train/val use disjoint real logos (stable split by file name, see ``synth.split_of``).

Optionally, a share of training items comes from the app's bad-result reports (``reports.py``): real
images with the user's corrections, a per-pixel loss ``weight`` and ``fg_valid`` = 0.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from . import synth
from .onnx_infer import centre_pad
from .reports import ReportItems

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


def load_hard(path: str | Path, logos: Sequence[Path], top: float) -> list[tuple[Path, str]]:
    """The worst ``top`` share of (logo, category) pairs in a ``mine_hard.py`` CSV, for logos in ``logos``
    (so held-out logos never come in through it)."""
    import csv

    by_name = {p.name: p for p in logos}
    with Path(path).open(encoding="utf-8") as f:
        rows = [(r["logo"], r["category"], float(r["mae"])) for r in csv.DictReader(f)]
    rows = [r for r in rows if r[0] in by_name]
    rows.sort(key=lambda r: r[2], reverse=True)
    return [(by_name[name], cat) for name, cat, _ in rows[: max(1, round(len(rows) * top))]] if rows else []


def small_size(rng: np.random.Generator, canvas: int) -> tuple[int, int]:
    """(width, height) of a small image: long side 96–480 px (at most ``canvas``), mostly wide."""
    long_side = int(rng.integers(96, min(480, canvas) + 1))
    aspect = rng.choice([1.0, 1.5, 2.0, 3.0, 4.0])
    short = max(32, int(long_side / aspect))
    return (long_side, short) if rng.random() < 0.75 else (short, long_side)


def pad_to(s: synth.Sample, size: int) -> synth.Sample:
    """A sample grown to ``size`` × ``size``: centred, edge pixels repeated, as inference pads small
    inputs. Image, alpha and foreground are padded alike, so the labels stay consistent."""
    h, w = s.alpha.shape
    top, bottom, left, right = centre_pad(h, w, size)

    def grow(a):
        return cv2.copyMakeBorder(a, top, bottom, left, right, cv2.BORDER_REPLICATE)

    s.meta["padded_from"] = f"{w}x{h}"
    return synth.Sample(image=grow(s.image), alpha=grow(s.alpha), fg=grow(s.fg), meta=s.meta)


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
        report_dir: an imported report training set (``scripts/import_reports.py``), or None.
        report_ratio: share of items taken from it (if it has any). Items then also carry ``weight``
            (per-pixel loss weight) and ``fg_valid``.
        painted_weight: extra loss weight where the user painted a correction.
        small_ratio: share of items made at a small, often wide size (long side 96–480 px, see
            ``small_size``) and then padded up to ``size`` × ``size`` the way inference pads small images
            (centred, edge pixels repeated: ``onnx_infer.centre_pad``). Without them the model only sees
            logos with room around them on a 512² canvas, and drops small, tightly cropped ones whole.
        hard_list: a CSV from ``scripts/mine_hard.py``: alpha MAE per (logo, category) for an earlier
            model. Its worst ``hard_top`` share of pairs (training logos only) are the hard cases.
        hard_ratio: share of items made from a hard case (that logo on that background type).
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
        report_dir: str | Path | None = None,
        report_ratio: float = 0.0,
        painted_weight: float = 4.0,
        small_ratio: float = 0.0,
        hard_list: str | Path | None = None,
        hard_ratio: float = 0.0,
        hard_top: float = 0.25,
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
        reports = ReportItems(report_dir, size, painted_weight) if report_dir and report_ratio > 0 else None
        self.reports = reports if reports is not None and len(reports) else None
        self.report_ratio = report_ratio
        self.small_ratio = small_ratio
        self.hard = load_hard(hard_list, self.logos, hard_top) if hard_list and hard_ratio > 0 else []
        self.hard_ratio = hard_ratio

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
        small = rng.random() < self.small_ratio
        size = small_size(rng, self.size) if small else (self.size, self.size)
        extra = self.split == "train"
        hard = self.hard and rng.random() < self.hard_ratio
        if hard or (self.logos and rng.random() < self.real_ratio):
            if hard:
                path, category = self.hard[int(rng.integers(len(self.hard)))]
            else:
                path = self.logos[int(rng.integers(len(self.logos)))]
            fg, alpha = self._logo(path)
            fg = synth.recolour(rng, fg)
            s = synth.make_real_sample(rng, category, fg, alpha, size, self.bg_images, extra_degrade=extra)
            s.meta["logo"] = path.name
            if hard:
                s.meta["hard"] = True
        else:
            s = synth.make_sample(rng, category, size=size, extra_degrade=extra, fonts=self.fonts,
                                  bg_images=self.bg_images)
        return pad_to(s, self.size) if small else s

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if self.reports is not None:
            rng = np.random.default_rng([self.seed, index, 1]) if self.deterministic else np.random.default_rng()
            if rng.random() < self.report_ratio:
                r = self.reports.sample(rng)
                return self._tensors(r["image"], r["alpha"], r["fg"], r["weight"], fg_valid=0.0)
        s = self.sample(index)
        if self.reports is None:
            return self._tensors(s.image, s.alpha, s.fg)
        return self._tensors(s.image, s.alpha, s.fg, np.ones_like(s.alpha, dtype=np.float32), fg_valid=1.0)

    @staticmethod
    def _tensors(image, alpha, fg, weight=None, fg_valid=1.0) -> dict[str, torch.Tensor]:
        out = {
            "image": torch.from_numpy(image).permute(2, 0, 1).float().div_(255),  # (3, H, W) in [0, 1]
            "alpha": torch.from_numpy(alpha)[None].float(),  # (1, H, W)
            "fg": torch.from_numpy(np.ascontiguousarray(fg)).permute(2, 0, 1).float(),  # (3, H, W)
        }
        if weight is not None:
            out["weight"] = torch.from_numpy(weight)[None].float()  # (1, H, W)
            out["fg_valid"] = torch.tensor(fg_valid)
        return out
