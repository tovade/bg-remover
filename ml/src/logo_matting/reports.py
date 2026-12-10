"""Bad-result reports from the app ("Report a bad result", Settings → "Keep my touch-ups for training").

The app saves one folder per image (format ``logo-bg-report/1``, see ``app/src-tauri/src/reports.rs``):
``input.png``, ``model_alpha.png`` (16-bit), ``corrected_alpha.png`` (16-bit, when the user corrected
something), ``painted.png`` (where they brushed), ``strokes.json`` and ``meta.json``.

``import_reports`` turns them into two folders in the eval-set format (``evalset.py``):

- a **test set** of real failures (a stable 25% of reports, by folder name): never trained on;
- a **training set**, the rest, with a ``weight/`` image per item: where the user painted, which the
  training loss weighs more, because there the model was demonstrably wrong.

Reports without a correction have no right answer to learn from or score against: they are listed,
not imported. Correct them in the app (Keep/Remove) and report again, or label them by hand.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import io, synth
from .evalset import load_manifest, write_manifest

FORMAT = "logo-bg-report/1"
TEST_PERCENT = 25


def default_reports_dir() -> Path:
    """Where the app keeps reports on Windows (Tauri's app-data folder for its identifier)."""
    import os

    return Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming")) / "com.logobgremover.app" / "reports"


def load_matte(path: Path) -> np.ndarray:
    """A grey PNG as float32 in [0, 1], 8- or 16-bit (``io.load_alpha`` assumes 8-bit)."""
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        a = a[..., -1]
    return (a.astype(np.float32) / (65535.0 if a.dtype == np.uint16 or a.max() > 255 else 255.0)).clip(0, 1)


@dataclass
class Report:
    dir: Path
    meta: dict

    @property
    def id(self) -> str:
        return self.dir.name

    @property
    def corrected(self) -> bool:
        return bool(self.meta.get("corrected")) and (self.dir / "corrected_alpha.png").is_file()

    @property
    def split(self) -> str:
        """"test" or "train", stable per image."""
        return "test" if synth.split_of(self.id, val_percent=TEST_PERCENT) == "val" else "train"

    @property
    def category(self) -> str:
        return self.meta.get("reason") or "unspecified"


def find_reports(root: Path) -> list[Report]:
    out = []
    for meta_path in sorted(Path(root).glob("*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("format") == FORMAT:
            out.append(Report(meta_path.parent, meta))
    return out


def import_reports(root: Path, test_out: Path, train_out: Path) -> dict:
    """Rebuilds ``test_out`` and ``train_out`` from the reports in ``root``. Returns a summary."""
    reports = find_reports(root)
    summary = {"reports": len(reports), "test": 0, "train": 0, "uncorrected": [], "model_mae_test": None}
    rows = {"test": [], "train": []}
    outs = {"test": test_out, "train": train_out}
    for out in outs.values():
        if out.exists():
            shutil.rmtree(out)
        for sub in ("images", "alpha", "weight"):
            (out / sub).mkdir(parents=True)

    errors = []
    for r in reports:
        if not r.corrected:
            summary["uncorrected"].append(r.id)
            continue
        out = outs[r.split]
        shutil.copyfile(r.dir / "input.png", out / f"images/{r.id}.png")
        corrected = load_matte(r.dir / "corrected_alpha.png")
        io.save_alpha(out / f"alpha/{r.id}.png", corrected)
        painted = r.dir / "painted.png"
        weight = load_matte(painted) if painted.is_file() else np.zeros_like(corrected)
        io.save_alpha(out / f"weight/{r.id}.png", weight)
        if r.split == "test":
            errors.append(float(np.abs(load_matte(r.dir / "model_alpha.png") - corrected).mean() * 1000))
        notes = " ".join(
            f"{k}={v}" for k, v in {
                "model": (r.meta.get("model") or {}).get("version"),
                "strokes": r.meta.get("strokes"),
                "note": (r.meta.get("note") or "").replace(",", ";").replace("\n", " ")[:120] or None,
            }.items() if v is not None
        )
        rows[r.split].append({"id": r.id, "image": f"images/{r.id}.png", "alpha": f"alpha/{r.id}.png",
                              "category": r.category, "source": f"report:{r.meta.get('name', '')}",
                              "notes": notes})
        summary[r.split] += 1
    for split, out in outs.items():
        write_manifest(out, rows[split])
    if errors:
        summary["model_mae_test"] = float(np.mean(errors))
    return summary


class ReportItems:
    """Training items from an imported report set: the real image and its corrected alpha, at a random
    scale on a ``size`` × ``size`` canvas (edges repeated outward), with a per-pixel loss weight of
    ``1 + painted_weight × painted``. The logo's true colours are unknown, so ``fg_valid`` is 0: the
    colour losses skip these items."""

    def __init__(self, root: str | Path, size: int = 512, painted_weight: float = 4.0):
        self.root = Path(root)
        self.items = load_manifest(self.root) if (self.root / "manifest.csv").is_file() else []
        self.size = size
        self.painted_weight = painted_weight

    def __len__(self) -> int:
        return len(self.items)

    def sample(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        item = self.items[int(rng.integers(len(self.items)))]
        image = io.load_rgb(item.image)
        alpha = load_matte(item.alpha)
        wpath = self.root / "weight" / item.alpha.name
        painted = load_matte(wpath) if wpath.is_file() else np.zeros_like(alpha)

        h, w = alpha.shape
        s = min(self.size * rng.uniform(0.6, 1.0) / max(h, w), 2.0)
        nw, nh = max(8, round(w * s)), max(8, round(h * s))
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        image = cv2.resize(image, (nw, nh), interpolation=interp)
        alpha = cv2.resize(alpha, (nw, nh), interpolation=interp)
        painted = cv2.resize(painted, (nw, nh), interpolation=interp)

        top, left = int(rng.integers(self.size - nh + 1)), int(rng.integers(self.size - nw + 1))
        pad = (top, self.size - nh - top, left, self.size - nw - left)
        image = cv2.copyMakeBorder(image, *pad, cv2.BORDER_REPLICATE)
        alpha = cv2.copyMakeBorder(alpha, *pad, cv2.BORDER_REPLICATE)
        painted = cv2.copyMakeBorder(painted, *pad, cv2.BORDER_CONSTANT, value=0)
        image, _ = synth.degrade(rng, image.astype(np.float32), extra=True)
        return {
            "image": image,  # uint8 (H, W, 3)
            "alpha": alpha.clip(0, 1).astype(np.float32),
            "fg": image.astype(np.float32) / 255,  # placeholder, not trained on (fg_valid = 0)
            "weight": (1 + self.painted_weight * painted).astype(np.float32),
        }
