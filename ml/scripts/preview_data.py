"""Preview training samples and measure generation speed.

    uv run python scripts/preview_data.py --n 24 --out runs/preview/train.png
    uv run python scripts/preview_data.py --workers 8 --batches 20   # throughput with a DataLoader

Grid columns per sample: image (what the model sees) | true alpha | cut-out on a checkerboard.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from logo_matting import io
from logo_matting.dataset import (
    DEFAULT_BG_DIRS,
    DEFAULT_FONT_DIRS,
    DEFAULT_LOGO_DIRS,
    LogoMattingDataset,
)


def checker(h: int, w: int, cell: int = 16) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    return np.repeat(np.where((yy // cell + xx // cell) % 2, 0.8, 1.0)[..., None], 3, -1).astype(np.float32)


def grid(ds: LogoMattingDataset, n: int, tile: int, out: Path) -> float:
    strips, labels, times = [], [], []
    for i in range(n):
        t0 = time.perf_counter()
        s = ds.sample(i)
        times.append(time.perf_counter() - t0)
        a = s.alpha[..., None]
        cut = s.fg * a + checker(*s.alpha.shape) * (1 - a)
        row = np.concatenate([s.image / 255, np.repeat(a, 3, -1), cut], axis=1)
        im = Image.fromarray(io.to_u8(row)).resize((tile * 3, tile))
        strips.append(np.asarray(im))
        labels.append(f"{s.meta['category']} · {s.meta.get('source')} · {s.meta.get('logo', '')[:28]}")

    cols = 2
    rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile * 3 + (cols - 1) * 8, rows * tile), (40, 40, 40))
    draw = ImageDraw.Draw(sheet)
    for i, (strip, label) in enumerate(zip(strips, labels, strict=True)):
        x, y = (i % cols) * (tile * 3 + 8), (i // cols) * tile
        sheet.paste(Image.fromarray(strip), (x, y))
        draw.text((x + 4, y + 3), label, fill=(255, 60, 60))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return float(np.mean(times))


def throughput(ds: LogoMattingDataset, workers: int, batches: int, batch_size: int) -> None:
    import torch

    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=workers,
                                         persistent_workers=workers > 0)
    it = iter(loader)
    next(it)  # worker start-up
    t0 = time.perf_counter()
    for _ in range(batches):
        next(it)
    dt = (time.perf_counter() - t0) / batches
    print(f"DataLoader, {workers} workers: {dt * 1000:.0f} ms per batch of {batch_size} "
          f"({batch_size / dt:.0f} samples/s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logos", nargs="*", default=list(DEFAULT_LOGO_DIRS))
    ap.add_argument("--bgs", nargs="*", default=list(DEFAULT_BG_DIRS))
    ap.add_argument("--fonts", nargs="*", default=list(DEFAULT_FONT_DIRS))
    ap.add_argument("--split", default="train")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--tile", type=int, default=192)
    ap.add_argument("--out", type=Path, default=Path("runs/preview/train.png"))
    ap.add_argument("--workers", type=int, default=0, help="also measure DataLoader throughput")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    common = {"split": args.split, "size": args.size, "bg_dirs": args.bgs, "font_dirs": args.fonts}
    ds = LogoMattingDataset(args.logos, deterministic=True, **common)
    print(f"{args.split} split: {len(ds.logos)} real logos, {len(ds.bg_images)} photos, {len(ds.fonts)} fonts")
    ms = grid(ds, args.n, args.tile, args.out) * 1000
    print(f"Single process: {ms:.0f} ms per sample at {args.size}²")
    print(f"Preview: {args.out}")
    if args.workers:
        throughput(LogoMattingDataset(args.logos, **common), args.workers, args.batches, args.batch_size)


if __name__ == "__main__":
    main()
