"""Find the training logos a model gets wrong, so the next run can show them more often.

    uv run python scripts/mine_hard.py --run runs/train/regnety016_unet_3k
    uv run python scripts/train.py --config configs/...yaml   # with data.hard_list / data.hard_ratio

Puts every *training* logo on every background type (``--rounds`` times, random placement and colours,
as in training), runs the model and writes the alpha MAE per (logo, category) to ``--out`` (CSV, worst
first). The training set gets hard cases from it (``dataset.LogoMattingDataset(hard_list=...)``).

Only the training split is mined: held-out logos and the test sets stay unseen, so their scores still
mean something.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from logo_matting import synth
from logo_matting.dataset import CATEGORY_WEIGHTS, LogoMattingDataset
from logo_matting.model import load_checkpoint


class Pairs(Dataset):
    """Item i: logo i // (categories × rounds) on one background type, deterministic."""

    def __init__(self, base: LogoMattingDataset, categories: list[str], rounds: int, size: int, seed: int):
        self.base, self.categories, self.rounds, self.size, self.seed = base, categories, rounds, size, seed

    def __len__(self) -> int:
        return len(self.base.logos) * len(self.categories) * self.rounds

    def __getitem__(self, i: int):
        per_logo = len(self.categories) * self.rounds
        logo, cat = i // per_logo, self.categories[(i % per_logo) // self.rounds]
        rng = np.random.default_rng([self.seed, i])
        fg, alpha = self.base._logo(self.base.logos[logo])
        fg = synth.recolour(rng, fg)
        s = synth.make_real_sample(rng, cat, fg, alpha, (self.size, self.size), self.base.bg_images,
                                   extra_degrade=True)
        image = torch.from_numpy(s.image).permute(2, 0, 1).float().div_(255)
        # make_real_sample falls back to "flat" when a logo has no enclosed colour for bg_inside.
        return image, torch.from_numpy(s.alpha)[None], logo, s.meta["category"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="training run folder (its model.pt is used)")
    ap.add_argument("--logo-dirs", nargs="+", default=["data/sources/wikimedia_pd_textlogo_3k"])
    ap.add_argument("--bg-dirs", nargs="+", default=["data/sources/wikimedia_cc0_photos_2k"])
    ap.add_argument("--rounds", type=int, default=2, help="samples per logo and category")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, help="default: data/hard/<run name>.csv")
    args = ap.parse_args()
    out = args.out or Path("data/hard") / f"{args.run.name}.csv"

    base = LogoMattingDataset(args.logo_dirs, split="train", bg_dirs=args.bg_dirs, size=args.size, cache_size=200)
    pairs = Pairs(base, list(CATEGORY_WEIGHTS), args.rounds, args.size, seed=11)
    print(f"{len(base.logos)} training logos × {len(CATEGORY_WEIGHTS)} categories × {args.rounds} = {len(pairs)} samples")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(args.run / "model.pt", device).to(memory_format=torch.channels_last)
    loader = DataLoader(pairs, batch_size=16, num_workers=args.workers, persistent_workers=False)
    errors: dict[tuple[int, str], list[float]] = defaultdict(list)
    t0 = time.time()
    with torch.inference_mode():
        for n, (image, alpha, logo, cat) in enumerate(loader):
            x = image.to(device).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(x).float()[:, :1]
            mae = (pred.cpu() - alpha).abs().mean(dim=(1, 2, 3)) * 1000
            for li, c, e in zip(logo.tolist(), cat, mae.tolist(), strict=True):
                errors[(li, c)].append(e)
            if n % 100 == 0:
                print(f"  {(n + 1) * 16:6d}/{len(pairs)}  {time.time() - t0:.0f} s", flush=True)

    rows = sorted(((base.logos[li].name, c, float(np.mean(es))) for (li, c), es in errors.items()),
                  key=lambda r: r[2], reverse=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["logo", "category", "mae"])
        w.writerows((name, c, f"{e:.2f}") for name, c, e in rows)
    maes = np.array([r[2] for r in rows])
    print(f"{len(rows)} (logo, category) pairs in {time.time() - t0:.0f} s -> {out}")
    print(f"  MAE mean {maes.mean():.1f}, median {np.median(maes):.1f}, worst 25% from {np.quantile(maes, 0.75):.1f}")
    by_cat = defaultdict(list)
    for _, c, e in rows:
        by_cat[c].append(e)
    print("  " + ", ".join(f"{c} {np.mean(v):.1f}" for c, v in by_cat.items()))
    print("  worst: " + ", ".join(f"{n} ({c}) {e:.0f}" for n, c, e in rows[:8]))


if __name__ == "__main__":
    main()
