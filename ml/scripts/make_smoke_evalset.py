"""Generate the synthetic smoke eval set: procedural logos with exact ground truth.

It checks the evaluation pipeline end to end and catches regressions. It is NOT a substitute
for the real eval set (real logos, hand-checked mattes): see ml/data/README.md.

    uv run python scripts/make_smoke_evalset.py --out data/eval/smoke --per-category 30
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from logo_matting import io
from logo_matting.evalset import write_manifest
from logo_matting.synth import CATEGORIES, make_sample


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/eval/smoke"))
    ap.add_argument("--per-category", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    for sub in ("images", "alpha", "fg"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for c_idx, category in enumerate(CATEGORIES):
        for i in range(args.per_category):
            # One generator per item: items stay identical if the count per category changes.
            rng = np.random.default_rng([args.seed, c_idx, i])
            s = make_sample(rng, category)
            item_id = f"{category}_{i:03d}"
            # JPEG artefacts are already baked into the pixels: store losslessly so they're not
            # compressed twice. The notes column records the JPEG quality used.
            image_rel = f"images/{item_id}.png"
            io.save_rgb(args.out / image_rel, s.image.astype(np.float32) / 255)
            io.save_alpha(args.out / f"alpha/{item_id}.png", s.alpha)
            io.save_rgb(args.out / f"fg/{item_id}.png", s.fg)
            notes = " ".join(f"{k}={v}" for k, v in s.meta.items() if k != "category")
            rows.append(
                {"id": item_id, "image": image_rel, "alpha": f"alpha/{item_id}.png", "fg": f"fg/{item_id}.png",
                     "category": category, "source": "synthetic", "notes": notes}
            )
        print(f"{category:13} {args.per_category} items")

    write_manifest(args.out, rows)
    print(f"Wrote {len(rows)} items to {args.out}")


if __name__ == "__main__":
    main()
