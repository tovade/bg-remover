"""Eval set from held-out real logos: real transparent logos composited onto every background
category, with exact ground truth. Only logos in the "val" split are used, so training never
sees them (split rule: logo_matting.synth.split_of).

    uv run python scripts/make_composite_evalset.py --out data/eval/real_composite_v2

v2 (2026-12-07): bg_inside only where the background-coloured parts are enclosed by the rest of the
logo (synth.settle_bg_coloured), plus extra bg_inside images per qualifying logo. v1 (real_composite)
is kept for comparing with older results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from logo_matting import io
from logo_matting.dataset import DEFAULT_BG_DIRS, DEFAULT_LOGO_DIRS, find_images, find_logos
from logo_matting.evalset import write_manifest
from logo_matting.synth import CATEGORIES, load_logo, make_real_sample


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logos", nargs="*", default=list(DEFAULT_LOGO_DIRS))
    ap.add_argument("--bgs", nargs="*", default=list(DEFAULT_BG_DIRS), help="photo backgrounds (val split used)")
    ap.add_argument("--out", type=Path, default=Path("data/eval/real_composite_v2"))
    ap.add_argument("--per-logo", type=int, default=1, help="images per logo per category")
    ap.add_argument("--bg-inside-extra", type=int, default=2,
                    help="extra bg_inside images per logo, kept only when the logo qualifies (few logos do)")
    ap.add_argument("--seed", type=int, default=4321)
    args = ap.parse_args()

    logos = find_logos(args.logos, "val")
    if not logos:
        raise SystemExit("No val-split logos found.")
    photos = find_images(args.bgs, "val")  # held-out photos: training never sees them either
    print(f"{len(logos)} held-out logos, {len(photos)} held-out photos")
    for sub in ("images", "alpha", "fg"):
        (args.out / sub).mkdir(parents=True, exist_ok=True)

    rows = []
    for l_idx, path in enumerate(logos):
        fg0, alpha0 = load_logo(path)
        for c_idx, category in enumerate(CATEGORIES):
            extra = args.bg_inside_extra if category == "bg_inside" else 0
            for k in range(args.per_logo + extra):
                rng = np.random.default_rng([args.seed, l_idx, c_idx, k])
                s = make_real_sample(rng, category, fg0, alpha0, bg_images=photos)
                if k >= args.per_logo and s.meta["category"] != category:
                    continue  # an extra that fell back to another category: not needed
                item_id = f"{s.meta['category']}_{path.stem[:40]}_{c_idx}{k}"
                io.save_rgb(args.out / f"images/{item_id}.png", s.image.astype(np.float32) / 255)
                io.save_alpha(args.out / f"alpha/{item_id}.png", s.alpha)
                io.save_rgb(args.out / f"fg/{item_id}.png", s.fg)
                notes = " ".join(f"{k_}={v}" for k_, v in s.meta.items() if k_ != "category")
                rows.append({"id": item_id, "image": f"images/{item_id}.png", "alpha": f"alpha/{item_id}.png",
                             "fg": f"fg/{item_id}.png", "category": s.meta["category"],
                             "source": f"wikimedia:{path.name}", "notes": notes})
    write_manifest(args.out, rows)
    print(f"Wrote {len(rows)} items from {len(logos)} held-out logos to {args.out}")


if __name__ == "__main__":
    main()
