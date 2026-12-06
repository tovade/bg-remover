"""Start a real eval set: run the baseline on a folder of logo images to get draft mattes.

    uv run python scripts/prelabel.py --set data/eval/real

Expects images in <set>/images/. Writes:
- <set>/alpha_draft/<id>.png: baseline matte (white = logo) to correct by hand in an image editor
  (GIMP, Krita, Photopea...), then save to <set>/alpha/<id>.png
- <set>/manifest.csv: one row per image (existing rows are kept). Fill in the category column.

evaluate.py skips items whose alpha/<id>.png doesn't exist yet, so the set can grow gradually.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from logo_matting import io
from logo_matting.baseline import remove_background
from logo_matting.evalset import load_manifest, write_manifest

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", dest="eval_set", type=Path, default=Path("data/eval/real"))
    args = ap.parse_args()

    images_dir = args.eval_set / "images"
    if not images_dir.is_dir():
        raise SystemExit(f"Put real logo images in {images_dir} first.")
    (args.eval_set / "alpha_draft").mkdir(exist_ok=True)
    (args.eval_set / "alpha").mkdir(exist_ok=True)

    existing = {}
    if (args.eval_set / "manifest.csv").is_file():
        for it in load_manifest(args.eval_set):
            existing[it.id] = {
                "id": it.id, "image": it.image.relative_to(args.eval_set).as_posix(),
                "alpha": it.alpha.relative_to(args.eval_set).as_posix(), "fg": "", "category": it.category,
                "source": it.source, "notes": it.notes,
            }

    new = 0
    for path in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        item_id = path.stem
        draft = args.eval_set / "alpha_draft" / f"{item_id}.png"
        if not draft.exists():
            io.save_alpha(draft, remove_background(io.load_rgb(path)).alpha)
        if item_id not in existing:
            existing[item_id] = {"id": item_id, "image": f"images/{path.name}", "alpha": f"alpha/{item_id}.png",
                                     "category": "", "source": "real"}
            new += 1

    write_manifest(args.eval_set, list(existing.values()))
    print(f"{len(existing)} items in manifest ({new} new). Drafts in {args.eval_set / 'alpha_draft'}")


if __name__ == "__main__":
    main()
