"""Run a background-removal method on an eval set and report scores per category.

    uv run python scripts/evaluate.py --method baseline --set data/eval/smoke
    uv run python scripts/evaluate.py --method baseline --set data/eval/smoke --save-preds
    uv run python scripts/evaluate.py --method runs/train/<run> --set data/eval/real_composite
    uv run python scripts/evaluate.py --method ../models/logo_matting.onnx --set data/eval/real_composite_v2

Writes report.md, report.json (and predicted RGBA PNGs with --save-preds) to
runs/eval/<method>__<set>__<timestamp>/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from logo_matting import io
from logo_matting.evalset import load_manifest
from logo_matting.methods import get_method, method_label
from logo_matting.metrics import evaluate

# (key, header, format, higher is better)
COLUMNS = [
    ("mae", "MAE↓", "{:.1f}", False),
    ("mse", "MSE↓", "{:.1f}", False),
    ("grad", "Grad↓", "{:.2f}", False),
    ("iou", "IoU↑", "{:.3f}", True),
    ("boundary_f", "BoundF↑", "{:.3f}", True),
    ("hole_acc", "Holes↑", "{:.3f}", True),
    ("edge_comp", "EdgeComp↓", "{:.1f}", False),
    ("ms", "ms", "{:.0f}", False),
]


def summarise(rows: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {"n": len(rows)}
    for key, *_ in COLUMNS:
        vals = [r[key] for r in rows if not math.isnan(r[key])]
        out[key] = float(np.mean(vals)) if vals else float("nan")
    return out


def table(summary: dict[str, dict[str, float]]) -> str:
    head = "| category | n | " + " | ".join(h for _, h, _, _ in COLUMNS) + " |"
    sep = "|---|---|" + "---|" * len(COLUMNS)
    lines = [head, sep]
    for cat, s in summary.items():
        cells = ["–" if math.isnan(s[k]) else fmt.format(s[k]) for k, _, fmt, _ in COLUMNS]
        name = f"**{cat}**" if cat == "all" else cat
        lines.append(f"| {name} | {s['n']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def checkerboard(h: int, w: int, cell: int = 12) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    board = np.where((yy // cell + xx // cell) % 2 == 0, 0.8, 1.0).astype(np.float32)
    return np.repeat(board[..., None], 3, axis=-1)


def contact_sheet(rows: list[dict], items_by_id: dict, run_dir: Path, tile: int = 256) -> Path:
    """Per category: the worst item and the median item by MAE.
    Columns: input | true matte | predicted matte | cut-out on a checkerboard."""
    from PIL import Image, ImageDraw

    picks = []
    for cat in sorted({r["category"] for r in rows}):
        ranked = sorted((r for r in rows if r["category"] == cat), key=lambda r: r["mae"], reverse=True)
        picks += [ranked[0], ranked[len(ranked) // 2]]

    def fit(img: np.ndarray) -> np.ndarray:
        im = Image.fromarray(io.to_u8(img))
        im.thumbnail((tile, tile))
        canvas = Image.new("RGB", (tile, tile), (40, 40, 40))
        canvas.paste(im, ((tile - im.width) // 2, (tile - im.height) // 2))
        return np.asarray(canvas, np.float32) / 255

    strips = []
    for r in picks:
        item = items_by_id[r["id"]]
        rgb = io.load_rgb(item.image)
        gt = io.load_alpha(item.alpha)
        pred = Image.open(run_dir / "preds" / f"{r['id']}.png")
        pred_rgba = np.asarray(pred, np.float32) / 255
        pa = pred_rgba[..., 3:]
        cutout = pred_rgba[..., :3] * pa + checkerboard(*gt.shape) * (1 - pa)
        g3 = lambda a: np.repeat(a[..., None], 3, axis=-1)
        strips.append(np.concatenate([fit(rgb), fit(g3(gt)), fit(g3(pa[..., 0])), fit(cutout)], axis=1))

    sheet = Image.fromarray(io.to_u8(np.concatenate(strips, axis=0)))
    draw = ImageDraw.Draw(sheet)
    for i, r in enumerate(picks):
        draw.text((6, i * tile + 4), f"{r['id']}  MAE {r['mae']:.0f}", fill=(255, 80, 80))
    path = run_dir / "overview.png"
    sheet.save(path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="baseline")
    ap.add_argument("--set", dest="eval_set", type=Path, default=Path("data/eval/smoke"))
    ap.add_argument("--out", type=Path, default=Path("runs/eval"))
    ap.add_argument("--save-preds", action="store_true",
                    help="save predicted cut-outs as RGBA PNGs, plus an overview.png contact sheet")
    ap.add_argument("--max-side", type=int, help="trained models: long side to run at (default 1024)")
    ap.add_argument("--tag", default="", help="added to the run folder's name, e.g. 'ms512'")
    ap.add_argument("--min-side", type=int, default=None,
                    help="trained models: pad smaller inputs up to this per side (default 512, as the app; 0 = off)")
    ap.add_argument("--pad-multiple", type=int, default=0,
                    help="checkpoints: pad the network input up to a multiple of this (e.g. 256)")
    ap.add_argument("--pad-canvas", type=int, default=0,
                    help="checkpoints: pad the network input onto one fixed square canvas (e.g. 1024)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the tables use ↓ ↑: Windows consoles default to cp1252

    method = get_method(args.method, max_side=args.max_side, pad_multiple=args.pad_multiple,
                        pad_canvas=args.pad_canvas, min_side=args.min_side)
    items = load_manifest(args.eval_set)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    label = method_label(args.method) + (f"_{args.tag}" if args.tag else "")
    run_dir = args.out / f"{label}__{args.eval_set.name}__{stamp}"
    (run_dir / "preds").mkdir(parents=True, exist_ok=True) if args.save_preds else run_dir.mkdir(parents=True)

    rows, skipped = [], []
    for item in items:
        if not item.alpha.is_file():
            skipped.append(item.id)
            continue
        rgb = io.load_rgb(item.image)
        gt_alpha = io.load_alpha(item.alpha)
        gt_fg = io.load_rgb(item.fg) if item.fg and item.fg.is_file() else None

        t0 = time.perf_counter()
        pred_alpha, pred_fg = method(rgb)
        ms = (time.perf_counter() - t0) * 1000

        scores = evaluate(pred_alpha, gt_alpha, pred_fg, gt_fg)
        rows.append({"id": item.id, "category": item.category, "ms": ms, **scores})
        if args.save_preds:
            io.save_rgba(run_dir / "preds" / f"{item.id}.png", pred_fg, pred_alpha)

    if skipped:
        print(f"Skipped {len(skipped)} items without a ground-truth alpha: {', '.join(skipped[:10])}…")
    if not rows:
        raise SystemExit("Nothing to evaluate.")

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    summary = {cat: summarise(rs) for cat, rs in by_cat.items()}
    summary["all"] = summarise(rows)

    md = table(summary)
    header = f"# {label} on {args.eval_set.name}\n\n{len(rows)} items · {stamp}\n\n"
    worst = sorted(rows, key=lambda r: r["mae"], reverse=True)[:10]
    worst_md = "\n".join(f"- `{r['id']}` MAE {r['mae']:.1f}, IoU {r['iou']:.3f}" for r in worst)
    (run_dir / "report.md").write_text(header + md + "\n\n## Worst 10 by MAE\n\n" + worst_md + "\n", encoding="utf-8")
    (run_dir / "report.json").write_text(
        json.dumps({"method": args.method, "set": str(args.eval_set), "summary": summary, "items": rows}, indent=1),
        encoding="utf-8",
    )
    print(md)
    if args.save_preds:
        sheet = contact_sheet(rows, {it.id: it for it in items}, run_dir)
        print(f"\nOverview: {sheet}")
    print(f"\nReport: {run_dir}")


if __name__ == "__main__":
    main()
