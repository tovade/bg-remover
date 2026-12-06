"""Evaluation set format.

An eval set is a folder with a ``manifest.csv``:

    id,image,alpha,fg,category,source,notes

``image``, ``alpha`` and ``fg`` are paths relative to the folder. ``fg`` (true logo colours) is
optional: real hand-labelled items usually don't have it. Categories used so far:
flat, gradient, textured, low_contrast, bg_inside.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

FIELDS = ["id", "image", "alpha", "fg", "category", "source", "notes"]


@dataclass
class EvalItem:
    id: str
    image: Path
    alpha: Path
    fg: Path | None
    category: str
    source: str = ""
    notes: str = ""


def load_manifest(root: str | Path) -> list[EvalItem]:
    root = Path(root)
    path = root / "manifest.csv"
    if not path.is_file():
        raise SystemExit(f"No manifest.csv in {root}")
    items = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            items.append(
                EvalItem(
                    id=row["id"],
                    image=root / row["image"],
                    alpha=root / row["alpha"],
                    fg=root / row["fg"] if row.get("fg") else None,
                    category=row.get("category") or "uncategorised",
                    source=row.get("source", ""),
                    notes=row.get("notes", ""),
                )
            )
    return items


def write_manifest(root: str | Path, rows: list[dict[str, str]]) -> None:
    with (Path(root) / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in FIELDS})
