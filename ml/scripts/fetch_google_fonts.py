"""Download fonts from Google Fonts for rendering procedural wordmarks.

Every Google Fonts family is under an open licence (mostly SIL OFL, some Apache 2.0 / Ubuntu
Font Licence), all of which allow using the fonts to render images. Latin-script families only.

    uv run python scripts/fetch_google_fonts.py --out data/sources/fonts --families 270
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

# An old user agent makes the CSS API answer with plain TTF files (newer browsers get WOFF2).
UA = "Mozilla/4.0 (compatible; font-fetch)"
METADATA = "https://fonts.google.com/metadata/fonts"
CSS = "https://fonts.googleapis.com/css2?family={family}:wght@{weight}"
# Logos lean towards sans and display faces.
QUOTAS = {"Sans Serif": 0.35, "Display": 0.25, "Serif": 0.18, "Handwriting": 0.18, "Monospace": 0.04}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/sources/fonts"))
    ap.add_argument("--families", type=int, default=270)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    text = get(METADATA).decode("utf-8")
    families = json.loads(text[text.index("{"):])["familyMetadataList"]
    latin = [f for f in families if "latin" in f.get("subsets", []) and not f.get("isNoto")
             and f.get("primaryScript", "") in ("", "Latn")]
    rng = np.random.default_rng(args.seed)

    picks = []
    for category, share in QUOTAS.items():
        pool = [f for f in latin if f.get("category") == category]
        n = min(len(pool), round(args.families * share))
        picks += [pool[i] for i in rng.choice(len(pool), n, replace=False)]

    rows = []
    for fam in picks:
        name = fam["family"]
        available = fam.get("fonts", {})
        for weight in ("400", "700"):
            if weight not in available:
                continue
            path = args.out / f"{re.sub(r'[^A-Za-z0-9]+', '', name)}-{weight}.ttf"
            if not path.exists():
                try:
                    css = get(CSS.format(family=urllib.parse.quote(name), weight=weight)).decode()
                    url = re.search(r"url\((https://[^)]+\.ttf)\)", css).group(1)
                    path.write_bytes(get(url))
                except Exception as e:  # noqa: BLE001
                    print(f"  skip {name} {weight}: {e}")
                    continue
                finally:
                    time.sleep(0.2)
            rows.append({"file": path.name, "family": name, "weight": weight, "category": fam.get("category"),
                         "license": "Google Fonts open licence (OFL / Apache 2.0 / UFL)"})
        print(f"{len(rows):4} files  {name}")

    with (args.out / "sources.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "family", "weight", "category", "license"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} font files from {len(picks)} families in {args.out}")


if __name__ == "__main__":
    main()
