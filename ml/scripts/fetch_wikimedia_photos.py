"""Download photos for backgrounds from Wikimedia Commons: CC0 and public-domain files only.

Source: Category:CC-Zero, filtered per file on its licence tag (CC0 or Public domain). Photos of
anything (streets, objects, nature, scans) make realistic "busy" backgrounds behind logos.

    uv run python scripts/fetch_wikimedia_photos.py --out data/sources/wikimedia_cc0_photos --count 400

Resumable: photos already in --out are kept, and --count is the total to reach.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import string
import time
import urllib.parse
from pathlib import Path

import numpy as np
from fetch_wikimedia_logos import get, safe_name
from PIL import Image

API = "https://commons.wikimedia.org/w/api.php"
OK_LICENCES = {"CC0", "Public domain"}


def list_photos(prefix: str, limit: int, width: int) -> list[dict]:
    params = {
        "action": "query", "format": "json", "generator": "categorymembers",
        "gcmtitle": "Category:CC-Zero", "gcmtype": "file", "gcmlimit": str(limit),
        "gcmstartsortkeyprefix": prefix,
        "prop": "imageinfo", "iiprop": "url|mime|size|extmetadata",
        "iiextmetadatafilter": "LicenseShortName", "iiurlwidth": str(width),
    }
    data = json.loads(get(API + "?" + urllib.parse.urlencode(params)))
    out = []
    for page in data.get("query", {}).get("pages", {}).values():
        info = page["imageinfo"][0]
        licence = info.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")
        w, h = info.get("width") or 0, info.get("height") or 0
        if (info["mime"] != "image/jpeg" or licence not in OK_LICENCES or "thumburl" not in info
                or min(w, h) < 800 or not 0.5 <= w / h <= 2):
            continue
        out.append({"title": page["title"], "page": info["descriptionurl"], "thumb": info["thumburl"],
                    "license": licence})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/sources/wikimedia_cc0_photos"))
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--width", type=int, default=1280, help="standard Commons thumbnail width")
    ap.add_argument("--per-prefix", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    prefixes = [a + b for a in string.ascii_uppercase for b in string.ascii_lowercase]
    rng.shuffle(prefixes)

    sources = args.out / "sources.csv"
    rows = []
    if sources.is_file():
        with sources.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if (args.out / r["file"]).is_file()]
    print(f"Starting with {len(rows)} photos")

    def save_sources() -> None:
        with sources.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "title", "page", "license"])
            writer.writeheader()
            writer.writerows(rows)

    for prefix in prefixes:
        if len(rows) >= args.count:
            break
        try:
            candidates = list_photos(prefix, limit=50, width=args.width)
        except Exception as e:  # noqa: BLE001
            print(f"  listing {prefix} failed: {e}")
            continue
        rng.shuffle(candidates)
        taken = 0
        for c in candidates:
            if taken >= args.per_prefix or len(rows) >= args.count:
                break
            name = safe_name(c["title"]) + ".jpg"
            if (args.out / name).exists():
                continue
            try:
                data = get(c["thumb"])
                with Image.open(io.BytesIO(data)) as im:  # must decode as a real image
                    im.verify()
            except Exception as e:  # noqa: BLE001
                print(f"  skip {c['title']}: {e}")
                continue
            finally:
                time.sleep(1.5)
            (args.out / name).write_bytes(data)
            rows.append({"file": name, "title": c["title"], "page": c["page"], "license": c["license"]})
            taken += 1
        if taken:
            save_sources()
        print(f"{prefix:3} +{taken}  total {len(rows)}")

    save_sources()
    print(f"{len(rows)} photos in {args.out}")


if __name__ == "__main__":
    main()
