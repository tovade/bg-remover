"""Download public-domain logos (transparent PNG) from Wikimedia Commons.

Source: Category:PD_textlogo, logos that are public domain because they consist only of simple
text and shapes. Only SVG files are used: Commons renders them to PNG with real transparency.
Trademark rights still apply: keep these for private evaluation/training, don't redistribute.

    uv run python scripts/fetch_wikimedia_logos.py --out data/sources/wikimedia_pd_textlogo --count 1000

Resumable: logos already in --out are kept, and --count is the total to reach.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import string
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "logo-eval-builder/0.1 (private research script; python-urllib)"


def get(url: str, retries: int = 5) -> bytes:
    """GET with backoff on HTTP 429/503 (Wikimedia rate limits)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == retries - 1:
                raise
            retry_after = e.headers.get("Retry-After")
            wait = float(retry_after) if retry_after and retry_after.isdigit() else 10 * 2**attempt
            print(f"  rate limited, waiting {wait:.0f}s")
            time.sleep(min(wait, 120))
    raise RuntimeError("unreachable")


def list_svgs(prefix: str, limit: int, width: int) -> list[dict]:
    params = {
        "action": "query", "format": "json", "generator": "categorymembers",
        "gcmtitle": "Category:PD_textlogo", "gcmtype": "file", "gcmlimit": str(limit),
        "gcmstartsortkeyprefix": prefix,
        "prop": "imageinfo", "iiprop": "url|mime|size", "iiurlwidth": str(width),
    }
    data = json.loads(get(API + "?" + urllib.parse.urlencode(params)))
    out = []
    for page in data.get("query", {}).get("pages", {}).values():
        info = page["imageinfo"][0]
        if info["mime"] != "image/svg+xml" or "thumburl" not in info:
            continue
        w, h = info.get("width") or 0, info.get("height") or 0
        if not w or not h or not 0.2 <= w / h <= 5:  # skip extreme banners/strips
            continue
        out.append({"title": page["title"], "page": info["descriptionurl"], "thumb": info["thumburl"]})
    return out


def usable(png: bytes) -> Image.Image | None:
    """Keep only images with real transparency: some background and some logo."""
    im = Image.open(io.BytesIO(png))
    if im.mode not in ("RGBA", "LA", "P"):
        return None
    im = im.convert("RGBA")
    a = np.asarray(im)[..., 3]
    transparent, opaque = (a < 8).mean(), (a > 247).mean()
    return im if transparent > 0.1 and opaque > 0.03 else None


def safe_name(title: str) -> str:
    stem = title.removeprefix("File:").rsplit(".", 1)[0]
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("_")[:80] or "logo"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/sources/wikimedia_pd_textlogo"))
    ap.add_argument("--count", type=int, default=100)
    # Use a standard Commons thumbnail size (500, 960, 1280...): other sizes are rendered on
    # demand and get rate-limited quickly.
    ap.add_argument("--width", type=int, default=960, help="rendered PNG width")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-prefix", type=int, default=2, help="logos taken per name prefix (variety)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # Spread picks over the alphabet: the category is sorted by name, so one listing would
    # return near-duplicates ("X logo", "X logo (white)", ...). Two-letter prefixes give ~700 spots.
    rng = np.random.default_rng(args.seed)
    prefixes = [a + b for a in string.ascii_uppercase for b in string.ascii_lowercase] + list(string.digits)
    rng.shuffle(prefixes)

    def family_of(name: str) -> str:
        return name.lower().split("_logo")[0][:12]  # avoid variants of the same logo

    # Resume: keep what's already downloaded, add up to --count in total.
    sources = args.out / "sources.csv"
    rows = []
    if sources.is_file():
        with sources.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if (args.out / r["file"]).is_file()]
    seen_stems = {family_of(r["file"].removesuffix(".png")) for r in rows}
    print(f"Starting with {len(rows)} logos")

    def save_sources() -> None:
        with sources.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["file", "title", "page", "license"])
            writer.writeheader()
            writer.writerows(rows)

    for prefix in prefixes:
        if len(rows) >= args.count:
            break
        try:
            candidates = list_svgs(prefix, limit=40, width=args.width)
        except Exception as e:  # noqa: BLE001
            print(f"  listing {prefix} failed: {e}")
            continue
        rng.shuffle(candidates)
        taken = 0
        for c in candidates:
            if taken >= args.per_prefix or len(rows) >= args.count:
                break
            name = safe_name(c["title"])
            family = family_of(name)
            if family in seen_stems or (args.out / f"{name}.png").exists():
                continue
            try:
                im = usable(get(c["thumb"]))
            except Exception as e:  # noqa: BLE001 - one bad file shouldn't stop the run
                print(f"  skip {c['title']}: {e}")
                continue
            finally:
                time.sleep(1.5)  # be polite to the image servers
            if im is None:
                continue
            im.save(args.out / f"{name}.png")
            seen_stems.add(family)
            rows.append({"file": f"{name}.png", "title": c["title"], "page": c["page"],
                         "license": "Public domain (PD-textlogo); trademark rights may apply"})
            taken += 1
        if taken:
            save_sources()  # after every prefix, so an interrupted run loses nothing
        print(f"{prefix:3} +{taken}  total {len(rows)}")

    save_sources()
    print(f"{len(rows)} logos in {args.out}")


if __name__ == "__main__":
    main()
