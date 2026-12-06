"""Download a sample of L3D (Large Labelled Logo Dataset) without fetching the whole 11.5 GB archive.

L3D: ~770k trademark images (256×256 RGB, mostly on white) from the EUIPO register.
Dataset licence CC BY 4.0. Cite: Gutiérrez-Fandiño et al., "The Large Labelled Logo Dataset (L3D)",
arXiv:2112.05404, https://doi.org/10.5281/zenodo.5771006. The marks themselves belong to their owners.

The archive is an uncompressed tar, so it can be read as a stream: this keeps every Nth image
from the start of the archive and stops downloading once it has enough.

    uv run python scripts/fetch_l3d_sample.py --out data/sources/l3d_sample --count 60
"""

from __future__ import annotations

import argparse
import csv
import io
import tarfile
import urllib.request
from pathlib import Path

from PIL import Image

URL = "https://zenodo.org/api/records/5771006/files/L3D%20dataset.tar/content"
USER_AGENT = "logo-eval-builder/0.1 (private research script; python-urllib)"
IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/sources/l3d_sample"))
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--every", type=int, default=50, help="keep every Nth image (spread over the archive)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(URL, headers={"User-Agent": USER_AGENT})
    rows, seen = [], 0
    with urllib.request.urlopen(req, timeout=120) as resp, tarfile.open(fileobj=resp, mode="r|") as tar:
        for member in tar:  # streaming: members arrive in archive order
            if not member.isfile() or not member.name.lower().endswith(IMAGE_EXTS):
                continue
            seen += 1
            if seen % args.every:
                continue
            data = tar.extractfile(member).read()  # read bytes only: nothing is written from tar paths
            try:
                im = Image.open(io.BytesIO(data))
                im.load()
            except Exception as e:  # noqa: BLE001
                print(f"  skip {member.name}: {e}")
                continue
            name = f"l3d_{len(rows):04d}.png"
            im.convert("RGB").save(args.out / name)
            rows.append({"file": name, "archive_path": member.name,
                         "license": "L3D dataset CC BY 4.0 (doi:10.5281/zenodo.5771006); marks belong to their owners"})
            if len(rows) >= args.count:
                break
            if len(rows) % 10 == 0:
                print(f"  {len(rows)} saved ({seen} images read)")

    with (args.out / "sources.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "archive_path", "license"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} images to {args.out} after reading {seen} from the archive")


if __name__ == "__main__":
    main()
