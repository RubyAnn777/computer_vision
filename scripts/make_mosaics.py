r"""Render the report's photomosaics (Tasks 1 and 2) listed in ``data/mosaics.csv``.

Every row names a photo (``data/raw/photos/``), a tile collection
(``data/processed/tiles/collections/``), a shape, Ruby's verdict and the reason
for it. Each mosaic is built with the engine defaults (90 columns, mean
CIELAB, radius 2, no reuse penalty; D26 to D28).

Output, in ``outputs/mosaics/``:

- ``<photo>_<collection>_rect.jpg`` / ``..._hex.jpg``: the mosaics at full
  resolution (for Google Drive; ``outputs/`` is not in git);
- ``metrics.csv``: one row per mosaic with tile size, grid, tile use, SSIM and
  Delta E (the numbers the report quotes); with ``--only`` it is
  ``metrics_<text>.csv``, so a partial run keeps the full table.

Usage::

    uv run python scripts/make_mosaics.py
    uv run python scripts/make_mosaics.py --only coast   # photo names with "coast"
"""

import argparse
import csv
import time
from pathlib import Path

import cv2

from computer_vision.app.backend import read_photo
from computer_vision.mosaic.batch import read_specs, render
from computer_vision.mosaic.library import TileLibrary, load_library

SPECS = Path("data/mosaics.csv")
PHOTOS = Path("data/raw/photos")
COLLECTIONS = Path("data/processed/tiles/collections")
OUT = Path("outputs/mosaics")
JPEG_QUALITY = 92


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--specs", type=Path, default=SPECS)
    parser.add_argument("--only", help="render only rows whose photo contains this")
    parser.add_argument("--out", type=Path, default=OUT)
    return parser.parse_args()


def main() -> None:
    """Render every listed mosaic and write the metrics table."""
    args = parse_args()
    specs = read_specs(args.specs)
    if args.only:
        specs = [s for s in specs if args.only in s.photo]
    for spec in specs:  # fail before the slow part if a file is missing
        if not (PHOTOS / spec.photo).is_file():
            raise FileNotFoundError(PHOTOS / spec.photo)
        if not (COLLECTIONS / spec.collection / "tiles.csv").is_file():
            raise FileNotFoundError(COLLECTIONS / spec.collection / "tiles.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    libraries: dict[str, TileLibrary] = {}
    rows = []
    for spec in specs:
        if spec.collection not in libraries:
            libraries[spec.collection] = load_library(COLLECTIONS / spec.collection)
        start = time.perf_counter()
        image, row = render(
            spec, read_photo(PHOTOS / spec.photo), libraries[spec.collection]
        )
        cv2.imwrite(
            str(args.out / str(row["file"])),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        rows.append(row)
        print(
            f"{row['file']}: {row['n_cols']} x {row['n_rows']} cells, "
            f"SSIM {row['ssim']:.3f}, Delta E {row['delta_e']:.2f} "
            f"({time.perf_counter() - start:.0f} s)"
        )
    if not rows:
        print("nothing to render")
        return
    # A partial run must not overwrite the full table
    table = args.out / ("metrics.csv" if not args.only else f"metrics_{args.only}.csv")
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} mosaics and {table}")


if __name__ == "__main__":
    main()
