"""Crop and resize the photos of every morph pair to one common canvas (D29).

Reads ``data/morph/pairs.csv``: one row per pair with the two photo files (in
``data/raw/photos/``), the canvas aspect ratio (width / height) and width,
and where each photo is cut (anchors 0 to 1, see `crop_to_aspect`). Writes
``data/interim/morph/<pair>/a.png`` and ``b.png``: the two images the point
tool and the morph use. Points marked on these images are only valid for
exactly this preparation, so the settings live in the committed CSV.

Usage::

    uv run python scripts/prepare_morph_pairs.py
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from computer_vision.morph.points import prepare_pair

PAIRS = Path("data/morph/pairs.csv")
PHOTOS = Path("data/raw/photos")
OUT = Path("data/interim/morph")


def main() -> None:
    """Prepare every pair listed in ``PAIRS``."""
    with PAIRS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        images = []
        for key in ("photo_a", "photo_b"):
            path = PHOTOS / row[key]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:  # missing, or a format OpenCV cannot read (AVIF)
                raise FileNotFoundError(
                    f"cannot read {path}: missing, or a format OpenCV does not "
                    "read on this system (convert AVIF or HEIC to PNG or JPEG)"
                )
            images.append(np.asarray(image, dtype=np.uint8))
        a, b = prepare_pair(
            images[0],
            images[1],
            width=int(row["width"]),
            aspect=float(row["aspect"]),
            anchor_a=(float(row["anchor_ax"]), float(row["anchor_ay"])),
            anchor_b=(float(row["anchor_bx"]), float(row["anchor_by"])),
        )
        folder = OUT / row["pair"]
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "a.png"), a)
        cv2.imwrite(str(folder / "b.png"), b)
        print(f"{row['pair']}: {a.shape[1]} x {a.shape[0]} -> {folder}")


if __name__ == "__main__":
    main()
