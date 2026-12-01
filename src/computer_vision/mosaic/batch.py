"""Render the photomosaics of the report (Tasks 1 and 2) from a spec file.

The report needs, per tile collection, two successful and two less
successful mosaics, rectangular and hexagonal. Instead of saving them by hand
from the app, ``data/mosaics.csv`` lists every mosaic with the photo, the
collection, the shape, the verdict and a one-sentence reason, and
``scripts/make_mosaics.py`` renders them all with the engine defaults (90
columns, mean CIELAB, no tile twice within radius 2, no reuse penalty; D26 to
D28). The verdict is Ruby's judgement from visual inspection; the scores in
the metrics row (SSIM and Delta E of the blurred, distant view) only support
it.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from computer_vision.mosaic.engine import build_mosaic
from computer_vision.mosaic.hexgrid import build_hex_mosaic
from computer_vision.mosaic.library import TileLibrary

SHAPES = ("rectangular", "hexagonal")
VERDICTS = ("successful", "less successful")
DEFAULT_COLS = 90  # D27, D28
SPEC_COLUMNS = ("photo", "collection", "shape", "verdict", "reason")


@dataclass(frozen=True)
class MosaicSpec:
    """One mosaic of the report."""

    photo: str  # file name in the photo folder
    collection: str  # folder name in the collections folder
    shape: str  # "rectangular" or "hexagonal"
    verdict: str  # "successful" or "less successful"
    reason: str  # one sentence: why this verdict
    n_cols: int = DEFAULT_COLS

    @property
    def name(self) -> str:
        """Return the output file stem, e.g. ``coast_manual_keep000_w78h90_hex``."""
        stem = Path(self.photo).stem
        suffix = "rect" if self.shape == "rectangular" else "hex"
        return f"{stem}_{self.collection}_{suffix}"


def read_specs(path: str | Path) -> list[MosaicSpec]:
    """Read and check ``data/mosaics.csv``.

    Columns: ``photo, collection, shape, verdict, reason`` and optionally
    ``n_cols`` (empty means 90).

    Raises
    ------
    ValueError
        If a column is missing, a shape or verdict is unknown, a reason is
        empty, ``n_cols`` is not a positive integer, or two rows would write
        the same file.
    """
    specs = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = set(SPEC_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for line, row in enumerate(reader, start=2):
            shape = row["shape"].strip()
            verdict = row["verdict"].strip()
            reason = row["reason"].strip()
            cols_text = (row.get("n_cols") or "").strip()
            if shape not in SHAPES:
                raise ValueError(f"{path}:{line}: shape must be one of {SHAPES}")
            if verdict not in VERDICTS:
                raise ValueError(f"{path}:{line}: verdict must be one of {VERDICTS}")
            if not reason:
                raise ValueError(f"{path}:{line}: reason is empty")
            n_cols = int(cols_text) if cols_text else DEFAULT_COLS
            if n_cols < 1:
                raise ValueError(f"{path}:{line}: n_cols must be positive")
            specs.append(
                MosaicSpec(
                    photo=row["photo"].strip(),
                    collection=row["collection"].strip(),
                    shape=shape,
                    verdict=verdict,
                    reason=reason,
                    n_cols=n_cols,
                )
            )
    names = [spec.name for spec in specs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"{path}: rows write the same file: {duplicates}")
    return specs


def render(
    spec: MosaicSpec, photo: NDArray[np.uint8], library: TileLibrary
) -> tuple[NDArray[np.uint8], dict[str, object]]:
    """Build one mosaic with the engine defaults and return it with its numbers.

    Returns
    -------
    image : NDArray[np.uint8]
        The mosaic, BGR.
    row : dict
        One row for ``metrics.csv``: the spec, tile size, grid, tile use and
        the viewing scores (SSIM of lightness and mean CIEDE2000 after blur).
    """
    tile_w, tile_h = library.tile_size
    if spec.shape == "rectangular":
        rect = build_mosaic(photo, library, n_cols=spec.n_cols)
        image, usage, scores = rect.image, rect.usage, rect.scores
        n_rows, cells, n_partial = rect.grid[0], rect.index_map.size, 0
    else:
        hexa = build_hex_mosaic(photo, library, n_cols=spec.n_cols)
        image, usage, scores = hexa.image, hexa.usage, hexa.scores
        n_rows = len(np.unique(hexa.rows))
        cells, n_partial = len(hexa.chosen), hexa.n_partial
    row: dict[str, object] = {
        "file": f"{spec.name}.jpg",
        "photo": spec.photo,
        "collection": spec.collection,
        "shape": spec.shape,
        "verdict": spec.verdict,
        "tile_w": tile_w,
        "tile_h": tile_h,
        "n_cols": spec.n_cols,
        "n_rows": n_rows,
        "cells": cells,
        "partial_hexagons": n_partial,
        "output_w": image.shape[1],
        "output_h": image.shape[0],
        "library_tiles": len(library),
        "distinct_tiles": usage.distinct,
        "max_uses": usage.max_uses,
        "ssim": round(scores.ssim, 4),
        "delta_e": round(scores.delta_e, 3),
        "reason": spec.reason,
    }
    return image, row
