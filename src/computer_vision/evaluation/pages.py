"""Page-level facts: split, retailer, flyer and image size.

The page id ``<retailer>_<catalog>_p<NNN>`` already encodes the retailer and the
flyer (see :mod:`computer_vision.data.ids`), so they are parsed, never typed by
hand. The image size is read from the PNG header, which is much faster than
decoding 115 full pages.
"""

import struct
from pathlib import Path

import pandas as pd

from computer_vision.data.ids import parse_page_id

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SPLIT_ORDER = ("train", "val", "test", "unseen")
DOMAIN_ORDER = ("train", "val", "test", "aldi-sued", "kaufland", "penny")
DOMAIN_LABELS = {
    "train": "Train (Müller 2023/24)",
    "val": "Val (Müller 2024)",
    "test": "Test (Müller 2026)",
    "aldi-sued": "Aldi Süd",
    "kaufland": "Kaufland",
    "penny": "Penny",
}


def png_size(path: Path) -> tuple[int, int]:
    """Return ``(width, height)`` of a PNG image from its header.

    Raises
    ------
    ValueError
        If the file does not start with the PNG signature and an IHDR chunk.
    """
    with path.open("rb") as handle:
        head = handle.read(24)
    if head[:8] != PNG_SIGNATURE or head[12:16] != b"IHDR":
        raise ValueError(f"{path} is not a PNG file")
    width, height = struct.unpack(">II", head[16:24])
    return width, height


def domain_of(split: str, retailer: str) -> str:
    """Return the evaluation domain of a page.

    Müller pages keep their split name (train, val, test); unseen pages are
    named by retailer, because the analysis compares retailers separately.
    """
    return retailer if split == "unseen" else split


def page_table(split_csv: Path, images_dir: Path) -> pd.DataFrame:
    """Return one row per page in the split file.

    Parameters
    ----------
    split_csv : Path
        ``data/splits/split.csv`` with columns ``page_id`` and ``split``.
    images_dir : Path
        Folder holding ``<page_id>.png``.

    Returns
    -------
    pd.DataFrame
        Columns ``page_id, split, retailer, flyer, domain, width, height``,
        sorted by split order and page id. ``flyer`` is ``<retailer>_<catalog>``.
    """
    pages = pd.read_csv(split_csv, dtype=str)
    unknown = set(pages["split"]) - set(SPLIT_ORDER)
    if unknown:
        raise ValueError(f"unknown split names in {split_csv}: {sorted(unknown)}")
    keys = [parse_page_id(p) for p in pages["page_id"]]
    pages["retailer"] = [k.retailer for k in keys]
    pages["flyer"] = [f"{k.retailer}_{k.catalog}" for k in keys]
    pages["domain"] = [
        domain_of(s, r) for s, r in zip(pages["split"], pages["retailer"], strict=True)
    ]
    sizes = [png_size(images_dir / f"{p}.png") for p in pages["page_id"]]
    pages["width"] = [w for w, _ in sizes]
    pages["height"] = [h for _, h in sizes]
    pages["split"] = pd.Categorical(pages["split"], SPLIT_ORDER, ordered=True)
    return pages.sort_values(["split", "page_id"], ignore_index=True)
