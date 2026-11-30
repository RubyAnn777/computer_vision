from pathlib import Path

import cv2
import numpy as np
import pytest

from computer_vision.evaluation.pages import domain_of, page_table, png_size


def _png(path: Path, width: int, height: int) -> None:
    cv2.imwrite(str(path), np.zeros((height, width, 3), dtype=np.uint8))


def test_png_size_reads_the_header(tmp_path: Path) -> None:
    _png(tmp_path / "a.png", 37, 21)
    assert png_size(tmp_path / "a.png") == (37, 21)


def test_png_size_rejects_other_files(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"not a png at all, just some bytes")
    with pytest.raises(ValueError, match="not a PNG"):
        png_size(tmp_path / "a.png")


def test_domain_names_unseen_pages_by_retailer() -> None:
    assert domain_of("test", "mueller") == "test"
    assert domain_of("unseen", "penny") == "penny"


def test_page_table_parses_ids_and_orders_splits(tmp_path: Path) -> None:
    ids = {
        "penny_hz-kw46_p002": "unseen",
        "mueller_prospekt-2024-kw49_p001": "val",
        "mueller_prospekt-2023-kw48_p003": "train",
    }
    for page_id in ids:
        _png(tmp_path / f"{page_id}.png", 10, 20)
    split = tmp_path / "split.csv"
    split.write_text("page_id,split\n" + "".join(f"{p},{s}\n" for p, s in ids.items()))
    pages = page_table(split, tmp_path)
    assert pages["split"].tolist() == ["train", "val", "unseen"]
    assert pages["domain"].tolist() == ["train", "val", "penny"]
    assert pages["flyer"].tolist()[0] == "mueller_prospekt-2023-kw48"
    assert pages["width"].tolist() == [10, 10, 10]


def test_page_table_rejects_unknown_split(tmp_path: Path) -> None:
    split = tmp_path / "split.csv"
    split.write_text("page_id,split\npenny_hz-kw46_p002,holdout\n")
    with pytest.raises(ValueError, match="unknown split"):
        page_table(split, tmp_path)
