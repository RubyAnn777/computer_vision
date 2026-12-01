from pathlib import Path

import numpy as np
import pytest

from computer_vision.mosaic.batch import MosaicSpec, read_specs, render
from computer_vision.mosaic.library import TileLibrary

HEADER = "photo,collection,shape,verdict,reason,n_cols\n"


def write(tmp_path: Path, body: str, header: str = HEADER) -> Path:
    path = tmp_path / "mosaics.csv"
    path.write_text(header + body, encoding="utf-8")
    return path


def grey_library(tile_w: int = 6, tile_h: int = 7) -> TileLibrary:
    images = np.stack(
        [np.full((tile_h, tile_w, 3), v, np.uint8) for v in range(0, 256, 8)]
    )
    return TileLibrary("greys", tuple(f"t{i:02d}" for i in range(len(images))), images)


def test_read_specs_parses_rows_and_defaults_to_90_columns(tmp_path: Path) -> None:
    path = write(
        tmp_path,
        "coast.jpeg,manual,rectangular,less successful,flat sky,\n"
        "coast.jpeg,manual,hexagonal,successful,fine,40\n",
    )
    specs = read_specs(path)
    assert [s.n_cols for s in specs] == [90, 40]
    assert specs[0].name == "coast_manual_rect"
    assert specs[1].name == "coast_manual_hex"


def test_the_shipped_spec_file_is_valid() -> None:
    specs = read_specs(Path(__file__).parents[2] / "data" / "mosaics.csv")
    assert len(specs) == 16
    for shape in ("rectangular", "hexagonal"):
        for collection in {s.collection for s in specs}:
            group = [
                s for s in specs if s.shape == shape and s.collection == collection
            ]
            assert sorted(s.verdict for s in group) == [
                "less successful",
                "less successful",
                "successful",
                "successful",
            ]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("a.jpg,c,round,successful,r,\n", "shape"),
        ("a.jpg,c,rectangular,ok,r,\n", "verdict"),
        ("a.jpg,c,rectangular,successful, ,\n", "reason"),
        ("a.jpg,c,rectangular,successful,r,0\n", "n_cols"),
        ("a.jpg,c,hexagonal,successful,r,\na.jpg,c,hexagonal,successful,r,\n", "same"),
    ],
)
def test_read_specs_rejects_bad_rows(tmp_path: Path, body: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_specs(write(tmp_path, body))


def test_read_specs_rejects_missing_columns(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing"):
        read_specs(write(tmp_path, "a.jpg,c,rectangular\n", "photo,collection,shape\n"))


@pytest.mark.parametrize("shape", ["rectangular", "hexagonal"])
def test_render_reports_grid_and_scores(shape: str) -> None:
    photo = np.zeros((60, 80, 3), np.uint8)
    photo[:, 40:] = 200
    spec = MosaicSpec("p.jpg", "greys", shape, "successful", "test", n_cols=8)
    image, row = render(spec, photo, grey_library())
    n_rows, ssim = row["n_rows"], row["ssim"]
    assert isinstance(n_rows, int)
    assert n_rows > 0
    assert isinstance(ssim, float)
    assert 0.0 <= ssim <= 1.0
    assert (row["tile_w"], row["tile_h"], row["n_cols"]) == (6, 7, 8)
    assert (row["output_h"], row["output_w"]) == image.shape[:2]
    assert row["file"] == spec.name + ".jpg"
    if shape == "rectangular":
        assert image.shape == (n_rows * 7, 8 * 6, 3)
        assert row["partial_hexagons"] == 0
