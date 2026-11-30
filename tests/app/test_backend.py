from pathlib import Path

import cv2
import numpy as np
import pytest

from computer_vision.app.backend import (
    PairInput,
    check_triangles,
    decode_image,
    gif_bytes,
    jpeg_bytes,
    make_morph,
    make_mosaic,
    mp4_bytes,
    preview,
    sample_pairs,
    sample_photos,
    uploaded_pair,
    with_added_points,
)
from computer_vision.app.point_picker import make_picker
from computer_vision.mosaic.library import TileLibrary

TILE_W, TILE_H = 26, 30  # the 78 x 90 shape at a third of the size


def grey_library(n: int = 30) -> TileLibrary:
    images = np.stack(
        [np.full((TILE_H, TILE_W, 3), v, np.uint8) for v in np.linspace(0, 255, n)]
    )
    return TileLibrary("grey", tuple(f"t{i:02d}" for i in range(n)), images)


def toy_pair() -> PairInput:
    """A dark square that moves and brightens, with three points on it."""
    a = np.full((60, 45, 3), 40, np.uint8)
    b = np.full((60, 45, 3), 200, np.uint8)
    points_a = np.array([[10.0, 10.0], [30.0, 12.0], [20.0, 40.0]])
    return PairInput("toy", a, b, points_a, points_a + 3.0)


def test_decode_image_round_trip_and_bad_bytes() -> None:
    image = np.zeros((5, 7, 3), np.uint8)
    image[:, :, 2] = 255
    ok, buf = cv2.imencode(".png", image)
    assert ok
    assert np.array_equal(decode_image(buf.tobytes()), image)
    with pytest.raises(ValueError, match="JPEG"):
        decode_image(b"not an image")


def test_sample_photos_lists_images_only(tmp_path: Path) -> None:
    for name in ("b.jpeg", "a.PNG", "notes.txt", "c.heic"):
        (tmp_path / name).write_bytes(b"")
    assert list(sample_photos(tmp_path)) == ["a.PNG", "b.jpeg"]
    assert sample_photos(tmp_path / "missing") == {}


def test_sample_pairs_needs_both_images_and_points(tmp_path: Path) -> None:
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("pair,photo_a\ncomplete,x\nno_points,y\n", encoding="utf-8")
    for name in ("complete", "no_points"):
        (tmp_path / "img" / name).mkdir(parents=True)
        (tmp_path / "img" / name / "a.png").write_bytes(b"")
        (tmp_path / "img" / name / "b.png").write_bytes(b"")
    (tmp_path / "pts" / "complete").mkdir(parents=True)
    (tmp_path / "pts" / "complete" / "points.csv").write_text("", encoding="utf-8")
    assert sample_pairs(pairs, tmp_path / "img", tmp_path / "pts") == ["complete"]


def test_uploaded_pair_uses_the_sample_canvas() -> None:
    wide = np.zeros((300, 800, 3), np.uint8)
    tall = np.zeros((900, 400, 3), np.uint8)
    pair = uploaded_pair(wide, tall)
    assert pair.image_a.shape == pair.image_b.shape == (600, 450, 3)
    assert pair.points_a.shape == (0, 2)


def test_with_added_points_appends_in_order() -> None:
    pair = toy_pair()
    more = with_added_points(pair, [[1.0, 2.0, 3.0, 4.0]])
    assert more.points_a[-1].tolist() == [1.0, 2.0]
    assert more.points_b[-1].tolist() == [3.0, 4.0]
    assert len(more.points_a) == 4
    assert with_added_points(pair, []) is pair
    with pytest.raises(ValueError, match="xa, ya, xb, yb"):
        with_added_points(pair, [[1.0, 2.0]])


def test_check_triangles_finds_a_fold_over() -> None:
    good = check_triangles(toy_pair())
    assert not good.folds.any()
    assert good.picture.shape == (60, 2 * 45 + 8, 3)
    pair = toy_pair()
    swapped = pair.points_a[[1, 0, 2]] + [[0, 4], [0, 0], [0, 0]]  # 0 and 1 swap
    crossed = check_triangles(
        PairInput("x", pair.image_a, pair.image_b, pair.points_a, swapped)
    )
    assert crossed.folds.any()


@pytest.mark.parametrize("shape", ["rectangular", "hexagonal"])
def test_make_mosaic_on_a_flat_photo(shape: str) -> None:
    photo = np.full((90, 120, 3), 128, np.uint8)
    out = make_mosaic(photo, grey_library(), shape, n_cols=6, repeat_radius=1)  # ty: ignore[invalid-argument-type]
    assert out.image.shape[1] == 6 * TILE_W
    assert out.cells > 0
    assert out.distinct > 1  # the radius rule forbids one tile everywhere


def test_make_mosaic_rejects_unknown_shape() -> None:
    with pytest.raises(ValueError, match="shape"):
        make_mosaic(np.zeros((30, 30, 3), np.uint8), grey_library(), "round")  # ty: ignore[invalid-argument-type]


def test_make_morph_raw_and_mosaic() -> None:
    calls: list[int] = []
    raw = make_morph(toy_pair(), "raw", n_frames=5, on_frame=calls.append)
    assert len(raw.frames) == 5
    assert raw.mean_change_rate is None
    assert calls == list(range(5))
    for output in ("rectangular", "hexagonal"):
        out = make_morph(
            toy_pair(),
            output,
            grey_library(),
            n_cols=4,
            stickiness=2.0,
            n_frames=4,
        )
        assert len(out.frames) == 4
        assert out.mean_change_rate is not None
        assert 0 <= out.mean_change_rate <= 1
    with pytest.raises(ValueError, match="library"):
        make_morph(toy_pair(), "rectangular", None, n_frames=3)


def test_encoders_write_real_files() -> None:
    frames = [np.full((60, 44, 3), v, np.uint8) for v in (0, 120, 240)]
    assert jpeg_bytes(frames[1])[:2] == b"\xff\xd8"
    assert gif_bytes(frames, width=44)[:6] in (b"GIF89a", b"GIF87a")
    assert b"ftyp" in mp4_bytes(frames, width=44)[:16]


def test_preview_only_shrinks() -> None:
    big = np.zeros((100, 2000, 3), np.uint8)
    assert preview(big, 500).shape == (25, 500, 3)
    small = np.zeros((10, 20, 3), np.uint8)
    assert preview(small, 500) is small


def test_picker_shows_existing_points() -> None:
    pair = toy_pair()
    picker = make_picker(pair.image_a, pair.image_b, pair.points_a, pair.points_b)
    assert picker.fixed[0] == [10.0, 10.0, 13.0, 13.0]
    assert picker.added == []
    assert picker.image_a.startswith("data:image/png;base64,")
    empty = np.zeros((0, 2))
    assert make_picker(pair.image_a, pair.image_b, empty, empty).fixed == []
    with pytest.raises(ValueError, match="differ"):
        make_picker(pair.image_a, pair.image_b[:10], empty, empty)
