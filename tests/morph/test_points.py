from pathlib import Path

import numpy as np
import pytest

from computer_vision.morph.points import (
    border_points,
    crop_to_aspect,
    prepare_pair,
    read_points,
    with_border,
    write_points,
)


def test_crop_keeps_the_requested_aspect_and_anchor() -> None:
    image = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3) % 255
    left = crop_to_aspect(image, 1.0, anchor=(0.0, 0.5))
    right = crop_to_aspect(image, 1.0, anchor=(1.0, 0.5))
    assert left.shape == right.shape == (100, 100, 3)
    assert np.array_equal(left, image[:, :100])
    assert np.array_equal(right, image[:, 100:])
    tall = crop_to_aspect(image, 4.0, anchor=(0.5, 0.0))
    assert tall.shape == (50, 200, 3)
    assert np.array_equal(tall, image[:50])


def test_prepare_pair_gives_one_canvas() -> None:
    a = np.zeros((547, 365, 3), np.uint8)
    b = np.zeros((471, 424, 3), np.uint8)
    out_a, out_b = prepare_pair(a, b, width=300, aspect=0.75)
    assert out_a.shape == out_b.shape == (400, 300, 3)


def test_points_round_trip(tmp_path: Path) -> None:
    a = np.array([[1.25, 2.5], [10.0, 20.0], [5.0, 30.0]])
    b = a + 3
    path = tmp_path / "points.csv"
    write_points(path, a, b)
    got_a, got_b = read_points(path)
    assert np.allclose(got_a, a)
    assert np.allclose(got_b, b)


def test_read_points_needs_three_unique_rows(tmp_path: Path) -> None:
    path = tmp_path / "points.csv"
    path.write_text("point,xa,ya,xb,yb\n0,1,1,1,1\n0,2,2,2,2\n1,3,3,3,3\n")
    with pytest.raises(ValueError, match="repeated"):
        read_points(path)
    path.write_text("point,xa,ya,xb,yb\n0,1,1,1,1\n1,2,2,2,2\n")
    with pytest.raises(ValueError, match="at least 3"):
        read_points(path)


def test_border_points_sit_on_the_outer_pixel_centres() -> None:
    border = border_points(40, 30)
    assert border.shape == (8, 2)
    assert border[:, 0].min() == 0
    assert border[:, 0].max() == 39
    assert border[:, 1].min() == 0
    assert border[:, 1].max() == 29


def test_with_border_appends_the_same_points_to_both() -> None:
    a = np.array([[5.0, 5.0], [10.0, 12.0], [20.0, 8.0]])
    full_a, full_b = with_border(a, a + 1, 40, 30)
    assert full_a.shape == full_b.shape == (11, 2)
    assert np.array_equal(full_a[3:], full_b[3:])


def test_points_outside_the_canvas_are_rejected() -> None:
    a = np.array([[5.0, 5.0], [10.0, 12.0], [45.0, 8.0]])
    with pytest.raises(ValueError, match="outside"):
        with_border(a, a, 40, 30)
