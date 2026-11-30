import numpy as np
import pytest

from computer_vision.morph.pair import build_pair

POINTS_A = np.array([[10.0, 10.0], [40.0, 12.0], [25.0, 30.0]])
POINTS_B = POINTS_A + 2.0


def test_build_pair_adds_the_border_and_triangulates() -> None:
    image = np.zeros((48, 60, 3), np.uint8)
    pair = build_pair("toy", image, image.copy(), POINTS_A, POINTS_B)
    assert pair.n_marked == 3
    assert len(pair.points_a) == 3 + 8
    assert pair.size == (60, 48)
    assert pair.triangles.shape[1] == 3


def test_build_pair_rejects_bad_input() -> None:
    image = np.zeros((48, 60, 3), np.uint8)
    with pytest.raises(ValueError, match="differ in size"):
        build_pair("toy", image, np.zeros((40, 60, 3), np.uint8), POINTS_A, POINTS_B)
    with pytest.raises(ValueError, match="at least 3"):
        build_pair("toy", image, image, POINTS_A[:2], POINTS_B[:2])
    with pytest.raises(ValueError, match="outside"):
        build_pair("toy", image, image, POINTS_A, POINTS_B + 100)
