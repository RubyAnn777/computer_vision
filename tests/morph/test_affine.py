import cv2
import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from computer_vision.morph.affine import (
    affine_from_triangles,
    apply_affine,
    triangle_frame,
)

SRC = np.array([[10.0, 20.0], [80.0, 25.0], [30.0, 90.0]])
DST = np.array([[5.0, 5.0], [60.0, 40.0], [20.0, 70.0]])
triangles = arrays(np.float64, (3, 2), elements=st.floats(-500, 500))


def area(tri: np.ndarray) -> float:
    (ax, ay), (bx, by), (cx, cy) = tri
    return abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2


def test_frame_maps_the_reference_triangle_as_in_the_lecture() -> None:
    frame = triangle_frame(SRC)
    reference = np.array([[0, 0], [1, 0], [0, 1]])
    # (0, 0) -> A, (1, 0) -> C, (0, 1) -> B
    assert np.allclose(apply_affine(frame, reference), SRC[[0, 2, 1]])


def test_corners_map_onto_corners() -> None:
    assert np.allclose(apply_affine(affine_from_triangles(SRC, DST), SRC), DST)


def test_edge_midpoints_map_onto_edge_midpoints() -> None:
    # the course notebook's sanity check, as a test
    matrix = affine_from_triangles(SRC, DST)
    mid_src = (SRC + np.roll(SRC, -1, axis=0)) / 2
    mid_dst = (DST + np.roll(DST, -1, axis=0)) / 2
    assert np.allclose(apply_affine(matrix, mid_src), mid_dst)


def test_agrees_with_opencv() -> None:
    expected = cv2.getAffineTransform(SRC.astype(np.float32), DST.astype(np.float32))
    assert np.allclose(affine_from_triangles(SRC, DST)[:2], expected, atol=1e-4)


def test_there_and_back_is_the_identity() -> None:
    forth = affine_from_triangles(SRC, DST)
    back = affine_from_triangles(DST, SRC)
    assert np.allclose(back @ forth, np.eye(3))


def test_unsigned_input_does_not_wrap() -> None:
    # the course casts points to uint64, where 10 - 80 wraps to a huge number
    unsigned = SRC.astype(np.uint64)
    assert np.allclose(
        affine_from_triangles(unsigned, DST), affine_from_triangles(SRC.round(), DST)
    )


def test_collinear_source_is_rejected() -> None:
    with pytest.raises(ValueError, match="degenerate"):
        affine_from_triangles([[0, 0], [1, 1], [2, 2]], DST)


@given(src=triangles, dst=triangles)
def test_corners_map_for_random_triangles(src: np.ndarray, dst: np.ndarray) -> None:
    assume(area(src) > 1.0)
    matrix = affine_from_triangles(src, dst)
    assert np.allclose(
        apply_affine(matrix, src), dst, atol=1e-6 * (1 + np.abs(dst).max())
    )
