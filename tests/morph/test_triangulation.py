import numpy as np
import pytest

from computer_vision.morph.points import border_points
from computer_vision.morph.triangulation import (
    common_triangles,
    course_triangles,
    delaunay,
    fold_overs,
    min_angles,
    signed_areas,
)

W, H = 60, 40


def scene(rng: np.random.Generator, n: int = 12) -> np.ndarray:
    inner = rng.uniform([5, 5], [W - 6, H - 6], size=(n, 2))
    return np.vstack([inner, border_points(W, H)])


def test_triangles_cover_the_canvas_exactly() -> None:
    points = scene(np.random.default_rng(0))
    triangles = delaunay(points)
    total = signed_areas(points, triangles).sum() / 2
    assert total == pytest.approx((W - 1) * (H - 1))
    assert (signed_areas(points, triangles) > 0).all()


def test_common_triangles_are_delaunay_of_the_mean_shape() -> None:
    rng = np.random.default_rng(1)
    a = scene(rng)
    b = a.copy()
    b[:12] += rng.normal(0, 2, size=(12, 2))
    triangles = common_triangles(a, b)
    assert np.array_equal(triangles, delaunay((a + b) / 2))


def test_identical_shapes_never_fold() -> None:
    points = scene(np.random.default_rng(2))
    triangles = common_triangles(points, points)
    assert not fold_overs(points, points, triangles).any()


def test_a_point_crossing_an_edge_is_a_fold_over() -> None:
    a = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 4.0], [5.0, -4.0]])
    b = a.copy()
    b[2] = [5.0, -2.0]  # point 2 moves through the edge 0-1, past point 3's side
    triangles = np.array([[0, 1, 2], [0, 3, 1]])
    folds = fold_overs(a, b, triangles)
    assert folds[0]


def test_fold_between_the_end_frames_is_found() -> None:
    # same orientation and area at t = 0 and t = 1, but the triangle
    # collapses to a line at t = 0.5: checking only the end frames misses it
    a = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 1.0]])
    b = np.array([[0.0, 0.0], [-10.0, 0.0], [0.0, -1.0]])
    tri = np.array([[0, 1, 2]])
    # area(0) = area(1) > 0 but the triangle flattens through zero on the way
    assert fold_overs(a, b, tri)[0]


def test_mean_shape_folds_less_often_than_the_course_choice() -> None:
    # 100 random point sets moved by random offsets: Delaunay on the mean
    # shape (D31) gives fewer fold-overs in total than Delaunay on A (course)
    course = common = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        a = scene(rng)
        b = a.copy()
        b[:12] = np.clip(b[:12] + rng.normal(0, 6, (12, 2)), [1, 1], [W - 2, H - 2])
        course += fold_overs(a, b, course_triangles(a)).sum()
        common += fold_overs(a, b, common_triangles(a, b)).sum()
    assert common < course


def test_repeated_points_are_rejected() -> None:
    with pytest.raises(ValueError, match="repeated"):
        delaunay(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]))


def test_min_angles_of_known_triangles() -> None:
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [1.0, 3**0.5]])
    triangles = np.array([[0, 1, 2], [0, 3, 4]])  # right isosceles, equilateral
    assert np.allclose(min_angles(points, triangles), [45.0, 60.0])
