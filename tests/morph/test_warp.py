import numpy as np
import pytest
from skimage.transform import PiecewiseAffineTransform, warp

from computer_vision.morph.points import border_points
from computer_vision.morph.triangulation import common_triangles, delaunay
from computer_vision.morph.warp import (
    alignment_error,
    backward_maps,
    course_morph_frame,
    morph_frame,
    warp_to,
)

W, H = 64, 48


def smooth_image(seed: int) -> np.ndarray:
    # smooth colour ramps, so bilinear interpolation is nearly exact
    ys, xs = np.mgrid[0:H, 0:W]
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.02, 0.08, 3)
    img = np.stack(
        [127 + 100 * np.sin(f[c] * xs + f[c] * 0.7 * ys + c) for c in range(3)]
    )
    return np.clip(img.transpose(1, 2, 0), 0, 255).astype(np.uint8)


def pair(seed: int = 0, shift: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    inner = rng.uniform([10, 10], [W - 11, H - 11], size=(8, 2))
    a = np.vstack([inner, border_points(W, H)])
    b = a.copy()
    b[:8] += rng.uniform(-shift, shift, size=(8, 2))
    return a, b


def test_every_pixel_gets_exactly_one_triangle() -> None:
    a, b = pair()
    triangles = common_triangles(a, b)
    _, _, labels = backward_maps(a, b, triangles, W, H)
    assert (labels >= 0).all()


def test_identity_warp_returns_the_image() -> None:
    a, _ = pair()
    image = smooth_image(1)
    out = warp_to(image, a, a, common_triangles(a, a))
    assert np.array_equal(np.rint(out).astype(np.uint8), image)


def test_end_frames_are_the_photos() -> None:
    a, b = pair()
    img_a, img_b = smooth_image(1), smooth_image(2)
    tri = common_triangles(a, b)
    assert np.array_equal(morph_frame(img_a, img_b, a, b, tri, 0.0), img_a)
    assert np.array_equal(morph_frame(img_a, img_b, a, b, tri, 1.0), img_b)


def test_warp_matches_scikit_image() -> None:
    # independent implementation of the same piecewise affine warp
    # skimage triangulates the output points itself, so we use the same
    # triangles (Delaunay of b) to compare like with like
    a, b = pair(seed=3)
    image = smooth_image(4)
    ours = warp_to(image, a, b, delaunay(b))
    transform = PiecewiseAffineTransform.from_estimate(b, a)  # output -> input
    theirs = warp(image, transform, order=1, mode="reflect", preserve_range=True)
    assert np.abs(ours - theirs).max() < 1e-3


def test_course_port_computes_the_same_morph() -> None:
    # same triangles, same affine maps: the two implementations differ only
    # by the course's whole-pixel masks and uint8 truncation along edges
    a, b = pair(seed=5)
    img_a, img_b = smooth_image(6), smooth_image(7)
    tri = common_triangles(a, b)
    ours = morph_frame(img_a, img_b, a, b, tri, 0.5).astype(float)
    course = course_morph_frame(img_a, img_b, a, b, tri, 0.5).astype(float)
    assert np.abs(course - ours).mean() < 1.0
    assert course.mean() <= ours.mean()  # truncation only ever rounds down


def test_alignment_error_is_zero_for_identical_photos() -> None:
    a, b = pair()
    image = smooth_image(8)
    tri = common_triangles(a, b)
    same = alignment_error(image, image, a, a, tri)
    other = alignment_error(image, smooth_image(9), a, b, tri)
    assert same == pytest.approx(0.0, abs=1e-6)
    assert other > same


def test_invalid_inputs_are_rejected() -> None:
    a, b = pair()
    tri = common_triangles(a, b)
    with pytest.raises(ValueError, match="t must"):
        morph_frame(smooth_image(1), smooth_image(2), a, b, tri, 1.5)
    with pytest.raises(ValueError, match="shape"):
        morph_frame(smooth_image(1), smooth_image(2)[:-1], a, b, tri, 0.5)
