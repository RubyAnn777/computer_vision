"""Warp images triangle by triangle and blend them into morph frames.

A morph frame at time t (0 = image A, 1 = image B) is made in three steps:

1. **shape**: every point moves a share t of the way, ``p_t = (1 - t) a + t b``;
2. **warp**: A and B are each warped so that their points land on ``p_t``,
   one affine map per triangle (`affine.affine_from_triangles`);
3. **colour**: the two warped images are mixed, ``(1 - t) A_t + t B_t``
   (cross-dissolve).

Two implementations of step 2 are kept, to compare them in the report:

- `course_morph_frame` ports the Session 3 notebook: every triangle is warped
  inside its bounding box with ``cv2.warpAffine`` and pasted through an
  antialiased triangle mask drawn with whole-pixel corners, and the result is
  truncated to whole grey levels. Pixels along shared edges are mixed from
  two pastes, and pixels outside all triangles stay black.
- `warp_to` maps backwards over the whole frame: for every output pixel it
  finds the triangle that contains its centre (barycentric test, so each
  pixel belongs to exactly one triangle) and pulls its colour from the source
  image through that triangle's inverse affine map. All triangles go into one
  pair of coordinate maps and one ``cv2.remap`` call with bilinear
  interpolation.

Measured on a real pair (man and dog, t = 0.5, same triangles): the two
differ by 0.3 grey levels on average and by more than 2 levels on 0.1 % of
pixels, so the course's edge effects are tiny. The backward warp is kept
because it is exact by construction (every pixel has one triangle, and the
tests check it against scikit-image's independent implementation), not
because the course version looks worse. It is about four times slower
(roughly 70 ms against 16 ms per frame at 450 x 600), which does not matter
next to the mosaic step.
"""

import cv2
import numpy as np
from numpy.typing import NDArray
from skimage.color import deltaE_ciede2000

from computer_vision.morph.affine import affine_from_triangles, apply_affine
from computer_vision.mosaic.descriptors import to_lab

Points = NDArray[np.float64]
Triangles = NDArray[np.intp]
INSIDE_TOL = 1e-9  # barycentric slack, so pixel centres on an edge are not lost
AREA_TOL = 1e-9  # triangles thinner than this (collapsed in this frame) are skipped


def frame_points(points_a: Points, points_b: Points, t: float) -> Points:
    """Return the point positions at time t: ``(1 - t) a + t b``."""
    return (1 - t) * points_a + t * points_b


def backward_maps(
    src_points: Points,
    dst_points: Points,
    triangles: Triangles,
    width: int,
    height: int,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int32]]:
    """Build the coordinate maps of a piecewise affine warp ``src -> dst``.

    Parameters
    ----------
    src_points, dst_points : Points
        Corresponding points, each (N, 2).
    triangles : Triangles
        (M, 3) point indices, shared by both point sets.
    width, height : int
        Size of the output (and source) canvas.

    Returns
    -------
    map_x, map_y : NDArray[np.float32]
        Shape (height, width): output pixel (row y, column x) takes its colour
        from source position ``(map_x[y, x], map_y[y, x])``.
    labels : NDArray[np.int32]
        Shape (height, width): the triangle of every output pixel, -1 where
        no triangle covers the pixel centre (the map is the identity there).
    """
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    map_x, map_y = xs.copy(), ys.copy()
    labels = np.full((height, width), -1, dtype=np.int32)
    for k, corners in enumerate(triangles):
        dst = dst_points[corners]
        e1, e2 = dst[1] - dst[0], dst[2] - dst[0]
        det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < AREA_TOL:
            continue  # collapsed in this frame: its neighbours cover the area
        x0, y0 = np.maximum(np.floor(dst.min(axis=0)).astype(int), 0)
        x1 = min(int(np.ceil(dst[:, 0].max())), width - 1)
        y1 = min(int(np.ceil(dst[:, 1].max())), height - 1)
        if x1 < x0 or y1 < y0:
            continue
        px = xs[y0 : y1 + 1, x0 : x1 + 1] - dst[0, 0]
        py = ys[y0 : y1 + 1, x0 : x1 + 1] - dst[0, 1]
        # barycentric coordinates: p - d0 = l1 e1 + l2 e2 (Cramer's rule)
        l1 = (px * e2[1] - py * e2[0]) / det
        l2 = (e1[0] * py - e1[1] * px) / det
        free = labels[y0 : y1 + 1, x0 : x1 + 1] == -1
        inside = (
            (l1 >= -INSIDE_TOL) & (l2 >= -INSIDE_TOL) & (l1 + l2 <= 1 + INSIDE_TOL)
        ) & free
        if not inside.any():
            continue
        to_src = affine_from_triangles(dst, src_points[corners])
        rows, cols = np.nonzero(inside)
        rows, cols = rows + y0, cols + x0
        mapped = apply_affine(to_src, np.column_stack([xs[rows, cols], ys[rows, cols]]))
        map_x[rows, cols] = mapped[:, 0]
        map_y[rows, cols] = mapped[:, 1]
        labels[rows, cols] = k
    return map_x.astype(np.float32), map_y.astype(np.float32), labels


def warp_to(
    image: NDArray[np.uint8],
    src_points: Points,
    dst_points: Points,
    triangles: Triangles,
) -> NDArray[np.float32]:
    """Warp an image so that ``src_points`` land on ``dst_points``.

    Returns
    -------
    NDArray[np.float32]
        Same shape as ``image``, values 0..255, bilinear interpolation;
        positions outside the source are mirrored back in.
    """
    height, width = image.shape[:2]
    map_x, map_y, _ = backward_maps(src_points, dst_points, triangles, width, height)
    warped = cv2.remap(
        image.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return np.asarray(warped, dtype=np.float32)


def morph_frame(
    image_a: NDArray[np.uint8],
    image_b: NDArray[np.uint8],
    points_a: Points,
    points_b: Points,
    triangles: Triangles,
    t: float,
) -> NDArray[np.uint8]:
    """Return the morph frame at time t (0 gives A, 1 gives B), backward warp."""
    if image_a.shape != image_b.shape:
        raise ValueError(f"images differ in shape: {image_a.shape} vs {image_b.shape}")
    if not 0 <= t <= 1:
        raise ValueError(f"t must be in [0, 1], got {t}")
    target = frame_points(points_a, points_b, t)
    warped_a = warp_to(image_a, points_a, target, triangles)
    warped_b = warp_to(image_b, points_b, target, triangles)
    blend = (1 - t) * warped_a + t * warped_b
    return np.clip(np.rint(blend), 0, 255).astype(np.uint8)


def alignment_error(
    image_a: NDArray[np.uint8],
    image_b: NDArray[np.uint8],
    points_a: Points,
    points_b: Points,
    triangles: Triangles,
    t: float = 0.5,
) -> float:
    """Mean CIEDE2000 difference between warped A and warped B at time t.

    Both images are warped onto the same shape before they are blended. Where
    the points line up the same kind of content, the two warped images look
    alike and the blend is clean; where they disagree, the blend shows both
    at half strength (ghosting). A high value predicts visible ghosting. It
    also includes plain colour differences (a white and a grey background), so
    it compares pairs only together with a look at the frames.
    """
    target = frame_points(points_a, points_b, t)
    warped_a = warp_to(image_a, points_a, target, triangles)
    warped_b = warp_to(image_b, points_b, target, triangles)
    lab_a = to_lab(np.clip(np.rint(warped_a), 0, 255).astype(np.uint8))
    lab_b = to_lab(np.clip(np.rint(warped_b), 0, 255).astype(np.uint8))
    return float(deltaE_ciede2000(lab_a, lab_b).mean())


def course_morph_frame(
    image_a: NDArray[np.uint8],
    image_b: NDArray[np.uint8],
    points_a: Points,
    points_b: Points,
    triangles: Triangles,
    t: float,
) -> NDArray[np.uint8]:
    """Port of the Session 3 notebook's ``morph_image`` (for comparison only).

    For every triangle: warp the bounding box of the triangle in A and in B
    onto the triangle at time t (``cv2.warpAffine`` with the lecture's affine
    map), blend the two patches, and paste the blend through an antialiased
    triangle mask with whole-pixel corners. The output starts black. Kept
    close to the original, including the truncation to uint8 when pasting.
    """
    out = np.zeros(image_a.shape, dtype=image_a.dtype)
    for corners in triangles:
        t1, t2 = points_a[corners], points_b[corners]
        tt = frame_points(t1, t2, t)
        r1 = cv2.boundingRect(t1.astype(np.float32))
        r2 = cv2.boundingRect(t2.astype(np.float32))
        r = cv2.boundingRect(tt.astype(np.float32))
        t1_rect = t1 - r1[:2]
        t2_rect = t2 - r2[:2]
        t_rect = tt - r[:2]
        mask = np.zeros((r[3], r[2], 3), dtype=np.float32)
        cv2.fillConvexPoly(
            mask, t_rect.astype(np.int32), (1.0, 1.0, 1.0), cv2.LINE_AA, 0
        )
        patch_a = image_a[r1[1] : r1[1] + r1[3], r1[0] : r1[0] + r1[2]]
        patch_b = image_b[r2[1] : r2[1] + r2[3], r2[0] : r2[0] + r2[2]]
        size = (r[2], r[3])
        try:
            m_a = affine_from_triangles(t1_rect, t_rect)[:2]
            m_b = affine_from_triangles(t2_rect, t_rect)[:2]
        except ValueError:
            continue  # degenerate in A or B: the course code would divide by zero
        warp_a = cv2.warpAffine(
            patch_a,
            m_a,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        warp_b = cv2.warpAffine(
            patch_b,
            m_b,
            size,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        blend = ((1.0 - t) * warp_a + t * warp_b).astype(np.uint8)  # truncates
        region = out[r[1] : r[1] + r[3], r[0] : r[0] + r[2]]
        h, w = region.shape[:2]  # the box can stick out past the canvas edge
        pasted = region * (1 - mask[:h, :w]) + blend[:h, :w] * mask[:h, :w]
        out[r[1] : r[1] + h, r[0] : r[0] + w] = pasted.astype(np.uint8)
    return out
