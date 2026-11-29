"""Morph pairs: a common canvas for the two photos and their corresponding points.

A morph needs two images of the same size, and point k in one image must mark
the same feature as point k in the other (eye to eye, paw to hand). This
module

1. crops both photos to one aspect ratio and resizes them to one canvas
   (`prepare_pair`), so that a point means the same place in every frame;
2. reads and writes the hand-marked points (`read_points`, `write_points`),
   one CSV per pair with columns ``point, xa, ya, xb, yb``;
3. adds the four corners and the four edge midpoints to both point sets
   (`with_border`). The triangles then cover the whole canvas, so the
   background morphs too; in the course notebook everything outside the
   landmarks stays black.

Coordinates are OpenCV pixel coordinates: the centre of pixel (row i,
column j) is at x = j, y = i, so the canvas spans -0.5 to w - 0.5.
"""

import csv
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]  # (N, 2), columns x, y


def crop_to_aspect(
    image: NDArray[np.uint8],
    aspect: float,
    anchor: tuple[float, float] = (0.5, 0.5),
) -> NDArray[np.uint8]:
    """Cut the largest window of a given width/height ratio out of an image.

    Parameters
    ----------
    image : NDArray[np.uint8]
        Photo, shape (H, W, 3).
    aspect : float
        Target width / height.
    anchor : tuple[float, float], optional
        Where the window sits along the axis that is cut, as fractions
        ``(x, y)``: 0 keeps the left (top) edge, 1 the right (bottom) edge,
        0.5 cuts equally from both sides.

    Returns
    -------
    NDArray[np.uint8]
        The window, a view into ``image``.

    Raises
    ------
    ValueError
        If ``aspect`` is not positive or an anchor is outside [0, 1].
    """
    if aspect <= 0 or not all(0 <= a <= 1 for a in anchor):
        raise ValueError(
            f"need aspect > 0 and anchors in [0, 1], got {aspect}, {anchor}"
        )
    height, width = image.shape[:2]
    if width / height > aspect:  # too wide: cut columns
        new_w = round(height * aspect)
        x0 = round(anchor[0] * (width - new_w))
        return image[:, x0 : x0 + new_w]
    new_h = round(width / aspect)
    y0 = round(anchor[1] * (height - new_h))
    return image[y0 : y0 + new_h]


def prepare_pair(
    image_a: NDArray[np.uint8],
    image_b: NDArray[np.uint8],
    width: int,
    aspect: float,
    anchor_a: tuple[float, float] = (0.5, 0.5),
    anchor_b: tuple[float, float] = (0.5, 0.5),
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Crop two photos to one aspect ratio and resize both to one canvas.

    Returns
    -------
    tuple[NDArray[np.uint8], NDArray[np.uint8]]
        Both images with shape ``(round(width / aspect), width, 3)``. Area
        interpolation when shrinking, cubic when enlarging (as in the mosaic
        grid).
    """
    size = (width, round(width / aspect))
    out = []
    for image, anchor in ((image_a, anchor_a), (image_b, anchor_b)):
        window = crop_to_aspect(image, aspect, anchor)
        shrinking = window.shape[1] > width
        interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
        resized = cv2.resize(window, size, interpolation=interpolation)
        out.append(np.asarray(resized, dtype=np.uint8))
    return out[0], out[1]


def read_points(path: str | Path) -> tuple[Points, Points]:
    """Read a pair's corresponding points.

    Parameters
    ----------
    path : str or Path
        CSV with columns ``point, xa, ya, xb, yb`` (one row per pair of
        points, written by the click tool or `write_points`).

    Returns
    -------
    tuple[Points, Points]
        ``(points_a, points_b)``, each (N, 2), in the order of ``point``.

    Raises
    ------
    ValueError
        If fewer than three points are listed or the point numbers repeat.
    """
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: int(row["point"]))
    numbers = [int(row["point"]) for row in rows]
    if len(set(numbers)) != len(numbers):
        raise ValueError(f"repeated point numbers in {path}")
    if len(rows) < 3:
        raise ValueError(f"need at least 3 points, {path} has {len(rows)}")
    table = np.array(
        [[float(row[k]) for k in ("xa", "ya", "xb", "yb")] for row in rows]
    )
    return table[:, :2], table[:, 2:]


def write_points(path: str | Path, points_a: Points, points_b: Points) -> None:
    """Write corresponding points in the format `read_points` reads."""
    if points_a.shape != points_b.shape:
        raise ValueError(f"shapes differ: {points_a.shape} vs {points_b.shape}")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["point", "xa", "ya", "xb", "yb"])
        for k in range(len(points_a)):
            (xa, ya), (xb, yb) = points_a[k].tolist(), points_b[k].tolist()
            writer.writerow([k, f"{xa:.2f}", f"{ya:.2f}", f"{xb:.2f}", f"{yb:.2f}"])


def border_points(width: int, height: int) -> Points:
    """Return the 4 corners and 4 edge midpoints of a canvas, shape (8, 2).

    The corners are the outermost pixel centres, (0, 0) to (w - 1, h - 1),
    so every pixel centre lies inside the triangulation.
    """
    x1, y1 = width - 1, height - 1
    xm, ym = x1 / 2, y1 / 2
    return np.array(
        [[0, 0], [xm, 0], [x1, 0], [x1, ym], [x1, y1], [xm, y1], [0, y1], [0, ym]],
        dtype=np.float64,
    )


def check_inside(points: Points, width: int, height: int) -> None:
    """Raise ``ValueError`` if a point lies outside the outermost pixel centres."""
    x, y = points[:, 0], points[:, 1]
    outside = (x < 0) | (x > width - 1) | (y < 0) | (y > height - 1)
    if outside.any():
        raise ValueError(
            f"points outside the canvas: {np.flatnonzero(outside).tolist()}"
        )


def with_border(
    points_a: Points, points_b: Points, width: int, height: int
) -> tuple[Points, Points]:
    """Append the same 8 border points to both point sets.

    The border points stay fixed during the morph, so the image frame never
    moves; everything between the frame and the marked points is stretched
    smoothly. Marked points on the border itself would give duplicate or
    degenerate triangles, so points must lie strictly inside (see
    `check_inside`, which allows the edge; the click tool keeps a margin).
    """
    for points in (points_a, points_b):
        check_inside(points, width, height)
    border = border_points(width, height)
    return np.vstack([points_a, border]), np.vstack([points_b, border])
