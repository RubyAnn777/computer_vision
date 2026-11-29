"""Pictures for checking a morph: points, triangles and frame strips."""

from collections.abc import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

GREEN, RED, WHITE = (60, 200, 60), (40, 40, 230), (255, 255, 255)


def draw_triangles(
    image: NDArray[np.uint8],
    points: NDArray[np.float64],
    triangles: NDArray[np.intp],
    highlight: NDArray[np.bool_] | None = None,
    n_marked: int | None = None,
) -> NDArray[np.uint8]:
    """Draw the triangulation and the numbered points on a copy of an image.

    Parameters
    ----------
    image : NDArray[np.uint8]
        BGR image.
    points : NDArray[np.float64]
        (N, 2) point positions in this image.
    triangles : NDArray[np.intp]
        (M, 3) point indices.
    highlight : NDArray[np.bool_] or None, optional
        (M,) mask of triangles to fill in red (for example fold-overs).
    n_marked : int or None, optional
        Number of hand-marked points (they come first); only these are
        numbered, the border points are drawn smaller.
    """
    out = image.copy()
    scale = max(1, round(max(image.shape[:2]) / 500))
    if highlight is not None and highlight.any():
        overlay = out.copy()
        for corners in triangles[highlight]:
            cv2.fillConvexPoly(overlay, np.rint(points[corners]).astype(np.int32), RED)
        out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    for corners in triangles:
        poly = np.rint(points[corners]).astype(np.int32)
        cv2.polylines(out, [poly], True, GREEN, scale, cv2.LINE_AA)
    n_marked = len(points) if n_marked is None else n_marked
    for k, (x, y) in enumerate(points.tolist()):
        centre = (round(x), round(y))
        cv2.circle(out, centre, (3 if k < n_marked else 2) * scale, WHITE, -1)
        if k < n_marked:
            cv2.putText(
                out,
                str(k),
                (centre[0] + 4 * scale, centre[1] - 3 * scale),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4 * scale,
                WHITE,
                scale,
                cv2.LINE_AA,
            )
    return np.asarray(out, dtype=np.uint8)


def frame_strip(
    frames: Sequence[NDArray[np.uint8]], n: int = 7, height: int = 240, gap: int = 6
) -> NDArray[np.uint8]:
    """Put ``n`` evenly spaced frames (first and last included) side by side."""
    picks = np.linspace(0, len(frames) - 1, n).round().astype(int)
    thumbs = []
    for k in picks:
        frame = frames[k]
        width = round(frame.shape[1] * height / frame.shape[0])
        thumbs.append(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA))
    spacer = np.full((height, gap, 3), 255, np.uint8)
    parts: list[NDArray[np.uint8]] = []
    for thumb in thumbs:
        parts += [np.asarray(thumb, dtype=np.uint8), spacer]
    return np.concatenate(parts[:-1], axis=1)
