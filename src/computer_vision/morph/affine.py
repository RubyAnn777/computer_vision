"""The affine map between two triangles, as derived in the lecture (Session 3).

An affine map ``p -> M p + b`` has six unknowns, so three point pairs fix it.
The lecture solves this through a reference triangle with corners (0, 0),
(1, 0) and (0, 1):

- ``T1`` sends the reference triangle to ``ABC``: a reference point (u, v)
  goes to ``A + u (C - A) + v (B - A)``;
- ``T2`` does the same for ``DEF``;
- ``T = T2 @ inv(T1)`` first finds the point's (u, v) inside ``ABC``, then
  rebuilds the point with the same (u, v) inside ``DEF``.

(u, v) are the point's coordinates relative to its triangle (with
``1 - u - v`` they are its barycentric coordinates). A piecewise affine warp
therefore keeps every point's position relative to its triangle; that is the
whole idea of triangle-based morphing.

Points are ``(x, y)`` in OpenCV pixel coordinates: the centre of pixel
(row i, column j) is at x = j, y = i.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

DEGENERATE_TOL = 1e-9  # |det T1| below this: the three points lie on one line


def triangle_frame(triangle: ArrayLike) -> NDArray[np.float64]:
    """Return the lecture's matrix sending the reference triangle to ``triangle``.

    Parameters
    ----------
    triangle : ArrayLike
        Corners ``A, B, C`` as a (3, 2) array of (x, y).

    Returns
    -------
    NDArray[np.float64]
        3 x 3 matrix ``[[Cx - Ax, Bx - Ax, Ax], [Cy - Ay, By - Ay, Ay], [0, 0, 1]]``,
        which maps (0, 0) to A, (1, 0) to C and (0, 1) to B.
    """
    a, b, c = np.asarray(triangle, dtype=np.float64)  # float first: no uint wrap
    return np.array(
        [
            [c[0] - a[0], b[0] - a[0], a[0]],
            [c[1] - a[1], b[1] - a[1], a[1]],
            [0.0, 0.0, 1.0],
        ]
    )


def affine_from_triangles(src: ArrayLike, dst: ArrayLike) -> NDArray[np.float64]:
    """Return the affine map that sends triangle ``src`` onto triangle ``dst``.

    Parameters
    ----------
    src, dst : ArrayLike
        Corners as (3, 2) arrays of (x, y); corner k of ``src`` goes to corner
        k of ``dst``.

    Returns
    -------
    NDArray[np.float64]
        3 x 3 matrix ``T = T2 @ inv(T1)`` in homogeneous coordinates:
        ``T @ [x, y, 1]`` is the mapped point (last row ``[0, 0, 1]``).

    Raises
    ------
    ValueError
        If ``src`` is degenerate (its corners lie on one line), so that no
        affine map from it exists.
    """
    t1 = triangle_frame(src)
    if abs(np.linalg.det(t1)) < DEGENERATE_TOL:
        raise ValueError(f"source triangle is degenerate: {np.asarray(src).tolist()}")
    return triangle_frame(dst) @ np.linalg.inv(t1)


def apply_affine(matrix: NDArray[np.float64], points: ArrayLike) -> NDArray[np.float64]:
    """Apply a 3 x 3 affine matrix to (N, 2) points; returns (N, 2)."""
    pts = np.asarray(points, dtype=np.float64)
    return pts @ matrix[:2, :2].T + matrix[:2, 2]
