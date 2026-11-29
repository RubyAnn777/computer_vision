"""One triangulation shared by both images, and a check that it never folds.

Morphing needs the *same* triangles in both images: triangle (i, j, k) joins
points i, j and k in image A, in image B and in every frame between them.

Which triangles? The course notebook runs Delaunay on the points of image A
and reuses the result for B. Delaunay picks, among all triangulations of a
point set, the one whose smallest angle is largest, so it avoids thin
slivers, but only for the points it was run on. In B the same triangles can
become thin or even flip over. `common_triangles` runs Delaunay on the mean
of the two point sets instead: the frame at t = 0.5, the shape halfway
between A and B, which is the best single compromise for both.

A triangle *folds over* when its corners pass through a line during the morph
(its orientation flips): pixels of neighbouring triangles then overlap and
the image tears. `fold_overs` finds such triangles exactly, without sampling
frames, because the signed area of a moving triangle is a quadratic in t.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Delaunay

Points = NDArray[np.float64]
Triangles = NDArray[np.intp]  # (M, 3) point indices


def signed_areas(points: Points, triangles: Triangles) -> NDArray[np.float64]:
    """Return twice the signed area of every triangle, shape (M,).

    Positive means the corners run counter-clockwise in (x, y) with y
    pointing up (clockwise on screen, where y points down); the sign only
    matters relative to other frames.
    """
    p0, p1, p2 = (points[triangles[:, k]] for k in range(3))
    u, v = p1 - p0, p2 - p0
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def min_angles(points: Points, triangles: Triangles) -> NDArray[np.float64]:
    """Return the smallest interior angle of every triangle, in degrees, (M,).

    Thin triangles (small angles) stretch their content strongly in one
    direction; Delaunay maximises the smallest angle for its own point set.
    """
    corners = points[triangles]  # (M, 3, 2)
    angles = []
    for k in range(3):
        u = corners[:, (k + 1) % 3] - corners[:, k]
        v = corners[:, (k + 2) % 3] - corners[:, k]
        cos = (u * v).sum(axis=1) / (
            np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-12
        )
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return np.min(angles, axis=0)


def orient(points: Points, triangles: Triangles) -> Triangles:
    """Reorder corners so every triangle has positive signed area in ``points``."""
    out = triangles.copy()
    negative = signed_areas(points, triangles) < 0
    out[negative] = out[negative][:, [0, 2, 1]]
    return out


def delaunay(points: Points) -> Triangles:
    """Delaunay triangulation of a point set, positively oriented, shape (M, 3).

    Raises
    ------
    ValueError
        If a point is repeated: Qhull would silently leave it out, and the
        point would then have no triangle.
    """
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("repeated points; remove duplicates before triangulating")
    simplices = np.asarray(Delaunay(points).simplices, dtype=np.intp)
    return orient(points, simplices)


def common_triangles(points_a: Points, points_b: Points) -> Triangles:
    """Delaunay triangulation of the mean shape, used for A, B and every frame.

    Parameters
    ----------
    points_a, points_b : Points
        Corresponding points, each (N, 2).

    Returns
    -------
    Triangles
        (M, 3) point indices, positively oriented in the mean shape.
    """
    if points_a.shape != points_b.shape:
        raise ValueError(f"shapes differ: {points_a.shape} vs {points_b.shape}")
    return delaunay((points_a + points_b) / 2)


def course_triangles(points_a: Points) -> Triangles:
    """Triangulate as the course notebook does: Delaunay on image A's points."""
    return delaunay(points_a)


def fold_overs(
    points_a: Points, points_b: Points, triangles: Triangles
) -> NDArray[np.bool_]:
    """Find triangles whose area reaches zero or flips sign for some t in [0, 1].

    Each corner moves on a straight line, ``p(t) = (1 - t) a + t b``. With
    edge vectors ``u(t) = u0 + t du`` and ``v(t) = v0 + t dv``, twice the
    signed area is the cross product

    ``s(t) = u0 x v0 + t (u0 x dv + du x v0) + t^2 (du x dv)``,

    a parabola. Its minimum over [0, 1] is at an end or at the vertex, so three
    evaluations decide exactly whether the triangle ever folds (or collapses
    to a line) when compared with its orientation at t = 0.5.

    Returns
    -------
    NDArray[np.bool_]
        Shape (M,), True for triangles that fold over or collapse.
    """
    s_a = signed_areas(points_a, triangles)
    s_b = signed_areas(points_b, triangles)
    s_mid = signed_areas((points_a + points_b) / 2, triangles)
    # s(t) = c0 + c1 t + c2 t^2 from s(0), s(1/2), s(1)
    c0 = s_a
    c2 = 2 * (s_a + s_b) - 4 * s_mid
    c1 = s_b - s_a - c2
    sign = np.sign(s_mid)
    t_vertex = np.clip(
        np.divide(-c1, 2 * c2, out=np.zeros_like(c1), where=c2 != 0), 0, 1
    )
    s_vertex = c0 + c1 * t_vertex + c2 * t_vertex**2
    worst = np.minimum.reduce([sign * s_a, sign * s_b, sign * s_vertex])
    return (worst <= 0) | (sign == 0)
