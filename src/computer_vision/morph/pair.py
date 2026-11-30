"""Load one prepared morph pair with its points and triangles."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from computer_vision.morph.points import Points, read_points, with_border
from computer_vision.morph.triangulation import common_triangles, course_triangles

IMAGES_DIR = Path("data/interim/morph")  # a.png, b.png per pair (prepare script)
POINTS_DIR = Path("data/morph")  # points.csv per pair (point tool, committed)
Triangulation = Literal["mean", "course"]


@dataclass(frozen=True)
class MorphPair:
    """Two images on one canvas, their corresponding points and triangles."""

    name: str
    image_a: NDArray[np.uint8]  # BGR, (H, W, 3)
    image_b: NDArray[np.uint8]
    points_a: NDArray[np.float64]  # (N, 2): marked points, then 8 border points
    points_b: NDArray[np.float64]
    n_marked: int  # number of hand-marked points
    triangles: NDArray[np.intp]  # (M, 3)

    @property
    def size(self) -> tuple[int, int]:
        """Return the canvas ``(width, height)``."""
        return self.image_a.shape[1], self.image_a.shape[0]


def load_pair(
    name: str,
    triangulation: Triangulation = "mean",
    border: bool = True,
    images_dir: Path = IMAGES_DIR,
    points_dir: Path = POINTS_DIR,
) -> MorphPair:
    """Read ``a.png``, ``b.png`` and ``points.csv`` of a pair and triangulate.

    Parameters
    ----------
    name : str
        Pair name, as in ``data/morph/pairs.csv``.
    triangulation : {"mean", "course"}, optional
        Delaunay on the mean shape (D31) or on image A's points (course).
    border : bool, optional
        Add the 4 corners and 4 edge midpoints (D30); False reproduces the
        course notebook, where only the marked points are triangulated.

    Raises
    ------
    FileNotFoundError
        If an image or the points file is missing.
    ValueError
        If the two images differ in size or a point lies outside them.
    """
    images = []
    for side in ("a", "b"):
        path = images_dir / name / f"{side}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        images.append(np.asarray(image, dtype=np.uint8))
    marked_a, marked_b = read_points(points_dir / name / "points.csv")
    return build_pair(
        name, images[0], images[1], marked_a, marked_b, triangulation, border
    )


def build_pair(
    name: str,
    image_a: NDArray[np.uint8],
    image_b: NDArray[np.uint8],
    marked_a: Points,
    marked_b: Points,
    triangulation: Triangulation = "mean",
    border: bool = True,
) -> MorphPair:
    """Make a pair from images and marked points already in memory.

    `load_pair` reads the files and calls this; the app calls it directly
    with uploaded photos or with points added by the user.

    Raises
    ------
    ValueError
        If the two images differ in size, the point sets differ in length, there
        are fewer than three points, or a point lies outside the images.
    """
    if image_a.shape != image_b.shape:
        raise ValueError(f"{name}: the two images differ in size")
    if marked_a.shape != marked_b.shape or len(marked_a) < 3:
        raise ValueError(
            f"{name}: need two equally long point sets with at least 3 points, "
            f"got {len(marked_a)} and {len(marked_b)}"
        )
    height, width = image_a.shape[:2]
    if border:
        points_a, points_b = with_border(marked_a, marked_b, width, height)
    else:
        points_a, points_b = marked_a, marked_b
    triangles = (
        common_triangles(points_a, points_b)
        if triangulation == "mean"
        else course_triangles(points_a)
    )
    return MorphPair(
        name, image_a, image_b, points_a, points_b, len(marked_a), triangles
    )
