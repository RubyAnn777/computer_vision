"""A click widget for adding corresponding morph points in the app (D30).

Shows image A and image B side by side with the existing points (numbered,
white) and the points the user adds (numbered, orange). Click a feature in A,
then the same feature in B: that adds one pair. "Undo" removes the last added
pair, "Clear" all added pairs; the existing points cannot be changed here
(they are the committed ones, edited with ``tools/point_tool.html``).

Coordinates are pixels of the prepared canvas (450 x 600 for the samples),
the same convention as ``points.csv``. The widget uses anywidget, which
marimo renders natively (``mo.ui.anywidget``); its JavaScript is in
``point_picker.js``.
"""

import base64
from pathlib import Path

import anywidget
import cv2
import numpy as np
import traitlets
from numpy.typing import NDArray

_ESM = Path(__file__).with_suffix(".js")  # the widget's JavaScript, next to this file


def png_data_url(image: NDArray[np.uint8]) -> str:
    """Encode a BGR image as a PNG data URL (lossless, so points sit exactly)."""
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("PNG encoding failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


class PointPicker(anywidget.AnyWidget):
    """Two images, their fixed points and the pairs the user clicks.

    Traits
    ------
    image_a, image_b : str
        Data URLs of the two prepared images (`png_data_url`).
    fixed : list[list[float]]
        Existing pairs ``[xa, ya, xb, yb]``, shown but not editable.
    added : list[list[float]]
        Pairs the user added, in click order; read this in the app.
    """

    _esm = _ESM
    image_a = traitlets.Unicode("").tag(sync=True)
    image_b = traitlets.Unicode("").tag(sync=True)
    fixed = traitlets.List([]).tag(sync=True)
    added = traitlets.List([]).tag(sync=True)


def make_picker(
    image_a: NDArray[np.uint8],
    image_b: NDArray[np.uint8],
    points_a: NDArray[np.float64],
    points_b: NDArray[np.float64],
) -> PointPicker:
    """Create a picker for one pair, with its existing points fixed.

    Raises
    ------
    ValueError
        If the images differ in size or the point sets differ in length.
    """
    if image_a.shape != image_b.shape:
        raise ValueError("the two images differ in size")
    if points_a.shape != points_b.shape:
        raise ValueError(f"point sets differ: {points_a.shape} vs {points_b.shape}")
    fixed = np.hstack([points_a, points_b]).round(2).tolist() if len(points_a) else []
    return PointPicker(
        image_a=png_data_url(image_a),
        image_b=png_data_url(image_b),
        fixed=fixed,
        added=[],
    )
