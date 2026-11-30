"""One figure style for the evaluation notebook, and page drawings.

Every figure uses the same colour for the same domain and the same colour
for the same outcome, so a reader learns the code once. Outcome colours are
those of ``scripts/evaluate_detector.py`` (converted from OpenCV's BGR to
RGB), so the notebook and the saved error pictures agree.
"""

from collections.abc import Sequence

import cv2
import matplotlib as mpl
import numpy as np
import pandas as pd

from computer_vision.detection.threshold import BoxF, page_errors

# Okabe and Ito (2008) colour-blind-safe palette
DOMAIN_COLOURS = {
    "train": "#555555",
    "val": "#56B4E9",
    "test": "#0072B2",
    "aldi-sued": "#E69F00",
    "kaufland": "#CC79A7",
    "penny": "#D55E00",
    "unseen": "#D55E00",
}
OUTCOME_RGB = {
    "hits": (0, 160, 0),
    "localization": (255, 140, 0),
    "false_positives": (220, 0, 0),
    "missed": (0, 80, 220),
}
OUTCOME_LABELS = {
    "hits": "Hit (IoU ≥ 0.5)",
    "localization": "Localization error (0.1 ≤ IoU < 0.5)",
    "false_positives": "False positive (background)",
    "missed": "Missed product",
}


def outcome_colour(kind: str) -> str:
    """Return the outcome colour as a Matplotlib hex string."""
    r, g, b = OUTCOME_RGB[kind]
    return f"#{r:02x}{g:02x}{b:02x}"


def apply_style() -> None:
    """Set Matplotlib defaults for all notebook figures."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 200,
            "figure.constrained_layout.use": True,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
        }
    )


def draw_outcomes(
    image_rgb: np.ndarray,
    predictions: Sequence[tuple[float, BoxF]],
    truths: Sequence[BoxF],
    threshold: float,
) -> np.ndarray:
    """Return a copy of the page with hits and the three error kinds drawn.

    Missed products are drawn first and hits last, so a hit is never hidden
    under an error box.
    """
    errors = page_errors(predictions, truths, threshold)
    canvas = image_rgb.copy()
    thickness = max(2, round(max(canvas.shape[:2]) / 500))
    for kind in ("missed", "false_positives", "localization", "hits"):
        for x0, y0, x1, y1 in getattr(errors, kind):
            cv2.rectangle(
                canvas,
                (round(x0), round(y0)),
                (round(x1), round(y1)),
                OUTCOME_RGB[kind],
                thickness,
            )
    return canvas


def crop(image: np.ndarray, box: BoxF, margin: float = 0.1) -> np.ndarray:
    """Return the box region with a relative margin, clipped to the image."""
    x0, y0, x1, y1 = box
    dx, dy = margin * (x1 - x0), margin * (y1 - y0)
    height, width = image.shape[:2]
    left, top = max(0, round(x0 - dx)), max(0, round(y0 - dy))
    right, bottom = min(width, round(x1 + dx)), min(height, round(y1 + dy))
    return image[top:bottom, left:right]


def read_rgb(path: str) -> np.ndarray:
    """Read an image file as an RGB array."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def markdown_table(frame: pd.DataFrame) -> str:
    """Return a DataFrame as a GitHub-flavoured Markdown table.

    Static Markdown renders in every export of the notebook (HTML, PDF,
    GitHub), unlike interactive table widgets. Missing values become an en dash.
    """
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = [
        "| "
        + " | ".join(
            "\u2013" if pd.isna(v) else str(v).replace("|", "\\|") for v in row
        )
        + " |"
        for row in frame.itertuples(index=False)
    ]
    return "\n".join([header, rule, *rows])
