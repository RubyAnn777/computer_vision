"""Geometry of the hand-drawn boxes: size, shape and crowding.

These features describe what a product looks like *on the page*, before any
pixel is looked at. They answer a first question about the unseen retailers:
are their products simply smaller, more elongated or more crowded than the
Müller products the detector was trained on?

Per hand-drawn box:

- ``rel_area``: box area divided by page area. Resolution-free, so archive
  pages (about 1134 x 1616 px) and PDF renders (about 2400 px high) compare.
- ``log_area``: base-10 log of ``rel_area``. Box sizes span two orders of
  magnitude, so distances and plots use the log.
- ``log_aspect``: natural log of width / height; 0 is square, negative is
  tall, positive is wide. The log makes tall and wide symmetric.
- ``boxes_on_page``: number of hand-drawn boxes on the same page.
- ``max_iou_other``: largest IoU with another hand-drawn box on the same page;
  above 0 means the product overlaps a neighbour.
- ``nn_gap``: distance from this box's centre to the nearest other box centre,
  divided by the square root of the page area, so it is resolution-free.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from computer_vision.data.yolo import read_boxes

BOX_COLUMNS = ["xmin", "ymin", "xmax", "ymax"]


def pairwise_iou(boxes: np.ndarray) -> np.ndarray:
    """Return the IoU matrix of ``n`` boxes given as ``(n, 4)`` corners."""
    x0 = np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    y0 = np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    x1 = np.minimum(boxes[:, None, 2], boxes[None, :, 2])
    y1 = np.minimum(boxes[:, None, 3], boxes[None, :, 3])
    shared = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return shared / (area[:, None] + area[None, :] - shared)


def box_features(boxes: np.ndarray, width: int, height: int) -> pd.DataFrame:
    """Return the layout features of all hand-drawn boxes on one page.

    Parameters
    ----------
    boxes : np.ndarray
        ``(n, 4)`` array of ``xmin, ymin, xmax, ymax`` in pixels.
    width, height : int
        Page size in pixels.
    """
    boxes = np.asarray(boxes, dtype=float)
    n = len(boxes)
    page_area = float(width * height)
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    if n > 1:
        overlaps = pairwise_iou(boxes)
        np.fill_diagonal(overlaps, 0.0)
        centres = np.column_stack([boxes[:, 0] + w / 2, boxes[:, 1] + h / 2])
        distance = np.linalg.norm(centres[:, None] - centres[None, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        max_iou = overlaps.max(axis=1)
        nn_gap = distance.min(axis=1) / np.sqrt(page_area)
    else:
        max_iou = np.zeros(n)
        nn_gap = np.full(n, np.nan)
    return pd.DataFrame(
        {
            "truth_index": np.arange(n),
            "rel_area": w * h / page_area,
            "log_area": np.log10(w * h / page_area),
            "log_aspect": np.log(w / h),
            "boxes_on_page": n,
            "max_iou_other": max_iou,
            "nn_gap": nn_gap,
        }
    )


def box_table(pages: pd.DataFrame, boxes_dir: Path) -> pd.DataFrame:
    """Return the layout features of every hand-drawn box of every page.

    Parameters
    ----------
    pages : pd.DataFrame
        Output of :func:`computer_vision.evaluation.pages.page_table`.
    boxes_dir : Path
        Folder with one ``<page_id>.txt`` box file per page.

    Returns
    -------
    pd.DataFrame
        One row per box with the page columns, the box corners and the
        features listed in the module docstring. ``truth_index`` is the line
        order in the box file, the same key as in ``truths.csv``.
    """
    parts = []
    for page in pages.to_dict("records"):
        boxes = np.array(read_boxes(boxes_dir / f"{page['page_id']}.txt"), dtype=float)
        features = box_features(boxes, int(page["width"]), int(page["height"]))
        features[BOX_COLUMNS] = boxes
        for column in ("page_id", "split", "retailer", "flyer", "domain"):
            features[column] = page[column]
        parts.append(features)
    return pd.concat(parts, ignore_index=True)


def shift_distances(
    table: pd.DataFrame,
    features: list[str],
    reference: str = "train",
    by: str = "domain",
) -> pd.DataFrame:
    """Return the 1-D Wasserstein distance of each domain from the reference.

    The Wasserstein-1 distance between two distributions of one feature is
    the area between their cumulative distribution functions: the average
    amount by which values must move to turn one distribution into the other.
    It is in the unit of the feature, so to compare features each one is
    first divided by its standard deviation in the reference domain.
    """
    ref = table[table[by] == reference]
    rows = []
    for domain, group in table.groupby(by, sort=False, observed=True):
        row: dict[str, object] = {by: domain}
        for feature in features:
            scale = float(ref[feature].std())
            a = ref[feature].dropna().to_numpy() / scale
            b = group[feature].dropna().to_numpy() / scale
            row[feature] = wasserstein_distance(a, b)
        rows.append(row)
    return pd.DataFrame(rows)
