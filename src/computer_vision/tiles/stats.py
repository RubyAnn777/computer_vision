"""Colour statistics of a tile collection (D36).

Used to compare fit strategies by numbers, not only by eye: how much of each
tile is near-white background, and how colourful its mean colour is. The
padding of the keep070 strategy is part of every tile's mean colour (the
matching descriptor averages all tile pixels), so it shows up here directly.

Colours are converted exactly as in the mosaic engine (float32 BGR in [0, 1]
to CIELAB with OpenCV: L* 0 to 100, a* and b* unscaled, D24), so the numbers
are in the same Delta E units as the matching.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

WHITE_L = 92.0  # L* above this is paper-white background
WHITE_C = 6.0  # chroma below this is neutral (about 2 to 3 JNDs of Delta E 2.3)
COLOURFUL_C = 15.0  # mean chroma at or above this counts as colourful (D26)


@dataclass(frozen=True)
class TileStats:
    """Per-tile numbers, one entry per tile."""

    white_share: NDArray[np.float64]  # share of (masked) pixels that are near-white
    mean_l: NDArray[np.float64]  # L* of the tile's mean colour
    mean_c: NDArray[np.float64]  # chroma C* of the tile's mean colour


def to_lab(images: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Convert BGR uint8 images of any leading shape to CIELAB float32."""
    flat = images.reshape(-1, 1, 3).astype(np.float32) / 255.0
    lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
    return np.asarray(lab, dtype=np.float32).reshape(images.shape)


def colour_stats(
    images: NDArray[np.uint8], mask: NDArray[np.bool_] | None = None
) -> TileStats:
    """Measure near-white share, mean lightness and mean chroma per tile.

    Parameters
    ----------
    images : NDArray[np.uint8]
        Tiles, shape (N, H, W, 3), BGR (``TileLibrary.images``).
    mask : NDArray[np.bool_] or None, optional
        Shape (H, W). Only pixels where it is True count, e.g. the hexagon
        from `computer_vision.mosaic.hexgrid.hex_mask`. None uses every pixel.

    Returns
    -------
    TileStats
        One value per tile for each measure.

    Raises
    ------
    ValueError
        If the images are not (N, H, W, 3) or the mask does not match (H, W),
        or the mask selects no pixel.
    """
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected (N, H, W, 3) images, got {images.shape}")
    if mask is None:
        mask = np.ones(images.shape[1:3], dtype=bool)
    if mask.shape != images.shape[1:3]:
        raise ValueError(f"mask {mask.shape} does not match tiles {images.shape[1:3]}")
    if not mask.any():
        raise ValueError("mask selects no pixel")
    lab = to_lab(images)[:, mask]  # (N, P, 3), only the shown pixels
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    white = (lab[..., 0] > WHITE_L) & (chroma < WHITE_C)
    mean = lab.mean(axis=1, dtype=np.float64)  # (N, 3) mean colour, as matched
    return TileStats(
        white_share=white.mean(axis=1, dtype=np.float64),
        mean_l=mean[:, 0],
        mean_c=np.hypot(mean[:, 1], mean[:, 2]),
    )


def summarise(stats: TileStats) -> dict[str, float]:
    """Reduce per-tile numbers to one row for a collection.

    Returns
    -------
    dict[str, float]
        ``tiles``; ``median_white_share``; ``share_mostly_white`` (tiles more
        than half near-white); ``median_mean_c``; ``share_colourful`` (mean
        chroma at least `COLOURFUL_C`); ``median_mean_l``.
    """
    return {
        "tiles": float(len(stats.white_share)),
        "median_white_share": float(np.median(stats.white_share)),
        "share_mostly_white": float(np.mean(stats.white_share > 0.5)),
        "median_mean_c": float(np.median(stats.mean_c)),
        "share_colourful": float(np.mean(stats.mean_c >= COLOURFUL_C)),
        "median_mean_l": float(np.median(stats.mean_l)),
    }
