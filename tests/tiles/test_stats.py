import numpy as np
import pytest

from computer_vision.mosaic.hexgrid import hex_mask
from computer_vision.tiles.stats import COLOURFUL_C, colour_stats, summarise

WHITE = (255, 255, 255)
RED = (0, 0, 255)  # BGR


def tiles(*colours: tuple[int, int, int], h: int = 90, w: int = 78) -> np.ndarray:
    """One flat tile per colour."""
    return np.stack([np.full((h, w, 3), c, dtype=np.uint8) for c in colours])


def test_white_tile_is_all_white_and_neutral() -> None:
    stats = colour_stats(tiles(WHITE))
    assert stats.white_share[0] == pytest.approx(1.0)
    assert stats.mean_c[0] == pytest.approx(0.0, abs=0.5)
    assert stats.mean_l[0] == pytest.approx(100.0, abs=0.5)


def test_red_tile_has_no_white_and_is_colourful() -> None:
    stats = colour_stats(tiles(RED))
    assert stats.white_share[0] == 0.0
    assert stats.mean_c[0] > COLOURFUL_C


def test_half_white_tile() -> None:
    image = tiles(RED)
    image[0, :45] = WHITE
    assert colour_stats(image).white_share[0] == pytest.approx(0.5)


def test_padding_pulls_the_mean_colour_towards_white() -> None:
    padded = tiles(RED)
    padded[0, :45] = WHITE
    full, half = colour_stats(tiles(RED)).mean_c[0], colour_stats(padded).mean_c[0]
    assert half < full


def test_mask_ignores_hidden_corners() -> None:
    image = tiles(WHITE)
    mask = hex_mask(78, 90)
    image[0][mask] = RED
    assert colour_stats(image).white_share[0] > 0.2  # corners count without mask
    assert colour_stats(image, mask).white_share[0] == 0.0


def test_summarise_counts_shares() -> None:
    half = tiles(RED)[0].copy()
    half[:45] = WHITE
    row = summarise(colour_stats(np.stack([*tiles(WHITE, RED, RED), half])))
    assert row["tiles"] == 4
    assert row["share_mostly_white"] == pytest.approx(0.25)  # 0.5 is not > 0.5
    assert row["median_white_share"] == pytest.approx(0.25)  # median of 0, 0, .5, 1
    assert 0.25 <= row["share_colourful"] <= 0.75


@pytest.mark.parametrize(
    ("images", "mask", "message"),
    [
        (np.zeros((90, 78, 3), np.uint8), None, "expected"),
        (np.zeros((1, 90, 78, 3), np.uint8), np.ones((10, 10), bool), "mask"),
        (np.zeros((1, 90, 78, 3), np.uint8), np.zeros((90, 78), bool), "no pixel"),
    ],
)
def test_bad_input_is_rejected(
    images: np.ndarray, mask: np.ndarray | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        colour_stats(images, mask)
