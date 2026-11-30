from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from computer_vision.morph.animate import (
    change_rates,
    mosaic_sequence,
    schedule,
    shrink_library,
    write_gif,
    write_video,
)
from computer_vision.mosaic.library import TileLibrary


def grey_library(n: int = 40, w: int = 6, h: int = 9) -> TileLibrary:
    rng = np.random.default_rng(0)
    levels = np.linspace(0, 255, n)
    images = np.stack(
        [np.clip(rng.normal(v, 6, (h, w, 3)), 0, 255).astype(np.uint8) for v in levels]
    )
    return TileLibrary("grey", tuple(f"t{i:02d}" for i in range(n)), images)


def test_schedule_has_both_ends_and_respects_the_limit() -> None:
    linear = schedule(60)
    assert linear[0] == 0
    assert linear[-1] == 1
    assert len(linear) == 60
    assert np.allclose(np.diff(linear), 1 / 59)
    eased = schedule(60, "smoothstep")
    assert eased[0] == 0
    assert eased[-1] == 1
    assert np.diff(eased)[0] < np.diff(linear)[0] < np.diff(eased)[29]
    with pytest.raises(ValueError, match="frames"):
        schedule(61)


def test_shrink_library_keeps_mean_colours() -> None:
    library = grey_library(w=6, h=9)
    small = shrink_library(library, 3)
    assert small.tile_size == (2, 3)
    big_means = library.images.mean(axis=(1, 2))
    small_means = small.images.mean(axis=(1, 2))
    assert np.abs(big_means - small_means).max() < 1.0
    with pytest.raises(ValueError, match="divide"):
        shrink_library(library, 4)


def slow_fade(n: int = 12) -> list[np.ndarray]:
    # a horizontal ramp that brightens very slowly: ideal for flicker
    ramp = np.tile(np.linspace(40, 200, 120), (60, 1))
    return [
        np.repeat((ramp + k * 0.5)[..., None], 3, axis=2).astype(np.uint8)
        for k in range(n)
    ]


def test_stickiness_reduces_flicker() -> None:
    frames = slow_fade()
    library = grey_library()
    loose = change_rates(mosaic_sequence(frames, library, n_cols=20, stickiness=0))
    sticky = change_rates(mosaic_sequence(frames, library, n_cols=20, stickiness=5))
    assert sticky.mean() < loose.mean()
    assert len(loose) == len(frames) - 1


def test_writers_produce_playable_files(tmp_path: Path) -> None:
    frames = slow_fade(4)
    gif = tmp_path / "a.gif"
    write_gif(frames, gif, fps=10, width=60, hold=3)
    with Image.open(gif) as image:
        assert getattr(image, "n_frames", 1) == 4
        assert image.size == (60, 30)
    mp4 = tmp_path / "a.mp4"
    write_video(frames, mp4, fps=10, width=60)
    capture = cv2.VideoCapture(str(mp4))
    count = 0
    while capture.read()[0]:
        count += 1
    capture.release()
    assert count == 4


def test_hexagonal_frames_flicker_less_with_stickiness() -> None:
    frames = slow_fade()
    library = grey_library(w=26, h=30)
    seen: list[int] = []
    loose = mosaic_sequence(
        frames, library, n_cols=8, shape="hexagonal", on_frame=seen.append
    )
    sticky = mosaic_sequence(frames, library, n_cols=8, stickiness=5, shape="hexagonal")
    assert seen == list(range(len(frames)))
    assert change_rates(sticky).mean() < change_rates(loose).mean()
    assert loose[0].image.shape == (60 * 8 * 26 // 120, 8 * 26, 3)


def test_unknown_shape_is_rejected() -> None:
    with pytest.raises(ValueError, match="shape"):
        mosaic_sequence(slow_fade(2), grey_library(), shape="round")  # ty: ignore[invalid-argument-type]
