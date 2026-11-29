"""Turn a morph into an animation of photomosaics (Task 3).

1. `schedule` gives the times t of the frames (at most 60, both end images
   included).
2. `morph_sequence` renders the plain morph frame at every t.
3. `mosaic_sequence` turns every frame into a rectangular photomosaic with the
   Task 1 engine. Each frame can pass its tile choice on to the next one
   (``stickiness``), so tiles do not flicker while the picture barely changes.
4. `write_video` and `write_gif` save the frames.

Rendering size: the Task 1 tiles are 78 x 90 pixels, so a 90-column mosaic is
7,020 pixels wide, far more than a video can show. `shrink_library` scales
the tiles down by a whole factor before matching (area interpolation, so
each tile keeps its mean colour up to rounding); at factor 3 the tiles are
26 x 30 and a frame is 2,340 pixels wide, with the same grid and practically
the same tile choices.
"""

import itertools
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from computer_vision.morph.warp import course_morph_frame, morph_frame
from computer_vision.mosaic.engine import MosaicResult, build_mosaic
from computer_vision.mosaic.library import TileLibrary
from computer_vision.mosaic.matching import change_rate

Easing = Literal["linear", "smoothstep"]
Method = Literal["backward", "course"]
MAX_FRAMES = 60  # limit set by the brief


def schedule(
    n_frames: int = MAX_FRAMES, easing: Easing = "linear"
) -> NDArray[np.float64]:
    """Return the morph times of ``n_frames`` frames, from 0 (A) to 1 (B).

    ``"linear"`` spaces them evenly, ``t_k = k / (n - 1)``. ``"smoothstep"``
    uses ``3 s^2 - 2 s^3`` of the even spacing: slow at both ends, faster in
    the middle, so the recognisable end images stay on screen a little longer.

    Raises
    ------
    ValueError
        If ``n_frames`` is below 2 or above the brief's limit of 60.
    """
    if not 2 <= n_frames <= MAX_FRAMES:
        raise ValueError(f"need 2 to {MAX_FRAMES} frames, got {n_frames}")
    s = np.linspace(0.0, 1.0, n_frames)
    if easing == "linear":
        return s
    if easing == "smoothstep":
        return 3 * s**2 - 2 * s**3
    raise ValueError(f"unknown easing {easing!r}")


def shrink_library(library: TileLibrary, factor: int) -> TileLibrary:
    """Scale every tile down by a whole factor (area interpolation).

    Raises
    ------
    ValueError
        If the factor does not divide both tile sides.
    """
    tile_w, tile_h = library.tile_size
    if factor < 1 or tile_w % factor or tile_h % factor:
        raise ValueError(f"factor {factor} does not divide {tile_w} x {tile_h} tiles")
    if factor == 1:
        return library
    size = (tile_w // factor, tile_h // factor)
    small = np.stack(
        [
            cv2.resize(tile, size, interpolation=cv2.INTER_AREA)
            for tile in library.images
        ]
    )
    return TileLibrary(
        library.name, library.tile_ids, np.asarray(small, dtype=np.uint8)
    )


def morph_sequence(
    image_a: NDArray[np.uint8],
    image_b: NDArray[np.uint8],
    points_a: NDArray[np.float64],
    points_b: NDArray[np.float64],
    triangles: NDArray[np.intp],
    times: Iterable[float],
    method: Method = "backward",
) -> list[NDArray[np.uint8]]:
    """Render the plain morph frame at every time in ``times``."""
    render: Callable[..., NDArray[np.uint8]] = (
        morph_frame if method == "backward" else course_morph_frame
    )
    return [
        render(image_a, image_b, points_a, points_b, triangles, float(t)) for t in times
    ]


def mosaic_sequence(
    frames: Sequence[NDArray[np.uint8]],
    library: TileLibrary,
    n_cols: int = 90,
    stickiness: float = 0.0,
    descriptor: str = "mean_lab",
    repeat_radius: int = 2,
    reuse_penalty: float = 0.0,
) -> list[MosaicResult]:
    """Turn every frame into a photomosaic, frame by frame.

    Parameters
    ----------
    frames : Sequence[NDArray[np.uint8]]
        Plain morph frames, all of one size.
    library : TileLibrary
        Tiles to build from (usually `shrink_library` of a collection).
    n_cols : int, optional
        Tiles per row, the same for every frame (default 90, D27).
    stickiness : float, optional
        Bonus in Delta E for keeping a cell's tile from the previous frame;
        0 builds every frame independently.
    descriptor, repeat_radius, reuse_penalty
        Matching settings of `build_mosaic`; the defaults are the locked Task 1
        settings (D25, D26).

    Returns
    -------
    list[MosaicResult]
        One result per frame.
    """
    results: list[MosaicResult] = []
    previous = None
    for frame in frames:
        result = build_mosaic(
            frame,
            library,
            n_cols=n_cols,
            previous=previous,
            stickiness=stickiness,
            descriptor=descriptor,
            repeat_radius=repeat_radius,
            reuse_penalty=reuse_penalty,
        )
        results.append(result)
        previous = result.index_map
    return results


def change_rates(results: Sequence[MosaicResult]) -> NDArray[np.float64]:
    """Share of cells that change tile between consecutive frames, shape (n - 1,)."""
    return np.array(
        [change_rate(a.index_map, b.index_map) for a, b in itertools.pairwise(results)]
    )


def fit_width(image: NDArray[np.uint8], width: int) -> NDArray[np.uint8]:
    """Scale an image to a given width, keeping its aspect ratio (area filter)."""
    height = max(1, round(image.shape[0] * width / image.shape[1]))
    if width == image.shape[1]:
        return image
    interpolation = cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_CUBIC
    resized = cv2.resize(image, (width, height), interpolation=interpolation)
    return np.asarray(resized, dtype=np.uint8)


def write_video(
    frames: Sequence[NDArray[np.uint8]], path: str | Path, fps: float, width: int
) -> None:
    """Save BGR frames as an MP4 video (MPEG-4 codec), scaled to ``width``.

    Width and height are rounded down to even numbers, which most players need.
    """
    first = fit_width(frames[0], width)
    size = (first.shape[1] // 2 * 2, first.shape[0] // 2 * 2)
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise OSError(f"cannot open a video writer for {path}")
    try:
        for frame in frames:
            writer.write(
                np.ascontiguousarray(fit_width(frame, width)[: size[1], : size[0]])
            )
    finally:
        writer.release()


def write_gif(
    frames: Sequence[NDArray[np.uint8]],
    path: str | Path,
    fps: float,
    width: int,
    hold: int = 1,
) -> None:
    """Save BGR frames as a looping GIF, scaled to ``width``.

    ``hold`` shows the first and last frame that many times longer, so the two
    real photos can be recognised; no extra frames are made.
    """
    images = [
        Image.fromarray(cv2.cvtColor(fit_width(frame, width), cv2.COLOR_BGR2RGB))
        for frame in frames
    ]
    step = round(1000 / fps)
    durations = [step] * len(images)
    durations[0] = durations[-1] = step * hold
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=durations, loop=0
    )
