"""Everything the prototype app does, as plain functions (no UI code).

The marimo app (`apps/mosaic_app.py`) only wires controls to these functions,
so every step can be unit-tested and every default comes from the decision
log, not from the UI:

- tile collections: Manual and Automatic, both centre-cropped (D21, D36);
- still mosaics: mean CIELAB, 90 columns, no-repeat radius 2, reuse penalty
  0 (D25 to D28);
- morphs: 450 x 600 canvas (D29), border points and mean-shape triangles
  (D30, D31), 60 frames (D33), 120 columns with half-size tiles (D35).

Images are BGR ``uint8`` arrays throughout, as in the rest of the package.
"""

import csv
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from computer_vision.morph.animate import (
    change_rates,
    morph_sequence,
    mosaic_sequence,
    schedule,
    shrink_library,
    write_video,
)
from computer_vision.morph.figures import draw_triangles
from computer_vision.morph.pair import MorphPair, build_pair
from computer_vision.morph.points import Points, prepare_pair, read_points
from computer_vision.morph.triangulation import fold_overs
from computer_vision.mosaic.engine import build_mosaic
from computer_vision.mosaic.hexgrid import build_hex_mosaic
from computer_vision.mosaic.library import TileLibrary, load_library

Shape = Literal["rectangular", "hexagonal"]
MorphOutput = Literal["raw", "rectangular", "hexagonal"]

COLLECTIONS_DIR = Path("data/processed/tiles/collections")
COLLECTIONS = {  # label shown in the app -> folder (D21, D36)
    "Manual": "manual_keep000_w78h90",
    "Automatic": "auto_c0.58_keep000_w78h90",
}
PHOTO_DIR = Path("data/raw/photos")
PAIRS_CSV = Path("data/morph/pairs.csv")
MORPH_IMAGES = Path("data/interim/morph")
MORPH_POINTS = Path("data/morph")

MOSAIC_COLS = 90  # D27, D28
MORPH_COLS = 120  # D35
MORPH_TILE_SCALE = 2  # D35: 39 x 45 px tiles for video frames
MORPH_WIDTH, MORPH_ASPECT = 450, 0.75  # D29: the canvas of the sample pairs
MORPH_STICKINESS = 5.0  # D34: Delta E bonus for keeping a tile (make_morphs default)
PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".webp")


@lru_cache(maxsize=4)
def collection(label: str, tile_scale: int = 1) -> TileLibrary:
    """Load a tile collection by its app label, scaled down by ``tile_scale``.

    Cached, so switching back and forth in the app does not reload 1,200 PNGs.

    Raises
    ------
    KeyError
        If the label is not in `COLLECTIONS`.
    """
    library = load_library(COLLECTIONS_DIR / COLLECTIONS[label])
    return shrink_library(library, tile_scale)


def decode_image(data: bytes) -> NDArray[np.uint8]:
    """Decode uploaded image bytes (JPEG, PNG or WebP) to a BGR array.

    Raises
    ------
    ValueError
        If the bytes are not an image OpenCV can read (e.g. HEIC from an
        iPhone, which must be exported as JPEG first).
    """
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("cannot read this image; please upload JPEG, PNG or WebP")
    return np.asarray(image, dtype=np.uint8)


def sample_photos(photo_dir: Path = PHOTO_DIR) -> dict[str, Path]:
    """List the test photos used in the notebooks, by file name."""
    if not photo_dir.exists():
        return {}
    return {
        path.name: path
        for path in sorted(photo_dir.iterdir())
        if path.suffix.lower() in PHOTO_TYPES
    }


def read_photo(path: Path) -> NDArray[np.uint8]:
    """Read one photo from disk as BGR.

    Raises
    ------
    ValueError
        If the file cannot be read as an image.
    """
    return decode_image(path.read_bytes())


def sample_pairs(
    pairs_csv: Path = PAIRS_CSV,
    images_dir: Path = MORPH_IMAGES,
    points_dir: Path = MORPH_POINTS,
) -> list[str]:
    """Names of the morph pairs whose prepared images and points exist."""
    if not pairs_csv.exists():
        return []
    with pairs_csv.open(newline="", encoding="utf-8") as handle:
        names = [row["pair"] for row in csv.DictReader(handle)]
    return [
        name
        for name in names
        if (images_dir / name / "a.png").exists()
        and (images_dir / name / "b.png").exists()
        and (points_dir / name / "points.csv").exists()
    ]


@dataclass(frozen=True)
class PairInput:
    """Two images on one canvas and their hand-marked points (no border)."""

    name: str
    image_a: NDArray[np.uint8]
    image_b: NDArray[np.uint8]
    points_a: Points  # (N, 2), may be empty for an uploaded pair
    points_b: Points


def load_sample_pair(
    name: str, images_dir: Path = MORPH_IMAGES, points_dir: Path = MORPH_POINTS
) -> PairInput:
    """Read a prepared sample pair and its committed points."""
    a = read_photo(images_dir / name / "a.png")
    b = read_photo(images_dir / name / "b.png")
    points_a, points_b = read_points(points_dir / name / "points.csv")
    return PairInput(name, a, b, points_a, points_b)


def uploaded_pair(
    image_a: NDArray[np.uint8],
    image_b: NDArray[np.uint8],
    width: int = MORPH_WIDTH,
    aspect: float = MORPH_ASPECT,
) -> PairInput:
    """Centre-crop two uploaded photos to the sample canvas (D29), no points yet."""
    a, b = prepare_pair(image_a, image_b, width, aspect)
    empty = np.zeros((0, 2))
    return PairInput("upload", a, b, empty, empty.copy())


def with_added_points(pair: PairInput, added: list[list[float]]) -> PairInput:
    """Append user-clicked pairs ``[xa, ya, xb, yb]`` to a pair's points.

    Raises
    ------
    ValueError
        If an entry does not have four numbers.
    """
    if not added:
        return pair
    extra = np.asarray(added, dtype=np.float64)
    if extra.ndim != 2 or extra.shape[1] != 4:
        raise ValueError(f"added points must be [xa, ya, xb, yb], got {extra.shape}")
    return PairInput(
        pair.name,
        pair.image_a,
        pair.image_b,
        np.vstack([pair.points_a, extra[:, :2]]),
        np.vstack([pair.points_b, extra[:, 2:]]),
    )


@dataclass(frozen=True)
class TriangleCheck:
    """The triangulation of a pair and its fold-overs (D31)."""

    pair: MorphPair
    folds: NDArray[np.bool_]  # (M,) True where a triangle flips during the morph
    picture: NDArray[np.uint8]  # A and B side by side, fold-overs in red


def check_triangles(pair: PairInput) -> TriangleCheck:
    """Triangulate the pair (border points, mean shape) and find fold-overs.

    Raises
    ------
    ValueError
        If there are fewer than three points or a point is outside the canvas.
    """
    morph = build_pair(
        pair.name, pair.image_a, pair.image_b, pair.points_a, pair.points_b
    )
    folds = fold_overs(morph.points_a, morph.points_b, morph.triangles)
    sides = [
        draw_triangles(image, points, morph.triangles, folds, morph.n_marked)
        for image, points in (
            (morph.image_a, morph.points_a),
            (morph.image_b, morph.points_b),
        )
    ]
    gap = np.full((morph.image_a.shape[0], 8, 3), 255, np.uint8)
    return TriangleCheck(morph, folds, np.hstack([sides[0], gap, sides[1]]))


@dataclass(frozen=True)
class MosaicOutput:
    """A finished still mosaic and the numbers shown under it."""

    image: NDArray[np.uint8]
    ssim: float
    delta_e: float
    distinct: int
    max_uses: int
    cells: int


def make_mosaic(
    photo: NDArray[np.uint8],
    library: TileLibrary,
    shape: Shape = "rectangular",
    n_cols: int = MOSAIC_COLS,
    repeat_radius: int = 2,
    reuse_penalty: float = 0.0,
) -> MosaicOutput:
    """Build one still mosaic with the Task 1 or Task 2 engine.

    Raises
    ------
    ValueError
        If ``shape`` is unknown (or a setting is rejected by the engine).
    """
    if shape == "rectangular":
        result = build_mosaic(
            photo,
            library,
            n_cols=n_cols,
            repeat_radius=repeat_radius,
            reuse_penalty=reuse_penalty,
        )
        cells = result.index_map.size
    elif shape == "hexagonal":
        result = build_hex_mosaic(
            photo,
            library,
            n_cols=n_cols,
            repeat_radius=repeat_radius,
            reuse_penalty=reuse_penalty,
        )
        cells = len(result.chosen)
    else:
        raise ValueError(f"shape must be 'rectangular' or 'hexagonal', got {shape!r}")
    return MosaicOutput(
        image=result.image,
        ssim=result.scores.ssim,
        delta_e=result.scores.delta_e,
        distinct=result.usage.distinct,
        max_uses=result.usage.max_uses,
        cells=cells,
    )


@dataclass(frozen=True)
class MorphOutputFrames:
    """A finished morph animation and its numbers."""

    frames: list[NDArray[np.uint8]]
    output: MorphOutput
    fold_overs: int
    mean_change_rate: float | None  # share of tiles changing per frame; None if raw
    mean_delta_e: float | None  # colour error of the mosaic frames vs plain frames


def make_morph(
    pair: PairInput,
    output: MorphOutput = "rectangular",
    library: TileLibrary | None = None,
    n_cols: int = MORPH_COLS,
    stickiness: float = 0.0,
    n_frames: int = 60,
    repeat_radius: int = 2,
    reuse_penalty: float = 0.0,
    on_frame: Callable[[int], None] | None = None,
) -> MorphOutputFrames:
    """Render the plain morph and, unless ``output="raw"``, its mosaic frames.

    Parameters
    ----------
    pair : PairInput
        Images and marked points (at least three).
    output : {"raw", "rectangular", "hexagonal"}, optional
        Plain morph, or every frame as a rectangular or hexagonal mosaic.
    library : TileLibrary or None, optional
        Tiles for the mosaic frames, usually ``collection(label,
        MORPH_TILE_SCALE)``; not needed for ``"raw"``.
    n_cols, stickiness, n_frames, repeat_radius, reuse_penalty
        See `mosaic_sequence` and `schedule`.
    on_frame : Callable[[int], None] or None, optional
        Progress callback, called once per finished frame (plain frames first,
        then mosaic frames).

    Raises
    ------
    ValueError
        If a mosaic output has no library, or the points are not usable.
    """
    if output not in ("raw", "rectangular", "hexagonal"):
        raise ValueError(f"unknown output {output!r}")
    if output != "raw" and library is None:
        raise ValueError("a mosaic output needs a tile library")
    check = check_triangles(pair)
    morph = check.pair
    times = schedule(n_frames)
    plain = morph_sequence(
        morph.image_a, morph.image_b, morph.points_a, morph.points_b,
        morph.triangles, times,
    )  # fmt: skip
    if on_frame is not None:
        for k in range(len(plain)):
            on_frame(k)
    folds = int(check.folds.sum())
    if output == "raw" or library is None:
        return MorphOutputFrames(plain, output, folds, None, None)
    results = mosaic_sequence(
        plain,
        library,
        n_cols=n_cols,
        stickiness=stickiness,
        repeat_radius=repeat_radius,
        reuse_penalty=reuse_penalty,
        shape=output,
        on_frame=on_frame,
    )
    return MorphOutputFrames(
        frames=[r.image for r in results],
        output=output,
        fold_overs=folds,
        mean_change_rate=float(change_rates(results).mean()),
        mean_delta_e=float(np.mean([r.scores.delta_e for r in results])),
    )


def preview(image: NDArray[np.uint8], width: int = 900) -> NDArray[np.uint8]:
    """Shrink an image to at most ``width`` pixels wide for display."""
    if image.shape[1] <= width:
        return image
    height = round(image.shape[0] * width / image.shape[1])
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return np.asarray(small, dtype=np.uint8)


def jpeg_bytes(image: NDArray[np.uint8], quality: int = 92) -> bytes:
    """Encode a BGR image as JPEG bytes (for display and download).

    Raises
    ------
    ValueError
        If OpenCV cannot encode the image.
    """
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def gif_bytes(
    frames: list[NDArray[np.uint8]], fps: float = 12.0, width: int = 600, hold: int = 6
) -> bytes:
    """Encode frames as a looping GIF; first and last frame shown ``hold`` x longer.

    Same settings as `make_morphs.py` (12 fps, 600 px, hold 6).
    """
    images = [
        Image.fromarray(cv2.cvtColor(preview(frame, width), cv2.COLOR_BGR2RGB))
        for frame in frames
    ]
    step = round(1000 / fps)
    durations = [step] * len(images)
    durations[0] = durations[-1] = step * hold
    buffer = BytesIO()
    images[0].save(
        buffer,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
    )
    return buffer.getvalue()


def mp4_bytes(
    frames: list[NDArray[np.uint8]], fps: float = 12.0, width: int = 2160
) -> bytes:
    """Encode frames as an MP4 video (via a temporary file, as OpenCV needs one)."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "morph.mp4"
        write_video(frames, path, fps, width)
        return path.read_bytes()
