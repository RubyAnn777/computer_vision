r"""Render the Task 3 morphing animations as plain morphs and photomosaics (D29 to D34).

For every pair (``data/morph/pairs.csv``) and every tile collection given:

1. load the prepared images and the hand-marked points, add the border
   points, triangulate the mean shape (`load_pair`);
2. check the triangulation (fold-overs) and measure the ghosting risk
   (`alignment_error` at t = 0.5);
3. render the plain morph at 60 times t (`schedule`, `morph_sequence`);
4. turn every frame into a 120-column photomosaic (D35) with the Task 1
   settings, rectangular or hexagonal (``--shape``, D28), optionally keeping
   tiles from frame to frame (``--stickiness``);
5. write videos, GIFs, a frame strip, the triangulation picture and the
   numbers.

Output, in ``outputs/morph/<pair>/``:

- ``triangles.png``: the triangulation on A and B (fold-overs in red);
- ``plain.mp4``, ``plain.gif``, ``plain_strip.jpg``: the morph without tiles;
- ``<collection>_s<stickiness>/`` (``..._hex/`` for hexagons): ``mosaic.mp4``,
  ``mosaic.gif``, ``mosaic_strip.jpg``, ``metrics.csv`` (one row per frame: t, share of
  cells that changed tile, SSIM and Delta E against the plain frame, distinct
  tiles) and ``summary.json`` (settings, fold-overs, alignment error, means).

The videos are meant for Google Drive (the brief allows a link); ``outputs/``
is not in git.

Usage::

    uv run python scripts/make_morphs.py --stickiness 2
    uv run python scripts/make_morphs.py --pair man_dog --collection ... --stickiness 3
    uv run python scripts/make_morphs.py --shape hexagonal --stickiness 2

Without ``--collection`` both final collections are rendered (D21, D36):
``manual_keep000_w78h90`` and ``auto_c0.58_keep000_w78h90``.
"""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from computer_vision.morph.animate import (
    FrameMosaic,
    change_rates,
    morph_sequence,
    mosaic_sequence,
    schedule,
    shrink_library,
    write_gif,
    write_video,
)
from computer_vision.morph.figures import draw_triangles, frame_strip
from computer_vision.morph.pair import MorphPair, load_pair
from computer_vision.morph.triangulation import fold_overs
from computer_vision.morph.warp import alignment_error
from computer_vision.mosaic.engine import MosaicResult
from computer_vision.mosaic.library import TileLibrary, load_library

PAIRS = Path("data/morph/pairs.csv")
COLLECTIONS = Path("data/processed/tiles/collections")
DEFAULT_COLLECTIONS = (  # the final collections (D21, D36)
    COLLECTIONS / "manual_keep000_w78h90",
    COLLECTIONS / "auto_c0.58_keep000_w78h90",
)
OUT = Path("outputs/morph")


def parse_args() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pair", action="append", help="pair name (default: all)")
    parser.add_argument(
        "--collection",
        action="append",
        type=Path,
        default=[],
        help="tile folder (default: the two final collections)",
    )
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--easing", choices=["linear", "smoothstep"], default="linear")
    parser.add_argument("--cols", type=int, default=120)
    parser.add_argument("--stickiness", type=float, default=5.0)
    parser.add_argument("--tile-scale", type=int, default=2)
    parser.add_argument(
        "--shape",
        choices=["rectangular", "hexagonal"],
        default="rectangular",
        help="mosaic grid of every frame (hexagonal: D28 honeycomb)",
    )
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--hold", type=int, default=6, help="GIF: end frames x longer")
    parser.add_argument("--video-width", type=int, default=2160)
    parser.add_argument("--gif-width", type=int, default=600)
    return parser.parse_args()


def git_commit() -> str:
    """Return the checked-out commit, or "unknown" outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out.stdout.strip()


def render_plain(pair: MorphPair, times: np.ndarray, args: argparse.Namespace) -> dict:
    """Check the triangulation, render the plain morph and save its files."""
    out = OUT / pair.name
    out.mkdir(parents=True, exist_ok=True)
    folds = fold_overs(pair.points_a, pair.points_b, pair.triangles)
    sides = [
        draw_triangles(image, points, pair.triangles, folds, pair.n_marked)
        for image, points in (
            (pair.image_a, pair.points_a),
            (pair.image_b, pair.points_b),
        )
    ]
    cv2.imwrite(str(out / "triangles.png"), np.concatenate(sides, axis=1))
    points = (pair.points_a, pair.points_b, pair.triangles)
    ghosting = alignment_error(pair.image_a, pair.image_b, *points)
    frames = morph_sequence(pair.image_a, pair.image_b, *points, times)
    write_video(frames, out / "plain.mp4", args.fps, args.video_width)
    write_gif(frames, out / "plain.gif", args.fps, args.gif_width, args.hold)
    cv2.imwrite(str(out / "plain_strip.jpg"), frame_strip(frames))
    print(
        f"{pair.name}: {pair.n_marked} points, {len(pair.triangles)} triangles, "
        f"{int(folds.sum())} fold-overs, alignment error {ghosting:.1f}"
    )
    return {
        "frames": frames,
        "fold_overs": int(folds.sum()),
        "alignment_error_t05": round(ghosting, 3),
    }


def write_metrics(path: Path, times: np.ndarray, results: list[FrameMosaic]) -> None:
    """Write one row per frame: time, tile changes, likeness, distinct tiles."""
    changes = [None, *change_rates(results).tolist()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "t", "change_rate", "ssim", "delta_e", "distinct"])
        for k, result in enumerate(results):
            change = changes[k]
            writer.writerow(
                [
                    k,
                    f"{times[k]:.4f}",
                    "" if change is None else f"{change:.4f}",
                    f"{result.scores.ssim:.4f}",
                    f"{result.scores.delta_e:.3f}",
                    result.usage.distinct,
                ]
            )


def render_mosaic(
    pair: MorphPair,
    plain: dict,
    library: TileLibrary,
    times: np.ndarray,
    args: argparse.Namespace,
) -> None:
    """Turn every plain frame into a photomosaic and save files and numbers."""
    started = time.perf_counter()
    results = mosaic_sequence(
        plain["frames"], library, args.cols, args.stickiness, shape=args.shape
    )
    mosaics = [result.image for result in results]
    hexagonal = "_hex" if args.shape == "hexagonal" else ""
    run = OUT / pair.name / f"{library.name}_s{args.stickiness:g}{hexagonal}"
    run.mkdir(exist_ok=True)
    write_video(mosaics, run / "mosaic.mp4", args.fps, args.video_width)
    write_gif(mosaics, run / "mosaic.gif", args.fps, args.gif_width, args.hold)
    cv2.imwrite(str(run / "mosaic_strip.jpg"), frame_strip(mosaics))
    write_metrics(run / "metrics.csv", times, results)
    first = results[0]
    summary = {
        "pair": pair.name,
        "collection": library.name,
        "commit": git_commit(),
        "marked_points": pair.n_marked,
        "triangles": len(pair.triangles),
        "fold_overs": plain["fold_overs"],
        "alignment_error_t05": plain["alignment_error_t05"],
        "frames": len(times),
        "easing": args.easing,
        "shape": args.shape,
        "grid": list(first.grid) if isinstance(first, MosaicResult) else None,
        "tile_scale": args.tile_scale,
        "descriptor": first.descriptor,
        "repeat_radius": first.repeat_radius,
        "reuse_penalty": first.reuse_penalty,
        "stickiness": args.stickiness,
        "mean_change_rate": round(float(change_rates(results).mean()), 4),
        "mean_ssim": round(float(np.mean([r.scores.ssim for r in results])), 4),
        "mean_delta_e": round(float(np.mean([r.scores.delta_e for r in results])), 3),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"  {library.name}: change rate {summary['mean_change_rate']:.3f}, "
        f"SSIM {summary['mean_ssim']:.3f}, Delta E {summary['mean_delta_e']:.2f}, "
        f"{summary['seconds']} s"
    )


def main() -> None:
    """Render every requested pair with every requested collection."""
    args = parse_args()
    with PAIRS.open(newline="", encoding="utf-8") as handle:
        names = args.pair or [row["pair"] for row in csv.DictReader(handle)]
    times = schedule(args.frames, args.easing)
    libraries = [
        shrink_library(load_library(folder), args.tile_scale)
        for folder in args.collection or DEFAULT_COLLECTIONS
    ]
    for name in names:
        pair = load_pair(name)
        plain = render_plain(pair, times, args)
        for library in libraries:
            render_mosaic(pair, plain, library, times, args)


if __name__ == "__main__":
    main()
