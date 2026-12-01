import marimo

__generated_with = "0.25.2"
app = marimo.App(width="full", app_title="Morphing decisions")


@app.cell
def _():
    import base64
    import csv
    import json
    import time
    from pathlib import Path

    import cv2
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from computer_vision.morph.animate import schedule
    from computer_vision.morph.figures import draw_triangles, frame_strip
    from computer_vision.morph.pair import load_pair
    from computer_vision.morph.triangulation import fold_overs, min_angles
    from computer_vision.morph.warp import (
        alignment_error,
        course_morph_frame,
        morph_frame,
    )

    def data_url(image):
        """Encode a BGR image as an inline PNG, so marimo keeps no temp file."""
        _, buf = cv2.imencode(".png", image)
        return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()

    def show(image, width=None):
        """Display a BGR image inline."""
        return mo.image(data_url(image), width=width)

    return (
        Path,
        alignment_error,
        course_morph_frame,
        csv,
        cv2,
        draw_triangles,
        fold_overs,
        frame_strip,
        json,
        load_pair,
        min_angles,
        mo,
        morph_frame,
        np,
        plt,
        schedule,
        show,
        time,
    )


@app.cell
def _(mo):
    mo.md("""
    # Morphing decisions (Task 3)

    The method is the Session 3 in-class notebook: corresponding points marked
    by hand, one Delaunay triangulation shared by both photos, one affine map
    per triangle (the lecture's T = T2 · inv(T1)), and a cross-dissolve of the
    two warped photos. Each section below puts the course version next to the
    version we use and shows the reason for the change with a picture and a
    number (decisions D30 to D34).

    Before running: `scripts/prepare_morph_pairs.py` (common canvas per pair),
    points marked with `tools/point_tool.html` and saved as
    `data/morph/<pair>/points.csv`, and for section 4
    `scripts/make_morphs.py` with the stickiness values to compare.
    """)
    return


@app.cell
def _(Path, csv):
    PAIRS_CSV = Path("data/morph/pairs.csv")
    OUT = Path("outputs/morph")
    with PAIRS_CSV.open(newline="", encoding="utf-8") as _fh:
        pair_rows = {row["pair"]: row for row in csv.DictReader(_fh)}
    ready = [
        name for name in pair_rows if Path(f"data/morph/{name}/points.csv").exists()
    ]
    return OUT, pair_rows, ready


@app.cell
def _(mo, ready):
    mo.stop(
        not ready,
        mo.callout(
            mo.md("No pair has a `points.csv` yet. Mark points with the point tool."),
            kind="warn",
        ),
    )
    pair_pick = mo.ui.dropdown(ready, value=ready[0], label="Pair")
    t_pick = mo.ui.slider(
        0, 1, step=0.05, value=0.5, label="Morph time t", show_value=True
    )
    mo.hstack([pair_pick, t_pick], justify="start", gap=3)
    return pair_pick, t_pick


@app.cell
def _(load_pair, pair_pick):
    ours = load_pair(pair_pick.value, triangulation="mean", border=True)
    course = load_pair(pair_pick.value, triangulation="course", border=False)
    return course, ours


@app.cell
def _(mo):
    mo.md("""
    ## 1. Which triangles? (D30, D31)

    **Course:** Delaunay on photo A's points only, and no points on the image
    border. **Ours:** Delaunay on the *mean* of the two point sets (the shape
    halfway between A and B), plus the 4 corners and 4 edge midpoints.

    Delaunay makes the smallest angle as large as possible, but only for the
    points it sees. Triangles built on A can become thin or flip over in B. A
    *fold-over* (red) is a triangle whose corners pass through a line during
    the morph; there the image tears. Without border points, everything outside
    the marked points has no triangle and stays black.
    """)
    return


@app.cell
def _(course, draw_triangles, fold_overs, min_angles, mo, np, ours, show):
    def _panel(pair, title):
        folds = fold_overs(pair.points_a, pair.points_b, pair.triangles)
        sides = [
            draw_triangles(img, pts, pair.triangles, folds, pair.n_marked)
            for img, pts in (
                (pair.image_a, pair.points_a),
                (pair.image_b, pair.points_b),
            )
        ]
        angle_a = min_angles(pair.points_a, pair.triangles).min()
        angle_b = min_angles(pair.points_b, pair.triangles).min()
        stats = (
            f"**{title}**: {len(pair.triangles)} triangles, "
            f"**{int(folds.sum())} fold-overs**, smallest angle "
            f"{angle_a:.1f}° in A and {angle_b:.1f}° in B"
        )
        return mo.vstack([mo.md(stats), show(np.concatenate(sides, axis=1), width=900)])

    mo.vstack([_panel(course, "Course"), _panel(ours, "Ours")])
    return


@app.cell
def _(mo):
    mo.md("""
    ## 2. How to warp? (D32)

    Both versions use the same affine map per triangle. **Course:** each
    triangle is warped inside its bounding box with `cv2.warpAffine` and pasted
    through an antialiased mask with whole-pixel corners, one triangle after
    the other, truncated to whole grey levels. **Ours:** every output pixel
    finds the one triangle that contains it and pulls its colour back through
    that triangle's inverse map; all triangles go into one `cv2.remap`.

    Expect the difference to be small: the big visible change from the course
    comes from the border points (section 1), not from the warp. Ours is kept
    because it is exact by construction and testable against scikit-image.

    Left to right: course (as in class), course pasting on our triangles (so
    only the warp differs), ours, and the difference between the middle two,
    amplified 8 times (black means identical).
    """)
    return


@app.cell
def _(course, course_morph_frame, morph_frame, mo, np, ours, show, t_pick, time):
    _t = t_pick.value
    _start = time.perf_counter()
    as_in_class = course_morph_frame(
        course.image_a,
        course.image_b,
        course.points_a,
        course.points_b,
        course.triangles,
        _t,
    )
    course_ours = course_morph_frame(
        ours.image_a, ours.image_b, ours.points_a, ours.points_b, ours.triangles, _t
    )
    _course_s = time.perf_counter() - _start
    _start = time.perf_counter()
    backward = morph_frame(
        ours.image_a, ours.image_b, ours.points_a, ours.points_b, ours.triangles, _t
    )
    _ours_s = time.perf_counter() - _start
    _diff = np.abs(course_ours.astype(int) - backward.astype(int))
    _amplified = np.clip(_diff * 8, 0, 255).astype(np.uint8)
    _changed = (_diff.max(axis=2) > 2).mean()
    mo.vstack(
        [
            show(
                np.concatenate([as_in_class, course_ours, backward, _amplified], axis=1)
            ),
            mo.md(
                f"Mean difference {_diff.mean():.2f} grey levels; "
                f"{_changed:.1%} of pixels differ by more than 2 levels. "
                f"Time: course {_course_s * 1000 / 2:.0f} ms per frame, ours "
                f"{_ours_s * 1000:.0f} ms."
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 3. Timing of the frames (D33)

    60 frames, both photos included. **Linear:** t = k / 59, evenly spaced.
    **Smoothstep:** 3s² − 2s³ of the even spacing, slow at both ends, so the
    real photos stay recognisable a little longer. The GIFs also hold the
    first and last frame longer without extra frames. The ghosting score is
    the colour difference (CIEDE2000) between warped A and warped B at t = 0.5:
    high where the points line up different things, which then show through
    each other in the blend.
    """)
    return


@app.cell
def _(alignment_error, frame_strip, mo, morph_frame, np, ours, schedule, show):
    def _strip(easing):
        times = schedule(60, easing)
        picks = times[np.linspace(0, 59, 7).round().astype(int)]
        frames = [
            morph_frame(
                ours.image_a,
                ours.image_b,
                ours.points_a,
                ours.points_b,
                ours.triangles,
                t,
            )
            for t in picks
        ]
        return frame_strip(frames, n=7, height=200), picks

    _lin, _lin_t = _strip("linear")
    _ease, _ease_t = _strip("smoothstep")
    _ghost = alignment_error(
        ours.image_a, ours.image_b, ours.points_a, ours.points_b, ours.triangles
    )
    mo.vstack(
        [
            mo.md(f"**Linear**, t = {', '.join(f'{t:.2f}' for t in _lin_t)}"),
            show(_lin),
            mo.md(f"**Smoothstep**, t = {', '.join(f'{t:.2f}' for t in _ease_t)}"),
            show(_ease),
            mo.md(f"Ghosting score at t = 0.5: **{_ghost:.1f}** (CIEDE2000)"),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 4. Flicker: one mosaic per frame (D34)

    Every frame becomes a 90-column photomosaic with the Task 1 settings. Built
    independently, neighbouring frames often pick different but nearly equal
    tiles for the same cell, so the animation flickers even where the picture
    barely changes. **Stickiness** gives the tile a cell had in the previous
    frame a bonus of that many Delta E units: a cell switches only when a new
    tile is clearly better. The cost is colour lag: with a large bonus, cells
    keep an old tile while the picture changes under them.

    The numbers come from `scripts/make_morphs.py` runs (one per stickiness
    value); this section only reads their output.
    """)
    return


@app.cell
def _(OUT, csv, json, pair_pick):
    runs = []
    for _summary in sorted((OUT / pair_pick.value).glob("*/summary.json")):
        _info = json.loads(_summary.read_text())
        with (_summary.parent / "metrics.csv").open(
            newline="", encoding="utf-8"
        ) as _fh:
            _info["metrics"] = list(csv.DictReader(_fh))
        _info["folder"] = _summary.parent
        runs.append(_info)
    return (runs,)


@app.cell
def _(mo, plt, runs):
    mo.stop(
        not runs,
        mo.callout(mo.md("No `make_morphs.py` output for this pair yet."), kind="warn"),
    )
    _fig, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for _run in runs:
        _label = f"{_run['collection']}, stickiness {_run['stickiness']:g}"
        _rows = _run["metrics"][1:]
        _ax1.plot(
            [float(r["t"]) for r in _rows],
            [float(r["change_rate"]) for r in _rows],
            label=_label,
        )
        _ax2.scatter(_run["mean_delta_e"], _run["mean_change_rate"], s=40)
        _ax2.annotate(
            f"{_run['stickiness']:g}", (_run["mean_delta_e"], _run["mean_change_rate"])
        )
    _ax1.set(
        xlabel="morph time t", ylabel="share of cells that change tile", ylim=(0, 1)
    )
    _ax1.legend(fontsize=7)
    _ax2.set(
        xlabel="mean Delta E to the plain morph (lower is better)",
        ylabel="mean share of cells changing (lower is calmer)",
        title="Trade-off, labelled by stickiness",
    )
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo, runs):
    _rows = [
        {
            "collection": r["collection"],
            "stickiness": r["stickiness"],
            "change rate": r["mean_change_rate"],
            "SSIM": r["mean_ssim"],
            "Delta E": r["mean_delta_e"],
            "fold-overs": r["fold_overs"],
            "ghosting": r["alignment_error_t05"],
            "seconds": r["seconds"],
        }
        for r in runs
    ]
    mo.ui.table(_rows, selection=None)
    return


@app.cell
def _(mo, runs):
    run_pick = mo.ui.dropdown(
        {
            f"{r['collection']}, stickiness {r['stickiness']:g}": i
            for i, r in enumerate(runs)
        },
        value=next(
            iter(f"{r['collection']}, stickiness {r['stickiness']:g}" for r in runs)
        ),
        label="Close-up of run",
    )
    frame_pick = mo.ui.slider(1, 59, value=30, label="Frame", show_value=True)
    mo.hstack([run_pick, frame_pick], justify="start", gap=3)
    return frame_pick, run_pick


@app.cell
def _(cv2, frame_pick, mo, np, runs, run_pick, show):
    _run = runs[run_pick.value]
    _capture = cv2.VideoCapture(str(_run["folder"] / "mosaic.mp4"))
    _capture.set(cv2.CAP_PROP_POS_FRAMES, frame_pick.value - 1)
    _ok1, _before = _capture.read()
    _ok2, _after = _capture.read()
    _capture.release()
    mo.stop(not (_ok1 and _ok2), mo.md("Could not read the video frames."))
    _h, _w = _before.shape[:2]
    _crop = np.s_[_h // 3 : _h // 3 + _h // 4, _w // 3 : _w // 3 + _w // 3]
    _a, _b = _before[_crop], _after[_crop]
    _diff = (np.abs(_a.astype(int) - _b.astype(int)).max(axis=2) > 40).astype(
        np.uint8
    ) * 255
    mo.vstack(
        [
            mo.md(
                f"Frames {frame_pick.value - 1} and {frame_pick.value} (centre crop of "
                "the video) and where they differ (white)."
            ),
            show(
                np.concatenate(
                    [_a, _b, cv2.cvtColor(_diff, cv2.COLOR_GRAY2BGR)], axis=1
                )
            ),
            show(cv2.imread(str(_run["folder"] / "mosaic_strip.jpg"))),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## 5. All pairs side by side

    The report needs, per collection, one successful and one less successful
    animation. The verdict comes from **watching the videos** (visual
    inspection: do faces and outlines stay sharp, do features cross-fade in
    place, are there tears or doubled edges). The numbers only support it:

    - **Fold-overs**: triangles whose orientation flips somewhere between
      t = 0 and t = 1; each one folds the image over itself and shows as a
      tear. Should be 0.
    - **Ghosting score**: mean CIEDE2000 colour difference between warped A
      and warped B at t = 0.5. Lower means the points line up similar content.
      It also counts plain colour differences between the two photos (a red
      coat against a white background scores high even when perfectly
      aligned), so it compares point sets for the *same* pair, not pairs with
      each other, and is not a success measure on its own.
    - **Change rate**: share of tiles that switch product from one frame to
      the next (lower means a calmer mosaic).
    - **Delta E**: mean CIEDE2000 between each mosaic frame and its morph
      frame after blurring (lower means a more faithful mosaic).
    """)
    return


@app.cell
def _(OUT, json, mo, pair_rows):
    _rows = []
    for _summary in sorted(OUT.glob("*/*/summary.json")):
        _info = json.loads(_summary.read_text())
        _rows.append(
            {
                "pair": _info["pair"],
                "expected": pair_rows.get(_info["pair"], {}).get("expected", ""),
                "collection": _info["collection"],
                "stickiness": _info["stickiness"],
                "points": _info["marked_points"],
                "fold-overs": _info["fold_overs"],
                "ghosting": _info["alignment_error_t05"],
                "change rate": _info["mean_change_rate"],
                "Delta E": _info["mean_delta_e"],
            }
        )
    mo.ui.table(_rows, selection=None) if _rows else mo.md("No runs yet.")
    return


if __name__ == "__main__":
    app.run()
