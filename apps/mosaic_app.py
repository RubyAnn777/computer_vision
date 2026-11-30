import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Catalog mosaics")


@app.cell
def _():
    import marimo as mo
    from skimage import data as skdata

    from computer_vision.app.backend import (
        COLLECTIONS,
        MORPH_COLS,
        MORPH_STICKINESS,
        MORPH_TILE_SCALE,
        MOSAIC_COLS,
        PHOTO_TYPES,
        check_triangles,
        collection,
        decode_image,
        gif_bytes,
        jpeg_bytes,
        load_sample_pair,
        make_morph,
        make_mosaic,
        mp4_bytes,
        preview,
        read_photo,
        sample_pairs,
        sample_photos,
        uploaded_pair,
        with_added_points,
    )
    from computer_vision.app.point_picker import make_picker

    return (
        COLLECTIONS,
        MORPH_COLS,
        MORPH_STICKINESS,
        MORPH_TILE_SCALE,
        MOSAIC_COLS,
        PHOTO_TYPES,
        check_triangles,
        collection,
        decode_image,
        gif_bytes,
        jpeg_bytes,
        load_sample_pair,
        make_morph,
        make_mosaic,
        make_picker,
        mo,
        mp4_bytes,
        preview,
        read_photo,
        sample_pairs,
        sample_photos,
        skdata,
        uploaded_pair,
        with_added_points,
    )


@app.cell
def _(mo):
    mo.md("""
    # Catalog mosaics

    Turn any photo into a mosaic of product images from a retailer's own
    catalog, or morph one photo into another and render every frame as a
    mosaic. The product images come from two tile collections:

    - **Manual**: products cut out of the hand-annotated catalog pages;
    - **Automatic**: products found by the trained detector on catalog pages
      nobody annotated (confidence at least 0.58).

    The defaults are the settings chosen in the project's notebooks: they
    favour a faithful picture over recognisable single products.
    """)
    return


@app.cell
def _(COLLECTIONS, mo):
    mode = mo.ui.radio(
        ["Photomosaic", "Morphing"], value="Photomosaic", label="**What to make**"
    )
    tiles = mo.ui.radio(list(COLLECTIONS), value="Manual", label="**Tile collection**")
    mo.hstack([mode, tiles], justify="start", gap=4)
    return mode, tiles


@app.cell
def _(PHOTO_TYPES, mo, sample_photos, skdata):
    # ---------- photomosaic: inputs ----------
    import cv2

    _builtin = {
        "astronaut (scikit-image)": lambda: cv2.cvtColor(
            skdata.astronaut(), cv2.COLOR_RGB2BGR
        ),
        "coffee (scikit-image)": lambda: cv2.cvtColor(
            skdata.coffee(), cv2.COLOR_RGB2BGR
        ),
    }
    photo_files = sample_photos()
    photo_sources = {**{name: name for name in photo_files}, **{k: k for k in _builtin}}
    builtin_photos = _builtin
    photo_source = mo.ui.radio(
        ["Test photo", "Upload my own"], value="Test photo", label="Photo"
    )
    photo_pick = mo.ui.dropdown(
        list(photo_sources), value=next(iter(photo_sources)), label="Test photo"
    )
    photo_upload = mo.ui.file(
        filetypes=list(PHOTO_TYPES), kind="area", label="Drop a JPEG, PNG or WebP"
    )
    return builtin_photos, photo_files, photo_pick, photo_source, photo_upload


@app.cell
def _(MOSAIC_COLS, mo):
    shape = mo.ui.radio(
        ["Rectangular", "Hexagonal"], value="Rectangular", label="Tile shape"
    )
    mosaic_cols = mo.ui.slider(
        20, 150, step=10, value=MOSAIC_COLS, label="Columns", show_value=True
    )
    radius = mo.ui.slider(
        0, 3, value=2, label="No-repeat radius (cells)", show_value=True
    )
    penalty = mo.ui.slider(
        0.0, 3.0, step=0.1, value=0.0, label="Reuse penalty (Delta E per use)",
        show_value=True,
    )  # fmt: skip
    build = mo.ui.run_button(label="Build mosaic")
    return build, mosaic_cols, penalty, radius, shape


@app.cell
def _(
    build,
    mo,
    mode,
    mosaic_cols,
    penalty,
    photo_pick,
    photo_source,
    photo_upload,
    radius,
    shape,
):
    mo.stop(mode.value != "Photomosaic")
    _source = photo_upload if photo_source.value == "Upload my own" else photo_pick
    mo.vstack(
        [
            mo.md("## Photomosaic"),
            mo.hstack([photo_source, _source], justify="start", gap=2),
            mo.hstack([shape, mosaic_cols], justify="start", gap=4),
            mo.hstack([radius, penalty], justify="start", gap=4),
            mo.md(
                "More columns give a more faithful picture with smaller products "
                "(90 is the project default). The radius stops the same product "
                "from appearing in nearby cells; the penalty spreads tiles further "
                "but costs colour accuracy, so it is off by default."
            ).style({"color": "gray", "font-size": "0.9em"}),
            build,
        ],
        gap=1,
    )
    return


@app.cell
def _(
    build,
    builtin_photos,
    collection,
    decode_image,
    jpeg_bytes,
    make_mosaic,
    mo,
    mode,
    mosaic_cols,
    penalty,
    photo_files,
    photo_pick,
    photo_source,
    photo_upload,
    preview,
    radius,
    read_photo,
    shape,
    tiles,
):
    # ---------- photomosaic: build and show ----------
    mo.stop(mode.value != "Photomosaic")
    mo.stop(not build.value, mo.md("*Choose a photo and press **Build mosaic**.*"))
    if photo_source.value == "Upload my own":
        mo.stop(not photo_upload.value, mo.md("**Upload a photo first.**"))
        _name = photo_upload.name()
        try:
            _photo = decode_image(photo_upload.contents())
        except ValueError as _error:
            mo.stop(True, mo.md(f"**{_error}**"))
    else:
        _name = photo_pick.value
        _photo = (
            read_photo(photo_files[_name])
            if _name in photo_files
            else builtin_photos[_name]()
        )
    with mo.status.spinner(title="Matching tiles ..."):
        _out = make_mosaic(
            _photo,
            collection(tiles.value),
            shape.value.lower(),
            n_cols=mosaic_cols.value,
            repeat_radius=radius.value,
            reuse_penalty=penalty.value,
        )
    _stem = _name.rsplit(".", 1)[0].split(" ")[0]
    _settings = f"{tiles.value}_{shape.value}_{mosaic_cols.value}cols".lower()
    _file = f"{_stem}_{_settings}.jpg"
    mo.vstack(
        [
            mo.hstack(
                [
                    mo.image(jpeg_bytes(preview(_photo, 450), 88), width=300),
                    mo.image(jpeg_bytes(preview(_out.image, 1200), 88)),
                ],
                justify="start",
                align="start",
                widths=[1, 3],
            ),
            mo.md(
                f"{_out.cells:,} cells · {_out.distinct:,} different products · "
                f"most-used product {_out.max_uses}x · likeness from a distance: "
                f"SSIM {_out.ssim:.2f}, colour error {_out.delta_e:.1f} Delta E "
                "(about 2 is just noticeable)"
            ),
            mo.download(
                data=lambda: jpeg_bytes(_out.image, 92),
                filename=_file,
                mimetype="image/jpeg",
                label=f"Download full size ({_out.image.shape[1]:,} px wide, JPEG)",
            ),
        ],
        gap=1,
    )
    return


@app.cell
def _(PHOTO_TYPES, mo, sample_pairs):
    # ---------- morphing: inputs ----------
    pairs = sample_pairs()
    pair_source = mo.ui.radio(
        ["Sample pair", "Upload two photos"],
        value="Sample pair" if pairs else "Upload two photos",
        label="Photos",
    )
    pair_pick = mo.ui.dropdown(
        pairs or ["(no sample pairs found)"],
        value=pairs[0] if pairs else "(no sample pairs found)",
        label="Sample pair",
    )
    upload_a = mo.ui.file(filetypes=list(PHOTO_TYPES), label="Photo A (start)")
    upload_b = mo.ui.file(filetypes=list(PHOTO_TYPES), label="Photo B (end)")
    return pair_pick, pair_source, pairs, upload_a, upload_b


@app.cell
def _(
    decode_image,
    load_sample_pair,
    mo,
    mode,
    pair_pick,
    pair_source,
    pairs,
    upload_a,
    upload_b,
    uploaded_pair,
):
    mo.stop(mode.value != "Morphing")
    if pair_source.value == "Sample pair":
        mo.stop(not pairs, mo.md("**No sample pairs found in `data/morph`.**"))
        pair = load_sample_pair(pair_pick.value)
    else:
        mo.stop(
            not (upload_a.value and upload_b.value),
            mo.vstack(
                [
                    mo.md("## Morphing"),
                    pair_source,
                    mo.hstack([upload_a, upload_b], justify="start"),
                    mo.md("*Upload both photos to continue.*"),
                ]
            ),
        )
        try:
            pair = uploaded_pair(
                decode_image(upload_a.contents()), decode_image(upload_b.contents())
            )
        except ValueError as _error:
            mo.stop(True, mo.md(f"**{_error}**"))
    return (pair,)


@app.cell
def _(make_picker, mo, pair):
    picker = mo.ui.anywidget(
        make_picker(pair.image_a, pair.image_b, pair.points_a, pair.points_b)
    )
    return (picker,)


@app.cell
def _(MORPH_COLS, MORPH_STICKINESS, mo):
    morph_output = mo.ui.radio(
        ["Raw morph", "Rectangular mosaic", "Hexagonal mosaic"],
        value="Rectangular mosaic",
        label="Output",
    )
    stickiness = mo.ui.slider(
        0.0, 10.0, step=0.5, value=MORPH_STICKINESS,
        label="Stickiness (Delta E bonus for keeping a tile)", show_value=True,
    )  # fmt: skip
    morph_cols = mo.ui.slider(
        40, 150, step=10, value=MORPH_COLS, label="Columns", show_value=True
    )
    n_frames = mo.ui.slider(10, 60, step=5, value=60, label="Frames", show_value=True)
    render = mo.ui.run_button(label="Render animation")
    return morph_cols, morph_output, n_frames, render, stickiness


@app.cell
def _(
    check_triangles,
    jpeg_bytes,
    mo,
    morph_cols,
    morph_output,
    n_frames,
    pair,
    pair_pick,
    pair_source,
    picker,
    render,
    stickiness,
    upload_a,
    upload_b,
    with_added_points,
):
    _inputs = (
        pair_pick
        if pair_source.value == "Sample pair"
        else mo.hstack([upload_a, upload_b], justify="start")
    )
    morph_pair = with_added_points(pair, picker.value["added"])
    try:
        _check = check_triangles(morph_pair)
        _folds = int(_check.folds.sum())
        _status = (
            mo.callout(
                mo.md(
                    f"**{_folds} triangle(s) fold over** (red): the two point sets "
                    "disagree about the order of points there, and the morph will "
                    "tear. Move or remove points near the red area."
                ),
                kind="warn",
            )
            if _folds
            else mo.md(
                f"{morph_pair.points_a.shape[0]} points, "
                f"{len(_check.pair.triangles)} triangles, no fold-overs."
            )
        )
        _triangles = mo.accordion(
            {"Show the triangulation": mo.image(jpeg_bytes(_check.picture, 90))}
        )
        points_ok = True
    except ValueError as _error:
        _status = mo.callout(mo.md(f"**{_error}**"), kind="warn")
        _triangles = mo.md("")
        points_ok = False
    _mosaic_controls = (
        []
        if morph_output.value == "Raw morph"
        else [
            mo.hstack([stickiness, morph_cols], justify="start", gap=4),
            mo.md(
                "Stickiness keeps a cell's product from the previous frame unless "
                "a new one is better by this many Delta E: higher means less "
                "flicker but colours that lag behind the morph. Rendering takes "
                "a few seconds per frame; hexagons take longer than rectangles."
            ).style({"color": "gray", "font-size": "0.9em"}),
        ]
    )
    mo.vstack(
        [
            mo.md("## Morphing"),
            mo.hstack([pair_source, _inputs], justify="start", gap=2),
            mo.md(
                "Corresponding points: white ones come with the sample pair. "
                "To add a pair, click a feature in A, then the same feature in B "
                "(optional for samples; uploads need at least 3)."
            ),
            picker,
            _status,
            _triangles,
            mo.hstack([morph_output, n_frames], justify="start", gap=4),
            *_mosaic_controls,
            render,
        ],
        gap=1,
    )
    return morph_pair, points_ok


@app.cell
def _(
    MORPH_TILE_SCALE,
    collection,
    gif_bytes,
    make_morph,
    mo,
    mode,
    morph_cols,
    morph_output,
    morph_pair,
    mp4_bytes,
    n_frames,
    points_ok,
    render,
    stickiness,
    tiles,
):
    # ---------- morphing: render and show ----------
    mo.stop(mode.value != "Morphing")
    mo.stop(not render.value, mo.md("*Press **Render animation** when ready.*"))
    mo.stop(not points_ok, mo.md("**Fix the points first.**"))
    _output = {
        "Raw morph": "raw",
        "Rectangular mosaic": "rectangular",
        "Hexagonal mosaic": "hexagonal",
    }[morph_output.value]
    _total = n_frames.value * (1 if _output == "raw" else 2)
    with mo.status.progress_bar(
        total=_total, title="Rendering frames", remove_on_exit=True
    ) as _bar:
        _result = make_morph(
            morph_pair,
            _output,
            None if _output == "raw" else collection(tiles.value, MORPH_TILE_SCALE),
            n_cols=morph_cols.value,
            stickiness=stickiness.value,
            n_frames=n_frames.value,
            on_frame=lambda _k: _bar.update(),
        )
    _gif = gif_bytes(_result.frames)
    _stem = f"{morph_pair.name}_{_output}"
    if _output != "raw":
        _stem += f"_{tiles.value.lower()}_s{stickiness.value:g}"
    _numbers = f"{len(_result.frames)} frames"
    if _result.mean_change_rate is not None:
        _numbers += (
            f" · {_result.mean_change_rate:.0%} of products change per frame · "
            f"colour error vs the plain morph {_result.mean_delta_e:.1f} Delta E"
        )
    mo.vstack(
        [
            mo.image(_gif, width=600),
            mo.md(_numbers),
            mo.hstack(
                [
                    mo.download(
                        data=lambda: mp4_bytes(_result.frames),
                        filename=f"{_stem}.mp4",
                        mimetype="video/mp4",
                        label="Download MP4 (2,160 px)",
                    ),
                    mo.download(
                        data=_gif,
                        filename=f"{_stem}.gif",
                        mimetype="image/gif",
                        label="Download GIF (600 px)",
                    ),
                ],
                justify="start",
            ),
        ],
        gap=1,
    )
    return


if __name__ == "__main__":
    app.run()
