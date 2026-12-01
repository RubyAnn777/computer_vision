import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Detector: live walkthrough",
    css_file="detector_demo.css",
)


@app.cell(hide_code=True)
def _():
    from pathlib import Path

    import cv2
    import marimo as mo
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from computer_vision.data.yolo import read_boxes
    from computer_vision.evaluation.bootstrap import (
        difference_bootstrap,
        page_bootstrap,
        page_bootstrap_vector,
    )
    from computer_vision.evaluation.detection import (
        SUMMARY_NAMES,
        SplitEval,
        add_hits_at_ious,
        binned_recall,
        load_eval,
        page_scores,
    )
    from computer_vision.evaluation.error_model import fit_logit, standardise
    from computer_vision.evaluation.figures import (
        crop,
        draw_outcomes,
        markdown_table,
        read_rgb,
    )
    from computer_vision.evaluation.layout import box_table
    from computer_vision.evaluation.pages import DOMAIN_LABELS, page_table
    from computer_vision.evaluation.provenance import NotFrozenError, assert_frozen
    from computer_vision.evaluation.shift import domain_separability, knn_shift

    # One plain style for every figure: black on white, sans serif, no grid
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "figure.constrained_layout.use": True,
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.edgecolor": "black",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "legend.frameon": False,
            "lines.color": "black",
        }
    )
    return (
        DOMAIN_LABELS,
        NotFrozenError,
        Path,
        SUMMARY_NAMES,
        SplitEval,
        add_hits_at_ious,
        assert_frozen,
        binned_recall,
        box_table,
        crop,
        cv2,
        difference_bootstrap,
        domain_separability,
        draw_outcomes,
        fit_logit,
        knn_shift,
        load_eval,
        markdown_table,
        mo,
        np,
        page_bootstrap,
        page_bootstrap_vector,
        page_scores,
        page_table,
        pd,
        plt,
        read_boxes,
        read_rgb,
        standardise,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Finding products in retail flyers: the detector

    Live companion to the talk. Each stop opens after the slide with the same
    title. The full evaluation, with every figure and table, is in
    `notebooks/detector_evaluation.py`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    STOPS = (
        "1 Split and unseen holdout",
        "2 Hyperparameter search",
        "3 Threshold and freeze",
        "4 Test results",
        "5 Generalisation to unseen retailers",
    )
    stop = mo.ui.radio(options=list(STOPS), value=STOPS[0], inline=True)
    stop
    return STOPS, stop


@app.cell(hide_code=True)
def _(STOPS, stop, view_1, view_2, view_3, view_4, view_5):
    dict(zip(STOPS, (view_1, view_2, view_3, view_4, view_5), strict=True))[stop.value]
    return


@app.cell(hide_code=True)
def _(Path, mo):
    ROOT = (mo.notebook_dir() or Path.cwd()).resolve().parent
    RUN = ROOT / "runs" / "detect" / "s2_final"
    SPLIT_CSV = ROOT / "data" / "splits" / "split.csv"
    IMAGES = ROOT / "data" / "interim" / "pages" / "annotate"
    BOXES = ROOT / "data" / "annotations" / "pass1"
    TUNING = ROOT / "docs" / "tuning"

    FROZEN_THRESHOLD = 0.14  # recall-first rule on val (D16)
    PRE_PEEK_THRESHOLD = 0.30  # fixed before the early look at unseen (D17)
    EXTRACTION_THRESHOLD = 0.58  # precision-first, builds the automatic tiles (D21)
    TIE_MARGIN = 0.02  # search rule (D18)
    N_BOOT = 2000
    SEED = 2026
    RETAILERS = ("aldi-sued", "kaufland", "penny")
    # Code that produced the model, the threshold and the evaluation outputs
    DETECTION_CODE = (
        "src/computer_vision/data",
        "src/computer_vision/detection",
        "scripts/build_yolo_dataset.py",
        "scripts/make_split.py",
        "scripts/train_yolo.py",
        "scripts/tune_hyperparams.py",
        "scripts/tune_threshold.py",
        "scripts/evaluate_detector.py",
    )
    ALLOWED_AFTER_FREEZE = ("src/computer_vision/detection/predict.py",)
    return (
        ALLOWED_AFTER_FREEZE,
        BOXES,
        DETECTION_CODE,
        EXTRACTION_THRESHOLD,
        FROZEN_THRESHOLD,
        IMAGES,
        N_BOOT,
        PRE_PEEK_THRESHOLD,
        RETAILERS,
        ROOT,
        RUN,
        SEED,
        SPLIT_CSV,
        TIE_MARGIN,
        TUNING,
    )


@app.cell(hide_code=True)
def _(
    BOXES,
    IMAGES,
    RUN,
    SPLIT_CSV,
    SplitEval,
    add_hits_at_ious,
    box_table,
    load_eval,
    page_table,
):
    pages = page_table(SPLIT_CSV, IMAGES)
    boxes = box_table(pages, BOXES)
    _ids = {
        s: pages.loc[pages["split"] == s, "page_id"].tolist()
        for s in ("val", "test", "unseen")
    }
    _unseen_pred, _unseen_truth = load_eval(RUN / "eval_unseen")
    _unseen_pred = add_hits_at_ious(_unseen_pred, _unseen_truth)
    evals = {
        "val": SplitEval.from_dir(RUN / "eval_val", _ids["val"]),
        "test": SplitEval.from_dir(RUN / "eval_test", _ids["test"]),
        "unseen": SplitEval(tuple(_ids["unseen"]), _unseen_pred, _unseen_truth),
    }
    for _retailer in ("aldi-sued", "kaufland", "penny"):
        _r = pages.loc[pages["domain"] == _retailer, "page_id"].tolist()
        evals[_retailer] = SplitEval(
            tuple(_r),
            _unseen_pred[_unseen_pred["page_id"].isin(_r)].reset_index(drop=True),
            _unseen_truth[_unseen_truth["page_id"].isin(_r)].reset_index(drop=True),
        )
    return boxes, evals, pages


@app.cell(hide_code=True)
def _(
    ALLOWED_AFTER_FREEZE,
    DETECTION_CODE,
    NotFrozenError,
    ROOT,
    assert_frozen,
    boxes,
    markdown_table,
    mo,
    pages,
    pd,
):
    _per_page = boxes.groupby("page_id").size().rename("n")
    _p = pages.join(_per_page, on="page_id")
    _split_table = (
        _p.groupby("split", observed=True)
        .agg(
            flyers=("flyer", "nunique"),
            pages=("page_id", "size"),
            boxes=("n", "sum"),
            median_per_page=("n", "median"),
        )
        .reset_index()
    )
    _split_table["source"] = [
        "Müller 2023 and 2024",
        "Müller 2024",
        "Müller 2026",
        "Aldi Süd, Kaufland, Penny 2026",
    ]

    _flyers_per_split = _p.groupby("flyer")["split"].nunique()
    _retailers_seen = set(_p.loc[_p["split"] != "unseen", "retailer"])
    _retailers_unseen = set(_p.loc[_p["split"] == "unseen", "retailer"])
    try:
        _state = assert_frozen(ROOT, allow=ALLOWED_AFTER_FREEZE, paths=DETECTION_CODE)
        _freeze_ok = True
        _freeze_note = (
            f"tag `{_state.tag}` on `{_state.tag_commit[:7]}`; "
            "detection code unchanged since"
        )
    except NotFrozenError as _error:
        _freeze_ok, _freeze_note = False, str(_error)
    _checks = pd.DataFrame(
        [
            (
                "Every flyer lies in exactly one split",
                "yes" if (_flyers_per_split == 1).all() else "NO",
                f"{len(_flyers_per_split)} flyers",
            ),
            (
                "Unseen retailers never appear in train, val or test",
                "yes" if not (_retailers_seen & _retailers_unseen) else "NO",
                ", ".join(sorted(_retailers_unseen)),
            ),
            (
                "Detection code unchanged since the freeze tag",
                "yes" if _freeze_ok else "NO",
                _freeze_note,
            ),
        ],
        columns=["Leakage check", "Passed", "Detail"],
    )
    view_1 = mo.vstack(
        [
            mo.md("## Split and unseen holdout"),
            mo.md(
                "Pages are split by **whole flyer**, never by page: pages of one "
                "flyer share layout and photographs. Test is two years later "
                "(temporal holdout); unseen is three other retailers "
                "(domain holdout)."
            ),
            mo.md(markdown_table(_split_table)),
            mo.md(markdown_table(_checks)),
        ]
    )
    return (view_1,)


@app.cell(hide_code=True)
def _(N_BOOT, SEED, TIE_MARGIN, TUNING, evals, markdown_table, mo, page_bootstrap, pd):
    _s1 = pd.read_csv(TUNING / "stage1.csv")
    _s2 = pd.read_csv(TUNING / "stage2.csv")
    _done = {
        (r["weights"].removesuffix(".pt"), int(r["imgsz"])): r
        for r in _s1.to_dict("records")
    }
    _status = {
        ("yolo11n", 1920): "stopped: out of memory",
        ("yolo11s", 1600): "stopped: out of memory",
    }
    _rows = []
    for _m in ("yolo11n", "yolo11s", "yolo11m"):
        for _size in (1280, 1600, 1920):
            if (_m, _size) == ("yolo11m", 1920):
                continue
            _r = _done.get((_m, _size))
            _rows.append(
                {
                    "model": _m,
                    "input px": _size,
                    "status": "completed"
                    if _r
                    else _status.get((_m, _size), "not run: needs more memory"),
                    "val mAP50-95": "–" if _r is None else f"{_r['mAP50-95']:.3f}",
                    "minutes": "–" if _r is None else f"{_r['train_minutes']:.0f}",
                }
            )
    _stage1 = pd.DataFrame(_rows)

    _change = {
        "s1_yolo11n_1280": "baseline: stage-1 winner",
        "s2_epochs300": "300 epochs instead of 150",
        "s2_lr0.001": "learning rate 0.001",
        "s2_lr0.005": "learning rate 0.005",
        "s2_freeze10": "first 10 layers frozen",
        "s2_flyer_aug": "no horizontal flip, milder colour jitter",
        "s2_final": "learning rate 0.001 and 10 layers frozen",
    }
    _stage2 = pd.DataFrame(
        {
            "run": [f"**{n}**" if n == "s2_final" else n for n in _s2["name"]],
            "change": [_change.get(n, n) for n in _s2["name"]],
            "val mAP50-95": [f"{v:.3f}" for v in _s2["mAP50-95"]],
            "difference": [
                "–" if pd.isna(d) else f"{d:+.3f}" for d in _s2["delta_mAP50-95"]
            ],
            "decision": [str(d).split(" (")[0] for d in _s2["decision"]],
        }
    )
    _noise = page_bootstrap(
        list(evals["val"].pages), evals["val"].map50_95(), n_boot=N_BOOT, seed=SEED
    )
    _half = (_noise.high - _noise.low) / 2
    view_2 = mo.vstack(
        [
            mo.md("## Hyperparameter search"),
            mo.md(
                f"Rules fixed before the search ran: score is the best val "
                f"mAP50-95 (Ultralytics' own score, used only to select settings); "
                f"differences up to **{TIE_MARGIN}** are ties and go to "
                "the smaller, cheaper option."
            ),
            mo.md("**Stage 1.** Model size and input size, as planned and as run."),
            mo.md(markdown_table(_stage1)),
            mo.md(
                "**Stage 2.** One change at a time on the stage-1 winner; a change "
                f"is adopted if it gains more than {TIE_MARGIN}, then adopted "
                "changes are combined."
            ),
            mo.md(markdown_table(_stage2)),
            mo.md(
                f"Sampling noise of one val score on 10 pages: about "
                f"**±{_half:.3f}** (page bootstrap). Every single change lies "
                "inside it, and the winner is the best of about ten runs on the "
                "same pages, so its val score is optimistic. Only test is unbiased."
            ),
        ]
    )
    return (view_2,)


@app.cell(hide_code=True)
def _(mo):
    threshold_slider = mo.ui.slider(
        start=0.02,
        stop=0.80,
        step=0.01,
        value=0.14,
        label="Confidence threshold",
        show_value=True,
        full_width=True,
    )
    return (threshold_slider,)


@app.cell(hide_code=True)
def _(
    EXTRACTION_THRESHOLD,
    FROZEN_THRESHOLD,
    RUN,
    markdown_table,
    mo,
    pd,
    plt,
    threshold_slider,
):
    _t = pd.read_csv(RUN / "threshold.csv")
    _now = _t.iloc[(_t["threshold"] - threshold_slider.value).abs().idxmin()]
    _fig, _ax = plt.subplots(figsize=(7, 3.2))
    _ax.plot(_t["threshold"], _t["recall"], color="black", label="Recall")
    _ax.plot(
        _t["threshold"],
        _t["precision"],
        color="black",
        linestyle="--",
        label="Precision",
    )
    _ax.plot(_t["threshold"], _t["f1"], color="0.6", label="F1")
    _ax.axhline(0.80, color="0.6", linestyle=":", linewidth=1)
    _ax.axvline(FROZEN_THRESHOLD, color="black", linewidth=1)
    _ax.text(
        FROZEN_THRESHOLD + 0.01, 0.52, f"frozen {FROZEN_THRESHOLD:.2f}", fontsize=9
    )
    _ax.axvline(threshold_slider.value, color="0.6", linewidth=1, zorder=0)
    _ax.text(0.79, 0.805, "precision 0.80", fontsize=9, ha="right", va="bottom")
    _ax.set_xlim(0, 0.8)
    _ax.set_ylim(0.5, 1.01)
    _ax.set_xlabel("Confidence threshold")
    _ax.set_ylabel("Val score (IoU 0.5)")
    _ax.legend(loc="lower right", ncol=3)
    _readout = pd.DataFrame(
        [
            {
                "threshold": f"{_now['threshold']:.2f}",
                "precision": f"{_now['precision']:.3f}",
                "recall": f"{_now['recall']:.3f}",
                "F1": f"{_now['f1']:.3f}",
                "products found": f"{int(_now['hits'])} of 220",
                "wrong boxes": int(_now["wrong"]),
            }
        ]
    )
    view_3 = mo.vstack(
        [
            mo.md("## Threshold and freeze"),
            mo.md(
                "Rule: the **highest recall with precision at least 0.80** on the "
                "10 val pages, ties to the higher threshold. A missed product is "
                "lost to the tile collection; a wrong crop can be removed by hand."
            ),
            threshold_slider,
            _fig,
            mo.md(markdown_table(_readout)),
            mo.md(
                f"Fixed on validation pages only: model `s2_final` (YOLO11n, "
                f"1280 px, learning rate 0.001, 10 layers frozen) and threshold "
                f"**{FROZEN_THRESHOLD:.2f}**, tagged `frozen-before-test` in git. "
                "The reported test and unseen files come from that tagged commit "
                "(a first run minutes earlier used identical settings). The "
                f"automatic tile collection uses the stricter "
                f"**{EXTRACTION_THRESHOLD:.2f}** (D21): for tiles a wrong crop "
                "is worse than a missed product."
            ),
        ]
    )
    return (view_3,)


@app.cell(hide_code=True)
def _(
    EXTRACTION_THRESHOLD,
    FROZEN_THRESHOLD,
    N_BOOT,
    PRE_PEEK_THRESHOLD,
    SEED,
    SUMMARY_NAMES,
    evals,
    page_bootstrap_vector,
):
    summaries = {}
    for _domain, _ev in evals.items():
        _thresholds = [FROZEN_THRESHOLD]
        if _domain in ("val", "test", "unseen"):
            _thresholds.append(EXTRACTION_THRESHOLD)
        if _domain not in ("val", "test"):
            _thresholds.append(PRE_PEEK_THRESHOLD)
        for _th in _thresholds:
            summaries[(_domain, _th)] = dict(
                zip(
                    SUMMARY_NAMES,
                    page_bootstrap_vector(
                        _ev.pages, _ev.summary(_th), n_boot=N_BOOT, seed=SEED
                    ),
                    strict=True,
                )
            )
    return (summaries,)


@app.cell(hide_code=True)
def _(DOMAIN_LABELS, pd):
    def metrics_table(summaries, keys):
        """One row per (domain, threshold): estimate [95 % interval]."""
        rows = []
        for domain, threshold in keys:
            s = summaries[(domain, threshold)]
            rows.append(
                {
                    "set": DOMAIN_LABELS.get(domain, "Unseen, all three"),
                    "threshold": f"{threshold:.2f}",
                    "precision": str(s["precision"]),
                    "recall": str(s["recall"]),
                    "F1": str(s["F1"]),
                    "AP50": str(s["AP50"]),
                    "AP75": str(s["AP75"]),
                    "AP50-95": str(s["AP50-95"]),
                }
            )
        return pd.DataFrame(rows)

    return (metrics_table,)


@app.cell(hide_code=True)
def _(BOXES, FROZEN_THRESHOLD, IMAGES, draw_outcomes, read_boxes, read_rgb):
    def draw_page(split_eval, page_id, threshold=FROZEN_THRESHOLD):
        """Return the page with hits and the three error kinds drawn."""
        p = split_eval.predictions[split_eval.predictions["page_id"] == page_id]
        predictions = [
            (float(c), (float(a), float(b), float(x), float(y)))
            for c, a, b, x, y in p[
                ["confidence", "xmin", "ymin", "xmax", "ymax"]
            ].to_numpy()
        ]
        truths = [tuple(map(float, b)) for b in read_boxes(BOXES / f"{page_id}.txt")]
        return draw_outcomes(
            read_rgb(str(IMAGES / f"{page_id}.png")), predictions, truths, threshold
        )

    return (draw_page,)


@app.cell(hide_code=True)
def _(FROZEN_THRESHOLD, evals, mo, page_scores):
    _scores = page_scores(
        evals["test"].predictions,
        evals["test"].truths,
        list(evals["test"].pages),
        FROZEN_THRESHOLD,
    ).sort_values(["f1", "page_id"], ascending=[False, True], ignore_index=True)
    _n = len(_scores)
    _named = {0: "best", _n // 2: "median", _n - 1: "worst"}
    _options = {}
    for _i, _row in _scores.iterrows():
        _tag = f" ({_named[_i]})" if _i in _named else ""
        _options[
            f"page {_row['page_id'].split('_p')[-1]}{_tag}: F1 {_row['f1']:.2f}"
        ] = _row["page_id"]
    test_page = mo.ui.dropdown(
        options=_options, value=next(iter(_options)), label="Test page"
    )
    return (test_page,)


@app.cell(hide_code=True)
def _(FROZEN_THRESHOLD, IMAGES, SEED, crop, evals, np, plt, read_rgb):
    def outcome_gallery(split_eval, per_kind=5, threshold=FROZEN_THRESHOLD):
        """Random crops of each outcome (fixed seed), one row per outcome."""
        p = split_eval.predictions[split_eval.predictions["confidence"] >= threshold]
        t = split_eval.truths
        kinds = {
            "Correct (IoU ≥ 0.5)": p[p["hit_050"]],
            "Missed product": t[~(t["found_by_confidence"].fillna(-1) >= threshold)],
            "False positive": p[~p["hit_050"] & (p["best_iou_any_truth"] < 0.1)],
            "Localisation error": p[~p["hit_050"] & (p["best_iou_any_truth"] >= 0.1)],
        }
        rng = np.random.default_rng(SEED)
        fig, axes = plt.subplots(
            len(kinds), per_kind, figsize=(per_kind * 1.7, len(kinds) * 1.9)
        )
        cache = {}
        for row_axes, (kind, frame) in zip(axes, kinds.items(), strict=True):
            picks = frame.iloc[rng.permutation(len(frame))[:per_kind]]
            for ax in row_axes:
                ax.axis("off")
            row_axes[0].set_title(kind, loc="left")
            for ax, r in zip(row_axes, picks.itertuples(), strict=False):
                if r.page_id not in cache:
                    cache[r.page_id] = read_rgb(str(IMAGES / f"{r.page_id}.png"))
                ax.imshow(
                    crop(cache[r.page_id], (r.xmin, r.ymin, r.xmax, r.ymax), 0.15)
                )
        return fig

    test_gallery = outcome_gallery(evals["test"])
    return (test_gallery,)


@app.cell(hide_code=True)
def _(
    EXTRACTION_THRESHOLD,
    FROZEN_THRESHOLD,
    draw_page,
    evals,
    markdown_table,
    metrics_table,
    cv2,
    mo,
    summaries,
    test_gallery,
    test_page,
):
    _table = metrics_table(
        summaries,
        [
            ("val", FROZEN_THRESHOLD),
            ("val", EXTRACTION_THRESHOLD),
            ("test", FROZEN_THRESHOLD),
            ("test", EXTRACTION_THRESHOLD),
        ],
    )
    # Pages are about 3000 px tall: shrink and send as JPEG to keep the view fast
    _page = draw_page(evals["test"], test_page.value)
    _scale = 1600 / _page.shape[0]
    _small = cv2.resize(_page, None, fx=_scale, fy=_scale, interpolation=cv2.INTER_AREA)
    _, _jpeg = cv2.imencode(
        ".jpg", cv2.cvtColor(_small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    _page_view = mo.image(_jpeg.tobytes(), width=560)
    view_4 = mo.vstack(
        [
            mo.md("## Test results"),
            mo.md(
                "Precision, recall and F1 count a box as correct if it overlaps a "
                "hand-drawn box with **IoU ≥ 0.5**. AP50 and AP75 use IoU "
                "0.50 and 0.75; AP50-95 averages IoU 0.50, 0.55, …, 0.95. "
                "Brackets: 95 % interval from resampling whole pages. "
                f"{FROZEN_THRESHOLD:.2f} is the recall-first threshold chosen on "
                f"val; {EXTRACTION_THRESHOLD:.2f} is the precision-first threshold "
                "that cuts the automatic tiles. AP does not depend on the "
                "threshold. All AP values come from our own COCO-style code."
            ),
            mo.md(markdown_table(_table)),
            mo.md(
                "**Examples**, drawn at random with a fixed seed, so they are not "
                "hand-picked."
            ),
            test_gallery,
            mo.md(
                "**Any test page.** Green: correct. Orange: localisation error. "
                "Red: false positive. Blue: missed product."
            ),
            test_page,
            _page_view,
        ]
    )
    return (view_4,)


@app.cell(hide_code=True)
def _(mo):
    part = mo.ui.radio(
        options=[
            "Result",
            "Box statistics",
            "Domain classifier",
            "Hit or miss",
            "Calibration",
        ],
        value="Result",
        inline=True,
    )
    return (part,)


@app.cell(hide_code=True)
def _(
    EXTRACTION_THRESHOLD,
    FROZEN_THRESHOLD,
    N_BOOT,
    PRE_PEEK_THRESHOLD,
    SEED,
    difference_bootstrap,
    evals,
    markdown_table,
    metrics_table,
    mo,
    pd,
    summaries,
):
    _keys = (
        [("test", FROZEN_THRESHOLD)]
        + [
            (d, t)
            for t in (FROZEN_THRESHOLD, PRE_PEEK_THRESHOLD)
            for d in ("unseen", "aldi-sued", "kaufland", "penny")
        ]
        + [("test", EXTRACTION_THRESHOLD), ("unseen", EXTRACTION_THRESHOLD)]
    )
    _table = metrics_table(summaries, _keys).drop(columns=["AP75", "AP50-95"])
    _gap = []
    for _name, _make in (
        ("recall", lambda e: e.recall(FROZEN_THRESHOLD)),
        ("precision", lambda e: e.precision(FROZEN_THRESHOLD)),
    ):
        _gap.append(
            {
                "unseen minus test": _name,
                "difference [95 % interval]": str(
                    difference_bootstrap(
                        evals["test"].pages,
                        _make(evals["test"]),
                        evals["unseen"].pages,
                        _make(evals["unseen"]),
                        n_boot=N_BOOT,
                        seed=SEED,
                    )
                ),
            }
        )
    part_result = mo.vstack(
        [
            mo.md(markdown_table(_table)),
            mo.md(markdown_table(pd.DataFrame(_gap))),
            mo.callout(
                mo.md(
                    "**Disclosure.** An early model was run once on the unseen pages "
                    f"before the threshold rule was fixed (D17). The threshold "
                    f"{PRE_PEEK_THRESHOLD:.2f} was fixed before that look, so results "
                    "are shown at both thresholds. Nothing was tuned on these pages."
                ),
                kind="neutral",
            ),
        ]
    )
    return (part_result,)


@app.cell(hide_code=True)
def _(
    FROZEN_THRESHOLD,
    N_BOOT,
    RETAILERS,
    SEED,
    binned_recall,
    boxes,
    evals,
    mo,
    np,
    pd,
    plt,
):
    _edges = np.quantile(
        boxes.loc[boxes["domain"] == "train", "log_area"], [0.25, 0.5, 0.75]
    )
    _parts = []
    for _d in ("test", *RETAILERS):
        _t = evals[_d].truths.merge(
            boxes[["page_id", "truth_index", "log_area"]], on=["page_id", "truth_index"]
        )
        _t["size_bin"] = np.digitize(_t["log_area"], _edges)
        _parts.append(
            binned_recall(_t, "size_bin", FROZEN_THRESHOLD, N_BOOT, SEED).assign(
                domain=_d
            )
        )
    _table = pd.concat(_parts, ignore_index=True)
    _area = boxes.groupby("domain")["rel_area"].median()
    _crowd = (
        boxes.groupby(["domain", "page_id"]).size().groupby(level="domain").median()
    )

    _fig, _ax = plt.subplots(figsize=(7, 3.2))
    _markers = {"test": "o", "aldi-sued": "s", "kaufland": "^", "penny": "D"}
    for _k, _d in enumerate(("test", *RETAILERS)):
        _rows = _table[_table["domain"] == _d]
        _x = _rows["bin"].to_numpy() + (_k - 1.5) * 0.12
        _est = np.array([i.estimate for i in _rows["interval"]])
        _lo = np.array([i.low for i in _rows["interval"]])
        _hi = np.array([i.high for i in _rows["interval"]])
        _ax.errorbar(
            _x,
            _est,
            yerr=[_est - _lo, _hi - _est],
            fmt=_markers[_d],
            color="black" if _d == "test" else "0.55",
            mfc="black" if _d == "test" else "white",
            capsize=2,
            label=_d,
        )
    _ax.set_xticks(range(4), ["smallest", "2nd", "3rd", "largest"])
    _ax.set_xlabel("Product size (quartiles of the training boxes)")
    _ax.set_ylabel("Recall at 0.14")
    _ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4)
    _r = list(RETAILERS)
    part_boxes = mo.vstack(
        [
            mo.md(
                f"Supermarket products are **larger** (median box "
                f"{_area[_r].median() / _area['train']:.1f}× the training share "
                f"of the page) and pages are **less crowded** (median "
                f"{_crowd[_r].min():g} to {_crowd[_r].max():g} products against "
                f"{_crowd['train']:g}). At equal size, every retailer still stays "
                "below test: size does not explain the gap."
            ),
            _fig,
        ]
    )
    return (part_boxes,)


@app.cell(hide_code=True)
def _(RUN, mo, np, pd):
    _path = RUN / "analysis" / "features.npz"
    mo.stop(
        not _path.exists(),
        mo.callout(
            mo.md(
                "Run `uv run python scripts/extract_features.py "
                "--run runs/detect/s2_final` first."
            ),
            kind="warn",
        ),
    )
    _data = np.load(_path)
    _index = pd.MultiIndex.from_arrays(
        [_data["box_page_ids"], _data["box_truth_index"]],
        names=["page_id", "truth_index"],
    )
    backbone = pd.DataFrame(_data["box_backbone"], index=_index)
    return (backbone,)


@app.cell(hide_code=True)
def _(RETAILERS, SEED, backbone, domain_separability, markdown_table, mo, pages, pd):
    _domain_of = pages.set_index("page_id")["domain"]
    _page_ids = backbone.index.get_level_values("page_id")
    _domain = _domain_of.loc[_page_ids].to_numpy()
    _ref = backbone[_domain == "train"]
    _rows = []
    for _other in ("test", *RETAILERS):
        _oth = backbone[_domain == _other]
        _sep = domain_separability(
            _ref.to_numpy(),
            _oth.to_numpy(),
            _ref.index.get_level_values("page_id").to_numpy(),
            _oth.index.get_level_values("page_id").to_numpy(),
            seed=SEED,
        )
        _rows.append(
            {
                "products of": _other,
                "AUC": f"{_sep.auc:.2f}",
                "proxy A-distance": f"{_sep.proxy_a_distance:.2f}",
            }
        )
    part_classifier = mo.vstack(
        [
            mo.md(
                r"""
    A linear classifier tries to tell **training products** from another
    domain's products, using features from the frozen backbone of the
    detector (cross-validated, folds grouped by page). AUC 0.5 means
    indistinguishable, 1.0 perfectly separable; the proxy A-distance
    $2(1-2\varepsilon)$ runs from 0 to 2 (Ben-David et al., 2010).
    """
            ),
            mo.md(markdown_table(pd.DataFrame(_rows))),
            mo.md(
                "To the network, supermarket products are a different kind of "
                "object; test products are not. The backbone was frozen during "
                "fine-tuning, so this is not an artefact of training."
            ),
        ]
    )
    return (part_classifier,)


@app.cell(hide_code=True)
def _(
    FROZEN_THRESHOLD,
    RETAILERS,
    backbone,
    boxes,
    evals,
    fit_logit,
    knn_shift,
    markdown_table,
    mo,
    np,
    pages,
    pd,
    standardise,
):
    _domain_of = pages.set_index("page_id")["domain"]
    _domain = _domain_of.loc[backbone.index.get_level_values("page_id")].to_numpy()
    _train = backbone[_domain == "train"].to_numpy()
    _shift = knn_shift(_train, backbone.to_numpy(), k=10)
    _shift_frame = backbone.index.to_frame(index=False).assign(shift=_shift)

    _t = pd.concat(
        [evals[d].truths.assign(domain=d) for d in ("test", *RETAILERS)],
        ignore_index=True,
    )
    _t = _t.merge(
        boxes[
            [
                "page_id",
                "truth_index",
                "log_area",
                "log_aspect",
                "boxes_on_page",
                "max_iou_other",
            ]
        ],
        on=["page_id", "truth_index"],
    ).merge(_shift_frame, on=["page_id", "truth_index"])
    _t["found"] = (_t["found_by_confidence"].fillna(-1.0) >= FROZEN_THRESHOLD).astype(
        int
    )
    _t["unseen"] = (_t["domain"] != "test").astype(int)
    _t["log_boxes_on_page"] = np.log(_t["boxes_on_page"])
    _t["overlaps"] = (_t["max_iou_other"] > 0).astype(int)
    _data = standardise(_t, ["log_area", "log_aspect", "log_boxes_on_page", "shift"])
    _layout = ["log_area", "log_aspect", "log_boxes_on_page", "overlaps"]
    _m0 = fit_logit(_data, "found", ["unseen"], "page_id", "M0")
    _m2 = fit_logit(_data, "found", [*_layout, "shift", "unseen"], "page_id", "M2")
    _labels = {
        "unseen": "unseen retailer (vs test)",
        "log_area": "size, per SD",
        "log_aspect": "width to height, per SD",
        "log_boxes_on_page": "products on page, per SD",
        "overlaps": "overlaps a neighbour",
        "shift": "unfamiliarity to the network, per SD",
    }

    def _odds(r):
        return f"{r['odds_ratio']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"

    _c0 = _m0.coefficients.set_index("term").loc["unseen"]
    _rows = [
        {
            "term": "unseen retailer, nothing else",
            "odds ratio [95 % interval]": _odds(_c0),
        }
    ] + [
        {
            "term": _labels[r["term"]]
            + ("" if r["term"] != "unseen" else ", all terms"),
            "odds ratio [95 % interval]": _odds(r),
        }
        for r in _m2.coefficients.to_dict("records")
    ]
    part_hits = mo.vstack(
        [
            mo.md(
                r"""
    Every hand-drawn product on test and unseen pages is **found or missed**
    at 0.14. A logistic regression with page-clustered intervals asks which
    properties go with a miss. *Unfamiliarity* is the mean cosine distance of a
    product's backbone features to its 10 nearest training products.
    Odds ratio below 1: less likely to be found.
    """
            ),
            mo.md(markdown_table(pd.DataFrame(_rows))),
            mo.md(
                "Once unfamiliarity is in the model, the retailer effect shrinks "
                "and size has no clear effect. This describes association, not "
                "cause: the retailers also differ in fonts, printing and products."
            ),
        ]
    )
    return (part_hits,)


@app.cell(hide_code=True)
def _(
    FROZEN_THRESHOLD,
    N_BOOT,
    RETAILERS,
    SEED,
    evals,
    markdown_table,
    mo,
    page_bootstrap,
    pd,
):
    _edges = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]
    _rows = []
    for _d in ("test", *RETAILERS):
        _ev = evals[_d]
        _kept = _ev.predictions[_ev.predictions["confidence"] >= FROZEN_THRESHOLD]
        _wrong = (~_kept["hit_050"]).sum()
        _rows.append(
            {
                "set": _d,
                "ECE [95 % interval]": str(
                    page_bootstrap(_ev.pages, _ev.ece(_edges), n_boot=N_BOOT, seed=SEED)
                ),
                "wrong boxes per page": f"{_wrong / len(_ev.pages):.1f}",
                "products per page": f"{len(_ev.truths) / len(_ev.pages):.1f}",
            }
        )
    part_calibration = mo.vstack(
        [
            mo.md(
                "Does a confidence of 0.5 still mean a 50 % chance of a product? "
                "The expected calibration error (ECE) is the box-weighted gap "
                "between confidence and the share of correct boxes."
            ),
            mo.md(markdown_table(pd.DataFrame(_rows))),
            mo.md(
                "Calibration has not clearly broken. Wrong boxes per page are "
                "similar, but supermarket pages hold far fewer products, so each "
                "wrong box costs more precision. Choosing a new threshold on these "
                "pages would be tuning on the evaluation set."
            ),
        ]
    )
    return (part_calibration,)


@app.cell(hide_code=True)
def _(mo, part, part_boxes, part_calibration, part_classifier, part_hits, part_result):
    _parts = {
        "Result": part_result,
        "Box statistics": part_boxes,
        "Domain classifier": part_classifier,
        "Hit or miss": part_hits,
        "Calibration": part_calibration,
    }
    view_5 = mo.vstack(
        [
            mo.md("## Generalisation to unseen retailers"),
            mo.md(
                "Same frozen model, same metrics, 57 pages from Aldi Süd, Kaufland "
                "and Penny, which appear nowhere in training, validation or test."
            ),
            part,
            _parts[part.value],
            mo.md(
                "**In one sentence:** the gap is not about size or crowding; "
                "supermarket products look different to the network, and the less "
                "familiar a product looks, the more likely it is missed. The fix is "
                "a few labelled pages per new retailer, not a higher resolution."
            )
            if part.value == "Calibration"
            else mo.md(""),
        ]
    )
    return (view_5,)


if __name__ == "__main__":
    app.run()
