import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Detector evaluation")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from computer_vision.data.yolo import read_boxes
    from computer_vision.detection.run_info import sha256_of
    from computer_vision.evaluation import plots
    from computer_vision.evaluation.bootstrap import (
        difference_bootstrap,
        page_bootstrap,
        page_bootstrap_vector,
    )
    from computer_vision.evaluation.detection import (
        IOU_THRESHOLDS,
        SUMMARY_NAMES,
        SplitEval,
        add_hits_at_ious,
        binned_recall,
        error_breakdown,
        load_eval,
        page_scores,
        precision_recall_curve,
        reliability_table,
    )
    from computer_vision.evaluation.error_model import (
        fit_logit,
        standardise,
        variance_inflation,
    )
    from computer_vision.evaluation.figures import (
        apply_style,
        crop,
        draw_outcomes,
        markdown_table,
        outcome_colour,
        read_rgb,
    )
    from computer_vision.evaluation.layout import box_table, shift_distances
    from computer_vision.evaluation.pages import DOMAIN_LABELS, page_table
    from computer_vision.evaluation.provenance import (
        NotFrozenError,
        assert_frozen,
        outputs_newer_than,
    )
    from computer_vision.evaluation.shift import (
        domain_separability,
        knn_shift,
        tsne_map,
    )
    from computer_vision.evaluation.tuning import (
        learning_curve,
        load_stage,
        selection_optimism,
    )

    apply_style()
    return (
        DOMAIN_LABELS,
        IOU_THRESHOLDS,
        NotFrozenError,
        Path,
        SUMMARY_NAMES,
        SplitEval,
        add_hits_at_ious,
        assert_frozen,
        binned_recall,
        box_table,
        crop,
        difference_bootstrap,
        domain_separability,
        draw_outcomes,
        error_breakdown,
        fit_logit,
        json,
        knn_shift,
        learning_curve,
        load_eval,
        load_stage,
        markdown_table,
        mo,
        np,
        outcome_colour,
        outputs_newer_than,
        page_bootstrap,
        page_bootstrap_vector,
        page_scores,
        page_table,
        pd,
        plots,
        plt,
        precision_recall_curve,
        read_boxes,
        read_rgb,
        reliability_table,
        selection_optimism,
        sha256_of,
        shift_distances,
        standardise,
        tsne_map,
        variance_inflation,
    )


@app.cell(hide_code=True)
def _(abstract_numbers, mo):
    mo.md(rf"""
    # Finding products in retail flyers: evaluation of the frozen detector

    *Computer Vision project, ESMT Berlin, Task 4. Notebook version of the
    evaluation chapter of the report.*

    **Abstract.** We fine-tuned a COCO-pretrained YOLO11n detector with a single
    class, *product*, on 29 pages of three Müller weekly flyers from 2023 and
    2024. A two-stage search on 10 validation pages chose the model and a
    recall-first confidence threshold, which were then frozen in git. On the 19
    pages of a Müller flyer from 2026, which the model never saw during
    development, it reaches {abstract_numbers["test"]}. On 57 pages from three
    supermarket chains with different layouts (Aldi Süd, Kaufland and Penny),
    performance falls to {abstract_numbers["unseen"]}. Chapter 7 explains this
    gap with measurements rather than by eye: {abstract_numbers["why"]}
    All intervals are 95 % page-bootstrap intervals.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How to read this notebook

    The notebook tells one story in eight chapters. Chapters 1 to 4 describe
    how the detector and its threshold were chosen, using only training and
    validation pages. A **freeze line** after chapter 4 marks the point where
    every choice was fixed. Chapters 5 to 7 only *measure*: they read results
    that were produced after the freeze and change nothing.

    | Chapter | Question |
    |---|---|
    | 0 | Can we trust that test results did not influence any choice? |
    | 1 | What are we detecting, and on which pages? |
    | 2 | Which settings did the search choose, and how sure can we be? |
    | 3 | Does a larger model help? |
    | 4 | How does the chosen model behave on val, and which threshold? |
    | 5 | How good is it on the 2026 Müller test flyer? |
    | 6 | Does it transfer to other retailers? |
    | 7 | Why does it struggle there? |
    | 8 | What follows for the product tile collection? |

    **Reproduce.** From the repository root, after `uv sync`:

    ```bash
    uv run python scripts/evaluate_detector.py --run runs/detect/s2_final --split val
    uv run python scripts/evaluate_detector.py --run runs/detect/s2_final --split test
    uv run python scripts/evaluate_detector.py --run runs/detect/s2_final \\
        --split unseen --thresholds 0.30
    uv run python scripts/extract_features.py --run runs/detect/s2_final
    uv run marimo edit notebooks/detector_evaluation.py
    ```

    Heavy computation (running the network) happens only in those scripts. The
    notebook reads their outputs and runs in about a minute on a laptop.
    """)
    return


@app.cell
def _(Path, json, mo):
    ROOT = (mo.notebook_dir() or Path.cwd()).resolve().parent
    RUN = ROOT / "runs" / "detect" / "s2_final"
    SPLIT_CSV = ROOT / "data" / "splits" / "split.csv"
    IMAGES = ROOT / "data" / "interim" / "pages" / "annotate"
    BOXES = ROOT / "data" / "annotations" / "pass1"
    TUNING = ROOT / "docs" / "tuning"

    threshold_record = json.loads((RUN / "threshold.json").read_text())
    FROZEN_THRESHOLD = threshold_record["chosen"]["threshold"]  # recall-first, D16
    BEST_F1_THRESHOLD = threshold_record["best_f1_for_comparison"]["threshold"]
    PRE_PEEK_THRESHOLD = 0.30  # fixed before the early look at unseen (D17, L54)
    EXTRACTION_THRESHOLD = 0.58  # precision-first, builds the automatic tiles (D21)
    TIE_MARGIN = 0.02  # search rule of D18
    N_BOOT = 2000
    SEED = 2026
    # The code that produced the detector, its threshold and the evaluation
    # outputs. Later mosaic and morphing work is outside this list on purpose.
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
    # Added after the freeze, never used to train, tune or evaluate (reviewable)
    ALLOWED_AFTER_FREEZE = (
        "src/computer_vision/detection/predict.py",  # inference for tile extraction
    )
    return (
        ALLOWED_AFTER_FREEZE,
        DETECTION_CODE,
        BEST_F1_THRESHOLD,
        BOXES,
        EXTRACTION_THRESHOLD,
        FROZEN_THRESHOLD,
        IMAGES,
        N_BOOT,
        PRE_PEEK_THRESHOLD,
        ROOT,
        RUN,
        SEED,
        SPLIT_CSV,
        TIE_MARGIN,
        TUNING,
        threshold_record,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0 · The freeze: why the test numbers can be trusted

    The brief requires that test pages are used only for the final evaluation
    and unseen-retailer pages never for tuning. A rule is only as good as its
    enforcement, so the project made it checkable. Before any test or unseen
    page was evaluated, the code, the model (`s2_final`) and the threshold were
    committed and tagged `frozen-before-test`. The cell below verifies, every
    time the notebook runs, that

    1. the tag exists and the checked-out commit descends from it;
    2. no file in `DETECTION_CODE` (data handling, training, the search, the
       threshold rule and the evaluation script) changed after the tag,
       except files listed explicitly in `ALLOWED_AFTER_FREEZE`, which were
       never used to produce a number in this notebook. The mosaic and
       morphing code written later is deliberately outside this scope;
    3. the evaluation outputs on disk are newer than the tagged commit (a soft
       check, since copying can change file times).

    If check 1 or 2 fails, every later chapter stops.
    """)
    return


@app.cell
def _(
    ALLOWED_AFTER_FREEZE,
    DETECTION_CODE,
    FROZEN_THRESHOLD,
    NotFrozenError,
    ROOT,
    RUN,
    assert_frozen,
    markdown_table,
    mo,
    outputs_newer_than,
    pd,
    sha256_of,
):
    try:
        freeze_state = assert_frozen(
            ROOT, allow=ALLOWED_AFTER_FREEZE, paths=DETECTION_CODE
        )
    except NotFrozenError as error:
        mo.stop(
            True, mo.callout(mo.md(f"**Freeze check failed.** {error}"), kind="danger")
        )
    _outputs = sorted(RUN.glob("eval_*/predictions.csv")) + sorted(
        RUN.glob("eval_*/truths.csv")
    )
    _newer = outputs_newer_than(_outputs, freeze_state.tag_time)
    _rows = [
        ("Tag", freeze_state.tag),
        ("Tagged commit", freeze_state.tag_commit[:10]),
        ("Tag time (UTC)", f"{freeze_state.tag_time:%Y-%m-%d %H:%M}"),
        ("Checked-out commit", freeze_state.head_commit[:10]),
        ("Descends from tag", "yes" if freeze_state.head_descends_from_tag else "NO"),
        (
            "Changed since tag (allowed)",
            ", ".join(freeze_state.changed_since_tag) or "nothing",
        ),
        ("Frozen threshold", f"{FROZEN_THRESHOLD:.2f}"),
        ("SHA-256 of best.pt", sha256_of(RUN / "weights" / "best.pt")[:16] + "…"),
        (
            "Evaluation outputs newer than tag",
            f"{sum(_newer.values())} of {len(_newer)}",
        ),
    ]
    _kind = "success" if all(_newer.values()) else "warn"
    mo.vstack(
        [
            mo.callout(
                mo.md(
                    "**Freeze check passed.**"
                    + (
                        ""
                        if all(_newer.values())
                        else " Some evaluation outputs are older than the tag:"
                        " rerun `evaluate_detector.py` before reporting."
                    )
                ),
                kind=_kind,
            ),
            mo.md(markdown_table(pd.DataFrame(_rows, columns=["Item", "Value"]))),
        ]
    )
    return (freeze_state,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Task and data

    **Task.** One-class object detection: draw a box around every product on a
    flyer page. A product is one sales item as pictured (a single pack, a
    multipack, a bottle), following the project's annotation policy (v1.4,
    `docs/annotation.md`). Prices, badges and decoration are background.

    **Splits.** Pages are split by whole flyer, never by page, because pages of
    one flyer share layout and photographs (D01, D13). Training uses the three
    oldest Müller archive flyers, validation the newest archive flyer, test a
    Müller flyer from 2026, and the unseen set three supermarket chains that
    appear nowhere else. Test is therefore a *temporal* hold-out (two years
    later, same retailer) and unseen a *domain* hold-out (other retailers).
    """)
    return


@app.cell
def _(BOXES, IMAGES, SPLIT_CSV, box_table, markdown_table, mo, page_table):
    pages = page_table(SPLIT_CSV, IMAGES)
    boxes = box_table(pages, BOXES)
    domains_all = ["train", "val", "test", "aldi-sued", "kaufland", "penny"]
    _per_page = boxes.groupby("page_id").size().rename("n_boxes")
    _pages = pages.join(_per_page, on="page_id")
    split_summary = (
        _pages.groupby("domain", sort=False)
        .agg(
            flyers=("flyer", "nunique"),
            pages=("page_id", "size"),
            boxes=("n_boxes", "sum"),
            boxes_per_page=("n_boxes", "median"),
            page_height_px=("height", "median"),
        )
        .reindex(domains_all)
        .reset_index()
    )
    split_summary.insert(
        1,
        "split",
        split_summary["domain"]
        .map({"train": "train", "val": "val", "test": "test"})
        .fillna("unseen"),
    )
    mo.vstack(
        [
            mo.md(
                "**Table 1.** Pages and hand-drawn boxes per split and domain "
                "(medians per page)."
            ),
            mo.md(markdown_table(split_summary)),
        ]
    )
    return boxes, domains_all, pages


@app.cell
def _(boxes, domains_all, mo, pages, plots):
    _fig = plots.layout_distributions(boxes, pages, domains_all)
    _area = boxes.groupby("domain")["rel_area"].median()
    _per_page = (
        boxes.groupby(["domain", "page_id"], observed=True)
        .size()
        .groupby(level="domain", observed=True)
        .median()
    )
    _retailers = ["aldi-sued", "kaufland", "penny"]
    _ratio = _area[_retailers].median() / _area["train"]
    mo.vstack(
        [
            _fig,
            mo.md(
                f"""
    **Figure 1.** Empirical cumulative distributions of (a) box area relative to
    the page, (b) box aspect ratio and (c) boxes per page. A curve further to
    the left in (a) means smaller products.

    The supermarket layouts are not harder in the obvious way. Their products
    are *larger*, not smaller: the median supermarket box covers
    {_ratio:.1f} times the page share of the median training box. Their
    pages are also *less* crowded, with a median of
    {_per_page[_retailers].min():g} to {_per_page[_retailers].max():g}
    products against {_per_page["train"]:g} in training. The largest layout
    change among the Müller sets is test itself: the 2026 flyer has smaller
    products (median {_area["test"] / _area["train"]:.2f} times the training
    share) and more of them per page (median {_per_page["test"]:g}), yet
    the detector does well on it (chapter 5). Size and crowding are therefore
    unlikely to be the main reason for the unseen gap; chapter 7 tests this
    properly.
    """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Hyperparameter search

    The brief asks to "use the validation set to select model settings and
    detection thresholds". With 10 validation pages, a large search would fit
    the noise of those pages, so the search was kept small and every rule was
    fixed before it ran (D18):

    - **Stage 1** varies model size (YOLO11 n, s, m) and input size (1280,
      1600, 1920 px). The score is the best validation mAP50-95 over 150
      epochs. Differences up to 0.02 count as ties and go to the smaller,
      cheaper option.
    - **Stage 2** starts from the stage-1 winner and changes one setting at a
      time: 300 epochs, learning rate 0.001 or 0.005 (default 0.002), a frozen
      backbone (first 10 layers), and flyer-friendly augmentation (no
      horizontal flip, which mirrors text; milder colour jitter). A change is
      adopted only if it gains more than 0.02, and all adopted changes are then
      combined.

    All scores in this chapter are Ultralytics' validation scores, as logged
    by the search.
    """)
    return


@app.cell
def _(TUNING, load_stage, markdown_table, mo, pd):
    stage1 = load_stage(TUNING / "stage1.csv")
    stage2 = load_stage(TUNING / "stage2.csv")
    _done = {
        (str(r["weights"]).removesuffix(".pt"), int(r["imgsz"])): r
        for r in stage1.to_dict("records")
    }
    _planned = [
        (m, s)
        for m in ("yolo11n", "yolo11s", "yolo11m")
        for s in (1280, 1600, 1920)
        if (m, s) != ("yolo11m", 1920)
    ]
    _status = {
        ("yolo11n", 1920): "started, ran out of memory",
        ("yolo11s", 1600): "started, ran out of memory",
    }
    _rows = []
    for _model, _size in _planned:
        _r = _done.get((_model, _size))
        _rows.append(
            {
                "model": _model,
                "input px": _size,
                "status": "completed"
                if _r
                else _status.get((_model, _size), "removed from grid (memory)"),
                "best epoch": None if _r is None else int(_r["best_epoch"]),
                "val mAP50": None if _r is None else round(_r["mAP50"], 3),
                "val mAP50-95": None if _r is None else round(_r["mAP50-95"], 3),
                "minutes": None if _r is None else _r["train_minutes"],
            }
        )
    stage1_grid = pd.DataFrame(_rows)
    mo.vstack(
        [
            mo.md(
                "**Table 2.** Stage 1 as planned and as run. The planned grid had "
                "8 cells; the Mac (unified memory shared by CPU and GPU) completed 3."
            ),
            mo.md(markdown_table(stage1_grid)),
            mo.md(
                """
    Memory, not a deliberate choice, capped the search: two runs ran out of
    memory and the three remaining cells, which need even more, were removed
    (commit `e6712cf`). The comparison of model sizes is therefore limited to
    n versus s at 1280 px, and of input sizes to 1280 versus 1600 px for n.
    This is a limitation of the search, recorded in the limitations file.
    """
            ),
        ]
    )
    return stage1, stage2


@app.cell
def _(
    TUNING,
    learning_curve,
    markdown_table,
    mo,
    pd,
    plots,
    selection_optimism,
    stage1,
    stage2,
):
    _names = list(dict.fromkeys([*stage1["name"], *stage2["name"]]))
    curves = {n: learning_curve(TUNING / "runs" / n / "results.csv") for n in _names}
    _optimism = pd.DataFrame(
        {
            "run": _names,
            "best val mAP50-95": [
                round(curves[n]["mAP50-95"].max(), 3) for n in _names
            ],
            "best epoch": [
                int(curves[n].loc[curves[n]["mAP50-95"].idxmax(), "epoch"])
                for n in _names
            ],
            "mean of last 10 epochs": [
                round(curves[n]["mAP50-95"].tail(10).mean(), 3) for n in _names
            ],
            "best minus last 10": [
                round(selection_optimism(curves[n]), 3) for n in _names
            ],
        }
    )
    mo.vstack(
        [
            plots.learning_curves(curves, highlight="s2_final"),
            mo.md(
                """
    **Figure 2.** Validation mAP50-95 after every epoch for all nine runs
    (grey) and the final run (blue). Dots mark the epoch kept as `best.pt`.
    The dip in the first epochs is the warm-up after the new one-class head
    is attached (D15).
    """
            ),
            mo.md(
                "**Table 3.** How optimistic is the best epoch? The best score is "
                "the maximum over one noisy evaluation per epoch of the same 10 pages."
            ),
            mo.md(markdown_table(_optimism)),
        ]
    )
    return


@app.cell
def _(N_BOOT, RUN, SEED, SplitEval, mo, page_bootstrap, pages):
    val_pages = pages.loc[pages["split"] == "val", "page_id"].tolist()
    val_eval = SplitEval.from_dir(RUN / "eval_val", val_pages)
    val_noise = page_bootstrap(val_pages, val_eval.map50_95(), n_boot=N_BOOT, seed=SEED)
    noise_half_width = (val_noise.high - val_noise.low) / 2
    mo.md(
        f"""
    **How large is sampling noise on 10 pages?** Resampling the 10 validation
    pages gives, for the final model, val AP50-95 = {val_noise} (our own
    computation, see chapter 5). The 95 % interval is about
    ±{noise_half_width:.3f} wide. A difference between two runs on the *same*
    pages is less noisy than this, because both runs see the same easy and
    hard pages, so the band in Figure 3 is a conservative reference, not a
    significance test.
    """
    )
    return noise_half_width, val_eval


@app.cell
def _(TIE_MARGIN, mo, noise_half_width, plots, stage2):
    mo.vstack(
        [
            plots.stage2_effects(stage2, TIE_MARGIN, noise_half_width),
            mo.md(
                """
    **Figure 3.** Change in validation mAP50-95 relative to the stage-1
    winner. Green: adopted (gain above 0.02); blue: the combination; grey: not
    adopted.

    Two changes passed the rule: the lower learning rate (+0.022) and the
    frozen backbone (+0.035), and their combination `s2_final` scored +0.052.
    All single changes lie inside the sampling-noise band of one score, so the
    search cannot claim that any single change is a real improvement. A
    plausible reason why freezing helps is that with only 29 training pages,
    keeping the COCO-pretrained backbone fixed removes most of the parameters
    that could overfit; the lower learning rate acts in the same direction.
    The honest reading is: the final settings are *not worse* than the
    baseline and are consistent with a small-data regime; their val score is
    optimistic, because it is the best of about 14 runs on the same 10 pages
    (the winner's curse). Only test, in chapter 5, gives an unbiased number.
    """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo, plots, stage1):
    # Parameter counts published by Ultralytics for the 80-class COCO models (millions)
    _parameters = {"yolo11n": 2.6, "yolo11s": 9.4, "yolo11m": 20.1}
    mo.vstack(
        [
            mo.md(
                r"""
    ## 3 · Architecture: does a larger model help?

    YOLO11 is a one-stage detector: one network pass predicts boxes and
    scores densely on three feature maps (strides 8, 16 and 32), and
    non-maximum suppression removes duplicates. The sizes n, s and m share
    the architecture and differ in width and depth (2.6, 9.4 and 20.1 million
    parameters for the published 80-class models).
    """
            ),
            plots.accuracy_vs_cost(stage1, _parameters),
            mo.md(
                """
    **Figure 4.** Best validation mAP50-95 against training time for the
    three completed stage-1 runs; marker area grows with the number of
    parameters.

    The larger YOLO11s was *worse* than YOLO11n at the same input size and
    took more than twice as long. With 29 training pages, this is what one
    expects if capacity is not the bottleneck: the extra parameters add
    variance rather than accuracy. A larger input (1600 px) gained 0.007,
    within the tie margin, at 1.5 times the cost. The nano model at 1280 px
    is therefore both the cheapest and, within the noise, the best choice.
    """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Validation behaviour and the threshold

    A detector outputs boxes with confidences; the threshold decides which
    boxes are kept. For this project a missed product is costlier than a wrong
    box, because wrong crops can be removed by hand before the tile collection
    is built (the brief asks to document such filtering). The rule fixed in
    D16 is therefore **recall-first**: the highest recall whose precision is
    at least 0.80, ties going to the higher threshold.
    """)
    return


@app.cell
def _(
    BEST_F1_THRESHOLD,
    FROZEN_THRESHOLD,
    PRE_PEEK_THRESHOLD,
    RUN,
    mo,
    pd,
    plots,
):
    _table = pd.read_csv(RUN / "threshold.csv")
    _fig = plots.threshold_curves(
        _table,
        {
            f"Frozen, recall-first ({FROZEN_THRESHOLD:.2f})": FROZEN_THRESHOLD,
            f"Reference for unseen ({PRE_PEEK_THRESHOLD:.2f})": PRE_PEEK_THRESHOLD,
            f"Best F1 ({BEST_F1_THRESHOLD:.2f})": BEST_F1_THRESHOLD,
        },
    )
    _plateau = _table[_table["f1"] >= _table["f1"].max() - 0.01]["threshold"]
    _nearest = (_table["threshold"] - FROZEN_THRESHOLD).abs().idxmin()
    _f1_frozen = _table.loc[_nearest, "f1"]
    mo.vstack(
        [
            _fig,
            mo.md(
                f"""
    **Figure 5.** Precision, recall and F1 on the 10 validation pages against
    the threshold (IoU 0.5, from `threshold.csv`).

    F1 stays within 0.01 of its maximum for every threshold from
    {_plateau.min():.2f} to {_plateau.max():.2f}, so the best-F1 threshold is
    not a fragile optimum. The frozen threshold lies below this plateau on
    purpose (D16): a missed product is lost to the tile collection, while a
    wrong crop can be removed by hand before the collection is built. At
    {FROZEN_THRESHOLD:.2f} the validation F1 is {_f1_frozen:.3f}, against
    {_table["f1"].max():.3f} at best; this small loss buys the recall.

    The 0.30 line is not a choice for this model; it is the threshold fixed
    *before* anyone looked at unseen pages (D17), and unseen results are
    reported at it as well, as the leakage review required (L54).
    """
            ),
        ]
    )
    return


@app.cell
def _(
    FROZEN_THRESHOLD,
    mo,
    np,
    outcome_colour,
    plt,
    precision_recall_curve,
    val_eval,
):
    _p = val_eval.predictions
    _recall, _precision = precision_recall_curve(
        _p["confidence"].to_numpy(), _p["hit_050"].to_numpy(), len(val_eval.truths)
    )
    _kept = _p[(_p["confidence"] >= FROZEN_THRESHOLD) & _p["hit_050"]]
    _fig, (_a, _b) = plt.subplots(1, 2, figsize=(10, 3.4))
    _a.plot(_recall, _precision, color="#56B4E9")
    _at = (
        np.searchsorted(
            -np.sort(-_p["confidence"].to_numpy()), -FROZEN_THRESHOLD, side="right"
        )
        - 1
    )
    _a.plot(
        _recall[_at],
        _precision[_at],
        "o",
        color="black",
        label=f"threshold {FROZEN_THRESHOLD:.2f}",
    )
    _a.set_xlabel("Recall")
    _a.set_ylabel("Precision")
    _a.set_xlim(0, 1.02)
    _a.set_ylim(0, 1.02)
    _a.set_title("a  Precision-recall curve, val (IoU 0.5)")
    _a.legend(loc="lower left")
    _bins = np.linspace(0.5, 1, 26)
    _b.hist(
        _kept["clean"],
        bins=_bins,
        alpha=0.7,
        color=outcome_colour("hits"),
        label="clean: share of crop on the product",
    )
    _b.hist(
        _kept["complete"],
        bins=_bins,
        alpha=0.5,
        color="#0072B2",
        label="complete: share of product inside crop",
    )
    _b.set_xlabel("Crop score")
    _b.set_ylabel("Hits")
    _b.set_title("b  Quality of the crops that count as hits")
    _b.legend(loc="upper left", fontsize=8)
    mo.vstack(
        [
            _fig,
            mo.md(
                f"""
    **Figure 6.** (a) The full precision-recall curve on val with the frozen
    operating point. (b) For the {len(_kept)} hits at the frozen threshold, the
    share of the predicted box that lies on the product (*clean*, median
    {_kept["clean"].median():.2f}) and the share of the product inside the box
    (*complete*, median {_kept["complete"].median():.2f}). A hit is almost
    always a usable tile, so the threshold trades only *how many* products
    are found, not the quality of the crops.
    """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(FROZEN_THRESHOLD, freeze_state, mo, threshold_record):
    _c = threshold_record["chosen"]
    mo.callout(
        mo.md(
            f"""
    ### Freeze line

    Everything above was chosen on training and validation pages. Everything
    below is measured with these choices fixed:

    - model `s2_final`: YOLO11n, 1280 px input, learning rate 0.001, first
      10 layers frozen, best epoch by val mAP50-95;
    - threshold **{FROZEN_THRESHOLD:.2f}** (val precision {_c["precision"]:.3f},
      recall {_c["recall"]:.3f});
    - git tag `{freeze_state.tag}` on commit `{freeze_state.tag_commit[:10]}`.
    """
        ),
        kind="info",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Test: the 2026 Müller flyer

    **Metrics.** At the frozen threshold we report precision (the share of kept
    boxes that are products), recall (the share of products found) and F1, all
    with a match rule of IoU ≥ 0.5. Over all thresholds we report AP50 and
    AP50-95: the area under the precision-recall curve at IoU 0.5, and its
    average over IoU 0.50, 0.55, …, 0.95 (the COCO definition; with one class
    mAP equals AP).

    **Intervals.** Boxes on one page are not independent: a hard page loses
    many products at once. We therefore resample *pages* with replacement
    (2,000 times) and recompute each metric on all boxes of the drawn pages,
    then take the 2.5 and 97.5 % quantiles (percentile bootstrap). With 19 test
    pages from a single flyer, the interval describes page-to-page variation
    within that flyer; it cannot cover variation between flyers.

    **One definition of AP.** Every AP in this report is computed by our own
    code from the saved predictions with COCO's rules (101-point interpolation,
    greedy matching by confidence), so that AP, precision and recall come from
    the same boxes and can be bootstrapped. The frozen evaluation script also
    stores Ultralytics' own mAP in `metrics.json`; that file has to stay as it
    was produced at the freeze, so the value remains there but is not reported.
    The only Ultralytics scores in this notebook are the validation scores of
    the search chapter, which were the selection criterion during training.
    """)
    return


@app.cell
def _(RUN, SplitEval, add_hits_at_ious, freeze_state, load_eval, pages):
    assert freeze_state is not None  # chapters 5 to 7 require the freeze check
    test_pages = pages.loc[pages["split"] == "test", "page_id"].tolist()
    unseen_pages = pages.loc[pages["split"] == "unseen", "page_id"].tolist()
    _unseen_pred, _unseen_truth = load_eval(RUN / "eval_unseen")
    _unseen_pred = add_hits_at_ious(_unseen_pred, _unseen_truth)
    evals = {
        "test": SplitEval.from_dir(RUN / "eval_test", test_pages),
        "unseen": SplitEval(tuple(unseen_pages), _unseen_pred, _unseen_truth),
    }
    for _retailer in ("aldi-sued", "kaufland", "penny"):
        _ids = pages.loc[pages["domain"] == _retailer, "page_id"].tolist()
        evals[_retailer] = SplitEval(
            tuple(_ids),
            _unseen_pred[_unseen_pred["page_id"].isin(_ids)].reset_index(drop=True),
            _unseen_truth[_unseen_truth["page_id"].isin(_ids)].reset_index(drop=True),
        )
    return evals, test_pages


@app.cell
def _(
    FROZEN_THRESHOLD,
    RUN,
    boxes,
    evals,
    json,
    markdown_table,
    mo,
    np,
    pd,
    val_eval,
):
    _all = {"val": val_eval, **evals}
    _checks = []
    for _split in ("val", "test", "unseen"):
        _ev = _all[_split]
        _metrics = json.loads((RUN / f"eval_{_split}" / "metrics.json").read_text())
        _ids = np.array(_ev.pages)
        _at = next(
            r for r in _metrics["at_thresholds"] if r["threshold"] == FROZEN_THRESHOLD
        )
        _n_boxes = int(boxes["page_id"].isin(_ev.pages).sum())
        _checks += [
            (
                _split,
                "re-matching at IoU 0.5 reproduces the saved matches",
                bool(
                    (
                        _ev.predictions["hit_050"]
                        == _ev.predictions["truth_index"].notna()
                    ).all()
                ),
            ),
            (
                _split,
                "precision and recall equal metrics.json",
                bool(
                    np.isclose(_ev.precision(FROZEN_THRESHOLD)(_ids), _at["precision"])
                    and np.isclose(_ev.recall(FROZEN_THRESHOLD)(_ids), _at["recall"])
                ),
            ),
            (
                _split,
                "truths.csv has every box of the box files",
                len(_ev.truths) == _n_boxes == _metrics["hand_drawn_boxes"],
            ),
        ]
    integrity = pd.DataFrame(_checks, columns=["split", "check", "passed"])
    mo.stop(
        not integrity["passed"].all(),
        mo.callout(mo.md(markdown_table(integrity)), kind="danger"),
    )
    mo.vstack(
        [
            mo.md(
                "**Table 4.** Integrity checks: the notebook recomputes the "
                "evaluation from raw predictions and must agree with the "
                "evaluation script."
            ),
            mo.md(markdown_table(integrity)),
        ]
    )
    return


@app.cell
def _(
    EXTRACTION_THRESHOLD,
    FROZEN_THRESHOLD,
    N_BOOT,
    PRE_PEEK_THRESHOLD,
    SEED,
    SUMMARY_NAMES,
    evals,
    page_bootstrap_vector,
    val_eval,
):
    summaries = {}
    _unseen_domains = ("unseen", "aldi-sued", "kaufland", "penny")
    for _domain, _ev in {"val": val_eval, **evals}.items():
        _thresholds = [FROZEN_THRESHOLD]
        if _domain in ("val", "test", "unseen"):
            _thresholds.append(EXTRACTION_THRESHOLD)
        if _domain in _unseen_domains:
            _thresholds.append(PRE_PEEK_THRESHOLD)
        for _t in _thresholds:
            summaries[(_domain, _t)] = dict(
                zip(
                    SUMMARY_NAMES,
                    page_bootstrap_vector(
                        _ev.pages, _ev.summary(_t), n_boot=N_BOOT, seed=SEED
                    ),
                    strict=True,
                )
            )
    return (summaries,)


@app.cell
def _(DOMAIN_LABELS, pd):
    def results_table(summaries, keys):
        """Format bootstrap summaries as a table, one row per (domain, threshold)."""
        rows = []
        for domain, threshold in keys:
            s = summaries[(domain, threshold)]
            row = {
                "set": DOMAIN_LABELS.get(domain, "Unseen, all three"),
                "threshold": f"{threshold:.2f}",
                "precision": str(s["precision"]),
                "recall": str(s["recall"]),
                "F1": str(s["F1"]),
                "AP50": str(s["AP50"]),
                "AP50-95": str(s["AP50-95"]),
            }
            rows.append(row)
        return pd.DataFrame(rows)

    return (results_table,)


@app.cell
def _(
    EXTRACTION_THRESHOLD,
    FROZEN_THRESHOLD,
    markdown_table,
    mo,
    results_table,
    summaries,
):
    test_table = results_table(
        summaries,
        [
            ("val", FROZEN_THRESHOLD),
            ("val", EXTRACTION_THRESHOLD),
            ("test", FROZEN_THRESHOLD),
            ("test", EXTRACTION_THRESHOLD),
        ],
    )
    _t = summaries[("test", FROZEN_THRESHOLD)]
    _v = summaries[("val", FROZEN_THRESHOLD)]
    _x = summaries[("test", EXTRACTION_THRESHOLD)]
    mo.vstack(
        [
            mo.md(
                f"**Table 5.** Validation and test results at the frozen, "
                f"recall-first threshold ({FROZEN_THRESHOLD:.2f}) and at the "
                f"precision-first threshold that builds the automatic tile "
                f"collection ({EXTRACTION_THRESHOLD:.2f}, D21). Each cell: "
                "estimate [95 % page-bootstrap interval]. Precision, recall and "
                "F1 at IoU ≥ 0.5. AP does not depend on the threshold, so it is "
                "the same in both rows of a set."
            ),
            mo.md(markdown_table(test_table)),
            mo.md(
                f"""
    On the 2026 flyer the detector finds {_t["recall"].estimate:.1%} of the
    products, and {_t["precision"].estimate:.1%} of its boxes are products.
    Test is lower than val on every metric, as expected: val was used to pick
    the epoch, the settings and the threshold, so val numbers carry selection
    optimism, while test is two years later and was never looked at. The
    drop in recall (from {_v["recall"].estimate:.3f} to
    {_t["recall"].estimate:.3f}) is larger than the drop in precision, which
    means the threshold chosen on val keeps its precision on new pages but
    finds a smaller share of the products.

    At {EXTRACTION_THRESHOLD:.2f} the detector keeps fewer boxes: test
    precision rises to {_x["precision"].estimate:.3f} and recall falls to
    {_x["recall"].estimate:.3f}. This is the setting used to cut tiles,
    because a missed product costs nothing there (the flyer has hundreds),
    while every false positive becomes a bad tile.
    """
            ),
        ]
    )
    return


@app.cell
def _(FROZEN_THRESHOLD, IOU_THRESHOLDS, mo, plots, summaries):
    _curves = {
        d: [
            summaries[(d, FROZEN_THRESHOLD)][f"AP{round(t * 100)}"]
            for t in IOU_THRESHOLDS
        ]
        for d in ("val", "test")
    }
    _t = _curves["test"]
    _loss = [_t[0].estimate - a.estimate for a in _t]
    _strict = (_loss[8] + _loss[9]) / sum(_loss)
    mo.vstack(
        [
            plots.ap_against_iou(_curves, IOU_THRESHOLDS),
            mo.md(
                f"""
    **Figure 7.** AP as the matching rule tightens from IoU 0.50 to 0.95,
    with page-bootstrap bands. AP50-95 is the mean of these ten points.

    Test AP declines gradually, to {_t[5].estimate:.3f} at IoU 0.75, and
    collapses only above 0.85 (AP90 = {_t[8]}, AP95 = {_t[9]}). The two
    strictest thresholds alone account for {_strict:.0%} of the gap between
    AP50 and AP50-95. The detector therefore draws tight boxes, and most of
    what AP50-95 penalises happens where a few pixels decide and where the
    hand-drawn boxes themselves are not that precise (the annotation
    consistency study, D06, measures this).
    """
            ),
        ]
    )
    return


@app.cell
def _(FROZEN_THRESHOLD, error_breakdown, evals, mo, plots, val_eval):
    error_counts = {
        d: error_breakdown(e.predictions, e.truths, FROZEN_THRESHOLD)
        for d, e in {"val": val_eval, **evals}.items()
    }
    _t = error_counts["test"]
    mo.vstack(
        [
            plots.error_composition({d: error_counts[d] for d in ("val", "test")}),
            mo.md(
                f"""
    **Figure 8.** (a) What the kept boxes are: hits, localization errors (the
    box overlaps a product with 0.1 ≤ IoU < 0.5, so the product was seen but
    the box is off or a duplicate) and false positives on background. (b) The
    share of products missed. Error types simplified from Hoiem et al. (2012)
    and TIDE (Bolya et al., 2020).

    On test, {_t["hits"]} boxes are hits, {_t["localization"]} are
    localization errors and {_t["false_positives"]} fire on background;
    {_t["missed"]} products are missed. Localization errors are
    {_t["localization"] / (_t["localization"] + _t["false_positives"]):.0%}
    of the wrong boxes: most wrong boxes are *on* a product but cut
    differently from the hand-drawn box. The random sample in Figure 10 shows
    both kinds: one box spanning a set of several products, and boxes that
    cut off part of a product or take in its neighbour. Some of these may
    still be usable crops for the downstream task, so precision at IoU 0.5 is
    a conservative measure of usable yield.
    """
            ),
        ]
    )
    return (error_counts,)


@app.cell
def _(boxes, np):
    # Size bins fixed on the TRAINING boxes only, so test and unseen cannot
    # influence where the bins lie.
    size_edges = np.quantile(
        boxes.loc[boxes["domain"] == "train", "log_area"], [0.25, 0.5, 0.75]
    )
    size_labels = [
        f"< {10 ** size_edges[0]:.4f}",
        f"{10 ** size_edges[0]:.4f}–{10 ** size_edges[1]:.4f}",
        f"{10 ** size_edges[1]:.4f}–{10 ** size_edges[2]:.4f}",
        f"> {10 ** size_edges[2]:.4f}",
    ]
    return size_edges, size_labels


@app.cell
def _(
    FROZEN_THRESHOLD,
    N_BOOT,
    SEED,
    binned_recall,
    boxes,
    evals,
    np,
    pd,
    size_edges,
    val_eval,
):
    def recall_by_size(domains):
        """Recall per training-quartile size bin for the given domains."""
        parts = []
        sets = {"val": val_eval, **evals}
        for domain in domains:
            truths = sets[domain].truths.merge(
                boxes[["page_id", "truth_index", "log_area"]],
                on=["page_id", "truth_index"],
            )
            truths["size_bin"] = np.digitize(truths["log_area"], size_edges)
            table = binned_recall(truths, "size_bin", FROZEN_THRESHOLD, N_BOOT, SEED)
            parts.append(table.assign(domain=domain))
        return pd.concat(parts, ignore_index=True)

    return (recall_by_size,)


@app.cell
def _(mo, plots, recall_by_size, size_labels):
    _table = recall_by_size(["val", "test"])
    _test = _table[_table["domain"] == "test"].set_index("bin")
    _small = _test.loc[0, "interval"]
    _share = _test.loc[0, "n"] / _test["n"].sum()
    mo.vstack(
        [
            plots.recall_by_bin(
                _table,
                size_labels,
                "Box area / page area (bins = quartiles of training boxes)",
            ),
            mo.md(
                f"""
    **Figure 9.** Recall at the frozen threshold by product size, val and
    test. The bins are the quartiles of the *training* boxes, fixed before
    looking at test.

    Recall is high in every size bin. The one visible weakness is the
    smallest training quartile on test, recall {_small}; with its smaller
    products (Figure 1), the 2026 flyer has {_share:.0%} of its boxes in
    this bin. Size is therefore a
    modest factor on the detector's own domain, and since the supermarket
    products are larger rather than smaller, it cannot explain much of the
    unseen gap; Figure 14 checks this directly.
    """
            ),
        ]
    )
    return


@app.cell
def _(FROZEN_THRESHOLD, evals, page_scores, test_pages):
    test_page_scores = page_scores(
        evals["test"].predictions, evals["test"].truths, test_pages, FROZEN_THRESHOLD
    ).sort_values(["f1", "page_id"], ascending=[False, True], ignore_index=True)
    return (test_page_scores,)


@app.cell
def _(BOXES, FROZEN_THRESHOLD, IMAGES, draw_outcomes, read_boxes, read_rgb):
    def draw_page(split_eval, page_id, threshold=FROZEN_THRESHOLD):
        """Return the page with hits and errors drawn at the threshold."""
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


@app.cell
def _(draw_page, evals, mo, plots, test_page_scores):
    _n = len(test_page_scores)
    _picks = {"best": 0, "median": _n // 2, "worst": _n - 1}
    _images, _titles = [], []
    for _name, _i in _picks.items():
        _row = test_page_scores.iloc[_i]
        _images.append(draw_page(evals["test"], _row["page_id"]))
        _titles.append(
            f"{_name} page by F1: {_row['page_id'].split('_')[-1]}\n"
            f"P {_row['precision']:.2f} · R {_row['recall']:.2f} · F1 {_row['f1']:.2f}"
        )
    mo.vstack(
        [
            mo.md(
                """
    ### Examples, chosen by rule

    To avoid cherry-picking, examples are chosen by a rule fixed in advance:
    the test pages with the highest, the median and the lowest F1 at the
    frozen threshold. Green: hits; orange: localization errors; red: false
    positives; blue: missed products.
    """
            ),
            plots.image_grid(_images, _titles, columns=3, height=5.5),
        ]
    )
    return


@app.cell
def _(mo, test_pages):
    test_page_picker = mo.ui.dropdown(
        test_pages, value=test_pages[0], label="Test page"
    )
    test_page_picker
    return (test_page_picker,)


@app.cell
def _(draw_page, evals, mo, plt, test_page_picker, test_page_scores):
    _row = test_page_scores.set_index("page_id").loc[test_page_picker.value]
    _fig, _ax = plt.subplots(figsize=(7, 9))
    _ax.imshow(draw_page(evals["test"], test_page_picker.value))
    _ax.axis("off")
    _ax.set_title(
        f"{test_page_picker.value}: {int(_row['boxes'])} products, "
        f"P {_row['precision']:.2f}, R {_row['recall']:.2f}"
    )
    mo.vstack([_fig, mo.md("Browse any test page with the selector above.")])
    return


@app.cell
def _(FROZEN_THRESHOLD, IMAGES, SEED, crop, np, read_rgb):
    def crop_gallery(split_eval, per_kind=6, threshold=FROZEN_THRESHOLD, seed=SEED):
        """Return crops of each outcome kind, drawn at random with a fixed seed."""
        p = split_eval.predictions[split_eval.predictions["confidence"] >= threshold]
        t = split_eval.truths
        kinds = {
            "hits": p[p["hit_050"]],
            "localization": p[~p["hit_050"] & (p["best_iou_any_truth"] >= 0.1)],
            "false_positives": p[~p["hit_050"] & (p["best_iou_any_truth"] < 0.1)],
            "missed": t[~(t["found_by_confidence"].fillna(-1) >= threshold)],
        }
        rng = np.random.default_rng(seed)
        images, titles = [], []
        cache = {}
        for kind, frame in kinds.items():
            rows = frame.iloc[rng.permutation(len(frame))[:per_kind]]
            for row in rows.itertuples():
                if row.page_id not in cache:
                    cache[row.page_id] = read_rgb(str(IMAGES / f"{row.page_id}.png"))
                box = (row.xmin, row.ymin, row.xmax, row.ymax)
                images.append(crop(cache[row.page_id], box, margin=0.15))
                titles.append(kind.replace("_", " "))
        return images, titles

    return (crop_gallery,)


@app.cell
def _(crop_gallery, evals, mo, plots):
    _images, _titles = crop_gallery(evals["test"])
    mo.vstack(
        [
            plots.image_grid(_images, _titles, columns=6, height=2.2),
            mo.md(
                """
    **Figure 10.** Six crops per outcome on test, drawn at random with seed
    2026 (rows: hits, localization errors, false positives, missed products).
    """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Unseen retailers: Aldi Süd, Kaufland, Penny

    The same frozen model and the same metrics are applied to 57 pages from
    three supermarket chains that appear nowhere in training, validation or
    test. Results are reported at two thresholds: the frozen 0.14, and 0.30,
    which was fixed before an early model was run on these pages (D17). The
    early look is disclosed (L53, L54); nothing was tuned on these pages.
    """)
    return


@app.cell
def _(
    EXTRACTION_THRESHOLD,
    FROZEN_THRESHOLD,
    PRE_PEEK_THRESHOLD,
    markdown_table,
    mo,
    results_table,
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
    unseen_table = results_table(summaries, _keys)
    mo.vstack(
        [
            mo.md(
                "**Table 6.** Unseen retailers against test. Each cell: estimate "
                "[95 % page-bootstrap interval]."
            ),
            mo.md(markdown_table(unseen_table)),
        ]
    )
    return


@app.cell
def _(FROZEN_THRESHOLD, mo, pd, plots, summaries):
    _rows = [
        {"domain": d, "metric": m, "interval": summaries[(d, FROZEN_THRESHOLD)][m]}
        for m in ("recall", "precision", "AP50")
        for d in ("val", "test", "aldi-sued", "kaufland", "penny")
    ]
    mo.vstack(
        [
            plots.interval_forest(pd.DataFrame(_rows)),
            mo.md(
                """
    **Figure 11.** Recall and precision at the frozen threshold and AP50, with
    95 % page-bootstrap intervals, from validation to each unseen retailer.
    """
            ),
        ]
    )
    return


@app.cell
def _(
    FROZEN_THRESHOLD,
    N_BOOT,
    SEED,
    difference_bootstrap,
    evals,
    markdown_table,
    mo,
    pd,
):
    _rows = []
    for _name, _make in (
        ("recall", lambda e: e.recall(FROZEN_THRESHOLD)),
        ("precision", lambda e: e.precision(FROZEN_THRESHOLD)),
        ("AP50", lambda e: e.ap(0.5)),
    ):
        _gap = difference_bootstrap(
            evals["test"].pages,
            _make(evals["test"]),
            evals["unseen"].pages,
            _make(evals["unseen"]),
            n_boot=N_BOOT,
            seed=SEED,
        )
        _rows.append({"metric": _name, "unseen minus test": str(_gap)})
    gap_table = pd.DataFrame(_rows)
    mo.vstack(
        [
            mo.md(
                "**Table 7.** The generalisation gap: unseen (all three retailers) "
                "minus test, with a 95 % interval from resampling both page sets "
                "independently."
            ),
            mo.md(markdown_table(gap_table)),
        ]
    )
    return (gap_table,)


@app.cell
def _(error_counts, evals, mo, plots):
    _u = error_counts["unseen"]
    _t = error_counts["test"]
    _n = {d: len(evals[d].pages) for d in ("test", "unseen")}
    _share = lambda c, k: c[k] / (c["hits"] + c["localization"] + c["false_positives"])  # noqa: E731
    mo.vstack(
        [
            plots.error_composition(
                {
                    d: error_counts[d]
                    for d in ("val", "test", "aldi-sued", "kaufland", "penny")
                }
            ),
            mo.md(
                f"""
    **Figure 12.** Error composition at the frozen threshold, from val to each
    unseen retailer.

    The gap has two sides. Many more products are missed (blue), and among
    the kept boxes the share of false positives on background rises from
    {_share(_t, "false_positives"):.1%} on test to
    {_share(_u, "false_positives"):.1%} on unseen, while localization errors
    go from {_share(_t, "localization"):.1%} to
    {_share(_u, "localization"):.1%}. Per page, background false positives
    rise from {_t["false_positives"] / _n["test"]:.1f} to
    {_u["false_positives"] / _n["unseen"]:.1f}, while localization errors
    fall from {_t["localization"] / _n["test"]:.1f} to
    {_u["localization"] / _n["unseen"]:.1f}. The median pages in Figure 13 show
    what the new false positives look like: a brand logo, a discount badge, a
    promotional backpack and a styled plate of chocolates, all object-like
    shapes that never occur as background on a Müller page. This error shape
    says which explanations to test: how products look (misses) and an
    unfamiliar page design (false positives).
    """
            ),
        ]
    )
    return


@app.cell
def _(
    DOMAIN_LABELS,
    FROZEN_THRESHOLD,
    draw_page,
    evals,
    mo,
    page_scores,
    plots,
):
    _images, _titles = [], []
    for _retailer in ("aldi-sued", "kaufland", "penny"):
        _ev = evals[_retailer]
        _scores = page_scores(
            _ev.predictions, _ev.truths, list(_ev.pages), FROZEN_THRESHOLD
        )
        _scores = _scores.sort_values(["f1", "page_id"], ignore_index=True)
        _row = _scores.iloc[len(_scores) // 2]
        _images.append(draw_page(_ev, _row["page_id"]))
        _titles.append(
            f"{DOMAIN_LABELS[_retailer]}: median page by F1\n"
            f"P {_row['precision']:.2f} · R {_row['recall']:.2f}"
        )
    mo.vstack(
        [
            plots.image_grid(_images, _titles, columns=3, height=5.5),
            mo.md(
                "**Figure 13.** The median page by F1 of each unseen retailer, "
                "same colours as before."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7 · Why the detector struggles on unseen retailers

    "The pages look different" is not an explanation. This chapter asks *how*
    they differ and *which* differences go together with the errors, at three
    levels, then joins them in one model:

    1. **Layout** (7.1): are the products smaller, differently shaped or more
       crowded? Measured on the hand-drawn boxes.
    2. **Learned features** (7.2): does the network itself represent
       supermarket pages and products differently? Measured inside the frozen
       detector.
    3. **Errors** (7.3): which of these properties explain whether a product
       is found? A regression on every hand-drawn box.
    4. **Confidence** (7.4): does the confidence still mean the same thing,
       so that the threshold transfers?

    All of this only *describes* the frozen model; nothing feeds back into it.
    """)
    return


@app.cell
def _(boxes, markdown_table, mo, shift_distances):
    _features = ["log_area", "log_aspect", "boxes_on_page", "max_iou_other", "nn_gap"]
    _distances = (
        shift_distances(boxes, _features)
        .set_index("domain")
        .loc[["val", "test", "aldi-sued", "kaufland", "penny"]]
    )
    layout_shift = _distances.round(2).reset_index()
    _d = _distances
    _r = _distances.loc[["aldi-sued", "kaufland", "penny"]]
    _names = {
        "log_area": "size",
        "log_aspect": "shape",
        "boxes_on_page": "products per page",
        "max_iou_other": "overlap with neighbour",
        "nn_gap": "gap to nearest product",
    }
    mo.vstack(
        [
            mo.md(
                r"""
    ### 7.1 Layout: a real shift, but in the harmless direction

    For each layout feature we compute the Wasserstein-1 distance between its
    distribution in a domain and in the training boxes, in units of the
    feature's standard deviation in training. It is the average distance
    values must move to turn one distribution into the other: 0 means the
    same distribution, 1 means a shift of about one standard deviation.
    """
            ),
            mo.md(
                "**Table 8.** Layout shift from the training boxes (Wasserstein-1, "
                "in training standard deviations)."
            ),
            mo.md(markdown_table(layout_shift.rename(columns=_names))),
            mo.md(
                f"""
    The distance has no sign, so Table 8 is read together with Figure 1.
    The supermarket pages are as far from training in product size as the
    2026 Müller flyer ({_r["log_area"].min():.2f} to
    {_r["log_area"].max():.2f} SD against {_d.loc["test", "log_area"]:.2f}),
    but in the opposite direction: larger products on less crowded pages,
    where test has smaller products on more crowded pages. Since the
    detector does well on test, a layout shift of this size is not by itself
    harmful. Each retailer also has its own signature: Kaufland's products
    sit further apart ({_d.loc["kaufland", "nn_gap"]:.2f} SD) and Penny's
    overlap their neighbours more ({_d.loc["penny", "max_iou_other"]:.2f}
    SD) than training products.
    """
            ),
        ]
    )
    return (layout_shift,)


@app.cell
def _(mo, plots, recall_by_size, size_labels):
    unseen_size_recall = recall_by_size(["test", "aldi-sued", "kaufland", "penny"])
    _u = unseen_size_recall[unseen_size_recall["domain"] != "test"]
    _big = _u.loc[_u["bin"] >= 1, "n"].sum() / _u["n"].sum()
    mo.vstack(
        [
            plots.recall_by_bin(
                unseen_size_recall,
                size_labels,
                "Box area / page area (bins = quartiles of training boxes)",
            ),
            mo.md(
                f"""
    **Figure 14.** Recall by product size for test and each unseen retailer,
    in the same training-quartile bins as Figure 9.

    Comparing like with like is the point of this figure: if unseen recall
    were low only because of product size, the unseen points would meet the
    test points within each bin. They do not. In the three upper bins, which
    hold {_big:.0%} of the supermarket products, every retailer stays below
    test. Only the smallest bin is mixed, and it holds few supermarket
    products, hence the wide intervals. Size does not explain the gap.
    """
            ),
        ]
    )
    return


@app.cell
def _(RUN, json, mo, np, pd):
    _path = RUN / "analysis" / "features.npz"
    mo.stop(
        not _path.exists(),
        mo.callout(
            mo.md(
                "Run `uv run python scripts/extract_features.py --run "
                "runs/detect/s2_final` to compute the feature vectors."
            ),
            kind="warn",
        ),
    )
    _data = np.load(_path)
    feature_record = json.loads((RUN / "analysis" / "features.json").read_text())
    page_features = {
        k: pd.DataFrame(_data[f"page_{k}"], index=_data["page_ids"])
        for k in ("backbone", "neck")
    }
    _index = pd.MultiIndex.from_arrays(
        [_data["box_page_ids"], _data["box_truth_index"]],
        names=["page_id", "truth_index"],
    )
    box_features = {
        k: pd.DataFrame(_data[f"box_{k}"], index=_index) for k in ("backbone", "neck")
    }
    return box_features, feature_record, page_features


@app.cell
def _(
    SEED,
    box_features,
    domain_separability,
    markdown_table,
    mo,
    page_features,
    pages,
    pd,
):
    _domain_of = pages.set_index("page_id")["domain"]
    _rows = []
    for _layer in ("backbone", "neck"):
        _pf = page_features[_layer]
        _bf = box_features[_layer]
        _box_domain = _domain_of.loc[_bf.index.get_level_values("page_id")].to_numpy()
        _page_domain = _domain_of.loc[_pf.index].to_numpy()
        for _other in ("val", "test", "aldi-sued", "kaufland", "penny"):
            _pages_sep = domain_separability(
                _pf[_page_domain == "train"].to_numpy(),
                _pf[_page_domain == _other].to_numpy(),
                seed=SEED,
            )
            _ref = _bf[_box_domain == "train"]
            _oth = _bf[_box_domain == _other]
            _boxes_sep = domain_separability(
                _ref.to_numpy(),
                _oth.to_numpy(),
                _ref.index.get_level_values("page_id").to_numpy(),
                _oth.index.get_level_values("page_id").to_numpy(),
                seed=SEED,
            )
            _rows.append(
                {
                    "layers": _layer,
                    "domain vs train": _other,
                    "pages: d_A": round(_pages_sep.proxy_a_distance, 2),
                    "pages: AUC": round(_pages_sep.auc, 2),
                    "products: d_A": round(_boxes_sep.proxy_a_distance, 2),
                    "products: AUC": round(_boxes_sep.auc, 2),
                }
            )
    separability = pd.DataFrame(_rows)
    _b = separability[separability["layers"] == "backbone"].set_index("domain vs train")
    _retailers = ["aldi-sued", "kaufland", "penny"]
    mo.vstack(
        [
            mo.md(
                r"""
    ### 7.2 Learned features: how different do the pages look to the network?

    Every page and every hand-drawn product is described by vectors taken from
    inside the frozen detector (`scripts/extract_features.py`): the average of
    a feature map over the page, or over the product's box (RoIAlign). Two
    layer sets are used. The **backbone** layers (4, 6, 9) were frozen during
    fine-tuning and still hold the COCO-pretrained representation, so they
    are not biased towards our training pages. The **neck** layers (16, 19,
    22) feed the detection head and were fine-tuned.

    A linear classifier (standardisation, PCA to 32 dimensions, logistic
    regression) tries to tell training features from another domain's. Its
    cross-validated balanced error ε gives the proxy A-distance
    $d_\mathcal{A} = 2(1-2\varepsilon)$ (Ben-David et al., 2010): 0 if the
    domains are indistinguishable, 2 if perfectly separable. For products,
    folds are grouped by page, so the classifier cannot win by recognising a
    page it has seen.
    """
            ),
            mo.md(
                "**Table 9.** Separability of each domain from the training data in "
                "the detector's feature space (5-fold cross-validation)."
            ),
            mo.md(markdown_table(separability)),
            mo.md(
                f"""
    Two readings matter. At page level almost every domain is separable from
    training, the 2026 test flyer included (backbone d_A
    {_b.loc["test", "pages: d_A"]}), yet the detector works well on test. A
    new page design, which a linear classifier detects easily even from 10
    to 20 pages per domain, is therefore not by itself a reason for failure.
    At product level, which is what the detector has to recognise, the test
    products are only moderately separable (d_A
    {_b.loc["test", "products: d_A"]}, AUC {_b.loc["test", "products: AUC"]}),
    while supermarket products are almost perfectly separable (d_A
    {_b.loc[_retailers, "products: d_A"].min()} to
    {_b.loc[_retailers, "products: d_A"].max()}, AUC
    {_b.loc[_retailers, "products: AUC"].min()} to
    {_b.loc[_retailers, "products: AUC"].max()}). To the network, supermarket
    products are a different kind of object, not just products on a
    different page. The frozen backbone shows this as clearly as the
    fine-tuned neck, so the difference is already present in the
    COCO-pretrained features and is not an artefact of fine-tuning.
    """
            ),
        ]
    )
    return (separability,)


@app.cell
def _(SEED, box_features, mo, pages, plots, tsne_map):
    _domain_of = pages.set_index("page_id")["domain"]
    _bf = box_features["backbone"]
    _labels = _domain_of.loc[_bf.index.get_level_values("page_id")].to_numpy()
    _order = {
        "train": 0,
        "val": 1,
        "test": 2,
        "aldi-sued": 3,
        "kaufland": 4,
        "penny": 5,
    }
    _sort = sorted(range(len(_labels)), key=lambda i: _order[_labels[i]])
    _xy = tsne_map(_bf.to_numpy()[_sort], seed=SEED)
    mo.vstack(
        [
            plots.scatter_map(
                _xy,
                _labels[_sort],
                "Products in the frozen backbone's feature space (t-SNE)",
            ),
            mo.md(
                """
    **Figure 15.** t-SNE map of all hand-drawn products, from the frozen
    backbone features (PCA to 50 dimensions first; perplexity 30; seed 2026).
    t-SNE preserves neighbourhoods, not distances or cluster sizes, so the map
    illustrates Table 9 and proves nothing on its own.
    """
            ),
        ]
    )
    return


@app.cell
def _(DOMAIN_LABELS, box_features, boxes, knn_shift, mo, pages, plt):
    _domain_of = pages.set_index("page_id")["domain"]
    _bf = box_features["backbone"]
    _box_domain = _domain_of.loc[_bf.index.get_level_values("page_id")].to_numpy()
    _train = _bf[_box_domain == "train"].to_numpy()
    _scores = knn_shift(_train, _bf.to_numpy(), k=10)
    _is_train = _box_domain == "train"
    _scores[_is_train] = knn_shift(_train, _train, k=10, query_is_reference=True)
    product_shift = (
        _bf.index.to_frame(index=False)
        .assign(shift=_scores, domain=_box_domain)
        .merge(boxes[["page_id", "truth_index"]], on=["page_id", "truth_index"])
    )
    _order = ["train", "val", "test", "aldi-sued", "kaufland", "penny"]
    _fig, _ax = plt.subplots(figsize=(7, 3.2))
    _ax.boxplot(
        [product_shift.loc[product_shift["domain"] == d, "shift"] for d in _order],
        tick_labels=[DOMAIN_LABELS[d].split(" (")[0] for d in _order],
        showfliers=False,
        medianprops={"color": "black"},
    )
    _ax.set_ylabel("Mean cosine distance to\n10 nearest training products")
    _ax.set_title("How unfamiliar is each product to the frozen backbone?")
    mo.vstack(
        [
            _fig,
            mo.md(
                """
    **Figure 16.** Per-product shift score: the mean cosine distance from a
    product's backbone vector to its 10 nearest training products (for
    training products, leaving out the product itself). Boxes show quartiles.
    This score enters the error model as a measure of how unfamiliar a
    product looks.
    """
            ),
        ]
    )
    return (product_shift,)


@app.cell
def _(FROZEN_THRESHOLD, boxes, evals, np, pd, product_shift, standardise):
    _parts = []
    for _domain in ("test", "aldi-sued", "kaufland", "penny"):
        _parts.append(evals[_domain].truths.assign(domain=_domain))
    _t = pd.concat(_parts, ignore_index=True)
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
    ).merge(
        product_shift[["page_id", "truth_index", "shift"]],
        on=["page_id", "truth_index"],
    )
    _t["found"] = (_t["found_by_confidence"].fillna(-1.0) >= FROZEN_THRESHOLD).astype(
        int
    )
    _t["unseen"] = (_t["domain"] != "test").astype(int)
    _t["log_boxes_on_page"] = np.log(_t["boxes_on_page"])
    _t["overlaps"] = (_t["max_iou_other"] > 0).astype(int)
    model_terms_layout = ["log_area", "log_aspect", "log_boxes_on_page", "overlaps"]
    regression_data = standardise(
        _t, ["log_area", "log_aspect", "log_boxes_on_page", "shift"]
    )
    return model_terms_layout, regression_data


@app.cell
def _(
    fit_logit,
    markdown_table,
    mo,
    model_terms_layout,
    pd,
    regression_data,
    variance_inflation,
):
    _specs = {
        "M0: retailer only": ["unseen"],
        "M1: + layout": [*model_terms_layout, "unseen"],
        "M2: + feature shift": [*model_terms_layout, "shift", "unseen"],
    }
    models = {
        n: fit_logit(regression_data, "found", t, "page_id", n)
        for n, t in _specs.items()
    }
    term_labels = {
        "unseen": "unseen retailer (vs test)",
        "log_area": "size (log area, per SD)",
        "log_aspect": "shape (log aspect, per SD)",
        "log_boxes_on_page": "products on page (log, per SD)",
        "overlaps": "overlaps a neighbour (yes)",
        "shift": "feature shift (per SD)",
    }
    _rows = []
    for _name, _model in models.items():
        for _r in _model.coefficients.to_dict("records"):
            _rows.append(
                {
                    "model": _name,
                    "term": term_labels[_r["term"]],
                    "odds ratio [95 % CI]": (
                        f"{_r['odds_ratio']:.2f} [{_r['low']:.2f}, {_r['high']:.2f}]"
                    ),
                    "p": f"{_r['p_value']:.3g}",
                }
            )
    _fit = pd.DataFrame(
        [
            {
                "model": m.name,
                "boxes": m.n,
                "McFadden R²": round(m.pseudo_r2, 3),
                "AUC": round(m.auc, 3),
            }
            for m in models.values()
        ]
    )
    vif = variance_inflation(regression_data, [*model_terms_layout, "shift", "unseen"])
    mo.vstack(
        [
            mo.md(
                r"""
    ### 7.3 Which properties explain the misses?

    Every hand-drawn box on the test and unseen pages is either found at the
    frozen threshold (1) or missed (0). A logistic regression models

    $$\operatorname{logit} P(\text{found}) = \beta_0 + \beta^\top x +
    \beta_u \,\mathbb{1}[\text{unseen retailer}],$$

    where $x$ holds size, shape, products per page, overlap with a neighbour
    and the feature-shift score, standardised so that odds ratios read "per
    standard deviation". Models are nested: M0 has only the retailer
    indicator, M1 adds layout, M2 adds feature shift. If $\beta_u$ moves
    towards 0 (odds ratio towards 1) as properties are added, those
    properties account for part of the gap. Standard errors are clustered by
    page (Liang and Zeger, 1986), the regression analogue of the page
    bootstrap.
    """
            ),
            mo.md(
                "**Table 10.** Odds ratios of being found, with page-clustered "
                "95 % intervals."
            ),
            mo.md(markdown_table(pd.DataFrame(_rows))),
            mo.md(
                "**Table 11.** Fit of the three models and variance inflation "
                "factors (VIF) of the predictors in M2."
            ),
            mo.hstack(
                [
                    mo.md(markdown_table(_fit)),
                    mo.md(
                        markdown_table(
                            vif.round(2).reset_index().rename(columns={"index": "term"})
                        )
                    ),
                ]
            ),
        ]
    )
    return models, term_labels


@app.cell
def _(mo, models, plots, term_labels):
    _m0 = models["M0: retailer only"].coefficients.set_index("term").loc["unseen"]
    _c = models["M2: + feature shift"].coefficients.set_index("term")
    _m2 = _c.loc["unseen"]
    _auc = {name: m.auc for name, m in models.items()}
    mo.vstack(
        [
            plots.odds_ratio_forest(
                models["M2: + feature shift"].coefficients,
                term_labels,
                "M2: odds ratios of being found",
            ),
            mo.md(
                f"""
    **Figure 17.** Odds ratios of model M2 with page-clustered 95 % intervals,
    on a log scale.

    The odds ratio of the unseen indicator moves from {_m0.odds_ratio:.2f}
    [{_m0.low:.2f}, {_m0.high:.2f}] in M0 to {_m2.odds_ratio:.2f}
    [{_m2.low:.2f}, {_m2.high:.2f}] in M2, and its interval now includes 1.
    What carries the effect is the feature-shift score: a shift score one
    standard deviation higher multiplies the odds of being found by
    {_c.loc["shift"].odds_ratio:.2f}
    [{_c.loc["shift"].low:.2f}, {_c.loc["shift"].high:.2f}], at equal size,
    shape and crowding, and adding it raises the in-sample AUC from
    {_auc["M1: + layout"]:.2f} to {_auc["M2: + feature shift"]:.2f}. Size
    itself has no clear effect ({_c.loc["log_area"].odds_ratio:.2f}
    [{_c.loc["log_area"].low:.2f}, {_c.loc["log_area"].high:.2f}]), in line
    with Figure 14. Two layout terms do matter: wider boxes are found less
    often ({_c.loc["log_aspect"].odds_ratio:.2f} per SD of log aspect;
    supermarket boxes are wider than Müller boxes, Figure 1b), and so are
    boxes that overlap a neighbour ({_c.loc["overlaps"].odds_ratio:.2f}).
    Two cautions keep this honest.
    First, logistic coefficients are not collapsible: adding a predictor
    changes the scale of the others even without confounding (Mood, 2010), so
    the change in the unseen coefficient is a description, not an exact share
    of the gap "explained". Second, the retailers differ in many ways at once
    (fonts, printing, product types, annotation difficulty), so the model
    shows which measured properties *go together* with misses, not what
    *causes* them.
    """
            ),
        ]
    )
    return


@app.cell
def _(
    FROZEN_THRESHOLD,
    N_BOOT,
    SEED,
    evals,
    mo,
    page_bootstrap,
    plots,
    reliability_table,
):
    _edges = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0]
    _tables, _eces = {}, {}
    for _domain in ("test", "aldi-sued", "kaufland", "penny"):
        _p = evals[_domain].predictions
        _tables[_domain] = reliability_table(
            _p["confidence"].to_numpy(), _p["hit_050"].to_numpy(), _edges
        )
        _eces[_domain] = page_bootstrap(
            evals[_domain].pages, evals[_domain].ece(_edges), n_boot=N_BOOT, seed=SEED
        )
    _wrong = {}
    for _domain in ("test", "unseen"):
        _p = evals[_domain].predictions
        _kept = _p[_p["confidence"] >= FROZEN_THRESHOLD]
        _wrong[_domain] = (~_kept["hit_050"]).sum() / len(evals[_domain].pages)
    _per_page = evals["unseen"].truths.groupby("page_id").size().median()
    mo.vstack(
        [
            mo.md(
                r"""
    ### 7.4 Does the confidence still mean the same thing?

    A threshold set on val transfers only if a confidence of, say, 0.5 means
    roughly the same chance of being a product on new pages. A reliability
    diagram plots, per confidence bin, the share of boxes that are hits
    against the mean confidence; the expected calibration error (ECE) is the
    box-weighted mean gap (Naeini et al., 2015; for detectors, Küppers et al.,
    2020). Boxes below 0.05 are left out: they are almost all background and
    would dominate the counts.
    """
            ),
            mo.hstack(
                [
                    plots.reliability_diagrams(_tables, _eces),
                    plots.confidence_histograms(
                        {d: evals[d].predictions for d in ("test", "unseen")},
                        FROZEN_THRESHOLD,
                    ),
                ],
                widths=[1, 1.6],
            ),
            mo.md(
                f"""
    **Figure 18.** Left: reliability diagrams with ECE [95 % page-bootstrap
    interval]; bins with fewer than 10 boxes are not drawn but count in the
    ECE. Right: confidence of hits and wrong boxes (all boxes that are not
    hits) on test and on the three retailers together; overlapping bars
    appear darker, and the vertical line is the frozen threshold.

    Calibration in the sense of ECE has not clearly broken: the retailers'
    intervals overlap the test interval, although Kaufland and Penny lie
    below the diagonal in the bins between 0.65 and 0.85. The decisive number
    is a different one. Above the frozen threshold the detector keeps
    {_wrong["test"]:.1f} wrong boxes per page on test and
    {_wrong["unseen"]:.1f} on the supermarket pages, and above 0.5 about
    half of them remain on both. Wrong boxes are thus about as frequent per
    page as on Müller pages, but they are shared among far fewer products
    and fewer hits (median {_per_page:g} products per supermarket page), so
    each one costs more precision. A different threshold cannot fix this
    without new labelled pages from these retailers, and choosing it on the
    unseen pages would be tuning on the evaluation set.
    """
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(
    FROZEN_THRESHOLD,
    gap_table,
    layout_shift,
    markdown_table,
    mo,
    models,
    pd,
    separability,
    summaries,
):
    _t = summaries[("test", FROZEN_THRESHOLD)]
    _u = summaries[("unseen", FROZEN_THRESHOLD)]
    _retailers = ["aldi-sued", "kaufland", "penny"]
    _sep = separability[separability["layers"] == "backbone"].set_index(
        "domain vs train"
    )
    _c = models["M2: + feature shift"].coefficients.set_index("term")
    _ls = layout_shift.set_index("domain")
    _size = _ls.loc[_retailers, "log_area"]
    _d_a = _sep.loc[_retailers, "products: d_A"]
    abstract_numbers = {
        "test": (
            f"recall {_t['recall']}, precision {_t['precision']} at the frozen "
            f"threshold and AP50 {_t['AP50']}"
        ),
        "unseen": (
            f"recall {_u['recall']}, precision {_u['precision']} and AP50 {_u['AP50']}"
        ),
        "why": (
            "the supermarket products are not smaller or more crowded (they are "
            "larger, on less crowded pages), and recall stays below test at equal "
            "size. Instead they are almost perfectly separable from Müller products "
            "in the detector's own feature space, and the less familiar a product "
            "looks to the network, the less likely it is found, at equal size, "
            "shape and crowding. Precision falls mainly because a similar number "
            "of wrong boxes per page is shared among far fewer products."
        ),
    }
    _rows = [
        (
            "Layout (7.1)",
            f"Size shift {_size.min():.2f} to {_size.max():.2f} SD, but towards "
            f"larger products; test shifts {_ls.loc['test', 'log_area']:.2f} SD "
            "towards smaller ones (Table 8, Figure 1)",
            "Supermarket layouts are not harder in size or crowding",
        ),
        (
            "Size-matched recall (7.1)",
            "Retailers below test in the three upper size bins (Figure 14)",
            "Size does not explain the gap",
        ),
        (
            "Features (7.2)",
            f"Product d_A: test {_sep.loc['test', 'products: d_A']}, retailers "
            f"{_d_a.min()} to {_d_a.max()} (Table 9)",
            "Supermarket products look different to the network",
        ),
        (
            "Errors (7.3)",
            f"Shift odds ratio {_c.loc['shift', 'odds_ratio']:.2f} per SD; size "
            f"{_c.loc['log_area', 'odds_ratio']:.2f}, interval includes 1 "
            "(Table 10)",
            "Unfamiliar-looking products are missed, whatever their size",
        ),
        (
            "Confidence (7.4)",
            "ECE intervals overlap test; similar wrong boxes per page (Figure 18)",
            "Precision falls because pages hold fewer products",
        ),
    ]
    _table = pd.DataFrame(_rows, columns=["Level", "Evidence", "Reading"])
    mo.vstack(
        [
            mo.md("### 7.5 Synthesis"),
            mo.md(markdown_table(_table)),
            mo.md(
                f"""
    Gap at the frozen threshold, unseen minus test: recall
    {gap_table.loc[0, "unseen minus test"]}, precision
    {gap_table.loc[1, "unseen minus test"]}. The evidence points away from
    the obvious geometric explanations and towards appearance. The
    supermarket flyers show mostly packaged food, the Müller flyers mostly
    drugstore goods; in the detector's feature space the supermarket products
    lie far from the 29 training pages, and the detector misses above all
    the products that lie furthest away.
    """
            ),
        ]
    )
    return (abstract_numbers,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8 · Conclusions

    **For the tile collection.** The automatic collection is built from
    unannotated Müller pages (D02 addendum), the setting that the test flyer
    represents. There the detector finds most products with tight boxes, and
    the wrong boxes are mostly localization errors, which can be removed by
    hand before the collection is built (D16). The unseen results matter for
    a different question: whether the same pipeline could serve another
    retailer without new labels. The answer is: not reliably.

    **What would most likely close the gap**, ranked by the evidence above:

    1. A few annotated pages per new retailer. The strongest predictor of a
       miss is how far a product lies from the training products in feature
       space (Table 10), and only labelled examples of the new kind of
       product move it closer. Such pages would also allow a threshold to be
       chosen per retailer without tuning on the evaluation set.
    2. Hard negatives from supermarket pages. Background false positives per
       page roughly double (Figure 12), and the examples are logos, discount
       badges and styled food photographs. Unlabelled supermarket pages with
       their boxes reviewed would teach the model what is not a product.
    3. Not a higher input resolution. A common first reflex for missed
       products, it is not supported here: the supermarket products are
       larger than the training products, and size has no clear effect once
       other properties are held fixed (Figure 14, Table 10).

    **Limitations** (IDs refer to `limitations_and_improvements.md`):

    - Test is a single flyer, so intervals cover page-to-page but not
      flyer-to-flyer variation; validation is a single flyer too (L45).
    - Repeated packshots across years make val, and possibly test, slightly
      optimistic (L55). A crop-level duplicate analysis was not done.
    - The unseen pages were looked at once with an early model before the
      threshold rule was fixed (L53, L54); results are therefore also shown at
      the pre-registered 0.30.
    - The hyperparameter search was capped by memory (3 of 8 stage-1 runs),
      and its winner's val score is optimistic (L59).
    - The error model rests on 1,088 boxes clustered in 76 pages, with
      correlated predictors; it is evidence, not proof (L58).
    - All AP values come from our own COCO-style implementation. Ultralytics'
      own mAP differs from it by at most 0.007 (its own matching and
      interpolation); it stays in the frozen `metrics.json` but is not
      reported, so that every number has one definition.
    - The feature-shift score and the separability analysis use features of
      the hand-drawn boxes, so they describe what the detector should have
      found, not the background that causes false positives.

    ### References

    - Ben-David, S., Blitzer, J., Crammer, K., Kulesza, A., Pereira, F. and
      Vaughan, J. W. (2010). A theory of learning from different domains.
      *Machine Learning*, 79, 151–175.
    - Bolya, D., Foley, S., Hays, J. and Hoffman, J. (2020). TIDE: A general
      toolbox for identifying object detection errors. *ECCV*.
    - Efron, B. and Tibshirani, R. J. (1993). *An Introduction to the
      Bootstrap*. Chapman & Hall.
    - He, K., Gkioxari, G., Dollár, P. and Girshick, R. (2017). Mask R-CNN.
      *ICCV* (RoIAlign).
    - Hoiem, D., Chodpathumwan, Y. and Dai, Q. (2012). Diagnosing error in
      object detectors. *ECCV*.
    - Küppers, F., Kronenberger, J., Shantia, A. and Haselhoff, A. (2020).
      Multivariate confidence calibration for object detection. *CVPR
      Workshops*.
    - Liang, K.-Y. and Zeger, S. L. (1986). Longitudinal data analysis using
      generalized linear models. *Biometrika*, 73, 13–22.
    - Lin, T.-Y. et al. (2014). Microsoft COCO: Common objects in context.
      *ECCV*.
    - Mood, C. (2010). Logistic regression: Why we cannot do what we think we
      can do, and what we can do about it. *European Sociological Review*,
      26, 67–82.
    - Naeini, M. P., Cooper, G. and Hauskrecht, M. (2015). Obtaining well
      calibrated probabilities using Bayesian binning. *AAAI*.
    - Okabe, M. and Ito, K. (2008). Color universal design (CUD): How to make
      figures and presentations that are friendly to colorblind people.
    - van der Maaten, L. and Hinton, G. (2008). Visualizing data using t-SNE.
      *Journal of Machine Learning Research*, 9, 2579–2605.
    """)
    return


@app.cell(hide_code=True)
def _(feature_record, freeze_state, mo):
    import platform
    import sys

    import sklearn
    import statsmodels
    import torch
    import ultralytics

    mo.md(
        f"""
    ### Reproducibility record

    Python {sys.version.split()[0]} on {platform.platform()}; torch
    {torch.__version__}, ultralytics {ultralytics.__version__}, scikit-learn
    {sklearn.__version__}, statsmodels {statsmodels.__version__}. Evaluated
    commit `{freeze_state.head_commit[:10]}` (freeze tag at
    `{freeze_state.tag_commit[:10]}`). Feature vectors from weights
    `{feature_record["weights_sha256"][:16]}…`, input {feature_record["imgsz"]} px.
    Bootstrap: 2,000 page resamples, seed 2026, percentile intervals.
    """
    )
    return


if __name__ == "__main__":
    app.run()
