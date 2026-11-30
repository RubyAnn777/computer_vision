"""Figures of the evaluation notebook.

Each function draws one kind of figure and returns the Matplotlib figure, so
the notebook stays a sequence of short calls and every figure has the same
look (see :mod:`computer_vision.evaluation.figures` for colours and style).
"""

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from computer_vision.evaluation.bootstrap import Interval
from computer_vision.evaluation.figures import (
    DOMAIN_COLOURS,
    OUTCOME_LABELS,
    outcome_colour,
)
from computer_vision.evaluation.pages import DOMAIN_LABELS


def _label(domain: str) -> str:
    return DOMAIN_LABELS.get(
        domain, "Unseen, all three" if domain == "unseen" else domain
    )


def ecdf(ax: Axes, values: np.ndarray, domain: str) -> None:
    """Draw the empirical cumulative distribution of ``values`` for one domain."""
    x = np.sort(np.asarray(values, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(x, y, where="post", color=DOMAIN_COLOURS[domain], label=_label(domain))


def layout_distributions(
    boxes: pd.DataFrame, pages: pd.DataFrame, domains: Sequence[str]
) -> Figure:
    """Plot ECDFs of box size, box shape and boxes per page, one line per domain."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    counts = boxes["page_id"].value_counts()
    per_page = pd.DataFrame({"page_id": counts.index, "n": counts.to_numpy()})
    per_page = per_page.merge(pages[["page_id", "domain"]], on="page_id")
    for domain in domains:
        subset = boxes[boxes["domain"] == domain]
        ecdf(axes[0], subset["log_area"].to_numpy(), domain)
        ecdf(axes[1], subset["log_aspect"].to_numpy(), domain)
        ecdf(
            axes[2], per_page.loc[per_page["domain"] == domain, "n"].to_numpy(), domain
        )
    axes[0].set_xlabel("Box area / page area (log10)")
    axes[1].set_xlabel("Box width / height (natural log; 0 = square)")
    axes[2].set_xlabel("Hand-drawn boxes per page")
    axes[0].set_ylabel("Cumulative share")
    axes[0].set_title("a  Product size")
    axes[1].set_title("b  Product shape")
    axes[2].set_title("c  Products per page")
    axes[2].legend(loc="lower right", fontsize=8)
    return fig


def learning_curves(
    curves: Mapping[str, pd.DataFrame], highlight: str, metric: str = "mAP50-95"
) -> Figure:
    """Plot the val score per epoch of every tuning run, highlighting one."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for name, curve in curves.items():
        is_final = name == highlight
        ax.plot(
            curve["epoch"],
            curve[metric],
            color="#0072B2" if is_final else "#AAAAAA",
            linewidth=1.8 if is_final else 0.8,
            zorder=3 if is_final else 1,
            label=name if is_final else None,
        )
        best = curve[metric].idxmax()
        ax.plot(
            curve.loc[best, "epoch"],
            curve.loc[best, metric],
            "o",
            markersize=4 if is_final else 2.5,
            color="#0072B2" if is_final else "#777777",
            zorder=4,
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Val {metric} (Ultralytics)")
    ax.set_title("Val score per epoch; dots mark the epoch kept as best.pt")
    ax.legend(loc="lower right")
    return fig


def stage2_effects(
    stage2: pd.DataFrame, tie_margin: float, noise_half_width: float
) -> Figure:
    """Plot each stage-2 change in val mAP50-95 with the tie and noise bands."""
    runs = stage2[stage2["delta_mAP50-95"].notna()].copy()
    runs = runs.sort_values("delta_mAP50-95")
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    y = np.arange(len(runs))
    ax.axvspan(
        -noise_half_width,
        noise_half_width,
        color="#56B4E9",
        alpha=0.15,
        label=f"±{noise_half_width:.3f}: 95 % sampling noise of one score",
    )
    ax.axvspan(
        -tie_margin,
        tie_margin,
        color="#999999",
        alpha=0.25,
        label=f"±{tie_margin:.2f}: tie margin of the search rule",
    )
    ax.axvline(0, color="black", linewidth=0.8)
    colours = [
        "#0072B2" if d == "final" else ("#009E73" if d == "adopted" else "#555555")
        for d in runs["decision"]
    ]
    ax.scatter(runs["delta_mAP50-95"], y, color=colours, zorder=3)
    ax.set_yticks(y, runs["name"])
    ax.set_xlabel("Val mAP50-95 minus stage-1 winner (s1_yolo11n_1280)")
    ax.set_title("Stage 2: one change at a time, then the combination")
    ax.legend(loc="lower right", fontsize=8)
    return fig


def accuracy_vs_cost(stage1: pd.DataFrame, parameters: Mapping[str, float]) -> Figure:
    """Plot val mAP50-95 against training time for the completed stage-1 runs."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for _, row in stage1.iterrows():
        size = str(row["weights"]).removesuffix(".pt")
        point = (float(row["train_minutes"]), float(row["mAP50-95"]))
        ax.scatter(*point, s=40 * parameters[size], color="#0072B2", alpha=0.7)
        ax.annotate(
            f"{size} @ {row['imgsz']} px",
            point,
            textcoords="offset points",
            xytext=(8, -3),
            fontsize=8,
        )
    ax.set_xlabel("Training time on the Mac (minutes)")
    ax.set_ylabel("Best val mAP50-95")
    ax.set_title("Stage 1: accuracy against cost (marker area ~ parameters)")
    return fig


def threshold_curves(table: pd.DataFrame, marks: Mapping[str, float]) -> Figure:
    """Plot precision, recall and F1 on val against the confidence threshold."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for column, colour in (
        ("precision", "#D55E00"),
        ("recall", "#0072B2"),
        ("f1", "#000000"),
    ):
        ax.plot(
            table["threshold"],
            table[column],
            color=colour,
            label=column.capitalize() if column != "f1" else "F1",
        )
    styles = ["-", "--", ":"]
    for (label, t), style in zip(marks.items(), styles, strict=False):
        ax.axvline(t, color="#555555", linestyle=style, linewidth=1, label=label)
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Score on val (IoU 0.5)")
    ax.set_ylim(0.5, 1.01)
    ax.set_title("Val pages: the threshold trades wrong boxes against missed products")
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    return fig


def interval_forest(
    rows: pd.DataFrame,
    value: str = "interval",
    group: str = "domain",
    metric: str = "metric",
) -> Figure:
    """Plot estimates with intervals: one panel per metric, one row per domain."""
    metrics = list(dict.fromkeys(rows[metric]))
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(3.3 * len(metrics), 0.45 * rows[group].nunique() + 1.2),
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    domains = list(dict.fromkeys(rows[group]))
    for ax, name in zip(axes, metrics, strict=True):
        subset = rows[rows[metric] == name].set_index(group)
        for i, domain in enumerate(domains):
            interval: Interval = subset.loc[domain, value]
            ax.errorbar(
                interval.estimate,
                i,
                xerr=[
                    [interval.estimate - interval.low],
                    [interval.high - interval.estimate],
                ],
                fmt="o",
                color=DOMAIN_COLOURS.get(domain, "#333333"),
                capsize=3,
            )
        ax.set_title(name)
        ax.set_xlim(0, 1.0)
    axes[0].invert_yaxis()
    axes[0].set_yticks(range(len(domains)), [_label(d) for d in domains])
    return fig


def ap_against_iou(
    curves: Mapping[str, Sequence[Interval]], ious: Sequence[float]
) -> Figure:
    """Plot AP at each IoU threshold with intervals, one line per domain."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for domain, intervals in curves.items():
        estimate = [i.estimate for i in intervals]
        ax.fill_between(
            ious,
            [i.low for i in intervals],
            [i.high for i in intervals],
            color=DOMAIN_COLOURS[domain],
            alpha=0.15,
            linewidth=0,
        )
        ax.plot(
            ious,
            estimate,
            "o-",
            color=DOMAIN_COLOURS[domain],
            label=_label(domain),
            markersize=3,
        )
    ax.set_xlabel("IoU threshold for a match")
    ax.set_ylabel("AP")
    ax.set_ylim(0, 1)
    ax.set_title("How tight are the boxes? AP as the match rule gets stricter")
    ax.legend(loc="lower left", fontsize=8)
    return fig


def error_composition(counts: Mapping[str, Mapping[str, int]]) -> Figure:
    """Plot what the kept boxes are and what share of products is missed."""
    domains = list(counts)
    fig, (left, right) = plt.subplots(
        1,
        2,
        figsize=(11, 0.5 * len(domains) + 1.6),
        sharey=True,
        gridspec_kw={"width_ratios": [3, 1.3]},
    )
    y = np.arange(len(domains))
    start = np.zeros(len(domains))
    for kind in ("hits", "localization", "false_positives"):
        kept = np.array(
            [
                sum(counts[d][k] for k in ("hits", "localization", "false_positives"))
                for d in domains
            ]
        )
        share = np.array([counts[d][kind] for d in domains]) / kept
        left.barh(
            y, share, left=start, color=outcome_colour(kind), label=OUTCOME_LABELS[kind]
        )
        start += share
    left.set_xlim(0, 1)
    left.set_xlabel("Share of kept boxes")
    left.set_title("a  What the kept boxes are")
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=8)
    missed = [
        counts[d]["missed"] / (counts[d]["missed"] + counts[d]["hits"]) for d in domains
    ]
    right.barh(y, missed, color=outcome_colour("missed"))
    right.set_xlim(0, max(missed) * 1.25)
    right.set_xlabel("Share of products missed")
    right.set_title("b  Missed products")
    left.set_yticks(y, [_label(d) for d in domains])
    left.invert_yaxis()
    return fig


def recall_by_bin(
    table: pd.DataFrame, bin_labels: Sequence[str], xlabel: str
) -> Figure:
    """Plot recall per bin with intervals (columns: domain, bin, interval)."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    domains = list(dict.fromkeys(table["domain"]))
    width = 0.8 / len(domains)
    for j, domain in enumerate(domains):
        subset = table[table["domain"] == domain].set_index("bin")
        for b in range(len(bin_labels)):
            if b not in subset.index:
                continue
            interval: Interval = subset.loc[b, "interval"]
            x = b + (j - (len(domains) - 1) / 2) * width
            ax.errorbar(
                x,
                interval.estimate,
                yerr=[
                    [interval.estimate - interval.low],
                    [interval.high - interval.estimate],
                ],
                fmt="o",
                color=DOMAIN_COLOURS[domain],
                capsize=2,
                markersize=4,
                label=_label(domain) if b == 0 else None,
            )
    ax.set_xticks(range(len(bin_labels)), bin_labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Recall at the frozen threshold")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right", fontsize=8)
    return fig


def reliability_diagrams(
    tables: Mapping[str, pd.DataFrame],
    eces: Mapping[str, Interval],
    min_count: int = 10,
) -> Figure:
    """Plot hit rate against mean confidence per bin, one line per domain.

    Bins with fewer than ``min_count`` boxes are not drawn, because their hit
    rate rests on a handful of boxes. They still count in the ECE.
    """
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot(
        [0, 1], [0, 1], color="black", linewidth=0.8, linestyle="--", label="Calibrated"
    )
    for domain, table in tables.items():
        filled = table[table["n"] >= min_count]
        ax.plot(
            filled["mean_confidence"],
            filled["hit_rate"],
            "o-",
            color=DOMAIN_COLOURS[domain],
            markersize=3,
            label=f"{_label(domain)} (ECE {eces[domain]})",
        )
    ax.set_xlabel("Mean confidence in bin")
    ax.set_ylabel("Share of boxes that are hits (precision)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title("Reliability of the confidence")
    ax.legend(loc="upper left", fontsize=7)
    return fig


def confidence_histograms(
    predictions: Mapping[str, pd.DataFrame], threshold: float
) -> Figure:
    """Plot the confidence of hits and of wrong boxes per domain (above 0.05)."""
    fig, axes = plt.subplots(
        1, len(predictions), figsize=(3.2 * len(predictions), 2.8), sharex=True
    )
    axes = np.atleast_1d(axes)
    bins = np.linspace(0.05, 1, 20)
    for ax, (domain, frame) in zip(axes, predictions.items(), strict=True):
        frame = frame[frame["confidence"] >= 0.05]
        ax.hist(
            frame.loc[frame["hit_050"], "confidence"],
            bins=bins,
            color=outcome_colour("hits"),
            alpha=0.7,
            label="Hit",
        )
        ax.hist(
            frame.loc[~frame["hit_050"], "confidence"],
            bins=bins,
            color=outcome_colour("false_positives"),
            alpha=0.6,
            label="Wrong box",
        )
        ax.axvline(threshold, color="black", linewidth=0.8)
        ax.set_title(_label(domain))
        ax.set_xlabel("Confidence")
    axes[0].set_ylabel("Boxes")
    axes[0].legend(fontsize=8)
    return fig


def scatter_map(xy: np.ndarray, domains: Sequence[str], title: str) -> Figure:
    """Plot a 2-D map (t-SNE) with one colour per domain, in the given order."""
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = np.asarray(domains)
    for domain in dict.fromkeys(labels):
        mask = labels == domain
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=8,
            alpha=0.7,
            color=DOMAIN_COLOURS[domain],
            label=_label(domain),
            linewidths=0,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8, markerscale=2)
    return fig


def odds_ratio_forest(
    coefficients: pd.DataFrame, labels: Mapping[str, str], title: str
) -> Figure:
    """Plot odds ratios with 95 % intervals on a log axis."""
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(coefficients) + 1.2))
    y = np.arange(len(coefficients))
    ax.errorbar(
        coefficients["odds_ratio"],
        y,
        xerr=[
            coefficients["odds_ratio"] - coefficients["low"],
            coefficients["high"] - coefficients["odds_ratio"],
        ],
        fmt="o",
        color="#0072B2",
        capsize=3,
    )
    ax.axvline(1, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yticks(y, [labels.get(t, t) for t in coefficients["term"]])
    ax.invert_yaxis()
    ax.set_xlabel("Odds ratio of being found (log scale; 1 = no effect)")
    ax.set_title(title)
    return fig


def image_grid(
    images: Sequence[np.ndarray],
    titles: Sequence[str],
    columns: int,
    height: float = 3.0,
) -> Figure:
    """Show images in a grid with titles."""
    rows = -(-len(images) // columns)
    fig, axes = plt.subplots(
        rows, columns, figsize=(columns * height * 0.8, rows * height), squeeze=False
    )
    for ax in axes.ravel():
        ax.axis("off")
    for ax, image, title in zip(axes.ravel(), images, titles, strict=False):
        ax.imshow(image)
        ax.set_title(title, fontsize=8, fontweight="normal")
    return fig
