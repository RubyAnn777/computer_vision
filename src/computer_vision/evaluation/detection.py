"""Detection metrics computed from the saved predictions and truths.

``scripts/evaluate_detector.py`` writes, per split, every predicted box with
its confidence (down to 0.001) and its match at IoU 0.5 (``predictions.csv``),
and every hand-drawn box with the confidence of the prediction that found it
(``truths.csv``). From these two files every metric here can be recomputed,
for any threshold, any IoU and any subset of pages, without running the model
again. That is what makes page-bootstrap intervals possible.

Definitions (one class, so no averaging over classes):

- At a confidence threshold t, a prediction is *kept* if its confidence is at
  least t. A kept prediction matched to a hand-drawn box is a true positive
  (TP), otherwise a false positive (FP). A hand-drawn box no kept prediction
  matched is a false negative (FN).
- Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = their harmonic
  mean.
- Matching is greedy by confidence, as in COCO: from the most confident
  prediction down, each takes the free hand-drawn box it overlaps most, if
  the IoU reaches the matching threshold (see
  :func:`computer_vision.detection.threshold.match`).
- Average precision (AP) at one IoU threshold summarises the whole
  precision-recall curve: precision is made monotone (the "envelope") and
  averaged over 101 recall points, the COCO definition (Lin et al., 2014).
  AP50 is AP at IoU 0.5; AP50-95 averages AP over IoU 0.50, 0.55, ..., 0.95
  (COCO's primary metric). With one class, mAP equals AP.
- Ultralytics reports mAP from its own validation pipeline (batched,
  rectangular inference and IoU-ordered matching, and a precision curve
  interpolated linearly to recall 1). Its numbers differ from ours by a few
  hundredths. The report uses only the values computed here, so that AP,
  precision and recall come from the same matched boxes and share one
  definition; Ultralytics' value stays in the frozen ``metrics.json`` only.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from computer_vision.detection.threshold import BoxF, match
from computer_vision.evaluation.bootstrap import page_bootstrap

IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
RECALL_POINTS = np.linspace(0.0, 1.0, 101)
SUMMARY_NAMES: tuple[str, ...] = (
    "precision",
    "recall",
    "F1",
    *(f"AP{round(t * 100)}" for t in IOU_THRESHOLDS),
    "AP50-95",
)
BOX_COLUMNS = ["xmin", "ymin", "xmax", "ymax"]


def hit_column(min_iou: float) -> str:
    """Return the column name holding hits at one IoU threshold."""
    return f"hit_{round(min_iou * 100):03d}"


def load_eval(eval_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ``predictions.csv`` and ``truths.csv`` of one split.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Predictions sorted by page and falling confidence, with a boolean
        ``hit_050`` column (matched at IoU 0.5), and truths with a boolean
        ``found`` column meaning "found at some confidence".
    """
    predictions = pd.read_csv(eval_dir / "predictions.csv")
    truths = pd.read_csv(eval_dir / "truths.csv")
    predictions = predictions.sort_values(
        ["page_id", "confidence"], ascending=[True, False], kind="stable"
    ).reset_index(drop=True)
    predictions[hit_column(0.5)] = predictions["truth_index"].notna()
    truths["found"] = truths["found_by_confidence"].notna()
    return predictions, truths


def _boxes(frame: pd.DataFrame) -> list[BoxF]:
    """Return the box corners of each row as float tuples."""
    return [
        (float(x0), float(y0), float(x1), float(y1))
        for x0, y0, x1, y1 in frame[BOX_COLUMNS].to_numpy()
    ]


def add_hits_at_ious(
    predictions: pd.DataFrame,
    truths: pd.DataFrame,
    ious: Sequence[float] = IOU_THRESHOLDS,
) -> pd.DataFrame:
    """Return the predictions with one boolean hit column per IoU threshold.

    Matching is redone page by page with the project's own :func:`match`, so
    the column for IoU 0.5 must reproduce the saved ``truth_index``; the
    notebook checks this.
    """
    result = predictions.copy()
    ordered = truths.sort_values(["page_id", "truth_index"])
    truth_boxes = {
        str(page): _boxes(group) for page, group in ordered.groupby("page_id")
    }
    for min_iou in ious:
        hits = np.zeros(len(result), dtype=bool)
        for page, group in result.groupby("page_id", sort=False):
            confidences = [float(c) for c in group["confidence"]]
            scored = list(zip(confidences, _boxes(group), strict=True))
            # rows are already in falling confidence, and match() sorts stably,
            # so its output order equals the row order
            matched = match(scored, truth_boxes.get(str(page), []), min_iou)
            hits[group.index.to_numpy()] = [m.hit for m in matched]
        result[hit_column(min_iou)] = hits
    return result


def precision_recall_f1(
    confidence: np.ndarray, hit: np.ndarray, n_truths: int, threshold: float
) -> tuple[float, float, float]:
    """Return precision, recall and F1 of the predictions kept at a threshold."""
    kept = confidence >= threshold
    tp = int(np.count_nonzero(hit & kept))
    n_kept = int(np.count_nonzero(kept))
    precision = tp / n_kept if n_kept else 0.0
    recall = tp / n_truths if n_truths else 0.0
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return precision, recall, f1


def precision_recall_curve(
    confidence: np.ndarray, hit: np.ndarray, n_truths: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return recall and precision after each prediction, most confident first."""
    if n_truths <= 0:
        raise ValueError("n_truths must be positive")
    order = np.argsort(-confidence, kind="stable")
    tp = np.cumsum(hit[order])
    fp = np.cumsum(~hit[order])
    return tp / n_truths, tp / np.maximum(tp + fp, 1)


def average_precision(confidence: np.ndarray, hit: np.ndarray, n_truths: int) -> float:
    """Return AP with COCO's 101-point interpolation.

    The interpolated precision at recall r is the highest precision reached
    at any recall of at least r (the precision "envelope"), and 0 if recall r
    is never reached. AP is the mean of the interpolated precision at the 101
    recall points 0, 0.01, ..., 1, exactly as in the COCO evaluation code
    (``pycocotools``, ``COCOeval.accumulate``).
    """
    recall, precision = precision_recall_curve(confidence, hit, n_truths)
    envelope = np.flip(np.maximum.accumulate(np.flip(precision)))
    index = np.searchsorted(recall, RECALL_POINTS, side="left")
    reached = index < len(recall)
    sampled = np.zeros_like(RECALL_POINTS)
    sampled[reached] = envelope[index[reached]]
    return float(sampled.mean())


class PageGroups:
    """Per-page arrays that can be stacked quickly for any list of pages.

    The bootstrap evaluates a statistic thousands of times on pages drawn
    with replacement. Splitting the table once and concatenating arrays is
    much faster than filtering a DataFrame each time.
    """

    def __init__(
        self, frame: pd.DataFrame, columns: Sequence[str], pages: Sequence[str]
    ) -> None:
        """Split ``frame`` by ``page_id``; pages with no rows get empty arrays."""
        self.columns = tuple(columns)
        empty = {c: frame[c].to_numpy()[:0] for c in self.columns}
        grouped = {str(p): g for p, g in frame.groupby("page_id", sort=False)}
        self._arrays: dict[str, dict[str, np.ndarray]] = {
            p: (
                {c: grouped[p][c].to_numpy() for c in self.columns}
                if p in grouped
                else empty
            )
            for p in pages
        }

    def take(self, page_ids: Sequence[str] | np.ndarray) -> dict[str, np.ndarray]:
        """Return each column stacked over ``page_ids``, repeats included."""
        return {
            c: np.concatenate([self._arrays[str(p)][c] for p in page_ids])
            for c in self.columns
        }


Statistic = Callable[[np.ndarray], float]


@dataclass
class SplitEval:
    """Predictions and truths of one evaluation set, ready for the bootstrap."""

    pages: tuple[str, ...]
    predictions: pd.DataFrame
    truths: pd.DataFrame

    def __post_init__(self) -> None:
        """Index both tables by page."""
        hits = [c for c in self.predictions.columns if c.startswith("hit_")]
        self._pred = PageGroups(self.predictions, ["confidence", *hits], self.pages)
        self._truth = PageGroups(
            self.truths.assign(conf=self.truths["found_by_confidence"].fillna(-1.0)),
            ["conf"],
            self.pages,
        )

    @classmethod
    def from_dir(
        cls,
        eval_dir: Path,
        pages: Sequence[str],
        ious: Sequence[float] = IOU_THRESHOLDS,
    ) -> "SplitEval":
        """Load one ``eval_<split>`` folder and add hits at every IoU."""
        predictions, truths = load_eval(eval_dir)
        missing = set(truths["page_id"]) - set(pages)
        if missing:
            raise ValueError(f"truths for pages outside the set: {sorted(missing)}")
        return cls(tuple(pages), add_hits_at_ious(predictions, truths, ious), truths)

    def n_truths(self, page_ids: Sequence[str] | np.ndarray) -> int:
        """Return the number of hand-drawn boxes on the given pages."""
        return len(self._truth.take(page_ids)["conf"])

    def precision(self, threshold: float) -> Statistic:
        """Return a statistic: precision at ``threshold``, IoU 0.5."""
        return self._prf(threshold, 0)

    def recall(self, threshold: float) -> Statistic:
        """Return a statistic: recall at ``threshold``, IoU 0.5."""
        return self._prf(threshold, 1)

    def f1(self, threshold: float) -> Statistic:
        """Return a statistic: F1 at ``threshold``, IoU 0.5."""
        return self._prf(threshold, 2)

    def _prf(self, threshold: float, which: int) -> Statistic:
        def statistic(page_ids: np.ndarray) -> float:
            p = self._pred.take(page_ids)
            values = precision_recall_f1(
                p["confidence"], p[hit_column(0.5)], self.n_truths(page_ids), threshold
            )
            return values[which]

        return statistic

    def ap(self, min_iou: float = 0.5) -> Statistic:
        """Return a statistic: AP at one IoU threshold."""
        column = hit_column(min_iou)

        def statistic(page_ids: np.ndarray) -> float:
            p = self._pred.take(page_ids)
            return average_precision(
                p["confidence"], p[column], self.n_truths(page_ids)
            )

        return statistic

    def summary(self, threshold: float) -> Callable[[np.ndarray], np.ndarray]:
        """Return a vector statistic in the order of :data:`SUMMARY_NAMES`.

        Precision, recall and F1 at ``threshold`` (IoU 0.5), AP at each IoU
        of :data:`IOU_THRESHOLDS`, and their mean (AP50-95).
        """
        columns = [hit_column(t) for t in IOU_THRESHOLDS]

        def statistic(page_ids: np.ndarray) -> np.ndarray:
            p = self._pred.take(page_ids)
            n = self.n_truths(page_ids)
            prf = precision_recall_f1(p["confidence"], p[hit_column(0.5)], n, threshold)
            aps = [average_precision(p["confidence"], p[c], n) for c in columns]
            return np.array([*prf, *aps, float(np.mean(aps))])

        return statistic

    def ece(self, edges: Sequence[float]) -> Statistic:
        """Return a statistic: expected calibration error of boxes inside ``edges``."""

        def statistic(page_ids: np.ndarray) -> float:
            p = self._pred.take(page_ids)
            table = reliability_table(p["confidence"], p[hit_column(0.5)], edges)
            return expected_calibration_error(table)

        return statistic

    def map50_95(self) -> Statistic:
        """Return a statistic: AP averaged over IoU 0.50 to 0.95."""
        statistics = [self.ap(t) for t in IOU_THRESHOLDS]
        return lambda page_ids: float(np.mean([s(page_ids) for s in statistics]))


def error_breakdown(
    predictions: pd.DataFrame,
    truths: pd.DataFrame,
    threshold: float,
    min_overlap: float = 0.1,
) -> dict[str, int]:
    """Count hits and the three error kinds at a threshold (IoU 0.5).

    A kept prediction without a match is a *localization error* if it
    overlaps some hand-drawn box with IoU of at least ``min_overlap`` (the
    product was seen but the box is off or duplicated), otherwise a *false
    positive* on background (text, price, logo). This is a simplified version
    of the error types of Hoiem et al. (2012) and TIDE (Bolya et al., 2020).
    It matches :func:`computer_vision.detection.threshold.page_errors`.
    """
    kept = predictions[predictions["confidence"] >= threshold]
    hit = kept["truth_index"].notna()
    near = kept["best_iou_any_truth"] >= min_overlap
    found = truths["found_by_confidence"] >= threshold
    return {
        "hits": int(hit.sum()),
        "localization": int((~hit & near).sum()),
        "false_positives": int((~hit & ~near).sum()),
        "missed": int((~found).sum()),
    }


def page_scores(
    predictions: pd.DataFrame,
    truths: pd.DataFrame,
    pages: Sequence[str],
    threshold: float,
) -> pd.DataFrame:
    """Return precision, recall and F1 per page at a threshold (IoU 0.5)."""
    rows = []
    for page in pages:
        p = predictions[predictions["page_id"] == page]
        n = int((truths["page_id"] == page).sum())
        precision, recall, f1 = precision_recall_f1(
            p["confidence"].to_numpy(), p[hit_column(0.5)].to_numpy(), n, threshold
        )
        rows.append(
            {
                "page_id": page,
                "boxes": n,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return pd.DataFrame(rows)


def reliability_table(
    confidence: np.ndarray, hit: np.ndarray, edges: Sequence[float]
) -> pd.DataFrame:
    """Return, per confidence bin, the count, mean confidence and hit rate.

    Bins are ``[edges[i], edges[i+1])``, the last one closed. For a detector,
    the hit rate in a bin is the precision of the boxes with that confidence;
    a calibrated detector has hit rate equal to mean confidence.
    """
    cuts = np.asarray(edges, dtype=float)
    index = np.clip(
        np.searchsorted(cuts, confidence, side="right") - 1, 0, len(cuts) - 2
    )
    inside = (confidence >= cuts[0]) & (confidence <= cuts[-1])
    rows = []
    for b in range(len(cuts) - 1):
        in_bin = inside & (index == b)
        n = int(in_bin.sum())
        rows.append(
            {
                "low": float(cuts[b]),
                "high": float(cuts[b + 1]),
                "n": n,
                "mean_confidence": float(confidence[in_bin].mean()) if n else np.nan,
                "hit_rate": float(hit[in_bin].mean()) if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def expected_calibration_error(table: pd.DataFrame) -> float:
    """Return the ECE: the count-weighted mean gap between confidence and hit rate.

    ECE = sum_b (n_b / N) |hit_rate_b - mean_confidence_b| (Naeini et al.,
    2015; for detectors, Küppers et al., 2020).
    """
    filled = table[table["n"] > 0]
    weights = filled["n"] / filled["n"].sum()
    gaps = (filled["hit_rate"] - filled["mean_confidence"]).abs()
    return float((weights * gaps).sum())


def binned_recall(
    truths: pd.DataFrame,
    bins: str,
    threshold: float,
    n_boot: int = 2000,
    seed: int = 2026,
) -> pd.DataFrame:
    """Return recall at ``threshold`` per bin with page-bootstrap intervals.

    Parameters
    ----------
    truths : pd.DataFrame
        Hand-drawn boxes with ``page_id``, ``found_by_confidence`` and an
        integer bin column.
    bins : str
        Name of the bin column.
    threshold : float
        Frozen confidence threshold.
    n_boot, seed : int
        Bootstrap settings.

    Returns
    -------
    pd.DataFrame
        Columns ``bin``, ``n`` (boxes in the bin) and ``interval``. Pages are
        resampled as a whole, so each interval reflects page-to-page variation.
    """
    rows = []
    for value in sorted(int(v) for v in truths[bins].unique()):
        group = truths[truths[bins] == value]
        found = group.assign(
            found_now=group["found_by_confidence"].fillna(-1.0) >= threshold
        )
        pages = sorted(set(found["page_id"]))
        arrays = PageGroups(found, ["found_now"], pages)

        def recall(page_ids: np.ndarray, arrays: PageGroups = arrays) -> float:
            return float(arrays.take(page_ids)["found_now"].mean())

        rows.append(
            {
                "bin": value,
                "n": len(group),
                "interval": page_bootstrap(pages, recall, n_boot=n_boot, seed=seed),
            }
        )
    return pd.DataFrame(rows)
