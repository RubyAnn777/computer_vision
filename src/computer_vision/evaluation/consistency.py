"""Intra-annotator consistency: compare the blind pass 2 with pass 1 (D06, D10).

Pass 2 re-annotates 10 pages without looking at pass 1. It never corrects
pass 1; it only measures how stable the annotation policy is when the same
person applies it twice. That sets a rough ceiling for the detector: boxes
that the annotator places differently by a few pixels limit AP at strict IoU
thresholds.

Per page the two box sets are matched one to one by the Hungarian algorithm
on 1 - IoU (the pairing that maximises the total overlap), and a pair counts
only if its IoU reaches 0.5. Reported:

- **mean IoU** of the matched pairs (how tightly the same product is boxed);
- **agreement F1** = 2 x matched / (boxes in pass 1 + boxes in pass 2), which
  equals the F1 of pass 2 scored against pass 1 at IoU 0.5 and is symmetric;
- every **unmatched box** (a product boxed in only one pass, or boxed so
  differently that IoU < 0.5); these are the hard cases of the policy.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from computer_vision.detection.threshold import BoxF, iou

MATCH_IOU = 0.5


@dataclass(frozen=True)
class PageAgreement:
    """Agreement between two annotations of one page."""

    n_first: int  # boxes in pass 1
    n_second: int  # boxes in pass 2
    matched_ious: tuple[float, ...]  # IoU of each matched pair (>= 0.5)
    unmatched_first: tuple[int, ...]  # pass-1 box indices without a partner
    unmatched_second: tuple[int, ...]  # pass-2 box indices without a partner

    @property
    def n_matched(self) -> int:
        """Return the number of matched pairs."""
        return len(self.matched_ious)

    @property
    def f1(self) -> float:
        """Return the agreement F1 (1.0 when both passes are empty)."""
        total = self.n_first + self.n_second
        return 1.0 if total == 0 else 2 * self.n_matched / total

    @property
    def mean_iou(self) -> float:
        """Return the mean IoU of matched pairs (NaN without pairs)."""
        return float(np.mean(self.matched_ious)) if self.matched_ious else float("nan")


def match_pages(
    first: Sequence[BoxF], second: Sequence[BoxF], min_iou: float = MATCH_IOU
) -> PageAgreement:
    """Match two box sets of one page one to one and keep pairs with IoU >= min_iou.

    Parameters
    ----------
    first, second : sequence of (xmin, ymin, xmax, ymax)
        Pass 1 and pass 2 boxes of the same page, in pixels.
    min_iou : float, optional
        A Hungarian pair counts as matched only from this IoU on (0.5).

    Returns
    -------
    PageAgreement
        Matched IoUs and the indices of unmatched boxes in each pass.
    """
    if not first or not second:
        return PageAgreement(
            len(first),
            len(second),
            (),
            tuple(range(len(first))),
            tuple(range(len(second))),
        )
    overlap = np.array([[iou(a, b) for b in second] for a in first])
    rows, cols = linear_sum_assignment(1.0 - overlap)
    keep = overlap[rows, cols] >= min_iou
    matched_first = set(rows[keep].tolist())
    matched_second = set(cols[keep].tolist())
    return PageAgreement(
        n_first=len(first),
        n_second=len(second),
        matched_ious=tuple(float(v) for v in overlap[rows, cols][keep]),
        unmatched_first=tuple(i for i in range(len(first)) if i not in matched_first),
        unmatched_second=tuple(
            j for j in range(len(second)) if j not in matched_second
        ),
    )


def pooled(pages: Sequence[PageAgreement]) -> dict[str, float]:
    """Pool pages: totals, mean IoU over all matched pairs and overall agreement F1."""
    n_first = sum(p.n_first for p in pages)
    n_second = sum(p.n_second for p in pages)
    ious = [v for p in pages for v in p.matched_ious]
    total = n_first + n_second
    return {
        "pages": len(pages),
        "boxes_pass1": n_first,
        "boxes_pass2": n_second,
        "matched": len(ious),
        "mean_iou": float(np.mean(ious)) if ious else float("nan"),
        "median_iou": float(np.median(ious)) if ious else float("nan"),
        "share_iou_075": float(np.mean(np.array(ious) >= 0.75))
        if ious
        else float("nan"),
        "agreement_f1": 1.0 if total == 0 else 2 * len(ious) / total,
    }
