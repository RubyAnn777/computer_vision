"""Confidence intervals by resampling whole pages (the page bootstrap).

Why pages and not boxes: boxes on the same page share a layout, a print
quality and a design, so they are not independent. If one page is hard, many
of its boxes are missed together. Resampling boxes would treat 500 test boxes
as 500 independent observations and give intervals that are far too narrow.
The independent units are pages (strictly, flyers; with one test flyer that
is not possible, see the notebook), so we resample pages with replacement
and recompute the statistic on all boxes of the drawn pages.

The interval is the percentile interval: the 2.5 % and 97.5 % quantiles of
the bootstrap replicates (Efron and Tibshirani, 1993, ch. 13). It is simple
and transformation-respecting; with 10 to 57 pages it is approximate, which
is stated wherever intervals are shown.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

Statistic = Callable[[np.ndarray], float]


@dataclass(frozen=True)
class Interval:
    """A point estimate with a bootstrap percentile interval."""

    estimate: float
    low: float
    high: float
    level: float  # for example 0.95
    n_boot: int  # replicates that gave a finite value

    def __str__(self) -> str:
        """Format as ``0.912 [0.881, 0.940]``."""
        return f"{self.estimate:.3f} [{self.low:.3f}, {self.high:.3f}]"


def _resample(ids: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    return ids[rng.integers(0, len(ids), size=(n_boot, len(ids)))]


def _interval(estimate: float, replicates: np.ndarray, level: float) -> Interval:
    finite = replicates[np.isfinite(replicates)]
    if finite.size == 0:
        raise ValueError("no bootstrap replicate gave a finite value")
    alpha = 1.0 - level
    low, high = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
    return Interval(estimate, float(low), float(high), level, int(finite.size))


def page_bootstrap(
    page_ids: Sequence[str],
    statistic: Statistic,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 2026,
) -> Interval:
    """Return the statistic with a page-bootstrap percentile interval.

    Parameters
    ----------
    page_ids : Sequence[str]
        The pages of one evaluation set, each once.
    statistic : Callable[[np.ndarray], float]
        Takes an array of page ids, possibly with repeats, and returns one
        number computed on all boxes of those pages (a page drawn twice counts
        twice).
    n_boot : int
        Number of bootstrap replicates.
    level : float
        Coverage of the interval, between 0 and 1.
    seed : int
        Seed of the random generator, so intervals are reproducible.

    Returns
    -------
    Interval
        ``statistic(page_ids)`` and the percentile interval.
    """
    ids = np.asarray(page_ids)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("page_ids must not contain repeats")
    if not 0 < level < 1:
        raise ValueError("level must lie between 0 and 1")
    rng = np.random.default_rng(seed)
    replicates = np.array([statistic(s) for s in _resample(ids, n_boot, rng)])
    return _interval(statistic(ids), replicates, level)


def page_bootstrap_vector(
    page_ids: Sequence[str],
    statistic: Callable[[np.ndarray], np.ndarray],
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 2026,
) -> list[Interval]:
    """Like :func:`page_bootstrap`, for a statistic that returns several numbers.

    All numbers are computed on the same resampled pages, which is faster than
    one bootstrap per number and keeps them consistent with each other (for
    example AP at each IoU and their mean).
    """
    ids = np.asarray(page_ids)
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("page_ids must not contain repeats")
    rng = np.random.default_rng(seed)
    replicates = np.vstack([statistic(s) for s in _resample(ids, n_boot, rng)])
    estimate = np.asarray(statistic(ids), dtype=float)
    return [
        _interval(float(e), replicates[:, j], level) for j, e in enumerate(estimate)
    ]


def difference_bootstrap(
    pages_a: Sequence[str],
    statistic_a: Statistic,
    pages_b: Sequence[str],
    statistic_b: Statistic,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 2026,
) -> Interval:
    """Return ``statistic_b - statistic_a`` with a percentile interval.

    The two sets are resampled independently, which is right when they share
    no pages (for example test versus unseen).
    """
    a, b = np.asarray(pages_a), np.asarray(pages_b)
    rng = np.random.default_rng(seed)
    draws_a, draws_b = _resample(a, n_boot, rng), _resample(b, n_boot, rng)
    replicates = np.array(
        [
            statistic_b(sb) - statistic_a(sa)
            for sa, sb in zip(draws_a, draws_b, strict=True)
        ]
    )
    return _interval(statistic_b(b) - statistic_a(a), replicates, level)
