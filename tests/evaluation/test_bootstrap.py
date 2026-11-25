import numpy as np
import pytest

from computer_vision.evaluation.bootstrap import (
    Interval,
    difference_bootstrap,
    page_bootstrap,
    page_bootstrap_vector,
)

PAGES = [f"p{i}" for i in range(20)]


def test_identical_pages_give_a_zero_width_interval() -> None:
    result = page_bootstrap(PAGES, lambda ids: 0.7, n_boot=200)
    assert (result.estimate, result.low, result.high) == (0.7, 0.7, 0.7)


def test_same_seed_same_interval() -> None:
    values = {p: float(i) for i, p in enumerate(PAGES)}

    def mean(ids: np.ndarray) -> float:
        return float(np.mean([values[p] for p in ids]))

    assert page_bootstrap(PAGES, mean, seed=1) == page_bootstrap(PAGES, mean, seed=1)
    assert page_bootstrap(PAGES, mean, seed=1) != page_bootstrap(PAGES, mean, seed=2)


def test_ratio_of_sums_weights_pages_by_their_boxes() -> None:
    # page a: 1 of 1 box found; page b: 0 of 9 found -> recall 0.1, not 0.5
    found = {"a": (1, 1), "b": (0, 9)}

    def recall(ids: np.ndarray) -> float:
        hits = sum(found[p][0] for p in ids)
        return hits / sum(found[p][1] for p in ids)

    assert page_bootstrap(["a", "b"], recall, n_boot=50).estimate == pytest.approx(0.1)


def test_interval_of_a_mean_is_close_to_the_normal_approximation() -> None:
    rng = np.random.default_rng(0)
    pages = [f"p{i}" for i in range(200)]
    values = dict(zip(pages, rng.normal(size=200), strict=True))

    def mean(ids: np.ndarray) -> float:
        return float(np.mean([values[p] for p in ids]))

    result = page_bootstrap(pages, mean, n_boot=2000)
    half_width = 1.96 * np.std(list(values.values()), ddof=1) / np.sqrt(200)
    assert result.high - result.low == pytest.approx(2 * half_width, rel=0.1)
    assert result.low < result.estimate < result.high


def test_repeated_page_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="repeats"):
        page_bootstrap(["a", "a"], lambda ids: 0.0)


def test_difference_of_two_constant_sets() -> None:
    result = difference_bootstrap(PAGES, lambda ids: 0.9, ["x", "y"], lambda ids: 0.6)
    assert result.estimate == pytest.approx(-0.3)
    assert result.low == pytest.approx(-0.3)


def test_interval_formats_with_three_decimals() -> None:
    assert str(Interval(0.5, 0.25, 0.75, 0.95, 10)) == "0.500 [0.250, 0.750]"


def test_vector_bootstrap_matches_scalar_bootstrap_with_the_same_seed() -> None:
    values = {p: float(i) for i, p in enumerate(PAGES)}

    def mean(ids: np.ndarray) -> float:
        return float(np.mean([values[p] for p in ids]))

    vector = page_bootstrap_vector(
        PAGES, lambda ids: np.array([mean(ids), 2 * mean(ids)])
    )
    scalar = page_bootstrap(PAGES, mean)
    assert vector[0] == scalar
    assert vector[1].high == pytest.approx(2 * scalar.high)
