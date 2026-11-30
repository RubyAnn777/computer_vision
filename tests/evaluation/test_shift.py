import numpy as np
import pytest

from computer_vision.evaluation.shift import (
    DomainSeparability,
    domain_separability,
    knn_shift,
    tsne_map,
)


def test_identical_distributions_are_not_separable() -> None:
    rng = np.random.default_rng(0)
    result = domain_separability(rng.normal(size=(200, 8)), rng.normal(size=(200, 8)))
    assert result.balanced_error > 0.4
    assert result.proxy_a_distance < 0.4


def test_shifted_distributions_are_separable() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(size=(200, 8))
    other = rng.normal(size=(150, 8)) + 3.0
    result = domain_separability(reference, other)
    assert result.balanced_error < 0.02
    assert result.proxy_a_distance > 1.9
    assert result.auc > 0.99


def test_groups_keep_a_page_in_one_fold() -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(size=(60, 4))
    other = rng.normal(size=(60, 4)) + 2.0
    groups = np.repeat(np.arange(12), 5)
    result = domain_separability(reference, other, groups[:60], groups[:60] + 100)
    assert result.n_reference == 60
    assert result.n_other == 60


def test_groups_must_be_given_for_both_domains() -> None:
    x = np.zeros((10, 2))
    with pytest.raises(ValueError, match="both"):
        domain_separability(x, x, groups_reference=np.arange(10))


def test_proxy_a_distance_is_clipped_at_chance() -> None:
    assert DomainSeparability(0.6, 0.4, 10, 10).proxy_a_distance == 0.0
    assert DomainSeparability(0.25, 0.8, 10, 10).proxy_a_distance == pytest.approx(1.0)


def test_knn_shift_leaves_out_the_point_itself() -> None:
    reference = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    own = knn_shift(reference, reference, k=1, query_is_reference=True)
    # the two identical points find each other (distance 0); the third
    # finds one of them at cosine distance 1
    np.testing.assert_allclose(own, [0.0, 0.0, 1.0], atol=1e-12)
    other = knn_shift(reference, np.array([[-1.0, 0.0]]), k=2)
    np.testing.assert_allclose(other, [1.5])  # neighbours at distance 1 and 2


def test_tsne_map_returns_two_columns() -> None:
    rng = np.random.default_rng(0)
    assert tsne_map(rng.normal(size=(40, 10))).shape == (40, 2)
