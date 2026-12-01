import math

import pytest

from computer_vision.evaluation.consistency import match_pages, pooled

A = (0.0, 0.0, 10.0, 10.0)
B = (20.0, 0.0, 30.0, 10.0)
C = (50.0, 50.0, 60.0, 60.0)


def test_identical_passes_agree_fully() -> None:
    page = match_pages([A, B], [B, A])
    assert page.n_matched == 2
    assert page.f1 == 1.0
    assert page.mean_iou == pytest.approx(1.0)
    assert page.unmatched_first == ()
    assert page.unmatched_second == ()


def test_hungarian_maximises_total_overlap_not_greedy_order() -> None:
    # Greedy matching gives first[0] its best partner second[0] (IoU 0.82),
    # leaving first[1] with second[1] (IoU 0.33, unmatched). The optimal
    # pairing (0.67 + 0.67) matches both.
    first = [(0.0, 0.0, 10.0, 10.0), (3.0, 0.0, 13.0, 10.0)]
    second = [(1.0, 0.0, 11.0, 10.0), (-2.0, 0.0, 8.0, 10.0)]
    page = match_pages(first, second)
    assert page.n_matched == 2


def test_pairs_below_half_iou_are_unmatched() -> None:
    shifted = (6.0, 0.0, 16.0, 10.0)  # IoU with A = 4 / 16 = 0.25
    page = match_pages([A, C], [shifted, C])
    assert page.n_matched == 1
    assert page.unmatched_first == (0,)
    assert page.unmatched_second == (0,)
    assert page.f1 == pytest.approx(0.5)


def test_extra_boxes_lower_f1_symmetrically() -> None:
    one_way = match_pages([A], [A, B, C])
    other_way = match_pages([A, B, C], [A])
    assert one_way.f1 == other_way.f1 == pytest.approx(2 / 4)


def test_empty_pass_has_no_pairs() -> None:
    page = match_pages([A, B], [])
    assert page.n_matched == 0
    assert page.unmatched_first == (0, 1)
    assert math.isnan(page.mean_iou)


def test_pooled_counts_pairs_over_pages() -> None:
    pages = [match_pages([A, B], [A, B]), match_pages([C], [])]
    total = pooled(pages)
    assert total["matched"] == 2
    assert total["boxes_pass1"] == 3
    assert total["boxes_pass2"] == 2
    assert total["agreement_f1"] == pytest.approx(4 / 5)
    assert total["mean_iou"] == pytest.approx(1.0)
