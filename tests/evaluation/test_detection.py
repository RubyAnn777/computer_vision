import numpy as np
import pandas as pd
import pytest

from computer_vision.evaluation.detection import (
    IOU_THRESHOLDS,
    SUMMARY_NAMES,
    SplitEval,
    add_hits_at_ious,
    average_precision,
    binned_recall,
    error_breakdown,
    expected_calibration_error,
    hit_column,
    page_scores,
    precision_recall_f1,
    reliability_table,
)


def test_iou_thresholds_are_the_coco_grid() -> None:
    assert IOU_THRESHOLDS == (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
    assert hit_column(0.5) == "hit_050"
    assert hit_column(0.95) == "hit_095"


def test_ap_is_one_when_all_products_are_found_before_any_error() -> None:
    confidence = np.array([0.9, 0.8, 0.3])
    hit = np.array([True, True, False])
    assert average_precision(confidence, hit, n_truths=2) == pytest.approx(1.0)


def test_ap_counts_unreached_recall_as_zero_precision() -> None:
    # one of two products found, precision 1: recall points 0..0.50 score 1
    confidence = np.array([0.9])
    hit = np.array([True])
    assert average_precision(confidence, hit, 2) == pytest.approx(51 / 101)


def test_ap_uses_the_precision_envelope() -> None:
    # order: miss, hit -> precision 0.5 at recall 1; envelope is 0.5 everywhere
    confidence = np.array([0.9, 0.8])
    hit = np.array([False, True])
    assert average_precision(confidence, hit, 1) == pytest.approx(0.5)


def test_ap_does_not_depend_on_row_order() -> None:
    confidence = np.array([0.2, 0.9, 0.5, 0.7])
    hit = np.array([True, True, False, True])
    order = np.array([3, 1, 0, 2])
    assert average_precision(confidence, hit, 4) == pytest.approx(
        average_precision(confidence[order], hit[order], 4)
    )


def test_precision_recall_f1_at_threshold() -> None:
    confidence = np.array([0.9, 0.6, 0.4, 0.1])
    hit = np.array([True, False, True, True])
    p, r, f = precision_recall_f1(confidence, hit, 5, threshold=0.4)
    assert (p, r) == pytest.approx((2 / 3, 2 / 5))
    assert f == pytest.approx(2 * p * r / (p + r))
    assert precision_recall_f1(confidence, hit, 5, threshold=0.95) == (0.0, 0.0, 0.0)


def _tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    truths = pd.DataFrame(
        {
            "page_id": ["a", "a", "b"],
            "truth_index": [0, 1, 0],
            "xmin": [0, 20, 0],
            "ymin": [0, 0, 0],
            "xmax": [10, 30, 10],
            "ymax": [10, 10, 10],
            "found_by_confidence": [0.9, np.nan, 0.5],
        }
    )
    predictions = pd.DataFrame(
        {
            "page_id": ["a", "a", "a", "b"],
            "xmin": [0.0, 1.0, 50.0, 0.0],
            "ymin": [0.0, 0.0, 50.0, 3.0],
            "xmax": [10.0, 11.0, 60.0, 10.0],
            "ymax": [10.0, 10.0, 60.0, 10.0],
            "confidence": [0.9, 0.8, 0.7, 0.5],
            "truth_index": [0, np.nan, np.nan, 0],
            "best_iou_any_truth": [1.0, 9 / 11, 0.0, 0.7],
        }
    )
    predictions["hit_050"] = predictions["truth_index"].notna()
    return predictions, truths


def test_rematching_at_iou_05_reproduces_the_saved_matches() -> None:
    predictions, truths = _tables()
    result = add_hits_at_ious(predictions, truths, [0.5, 0.75])
    assert result["hit_050"].tolist() == [True, False, False, True]
    # page b's box has IoU 0.7 with its truth: a hit at 0.5, a miss at 0.75
    assert result["hit_075"].tolist() == [True, False, False, False]


def test_error_breakdown_sorts_kept_boxes_into_four_kinds() -> None:
    predictions, truths = _tables()
    counts = error_breakdown(predictions, truths, threshold=0.6)
    # kept: hit, duplicate on a product (localization), background box
    assert counts == {"hits": 1, "localization": 1, "false_positives": 1, "missed": 2}


def test_split_eval_statistics_match_direct_computation() -> None:
    predictions, truths = _tables()
    ev = SplitEval(("a", "b"), add_hits_at_ious(predictions, truths, [0.5]), truths)
    ids = np.array(["a", "b"])
    assert ev.n_truths(ids) == 3
    assert ev.recall(0.6)(ids) == pytest.approx(1 / 3)
    assert ev.precision(0.4)(ids) == pytest.approx(2 / 4)
    # drawing page b twice counts its box twice
    assert ev.n_truths(np.array(["b", "b"])) == 2


def test_page_scores_has_one_row_per_page() -> None:
    predictions, truths = _tables()
    scores = page_scores(predictions, truths, ["a", "b"], threshold=0.4)
    assert scores["boxes"].tolist() == [2, 1]
    assert scores.loc[1, "recall"] == 1.0


def test_perfectly_calibrated_bins_have_zero_ece() -> None:
    confidence = np.array([0.25] * 4 + [0.75] * 4)
    hit = np.array([True, False, False, False, True, True, True, False])
    table = reliability_table(confidence, hit, [0.0, 0.5, 1.0])
    assert table["n"].tolist() == [4, 4]
    assert expected_calibration_error(table) == pytest.approx(0.0)


def test_overconfident_detector_has_positive_ece() -> None:
    confidence = np.array([0.9] * 10)
    hit = np.array([True] * 5 + [False] * 5)
    table = reliability_table(confidence, hit, [0.0, 0.5, 1.0])
    assert expected_calibration_error(table) == pytest.approx(0.4)


def test_confidence_of_one_falls_in_the_last_bin() -> None:
    table = reliability_table(np.array([1.0]), np.array([True]), [0.0, 0.5, 1.0])
    assert table["n"].tolist() == [0, 1]


def test_summary_vector_agrees_with_the_single_statistics() -> None:
    predictions, truths = _tables()
    ev = SplitEval(("a", "b"), add_hits_at_ious(predictions, truths), truths)
    ids = np.array(["a", "b"])
    summary = ev.summary(0.6)(ids)
    assert len(summary) == len(SUMMARY_NAMES) == 14
    assert summary[1] == pytest.approx(ev.recall(0.6)(ids))
    assert summary[3] == pytest.approx(ev.ap(0.5)(ids))
    assert summary[-1] == pytest.approx(ev.map50_95()(ids))


def test_binned_recall_counts_found_boxes_per_bin() -> None:
    truths = pd.DataFrame(
        {
            "page_id": ["a", "a", "b", "b"],
            "found_by_confidence": [0.9, np.nan, 0.1, 0.5],
            "size_bin": [0, 0, 1, 1],
        }
    )
    table = binned_recall(truths, "size_bin", threshold=0.3, n_boot=100)
    assert table["n"].tolist() == [2, 2]
    assert [i.estimate for i in table["interval"]] == [0.5, 0.5]
