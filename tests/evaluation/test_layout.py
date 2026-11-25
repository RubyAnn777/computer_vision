import numpy as np
import pandas as pd
import pytest

from computer_vision.evaluation.layout import (
    box_features,
    pairwise_iou,
    shift_distances,
)


def test_pairwise_iou_is_symmetric_with_ones_on_the_diagonal() -> None:
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    iou = pairwise_iou(boxes)
    np.testing.assert_allclose(iou, iou.T)
    np.testing.assert_allclose(np.diag(iou), 1.0)
    assert iou[0, 1] == pytest.approx(1 / 3)
    assert iou[0, 2] == 0.0


def test_box_features_are_resolution_free() -> None:
    boxes = np.array([[0, 0, 10, 20], [30, 0, 40, 20]], dtype=float)
    small = box_features(boxes, 100, 100)
    large = box_features(boxes * 2, 200, 200)
    columns = ["rel_area", "log_area", "log_aspect", "max_iou_other", "nn_gap"]
    np.testing.assert_allclose(small[columns], large[columns])
    assert small["rel_area"].tolist() == pytest.approx([0.02, 0.02])
    assert small["log_aspect"].tolist() == pytest.approx([np.log(0.5)] * 2)
    assert small["nn_gap"].tolist() == pytest.approx([0.3, 0.3])
    assert small["boxes_on_page"].tolist() == [2, 2]


def test_single_box_has_no_neighbour() -> None:
    features = box_features(np.array([[0, 0, 5, 5]], dtype=float), 10, 10)
    assert features.loc[0, "max_iou_other"] == 0.0
    assert np.isnan(features.loc[0, "nn_gap"])


def test_shift_distance_is_zero_for_the_reference_and_grows_with_offset() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=500)
    table = pd.DataFrame(
        {
            "domain": ["train"] * 500 + ["near"] * 500 + ["far"] * 500,
            "x": np.concatenate([values, values + 0.5, values + 2.0]),
        }
    )
    distances = shift_distances(table, ["x"]).set_index("domain")["x"]
    assert distances["train"] == 0.0
    assert distances["near"] == pytest.approx(0.5, rel=0.05)
    assert distances["far"] == pytest.approx(2.0, rel=0.05)
