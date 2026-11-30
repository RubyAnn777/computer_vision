from pathlib import Path

import pandas as pd
import pytest

from computer_vision.evaluation.tuning import (
    learning_curve,
    load_events,
    selection_optimism,
)


def test_learning_curve_strips_padded_column_names(tmp_path: Path) -> None:
    csv = tmp_path / "results.csv"
    csv.write_text(
        "  epoch, train/box_loss, metrics/precision(B), metrics/recall(B),"
        " metrics/mAP50(B), metrics/mAP50-95(B), val/box_loss\n"
        "1,1.0,0.5,0.4,0.6,0.3,1.1\n2,0.9,0.6,0.5,0.7,0.4,1.0\n"
    )
    curve = learning_curve(csv)
    assert curve["mAP50-95"].tolist() == [0.3, 0.4]
    assert "train_box_loss" in curve.columns


def test_selection_optimism_is_best_minus_late_mean() -> None:
    curve = pd.DataFrame({"mAP50-95": [0.1, 0.9, 0.5, 0.5]})
    assert selection_optimism(curve, last=2) == pytest.approx(0.4)


def test_load_events_parses_times(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    log.write_text('{"time": "2026-11-23T20:48:09+00:00", "event": "started"}\n')
    assert load_events(log)["time"].dt.year.tolist() == [2026]
