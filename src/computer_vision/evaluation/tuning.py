"""Read the logs of the two-stage hyperparameter search (D18).

``scripts/tune_hyperparams.py`` commits its record to ``docs/tuning/``:
``stage1.csv`` and ``stage2.csv`` (one row per run, val scores of the best
epoch), ``log.jsonl`` (every event) and ``runs/<name>/results.csv`` (val
scores after every epoch, written by Ultralytics). All scores there are
computed by Ultralytics on the 10 val pages.
"""

import json
from pathlib import Path

import pandas as pd

# Ultralytics' column names, without the padding spaces of older versions
CURVE_COLUMNS = {
    "epoch": "epoch",
    "metrics/precision(B)": "precision",
    "metrics/recall(B)": "recall",
    "metrics/mAP50(B)": "mAP50",
    "metrics/mAP50-95(B)": "mAP50-95",
    "train/box_loss": "train_box_loss",
    "val/box_loss": "val_box_loss",
}


def load_stage(path: Path) -> pd.DataFrame:
    """Read ``stage1.csv`` or ``stage2.csv``."""
    return pd.read_csv(path)


def load_events(path: Path) -> pd.DataFrame:
    """Read ``log.jsonl`` into one row per event, in time order."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    events = pd.DataFrame(rows)
    events["time"] = pd.to_datetime(events["time"])
    return events


def learning_curve(results_csv: Path) -> pd.DataFrame:
    """Return the per-epoch val scores and losses of one run."""
    curve = pd.read_csv(results_csv)
    curve.columns = [c.strip() for c in curve.columns]
    return curve[list(CURVE_COLUMNS)].rename(columns=CURVE_COLUMNS)


def selection_optimism(
    curve: pd.DataFrame, metric: str = "mAP50-95", last: int = 10
) -> float:
    """Return how far the best epoch lies above the mean of the last epochs.

    Ultralytics keeps the epoch with the highest val score as ``best.pt``.
    Choosing a maximum over 150 noisy evaluations of the same 10 pages picks
    up noise as well as signal, so the best score is optimistic. The gap to
    the mean of the last ``last`` epochs, where training has settled, is a
    simple indicator of how much.
    """
    return float(curve[metric].max() - curve[metric].tail(last).mean())
