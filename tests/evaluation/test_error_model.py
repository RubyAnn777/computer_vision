import numpy as np
import pandas as pd
import pytest

from computer_vision.evaluation.error_model import (
    fit_logit,
    standardise,
    variance_inflation,
)


def _simulated(n: int = 4000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    size = rng.normal(size=n)
    noise = rng.normal(size=n)
    logit = 0.5 + 1.0 * size
    found = rng.random(n) < 1 / (1 + np.exp(-logit))
    return pd.DataFrame(
        {
            "found": found.astype(int),
            "size": size,
            "noise": noise,
            "page": np.arange(n) // 20,
        }
    )


def test_fit_logit_recovers_a_known_odds_ratio() -> None:
    model = fit_logit(_simulated(), "found", ["size", "noise"], "page", "sim")
    table = model.coefficients.set_index("term")
    assert table.loc["size", "odds_ratio"] == pytest.approx(np.e, rel=0.15)
    assert table.loc["noise", "low"] < 1 < table.loc["noise", "high"]
    assert 0 < model.pseudo_r2 < 1
    assert model.auc > 0.6
    assert model.n == 4000


def test_standardise_gives_mean_zero_and_unit_sd() -> None:
    frame = standardise(pd.DataFrame({"x": [1.0, 2.0, 3.0, 10.0]}), ["x"])
    assert frame["x"].mean() == pytest.approx(0.0)
    assert frame["x"].std() == pytest.approx(1.0)


def test_vif_flags_a_near_duplicate_predictor() -> None:
    data = _simulated()
    data["copy"] = data["size"] + 0.2 * data["noise"]
    vif = variance_inflation(data, ["size", "copy", "noise"])
    assert vif["size"] > 10
