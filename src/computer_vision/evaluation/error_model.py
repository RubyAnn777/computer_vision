"""Explain which products are missed: a logistic regression on hand-drawn boxes.

Every hand-drawn box on the test and unseen pages is either found at the
frozen threshold or missed. We model the probability of being found as

    logit P(found) = b0 + b1 log_area + b2 log_aspect + b3 crowding + ...
                     + b_k shift + b_u [unseen retailer]

and fit a sequence of nested models. If the coefficient of the unseen
indicator shrinks towards 0 once the measurable box properties are added,
those properties account for (part of) the gap between test and unseen.
This is a descriptive decomposition, not a causal one: the retailers differ
in many ways at once.

Standard errors are clustered by page (Liang and Zeger, 1986): boxes on one
page share conditions, so treating them as independent would understate
uncertainty, in the same way as for the page bootstrap. Continuous predictors
are standardised on the modelling sample, so every odds ratio reads "per one
standard deviation".
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class FittedModel:
    """One fitted logistic regression and its summary numbers."""

    name: str
    coefficients: pd.DataFrame  # term, odds_ratio, low, high, p_value
    n: int
    pseudo_r2: float  # McFadden: 1 - logL(model) / logL(intercept only)
    auc: float  # in-sample, how well the model ranks found above missed


def standardise(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Return a copy with the given columns as z-scores (mean 0, SD 1)."""
    result = frame.copy()
    for column in columns:
        values = result[column].astype(float)
        result[column] = (values - values.mean()) / values.std()
    return result


def fit_logit(
    data: pd.DataFrame,
    outcome: str,
    terms: Sequence[str],
    cluster: str,
    name: str,
) -> FittedModel:
    """Fit a logistic regression with page-clustered standard errors.

    Parameters
    ----------
    data : pd.DataFrame
        One row per hand-drawn box; ``outcome`` is 0 or 1.
    outcome : str
        Column with 1 for found and 0 for missed.
    terms : Sequence[str]
        Predictor columns, already standardised or 0/1.
    cluster : str
        Column with the cluster label, here the page id.
    name : str
        Label of the model in tables.
    """
    x = sm.add_constant(data[list(terms)].astype(float), has_constant="add")
    y = data[outcome].astype(float)
    groups = pd.factorize(data[cluster])[0]
    result = sm.Logit(y, x).fit(
        disp=False, cov_type="cluster", cov_kwds={"groups": groups}
    )
    ci = result.conf_int()
    coefficients = pd.DataFrame(
        {
            "term": result.params.index,
            "odds_ratio": np.exp(result.params.to_numpy()),
            "low": np.exp(ci.iloc[:, 0].to_numpy()),
            "high": np.exp(ci.iloc[:, 1].to_numpy()),
            "p_value": result.pvalues.to_numpy(),
        }
    )
    return FittedModel(
        name=name,
        coefficients=coefficients[coefficients["term"] != "const"].reset_index(
            drop=True
        ),
        n=int(result.nobs),
        pseudo_r2=float(result.prsquared),
        auc=float(roc_auc_score(y, result.predict(x))),
    )


def variance_inflation(data: pd.DataFrame, terms: Sequence[str]) -> pd.Series:
    """Return the variance inflation factor of each predictor.

    VIF_j = 1 / (1 - R_j^2), where R_j^2 comes from regressing predictor j on
    the others. Values above about 5 mean the predictor is largely explained
    by the others, so its coefficient is unstable. Computed as the diagonal of
    the inverse correlation matrix of the predictors, which is the same
    quantity.
    """
    correlation = data[list(terms)].astype(float).corr().to_numpy()
    return pd.Series(np.diag(np.linalg.inv(correlation)), index=list(terms), name="VIF")
