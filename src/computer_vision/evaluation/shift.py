"""Measure domain shift in the detector's own feature space.

Pixel statistics say whether pages *look* different to us. What matters for
detection is whether they look different to the network. We therefore
describe every page and every hand-drawn product by a feature vector taken
from inside the frozen detector (see ``scripts/extract_features.py``) and
ask three questions:

1. **Can the domains be told apart?** A linear classifier is trained to
   separate Müller training features from another domain's features. Its
   cross-validated balanced error ε gives the *proxy A-distance*
   ``d_A = 2 (1 - 2 ε)`` (Ben-David et al., 2007, 2010): 0 when the two
   domains are indistinguishable (ε = 0.5), 2 when they are perfectly
   separable (ε = 0). In domain-adaptation theory the target error of a
   classifier is bounded by its source error plus a term of this kind, so a
   large distance warns that training performance need not transfer.
2. **How unfamiliar is each product?** The mean cosine distance from a
   product's feature vector to its k nearest training products. This is a
   per-box shift score used by the error model.
3. **What does the space look like?** A 2-D t-SNE map (van der Maaten and
   Hinton, 2008). t-SNE keeps neighbourhoods but distorts distances and
   cluster sizes, so the map is an illustration; the numbers come from 1.
   and 2.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class DomainSeparability:
    """Cross-validated result of the domain classifier."""

    balanced_error: float  # ε, mean over folds
    auc: float  # area under the ROC curve of the pooled out-of-fold scores
    n_reference: int
    n_other: int

    @property
    def proxy_a_distance(self) -> float:
        """Return ``2 (1 - 2 ε)``, clipped at 0 (an error above 0.5 is chance)."""
        return max(0.0, 2.0 * (1.0 - 2.0 * self.balanced_error))


def domain_separability(
    reference: np.ndarray,
    other: np.ndarray,
    groups_reference: np.ndarray | None = None,
    groups_other: np.ndarray | None = None,
    n_splits: int = 5,
    n_components: int = 32,
    seed: int = 2026,
) -> DomainSeparability:
    """Train a linear domain classifier and return its cross-validated error.

    Parameters
    ----------
    reference, other : np.ndarray
        ``(n, d)`` feature vectors of the two domains.
    groups_reference, groups_other : np.ndarray or None
        Optional group labels (for example page ids for product crops). Rows
        of one group never sit in both a training and a test fold, so the
        classifier cannot score by recognising a page it has seen.
    n_splits : int
        Number of folds.
    n_components : int
        PCA dimensions kept after standardising (fewer if there are fewer
        samples). Keeps the classifier simple and comparable across layers.
    seed : int
        Seed for fold assignment.

    Notes
    -----
    The classifier is standardisation, PCA and an L2-regularised logistic
    regression with balanced class weights. Balanced error is used because the
    domains differ in size; it is the mean of the two per-class error rates.
    """
    x = np.vstack([reference, other])
    y = np.concatenate([np.zeros(len(reference)), np.ones(len(other))]).astype(int)
    if (groups_reference is None) != (groups_other is None):
        raise ValueError("give groups for both domains or for neither")
    if groups_reference is not None and groups_other is not None:
        groups = np.concatenate([groups_reference, groups_other])
        folds = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
        splits = folds.split(x, y, groups)
    else:
        folds = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        splits = folds.split(x, y)
    scores = np.zeros(len(y))
    errors = []
    for train, test in splits:
        k = min(n_components, len(train) - 1, x.shape[1])
        model = make_pipeline(
            StandardScaler(),
            PCA(n_components=k, random_state=seed),
            LogisticRegression(class_weight="balanced", max_iter=5000),
        )
        model.fit(x[train], y[train])
        scores[test] = model.predict_proba(x[test])[:, 1]
        errors.append(1.0 - balanced_accuracy_score(y[test], scores[test] >= 0.5))
    return DomainSeparability(
        balanced_error=float(np.mean(errors)),
        auc=float(roc_auc_score(y, scores)),
        n_reference=len(reference),
        n_other=len(other),
    )


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)


def knn_shift(
    reference: np.ndarray,
    query: np.ndarray,
    k: int = 10,
    query_is_reference: bool = False,
) -> np.ndarray:
    """Return the mean cosine distance from each query row to its k nearest references.

    Parameters
    ----------
    reference : np.ndarray
        ``(n, d)`` training features.
    query : np.ndarray
        ``(m, d)`` features to score.
    k : int
        Number of neighbours.
    query_is_reference : bool
        If True, ``query`` is ``reference`` itself and each row's distance to
        itself (0) is left out, so training products get a fair score.

    Returns
    -------
    np.ndarray
        ``(m,)`` scores between 0 (identical direction) and 2 (opposite).
    """
    extra = 1 if query_is_reference else 0
    index = NearestNeighbors(n_neighbors=k + extra, metric="cosine")
    index.fit(_unit(reference))
    distances, _ = index.kneighbors(_unit(query))
    return distances[:, extra:].mean(axis=1)


def tsne_map(
    features: np.ndarray, seed: int = 2026, perplexity: float = 30.0
) -> np.ndarray:
    """Return a 2-D t-SNE embedding after standardising and PCA to 50 dimensions."""
    x = StandardScaler().fit_transform(features)
    k = min(50, x.shape[0] - 1, x.shape[1])
    x = PCA(n_components=k, random_state=seed).fit_transform(x)
    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, (len(x) - 1) / 3),
        init="pca",
        random_state=seed,
    )
    return tsne.fit_transform(x)
