"""Classical baselines for the ds003626 arms: CSP+LDA and Riemannian tangent-space logistic
regression, fit on the same z-scored trials as the networks and selected on the validation split.

Two stages, so a label permutation refits only the second: `classical_features` never sees a
label, `classical_predict` fits the grid on the features and selects on validation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.inner_speech.exp02_cross_dataset import compute_metrics
from src.data.transforms import standardize

CLASSICAL = ("CSP+LDA", "Riemannian")
GRID = {"CSP+LDA": (4, 8, 16), "Riemannian": (0.1, 1.0, 10.0)}


def classical_features(name: str, X_train: np.ndarray, *others: np.ndarray) -> tuple[np.ndarray, ...]:
    """Label-free stage: z-score with the training statistics, OAS covariances and, for Riemannian,
    tangent vectors at the reference of the training covariances."""
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    if name not in GRID:
        raise ValueError(f"Unknown classical model: {name}")
    train, *rest = (
        Covariances("oas").transform(X.astype(np.float64)) for X in standardize(X_train, *others)
    )
    if name == "CSP+LDA":
        return (train, *rest)
    tangent = TangentSpace(metric="riemann")
    return (tangent.fit_transform(train), *(tangent.transform(covariances) for covariances in rest))


def fit_grid(name: str, train: np.ndarray, y_train, seed: int) -> dict:
    """One fitted `predict(features)` per grid setting.

    The CSP decomposition does not depend on the number of filters kept, so it is computed once
    for the widest setting and truncated for the others.
    """
    from pyriemann.spatialfilters import CSP

    if name == "Riemannian":
        return {
            C: LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(train, y_train).predict
            for C in GRID[name]
        }
    if name != "CSP+LDA":
        raise ValueError(f"Unknown classical model: {name}")
    widest = CSP(nfilter=max(GRID[name]), log=True).fit(train, y_train)
    grid = {}
    for nfilter in GRID[name]:
        csp = CSP(nfilter=nfilter, log=True)
        csp.filters_ = widest.filters_[:nfilter]
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(csp.transform(train), y_train)
        grid[nfilter] = lambda features, csp=csp, lda=lda: lda.predict(csp.transform(features))
    return grid


def classical_predict(name: str, features, y_train, y_val, *, seed: int) -> tuple:
    """Label stage on `features = (train, val, *tests)`: fit every grid setting on train, keep the
    one that scores best on val, return it with its predictions for every test set."""
    train, val, *tests = features
    grid = fit_grid(name, train, y_train, seed)
    best = max(grid, key=lambda setting: np.mean(grid[setting](val) == y_val))
    return best, [grid[best](test) for test in tests]


def classical_fit_and_score(name: str, train, val, tests: dict, *, seed: int) -> dict[str, dict]:
    """Fit every grid setting on `train`, keep the one that scores best on `val`, score every set in `tests`."""
    features = classical_features(name, train[0], val[0], *[X for X, _ in tests.values()])
    best, predictions = classical_predict(name, features, train[1], val[1], seed=seed)
    return {
        key: dict(compute_metrics(np.asarray(y_test), predicted), setting=best)
        for (key, (_, y_test)), predicted in zip(tests.items(), predictions)
    }
