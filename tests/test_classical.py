"""Classical baselines on synthetic separable data, through the same arms as the networks."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.inner_speech.classical import (
    CLASSICAL, GRID, classical_features, classical_fit_and_score, classical_predict,
)
from experiments.inner_speech.exp02_cross_dataset import compute_metrics
from experiments.inner_speech.honest_transfer import run_subject_arms
from experiments.inner_speech.loso import run_loso_arms
from src.data.transforms import standardize

N_CH, N_TIMES = 8, 128


def _condition(n_per_class, rng, signal=True, code=(0, 1, 2, 3), gain=4.0):
    X = rng.standard_normal((4 * n_per_class, N_CH, N_TIMES)).astype(np.float32)
    y = np.repeat(np.arange(4), n_per_class)
    if signal:
        for c in range(4):
            X[y == c, code[c]] *= gain
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


@pytest.mark.parametrize("name", CLASSICAL)
def test_classical_separates_a_variance_code_and_reports_the_chosen_setting(name):
    rng = np.random.default_rng(0)
    train, val, test = (_condition(20, rng) for _ in range(3))
    scores = classical_fit_and_score(name, train, val, {"test": test}, seed=0)["test"]
    assert scores["accuracy"] > 0.8
    assert set(scores) == {"accuracy", "balanced_accuracy", "f1_macro", "kappa", "setting"}
    assert scores["setting"] in GRID[name]


def test_classical_stays_at_chance_without_signal():
    rng = np.random.default_rng(1)
    train, val, test = (_condition(20, rng, signal=False) for _ in range(3))
    scores = classical_fit_and_score("CSP+LDA", train, val, {"test": test}, seed=0)["test"]
    assert scores["accuracy"] < 0.5


def test_unknown_classical_model_is_refused():
    rng = np.random.default_rng(0)
    train = _condition(5, rng)
    with pytest.raises(ValueError, match="Unknown classical model"):
        classical_fit_and_score("PCA", train, train, {"t": train}, seed=0)


def test_subject_arms_dispatch_to_the_classical_models():
    rng = np.random.default_rng(0)
    X_pron, y_pron = _condition(20, rng)
    X_inner, y_inner = _condition(30, rng)
    rows = {row["arm"]: row for row in run_subject_arms(
        X_pron, y_pron, X_inner, y_inner, model_name="Riemannian", seed=0, config={},
        arms=("target_only", "transfer"))}
    assert rows["target_only"]["accuracy"] > 0.8
    assert rows["transfer"]["accuracy"] > 0.8
    assert {row["setting"] for row in rows.values()} <= set(GRID["Riemannian"])


def test_loso_arms_dispatch_to_the_classical_models():
    rng = np.random.default_rng(0)
    data = {f"sub-0{i}": {"pronounced": _condition(10, rng), "inner_speech": _condition(15, rng)} for i in range(1, 5)}
    rows = {row["arm"]: row for row in run_loso_arms(
        data, "sub-01", model_name="CSP+LDA", seed=0, config={}, arms=("inner_loso", "transfer_loso"))}
    assert rows["inner_loso"]["accuracy"] > 0.8
    assert rows["transfer_loso"]["accuracy"] > 0.8
    assert rows["inner_loso"]["setting"] in GRID["CSP+LDA"]


def _single_pipeline(name, setting, seed):
    from pyriemann.estimation import Covariances
    from pyriemann.spatialfilters import CSP
    from pyriemann.tangentspace import TangentSpace
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    if name == "CSP+LDA":
        return make_pipeline(Covariances("oas"), CSP(nfilter=setting, log=True),
                             LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
    return make_pipeline(Covariances("oas"), TangentSpace(metric="riemann"),
                         LogisticRegression(C=setting, max_iter=2000, random_state=seed))


def _weak_sets(n_sets):
    rng = np.random.default_rng(7)
    return [_condition(20, rng, gain=1.15) for _ in range(n_sets)]


@pytest.mark.parametrize("name", CLASSICAL)
def test_two_stage_pipeline_predicts_like_the_single_pipeline(name):
    train, val, test_a, test_b = _weak_sets(4)
    X_train, X_val, X_a, X_b = (X.astype(np.float64) for X in standardize(train[0], val[0], test_a[0], test_b[0]))
    fitted = {setting: _single_pipeline(name, setting, 0).fit(X_train, train[1]) for setting in GRID[name]}
    expected_setting = max(fitted, key=lambda setting: np.mean(fitted[setting].predict(X_val) == val[1]))
    expected = [fitted[expected_setting].predict(X) for X in (X_a, X_b)]

    features = classical_features(name, train[0], val[0], test_a[0], test_b[0])
    setting, predictions = classical_predict(name, features, train[1], val[1], seed=0)

    assert setting == expected_setting
    assert 0.3 < np.mean(expected[0] == test_a[1]) < 1.0
    for got, want in zip(predictions, expected):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("name", CLASSICAL)
def test_fit_and_score_is_the_two_stages_in_sequence(name):
    train, val, test_a, test_b = _weak_sets(4)
    scores = classical_fit_and_score(name, train, val, {"a": test_a, "b": test_b}, seed=0)
    features = classical_features(name, train[0], val[0], test_a[0], test_b[0])
    setting, predictions = classical_predict(name, features, train[1], val[1], seed=0)
    assert list(scores) == ["a", "b"]
    for key, (_, y_test), predicted in zip(scores, (test_a, test_b), predictions):
        assert scores[key] == dict(compute_metrics(y_test, predicted), setting=setting)


@pytest.mark.parametrize("name", CLASSICAL)
def test_features_do_not_depend_on_labels_and_use_training_statistics(name):
    train, val = _weak_sets(2)
    alone = classical_features(name, train[0])
    with_val = classical_features(name, train[0], val[0])
    np.testing.assert_array_equal(alone[0], with_val[0])
    rescaled = classical_features(name, train[0] * 3.0 + 1.0, val[0] * 3.0 + 1.0)
    np.testing.assert_allclose(rescaled[1], with_val[1], rtol=1e-4, atol=1e-5)
    assert with_val[1].shape[0] == len(val[1])
    assert with_val[1].shape[1:] == ((N_CH, N_CH) if name == "CSP+LDA" else (N_CH * (N_CH + 1) // 2,))


def test_unknown_model_is_refused_by_the_feature_stage():
    with pytest.raises(ValueError, match="Unknown classical model"):
        classical_features("PCA", np.zeros((4, N_CH, N_TIMES), dtype=np.float32))
