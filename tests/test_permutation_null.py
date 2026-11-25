"""Permutation null of the covariance pipelines: same splits as the arms, labels permuted outside the test set."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.inner_speech import permutation_null as module
from experiments.inner_speech.classical import CLASSICAL, classical_fit_and_score
from experiments.inner_speech.honest_transfer import run_subject_arms
from experiments.inner_speech.permutation_null import (
    CELLS, permutation_null, pooled_network_null, subject_fits, threshold_row,
)
from src.data.splits import split_indices

SESSIONS = ("ses-01", "ses-02", "ses-03")

N_CH, N_TIMES = 8, 96


def _condition(n_per_class, rng, gain=4.0, code=(0, 1, 2, 3)):
    X = rng.standard_normal((4 * n_per_class, N_CH, N_TIMES)).astype(np.float32)
    y = np.repeat(np.arange(4), n_per_class)
    for c in range(4):
        X[y == c, code[c]] *= gain
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def _subject(gain=4.0, seed=0, inner_code=(0, 1, 2, 3)):
    rng = np.random.default_rng(seed)
    return (*_condition(20, rng, gain), *_condition(25, rng, gain, inner_code))


@pytest.mark.parametrize("name", CLASSICAL)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_observed_score_equals_the_arm_of_run_subject_arms(name, seed):
    data = _subject(gain=1.2, inner_code=(1, 0, 2, 3))
    arms = ("source_only", "target_only", "reciprocal", "transfer", "combined")
    rows = {row["arm"]: row for row in run_subject_arms(
        *data, model_name=name, seed=seed, config={}, train_fractions=(0.25, 0.5, 1.0), arms=arms,
    ) if row["train_fraction"] == 1.0}
    result = permutation_null(name, *data, seeds=(seed,), permutations=0, cells=arms)
    assert len({rows[arm]["accuracy"] for arm in arms}) > 1
    for arm in arms:
        assert result["observed"][arm] == rows[arm]["accuracy"]
        assert result["n_test"][arm] == rows[arm]["n_test"]


def _sessions(n, seed=5):
    return np.random.default_rng(seed).permutation(np.resize(np.array(SESSIONS), n))


@pytest.mark.parametrize("name", CLASSICAL)
def test_held_out_session_score_is_the_mean_of_the_session_folds_of_run_subject_arms(name):
    data = _subject(gain=1.2, inner_code=(1, 0, 2, 3))
    sessions = (_sessions(len(data[1])), _sessions(len(data[3]), seed=6))
    arms = ("source_only", "target_only", "reciprocal", "transfer", "combined")
    folds = [
        {row["arm"]: row for row in run_subject_arms(
            *data, model_name=name, seed=seed, config={}, arms=arms, held_out_session=session, sessions=sessions,
        )}
        for seed in (0, 1) for session in SESSIONS
    ]
    result = permutation_null(
        name, *data, seeds=(0, 1), permutations=0, cells=arms, held_out_sessions=SESSIONS, sessions=sessions,
    )
    for arm in arms:
        assert result["observed"][arm] == pytest.approx(np.mean([fold[arm]["accuracy"] for fold in folds]), abs=1e-12)
        assert result["n_test"][arm] == min(fold[arm]["n_test"] for fold in folds)


def test_held_out_session_never_trains_or_validates_on_the_test_session():
    X_pron, y_pron, X_inner, y_inner = _subject()
    marked_pron = X_pron.copy()
    marked_inner = X_inner.copy()
    sessions = (_sessions(len(y_pron)), _sessions(len(y_inner), seed=6))
    marked_pron[sessions[0] == "ses-02", 0, 0] = 1e6
    marked_inner[sessions[1] == "ses-02", 0, 0] = -1e6
    fits = subject_fits(marked_pron, y_pron, marked_inner, y_inner, 0, "ses-02", sessions)
    for train, val, tests in fits.values():
        assert np.abs(np.concatenate([train[0], val[0]])[:, 0, 0]).max() < 1e5
        for X, _ in tests.values():
            assert np.abs(X[:, 0, 0]).min() > 1e5


def test_held_out_session_permutations_use_one_generator_per_fold(monkeypatch):
    drawn = []

    def spy(y, rng):
        drawn.append(rng.bit_generator.seed_seq.entropy)
        return np.asarray(y).copy()

    monkeypatch.setattr(module, "shuffle_labels", spy)
    X_pron, y_pron, X_inner, y_inner = data = _subject()
    sessions = (_sessions(len(y_pron)), _sessions(len(y_inner), seed=6))
    permutation_null(
        "Riemannian", *data, seeds=(0, 2), permutations=2, cells=("transfer",),
        held_out_sessions=SESSIONS, sessions=sessions,
    )
    assert sorted(set(map(tuple, drawn))) == sorted(
        (seed, 100, permutation, 1, fold) for seed in (0, 2) for permutation in (0, 1) for fold in (0, 1, 2)
    )


@pytest.mark.parametrize("name", CLASSICAL)
def test_reciprocal_heldout_scores_the_inner_fit_on_the_overt_only_test_fifth(name):
    X_pron, y_pron, X_inner, y_inner = data = _subject(gain=1.2)
    train_i, val_i, _ = split_indices(y_inner, (0.6, 0.2, 0.2), np.random.default_rng(3))
    _, _, test_s = split_indices(y_pron, (0.6, 0.2, 0.2), np.random.default_rng([3, 1]))
    expected = classical_fit_and_score(
        name, (X_inner[train_i], y_inner[train_i]), (X_inner[val_i], y_inner[val_i]),
        {"pronounced": (X_pron[test_s], y_pron[test_s])}, seed=3,
    )["pronounced"]["accuracy"]
    result = permutation_null(name, *data, seeds=(3,), permutations=0, cells=("reciprocal_heldout", "source_only"))
    assert result["observed"]["reciprocal_heldout"] == expected
    assert result["n_test"]["reciprocal_heldout"] == result["n_test"]["source_only"] == len(test_s)


def test_every_cell_of_one_fit_shares_its_training_and_validation_trials():
    X_pron, y_pron, X_inner, y_inner = _subject()
    fits = subject_fits(X_pron, y_pron, X_inner, y_inner, 0)
    assert {fit for fit, _ in CELLS.values()} == set(fits)
    for fit, test in CELLS.values():
        assert test in fits[fit][2]
    train, val, tests = fits["target"]
    assert len(train[1]) + len(val[1]) + len(tests["inner"][1]) == len(y_inner)
    assert len(tests["pronounced"][1]) == len(y_pron)
    np.testing.assert_array_equal(tests["pronounced_heldout"][0], fits["source"][2]["pronounced_heldout"][0])
    assert len(fits["combined"][0][1]) == len(fits["transfer"][0][1]) + len(train[1])


def test_identity_permutation_reproduces_the_observed_score(monkeypatch):
    monkeypatch.setattr(module, "shuffle_labels", lambda y, rng: np.asarray(y).copy())
    result = permutation_null("Riemannian", *_subject(gain=1.2), seeds=(0, 1), permutations=3)
    for cell in CELLS:
        np.testing.assert_array_equal(result["null"][cell], np.full(3, result["observed"][cell]))


def test_test_labels_are_never_permuted(monkeypatch):
    monkeypatch.setattr(module, "shuffle_labels", lambda y, rng: (np.asarray(y) + 1) % 4)
    result = permutation_null("Riemannian", *_subject(), seeds=(0,), permutations=2)
    for cell in CELLS:
        assert result["observed"][cell] > 0.8
        assert result["null"][cell].max() < 0.1


@pytest.mark.parametrize("name", CLASSICAL)
def test_fixed_seeds_give_an_identical_null_whatever_the_cells_or_workers(name):
    data = _subject(gain=1.2)
    first = permutation_null(name, *data, seeds=(0, 1), permutations=6)
    again = permutation_null(name, *data, seeds=(0, 1), permutations=6, cells=("combined", "source_only"), n_jobs=2)
    for cell in ("combined", "source_only"):
        np.testing.assert_array_equal(first["null"][cell], again["null"][cell])
    assert len(np.unique(first["null"]["source_only"])) > 1


def test_permutations_use_their_own_generator(monkeypatch):
    drawn = []

    def spy(y, rng):
        drawn.append(rng.bit_generator.seed_seq.entropy)
        return np.asarray(y).copy()

    monkeypatch.setattr(module, "shuffle_labels", spy)
    permutation_null("Riemannian", *_subject(), seeds=(0, 2), permutations=2, cells=("target_only", "source_only"))
    assert sorted(set(map(tuple, drawn))) == sorted(
        (seed, 100, permutation, fit) for seed in (0, 2) for permutation in (0, 1) for fit in (0, 3)
    )


def test_statistic_is_the_mean_over_seeds():
    data = _subject(gain=1.2)
    both = permutation_null("Riemannian", *data, seeds=(0, 1), permutations=5)
    singles = [permutation_null("Riemannian", *data, seeds=(seed,), permutations=5) for seed in (0, 1)]
    for cell in CELLS:
        np.testing.assert_allclose(both["null"][cell], np.mean([single["null"][cell] for single in singles], axis=0))
        assert both["observed"][cell] == pytest.approx(np.mean([single["observed"][cell] for single in singles]))


def test_null_sits_at_chance_without_signal_and_a_strong_signal_exceeds_it():
    flat = permutation_null("Riemannian", *_subject(gain=1.0), seeds=(0, 1, 2), permutations=40)
    strong = permutation_null("Riemannian", *_subject(gain=4.0), seeds=(0, 1, 2), permutations=40)
    for cell in CELLS:
        assert abs(flat["null"][cell].mean() - 0.25) < 0.05
        row = threshold_row(strong["observed"][cell], strong["null"][cell], strong["n_test"][cell])
        assert row["observed"] > row["threshold95"]
        assert row["p_value"] == pytest.approx(1 / 41)
        assert row["permutations"] == 40


def test_threshold_row_counts_ties_against_the_observed_score():
    null = np.array([0.2, 0.25, 0.3, 0.3, 0.4])
    row = threshold_row(0.3, null, 40)
    assert row["p_value"] == pytest.approx(4 / 6)
    assert row["threshold95"] == pytest.approx(np.percentile(null, 95))
    assert row["binomial_threshold"] == pytest.approx(15 / 40)
    assert row["n_test"] == 40


def test_permutation_p_counts_ties_that_differ_only_by_rounding():
    observed = (13 / 36 + 11 / 36 + 11 / 36) / 3
    tie = (11 / 36 + 13 / 36 + 11 / 36) / 3 * (1 - 2e-16)
    assert tie < observed
    assert module.permutation_p(observed, np.array([0.2, tie, 0.5])) == pytest.approx(3 / 4)


def _network_rows(window="action"):
    arms = ("target_only", "shuffle_target", "shuffle_transfer", "shuffle_combined", "shuffle_source",
            "shuffle_finetune", "shuffle_finetune_head")
    return pd.DataFrame([
        dict(subject=subject, window=window, model="EEGNet", seed=seed, arm=arm,
             accuracy=0.2 + 0.01 * seed + 0.1 * (arm == "shuffle_combined"))
        for subject in ("sub-01", "sub-02") for seed in range(5) for arm in arms
    ])


def test_pooled_network_null_keeps_the_permuted_inner_arms_as_seed_means():
    pool = pooled_network_null(_network_rows())
    assert set(pool["arm"]) == {"shuffle_target", "shuffle_transfer", "shuffle_combined"}
    assert len(pool) == 6
    assert pool.loc[pool["arm"] == "shuffle_target", "accuracy"].tolist() == pytest.approx([0.21, 0.21])
    assert pool.loc[pool["arm"] == "shuffle_combined", "accuracy"].tolist() == pytest.approx([0.31, 0.31])


def test_pooled_network_null_keeps_each_mmd_weight_apart():
    rows = _network_rows()
    mmd = pd.DataFrame([
        dict(subject="sub-01", window="action", model="EEGNet", seed=seed, arm="shuffle_mmd", accuracy=weight,
             mmd_weight=weight)
        for seed in range(3) for weight in (0.01, 0.1, 1.0)
    ])
    pool = pooled_network_null(pd.concat([rows, mmd], ignore_index=True))
    assert sorted(pool.loc[pool["arm"] == "shuffle_mmd", "accuracy"]) == pytest.approx([0.01, 0.1, 1.0])
    assert len(pool) == 9


def test_pooled_network_null_refuses_mixed_windows():
    rows = pd.concat([_network_rows("action"), _network_rows("cue")], ignore_index=True)
    with pytest.raises(ValueError, match="window"):
        pooled_network_null(rows)


def _args(tmp_path, **overrides):
    from argparse import Namespace

    return Namespace(**dict(dict(
        data_root="unused", out_dir=str(tmp_path), window="action", models=["Riemannian"], seeds=[0, 1],
        cells=["target_only", "source_only"], permutations=8, n_jobs=1, held_out_sessions=None,
    ), **overrides))


def _fake_loader(calls, gains):
    def load_conditions(root, subject, window):
        calls.append((subject, window))
        X_pron, y_pron, X_inner, y_inner = _subject(gain=gains[subject])
        return {
            "pronounced": (X_pron, y_pron), "inner_speech": (X_inner, y_inner),
            "sessions": {"pronounced": _sessions(len(y_pron)), "inner_speech": _sessions(len(y_inner), seed=6)},
        }

    return load_conditions


def test_cli_held_out_sessions_store_the_session_fold_null(tmp_path, monkeypatch):
    from experiments.inner_speech import exp11_permutation_null as cli

    monkeypatch.setattr(cli, "load_conditions", _fake_loader([], {"sub-01": 1.2}))
    cli.run_subject(_args(tmp_path, cells=["transfer"], held_out_sessions=list(SESSIONS)), "sub-01")
    stored = cli.load_null(cli.null_path(tmp_path, "sub-01", "Riemannian"))["transfer"]
    X_pron, y_pron, X_inner, y_inner = data = _subject(gain=1.2)
    expected = permutation_null(
        "Riemannian", *data, seeds=(0, 1), permutations=8, cells=("transfer",), held_out_sessions=SESSIONS,
        sessions=(_sessions(len(y_pron)), _sessions(len(y_inner), seed=6)),
    )
    assert stored["observed"] == expected["observed"]["transfer"]
    np.testing.assert_array_equal(stored["null"], expected["null"]["transfer"])
    assert stored["n_test"] == expected["n_test"]["transfer"] < len(y_inner) / 2


def test_cli_resumes_per_cell_and_writes_thresholds(tmp_path, monkeypatch):
    from experiments.inner_speech import exp11_permutation_null as cli

    calls = []
    monkeypatch.setattr(cli, "load_conditions", _fake_loader(calls, {"sub-01": 4.0}))
    cli.run_subject(_args(tmp_path), "sub-01")
    first = cli.load_null(cli.null_path(tmp_path, "sub-01", "Riemannian"))
    assert set(first) == {"target_only", "source_only"}
    assert first["target_only"]["null"].shape == (8,)

    cli.run_subject(_args(tmp_path), "sub-01")
    assert calls == [("sub-01", "action")]

    cli.run_subject(_args(tmp_path, cells=["target_only", "source_only", "transfer"]), "sub-01")
    assert len(calls) == 2
    second = cli.load_null(cli.null_path(tmp_path, "sub-01", "Riemannian"))
    assert set(second) == {"target_only", "source_only", "transfer"}
    np.testing.assert_array_equal(second["target_only"]["null"], first["target_only"]["null"])

    thresholds = pd.read_csv(tmp_path / "thresholds.csv")
    assert list(thresholds.columns) == [
        "subject", "model", "cell", "n_test", "observed", "threshold95", "p_value", "binomial_threshold",
        "permutations",
    ]
    assert sorted(thresholds["cell"]) == ["source_only", "target_only", "transfer"]
    assert set(thresholds["permutations"]) == {8}
    assert set(thresholds["p_value"]) == {1 / 9}


def test_cli_summary_counts_participants_and_tests_the_group_mean(tmp_path, monkeypatch):
    from experiments.inner_speech import exp11_permutation_null as cli

    monkeypatch.setattr(cli, "load_conditions", _fake_loader([], {"sub-01": 4.0, "sub-02": 1.0}))
    for subject in ("sub-01", "sub-02"):
        cli.run_subject(_args(tmp_path), subject)
    summary = cli.summarize(tmp_path).set_index("cell")
    thresholds = pd.read_csv(tmp_path / "thresholds.csv")
    nulls = [cli.load_null(cli.null_path(tmp_path, subject, "Riemannian")) for subject in ("sub-01", "sub-02")]
    for cell in ("target_only", "source_only"):
        rows = thresholds[thresholds["cell"] == cell]
        group_null = (nulls[0][cell]["null"] + nulls[1][cell]["null"]) / 2
        assert summary.loc[cell, "n_subjects"] == 2
        assert summary.loc[cell, "subjects_above_permutation"] == (rows["observed"] > rows["threshold95"]).sum() >= 1
        assert summary.loc[cell, "subjects_above_binomial"] == (rows["observed"] > rows["binomial_threshold"]).sum()
        assert summary.loc[cell, "mean_accuracy"] == pytest.approx(rows["observed"].mean())
        assert summary.loc[cell, "group_p"] == pytest.approx(
            (1 + np.sum(group_null >= rows["observed"].mean())) / 9
        )
