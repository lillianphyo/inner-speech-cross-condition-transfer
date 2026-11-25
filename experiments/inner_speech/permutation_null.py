"""Permutation null that matches the full procedure of the covariance pipelines on ds003626.

One permutation shuffles the training and validation labels of every seed, refits the label stage
(grid selected on the permuted validation labels), scores the true test labels and averages over
the seeds, so the null has the same seed-mean form as the reported accuracy. The splits are those
of `run_subject_arms`; the permutations draw from their own generators. For the networks, the
permuted-label arms that already ran are pooled instead of refitting.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.inner_speech.classical import classical_features, classical_predict
from experiments.inner_speech.honest_transfer import CHANCE, session_split
from src.data.transforms import shuffle_labels
from src.data.leakage import assert_disjoint
from src.data.splits import split_indices

CELLS = {
    "target_only": ("target", "inner"),
    "reciprocal": ("target", "pronounced"),
    "reciprocal_heldout": ("target", "pronounced_heldout"),
    "transfer": ("transfer", "inner"),
    "combined": ("combined", "inner"),
    "source_only": ("source", "pronounced_heldout"),
}
FITS = ("target", "transfer", "combined", "source")
PERMUTATION_STREAM = 100
TIE_TOLERANCE = 1e-9


def subject_fits(
    X_pron, y_pron, X_inner, y_inner, seed: int, held_out_session: str | None = None, sessions=None,
) -> dict[str, tuple]:
    """`(train, val, tests)` of every fit behind `CELLS`, on the splits `run_subject_arms` draws for `seed`.

    With `held_out_session` and `sessions = (sessions_pron, sessions_inner)`, every test set is that session.
    """
    assert_disjoint(X_pron, X_inner)
    rng, rng_source = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    if held_out_session is None:
        train_i, val_i, test_i = split_indices(y_inner, (0.6, 0.2, 0.2), rng)
        train_p, val_p = split_indices(y_pron, (0.8, 0.2), rng)
        test_p = np.arange(len(y_pron))
        train_s, val_s, test_s = split_indices(y_pron, (0.6, 0.2, 0.2), rng_source)
    else:
        sessions_pron, sessions_inner = sessions
        train_i, val_i, test_i = session_split(y_inner, sessions_inner, held_out_session, rng)
        train_p, val_p, test_p = session_split(y_pron, sessions_pron, held_out_session, rng)
        train_s, val_s, test_s = session_split(y_pron, sessions_pron, held_out_session, rng_source)

    inner_train, inner_val = (X_inner[train_i], y_inner[train_i]), (X_inner[val_i], y_inner[val_i])
    pron_train, pron_val = (X_pron[train_p], y_pron[train_p]), (X_pron[val_p], y_pron[val_p])
    inner_test = {"inner": (X_inner[test_i], y_inner[test_i])}
    heldout = {"pronounced_heldout": (X_pron[test_s], y_pron[test_s])}
    combined = (np.concatenate([pron_train[0], inner_train[0]]), np.concatenate([pron_train[1], inner_train[1]]))
    return {
        "target": (inner_train, inner_val, dict(inner_test, pronounced=(X_pron[test_p], y_pron[test_p]), **heldout)),
        "transfer": (pron_train, pron_val, inner_test),
        "combined": (combined, inner_val, inner_test),
        "source": ((X_pron[train_s], y_pron[train_s]), (X_pron[val_s], y_pron[val_s]), heldout),
    }


def label_free_cache(
    name: str, X_pron, y_pron, X_inner, y_inner, *, seeds, fits, held_out_sessions=(None,), sessions=None,
) -> dict:
    """Features and labels of every `((seed, fold), fit)`; nothing in it depends on a label permutation.

    A fold is one held-out session, or the pooled-session split when `held_out_sessions` is `(None,)`.
    """
    cache = {}
    for seed in seeds:
        for fold, session in enumerate(held_out_sessions):
            splits = subject_fits(X_pron, y_pron, X_inner, y_inner, seed, session, sessions)
            for fit in fits:
                train, val, tests = splits[fit]
                features = classical_features(name, train[0], val[0], *[X for X, _ in tests.values()])
                stream = [] if session is None else [fold]
                cache[(seed, fold), fit] = (features, train[1], val[1], {t: y for t, (_, y) in tests.items()}, stream)
    return cache


def seed_mean_scores(name: str, cache: dict, cells, permutation: int | None = None) -> dict[str, float]:
    """Accuracy of each cell on the true test labels, averaged over the seeds and folds of `cache`.

    With a `permutation` index, the training and validation labels of every fit are shuffled first.
    """
    scores = {cell: [] for cell in cells}
    for ((seed, _), fit), (features, y_train, y_val, y_tests, stream) in cache.items():
        if fit in {CELLS[cell][0] for cell in cells}:
            if permutation is not None:
                rng = np.random.default_rng([seed, PERMUTATION_STREAM, permutation, FITS.index(fit), *stream])
                y_train, y_val = shuffle_labels(y_train, rng), shuffle_labels(y_val, rng)
            _, predictions = classical_predict(name, features, y_train, y_val, seed=seed)
            predicted = dict(zip(y_tests, predictions))
            for cell in cells:
                if CELLS[cell][0] == fit:
                    test = CELLS[cell][1]
                    scores[cell].append(np.mean(predicted[test] == y_tests[test]))
    return {cell: float(np.mean(values)) for cell, values in scores.items()}


def permutation_null(
    name: str, X_pron, y_pron, X_inner, y_inner, *,
    seeds=(0, 1, 2), permutations: int = 1000, cells=tuple(CELLS), n_jobs: int = 1,
    held_out_sessions=(None,), sessions=None,
) -> dict[str, dict]:
    """Observed seed-mean accuracy, its `permutations` null seed-means and the test size, per cell.

    With `held_out_sessions` and `sessions = (sessions_pron, sessions_inner)`, the mean is over seeds and
    held-out sessions and the test size is that of the smallest session.
    """
    unknown = set(cells) - set(CELLS)
    if unknown:
        raise ValueError(f"unknown cell(s): {sorted(unknown)}")
    fits = [fit for fit in FITS if fit in {CELLS[cell][0] for cell in cells}]
    cache = label_free_cache(
        name, X_pron, y_pron, X_inner, y_inner,
        seeds=seeds, fits=fits, held_out_sessions=tuple(held_out_sessions), sessions=sessions,
    )
    draws = Parallel(n_jobs=n_jobs)(
        delayed(seed_mean_scores)(name, cache, cells, permutation) for permutation in range(permutations)
    )
    return dict(
        observed=seed_mean_scores(name, cache, cells),
        null={cell: np.array([draw[cell] for draw in draws]) for cell in cells},
        n_test={
            cell: min(len(entry[3][CELLS[cell][1]]) for (_, fit), entry in cache.items() if fit == CELLS[cell][0])
            for cell in cells
        },
    )


def permutation_p(observed: float, null: np.ndarray) -> float:
    """Share of null values that reach the observed one, counting values equal up to rounding as ties."""
    return (1 + int(np.sum(null >= observed - TIE_TOLERANCE))) / (1 + len(null))


def threshold_row(observed: float, null: np.ndarray, n_test: int) -> dict:
    """Permutation threshold and p of one seed-mean beside the binomial threshold for one test set."""
    return dict(
        n_test=n_test, observed=observed, threshold95=float(np.percentile(null, 95)),
        p_value=permutation_p(observed, null),
        binomial_threshold=stats.binom.ppf(0.95, n_test, CHANCE) / n_test, permutations=len(null),
    )


def pooled_network_null(results: pd.DataFrame, *, seeds=(0, 1, 2)) -> pd.DataFrame:
    """Participant-level seed-means of the permuted-label network arms that score inner speech.

    `shuffle_finetune*` is left out because its fine-tune stage sees true labels, `shuffle_source`
    because it scores pronounced trials. `results` must hold one window.
    """
    windows = sorted(results["window"].unique())
    if len(windows) != 1:
        raise ValueError(f"the pooled null needs one window, got {windows}")
    arm = results["arm"]
    pool = results[
        arm.str.startswith("shuffle_") & ~arm.str.startswith("shuffle_finetune") & (arm != "shuffle_source")
        & results["seed"].isin(seeds)
    ]
    keys = ["model", "arm", "subject"] + [key for key in ("mmd_weight",) if key in pool]
    return pool.groupby(keys, dropna=False, as_index=False)["accuracy"].mean()
