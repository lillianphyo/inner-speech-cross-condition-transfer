"""MMD domain-adaptation arm of the honest transfer harness."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.inner_speech.exp02_cross_dataset import get_model
from experiments.inner_speech.honest_transfer import MMD_WEIGHT, run_subject_arms
from experiments.inner_speech.mmd import feature_mmd, mmd_rbf, mmd_regularizer
from tests.test_honest_transfer import CONFIG, N_CH, N_TIMES, _condition


def test_mmd_is_near_zero_for_one_distribution_and_positive_for_shifted_ones():
    rng = torch.Generator().manual_seed(0)
    a, b = torch.randn(64, 10, generator=rng), torch.randn(64, 10, generator=rng)
    same = mmd_rbf(a, b).item()
    shifted = mmd_rbf(a, b + 3.0).item()
    assert abs(same) < 0.05
    assert shifted > 10 * max(same, 1e-3)


@pytest.mark.parametrize("name", ["EEGNet", "ShallowConvNet"])
def test_network_features_feed_the_classifier(name):
    model = get_model(name, N_CH, N_TIMES, 4).eval()
    x = torch.randn(5, N_CH, N_TIMES)
    assert torch.allclose(model(x), model.fc(model.features(x)))


def test_regularizer_returns_a_differentiable_scalar():
    rng = np.random.default_rng(0)
    source = rng.standard_normal((40, N_CH, N_TIMES)).astype(np.float32)
    target = rng.standard_normal((30, N_CH, N_TIMES)).astype(np.float32) + 2.0
    model = get_model("ShallowConvNet", N_CH, N_TIMES, 4)
    penalty = mmd_regularizer(source, target, weight=0.5, batch_size=16, device="cpu", rng=rng)(model)
    assert penalty.shape == () and penalty.requires_grad and torch.isfinite(penalty)


def _rows(shared_signal: bool, seed=0):
    rng = np.random.default_rng(seed)
    X_pron, y_pron = _condition(20, rng, signal=True)
    X_inner, y_inner = _condition(30, rng, signal=shared_signal)
    rows = run_subject_arms(
        X_pron, y_pron, X_inner, y_inner,
        model_name="ShallowConvNet", seed=seed, config=CONFIG, device="cpu", arms=("mmd", "transfer"),
    )
    return {row["arm"]: row for row in rows}


def test_mmd_arm_transfers_a_shared_code_and_records_its_weight():
    rows = _rows(shared_signal=True)
    assert rows["mmd"]["accuracy"] > 0.6
    assert rows["mmd"]["n_test"] == rows["transfer"]["n_test"]
    assert rows["mmd"]["mmd_weight"] == MMD_WEIGHT
    assert "mmd_weight" not in rows["transfer"]


def test_mmd_arm_cannot_invent_an_inner_speech_code():
    rows = _rows(shared_signal=False)
    assert rows["mmd"]["accuracy"] < 0.5


def test_mmd_arm_is_refused_for_classical_models():
    rng = np.random.default_rng(0)
    X_pron, y_pron = _condition(20, rng, signal=True)
    X_inner, y_inner = _condition(20, rng, signal=True)
    with pytest.raises(ValueError, match="mmd"):
        run_subject_arms(X_pron, y_pron, X_inner, y_inner, model_name="CSP+LDA", seed=0, arms=("mmd",))


def test_feature_mmd_is_small_for_one_distribution_and_leaves_the_model_as_it_was():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = get_model("ShallowConvNet", N_CH, N_TIMES, 4).train()
    a, b = (rng.standard_normal((40, N_CH, N_TIMES)).astype(np.float32) for _ in range(2))
    state = torch.random.get_rng_state()
    same = feature_mmd(model, a, b, "cpu")
    shifted = feature_mmd(model, a, 3.0 * b + 2.0, "cpu")
    assert torch.equal(state, torch.random.get_rng_state())
    assert model.training
    assert all(parameter.grad is None for parameter in model.parameters())
    assert isinstance(same, float)
    assert shifted > 5 * same
    value, null = feature_mmd(model, a, 3.0 * b + 2.0, "cpu", np.random.default_rng(0))
    assert value == shifted and null < value / 5
    value, null = feature_mmd(model, a, b, "cpu", np.random.default_rng(0))
    assert value == same and abs(value - null) < 0.5 * null


def _logged(arms, mmd_weight=MMD_WEIGHT, log=True, model_name="ShallowConvNet", shift=0.0):
    rng = np.random.default_rng(0)
    X_pron, y_pron = _condition(20, rng, signal=True)
    X_inner, y_inner = _condition(30, rng, signal=True)
    X_inner = (X_inner + shift).astype(np.float32)
    rows = run_subject_arms(
        X_pron, y_pron, X_inner, y_inner, model_name=model_name, seed=0, config=CONFIG, device="cpu",
        arms=arms, mmd_weight=mmd_weight, log_discrepancy=log,
    )
    return {row["arm"]: row for row in rows}


LOG_COLUMNS = {f"mmd2_{pair}_{moment}" for pair in ("train", "train_null", "heldout", "heldout_null")
               for moment in ("start", "end")}


def test_logging_the_discrepancy_does_not_change_any_accuracy():
    arms = ("transfer", "mmd", "shuffle_mmd")
    logged, plain = _logged(arms), _logged(arms, log=False)
    assert {arm: row["accuracy"] for arm, row in logged.items()} == {arm: row["accuracy"] for arm, row in plain.items()}
    assert all(LOG_COLUMNS <= set(row) for row in logged.values())
    assert not any(LOG_COLUMNS & set(row) for row in plain.values())


def test_weight_reaches_the_row_and_the_penalty_lowers_the_optimised_discrepancy():
    reference = _logged(("transfer",), shift=1.5)["transfer"]
    strong = _logged(("mmd",), mmd_weight=1.0, shift=1.5)["mmd"]
    assert strong["mmd_weight"] == 1.0
    assert strong["mmd2_train_end"] < reference["mmd2_train_end"]
    assert strong["mmd2_train_null_start"] < strong["mmd2_train_start"]


def test_shuffle_mmd_collapses_and_is_refused_for_classical_models():
    rows = _logged(("mmd", "shuffle_mmd"), log=False)
    assert rows["mmd"]["accuracy"] > 0.6
    assert rows["shuffle_mmd"]["accuracy"] < 0.5
    assert rows["shuffle_mmd"]["mmd_weight"] == MMD_WEIGHT
    with pytest.raises(ValueError, match="mmd"):
        _logged(("shuffle_mmd",), log=False, model_name="CSP+LDA")


def test_classical_transfer_ignores_the_discrepancy_log():
    row = _logged(("transfer",), model_name="Riemannian")["transfer"]
    assert not LOG_COLUMNS & set(row)
