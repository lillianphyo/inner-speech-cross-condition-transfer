"""Paper tables: paired effects with t-interval and minimum detectable effect, the appendix
longtable, and byte-for-byte regeneration of the committed tables from runs/."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.inner_speech.paper_tables import (
    accuracy_cell,
    appendix_table,
    channel_rows,
    control_rows,
    effect_rows,
    holm,
    mmd_rows,
    mmd_tests,
    reciprocal_rows,
    schedule_rows,
    schedule_tests,
    shuffled_reference,
    load_runs,
    main,
    paired_effect,
    most_permutations,
    heldout_permutation_lines,
    permutation_run_dirs,
    permutation_rows,
    signed,
)


MODELS_ALL = ("EEGNet", "ShallowConvNet", "CSP+LDA", "Riemannian")

def test_signed_uses_latex_minus():
    assert signed(-0.94) == "$-$0.9"
    assert signed(0.75) == "+0.8"
    assert signed(0.0) == "+0.0"


def test_paired_effect_matches_t_interval_and_mde():
    diff = np.array([0.01, 0.03, -0.02, 0.04, 0.00, 0.02, 0.05, -0.01, 0.03, 0.02])
    b = pd.Series(0.25, index=[f"sub-{i:02d}" for i in range(1, 11)])
    mean, low, high, mde = paired_effect(b + diff, b)
    d = diff * 100
    se = d.std(ddof=1) / np.sqrt(10)
    assert mean == pytest.approx(d.mean())
    assert high - mean == pytest.approx(stats.t.ppf(0.975, 9) * se)
    assert mean - low == pytest.approx(stats.t.ppf(0.975, 9) * se)
    assert mde == pytest.approx((stats.t.ppf(0.95, 9) + stats.t.ppf(0.80, 9)) * se)


def test_paired_effect_pairs_by_participant_not_position():
    a = pd.Series([0.30, 0.40], index=["sub-02", "sub-01"])
    b = pd.Series([0.20, 0.30, 0.99], index=["sub-01", "sub-02", "sub-03"])
    mean, *_ = paired_effect(a, b)
    assert mean == pytest.approx(((0.40 - 0.20) + (0.30 - 0.30)) / 2 * 100)


def _runs(arms, models, seeds, fractions=(1.0,)):
    rows = []
    for subject in [f"sub-{i:02d}" for i in range(1, 4)]:
        for model in models:
            for arm in arms:
                for fraction in fractions:
                    for seed in seeds:
                        rows.append(dict(subject=subject, window="action", model=model, seed=seed, arm=arm,
                                         train_fraction=fraction, accuracy=0.25 + 0.01 * seed))
    return pd.DataFrame(rows)


def test_effect_rows_marks_models_without_finetune_runs():
    models = ("EEGNet", "ShallowConvNet", "CSP+LDA", "Riemannian")
    within = _runs(["target_only", "transfer", "shuffle_transfer"], models, [0, 1])
    finetune = _runs(["target_only", "finetune"], models[:2], [0], fractions=(0.25, 0.5, 1.0))
    rows = effect_rows(within, finetune)
    assert len(rows) == 6
    assert rows[0].startswith(r"Inner-only $-$ chance & ")
    assert all(row.endswith(r" & -- & -- \\") for row in rows[3:])
    assert r"Fine-tune $-$ inner-only (25\%)" in rows[3]


def test_appendix_table_orders_and_labels_cells():
    summary = pd.DataFrame([
        dict(window=w, model=m, arm=a, train_fraction=f, mean_accuracy=0.3, ci95_low=0.21, ci95_high=0.39,
             p_above_chance=0.0123, p_holm=0.5, subjects_above_chance=7, binomial_threshold=0.4166,
             subjects_above_binomial=1)
        for w in ("cue", "full")
        for m in ("Riemannian", "EEGNet")
        for a, f in (("reciprocal", 1.0), ("target_only", 0.5), ("source_only", 1.0))
    ])
    body = [line for line in appendix_table(summary).splitlines() if line.startswith(("full", "cue"))]
    assert [line.split(" & ")[:3] for line in body[:3]] == [
        ["full", "EEGNet", "overt-only"], ["full", "EEGNet", "inner-only"], ["full", "EEGNet", "reciprocal"]]
    assert body[3].startswith("full & Riemannian")
    assert body[6].startswith("cue & EEGNet")
    assert body[1] == r"full & EEGNet & inner-only & 0.50 & 0.300 [0.21, 0.39] & 0.012 & 0.50 & 7 & 0.417 & 1 \\"
    assert body[0].split(" & ")[3] == ""


def _channel_runs(accuracy):
    return pd.DataFrame([
        dict(subject=subject, window="action", model="EEGNet", seed=seed, condition=condition, arm=arm,
             train_fraction=1.0, accuracy=value + offset)
        for subject, offset in (("sub-01", 0.00), ("sub-02", 0.02), ("sub-03", 0.04))
        for seed in (0, 1)
        for arm in ("source_only", "target_only")
        for condition, value in accuracy.items()
    ])


def test_channel_rows_pair_each_anatomical_set_with_the_mean_of_equal_size_random_draws():
    runs = _channel_runs({
        "left_primary_strip": 0.30, "right_primary_strip": 0.28, "random_3_0": 0.27, "random_3_1": 0.29,
        "left_sensorimotor": 0.31, "right_sensorimotor": 0.35, "random_9_0": 0.33, "random_9_1": 0.35,
    })
    rows = channel_rows(runs)
    assert [row.split(" & ")[0] for row in rows] == [
        r"Left motor strip $-$ random (3)", r"Right motor strip $-$ random (3)",
        r"Left sensorimotor $-$ random (9)", r"Right sensorimotor $-$ random (9)"]
    assert [row.split(" & ")[1].split(" ")[0] for row in rows] == ["+2.0", "+0.0", "$-$3.0", "+1.0"]
    assert all(row.endswith(r" \\") for row in rows)
    assert all(len(row.split(" & ")) == 4 for row in rows)


def test_channel_rows_use_the_overt_arm_only():
    runs = _channel_runs({"left_primary_strip": 0.30, "right_primary_strip": 0.30, "random_3_0": 0.30,
                          "left_sensorimotor": 0.30, "right_sensorimotor": 0.30, "random_9_0": 0.30})
    runs.loc[(runs.arm == "target_only") & (runs.condition == "left_primary_strip"), "accuracy"] += 0.5
    assert channel_rows(runs)[0].split(" & ")[1].startswith("+0.0")


def test_committed_tables_regenerate_from_runs(tmp_path):
    main(["--runs", str(ROOT / "runs"), "--out-dir", str(tmp_path)])
    names = ("supp_within.tex", "effect_rows.tex", "channel_rows.tex", "schedule_rows.tex", "schedule_effect_rows.tex",
             "reciprocal_rows.tex", "control_rows.tex", "mmd_rows.tex", "schedule_tests.txt", "mmd_tests.txt",
             "permutation_rows.tex", "permutation_heldout.txt", "shuffled_reference.txt")
    for name in names:
        assert (tmp_path / name).read_text() == (ROOT / "tables" / name).read_text()


def test_load_runs_pools_every_participant():
    runs = load_runs(ROOT / "runs" / "finetune")
    assert sorted(runs.subject.unique()) == [f"sub-{i:02d}" for i in range(1, 11)]


def _arm_runs(accuracy, models=("EEGNet", "ShallowConvNet"), fractions=(1.0,), n_test=40, extra=None):
    return pd.DataFrame([
        dict(subject=subject, window="action", model=model, seed=seed, arm=arm, train_fraction=fraction,
             n_test=n_test, accuracy=value + offset, **(extra or {}))
        for subject, offset in (("sub-01", 0.00), ("sub-02", 0.02), ("sub-03", 0.04))
        for model in models for seed in (0, 1) for fraction in fractions
        for arm, value in accuracy.items()
    ])


def test_accuracy_cell_gives_the_mean_and_t_interval_over_participants():
    values = pd.Series([0.20, 0.30, 0.40])
    half = stats.t.ppf(0.975, 2) * values.std(ddof=1) / np.sqrt(3)
    assert accuracy_cell(values) == f"0.300 [{0.3 - half:.3f}, {0.3 + half:.3f}]"


def test_schedule_rows_list_each_schedule_with_its_control_and_paired_effects():
    arms = {"target_only": 0.25, "finetune_lowlr": 0.27, "shuffle_finetune_lowlr": 0.26,
            "finetune_frozen": 0.24, "shuffle_finetune_frozen": 0.25}
    accuracy, effects = schedule_rows(_arm_runs(arms, fractions=(0.25, 1.0)))
    assert len(accuracy) == 8 and len(effects) == 8
    assert accuracy[0].startswith(r"25\% & Low rate & 0.290 [")
    assert accuracy[1].startswith(r" & \emph{permuted pre-training} & ")
    assert effects[0].startswith(r"Low rate $-$ inner-only (25\%) & +2.0 [")
    assert effects[1].startswith(r"Low rate $-$ permuted pre-training (25\%) & +1.0 [")
    assert effects[2].startswith(r"Frozen $-$ inner-only (25\%) & $-$1.0 [")


def test_reciprocal_rows_pair_the_inner_trained_model_with_overt_only_on_the_same_seeds():
    reciprocal = _arm_runs({"reciprocal_heldout": 0.26}, models=MODELS_ALL, n_test=20)
    within = _arm_runs({"source_only": 0.36}, models=MODELS_ALL, n_test=20)
    within = pd.concat([within, within.assign(seed=4, accuracy=0.9)])
    rows = reciprocal_rows(reciprocal, within, seeds=(0, 1))
    assert rows[0].startswith("Reciprocal, overt-only test trials & 0.280 [")
    assert rows[0].split(" & ")[1].endswith("; 3, 0")
    assert rows[1].startswith("Overt-only, same trials & 0.380 [")
    assert rows[2].startswith(r"Reciprocal $-$ overt-only & $-$10.0 [")
    assert all(len(row.split(" & ")) == 5 for row in rows)


def test_control_rows_report_the_shuffled_means_and_dash_where_an_arm_was_not_run():
    combined = _arm_runs({"shuffle_combined": 0.25}, models=MODELS_ALL)
    mmd = _arm_runs({"shuffle_mmd": 0.24})
    rows = control_rows(combined, mmd)
    assert rows[0] == r"\quad \emph{shuffled combined} & \emph{0.270} & \emph{0.270} & \emph{0.270} & \emph{0.270} \\"
    assert rows[1] == r"\quad \emph{shuffled MMD} & \emph{0.260} & \emph{0.260} & -- & -- \\"


def test_mmd_rows_show_accuracy_and_discrepancy_for_each_weight():
    log = dict(mmd2_train_end=0.04, mmd2_train_null_end=0.01, mmd2_heldout_end=0.07, mmd2_heldout_null_end=0.04)
    reference = _arm_runs({"transfer": 0.25}, extra=log)
    weighted = {"0.1": _arm_runs({"mmd": 0.26, "shuffle_mmd": 0.25}, extra=dict(log, mmd2_train_end=0.02))}
    rows = mmd_rows(reference, weighted)
    assert len(rows) == 4
    assert rows[0].startswith("EEGNet & 0 & 0.270 [") and rows[0].endswith(r"& -- & -- & 0.040 (0.010) & 0.070 (0.040) \\")
    assert rows[1].startswith(" & 0.1 & 0.280 [")
    assert "+1.0 [" in rows[1] and rows[1].endswith(r"& 0.020 (0.010) & 0.070 (0.040) \\")
    assert rows[2].startswith("ShallowConvNet & 0 & ")


def test_channel_rows_count_the_random_draws_below_the_anatomical_set():
    runs = _channel_runs({
        "left_primary_strip": 0.30, "right_primary_strip": 0.28, "random_3_0": 0.27, "random_3_1": 0.29,
        "left_sensorimotor": 0.31, "right_sensorimotor": 0.35, "random_9_0": 0.33, "random_9_1": 0.36,
    })
    rows = channel_rows(runs)
    assert [row.split(" & ")[-1] for row in rows] == [r"2 of 2 \\", r"1 of 2 \\", r"0 of 2 \\", r"1 of 2 \\"]


def test_holm_scales_sorted_p_values_and_keeps_them_monotone():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_schedule_tests_report_one_line_per_comparison_with_corrected_p():
    arms = {"target_only": 0.25, "finetune_lowlr": 0.27, "shuffle_finetune_lowlr": 0.26,
            "finetune_frozen": 0.24, "shuffle_finetune_frozen": 0.25}
    lines = schedule_tests(_arm_runs(arms, fractions=(0.25, 1.0)))
    assert len(lines) == 16
    assert lines[0].startswith("inner-only | Low rate | 25% | EEGNet | positive 3/3 | p ")
    assert all(" | holm " in line for line in lines)


def test_mmd_tests_compare_each_weight_with_its_control_and_with_plain_transfer():
    log = dict(mmd2_train_end=0.04, mmd2_train_null_end=0.01, mmd2_heldout_end=0.07, mmd2_heldout_null_end=0.04)
    reference = _arm_runs({"transfer": 0.25}, extra=log)
    weighted = {"10.0": _arm_runs({"mmd": 0.26, "shuffle_mmd": 0.25}, extra=dict(log, mmd2_train_end=0.02))}
    lines = mmd_tests(reference, weighted)
    assert len(lines) == 2
    assert lines[0].startswith("EEGNet | 10.0 | vs shuffled +1.0 [")
    assert "| vs transfer +1.0 [" in lines[0]
    assert "| train lower 3/3 | heldout lower 0/3" in lines[0]
    assert " holm " in lines[0]


def test_permutation_rows_count_participants_by_permutation_p_and_add_holm_group_p():
    thresholds = pd.DataFrame([
        dict(subject="sub-01", model="Riemannian", cell="reciprocal", observed=0.31, threshold95=0.29,
             binomial_threshold=0.32, p_value=0.01),
        dict(subject="sub-02", model="Riemannian", cell="reciprocal", observed=0.29, threshold95=0.28,
             binomial_threshold=0.32, p_value=0.055),
        dict(subject="sub-01", model="CSP+LDA", cell="source_only", observed=0.45, threshold95=0.34,
             binomial_threshold=0.40, p_value=0.005),
    ])
    summary = pd.DataFrame([
        dict(model="Riemannian", cell="reciprocal", group_p=0.04),
        dict(model="CSP+LDA", cell="source_only", group_p=0.01),
    ])
    assert permutation_rows(thresholds, summary) == [
        r"CSP+LDA & overt-only & 0.450 & 0.340--0.340 & 1 & 0.400--0.400 & 1 & 0.010 & 0.020 \\",
        r"Riemannian & reciprocal & 0.300 & 0.280--0.290 & 1 & 0.320--0.320 & 0 & 0.040 & 0.040 \\",
    ]


def test_most_permutations_keeps_the_run_with_more_permutations_for_each_cell():
    frame = pd.DataFrame([
        dict(model="CSP+LDA", cell="transfer", subject="sub-01", p_value=0.04, permutations=200),
        dict(model="CSP+LDA", cell="transfer", subject="sub-01", p_value=0.06, permutations=1000),
        dict(model="CSP+LDA", cell="combined", subject="sub-01", p_value=0.90, permutations=200),
    ])
    kept = most_permutations(frame)
    assert kept[["cell", "p_value", "permutations"]].values.tolist() == [["transfer", 0.06, 1000], ["combined", 0.90, 200]]


def test_heldout_permutation_lines_give_counts_p_values_thresholds_and_the_pooled_participants():
    thresholds = pd.DataFrame([
        dict(subject="sub-01", model="CSP+LDA", cell="transfer", observed=0.28, p_value=0.026, threshold95=0.271,
             permutations=500),
        dict(subject="sub-02", model="CSP+LDA", cell="transfer", observed=0.24, p_value=0.054, threshold95=0.279,
             permutations=500),
    ])
    summary = pd.DataFrame([dict(model="CSP+LDA", cell="transfer", group_p=0.1936, permutations=500)])
    pooled = pd.DataFrame([
        dict(subject="sub-01", model="CSP+LDA", cell="transfer", p_value=0.20, threshold95=0.306),
        dict(subject="sub-02", model="CSP+LDA", cell="transfer", p_value=0.004, threshold95=0.317),
        dict(subject="sub-02", model="CSP+LDA", cell="combined", p_value=0.001, threshold95=0.400),
    ])
    assert heldout_permutation_lines(thresholds, summary, pooled) == [
        "CSP+LDA transfer, held-out session: accuracy 0.260, 1 of 2 participants with permutation p <= 0.05 "
        "(sub-01), two smallest p 0.026 and 0.054, group p 0.194, 500 permutations, "
        "thresholds 0.271--0.279 (pooled-session 0.306--0.317), pooled-session participants with p <= 0.05: sub-02",
    ]


def test_permutation_run_dirs_keep_the_held_out_session_run_out_of_the_pooled_table(tmp_path):
    for name in ("permutation_null_csp", "permutation_null_csp_transfer_1000",
                 "permutation_null_csp_transfer_heldout_session"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run_config.json").write_text(
            '{"held_out_sessions": ["ses-01"]}' if "heldout" in name else '{"permutations": 200}')
    pooled, heldout = permutation_run_dirs(tmp_path)
    assert [path.name for path in pooled] == ["permutation_null_csp", "permutation_null_csp_transfer_1000"]
    assert [path.name for path in heldout] == ["permutation_null_csp_transfer_heldout_session"]


def test_shuffled_reference_counts_network_participants_above_the_pooled_shuffled_runs():
    runs = _arm_runs({"shuffle_target": 0.24, "shuffle_transfer": 0.25, "shuffle_source": 0.26,
                      "target_only": 0.20, "transfer": 0.27, "combined": 0.30, "source_only": 0.40})
    lines = shuffled_reference(runs)
    assert lines[0] == "inner test: 12 shuffled participant means, 95th percentile 0.290, maximum 0.290"
    assert lines[1] == "  EEGNet inner-only: 0 of 3 above"
    assert lines[3] == "  EEGNet combined: 3 of 3 above"
    assert lines[7] == "overt test: 6 shuffled participant means, 95th percentile 0.300, maximum 0.300"
    assert lines[8] == "  EEGNet overt-only: 3 of 3 above"
