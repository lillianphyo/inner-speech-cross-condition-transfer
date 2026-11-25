"""Rebuild the paired-effect table (tab:effect), the matched-size channel contrasts (tab:channelpairs), the
revision tables (fine-tuning schedules, reciprocal on identical trials, shuffled controls, MMD weights) and the
appendix longtable (Table A1) from runs/.

    python experiments/inner_speech/paper_tables.py --runs runs --out-dir tables
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CHANCE = 0.25
MODELS = ("EEGNet", "ShallowConvNet", "CSP+LDA", "Riemannian")
WINDOWS = ("full", "action", "cue")
ARM_LABELS = {
    "source_only": "overt-only",
    "shuffle_source": "shuffled overt",
    "target_only": "inner-only",
    "shuffle_target": "shuffled inner",
    "transfer": "transfer",
    "shuffle_transfer": "shuffled transfer",
    "mmd": "transfer + MMD",
    "combined": "combined",
    "reciprocal": "reciprocal",
    "reciprocal_heldout": "reciprocal (held-out)",
}
NETWORKS = ("EEGNet", "ShallowConvNet")
SHUFFLED_REFERENCES = (
    ("inner test", ("shuffle_target", "shuffle_transfer"), ("target_only", "transfer", "combined")),
    ("overt test", ("shuffle_source",), ("source_only",)),
)
PERMUTATION_CELLS = ("source_only", "target_only", "transfer", "combined", "reciprocal", "reciprocal_heldout")
FINETUNE_FRACTIONS = (0.25, 0.5, 1.0)
SCHEDULES = {"Low rate": "lowlr", "Frozen": "frozen"}
REVISION_SEEDS = (0, 1, 2)
CHANNEL_CONTRASTS = (
    ("Left motor strip", "left_primary_strip", 3),
    ("Right motor strip", "right_primary_strip", 3),
    ("Left sensorimotor", "left_sensorimotor", 9),
    ("Right sensorimotor", "right_sensorimotor", 9),
)
HEADER_ROW = (r"\textbf{Window} & \textbf{Model} & \textbf{Arm} & \textbf{Frac.} & \textbf{Mean [95\% CI]} & $p$ & "
              r"$\tilde{p}$ & $n_{>0.25}$ & $\theta$ & $n_{>\theta}$ \\")
APPENDIX_HEAD = "\n".join([
    r"\setlength{\tabcolsep}{3.5pt}",
    r"\setlength{\LTcapwidth}{\textwidth}",
    r"\begin{longtable}{llllcccccc}",
    r"\caption{Every cell of the subject-dependent evaluation (Table~\ref{tab:within} shows the action-window subset). "
    r"Mean accuracy over ten participants with 95\% $t$-CI; $p$, one-sided Wilcoxon against 0.250; $\tilde{p}$, "
    r"Holm-corrected over the 126 cells; $n_{>0.25}$, participants above chance; $\theta$, the largest per-participant "
    r"binomial threshold in the cell; $n_{>\theta}$, participants above their own threshold. Calibration fraction shown "
    r"for inner-only only.\label{tab:supp}}\\",
    r"\toprule", HEADER_ROW, r"\midrule", r"\endfirsthead",
    r"\multicolumn{10}{l}{\emph{Table A1, continued.}}\\",
    r"\toprule", HEADER_ROW, r"\midrule", r"\endhead",
    r"\bottomrule", r"\endlastfoot",
])


def load_runs(run_dir: Path) -> pd.DataFrame:
    return pd.concat([pd.read_csv(path) for path in sorted(Path(run_dir).glob("sub-*.csv"))], ignore_index=True)


def per_participant(runs: pd.DataFrame, model: str, arm: str, fraction: float | None = None) -> pd.Series:
    """Action-window accuracy of one model and arm, mean over seeds, indexed by participant."""
    cell = runs[(runs.window == "action") & (runs.model == model) & (runs.arm == arm)]
    if fraction is not None:
        cell = cell[cell.train_fraction == fraction]
    return cell.groupby("subject").accuracy.mean()


def paired_effect(a: pd.Series, b: pd.Series) -> tuple[float, float, float, float]:
    """Mean a - b in percentage points over shared participants, its 95% t-interval and the one-sided
    alpha 0.05 / power 0.80 minimum detectable effect (manuscript eq:mde)."""
    diff = (a - b).dropna() * 100
    n = len(diff)
    se = diff.std(ddof=1) / np.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    mde = (stats.t.ppf(0.95, n - 1) + stats.t.ppf(0.80, n - 1)) * se
    return diff.mean(), diff.mean() - half, diff.mean() + half, mde


def accuracy_cell(values: pd.Series) -> str:
    """Mean over participants with its 95% t-interval."""
    half = stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return f"{values.mean():.3f} [{values.mean() - half:.3f}, {values.mean() + half:.3f}]"


def percent(fraction: float) -> str:
    return f"{fraction:.0%}".replace("%", r"\%")


def signed(value: float) -> str:
    text = f"{value:+.1f}".replace("-0.0", "+0.0")
    return "$-$" + text[1:] if text.startswith("-") else text


def effect_cell(a: pd.Series, b: pd.Series) -> str:
    mean, low, high, mde = paired_effect(a, b)
    return f"{signed(mean)} [{signed(low)}, {signed(high)}]; {mde:.1f}"


def effect_rows(within: pd.DataFrame, finetune: pd.DataFrame) -> list[str]:
    rows = {r"Inner-only $-$ chance": [], r"Transfer $-$ inner-only": [], r"Transfer $-$ shuffled transfer": []}
    for model in MODELS:
        inner = per_participant(within, model, "target_only", 1.0)
        transfer = per_participant(within, model, "transfer")
        rows[r"Inner-only $-$ chance"].append(effect_cell(inner, inner * 0 + CHANCE))
        rows[r"Transfer $-$ inner-only"].append(effect_cell(transfer, inner))
        rows[r"Transfer $-$ shuffled transfer"].append(effect_cell(transfer, per_participant(within, model, "shuffle_transfer")))
    for fraction in FINETUNE_FRACTIONS:
        label = rf"Fine-tune $-$ inner-only ({fraction:.0%})".replace("%", r"\%")
        rows[label] = [
            effect_cell(per_participant(finetune, model, "finetune", fraction),
                        per_participant(finetune, model, "target_only", fraction))
            if model in set(finetune.model) else "--"
            for model in MODELS
        ]
    return [" & ".join([label, *cells]) + r" \\" for label, cells in rows.items()]


def channel_rows(channels: pd.DataFrame) -> list[str]:
    """Overt-only accuracy of each anatomical electrode set minus the mean of the random draws of equal size,
    paired by participant, with the number of participants in which the anatomical set is higher and the
    number of random draws whose mean over participants lies below that of the anatomical set."""
    overt = channels[channels.arm == "source_only"].groupby(["subject", "condition"]).accuracy.mean().unstack()
    rows = []
    for label, condition, size in CHANNEL_CONTRASTS:
        draws = overt.filter(regex=rf"^random_{size}_")
        random = draws.mean(axis=1)
        higher = int((overt[condition] > random + 1e-12).sum())
        below = int((draws.mean() < overt[condition].mean() - 1e-12).sum())
        rows.append(rf"{label} $-$ random ({size}) & {effect_cell(overt[condition], random)} & {higher} & "
                    rf"{below} of {draws.shape[1]} \\")
    return rows


def schedule_rows(schedule: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Accuracy of each fine-tuning schedule and of its permuted-pre-training control, and the paired
    differences of each schedule against training from scratch and against its control, per fraction."""
    models = [model for model in MODELS if model in set(schedule.model)]
    accuracy, effects = [], []
    for fraction in sorted(schedule.train_fraction.unique()):
        for index, (label, suffix) in enumerate(SCHEDULES.items()):
            tuned = {model: per_participant(schedule, model, f"finetune_{suffix}", fraction) for model in models}
            control = {model: per_participant(schedule, model, f"shuffle_finetune_{suffix}", fraction) for model in models}
            scratch = {model: per_participant(schedule, model, "target_only", fraction) for model in models}
            accuracy.append(" & ".join([percent(fraction) if index == 0 else "", label,
                                        *(accuracy_cell(tuned[model]) for model in models)]) + r" \\")
            accuracy.append(" & ".join(["", r"\emph{permuted pre-training}",
                                        *(accuracy_cell(control[model]) for model in models)]) + r" \\")
            for other, reference in (("inner-only", scratch), ("permuted pre-training", control)):
                effects.append(" & ".join([rf"{label} $-$ {other} ({percent(fraction)})",
                                           *(effect_cell(tuned[model], reference[model]) for model in models)]) + r" \\")
    return accuracy, effects


def holm(p_values) -> list[float]:
    """Holm-corrected p values, in the order given."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    scaled = np.maximum.accumulate(p_values[order] * np.arange(len(p_values), 0, -1)).clip(max=1.0)
    corrected = np.empty_like(scaled)
    corrected[order] = scaled
    return corrected.tolist()


def schedule_tests(schedule: pd.DataFrame) -> list[str]:
    """One-sided Wilcoxon test of each schedule against training from scratch and against its permuted
    pre-training control, Holm-corrected within each of the two families (fractions x schedules x networks)."""
    models = [model for model in MODELS if model in set(schedule.model)]
    lines = []
    for other, reference_arm in (("inner-only", "target_only"), ("permuted pre-training", "shuffle_finetune_{}")):
        family = []
        for fraction in sorted(schedule.train_fraction.unique()):
            for label, suffix in SCHEDULES.items():
                for model in models:
                    diff = (per_participant(schedule, model, f"finetune_{suffix}", fraction)
                            - per_participant(schedule, model, reference_arm.format(suffix), fraction))
                    p_value = stats.wilcoxon(diff, alternative="greater").pvalue if (diff != 0).any() else 1.0
                    family.append((f"{other} | {label} | {fraction:.0%} | {model} | positive {int((diff > 0).sum())}/{len(diff)}",
                                   p_value))
        lines += [f"{name} | p {p_value:.3f} | holm {corrected:.3f}"
                  for (name, p_value), corrected in zip(family, holm([p for _, p in family]))]
    return lines


def reciprocal_rows(reciprocal: pd.DataFrame, within: pd.DataFrame, seeds=REVISION_SEEDS) -> list[str]:
    """The inner-trained model scored on the overt-only test trials, the overt-only arm on the same trials and
    seeds, and their paired difference; the first row adds participants above chance and above their binomial
    threshold."""
    within = within[within.seed.isin(seeds)]
    cells = {"Reciprocal, overt-only test trials": [], "Overt-only, same trials": [], r"Reciprocal $-$ overt-only": []}
    for model in MODELS:
        inner_trained = per_participant(reciprocal, model, "reciprocal_heldout")
        overt = per_participant(within, model, "source_only")
        n_test = reciprocal[(reciprocal.model == model) & (reciprocal.arm == "reciprocal_heldout")].groupby("subject").n_test.min()
        threshold = stats.binom.ppf(0.95, n_test, CHANCE) / n_test
        counts = f"{int((inner_trained > CHANCE).sum())}, {int((inner_trained > threshold).sum())}"
        cells["Reciprocal, overt-only test trials"].append(f"{accuracy_cell(inner_trained)}; {counts}")
        cells["Overt-only, same trials"].append(accuracy_cell(overt))
        cells[r"Reciprocal $-$ overt-only"].append(effect_cell(inner_trained, overt))
    return [" & ".join([label, *row]) + r" \\" for label, row in cells.items()]


def control_rows(combined: pd.DataFrame, mmd: pd.DataFrame) -> list[str]:
    """Shuffled-label means of the combined arm (every decoder) and of the MMD arm (networks)."""
    rows = []
    for label, runs, arm in ((r"shuffled combined", combined, "shuffle_combined"), ("shuffled MMD", mmd, "shuffle_mmd")):
        cells = [rf"\emph{{{per_participant(runs, model, arm).mean():.3f}}}" if model in set(runs.model) else "--"
                 for model in MODELS]
        rows.append(" & ".join([rf"\quad \emph{{{label}}}", *cells]) + r" \\")
    return rows


def mmd_rows(reference: pd.DataFrame, weighted: dict[str, pd.DataFrame]) -> list[str]:
    """Per network and penalty weight (0 = plain transfer): accuracy, its shuffled-label control, their paired
    difference, and the MMD^2 of the selected model on the training and held-out sets with the value expected
    for one distribution in parentheses."""
    def discrepancy(runs, model, arm):
        cell = runs[(runs.model == model) & (runs.arm == arm)].groupby("subject").mean(numeric_only=True).mean()
        return " & ".join(f"{cell[f'mmd2_{pair}_end']:.3f} ({cell[f'mmd2_{pair}_null_end']:.3f})" for pair in ("train", "heldout"))

    rows = []
    for model in [model for model in MODELS if model in set(reference.model)]:
        rows.append(" & ".join([model, "0", accuracy_cell(per_participant(reference, model, "transfer")), "--", "--",
                                discrepancy(reference, model, "transfer")]) + r" \\")
        for weight, runs in weighted.items():
            penalised, control = per_participant(runs, model, "mmd"), per_participant(runs, model, "shuffle_mmd")
            mean, low, high, _ = paired_effect(penalised, control)
            rows.append(" & ".join(["", weight, accuracy_cell(penalised), f"{control.mean():.3f}",
                                    f"{signed(mean)} [{signed(low)}, {signed(high)}]",
                                    discrepancy(runs, model, "mmd")]) + r" \\")
    return rows


def most_permutations(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of the run with the most permutations for each model and cell."""
    return frame[frame.permutations == frame.groupby(["model", "cell"]).permutations.transform("max")]


def permutation_rows(thresholds: pd.DataFrame, summary: pd.DataFrame) -> list[str]:
    """Participants with permutation p <= 0.05 and above their binomial threshold, with the group permutation p
    and its Holm correction over the listed cells."""
    summary = summary.assign(holm=holm(summary.group_p)).set_index(["model", "cell"])
    rows = []
    for model in MODELS:
        for cell in PERMUTATION_CELLS:
            part = thresholds[(thresholds.model == model) & (thresholds.cell == cell)]
            if part.empty:
                continue
            spans = [f"{part[column].min():.3f}--{part[column].max():.3f}"
                     for column in ("threshold95", "binomial_threshold")]
            group = summary.loc[(model, cell)]
            rows.append(" & ".join([
                model, ARM_LABELS[cell], f"{part.observed.mean():.3f}", spans[0], str(int((part.p_value <= 0.05).sum())),
                spans[1], str(int((part.observed > part.binomial_threshold).sum())),
                f"{group.group_p:.3f}", f"{group.holm:.3f}",
            ]) + r" \\")
    return rows


def permutation_run_dirs(revision: Path) -> tuple[list[Path], list[Path]]:
    """Permutation runs under the pooled-session split and those with a held-out session."""
    pooled, heldout = [], []
    for path in sorted(revision.glob("permutation_null_*")):
        config = json.loads((path / "run_config.json").read_text())
        (heldout if config.get("held_out_sessions") else pooled).append(path)
    return pooled, heldout


def heldout_permutation_lines(thresholds: pd.DataFrame, summary: pd.DataFrame, pooled: pd.DataFrame) -> list[str]:
    """One line per held-out-session permutation cell: accuracy, participants, p-values and thresholds,
    beside the thresholds and participants of the same cell under the pooled-session split."""
    def span(frame: pd.DataFrame) -> str:
        return f"{frame.threshold95.min():.3f}--{frame.threshold95.max():.3f}"

    def counted(frame: pd.DataFrame) -> str:
        return ", ".join(frame.subject[frame.p_value <= 0.05])

    lines = []
    for group in summary.itertuples():
        part, reference = (frame[(frame.model == group.model) & (frame.cell == group.cell)]
                           for frame in (thresholds, pooled))
        smallest = part.p_value.nsmallest(2)
        lines.append(
            f"{group.model} {ARM_LABELS[group.cell]}, held-out session: accuracy {part.observed.mean():.3f}, "
            f"{int((part.p_value <= 0.05).sum())} of {len(part)} participants with permutation p <= 0.05 "
            f"({counted(part)}), two smallest p {smallest.iloc[0]:.3f} and {smallest.iloc[1]:.3f}, "
            f"group p {group.group_p:.3f}, {group.permutations} permutations, "
            f"thresholds {span(part)} (pooled-session {span(reference)}), "
            f"pooled-session participants with p <= 0.05: {counted(reference)}"
        )
    return lines


def shuffled_reference(runs: pd.DataFrame) -> list[str]:
    """Network participants above the 95th percentile of the pooled shuffled-label participant means."""
    lines = []
    for label, shuffled_arms, arms in SHUFFLED_REFERENCES:
        pooled = pd.concat([per_participant(runs, model, arm, 1.0) for model in NETWORKS for arm in shuffled_arms])
        threshold = np.percentile(pooled, 95)
        lines.append(f"{label}: {len(pooled)} shuffled participant means, 95th percentile {threshold:.3f}, "
                     f"maximum {pooled.max():.3f}")
        for model in NETWORKS:
            for arm in arms:
                values = per_participant(runs, model, arm, 1.0)
                lines.append(f"  {model} {ARM_LABELS[arm]}: {int((values > threshold).sum())} of {len(values)} above")
    return lines


def appendix_table(summary: pd.DataFrame) -> str:
    order = summary.assign(
        _w=summary.window.map(WINDOWS.index),
        _m=summary.model.map(MODELS.index),
        _a=summary.arm.map(list(ARM_LABELS).index),
    ).sort_values(["_w", "_m", "_a", "train_fraction"])
    lines = [APPENDIX_HEAD]
    for r in order.itertuples():
        fraction = f"{r.train_fraction:.2f}" if r.arm == "target_only" else ""
        lines.append(
            f"{r.window} & {r.model} & {ARM_LABELS[r.arm]} & {fraction} & "
            f"{r.mean_accuracy:.3f} [{r.ci95_low:.2f}, {r.ci95_high:.2f}] & {r.p_above_chance:.3f} & {r.p_holm:.2f} & "
            f"{r.subjects_above_chance} & {r.binomial_threshold:.3f} & {r.subjects_above_binomial} \\\\"
        )
    lines.append(r"\end{longtable}")
    return "\n".join(lines) + "\n"


def mmd_tests(reference: pd.DataFrame, weighted: dict[str, pd.DataFrame]) -> list[str]:
    """Per network and penalty weight: paired difference of the MMD arm from its shuffled control (one-sided
    Wilcoxon, Holm over all cells) and from plain transfer, and the number of participants whose MMD^2 of the
    selected model is lower than under plain transfer on the training and on the held-out sets."""
    cells = []
    for model in [model for model in MODELS if model in set(reference.model)]:
        plain = reference[(reference.model == model) & (reference.arm == "transfer")].groupby("subject").mean(numeric_only=True)
        for weight, runs in weighted.items():
            penalised = runs[(runs.model == model) & (runs.arm == "mmd")].groupby("subject").mean(numeric_only=True)
            control = per_participant(runs, model, "shuffle_mmd")
            diff = penalised.accuracy - control
            p_value = stats.wilcoxon(diff, alternative="greater").pvalue if (diff != 0).any() else 1.0
            versus = {name: paired_effect(penalised.accuracy, other) for name, other in (("shuffled", control), ("transfer", plain.accuracy))}
            lower = {pair: int((penalised[f"mmd2_{pair}_end"] < plain[f"mmd2_{pair}_end"]).sum()) for pair in ("train", "heldout")}
            text = " | ".join(f"vs {name} {signed(mean)} [{signed(low)}, {signed(high)}]" for name, (mean, low, high, _) in versus.items())
            cells.append((f"{model} | {weight} | {text} | train lower {lower['train']}/{len(plain)} | "
                          f"heldout lower {lower['heldout']}/{len(plain)}", p_value))
    return [f"{name} | p {p_value:.3f} | holm {corrected:.3f}"
            for (name, p_value), corrected in zip(cells, holm([p for _, p in cells]))]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out-dir", default="tables")
    args = parser.parse_args(argv)
    runs, out = Path(args.runs), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "supp_within.tex").write_text(appendix_table(pd.read_csv(runs / "honest_transfer" / "summary.csv")))
    rows = effect_rows(load_runs(runs / "honest_transfer"), load_runs(runs / "finetune"))
    (out / "effect_rows.tex").write_text("\n".join(rows) + "\n")
    revision = runs / "revision_r1"

    def write(name: str, rows: list[str]) -> None:
        (out / name).write_text("\n".join(rows) + "\n")

    write("channel_rows.tex", channel_rows(load_runs(revision / "overt_channels_random")))
    accuracy, effects = schedule_rows(load_runs(revision / "finetune_schedule"))
    write("schedule_rows.tex", accuracy)
    write("schedule_effect_rows.tex", effects)
    (out / "schedule_tests.txt").write_text("\n".join(schedule_tests(load_runs(revision / "finetune_schedule"))) + "\n")
    reciprocal = pd.concat([load_runs(revision / "reciprocal_heldout"), load_runs(revision / "reciprocal_heldout_cov")])
    write("reciprocal_rows.tex", reciprocal_rows(reciprocal, load_runs(runs / "honest_transfer")))
    combined = pd.concat([load_runs(revision / "mmd_reference"), load_runs(revision / "shuffle_combined_cov")])
    weighted = {path.name.removeprefix("mmd_l"): load_runs(path)
                for path in sorted(revision.glob("mmd_l*"), key=lambda path: float(path.name.removeprefix("mmd_l")))}
    write("control_rows.tex", control_rows(combined, weighted["0.1"]))
    write("mmd_rows.tex", mmd_rows(load_runs(revision / "mmd_reference"), weighted))
    (out / "mmd_tests.txt").write_text("\n".join(mmd_tests(load_runs(revision / "mmd_reference"), weighted)) + "\n")
    pooled, heldout = permutation_run_dirs(revision)

    def read(paths: list[Path], name: str) -> pd.DataFrame:
        return pd.concat([pd.read_csv(path / f"{name}.csv") for path in paths])

    thresholds = most_permutations(read(pooled, "thresholds"))
    write("permutation_rows.tex", permutation_rows(thresholds, most_permutations(read(pooled, "summary"))))
    write("permutation_heldout.txt",
          heldout_permutation_lines(read(heldout, "thresholds"), read(heldout, "summary"), thresholds))
    write("shuffled_reference.txt", shuffled_reference(load_runs(runs / "honest_transfer")))


if __name__ == "__main__":
    main()
