"""Permutation null of the covariance pipelines on ds003626, matched to the seed-mean procedure.

One `null_<subject>_<model>.npz` per participant and model under --out-dir, resumable per cell;
`thresholds.csv` is rewritten from every file after each one. Run subjects in separate processes
to parallelise; `--summarize` counts participants above each threshold and adds the group null.

    python experiments/inner_speech/exp11_permutation_null.py --subjects sub-01 sub-02 --n-jobs 4
    python experiments/inner_speech/exp11_permutation_null.py --summarize
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.inner_speech.classical import CLASSICAL
from experiments.inner_speech.exp05_honest_transfer import WINDOWS, load_conditions
from experiments.inner_speech.permutation_null import CELLS, permutation_null, permutation_p, threshold_row
from src.data.inner_speech_loader import InnerSpeechDataset
from src.utils.run_config import ensure_same_run_config


def null_path(out_dir: Path, subject: str, model: str) -> Path:
    return out_dir / f"null_{subject}_{model}.npz"


def load_null(path: Path) -> dict[str, dict]:
    """`{cell: dict(observed, null, n_test)}` of the cells finished in `path`."""
    if not path.exists():
        return {}
    with np.load(path) as stored:
        return {
            cell: dict(observed=float(stored[f"observed_{cell}"]), null=stored[f"null_{cell}"],
                       n_test=int(stored[f"n_test_{cell}"]))
            for cell in CELLS if f"null_{cell}" in stored
        }


def save_null(path: Path, finished: dict[str, dict]) -> None:
    np.savez(path, **{f"{key}_{cell}": value for cell, entry in finished.items() for key, value in entry.items()})


def collect(out_dir: Path) -> dict[tuple[str, str], dict]:
    return {
        tuple(path.stem.split("_")[1:]): load_null(path) for path in sorted(out_dir.glob("null_sub-*_*.npz"))
    }


def write_thresholds(out_dir: Path) -> pd.DataFrame:
    thresholds = pd.DataFrame([
        dict(subject=subject, model=model, cell=cell, **threshold_row(**entry))
        for (subject, model), finished in collect(out_dir).items() for cell, entry in finished.items()
    ])
    thresholds.to_csv(out_dir / "thresholds.csv", index=False)
    return thresholds


def summarize(out_dir: Path) -> pd.DataFrame:
    """Per model and cell: participants above the permutation and the binomial threshold, and the
    p of the across-participant mean in the null built from the same permutation index."""
    thresholds = write_thresholds(out_dir)
    nulls = collect(out_dir)
    rows = []
    for (model, cell), group in thresholds.groupby(["model", "cell"], sort=False):
        group_null = np.mean([nulls[subject, model][cell]["null"] for subject in group["subject"]], axis=0)
        rows.append(dict(
            model=model, cell=cell, n_subjects=len(group), mean_accuracy=group["observed"].mean(),
            subjects_above_permutation=int((group["observed"] > group["threshold95"]).sum()),
            subjects_above_binomial=int((group["observed"] > group["binomial_threshold"]).sum()),
            group_threshold95=float(np.percentile(group_null, 95)),
            group_p=permutation_p(group["observed"].mean(), group_null),
            permutations=len(group_null),
        ))
    return pd.DataFrame(rows)


def run_subject(args, subject: str) -> None:
    out_dir = Path(args.out_dir)
    stored = {model: load_null(null_path(out_dir, subject, model)) for model in args.models}
    pending = {
        model: cells for model in args.models
        if (cells := tuple(cell for cell in args.cells if cell not in stored[model]))
    }
    if not pending:
        return
    data = load_conditions(args.data_root, subject, args.window)
    held_out = {} if not args.held_out_sessions else dict(
        held_out_sessions=tuple(args.held_out_sessions),
        sessions=(data["sessions"]["pronounced"], data["sessions"]["inner_speech"]),
    )
    for model, cells in pending.items():
        result = permutation_null(
            model, *data["pronounced"], *data["inner_speech"],
            seeds=tuple(args.seeds), permutations=args.permutations, cells=cells, n_jobs=args.n_jobs,
            **held_out,
        )
        finished = dict(stored[model], **{cell: {key: result[key][cell] for key in result} for cell in cells})
        save_null(null_path(out_dir, subject, model), finished)
        write_thresholds(out_dir)
        print(f"{subject} {args.window} {model}: " + "  ".join(
            f"{cell}={result['observed'][cell]:.3f} (p95={np.percentile(result['null'][cell], 95):.3f})"
            for cell in cells
        ), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/ds003626")
    parser.add_argument("--out-dir", default="runs/revision_r1/permutation_null")
    parser.add_argument("--subjects", nargs="+", default=InnerSpeechDataset.SUBJECTS)
    parser.add_argument("--window", default="action", choices=list(WINDOWS))
    parser.add_argument("--models", nargs="+", default=list(CLASSICAL), choices=list(CLASSICAL))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--cells", nargs="+", default=list(CELLS), choices=list(CELLS))
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--held-out-sessions", nargs="+", choices=list(InnerSpeechDataset.SESSIONS))
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.summarize:
        summary = summarize(out_dir)
        summary.to_csv(out_dir / "summary.csv", index=False)
        print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
        return

    ensure_same_run_config(
        out_dir, dict(
            window={args.window: WINDOWS[args.window]}, seeds=args.seeds, permutations=args.permutations,
            **({"held_out_sessions": args.held_out_sessions} if args.held_out_sessions else {}),
        ),
    )
    for subject in args.subjects:
        run_subject(args, subject)


if __name__ == "__main__":
    main()
