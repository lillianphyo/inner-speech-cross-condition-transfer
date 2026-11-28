# Cross-condition transfer learning for EEG-based inner speech classification

Code, per-participant results and figure scripts for the manuscript *Cross-Condition Transfer Learning for EEG-Based Inner Speech Classification: A Controlled Evaluation of Neural Networks and Temporal Segmentation* (K. P. P. San, T. Shimamura; under revision at *Sensors*).

Archived on Zenodo, all versions: [doi:10.5281/zenodo.23680583](https://doi.org/10.5281/zenodo.23680583). Release v1.1.0 holds the code and results of the revised manuscript; v1.0.1 ([doi:10.5281/zenodo.23717046](https://doi.org/10.5281/zenodo.23717046)) is the first submission.

The study asks whether a decoder trained on overt (pronounced) speech transfers to inner speech on OpenNeuro ds003626, under an evaluation in which no test trial enters training or model selection. It compares bidirectional transfer, target-domain calibration and fine-tuning, MMD alignment, two convolutional networks against CSP+LDA and a Riemannian pipeline, and four trial windows, each with shuffled-label controls.
Every number in the paper comes from a per-participant CSV under `runs/`, made by one of the commands below. The `--summarize` form of each script rebuilds the summary table from those CSVs.

## 1. Data

| Dataset | Version | Source | Used |
|---|---|---|---|
| Thinking out loud (Nieto et al. 2022) | ds003626 **v2.1.2** | <https://doi.org/10.18112/openneuro.ds003626.v2.1.2> | `derivatives/sub-XX/ses-0Y/*_eeg-epo.fif`, `*_exg-epo.fif`, `*_events.dat` |
| EEG speech articulation (Moreira et al. 2025) | ds006104 **v1.0.1** | OpenNeuro ds006104 | overt arms only (second dataset) |

Download ds003626 with the OpenNeuro CLI or `datalad` and pass its root as `--data-root`. No preprocessing is applied on top of the authors' derivatives, apart from the optional band-passes of the band-limited arms.

**Label mapping** (`src/data/inner_speech_loader.py`). Class and condition come from columns 1 and 2 of `*_events.dat`, never from the `.fif` event names, which carry only the word.

| Class code | Word | | Condition code | Condition |
|---|---|---|---|---|
| 0 | arriba (up) | | 0 | pronounced |
| 1 | abajo (down) | | 1 | inner speech |
| 2 | derecha (right) | | 2 | visualised (unused) |
| 3 | izquierda (left) | | | |

The loader raises if an events file is missing or disagrees with the `.fif` word labels (`tests/test_inner_speech_loader.py`).

## 2. Environment

Python 3.11.15, PyTorch 2.11.0 + CUDA 12.8, MNE-Python 1.12.1, scikit-learn 1.9.0, pyRiemann 0.12, NumPy 2.4.6, SciPy 1.17.1. Figures: GNU Octave 9 or MATLAB R2025b.

```
pip install -r requirements.txt
python -m pytest tests -q          # includes the leakage and split checks
```

## 3. Splits, seeds and models

- **Within participant** (`experiments/inner_speech/honest_transfer.py`): for seed *s*, `rng = numpy.random.default_rng(s)`; inner speech is split 60/20/20 (train/val/test) and pronounced speech 80/20 (train/val) by `src/data/splits.py:split_indices`, stratified by class. The overt-only arm splits pronounced speech 60/20/20 with `default_rng([s, 1])`. Calibration subsets of 25/50 % are drawn from the inner training split with the same generator. `torch.manual_seed(s)` sets network initialisation.
- Every arm calls `src/data/leakage.py:assert_disjoint` on its training and test indices before fitting.
- **Seeds:** networks 0–4 in the main table, 0–2 elsewhere; covariance pipelines 0–2 everywhere.
- **Models and training:** `experiments/inner_speech/exp02_cross_dataset.py:get_model` (EEGNet, ShallowConvNet) and `experiments/inner_speech/classical.py` (CSP+LDA, Riemannian). Training config `DEFAULT_CONFIG` in `honest_transfer.py`: Adam, lr 1e-3, weight decay 1e-4, batch 32, ≤100 epochs, early stopping patience 15 on the validation split. Each output directory stores its settings in `run_config.json` and refuses to resume with different ones.

## 4. Commands per table and figure

Run from the repository root with `--data-root <ds003626 root>`; every script is under `experiments/inner_speech/`. Add `--device cuda` for the networks. Rebuild a summary with the same script, `--out-dir`, and `--summarize`.

Table and figure numbers follow the revised manuscript of 2026-11-26.

| Paper item | Output directory | Command |
|---|---|---|
| Table 3, Table A1, Figures 3–6 (networks) | `runs/honest_transfer` | `exp05_honest_transfer.py --models EEGNet ShallowConvNet --seeds 0 1 2 3 4` (default arms) |
| Table 3, Table A1 (covariance) | `runs/honest_transfer` | `exp05_honest_transfer.py --models CSP+LDA Riemannian --seeds 0 1 2` |
| Table 4 (no ICA) | `runs/noica` | `raw_epochs.py --raw-root <ds003626 root> --out-root <new tree>`, then `exp05_honest_transfer.py --data-root <new tree> --out-dir runs/noica --windows action --train-fractions 1.0 --arms source_only shuffle_source target_only shuffle_target transfer shuffle_transfer reciprocal --models EEGNet ShallowConvNet CSP+LDA Riemannian --seeds 0 1 2` |
| Table 5 (held-out session), Figure 4 | `runs/session_split` | `exp08_session_split.py --windows action --arms source_only shuffle_source target_only transfer shuffle_transfer reciprocal --models EEGNet ShallowConvNet CSP+LDA Riemannian` |
| Table 6 (reciprocal on identical trials) | `runs/revision_r1/reciprocal_heldout`, `reciprocal_heldout_cov` | `exp05_honest_transfer.py --windows action --train-fractions 1.0 --arms target_only reciprocal reciprocal_heldout --seeds 0 1 2`, once with `--models EEGNet ShallowConvNet` and once with `--models CSP+LDA Riemannian` |
| Table 3 (shuffled combined and shuffled MMD rows) | `runs/revision_r1/mmd_reference`, `shuffle_combined_cov`, `mmd_l0.1` | networks: `exp05_honest_transfer.py --windows action --train-fractions 1.0 --arms transfer combined shuffle_combined --log-discrepancy --models EEGNet ShallowConvNet --seeds 0 1 2`; covariance: `--arms combined shuffle_combined --models CSP+LDA Riemannian` |
| Table 7 (paired effects) | `runs/honest_transfer`, `runs/finetune` | `paper_tables.py` (Section 5) |
| Table 8 (MMD weights), Figure A1 | `runs/revision_r1/mmd_l<weight>` | `exp05_honest_transfer.py --windows action --train-fractions 1.0 --arms mmd shuffle_mmd --log-discrepancy --mmd-weight <weight> --models EEGNet ShallowConvNet --seeds 0 1 2 --out-dir runs/revision_r1/mmd_l<weight>` for weights 0.01, 0.1, 1.0, 10.0, 100.0 |
| Table 9 (fine-tuning) | `runs/finetune` | `exp05_honest_transfer.py --out-dir runs/finetune --windows action --arms target_only finetune shuffle_finetune --models EEGNet ShallowConvNet --seeds 0 1 2` |
| Table 10 (fine-tuning schedules) | `runs/revision_r1/finetune_schedule` | `exp05_honest_transfer.py --windows action --arms target_only finetune shuffle_finetune finetune_lowlr shuffle_finetune_lowlr finetune_frozen shuffle_finetune_frozen --models EEGNet ShallowConvNet --seeds 0 1 2 --out-dir runs/revision_r1/finetune_schedule` |
| Table 11 (LOSO), Figures 4–5 | `runs/loso` | `exp07_loso.py --models EEGNet ShallowConvNet CSP+LDA Riemannian` |
| Table 12 (matched-size channel sets) | `runs/revision_r1/overt_channels_random` | `exp06_overt_channels.py --models EEGNet --seeds 0 1 2 --n-random 20 --channel-seed 1 --conditions random_ left_ right_ --arms source_only --out-dir runs/revision_r1/overt_channels_random` |
| Table 13 (30–100 Hz), Figure 6b | `runs/honest_transfer_30_100` | `exp05_honest_transfer.py --out-dir runs/honest_transfer_30_100 --band 30 100 --windows action --arms source_only shuffle_source target_only transfer shuffle_transfer reciprocal --models EEGNet ShallowConvNet CSP+LDA Riemannian --seeds 0 1 2` |
| Table 14 (8–30 Hz), Figure 6b | `runs/honest_transfer_8_30` | same with `--band 8 30 --out-dir runs/honest_transfer_8_30` |
| Table 15 (external electrodes) | `runs/exg_arms` | `exp10_exg_arms.py --windows action --signals exg lips scalp_regressed --seeds 0 1 2` |
| Table A2 (concentration window) | `runs/concentration` | `exp05_honest_transfer.py --out-dir runs/concentration --windows concentration` (networks seeds 0–4, covariance 0–2) |
| Table A3 (second dataset) | `runs/second_dataset` | `exp09_second_dataset.py --data-root <ds006104 root>` |
| Table A4 (permutation thresholds), Riemannian | `runs/revision_r1/permutation_null_riemannian` | `exp11_permutation_null.py --models Riemannian --seeds 0 1 2 --window action --permutations 1000 --out-dir runs/revision_r1/permutation_null_riemannian` |
| Table A4, CSP+LDA | `runs/revision_r1/permutation_null_csp` | same with `--models CSP+LDA --permutations 200 --out-dir runs/revision_r1/permutation_null_csp` |
| Table A4, CSP+LDA transfer cell with 1000 permutations | `runs/revision_r1/permutation_null_csp_transfer_1000` | `exp11_permutation_null.py --models CSP+LDA --cells transfer --seeds 0 1 2 --window action --permutations 1000 --out-dir runs/revision_r1/permutation_null_csp_transfer_1000` |
| Section 3.2, CSP+LDA transfer with a held-out session | `runs/revision_r1/permutation_null_csp_transfer_heldout_session` | `exp11_permutation_null.py --models CSP+LDA --cells transfer --seeds 0 1 2 --window action --permutations 500 --held-out-sessions ses-01 ses-02 ses-03 --out-dir runs/revision_r1/permutation_null_csp_transfer_heldout_session` |
| Table A5 (channel subsets), Figure 6a | `runs/overt_channels` | `exp06_overt_channels.py` |
| Filter spread between neighbouring epochs (Section 2.3) | printed | `filter_spread.py --raw-root <ds003626 root> --subject sub-01 --session ses-01`, and `--subject sub-05 --session ses-02` |
| Figures | `figures/sensors/` | `octave --eval "run('make_figN.m')"`; scripts read the CSVs above. Paper Figure 3 = `make_fig5.m`, Figure 4 = `make_fig2.m`, Figure 5 = `make_fig3.m`, Figure 6 = `make_fig4.m`, Figure A1 = `make_fig6.m`. Figures 1 and 2 are drawn in the manuscript source |

The permutation runs take long on a CPU (CSP+LDA: several hours per participant); `--n-jobs` runs permutations in parallel and `--subjects` splits the work. The first 200 permutations of the 1000-permutation CSP+LDA run are those of the 200-permutation run, because both use the same random sequence.

The published runs split participants across two GPU and two CPU workers; the split does not change any result, since every row is a deterministic function of participant, model, arm and seed for the covariance pipelines and of the seed for the networks up to GPU non-determinism (about 2.5 percentage points between repeated network runs).

## 5. Effect sizes and detectable effects

The paired effect table and the minimum detectable effects (manuscript Equation for the minimum detectable effect) are computed from `runs/honest_transfer` and `runs/finetune` per participant, mean over seeds, with a 95 % t-interval and MDE = (t₀.₉₅,₉ + t₀.₈₀,₉)·s_d/√10. The MDE is a t-test approximation, an approximate reference only: the paper's exact Wilcoxon tests and Holm correction need somewhat larger effects.

```
python experiments/inner_speech/paper_tables.py --runs runs --out-dir tables
```

writes every generated table row and test line of the paper to `tables/`: `supp_within.tex` (Table A1, all 126 subject-dependent cells), `effect_rows.tex` (Table 7), `reciprocal_rows.tex` (Table 6), `control_rows.tex` (control rows of Table 3), `mmd_rows.tex` and `mmd_tests.txt` (Table 8), `schedule_rows.tex`, `schedule_effect_rows.tex` and `schedule_tests.txt` (Table 10), `channel_rows.tex` (Table 12), `permutation_rows.tex` (Table A4), `permutation_heldout.txt` (held-out-session permutation test, Section 3.2) and `shuffled_reference.txt` (pooled shuffled-label reference of the networks). `tests/test_paper_tables.py` checks that the committed files regenerate byte for byte from `runs/`.

## 6. Repository layout

| Path | Content |
|---|---|
| `src/data/` | ds003626 loader (condition from the events table), splits, train-only z-score and label shuffling, leakage assertion; ds006104 loading used by the second-dataset arms |
| `src/models/` | EEGNet and ShallowConvNet |
| `experiments/inner_speech/` | harness (`honest_transfer.py`), classical pipelines, MMD, label-permutation null (`permutation_null.py`), EXG regression, raw rebuild, one script per study arm |
| `experiments/journal_extension/config_journal.yaml` | ds006104 preprocessing settings of the second-dataset arms |
| `runs/` | per-participant result CSVs and `run_config.json` of every arm in the paper |
| `figures/sensors/` | Octave/MATLAB scripts and PNGs of the figures |
| `tables/` | LaTeX tables generated by `paper_tables.py` |
| `tests/` | unit tests |

## 7. Known gaps

- The 0.5–100 Hz zero-phase band-pass (6759 taps at 1024 Hz, ±3.3 s) is longer than the 1.7–2.1 s gap between epochs, in the derivatives and in the rebuild, so neighbouring epochs are not strictly independent. `filter_spread.py` measures it: a trial's in-band activity is 0.1–0.2 % (at most 0.6 %) of the norm of each neighbouring epoch, and adjacent trials share a class at the chance rate (0.234 over 5550 pairs). The held-out-session arms are free of it.
- The independent component analysis of the derivatives was fitted by the dataset authors once per session on all its trials (verified from the rank of the released epochs). `experiments/inner_speech/raw_epochs.py` rebuilds the epochs from the raw BDF files without it, into a separate tree; the derivatives stay the default and are never modified. Select the variant only through `--data-root`.
