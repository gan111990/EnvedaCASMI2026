# Enveda CASMI 2026 — what this repository keeps

This repository is the short record of team **Ravi Kumar** (`ravi11dec1990`) in [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra). The task is to rank up to 25 SMILES for each unknown molecule from its LC-MS/MS spectra. The score is MRR@25 on connectivity: RDKit 2026.03.3 tautomer canonicalization, then the first 14 characters of the InChIKey.

The competition closed on 14 December 2026. Final standings use the private leaderboard.

| Board | Rank | Score | Submission |
| --- | --- | --- | --- |
| Public | 405 of 7,276 | 0.535 | [59853325](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions) |
| Private | 711 of 7,276 | 0.374 | same file, scored 14 Dec 2026 |

That file is the best result this account has on both boards. The notebook that produced it is public at [casmi26-public0534-published-tail](https://www.kaggle.com/code/ravi11dec1990/casmi26-public0534-published-tail).

## Read these first

| Document | What it answers |
| --- | --- |
| [docs/APPROACH.md](docs/APPROACH.md) | How the saved notebook builds the ranked lists |
| [docs/SCORES.md](docs/SCORES.md) | Public and private scores for the runs that matter |
| [docs/TOP5-WRITEUPS.md](docs/TOP5-WRITEUPS.md) | What the top five published, and whether a notebook exists |
| [notes/METRIC.md](notes/METRIC.md) | When a SMILES counts as correct, and what makes a file valid |

## What is in this tree

```
notebooks/kaggle_kernel_public0534_published_tail/   # scored notebook, public 0.535 / private 0.374
notebooks/kaggle_kernel_public0532_rank3_rescue/     # the 0.534 control that notebook starts from
scripts/public0534_published_tail_runtime.py         # the reorder step, same logic as the notebook cell
scripts/validate_submission.py                       # schema check for a local submission.csv
src/casmi/                                           # local metric and path helpers
notes/private_scores.csv                             # Kaggle API scores, 17 Dec 2026
notes/cv_lb.csv                                      # public-score log kept during the competition
```

The scored notebook does not import `src/casmi`. That package is here so a local file can be checked against the same rank rule.

Older experiment notebooks, one-off scripts, and run logs were moved out of this project on 17 Dec 2026 to `/media/ganga/Kaggle/EnvedaCASMI2026-archive-20261217`. Competition tables, weights, and the `assets/` run store stay on this disk and are gitignored. They are not required to read the saved approach.

## The approach in one page

The notebook is a public multi-model stack, plus one last reorder.

1. The earlier cells reproduce the public **0.534** rank-3 catalogue rescue (submission **59757095**, private **0.368**). They retrieve candidates, score them with the published neural and simulator stack, and place a catalogue rescue at rank 3 while protecting the previous top 2.
2. The last science step loads eight published expert networks from `cosmorin/casmi26-neon-3neural-scorers`. It runs only for molecules whose best library cosine is below 0.80 and whose list has at least three SMILES.
3. Those eight scores are blended with four score maps the stack already computed (V10, V9, cross-phys, V11). Ranks **2–25** may change. Rank 1 stays put. The set of SMILES stays the same.
4. If the expert step is missing, times out, or throws, the 0.534 file is left byte for byte.

Opened checks on 262 development molecules moved the local MRR from 0.79405 to 0.80767. That panel had already been used while the public score was visible, so it was a development check, not a private-test forecast. The private score of this step is 0.374, against 0.368 for the 0.534 control.

Weights and guards are fixed in `scripts/public0534_published_tail_runtime.py`. There is no threshold search in that file.

## Run the notebook on Kaggle

Use the kernel folder `notebooks/kaggle_kernel_public0534_published_tail/`.

- Accelerator: NVIDIA Tesla T4
- Internet: off
- The scored run took 2,686 seconds (about 45 minutes)
- Output file: `submission.csv`
- A visible commit scores the 12 public molecules and still writes the full file used for the hidden rerun

The competition no longer accepts new scores. Saving the notebook does not create a submission. The scored version remains submission 59853325.

## Code-publication points

Kaggle profile points from code come from **notebook medals**, which are counted from upvotes on a **public** notebook:

| Medal | Upvotes |
| --- | --- |
| Bronze | 5 |
| Silver | 20 |
| Gold | 50 |

A private kernel and a leaderboard submission do not add those points. This notebook is saved public, with the method, the score, the run settings, and a license note in the first cell, so a reader can vote on a notebook that explains itself.

In the Kaggle editor, set the notebook license to **MIT** if the license dropdown is still empty. The reorder step in this repository is MIT. Cells and datasets taken from other authors keep their own licenses. Several attached weight files were published by other competitors, and this repository does not include training code for those weights.

Competition medals are separate. Private rank 711 does not receive one.

## Local check

```bash
python scripts/validate_submission.py path/to/submission.csv
```

That checks columns, nulls, duplicate ids, and the 25-guess cap. It needs the extracted `test.parquet` under `data/extracted/`, or `CASMI_DATA_DIR` pointing at that folder.
