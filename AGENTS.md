# AGENTS.md — Enveda CASMI 2026

Kaggle code competition: rank up to 25 SMILES per unknown molecule from LC-MS/MS
spectra. Score is MRR@25 (Kaggle calls it MAP@25) on connectivity only: RDKit
2026.03.3 tautomer canonicalization → InChIKey14. Entry 7 Dec 2026, final
14 Dec 2026, 5 submissions/day, internet-off T4 kernels only.

**Read before planning any work:** `docs/STRATEGY.md` (model ladder S0→S2),
`docs/PIPELINE.md` (frozen S0 spec), `docs/EXECUTION-PLAN.md` (phase gates),
`notes/DATA.md`, `notes/METRIC.md`, and the cross-competition playbook
`/media/ganga/Kaggle/kaggle_skill.md` (skim its §10 anti-patterns first).

## Layout

- `src/casmi/` — shared library (paths, constants, peak cosine, metric math,
  submission cell). This exact directory is copied into the offline pack and
  mounted by the scored notebook — keep it import-clean (numpy/pandas/pyarrow only).
- `scripts/` — metric-key builder, index build, holdout eval, predict, pack, push.
- `notebooks/kaggle_kernel/` — the submit notebook + `kernel-metadata.json`.
- `docs/` strategy + frozen specs; `notes/` measured facts + `cv_lb.csv` submission log.
- `weights/` (gitignored) — indexes/artifacts the notebook mounts; `weights/s0/` is S0.
- `kaggle_pack/`→`submit_pack/` — offline pack staged then uploaded as Kaggle dataset
  `ravi11dec1990/casmi26-offline-pack`.
- `data/extracted/` — official tables (gitignored, 2.9 GB zip stays local on this SSD;
  `CASMI_DATA_DIR` overrides).

## Commands

```bash
source .venv/bin/activate              # venv lives in repo root; python 3.12
python scripts/smoke_local.py          # library self-checks incl. retrieval, no data
python scripts/build_metric_keys.py    # 277,566 structures -> 274,195 metric keys
python scripts/build_s0_index.py       # weights/s0/ index (~1 min after keys)
python scripts/eval_holdout.py         # strict + cross holdout MRR + leak check
python scripts/predict_test.py         # submission.csv from test.parquet (~2 min)
python scripts/validate_submission.py [csv]   # schema + test molecule ids
python scripts/profile_tables.py       # refresh notebooks/outputs/profile_summary.json
bash scripts/build_kaggle_pack.sh      # [--skip-wheels] stage offline pack (~1.6 GB)
bash scripts/push_kaggle.sh            # dataset version + kernels push (no slot cost)
python scripts/pull_leaderboard.py     # LB distribution snapshot -> notes/lb/
```

No pytest/linter config; conventions are PEP8-ish, `from __future__ import annotations`,
typed signatures, docstrings on shared functions.

## Hard rules (measured, do not re-derive)

1. **The shipped `inchikey14` column is NOT the metric key.** It skips the tautomer
   step. Metric key = RDKit (pinned) `TautomerEnumerator().Canonicalize()` → InChIKey14.
   On PyPI the pin is `rdkit==2026.3.3` (leading zero stripped); the Kaggle offline
   wheel dataset is `casmi26-offline-rdkit-2026033`. A different RDKit silently moves
   the score.
2. **Holdout = the 250 `enveda-np-examples` structures, removed from EVERY library.**
   All 250 also occur in ~55,599 spectra elsewhere (RIKEN/GNPS/MoNA/...). Gate: exact
   peak-match of a held-out spectrum against the index must return nothing.
3. **Dedup on the metric key**, never on raw SMILES text or shipped inchikey14.
4. **ppm shift:** timsTOF precursor error median +1.54 ppm (np-examples) / +0.98
   (enveda-180). Shift the 10 ppm window center down by that; do not symmetrically widen.
5. **No PubChem isomer padding** — measured to drop Class-2 MRR (0.521→0.350). Pool is
   COCONUT + train structures only (S1).
6. **The scored notebook never trains and never calls the network.** Indexes/weights
   are built locally and attached via the offline pack. First markdown cell = permanent
   submission description. Write `submission.csv` after the first complete pass.
7. **Don't send competition spectra/structures to hosted APIs** — Rules treat it as
   data transmission (same as RSNA).
8. Log every scored submit in `notes/cv_lb.csv` (family, local_mrr, public_lb, runtime_s).

## Ops gotchas

- Kaggle auth: `source /media/ganga/Kaggle/kaggle.key` (shell exports), `kaggle.json`
  symlinks to it. `push_kaggle.sh` refuses without `kaggle-submit-s0.ipynb` — intended.
- Long builds: `nohup … > logs/x.log 2>&1 &`, incremental checkpointing, progress
  prints with rate+ETA, no silent `except:`, verify PIDs via `ps` (never `pkill -f`).
- This disk is ~95% full (47 GB free). Peak-capped float32 indexes only; a COCONUT/
  fingerprint catalogue goes to the Seagate HDD via `CASMI_DATA_DIR`.
- Remote GPU (S2, host alias `casmi-gpu`): `scripts/sync_to_remote.sh` pushes code only,
  never data. Keep CUDA envs separate from this CPU venv.
- Machine: 62 GB RAM, 24 cores. train.parquet (2.9 GB, 2.54M spectra) fits in RAM.

## Current state (2026-10-20)

Phases 0–1 done; Phase 2 (S0) built, pending pack push + first scored submit:
- `weights/metric_keys.parquet` — 274,195 metric keys, 3,371 tautomer collapses, 0 failures.
- `weights/s0/` — blockA (timsTOF, 1,154,901 rows) + blockB (public libs, 1,337,293
  rows), top-200 float32 peaks, holdout-flagged rows (query-time filter, never reindexed).
- Holdout eval: leak check CLEAN; strict MRR 0.0000 (novel proxy — S1's target);
  cross-mode MRR **0.9133**, top1 0.860 (known molecule on wrong instrument).
- `notebooks/kaggle_kernel/kaggle-submit-s0.ipynb` written; local dry run 400 rows,
  0 placeholders, 97 s. Pack staged in `kaggle_pack/` (1.6 GB). Next: `push_kaggle.sh`,
  then web Submit; log the result in `notes/cv_lb.csv`.
- LB moved past the docs' 6-Oct bands: median 0.352, medal ~0.44+ (`notes/lb/`). Model
  ladder unchanged: S1 analog ranker (COCONUT+train pool, no PubChem) → S2 fingerprint
  ranker only after S1 has a public number. Title scores inflate; trust scored versions.
