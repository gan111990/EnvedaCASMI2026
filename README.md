# Enveda CASMI 2026 — Molecule ID From Mass Spectra

Kaggle code competition: rank up to 25 SMILES for each unknown molecule given its LC-MS/MS spectra. Score is MRR@25 (MAP@25 with one relevant structure). Connectivity only: RDKit 2026.03.3 tautomer canonicalization, then the first block of the InChIKey.

Layout matches `RSNA-KneeAbnormalityDetection`: research in `docs/` and `notes/`, train offline, pack an internet-off notebook.

**Code and the official tables live here.** The zip is 2.9 GB, so it stays on this SSD. `CASMI_DATA_DIR` overrides the extracted path. A later COCONUT / fingerprint catalogue can move to the Seagate HDD.

```
AGENTS.md              # instructions for coding agents (read this first)
src/casmi/             # paths, metric, submission cell, peak cosine, S0 retrieval
scripts/               # metric keys, index build, holdout eval, predict, pack, push, LB pull
notebooks/kaggle_kernel/   # kaggle-submit-s0.ipynb + kernel metadata
notes/                 # measured data, metric, literature, cv_lb.csv, lb/ snapshots
docs/STRATEGY.md
vendor/                # optional infer-time third-party source
data/extracted/        # train.parquet, test.parquet, sample_submission.csv
weights/               # gitignored; metric_keys.parquet + s0/ index live here
kaggle_pack/ submit_pack/
```

| Doc | Contents |
| --- | --- |
| [docs/STRATEGY.md](docs/STRATEGY.md) | Task, measured corpus, model ladder, LB distribution |
| [docs/PIPELINE.md](docs/PIPELINE.md) | Frozen S0 retrieval spec + eval semantics |
| [docs/EXECUTION-PLAN.md](docs/EXECUTION-PLAN.md) | Dates through 14 Dec 2026, milestone plan |
| [docs/SUBMISSION.md](docs/SUBMISSION.md) | Submission contract: write-up, push, what spends a slot |
| [notes/DATA.md](notes/DATA.md) | Counts from the local parquet |
| [notes/METRIC.md](notes/METRIC.md) | What a correct guess is |

```bash
python scripts/smoke_local.py            # library self-checks, no data needed
python scripts/build_metric_keys.py      # RDKit-pinned metric keys (~2 min)
python scripts/build_s0_index.py         # weights/s0/ index (~1 min)
python scripts/eval_holdout.py           # strict + cross holdout MRR, leak check
python scripts/predict_test.py           # submission.csv from test.parquet
python scripts/validate_submission.py    # schema + molecule-id check
python scripts/pull_leaderboard.py       # LB distribution snapshot -> notes/lb/
.venv-gpu/bin/python scripts/b2_train_local.py     # B2 fine-tune (local RTX 4070 Ti)
.venv-gpu/bin/python scripts/b2_engine_rank.py     # local smoke: v3 engine + ranker_0
python scripts/build_b2_engine_kernel.py  # regenerate the engine submit kernel
```

`assets/` (gitignored) holds all experiment data: pools, checkpoints, spec cache,
training runs. Everything CASMI-related lives in this repo.

Competition: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra  
Entry **7 Dec 2026**. Final **14 Dec 2026**. Kernels only. Five submissions a day. Team size 5.

The RSNA `docker-compose.yml` runs local LLMs to read radiology reports. This dataset has no reports, so that compose file is not copied.
