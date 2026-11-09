# Submission and scoring

Date: 3 Nov 2026. This is the contract for every scored kernel. The S0 notebook
specifics in [PIPELINE.md](PIPELINE.md) §5 still apply to that kernel. This file
is the one to follow when pushing or submitting anything.

Five submissions a day. A slot is spent only by `kaggle competitions submit`
(or the website Submit button). `kernels push` does not spend one.


## 0. One active Kaggle job — user rule, 9 Nov 2026

Before any new kernel push/free commit or scoring submission, confirm that
there is no existing queued/running kernel and no pending/running/scoring
competition submission. Run only one Kaggle solution at a time. Do not enqueue
a second job while another is active: the user observed longer dequeue times.
Read-only status/artifact checks and local preparation/CPU/GPU work may continue.
Do not interpret a COMPLETE commit as idle when its scoring rerun is PENDING.

Run `.venv/bin/python scripts/kaggle_job_gate.py` before every manual push or
scoring command. The gate checks all current own kernel commits and CASMI
submission statuses; API errors/unknown states block launches. If working in
another competition, check that competition's scoring jobs too. Repository
scoring entrypoints and push_kaggle.sh call this gate. Direct CLI commands must
not bypass it. This is scheduling, not another request for user approval.

Defer ready notebooks locally until the active job finishes; do not repeatedly
push versions into the queue. Cancel only a clearly identified queued job when
needed to restore this order; preserve the running/scoring experiment.

## 1. Description write-up

Two texts, two jobs. Both are written before the push, and both must match the
code in the version that is submitted.

**First markdown cell of the notebook.** This is the permanent write-up. Kaggle
keeps it on the kernel. It is what a later rerun is. Required, in this order:

1. Title line: family name and the one-sentence claim (`CASMI26 B2 — public v3 engine + LightGBM ranker`).
2. What is being measured. Name the previous scored kernel and the number this one is trying to move (`dot-product kernel 0.279`).
3. What actually runs. Models, pool, channels, ranker, and whether generation is on. Name the checkpoint files.
4. What does not run. No training, no internet, no cache keyed to the visible 400 molecule ids. Say that the scoring rerun may replace `test.parquet` and that every row is computed from the file this run receives.
5. How a crash still scores. One sentence: a complete `submission.csv` is written before the heavy work.

Do not put a score in this cell that has not been returned yet. Do not leave the cell as a title. If the method changes, rewrite the cell and push a new version. Do not submit a version whose first cell describes a different kernel.

**`-m` on `competitions submit`.** This is the line on the submissions list and the string `notes/cv_lb.csv` has to match later. One or two sentences: family, the difference from the last scored run, and the number under test. Example:

```text
B2 engine+ranker: public v3 Engine generate=True + ranker_0, compute-at-rerun. Hypothesis: 0.279 was fingerprint dot-product only.
```

## 2. Notebook contract

`kernel-metadata.json` next to the notebook:

- `enable_internet`: false. `enable_gpu`: true. `is_private`: true.
- `competition_sources`: `enveda-CASMI26-molecule-id-mass-spectra`.
- `dataset_sources`: every dataset the notebook mounts. A dataset uploaded for this version must be at least about an hour past "finished processing" before the submit. Public datasets already used in earlier scored runs have no such wait.

The notebook:

1. Resolves mounts under both layouts. User datasets are at `/kaggle/input/datasets/<owner>/<slug>` and also sometimes `/kaggle/input/<slug>`. Competition data is at `/kaggle/input/competitions/<slug>` or `/kaggle/input/<slug>`.
2. Reads `test.parquet` from whichever of those competition paths exists. Collects `molecule_id` from that file. Never hardcodes the visible 400 ids.
3. Writes `/kaggle/working/submission.csv` in the first code cell, one row per id just read, a single legal SMILES (`CCO` is fine). This is the file a crash is allowed to leave behind.
4. Does the real work. Every checkpoint rewrites **all** ids: finished answers plus the still-placeholder rows. A file that only contains the molecules finished so far is rejected if the run dies.
5. Joins at most 25 SMILES with semicolons, best first, deduped on the metric key (RDKit 2026.03.3 tautomer canonicalization → InChIKey14). A per-molecule exception keeps that id's placeholder and prints the id.
6. Asserts, in the last cell: same ids as the test file, unique ids, no nulls, 1–25 SMILES per row.

If the notebook does chemistry (generation, standardization, metric keys), install the pinned wheel offline before that code runs. Dataset `tngmai20042005/casmi26-offline-rdkit-2026033`. Pick the wheel whose tag matches `sys.version_info` (`cp313` on the GPU image as of 3 Nov). PyPI name is `rdkit==2026.3.3`.

```bash
python -m pip install --no-index /kaggle/input/datasets/tngmai20042005/casmi26-offline-rdkit-2026033/rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl
```

`scripts/push_kaggle.sh` is the S0 pack only. It refuses to run without `kaggle-submit-s0.ipynb`. Other kernels are pushed from their own directory (`notebooks/kaggle_kernel_b2_engine/` and the rest).

## 3. Push, then submit

Auth, from a shell that is not sitting behind the sandbox proxy:

```bash
set -a; source /media/ganga/Kaggle/kaggle.key; set +a
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
```

After the one-job preflight reports idle, push. This starts the commit run on the **visible** test. It does not score and does not spend a slot.

```bash
kaggle kernels push -p notebooks/<kernel_dir> --accelerator NvidiaTeslaT4
```

Wait until the version is `COMPLETE`. `RUNNING` cannot be submitted (API 400). `ERROR` must not be submitted either: an errored run can still have written the placeholder `submission.csv`, and submitting it spends a slot on `CCO`.

```bash
kaggle kernels status ravi11dec1990/<slug>
kaggle kernels output ravi11dec1990/<slug> -p /tmp/kout
```

Read the log before submitting. The commit run has to show a finished pass: zero or a counted number of per-molecule failures, a candidate-count line, and `submission.csv OK`. The engine kernel's commit run (3 Nov) was 400 molecules, 0 failures, mean 24.4 candidates, 0.45 mol/s, about 16 minutes.

Then spend the slot. `-f submission.csv` is the filename the kernel writes, not a local file. `-v` is the version number from the push.

```bash
kaggle competitions submit \
  -c enveda-CASMI26-molecule-id-mass-spectra \
  -k ravi11dec1990/<slug> -v <N> -f submission.csv \
  -m "<the -m line from section 1>"
```

The command prints a ref (`57945218` for the 0.317 engine run) and how many submissions remain today.

## 4. What the score actually is

The commit run and the scored run are different executions.

| Run | Test file | Leaderboard |
| --- | --- | --- |
| Commit run, started by `kernels push` | Visible `test.parquet` (1,213 spectra / 400 molecules) | Not scored |
| Scoring rerun, started by `competitions submit` | A hidden `test.parquet`. The visible 400 ids are not this file | Public score when the rerun finishes |

Measured 3 Nov: hybrid v6 scored 0.138, the S0 band, because its caches were keyed to the visible 400 ids and matched nothing in the hidden file. The 0.465 fork scores because its engines run again on whatever file the rerun provides. A kernel that only rearranges a frozen list of those 400 ids will score like S0.

The submission stays `PENDING` for the queue plus the rerun. The engine kernel was pending about 30 minutes after submit, then returned 0.317. Poll with:

```bash
kaggle competitions submissions -c enveda-CASMI26-molecule-id-mass-spectra
```

Log the scored run in `notes/cv_lb.csv` the same day: date, ref, family, local MRR, public score, runtime, and what the number means. Read the score back from the API before writing the conclusion. The pool-v2 line was logged as 0.269; the API for ref 57943338 is 0.278.

## 5. Order of work before a slot

1. Local number on the 250, with the query structure's own spectra hidden when the library still contains them. A rank measured with the answer's spectrum still in the index is not an LB estimate.
2. Description cell and `-m` line written.
3. Push. Commit run `COMPLETE` and the log shows a real file, not the placeholder.
4. Submit. Log the ref immediately, and fill the public score when the rerun returns it.
