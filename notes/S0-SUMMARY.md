# S0 phase summary — Enveda CASMI 2026

Written 29 Oct 2026, after S0's public score. Phase 2 of `docs/EXECUTION-PLAN.md`
is closed; Track A of the dual-track strategy (`docs/STRATEGY.md` §5) is running.

## What S0 is

Peak-cosine retrieval over a prebuilt, holdout-flagged index — the clean floor that
calibrates our private harness against the public leaderboard before any complex
pipeline rides on it. One implementation (`src/casmi/retrieval.py`) serves local eval,
local predict, and the Kaggle notebook. No training, no internet, RDKit 2026.03.3
metric-key dedup done offline (canonical SMILES shipped per key).

## Measured results

| Measurement | Value | Where |
| --- | --- | --- |
| Metric keys (pinned RDKit) | 277,566 structures → 274,195 keys, 3,371 tautomer collapses, 0 failures | `weights/metric_keys.parquet` |
| Index | blockA 1,154,969 timsTOF + blockB 1,384,639 library rows, 1.6 GB float32, top-200 peaks | `weights/s0/` |
| Holdout leak check (strict) | CLEAN — no exact peak-list match of any held-out spectrum | `scripts/eval_holdout.py` |
| Holdout strict MRR | 0.0000 (by design — the novel-molecule proxy S1 must move) | `weights/s0/holdout_eval.json` |
| Holdout cross MRR | **0.9133**, top1 0.860 (known molecule, wrong instrument) | same |
| Local predict | 400 rows, 0 placeholders, 361 full-25 lists, 97 s | `submission.csv` |
| Kaggle kernel v6 | COMPLETE; blocks load 52 s, retrieval 95 s, `submission.csv OK` | `ravi11dec1990/casmi26-s0-submit` |
| **Public LB** | **0.1–0.2 band** (user-confirmed; exact value to log) — the predicted plain-retrieval band | `notes/cv_lb.csv` |

Phase-2 gate ("public LB exists; known-NP slice not ~0"): **passed**. The local
harness is now LB-consistent: what we measure privately ranks sensibly against
the public board, so holdout deltas can be trusted as submission filters.

## Ops lessons banked (skill v1.4/v1.6)

1. Kaggle runtime mounts are nested (`/kaggle/input/datasets/<owner>/<slug>`,
   `competitions/<slug>`) — notebooks must auto-detect.
2. kaggle CLI 2.2.5 dataset upload silently skips subdirectories → content-zips,
   foreground uploads, `datasets files` verification.
3. `kernels pull --metadata` exposes a kernel's true dataset deps + pinned docker
   image — the right way to enumerate fork dependencies.
4. `np.argpartition` ties differ across numpy versions → 15/400 rows differed
   kernel-vs-local (tail order only, score-irrelevant).
5. Fork-band velocity: biggest tie band 0.456 (20 Oct) → 0.464 (25 Oct) → 0.477
   (29 Oct). A static fork decays from gold to bronze in ~1 week.

## Where this leaves the campaign

- **S0 submitted**: floor established, submission machinery proven end-to-end
  (pack → dataset → kernel → valid file → score). The infra risk for every future
  submission is retired.
- **Track A (entry ticket)**: fork of `sanpier/pubchem-neural025-lb-0-466`
  (author-verified 0.466; all 7 datasets public) pushed 29 Oct as
  `ravi11dec1990/casmi26-fork-neural025-claimtest` — free run in progress. If it
  reproduces, we hold a 0.46-class base to validate on our 250-holdout and submit.
- **Track B (margin)**: unchanged priorities — pool engineering, timsTOF fine-tune
  of the FP-ranker, deeper GLACIER coverage, holdout-fitted calibration.
- **Open audit item (skill v1.5 lesson)**: rule "no hosted APIs on competition
  spectra" is inherited from RSNA, not verified against CASMI's competition-specific
  rules/Q&A. Conservative stance maintained; user should check the Rules tab once
  logged in — an explicit allowance would open options (nothing current needs it).
