# AGENTS.md — Enveda CASMI 2026

Kaggle code competition: rank up to 25 SMILES per unknown molecule from LC-MS/MS
spectra. Score is MRR@25 (Kaggle calls it MAP@25) on connectivity only: RDKit
2026.03.3 tautomer canonicalization → InChIKey14. Entry 7 Dec 2026, final
14 Dec 2026, 5 submissions/day, internet-off T4 kernels only.

**Read before planning any work:** `docs/STRATEGY.md` (model ladder S0→S3),
`docs/PIPELINE.md` (frozen S0 spec), `docs/EXECUTION-PLAN.md` (phase gates),
`docs/SUBMISSION.md` (description write-up, push, and what spends a slot),
`notes/DATA.md`, `notes/METRIC.md`, `notes/PUBLIC-CODE.md` (what the 0.455 public
band runs — read before any S1+ work), and the cross-competition playbook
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
- `assets/` — (gitignored) ALL experiment assets live here, nothing CASMI-related outside the repo:
  `foldsafe_kit/` (spec cache + folds + reference trainers), `code_v3models/` (public casmi
  code), `pool_v1/` (710k pool, our standing pool), `pool_v2/` (788k, A/B'd worse — kept for
  the generation channel), `ckpts/` (public fold-safe checkpoints), `b1_sources/` (COCONUT/
  ChEBI raw), `b2_run/` (local training: work/ links, histories, b2v3_best.pt), `uploads/`
  (dataset staging). Scripts reference these repo-relative (ROOT-based).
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
.venv-gpu/bin/python scripts/b2_train_local.py    # B2 fine-tune (local RTX 4070 Ti)
.venv-gpu/bin/python scripts/b2_parity_test.py [assets/pool_v1]  # kernel-parity on the 250
python scripts/build_b2_infer_kernel.py   # regenerate the dot-product B2 kernel
.venv-gpu/bin/python scripts/b2_engine_rank.py  # local smoke: v3 engine + ranker_0
python scripts/build_b2_engine_kernel.py  # regenerate the 0.317 engine kernel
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
5. **No UNFILTERED PubChem isomer padding** — measured to drop Class-2 MRR (0.521→0.350).
   Gated, popularity-weighted PubChem channels are allowed (prior ≤0.25, rel>150 promotion,
   non-pool only — the public 0.44+ family's measured delta). Pool is COCONUT + train
   (+ ChEBI/LIPID MAPS CC-BY tail); see `notes/PUBLIC-CODE.md` before S1 work.
6. **The scored notebook never trains and never calls the network.** Indexes/weights
   are built LOCALLY (RTX 4070 Ti SUPER 16GB is on this machine - use .venv-gpu; the
   casmi-gpu SSH alias is dead) and attached via the offline pack. First markdown cell =
   permanent submission description; the `-m` line is a separate one-sentence claim.
   Full write-up, push, and scoring rules: `docs/SUBMISSION.md`. Write `submission.csv`
   in the first code cell, then overwrite it with all ids after each pass.
   6b. **The scoring rerun substitutes a HIDDEN test.parquet** (measured 3 Nov: hybrid v6
   scored 0.138 = S0-level because frozen visible-test caches never matched its ids).
   Submit kernels must COMPUTE on whatever test file they receive; anything keyed to the
   visible 400 molecule ids is a decoy. The public recipe's engines run at rerun time -
   that is where its 0.465 comes from.
7. **Don't send competition spectra/structures to hosted APIs** — Rules treat it as
   data transmission (same as RSNA).
8. Log every scored submit in `notes/cv_lb.csv` (family, local_mrr, public_lb, runtime_s).
9. **The visible game is not the whole game** (RSNA final, skill §10): never conclude
   from public-kernel forensics that the LB head is "asset-locked" — the RSNA top-10
   won on a private label pipeline invisible in public code. Here: fork band tops at
   ~0.456, LB head is 0.495; assume private pool/scoring/rerank technique. And the
   250-holdout is a FITTING anchor (windows, tiers, fusion weights, gates), not an
   eval-only scoreboard — RSNA's cheapest missed trick (+0.010) was anchor calibration.

## Ops gotchas

- **User scheduling rule (9 Nov): ONE active Kaggle solution at a time.**
  Never push a new/free kernel commit or submit another scoring request while
  any own kernel is queued/running or a scoring submission is pending/running.
  A COMPLETE commit with PENDING scoring still occupies the one slot. Use
  `.venv/bin/python scripts/kaggle_job_gate.py` before manual push/submit;
  repository submit entrypoints and push_kaggle.sh enforce it. API uncertainty
  blocks launches. Status/download checks and local work can continue. Do not
  enqueue additional versions or automatically retry a canceled queued job.


- Kaggle auth: `source /media/ganga/Kaggle/kaggle.key` (shell exports), `kaggle.json`
  symlinks to it. `push_kaggle.sh` refuses without `kaggle-submit-s0.ipynb` — intended.
- **Kaggle runtime mount layout (measured 24 Oct):** user datasets mount at
  `/kaggle/input/datasets/<owner>/<slug>` and competition data at
  `/kaggle/input/competitions/<slug>` — NOT `/kaggle/input/<slug>`. The submit notebook
  auto-detects both layouts.
- **kaggle CLI 2.2.5 dataset upload skips subdirectories silently** (only loose files
  upload). `build_kaggle_pack.sh` therefore ships each top-level dir as a content-zip
  (zip the CONTENTS: entries `casmi/...`, `s0/...` — zipping the dir itself makes Kaggle's
  extraction double the path to `src/src/...`). The 1.6 GB weights.zip uploads in ~2.5 min
  at ~11 MB/s; background nohup pushes died silently twice — run the dataset upload in
  the foreground and verify with `datasets files` before pushing the kernel.
- Tie-breaking in `np.argpartition` (top-200 peak cap) differs across numpy versions:
  kernel vs local submissions differed in 15/400 rows deep in the tail (equal cosines).
  Score-irrelevant for S0; make selection stable (argsort) if bit-exactness ever matters.
- **Dataset-version mount race (measured 30 Oct):** submitting a kernel ~7 min after its
  dataset version finished processing produced a scoring-rerun crash before the first
  submission write → Kaggle's generic "incorrect format" error (no total_bytes recorded
  = the grader never received a file; the interactive run was fine). Rules: (1) never
  submit a kernel whose input dataset version is < ~1 h old; (2) every submit kernel
  writes a complete valid submission.csv from its FIRST code cells (fallback lists or
  prefill) so a later-stage crash still scores. Cost one slot on hybrid v1.
- Long builds: `nohup … > logs/x.log 2>&1 &`, incremental checkpointing, progress
  prints with rate+ETA, no silent `except:`, verify PIDs via `ps` (never `pkill -f`,
  never trust `pgrep -f` self-matches when checking a background push).
- This disk is ~95% full (43 GB free). Peak-capped float32 indexes only; a COCONUT/
  fingerprint catalogue goes to the Seagate HDD via `CASMI_DATA_DIR`.
- Training runs LOCALLY in `.venv-gpu` (RTX 4070 Ti SUPER; the `casmi-gpu` SSH alias is
  dead and `sync_to_remote.sh` is deleted). Keep CUDA envs separate from the CPU venv.
- Machine: 62 GB RAM, 24 cores. train.parquet (2.9 GB, 2.54M spectra) fits in RAM.

## Current state (2026-11-03, evening)

- **Best ours-kernel is the public v3 engine, public 0.317** (ref 57945218,
  `casmi26-b2-engine` v2). That is the full engine — library search, analog
  propagation, fpnet_0+fpnet_1, fragmentation, subformula, `generate=True` — ordered
  by `ranker_0`. It is +0.038 over the dot-product kernel (0.279). Commit run on the
  visible 400: 0 failures, mean 24.4 candidates, 0.45 mol/s.
- The 0.279 number was the fingerprint dot product alone. Local n=20, own spectra
  hidden: ranker MRR 0.917 vs dot product 0.644 when the truth stays in the pool;
  with the truth removed, generation recovers 10/20 at MRR 0.266. timsTOF fine-tune
  stays parked (best local move +0.005).
- **0.317 is not the 0.358 FPNet card.** Still missing on this same list: the
  pool-popularity re-rank (public writeup ~+0.010; `pool_lsid.npy` / `pool_lpmid.npy`
  are not in `casmi26-v2-pool`) and the later v4n feature families. GLACIER z-rerank
  is the step after that (public +0.03 to +0.07).
- Pool v2 (788k, +ChEBI): the submissions API reads **0.278**, not the 0.269 first
  logged. Delta vs 0.279 is -0.001. Catalogue adds stay off the next slot; the v2
  pool stays available for generated candidates.
- Gating: dumping extra structures into a dot-product window poisons ranks. The v3
  ranker already has `is_gen` features, and ungated generation inside that engine is
  what scored 0.317. Do not block that channel with the dot-product gating rule.
- Scores: S0 0.143 | dot-product 0.279 | engine 0.317 | **engine+poolpop 0.332**
  | fork 0.465 | band 0.480. LB gold 0.479/silver 0.474/bronze 0.464. 4 slots left 4 Nov.
- **M2b scored 4 Nov (ref 57971814):** popularity arrays found in
  `dmitriigluzdov/casmi26-pubchem-popularity-prior` → redistributed as
  `ravi11dec1990/casmi26-poolpop`. Hide-all 250-anchor refit: mu=0.15,
  MRR 0.880→0.967, top1 208→238; LB +0.015 (public claimed ~+0.010).
  **M2c closed 4 Nov:** fpnet_0-only bank is WORSE (base 0.839 vs 0.879;
  with re-rank 0.950-0.958 vs 0.967). Keep the 0+1 bank.
  **Local-eval trap:** the engine is 250/250 rank-1 on the plain np-examples anchor
  (the analog channel IDs the truth through its foreign-library spectra; the kit's
  `lib` column is a source-library id, NOT a holdout flag). Hide every truth
  spectrum (`exclude` mask on sid) before any ranking A/B
  (`scripts/b2_poolpop_ab.py`, B2_AB_HIDE=1).
- **M3 early verdict (4 Nov): hand-set ICE/GLA z-fusion FAILED the local gate.**
  Runners work locally (assets/iceberg+glacier; venv needs tqdm/pyyaml). On the
  v3 base the fusion is net-negative everywhere (anchor 0.967 → −0.02..−0.03;
  single-spectrum 0.890 → −0.006..−0.011; confidence-gated still negative) —
  simulators fix 2-11 wrong molecules but demote 9-18 correct rank-1s
  (MassSpecGym→timsTOF shift). Only the weak fz base gains (+0.08..0.093,
  GLACIER>ICEBERG). NO SLOT spent. Full algorithm docs: `notes/RANKERS.md`;
  lit survey (33 entries): `notes/LITERATURE.md`.
- NEXT: M3b own-ranker retrain on our hide-all simulation — truncation 25,
  ice/gl sim-score FEATURES (the M3 pivot), same-formula hard negatives 1:100,
  logQ reweighting; gate = anchor MRR > 0.967 before any slot. Then v4n
  feature families, M4 gated PubChem. Fork refresh due this week.
- Open: PMD family analysis (0.480 band); hosted-API rules audit (user, logged-in).

## Audit update (6 Nov 2026; supersedes conflicting conclusions above)

- Live API: top 0.536, 4,832 teams, 503 at 0.480; ours remains 0.465 fork /
  0.332 engine. `pull_leaderboard.py` formerly mislabeled top 10/20/30% as
  medals. Corrected official-rule public snapshot: gold rank 19 = 0.486,
  silver rank 241 = 0.480, bronze rank 483 = 0.480 (private LB decides medals).
- `foldsafe_kit` is a TRAINING cache: `lib=0` on every row and RAW peaks.
  Engine uses lib for NP features and representative selection. Its standard
  cache builder cleans/caps peaks. Do not assume restoring that contract wins;
  evaluate against the deployed cache before shipping.
- Fourteen anchor metric identities have 2–3 SIDs. Mask ALL aliases, not
  `dict(zip(key,sid))`'s final SID. Strict whole-panel exclusion removes 265
  SIDs / 57,273 spectra. Per-query identity exclusion is a fitting protocol,
  not strict whole-panel holdout. Eval scripts and smoke now hide aliases.
- Existing simulator phase1 used raw ranker+prior instead of z(ranker)+prior.
  Fixed for new runs; old caches/conclusions need a corrected recheck.
- Actual deployed dimensions: 10,226 fingerprint bits; 94 available engine
  features, 88 used by ranker. B2 neutral-mass median is unshifted (S0 is shifted).
- Revised next-work order and submission gates: `docs/EXECUTION-PLAN.md`'s
  6-Nov review. Truncation 25, 1:100 hard negatives and logQ are hypotheses,
  not mandatory fixes. Do not train a ranker on this panel and use its own
  fitted 0.967 as independent evidence for a slot.
- M2d cache A/B CLOSED without a slot: alias-safe per-query MRR shipped
  0.963222 / metadata 0.960286 / clean+metadata 0.952280; strict whole-panel
  shipped 0.952933 / metadata 0.951210. No paired positive gate. Keep the
  deployed cache for now; the next ranker pilot must compare against corrected
  validation, not 0.967. Reports: assets/b2_run/cache_audit/, notes/RANKERS.md.
- M3b pilot CLOSED 6 Nov: 400/100/200 scaffold-disjoint head identities, all
  from the FPNet excluded fold; 250 NP panel separate. Test identity-macro MRR
  baseline 0.485813 / control 0.483076 / pop 0.487723 / pop+sim 0.482579.
  Simulator delta vs control -0.000497, no positive gate. No own-model slot.
  All artifacts in assets/b2_run/m3b_pilot; do not tune on the now-opened test.
- Public-base refresh: source-pinned builder scripts/build_refresh_kernel.py,
  private kernel casmi26-evidence-gap-refresh. Free v1 errored on wrapper path
  isolation (relative simulator-health paths); fixed/tested directory links,
  free v2 pushed. Never submit v1's placeholder. V1/long neural trainers are
  published and byte-identical; older specific missing-training-code concern
  is resolved. Full component reproducibility is not asserted.
- Refresh v2 COMPLETE and **submitted for scoring 6 Nov, ref 58046593**.
  API status **COMPLETE, public 0.473**, new account best (+0.008 vs 0.465).
  Four daily slots remained at submission. Both neural models ran, zero input
  failures, final 400-row CSV checks passed (12-molecule commit smoke). Receipt
  assets/b2_run/public_refresh/submission_receipt.json and notes/cv_lb.csv.
  API score verified and ledger updated. Use this scored version as the new
  public-base control; own-engine best remains 0.332. Hidden runtime was not
  available from the submission listing, so do not substitute commit runtime.
- M4 coverage-only probe: PubChemLite tail covers 32% of forced-pool-absent
  public-NP proxy test truths, 0% synthetic, 96.8% familiar NP panel. Not a
  hidden-test recall estimate or ranking gain. Scoped metric canonicalization
  changes 913/21931 source keys. Its 6930-bit fingerprints are incompatible
  with our 10226-bit bank. Gate and fresh confirmation required before a slot.
- Mass-tail development trial CLOSED 6 Nov without a slot: scripts/mass_rerank.py
  and scripts/mass_prior_ab.py; artifacts assets/b2_run/mass_prior/. All penalty
  weights .01-.15 have exactly zero MRR delta on 350 development/fitting
  identities / 727 cases (baseline .465048). Strongest arm changes 144 lists
  but no truth ranks. Weight zero frozen, fresh confirmation not opened.
  This engine+popularity proxy omits the late neural stack; do not claim a
  measured null on the full 0.473 pipeline. Next late-ranker work needs a
  neural-stage validation proxy with checkpoint/query exclusion audited.
- Late-neural proxy COMPLETE 6 Nov: scripts/neural_validation_proxy.py,
  assets/b2_run/neural_proxy/. Both best_validation_model.pt files verified
  holdout stages (v1 epoch16 / long epoch36), same 27,383-key neural split;
  exclude 1,000 checkpoint-selection keys. Fresh 100dev/200confirm identities,
  FPNet hold intersection, outside old M3b keys/scaffolds. Exact source neural
  scorer/CUSTOM/final functions with frozen weights. 678 cases / 15,734 rows;
  4 preprocessing fallbacks + 1 empty case retained. Scorer parity max1.43e-6.
  Dev macro MRR .471199 engine+pop -> .475652 dual-neural+doc; delta+.004454,
  descriptive CI [.000563,.009402], 7 up/1 down. Not full-stack CV (candidate
  stack smaller, public-ranker overlap unknown). The 200 confirmation keys
  were opened in the subsequent final-tail-weight trial; see below.
  No training, kernel push or scoring submission; best scored remains .473.
- Late reranking CLOSED 6 Nov: neural_mass_ab.py gives exactly zero dev delta
  for weights .01-.15 (58 changed lists). Mass-eligible true-tail cases are
  isomer/head-lock limited; diagnostic.json documents all 7. Neural_tail_ab.py
  selects final tail weight1.5 on dev (.475652->.476654), then FAILS fresh200
  confirmation (.497610->.497242, delta-.000367, CI[-.002285,+.001782],
  6 up/12 down). Keep deployed .75 weight; no scoring slot or kernel push.
  Assets b2_run/neural_mass_ab and neural_tail_ab; shared
  neural_proxy/confirmation_usage.json marks confirmation OPENED. Both trial
  scripts refuse reuse. New ranking claims need fresh keys/scaffold groups.
- User then explicitly requested an exploratory scoring submission despite
  failed local gate. Authorized candidate: final-layer tail neural RRF1.5
  vs .75 on scored .473 refresh; every other scoring component unchanged.
  scripts/build_neural_tail_kernel.py -> kaggle_kernel_neural_tail; actual
  kernel casmi26-neural-tail-1-50-a-b v1 COMPLETE; verified 400 rows, mean1.72
  candidates (12-query visible smoke), both neural models, zero input failures,
  final weight1.5 and leader preservation. SUBMITTED ONCE 6 Nov, ref58062768;
  API verified 7 Nov COMPLETE: public .473, unchanged at displayed precision
  vs ref58046593. Private score is not exposed. No measured LB gain; retain
  .75 final-tail control. Do not submit this version again.
  New inputs: none. Receipts assets/b2_run/neural_tail_submission/.
- Error audit COMPLETE 7 Nov: scripts/audit_candidate_errors.py;
  assets/b2_run/error_audit/. 300 OPENED identities/678 cases; 36271 unique
  candidate spellings canonicalized, 0 key differences. NP in-pool n150:
  111 correct heads, 29 truth-in-list leader errors (25 same-formula),
  5 shortlist losses, 5 full-candidate misses. All 5 are already in pool;
  bad/inconsistent precursor mass errors 497..32950ppm, not catalogue gaps.
  Engine target_mass FEATURE is /1000; reconstruct actual mass before ppm.
  Naive ensemble-neural head: 7 fixes/55 breaks; agreement gate 4/13. No slot.
  Next: score existing engine top60 with both neural models, preserve leader,
  compete for tail slots; 4/5 NP shortlist misses are in top60. This is only
  an opportunity on the smaller proxy. Compare with full .473 outsider path
  and use fresh excluded keys/scaffolds before claiming a gain or submitting.
- Top60 follow-up CLOSED, failed development gate. User clarified inference
  with existing v1/long checkpoints, not new training. prepare_neural_top60.py
  + neural_top60_ab.py; assets/b2_run/neural_top60/. 32639 rows (+16905), both
  holdout models scored, overlap parity1.91e-6, same4 preprocessing fallbacks.
  Existing leader fixed; .75 tail/.5 ensemble/priors unchanged. Opened300
  macro MRR .490290->.489417 (delta-.000874), 2 up/13 down, one truth recovered
  and one lost. No fresh confirmation sample or scoring slot; keep top25
  neural scope and .473 control. No training ran.
- Leader-verifier execution STARTED 7 Nov, user authorized. Portable module
  scripts/leader_verifier.py; runner leader_verifier_experiment.py; assets
  b2_run/leader_verifier/. Real .473 v2 neural evidence passes 400-row exact
  no-op integration,205 same-formula pairs. Only shared runtime features;
  no v3-specific/simulator-only signals. Fresh850 keys frozen (train400,
  dev150,confirm300), all outside previous keys/scaffolds and backbone train
  sets/checkpoint selection. Old opened300 reused as train, giving train700
  population. Candidate generation runs via logs/leader_verifier_features.log.
  Two fixed LightGBM regression arms predict actual head-swap MRR gain;
  dev calibrates abstention; do not open confirm unless positive cohort-safe
  dev gate. Design/contract/reward-parity receipts saved. Neural weights fixed.
- Leader verifier CLOSED7Nov: both small LightGBM arms trained on22640 pairs
  /682 eligible training identities of700. Rank-only control no dev gain;
  neural verifier selected threshold.05, dev150 delta+.001667 (1 fix/0 breaks).
  Frozen confirm300: .496396->.497229, delta+.000833, CI[-.001111,+.003056],
  2 fixes/1 break. NP-proxy gain0; gate FAILED, no kernel/slot. Keep .473.
  Models rank_context.txt/neural_verifier.txt and frozen SHA/selection retained
  in b2_run/leader_verifier. All850 new identities now OPENED. Shared
  assets/b2_run/validation_usage.json lists all old/new opened key/scaffold
  populations; exclude them from any future fresh confirmation. Actual neural
  backbones were frozen; only the two small verifier arms were trained.
- Next proposed NEW-model project (research rechecked7Nov): FIORA GNN spectral
  scoring, local training/adaptation, not more scalar/shortlist variants.
  Authors provide code/open weights/train CLI (BAMeScience/fiora). Released
  OSv1 config is HCD-only; audit timsTOF/CE/adduct conditioning and local16GB
  feasibility first. Existing unverified64-65% MassSpecGym headline withdrawn.
  Check checkpoint overlap before warm-start; set new evaluation/cross-fitting
  design before training, respecting validation_usage.json. New training has
  NOT started. Full card in docs/EXECUTION-PLAN.md; fallback DreaMS encoder
  plus locally trained scoring head if FIORA pilot fails compatibility.
- FIORA compatibility/scratch pilot EXECUTED 7 Nov: scripts/fiora_pilot.py,
  notes/FIORA.md, assets/b2_run/fiora_pilot/. Source pinned e19ef82; separate
  .venv-fiora overlay, public10 parity ~1.0, GPU43.9 candidates/s on examples
  only. Untouched intersection now42 NP/2418 synthetic after prior exclusions;
  no fresh query outcomes opened. Strict20ppm depth1 nonprecursor oracle
  coverage .420 NP/.362 synthetic on opened64. Upstream .01Da floor,
  unsupported-adduct encoding and negative-mode mass path need guards/audit.
  Positive timsTOF scratch2epoch engineering smoke completed:32train/16val
  opened identities,92spectra, random init, depth3/hidden64, valKL4.642->3.763;
  checkpoint reload finite. Not ranking evidence. Larger adaptation NOT
  started; redesign component/cross-fitting populations before scaling. Best
  stays.473, no push/slot. Current card at top of EXECUTION-PLAN.md supersedes
  older no-training wording for the compact engineering smoke only.
- FIORA LARGER TRAINING+CONFIRMATION COMPLETE7Nov, supersedes pilot-only status:
  scripts/fiora_train.py,fiora_rank.py,fiora_confirmation.py; artifacts
  assets/b2_run/fiora_train_v1/. Frozen train10k(8k tims/2k public proxy),
  dev200 opened,confirm600 fresh(300each), all metric/scaffold disjoint.
  Quarantine5 rawIDs/10 keys conflicting with pinned metric mapping. Actual
  usable training9919 identities/19493spectra; conditional devKL196 identities.
  Random-init4layers/hidden96,30epochs/554s, best29 devKL1.003689. No warm-start.
  Fixed.25 same-formula rank fusion selected on dev(+.001089). Frozen600
  confirmation PASSES: .939658->.947528,delta+.007870,CI[+.003842,+.012699];
  NP+.011407,synthetic+.004333;20up/1down,6 heads fixed/0 broken;zero scoring
  failures. All600 now OPENED and registered; training/opened-dev population
  registered separately too. Engine-only proxy, FPNet-held,557203 library
  spectra excluded; public ranker overlap unknown, not full .473 CV or hidden
  MRR estimate. Best scored still.473,no push/slot. NEXT: portable FIORA on
  actual .473 final lists, fixed model/.25, no-op/parity/input guards/T4 runtime,
  COMPLETE free commit then one transfer A/B. Do not retune on opened600.
- FIORA integration+submission EXECUTED7Nov: fiora_runtime.py portable scorer,
  build_fiora_kernel.py source-pinned .473 control plus final positive-only
  same-formula .25 layer. Local/reference parity4.49e-8,CPU/GPU7.41e-8,
  no-op exact, offline exact; actual T4 pre-FIORA CSV equals saved .473control,
  local inference reproduces downloaded final400-row CSV byte-for-byte.
  Kernel casmi26-fiora-positive-025 v3 COMPLETE:11 active smoke queries,
  10 tails reordered,0 heads,0 failures; new-layer T4 stress8x25=9.97s,
  projection498s per400x25 (not hidden runtime). Kaggle source1MB cap forced
  new private casmi26-fiora-positive-v1 datasetv1;69 files verified; READY
  15:56:50 UTC, age>=1h enforced. User canceled queued v2 and requested v3;
  v3 accepted/RUNNING and then COMPLETE. SUBMITTED ONCE16:57:02 UTC7Nov,
  ref58099256; API verified16:57:25 PENDING,public score not yet available.
  Ledger notes/cv_lb.csv and assets/b2_run/fiora_submission/ receipts saved.
  Do not submit v3 again. Keep.473 confirmed control until actual score;
  NEXT read this ref's returned score. No hidden runtime or LB gain claimed.

- FIORA result8Nov: user reports ref58099256 down0.001 versus0.473, implying
  0.472 (user-reported inference, not newly API-verified). Ledger/notes/plan
  updated; original API PENDING receipt preserved, user_reported_result.json
  saved separately. Retain refresh v2/.473, top25 scope and tail.75. Do not
  resubmit FIORAv3. Proposed next: fixed-model diagnostic on labeled full-stack
  final lists with backbone/query exclusion audit and truth-rank analysis;
  fresh disjoint confirmation required for new claims. Opened600 cannot be
  fresh. No training/push/slot initiated; hidden runtime unknown.

- FIORA followup8Nov authorized diagnosis+new submission: ref58099256 now API
  verified COMPLETE/public.472,567505bytes. Fixed.25 late-neural diagnostic on
  1000 opened identities/2198cases after removing150 FIORA-training-scaffold
  overlaps: full+.001146, head-only+.001000 (NP0), tail-only+.000229,0errors.
  This smaller proxy omits actual upstream stages; no hidden-cause/full-stack
  CV claim. Freeze head-only.25, preserve all other relative order. Portable
  policy parity2185 nonempty cases. Fresh200 reserved30NP/170synthetic; only39
  NP survive actual library filter before reservation, low NP power. CPU
  generation running (GPU inaccessible in sandbox; later host check8Nov confirms
  working GPU, no driver fault); no training. New requested slot is
  exploratory, with confirmation/COMPLETE/T4 parity still required. Keep.473.

- FIORA followup fresh200 COMPLETE8Nov: head-only.25 .473396->.476729,
  delta+.003333 CI[0,+.0075], NP0/synthetic+.003922,3up/0down,0errors;
  415cases/414nonempty, one neural preprocessing fallback retained. Strict
  gate FAILS; all200 OPENED/registered. Model/source SHA and train/selection/
  registered key+scaffold exclusions verified. User requested new submission;
  proceed as disclosed exploratory A/B without retuning, not claimed gain.
  Kernel casmi26-fiora-head-only-025 v1 accepted/RUNNING free T4 validation;
  old aged dataset reused, no training. COMPLETE and control/local-T4/policy
  parity required before one slot. Keep.473. Matched diagnosis shows FIORA
  gains+.000998 before neural vs+.001146 after on same cases, so no causal
  late-neural blame; supported NP views337/933cases. Hidden cause unknown.

- FIORA head-only exploratory submission EXECUTED8Nov: kernel
  casmi26-fiora-head-only-025 v1 COMPLETE; exact original.473-control CSV,
  local CPU/T4 full-proposal/final parity,400-row/membership/relative-order/
  no-op and forced-head contracts pass. Both neural models0input failures;
  FIORA11active/10proposal tail reorders/0heads/0failures, head restriction
  discards all10 so smoke final equalscontrol. This is not hidden accuracy
  evidence. New-layer T4 elapsed43.71s,8x25stress12.19s/project609.41s per400,
  not hidden runtime. Existing aged dataset reused; no upload or training.
  SUBMITTED ONCE02:40:35UTC8Nov, ref58112206. API verified02:40:46 PENDING,
  no public score yet. Receipt assets/b2_run/fiora_head_submission/ and
  notes/cv_lb.csv saved. Fresh200 gate failed (CI0..+.0075, NP0), user asked
  exploratory new submission; policy/model fixed, no retuning. Do not submit
  v1 again. NEXT read ref58112206's returned score, compare.473 control and
  .472 full-FIORA. Best remains.473; no LB gain/hidden runtime claimed.

- FIORA head-only result COMPLETE8Nov09:38:15UTC: ref58112206 public.473,
  matches refresh v2/.473 at displayed precision; +.001 versus full-FIORA.472.
  total_bytes567505, hidden runtime/private score unavailable. API receipt and
  notes/cv_lb.csv reconciled. Fixed.25 transfer trial closed without measured
  LB gain. Preserve original refresh v2, top25 scope and tail.75. Removing
  tail reordering recovers displayed loss, but aggregate results cannot identify
  hidden query errors or establish significance. Do not resubmit head-onlyv1
  or full-FIORAv3. All followup200 remain OPENED; no training/push/slot started
  by this result update. Future changes need a new supported hypothesis and
  independent confirmation rather than reusing these panels as fresh.

- DreaMS next-branch engineering gate COMPLETE8Nov, user authorized next plan
  point. scripts/dreams_pilot.py, notes/DREAMS.md, assets/b2_run/dreams_pilot/.
  Source dbec3a0, legacy d35b34b, official SSL checkpoint hash verified, MIT
  code/model card. Separate .venv-dreams; backbone frozen. Public5 exact
  authors-head parity, CPU/GPU cosine>.9999999; local batch32~660spectra/s,
  1768MiB. Source-free382MB TorchScript CPU/GPU batches1/2/5 pass on Torch2.6;
  no DreaMS/Lightning/legacy imports. Kaggle/T4 still untested.
  New small head trained128/32 already OPENED identities, five epochs;
  valBCE .130153 versus better constant bit-prior .095389. Engineering only,
  no ranking gain; all160 identities retained,3/317 views explicitly filtered.
  No larger head/backbone training, kernel push or scoring slot. Best stays.473.
  Metadata-only fresh availability:3161NP/23345synthetic FPNet-held versus
  only8NP/1639synthetic old joint neural-held; all registered keys/scaffolds
  excluded,10 conflicting keys quarantined. No fresh outcomes opened/reserved.
  Five-partition scaffold proposal recorded, not completed cross-fitting.
  NEXT freeze larger head-ranking population/scope and matched baseline
  exclusions before spectra materialization; train matching supervised folds
  or keep component scope. SSL/public-ranker overlap remains unresolved.
  DreaMS encodes spectra, not arbitrary SMILES; own candidate/fingerprint head
  required. GPU correction: host4070TiSUPER works outside device sandbox;
  earlier driver-unavailable diagnosis was incorrect, no driver repair done.

- Larger DreaMS execution COMPLETE8Nov, supersedes engineering-only status:
  scripts/dreams_rank.py + run_dreams_rank.py; assets/b2_run/dreams_rank_v1/.
  Frozen SSL encoder, new512hidden/2048bit head; train13800(1800NP/12000syn),
  dev400(200each), confirm600(300each) reserved. All prior keys/scaffolds
  excluded; fixed scaffold partitions2-4/1/0. Usable train13784; dev400 all
  counted, one unsupported NP baseline fallback. Twenty epochs, best10;
  matched supported balanced BCE .072770 vs prior .079761, reload exact.
  Standalone candidate MRR .333695 vs prior .193664, but every fusion weight
  .05/.1/.25/.5/1 FAILS development: baseline .915417396, .05 .915409226
  (delta-.000008170,1up/2down), .25 .911465359(delta-.003952038,2up/9down).
  Zero scoring errors, no-op/membership exact. Pre-inference SID assertion
  caught inner-join bug; corrected left join, source amendment archived,
  no design/model/policy change. Train/dev now OPENED/registered; confirm600
  RESERVED/unopened, do not open for this failed config. Component proxy,
  SSL/public-ranker overlap unknown, not full .473 CV. No push/slot/backbone
  fine-tune. Preserve .473. Do not keep scalar-tuning this dev panel; a new
  candidate-aware objective requires a separate frozen design/authorization.

- Candidate-aware paired trial COMPLETE8Nov, explicitly user-authorized:
  scripts/dreams_candidate_ranker.py + run_dreams_candidate_ranker.py;
  assets/b2_run/dreams_candidate_ranker_v1/. Rankertrain1500 OPENED identities
  (750NP/750syn), key/scaffold disjoint from frozen fingerprint head train
  AND selection. Dev400 reused fitting; confirm600 RESERVED/unopened.
  Encoder/head frozen; two fixed7-leaf residual LambdaRank models, common104
  features vs common+9 DreaMS compatibility features. Train1371 eligible
  groups/23622rows,1309 truth-present groups. Control192trees/DreaMS91.
  DevMRR incumbent .915417396 /control .927204545 /DreaMS .923465278.
  Control delta+.011787149,NP+.022115965/syn+.001458333,15up/4down.
  DreaMS vscontrol-.003739268,NP-.010117424/syn+.002638889,5up/6down:
  paired DreaMS gate FAILS. Zero candidate errors; one unsupported identity
  in train and dev retains baseline in both arms. Alias exclusion557203
  spectra, all2549 SIDs/2500 selected keys held. Dev recomputation395 exact,
  5 tail-order differences aligned bymetric to original frozen lists before
  fitting; zero missing candidates. Amendment/source archived. Final400
  baseline lists/order/spellings exact, sparse-slot/no-op/reload/hash audits
  pass. Component proxy only, unknown SSL/public-ranker overlap, NOT .473CV.
  No push/slot. Keep .473. NEXT PROPOSED: freeze control192tree and confirm
  independently versusincumbent under a separate design; untouched600 may
  be reused with no retuning. No control follow-up/confirmation started.

- Engine-only residual confirmation PASSED9Nov, user authorized confirmation
  then conditional actual-stack/T4/submission next steps. New scripts
  engine_residual_confirmation.py + run_engine_residual_confirmation.py;
  assets/b2_run/engine_residual_confirmation_v1/. Fixed control192trees,
  SHA56b0e26a...,104inputs, static prior; no queryDreaMS or model refit.
  Dev400/6609rows guard/no-op/per-identity MRR parity exact,featuremax5.96e-8.
  Confirm600: .901531294->.918364532,delta+.016833238,identity95
  [+.007836027,+.026574397],scaffold95[+.007689963,+.026623911].
  NP+.028587111/syn+.005079365,34up/9down,16heads fixed/4broken.
  Zero candidate errors,2unsupported retained,9rejected views. All613aliasSIDs
  held,557203spectra excluded. All600 now OPENED/registered,597scaffolds;
  old shared reservations no longer fresh. No push/slot. NEXT actual.473
  source/input/feature transfer audit (related engine but extrafeatures,
  differentFPbank/laterstages),offline/T4 parity/COMPLETE free commit before
  conditional single slot. Componentpass not fullstackCV/LB gain; keep.473.

- 9Nov transfer audit IMPORTANT: actual .473 Engine1 uses pool_lsid/lpmid
  arrays directly; these are ALREADY ln(1+counts) (documented b2_poolpop_ab.py).
  Recent component experiment code erroneously applied log1p again. The
  confirmation pass above is against that compressed-prior proxy, not the
  production prior. Keep original receipts/model; no refit. Fixed192 model
  native-prior diagnostic now runs on OPENED600 via
  scripts/engine_residual_prior_probe.py; production_prior_probe/ below
  engine_residual_confirmation_v1. No fresh-confirmation claim. No push/slot
  until this transfer comparator issue is resolved. Public engine/fpnet
  bytes and pool_meta/fp_bits hashes match ours; full1 weights/fe_v4 score,
  cleaned/source-labelled cache and later stages still differ. Keep.473.

- Native-prior fixed192 diagnostic PASSES9Nov: OPENED600 .897289033->
  .913760587,delta+.016471554,95[+.007043105,+.026340506],NP+.023530410/
  syn+.009412698,34up/9down,18heads fixed/5broken,0errors,2unsupported.
  Thus prior mismatch does not explain away gain; NOT fresh confirmation or
  fullstackCV. Actual transfer source-only code/model inline, same8datasets.
  Kernel casmi26-engine-residual-192 v1 SHADOW COMPLETE/VERIFIED: exact
  original.473400CSV SHA8eee78e5...,real T4-input local prediction/order
  max0.0,12queries/11eligible,10proposals/1headproposal,0applied/0failures;
  originalneural0inputfailures. NEVER submit v1. Active v2 accepted/RUNNING;
  no scoring submission yet. Samefixedmodel; Engine1 first25 sameformula
  order projected onto existing score grid so later sim fusion receives
  rank evidence; scoremultiset/membership/tail26 preserved. Cached1000
  order/sourcefreeCPU/shadow/forced/nonempty35-tail contracts pass. New
  scripts engine_residual_runtime.py,build_engine_residual_kernel.py,
  engine_residual_transfer.py,verify_engine_residual_evidence.py; receipts
  engine_residual_confirmation_v1/transfer_submission/. User authorized
  conditional single scoring A/B AFTER COMPLETE active/output verification.
  Check dataset-age gate; no newdataset uploaded. Keep.473 until API score.

- Engine-residual transfer SUBMITTED9Nov: casmi26-engine-residual-192 v2
  COMPLETE/VERIFIED,ref58153232,05:46:10UTC. API05:46:19 PENDING,score
  unavailable. Do not submit v2 again. Active12queries/11eligible,10applied,
  1headproposal,0failures;real T4/local prediction/order exact,max0.0;
  membership/scoremultiset/tail26 contracts pass. Final400CSV9changedlists/
  0changedheads versus exact original.473shadow;visible smoke not accuracy.
  Bothneural0inputfailures;layer5.707s not hiddenruntime. All8datasets aged
  >280h,no upload/training. Receipt/ledger saved in
  engine_residual_confirmation_v1/transfer_submission/. NEXT read58153232
  returned score,compare.473;private score/runtime unavailable. Keep.473.

- Public-code review9Nov, no push/slot/training: six current notebooks pulled,
  all embed same original base SHA d1e757c2 as our.473. Helios.482 requires
  unresolved rr3 config/encoder/ckpt (oneblankdataset); missingcfg skips layer.
  Roman.482 embedded isomerLGB+mass guards,code unchanged6Nov,team best.481.
  Raja.483 public bgunshui v5 ensemble exists,but author team best.477;
  full-refit weights overlap official train,diagnostic is not heldout eval.
  Alex.484 external GNPS/MassBank/MoNA direct-hit promotion is recommended
  NEXT reproduction candidate,team best.484;all11named datasets API-readable,
  actual runtime health still untested.
  Ozertuu.485+ differs from Alex only cosine.80->.85,team best.482.
  Extlib200724spectra,MassBank139744;mode but no adduct equality;10ppm+.002Da;
  promotion rawSMILES dedup,requires metric hygiene audit. Fastcommit defaults
  write dummy candidates: change smoke/assert layers before any scoring.
  Details notes/PUBLIC-CODE.md;receipts assets/b2_run/public_review_20261109/.
  No new score claimed. Pending58153232 API07:34:48UTC9Nov stillPENDING.

- User9Nov requires winning-method research,not recurring copy/blend cycles.
  Bounded Alex reference reproduction now AUTHORIZED/STARTED: private free
  casmi26-alex-extlib-reference-audit v1 accepted,queued;no scoring slot.
  Builder build_alex_kernel.py pins SHA5ca30854,changes only cells5/6/24:
  real smoke,isolatedROOT,per-layer snapshots/ext-hit/error counters;fixed
  scoring formulas/thresholds. Controller alex_reproduction.py read-only,
  no submit. Artifacts alex_reproduction_v1/research_contract.json.
  After one reference make explicit score/close decision,no serialforks or
  weight sweep. Independent work: pinned metric/source novelty -> actual
  deployed candidate/head bottleneck -> ONE coverage or timsTOF model family,
  matched exclusions/crossfitting and untouched cohort-safe confirmation.
  Raw inventory extlib151338keys,144924 absenttrain is NOT metricnovelty;
  mostOrbitrap. Do not reuse openedpanels asfresh or claim fullstackCV using
  public full-refit models on their training identities. Keep.473 and pending
  residual58153232 separate;no new training or automatic scoring authorized.

- Scheduling steering9Nov supersedes concurrent Alex launch plan: user wants
  one Kaggle solution active at a time,including free commits/scoring. Alex v1
  was alreadyQUEUED before rule;defer further pushes/scoring while58153232
  active. Queue cancellation requires exact sessionID,not kernelID/version
  guessing. New kaggle_job_gate.py blocks queued/running/pending and fails
  closed on APIerror;4scoring entrypoints+S0push guarded,manualCLI preflight
  mandatory. Local metric inventory continues;no additional job launched.

- One-job live gate VERIFIED9Nov: refuses launch on58153232 PENDING.
  Alex v1 stillQUEUED,notcanceled. APIcancel needs sessionID not exposed by
  version/status;website lookup403,so no guessed cancellation/deletion.
  User can cancel queuedcommit in KaggleUI;do not push retry/newversion
  until existing jobs terminal and preflight idle. State receipt
  alex_reproduction_v1/scheduling_deferred.json. Local metricinventory
  remains running/checkpointed;nonew queryoutcomes or training.

- User9Nov confirms Alex v1 manually canceled in Kaggle UI. Preserve prepared
  reference;do not re-push until one-job gate idle. Cancellation is user-reported.
