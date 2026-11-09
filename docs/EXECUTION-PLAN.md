# Execution plan — 6 Oct to 14 Dec 2026

**Scheduling update, user9Nov:** one Kaggle job at a time, including free
commits and scoring. No further push or scoring request while residual58153232
or any queued/running kernel is active. Alex v1 was already queued when this
rule arrived; defer any new attempt and preserve its prepared source. Queued-session cancellation could not be resolved through
available APIs (no session identifier; website lookup403). Alex remains queued,
not canceled; cancel in Kaggle UI if clearing it now. No guessed session IDs. Read-only monitoring and local metric inventory continue.
Gate: scripts/kaggle_job_gate.py; full rule docs/SUBMISSION.md section0.


## Campaign direction — public reference plus independent development, 9 Nov 2026

User explicitly prioritizes a competition-winning method and asks to avoid the
RSNA cycle of copied public recipes and blend changes. Alex reproduction is a
bounded reference step. It is not the main research contribution and does not
justify serial fork/weight submissions. No winning score is promised.

**Free reference run started:** `ravi11dec1990/casmi26-alex-extlib-reference-audit`
v1 accepted, currently queued. Source SHA5ca30854..., same11 public datasets,
no new weights/training/upload. Builder `scripts/build_alex_kernel.py` changes
only upstream cells5/6/24 (smoke mode, isolatedROOT, external hit/error counters
and work path); thresholds and ranking formulas frozen. Stage snapshots follow
neural consensus,document merge,mass/isomer and external promotion. Full valid
fallback written first; all stage checkpoints preserve incoming test IDs.
Controller `scripts/alex_reproduction.py` has no submit operation. Artifacts
`assets/b2_run/alex_reproduction_v1/`. No scoring slot spent.

Keep this claim test bounded: one pinned reference, concrete runtime repairs
only, then an explicit scoring-or-close decision based on evidence. No automatic
weight sweep, no mixing the pending residual model or failed FIORA/DreaMS arms
into this run. A visible12-query smoke can verify execution, not hidden accuracy,
active isomer-head correction on unknown queries, or full-scale runtime.

Independent work must follow measured error classes:

1. Audit pinned-metric novelty against the main pool, source provenance,
   duplicate spectra and adduct/energy support. Metadata inventory finds
   200724 external spectra,151338 raw keys,144924 raw keys absent from official
   training keys (not metric novelty or hidden recall); most spectra labelled
   Orbitrap. MassBank has139744 rows and multiple source license labels.
   Registry population/exclusion checks precede any new query outcomes.
   Exact metadata inventory is now running locally:
   `scripts/external_metric_inventory.py`,12CPU workers,pinnedRDKit2026.03.3,
   all external/MassBank/main-pool SMILES plus reusable train metric mappings.
   Per2000-structure checkpoints,progress/ETA; no query labels/spectra read.
   Log `logs/external_metric_inventory.log`; artifacts
   `alex_reproduction_v1/metric_inventory/`. Raw-key counts are not a conclusion.
2. Diagnose the exact deployed stages on already-OPENED populations: candidate
   coverage/oracle MRR,shortlist losses and wrong isomer leaders; count fixes
   and breaks. Public-ranker/neural full-refit overlap makes this diagnosis,
   not independent full-stack CV. Stop using saturated engine proxies as proof
   that a change will improve the final pipeline.
3. Select ONE intervention from that bottleneck: calibrated multi-adduct/source
   spectral evidence for known-reference errors; gated NP/analog candidates for
   actual coverage misses; candidate-aware timsTOF training on real same-formula
   deployment negatives for ranking errors. Training starts only after target,
   comparator and exclusion design are frozen.
4. Build matching supervised folds/cross-fitting where needed. Existing public
   full-refit neural checkpoints include former validation identities. Our old
   OPENED panels remain diagnosis/training; they cannot be reused as fresh.
   Strict identity-held tests remove every query alias from every reference
   library, including external libraries. Any separate known-reference benchmark
   intentionally retaining answer identities is labelled source-transfer, never
   novel-structure/identity-held validation; NP250 remains excluded everywhere.
5. Freeze one candidate after development and require untouched cohort-safe
   confirmation,paired uncertainty,head fixes/breaks,coverage attribution and
   local/T4/runtime checks before another transfer claim. Null/negative gates
   close the branch until a supported new hypothesis exists.

Persistent contract: `alex_reproduction_v1/research_contract.json`. The earlier
engine-residual scoring ref58153232 remains a separate pending A/B. Keep .473
until actual returned scoring evidence changes that control.


## Active card — engine residual v2 submitted; score pending, 9 Nov 2026

Public-code review9Nov completed while scoring pending: six source snapshots;
all share our original embedded base. Recommended next reproduction is
Alex Chilton's .484 external spectral-library branch (all11 named datasets
API-readable), ahead of Raja's .483 title (team best.477) or unresolved
Helios.482 model dependency. This is a proposed free T4 smoke, no push/slot
started; its fast-commit placeholder must be replaced by actual layer health
checks. Detailed code pitfalls/provenance in notes/PUBLIC-CODE.md; artifacts
assets/b2_run/public_review_20261109/. No new ranking claim or retuning.

**Scoring A/B submitted once, 9 Nov 05:46 UTC:** private
`casmi26-engine-residual-192` **v2**, ref **58153232**. API checked
05:46:19 UTC: **PENDING**, public score unavailable; hidden runtime/private
score unavailable. Keep the original refresh v2 **.473** control. Do not
submit this version again. Next: read this ref's returned score and reconcile
`notes/cv_lb.csv`; a component confirmation pass is not full-stack CV.

Active v2 is **COMPLETE/VERIFIED**: real T4/local predictions and orders
match exactly (max0.0,12 queries);11 eligible,10 applied corrections,
1 head proposal,zero failures. Final400-row CSV valid;9 final lists changed
versus the exact-control shadow,0 final heads changed in this visible smoke.
Candidate membership,score multiset and tail26+ contracts pass; both original
neural models have zero input failures. New layer5.707s in this smoke is not
hidden runtime. All8 datasets aged>280h; no new dataset or training.
Receipts: `assets/b2_run/engine_residual_confirmation_v1/transfer_submission/`
(`active_verified.json`, `active_vs_shadow.json`, `submission_api_acceptance.json`,
`score.json`). Ledger appended after API acceptance only.

**Native-prior diagnostic PASSED, same fixed model:** now-OPENED600,
.897289033->.913760587,delta+.016471554,identity95
[+.007043105,+.026340506],NP+.023530410/synthetic+.009412698,
34up/9down,18heads fixed/5broken,zero errors,2unsupported retained.
The gain survives the prior convention change; this is not a new fresh panel
or proof of gain on the full .473 stack. Receipts preserved separately.

Free SHADOW T4 commit **v1 COMPLETE/VERIFIED**: casmi26-engine-residual-192.
Exact original .473-control400 CSV (SHA8eee78e5...), real T4 feature/order
parity max0.0 on12 queries,11eligible,10proposals/1head proposal,0applied,
0failures; both original neural models0inputfailures. Artifacts downloaded
with resumable retries after one network timeout. Do NOT submit v1.
Active **v2 COMPLETE/VERIFIED and submitted once**, ref58153232, under the
same user authorization; same model/runtime, now enabled. See latest receipt above.
Scored source pinned; only embedded Engine1 ranking cell
is instrumented. Model/code inline (<1MB); same eight datasets, no upload.
Runtime predicts within top25 incumbent-formula slots; active integration
projects predicted order onto the original within-formula score grid so
downstream simulator fusion receives it, preserving score multiset/scale,
candidate membership and tail26+. Shadow returns original outputs exactly.
Cached1000 local order parity and shadow/forced-order/score-grid contracts
pass. Shadow exact-control and active real T4-input local parity are complete.
New files: engine_residual_runtime.py, build_engine_residual_kernel.py,
engine_residual_transfer.py, verify_engine_residual_evidence.py. Artifacts
engine_residual_confirmation_v1/transfer_submission/; source snapshots saved.

**Transfer audit found a material prior-contract mismatch.** Supplied
pool_lsid/pool_lpmid arrays are already ln(1+counts), as documented in
scripts/b2_poolpop_ab.py. The recent component experiment builders applied
log1p again in their baseline and feature construction; scored .473 Engine1
uses supplied values directly. Do not treat the component gain as a gain
over that production comparator. Keep the original receipts intact.
`scripts/engine_residual_prior_probe.py` now tests the SAME192-tree model,
with unchanged trained feature transforms, on a native-prior baseline on the
now-OPENED600. Artifacts `engine_residual_confirmation_v1/production_prior_probe/`,
log `logs/engine_residual_prior_probe.log`. No refit or parameter sweep.
This is a post-confirmation transfer diagnostic, not another fresh panel.
Diagnostic gate now passes as recorded above; no scoring submission until
the remaining actual-pipeline/T4 contracts pass.

Public source audit confirms engine.py/fpnet.py byte-identical and public
pool_meta/fp_bits hashes identical to our pool. The actual .473 still differs
in full1 weights, fe_v4 rank score, cleaned/source-labelled library cache and
later stages. Receipt `transfer_audit/input_contract_audit.json`.

Frozen192-tree control passes independent600 confirmation: MRR
**.901531294 → .918364532**, delta **+.016833238**, paired95
**[+.007836027,+.026574397]**, scaffold95[+.007689963,+.026623911].
NP+.028587111/synthetic+.005079365,34up/9down,16 heads fixed/4 broken.
Zero candidate errors;2 unsupported identities retained,9 rejected views.
All600 now OPENED/registered (597 scaffold groups); never call them fresh
again. No fitting, kernel push or scoring slot in confirmation. Model/source
and104-input schema frozen; all613 SIDs held,557203 reference spectra excluded.

Proceeding under user authorization to actual .473-stack transfer/input audit,
offline/T4 parity and COMPLETE free commit. The source uses a related v1 engine
with extra feature families, a different FP bank and later stages; matching
feature names alone is insufficient. Component pass is NOT a measured .473
gain. Do not submit unless transfer contracts/runtime checks pass. Keep .473.

### Frozen confirmation design and execution record

User authorized the next steps: freeze selected control192-tree model, run the
unopened600 confirmation, then only on a pass proceed to actual .473-stack
transfer and offline/T4 validation before one scoring submission. No retuning.
Runner `scripts/engine_residual_confirmation.py` plus
`scripts/run_engine_residual_confirmation.py`; artifacts
`assets/b2_run/engine_residual_confirmation_v1/`; log
`logs/engine_residual_confirmation_v1.log`.

Model SHA56b0e26a... and104-input schema frozen. Static2048-bit prior extracted;
no query DreaMS encoder/fingerprint head is needed. On all400 OPENED dev
identities, extracted control has exact support decisions/per-identity MRR,
zero-residual no-op, max feature difference5.96e-8; MRR.927204545 reproduced.
Metadata checks exclude all registered opened keys/scaffolds, ranker train/dev
and fingerprint-head train/selection. Same reserved600 (300NP/300synthetic),
597 scaffold groups. Registry must mark all shared reservations OPENED before
spectra materialization. Primary paired identity bootstrap and additional
scaffold-cluster bootstrap both require lower95>0; NP delta>0/synthetic>=0.
Every failed/empty identity stays in the denominator. No fitting runs.

Component-only proxy; public-ranker/SSL overlap unknown, not full .473 CV.
If the gate fails, stop candidate without a slot. A component pass alone
does not authorize bypassing actual-stack feature/input/exclusion and T4
transfer checks. Keep .473 until returned scoring evidence.

## Completed card — candidate-aware trial CLOSED, 8 Nov

Both paired rankers are trained and development is COMPLETE. The DreaMS arm
fails versus its matched control. Dev400 MRR: incumbent **.915417396**,
engine-only/shared static candidate context **.927204545** (+.011787149,
15up/4down), engine+DreaMS **.923465278** (+.008047882,14up/4down).
DreaMS versus control **-.003739268**, NP-.010117424/synthetic+.002638889,
5up/6down. Control versus incumbent NP+.022115965/synthetic+.001458333.
These are fitting/selection outcomes, not independent confirmation or .473 CV.

Fixed control192 trees /DreaMS91;1,371 training groups /23,622 rows from1,500
identities. Frozen encoder and fingerprint head. Each split has one unsupported
identity with baseline fallback; zero candidate-feature errors. Dev395 exact
recomputations /5 aligned to original saved lists, zero missing candidates.
Final400 baseline lists/order/spellings exact; model reload/per-query MRR,
source/checkpoint hashes, sparse-slot reward and population audits pass.

**Do not open confirmation for the failed DreaMS arm.** All600 remain
RESERVED/unopened. No push/slot. Preserve refresh v2 / **.473**.
**Next proposed:** independently confirm the frozen192-tree engine-only
control against the incumbent under a separate predeclared design. Its dev
gain supports that hypothesis, not deployment. The untouched600 reservation
can be considered without retuning; paired lower95>0 and cohort-safe gains
would be required. No confirmation follow-up started. Even a pass requires
separate actual-stack transfer/input/exclusion audit and T4 validation.

### Frozen paired-trial design and execution record

User selected paired engine-only versus engine+DreaMS fingerprint-feature
rankers. `scripts/dreams_candidate_ranker.py` plus
`scripts/run_dreams_candidate_ranker.py`; artifacts
`assets/b2_run/dreams_candidate_ranker_v1/`, log
`logs/dreams_candidate_ranker_v1.log`. See notes/DREAMS.md for the full design.

Positive-source audit leaves789 usable previously OPENED NP identities;
freeze750 NP/750 synthetic ranker training identities. All are key/scaffold
disjoint from frozen fingerprint-head training AND checkpoint selection;
do not train on its in-sample predictions. Reuse OPENED dev400 as fitting
only; confirm600 remain the original RESERVED/unopened identities. Independent
split and LightGBM init-score/residual-prediction contract checks pass.

Identical top25 candidates/engine evidence in both arms; treatment adds nine
fingerprint compatibility features. Fixed two7-leaf LambdaRank residual
models, <=400 trees, select whole-panel development MRR. Same-formula slots
only, baseline fallback for unsupported queries, no membership changes.
Gate: treatment improves incumbent AND matched control, NP>0/synthetic>=0
against each. Confirmation only after dev passes, frozen models/source,
bootstrap lower95>0 and cohort-safe gain against BOTH comparators.

Encoder/fingerprint head remain frozen. Component scope, unknown SSL/public
ranker overlap; not independent CV of .473. No push/scoring submission in
this trial. Preserve .473 until separate actual-stack transfer evidence.

Pre-fit engineering amendment: dev recomputation differed in three tail
positions on query13 (same25 metric identities, same leader/truth rank).
Preserve original frozen dev lists/order/spellings and join recomputed engine
features by metric key; missing candidates force BOTH arms to baseline.
Counts are reported. No model setting/population/training-feature change;
original source/hash and diagnostic retained. Neither ranker had been fitted
at this amendment; confirmation remained unopened through trial completion.

## Completed card — larger DreaMS trial CLOSED, 8 Nov 2026

User-authorized larger execution is COMPLETE. `scripts/dreams_rank.py` and
`scripts/run_dreams_rank.py`; artifacts `assets/b2_run/dreams_rank_v1/`, log
`logs/dreams_rank_v1.log`. Full results/design in [notes/DREAMS.md](../notes/DREAMS.md).

Frozen SSL encoder, new 512-hidden/2048-bit fingerprint head; 13,800 training
identities (1,800 NP /12,000 synthetic), development400 and reserved
confirmation600 balanced by cohort. All prior registered keys/scaffolds
excluded; scaffold partitions2–4/1/0. Supported training13,784; all400 dev
retained with one unsupported query falling back to baseline. Twenty epochs,
selected10; matched supported balanced dev BCE .072770 versus prior .079761.
Reload parity exact. No backbone fine-tuning.

**Development gate FAILED.** Standalone head MRR .333695 beats prior .193664,
but every nonzero fusion weight .05/.1/.25/.5/1 loses against the matched
engine. Control .915417396; .05 arm .915409226 (delta-.000008170,1up/2down),
.25 arm .911465359 (delta-.003952038,2up/9down). No positive cohort-safe arm.
Zero candidate-scoring errors; weight-zero order and membership exact.
The pre-inference SID-join assertion caught an inner-join bug; left-join
correction and source hashes retained as an engineering amendment, with no
change to populations/model/policy or prior candidate outcomes.

**Do not open confirmation for this failed configuration.** All600 remain
RESERVED/unopened; train/dev are registered OPENED. No kernel push or scoring
submission. Preserve refresh v2 / **0.473**, top25 scope and tail .75.
This rejects the tested fingerprint-head/simple-fusion configuration; it
is not evidence against every DreaMS objective. Do not continue scalar-weight
tuning on these development identities. A candidate-aware ranking objective
would be a new hypothesis requiring a new frozen design, not an automatic
continuation of this trial.

Scope remains component-only: FPNet-held matched engine proxy, all held/NP
SID aliases hidden from reference/analog search. SSL/public-ranker overlap
unknown; existing late neural heads may overlap these broader keys. These
numbers are not independent validation of the scored .473 pipeline.
Portable encoder passes local CPU/GPU parity; Kaggle/T4 remains untested.

## Review 8 Nov 2026 — FIORA transfer result

**Head-only result COMPLETE — API verified8Nov09:38:15 UTC:**
`casmi26-fiora-head-only-025` **v1**, ref **58112206**, public **0.473**.
Matches the **0.473** refresh v2 control at displayed precision; +0.001 versus
full-FIORA0.472 (ref58099256). No measured improvement over the control.
Retain **refresh v2 /0.473**, top25 neural scope and tail weight0.75.
The head-only ablation recovers the displayed loss when tail reordering is
removed, supporting preservation of the existing tail order; aggregate scores
do not identify affected hidden queries or establish statistical significance.

The fixed0.25 FIORA transfer trial is closed: component/proxy gains did not
establish a leaderboard improvement. Fresh200 strict gate had failed (CI
[0,+.0075], NP0); all200 remain OPENED. T4/control/local parity and valid400-row
checks passed before the one submission. API total_bytes567505; hidden runtime
and private score unavailable. Do not resubmit v1 or full-FIORAv3. No new
training or scoring submission initiated by this result update.

**API result verified — 8 Nov 2026, 02:02 UTC:** FIORA v3 ref **58099256**
is **COMPLETE, public0.472**, down **0.001** versus the **0.473** control.
The listing records567505 bytes; hidden runtime is not exposed. The fixed positive-only,
same-formula weight0.25 transfer did not improve the full scored pipeline.
Retain **refresh v2 / 0.473**, top25 neural scope and final-tail weight0.75.
Do not resubmit FIORA v3. Hidden runtime remains unknown.

The engine-only component confirmation gain (+0.007870) did not transfer to
the scored stack. Exact local/T4 parity establishes implementation consistency,
not ranking benefit. The cause of the regression is not established; the
reported drop alone does not identify affected queries or statistical significance.

**Diagnosis executed; followup authorized and preparing.** Fixed0.25 on1000
opened, FIORA-training-scaffold-excluded identities gives+.001146 on the smaller
late-neural proxy; not full scored-stack CV. Head-only+.001000 (NP0), tail-only
+.000229; no hidden failure cause established. Freeze head-only at0.25: move
the proposed leader first, preserve every other candidate's relative order.
Portable parity passes2185 nonempty cases. Fresh200 reserved (30NP/170synthetic),
all registered key/scaffold and neural training/selection exclusions enforced.
Only39 untouched NP identities remain after genuine library-availability
filtering; low NP power is explicit. Fresh confirmation completed415 cases:
**.473396->.476729 (+.003333), CI[0,+.0075], NP0,3up/0down,0errors**.
Strict gate FAILS; all200 now OPENED/registered. No new training or retuning.
User-requested exploratory A/B **casmi26-fiora-head-only-025 v1 COMPLETE**,
verified and **SUBMITTED ONCE8Nov02:40:35UTC, ref58112206**. Initial API check was PENDING; final API check09:38:15UTC8Nov
returned COMPLETE/public0.473, matching control at displayed precision. Both neural models0failures, FIORA11scored/
0failures; restriction removes10 tail-only smoke reorders. Exact original
.473 control and local/T4 final/proposal parity,400-row validation pass.
Existing aged dataset reused; T4 new-layer stress projects609s per400x25,
not hidden runtime. Ledger/receipts saved. Do not submit v1 again. Result: no measured gain over.473; close this fixed-model A/B and retain
the original control. Do not resubmit either FIORA variant.
See notes/FIORA.md.

## Historical execution notes — 7 Nov 2026

Integration and submission below are complete. Pending/waiting statements
record their status at that time, not current work.

**Integration/submission authorized and executing:** portable fiora_runtime.py,
source-pinned builder build_fiora_kernel.py, operations fiora_submission.py.
Reference parity4.49e-8, CPU/GPU7.41e-8, exact actual-pipeline weight0 no-op,
offline exact CSV and fixed membership pass. Private kernel
casmi26-fiora-positive-025 **free v3 pushed** after user canceled queued v2,
identical scoring source, not yet scored. Compact offline
pack needs a new private dataset because Kaggle rejects source>=1MB; dataset
casmi26-fiora-positive-v1 v1 READY observed15:56:50 UTC, earliest scoring
16:56:51 UTC (7 Nov). All69 files listed. Wait for COMPLETE free v3, inspect
health/reports/runtime, verify downloaded T4 result locally, then submit once
after the age gate. Dataset age and duplicate intent guards are enforced in code.
See notes/FIORA.md integration section. Keep.473 until actual API score returns.

**V3 COMPLETE/verified16:43 UTC:** FIORA11 active smoke molecules,10 tail
reorders,0 leaders changed,0 failures. T4 new-layer25-candidate stress projects
498s per400x25. Exact pre-FIORA.473 control CSV and exact local/T4 final CSV
parity pass;400-row validation passes. One-shot authorized submit is waiting
for16:56:51 UTC dataset-age gate. No scoring slot spent yet.

**Larger training and component confirmation COMPLETE (7 Nov).**
`scripts/fiora_train.py`; frozen design in `assets/b2_run/fiora_train_v1/`.
10,000 training identities (8k tims/2k public proxy),200 opened development,
600 fresh reserved confirmation (300each). All metric/scaffold disjoint;
NP250 scaffolds excluded from training. Evaluation is FPNet-held, without
requiring existing neural hold intersection: this is a scratch component /
engine-only benchmark, not full .473 CV.20,235 train/dev spectra; confirmation
not materialized. Model4layers/hidden96, random init, max30epochs/patience6,
dev identity-macro KL checkpoint selection. Matching strict20ppm, positive
single-energy only. Quarantine5 source IDs/10 metric keys whose broader
pool lookup conflicts with pinned metric mapping. See notes/FIORA.md and
frozen design.30epochs completed; best epoch29, dev KL1.003689.19,493
training spectra/9,919 usable identities,196 dev identities have finite KL;
all200 dev and600 confirmation identities retained in ranking. Dev selects
weight.25, MRR.921260->.922349 (+.001089). Frozen600 confirmation PASSES:
**.939658->.947528 (+.007870), CI[+.003842,+.012699]**; NP+.011407,
synthetic+.004333,20up/1down,6 corrected heads/0 broken. Zero scoring failures.
All600 confirmation identities now OPENED and registered in validation_usage;
never reuse as fresh. Actual scored control remains.473; no push or slot.

**Historical next step (completed):** portable FIORA integration on scored refresh v2's actual
final candidate list, fixed positive-only conditioning and weight.25, same-formula
competition. Establish exact weight0 no-op, candidate/metric-key preservation,
unsupported-input fallback, local/offline prediction parity and full T4 runtime.
Then a COMPLETE free commit and one scored transfer A/B under submission rules.
The component result uses engine-only candidates and a public ranker of unknown
training overlap; it is not full-stack CV and its high absolute MRR is not a
hidden-test prediction. Do not change model/weight based on the now-opened600.

Rechecked the verifier's frozen selection, confirmation receipt and gate:
delta +.000833, CI [-.001111,+.003056], NP delta0. Closing it without deployment
was correct. Keep scored refresh v2 **.473**, top25 scope and tail weight .75.
Historical milestone tables below are an archive, not pending work.

**FIORA compatibility and scratch training pilot completed.** Runner
`scripts/fiora_pilot.py`, report [notes/FIORA.md](../notes/FIORA.md), artifacts
`assets/b2_run/fiora_pilot/`. Source pinned to
`e19ef82c9a6cb9dbac92bce23e914008f1aeb44e`; separate `.venv-fiora` package
overlay inherits existing CUDA torch and pinned RDKit without modifying them.
Public10 example parity minimum sqrt cosine .999999999999964, local GPU
inference ~43.9 candidates/s; this is not T4/full-pipeline throughput.

Corrections to the next card:

- Current backbone exclusions plus opened keys/scaffolds leave only **42 fresh
  NP-proxy identities /42 scaffolds**, and 2,418 synthetic identities. Do not
  keep carving confirmation panels from this depleted intersection. This audit
  counted metadata only; no fresh query outcomes were opened.
- Released weights are HCD-only. Reject unsupported adducts before encoding;
  use explicit timsTOF conditioning for scratch training. Official CE values
  are arrays; first smoke accepts single-energy eV only, no stepped averaging.
- Upstream matching uses fractional ppm and a .01Da minimum floor. Our smoke
  overrides matching to strict20ppm in its launcher, keeping source unchanged.
  Negative-mode fragment mass/matching needs its own audit; train positive only.
- Weight-free depth1 oracle coverage on opened32 identities per cohort explains
  mean .420 NP / .362 synthetic nonprecursor intensity at strict20ppm. This is
  representability, not prediction quality. Pretrained identity overlap remains
  unresolved; no public warm-start used.

Actual smoke: random initialization, 3 graph layers, hidden64, 2 epochs,
32train/16val previously OPENED, mutually scaffold-disjoint identities;
62/30 positive single-energy timsTOF spectra, no dropped rows. Validation KL
4.641832 ->4.147891 ->3.763273; checkpoint reload produces finite predictions.
This is an engineering check, not independent ranking evidence. No slot/push.

**Next gate before larger adaptation:** freeze a new component evaluation and
cross-fitting design. A standalone scratch FIORA benchmark can use a broader
population than the intersection of every existing backbone's excluded fold;
full-stack integration still needs query-excluded candidates and matching neural
evidence. Reserve fresh metric keys/scaffolds outside validation_usage.json,
exclude their aliases from new-model training/selection and retrieval, and state
which frozen components have unknown overlap. Use opened development identities
for same-formula discrimination. Freeze ranking integration before confirmation;
require NP improvement and cohort protection before a slot. Resolve pretrained
overlap before warm-start, and audit negative masses before adding negative mode.
The larger execution above now supersedes this earlier proposed gate and all
older statements that training/confirmation have not started.

## Review 6 Nov 2026 — takes precedence over older milestones below

Objective: win, which requires a measured advantage above the public recipe band.
Live API snapshot: 4,832 teams, top 0.536, 503 tied at 0.480. The original helper
incorrectly used top 10/20/30 percent as medal ranks. Fixed against Kaggle's
official progression rules: public gold rank 19 / score 0.486, silver rank 241 /
0.480, bronze rank 483 / 0.480. These are public snapshot estimates; actual
medals use final private standings and ties may span a cutoff.
**0.332 own engine and 0.473 refreshed fork** confirmed from submissions API
(ref 58046593, +0.008 vs previous 0.465). See notes/lb/.

**Audit before M3b:**

- `foldsafe_kit/spec_meta.parquet` has **lib=0 for every spectrum**, explicitly a
  training-only placeholder in its provenance. The engine uses lib for NP analog
  features AND representative selection. Our assembler inherited that placeholder.
- That kit stores RAW peaks; the reference engine builder cleans at floor 0.001,
  caps 512 peaks, removes peaks above precursor+2, and normalizes intensity.
  Restoring the reference contract is a controlled A/B, not an assumed gain.
- `key2sid = dict(zip(...))` loses aliases. Fourteen of the 250 anchor identities
  have 2–3 structure IDs. Evaluation must mask **all** SIDs sharing the metric key.
  Past "hide-all" numbers are historical development results, not clean gates.
- The simulator experiment saved raw ranker+prior although the deployed popularity
  rule uses z(ranker)+prior. Repair the experiment before interpreting fusion.
- Actual pool bit count is 10,226; the engine exposes 94 features, the checkpoint
  consumes 88. The older 6,930-bit description is not this deployed artifact.
- S0 applies the measured precursor shift; `b2_engine_rank.spectra_and_target`
  currently takes an unshifted median neutral mass. Do not describe the B2 path
  as shifted. Audit candidate-window recall and adduct-level mass consistency
  before treating recentering as an accuracy gain (it changes mass features too).

### Revised order and gates

1. **M2d cache-contract repair (now).** Compare shipped raw/zero-lib cache,
   restored metadata only, and reference-cleaned cache. Same models, pool,
   popularity mu=0.15, queries, and metric-identity exclusion in every arm.
   Distinguish leave-one-identity-out fitting from strict panel holdout: the
   latter hides all 250 metric identities simultaneously (`--panel`). Never
   call the former a full structure-disjoint panel evaluation.
   Save per-molecule RR, candidate recall, fix/demotion counts, paired bootstrap
   intervals, and runtime. Repeat a winning arm on single-spectrum queries;
   distinguish broad gains from a few anchor-specific moves. Do not bundle a
   new ranker or retuned prior into this comparison.
2. **Public-base refresh (this week).** Archive current top public notebooks and
   true dependencies. Free commit run first; do not equate card titles with
   returned scores. The 0.480 family adds neural/fragment/document-prior layers
   absent from our engine. Audit training-code provenance for prize eligibility.
3. **M3b learned reranker.** First establish an independent structure-disjoint
   evaluation population and checkpoint provenance. Hide all metric aliases
   from direct AND analog search. Include known-library, in-pool hidden-library,
   and pool-absent generation regimes; report them separately. Group all query
   views by metric identity, and use scaffold splits as a stress test. The 250
   panel remains a fitting/regression anchor; never claim tuning on it is
   independent validation. Cache features incrementally before fitting.
4. **One change per ranker ablation.** Start from deployed score+popularity and
   simulator coverage/mean/max features; compare against a no-simulator retrain.
   Keep full mass-window candidate groups when feasible. Treat truncation 25
   versus 30 as an ablation; neither is exact MRR optimization. Do not inherit
   a web-search 1:100 hard/random ratio as a chemical-isomer rule. Structure-
   balanced query sampling and logQ sampled-softmax correction are distinct;
   do not apply inverse-frequency weights without a measured imbalance problem.
5. **Recall and diversity next.** Measure truth-in-pool/window/shortlist and rank
   error separately. Add gated PubChem or a distinct scoring channel where the
   measured bottleneck justifies it. Tail-only generated candidates remain
   eligible. Avoid large unfiltered pool additions and weak-family blending.

### Submission decision

For a cache repair, gate on a paired improvement over the **correctly excluded**
shipped baseline with no unexplained coverage/runtime regression, plus a harder
query check. For a learned ranker, require an independent held-out gain, not just
the obsolete 0.967 fitted number. If the gate fails, record the result and do not
spend a slot. If it passes, build a dedicated notebook version, write the full
description, validate local/deployment parity, wait for any new dataset version
to age at least an hour, inspect a COMPLETE free commit run, then submit once
and log the actual API-returned score. The user authorized this conditional
experiment-and-submission sequence on 6 Nov.

Research correction: LightGBM's own documentation recommends testing truncation
slightly ABOVE NDCG's cutoff; binary labels 0/1 have gains 0/1 even under the
default gain mapping. Changing 30 to 25 is not a justified "metric fix".
Source: https://lightgbm.readthedocs.io/en/latest/Parameters.html#lambdarank_truncation_level
Medal rules: https://www.kaggle.com/progression/competitions

No list-length experiment is prioritized: with valid unique candidates, filling
unused tail slots cannot reduce MRR. Confidence should control promotion and
compute allocation, not discard free candidate slots.

Calendar and effort limits: finish M2d and the public-source audit on 6–8 Nov;
spend 9–16 Nov on feature-cache generation, checkpoint provenance, and one
cross-validated ranker family; 17–23 Nov on the measured recall bottleneck and
gated PubChem; 24–30 Nov on the strongest remaining decorrelated channel only
if earlier gains transfer to LB. Keep 1–7 Dec for reproducibility, runtime,
and final-pick preparation; 8–14 Dec for selection and verified refinements.
Do not keep rebuilding the public stack below a moving band without checking
the current stronger baseline. Preserve the existing 0.465 scored prediction
while making that refresh decision.

**M2d result (6 Nov, closed without a slot):** alias-safe leave-one-identity-out
MRR shipped 0.963222, metadata 0.960286, cleaned+metadata 0.952280. Strict
whole-panel MRR shipped 0.952933, metadata 0.951210. Neither candidate
establishes a paired gain; preserve the shipped cache for the deployed model.
Evaluation defects are fixed for future experiments. Full numbers and confidence
intervals: notes/RANKERS.md, M2d section. No new kernel was pushed or submitted.

**Next experiment card: M3b pilot, after checkpoint provenance is resolved.**
Use the existing explicitly fold-safe checkpoint to build features on a modest
structure-balanced training sample; reserve a separate sample from its excluded
identity fold plus the NP panel for evaluation. Remove validation identities from
the reference library used to generate both training and validation features,
then additionally hide each training query's own identity. Test a control ranker
with existing features against the same ranker with popularity + simulator scores
and explicit missing-score/coverage features. Keep views of one metric identity
in one split. Compare both arms under the same backbone, candidates and budgets;
then separately verify any transfer to the deployment bank. Retain zero-candidate
queries in the evaluation denominator, dedup metric identities before scoring,
and report candidate/shortlist recall plus MRR@25 per regime. Full-candidate
groups are preferred over importing a 1:100 negative-sampling ratio. The control
must reproduce the baseline before a simulator gain can justify a slot.

**M3b execution started 6 Nov:** `scripts/m3b_pilot.py`; artifacts in
`assets/b2_run/m3b_pilot/`, logs `logs/m3b_*.log`. Checkpoint SHA-256 matches
its published manifest; all 952 selected query spellings match our pinned metric
keys. Head train/dev/test = 400/100/200 identities, all from FPNet's excluded
fold, with scaffold-disjoint head splits. NP panel = 250 familiar development
identities. Library exclusion covers all 55,031 hold+NP identities / 557,203
spectra. 2,063 query cases span hidden-library full views, truth-removed
single-view generation, and other-source known-library controls. All head arms
share the same backbone, candidate groups and feature budget. Frozen public
ranker is an operational comparator; its own fold safety is not established.
Simulator checkpoint molecule overlap is also not established, and is disclosed.
Fixed arms: 88-feature control, control+popularity, control+popularity+ICE/GLA;
dev-only early stopping, test opened once, identity-cluster paired bootstrap.

Public refresh: all eight dependency listings accessible. Source-pinned builder
`scripts/build_refresh_kernel.py` adds an immediate full fallback and isolated
work directory, preserving ranking logic. Free commit v1 pushed as
`ravi11dec1990/casmi26-evidence-gap-refresh`; no scoring slot spent at push.
The source recipe's visible commit is a 12-molecule smoke, not a full rerun.

**M3b result (6 Nov): FAILED local gate, no own-model slot.** Test identity-macro
MRR operational baseline 0.485813, control 0.483076, popularity 0.487723,
popularity+simulators 0.482579. Paired simulator deltas vs control and baseline
are -0.000497 / -0.003234; both bootstrap intervals cross zero. The familiar NP
generation gain does not transfer to the independent aggregate. Full detail in
notes/RANKERS.md; frozen models/manifests and per-query results are retained.
Current test is now opened: further tuning must use a fresh confirmation set.

Public refresh v1 hit an operational path mismatch: absolute simulator work
directories versus relative health-audit paths after ROOT isolation. Simulators
themselves completed, but no slot was spent on the errored run. Added directory
links and tested absolute-write/relative-read compatibility; free v2 pushed.
V2 subsequently **COMPLETE**: all engine stages healthy, both neural scorers
ran, zero neural input failures, final 400-row CSV validated. Source visible
smoke covers 12 molecules; no full hidden score is inferred from it. At the
user's explicit instruction, submitted **v2 for scoring, ref 58046593**, API
status subsequently **COMPLETE, public 0.473** (API verified 6 Nov), new account
best, +0.008 vs 0.465. Four submissions remained at submission. Ledger and
receipt updated; hidden runtime unavailable in listing. This scored version is
the new public-base control; do not confuse its score with the 0.480 title band.

**M4 precursor diagnostic (6 Nov):** `scripts/m4_pclite_coverage.py` checks the
public CC0 PubChemLite tail using only verified metadata/masses. In forced
main-pool-truth-removal development cases, external truth coverage is 32% for
the opened public-NP proxy test, 0% synthetic, and 96.8% on the familiar NP panel;
about 22 non-pool window candidates per NP-proxy query. This is a catalogue
coverage diagnostic, not a ranking/LB gain or hidden-test recall estimate.
Canonicalized all 21,931 scoped candidate SMILES with pinned RDKit: 913 source
keys differ from metric keys, zero failures. Thus never merge on the supplied
keys without metric canonicalization. Precomputed fingerprints are 6,930-bit,
incompatible with our 10,226-bit model: do not feed them into that bank.
Artifacts `assets/b2_run/m4_pclite/`. Next candidate-channel work should use a
fresh confirmation population and gates/popularity; no unfiltered isomer-padding
submission follows from these coverage numbers.

### Next experiment after the 0.473 result: mass-aware final reranking

Use the scored refresh v2 as the fixed deployment control. Test only a late
mass-confidence penalty, with the same models, pool, priors and candidate set.
Compute robust neutral mass from the incoming spectra/adducts; compare candidate
exact mass to the measured NP error center (approximately -1.54 ppm in
exact-minus-observed coordinates). Start with a soft penalty outside the
calibrated high-probability band on ranks 2–25, preserving rank 1. Do not widen
the retrieval window or bundle new NP-prior weights into the same experiment.

Fit any penalty scale on development data only. Confirm with a fresh sample
of FPNet-excluded identities/scaffolds, outside the opened M3b population;
report NP-proxy and tims-synthetic changes separately, truth false-penalty
rates, and high-confidence library-match regressions. The fold-safe local
candidate harness is a proxy, not an independent CV score for the full public
0.473 model stack. Require a positive local gate, then a COMPLETE free commit
and one scored A/B to test transfer onto the actual strong base.

Only after the tail-only test consider tightly gated leader changes based on
large mass inconsistency and weak library evidence. The 0.473 pipeline already
contains gated PubChem, so the PubChemLite coverage gain measured against the
older static pool is not evidence of added recall over 0.473. Candidate-channel
work must first identify genuinely missing identities in the stronger stack.

**Mass-tail development result (6 Nov): no positive gate; no slot.**
Implemented `scripts/mass_rerank.py` and `scripts/mass_prior_ab.py`. Adduct-aware
neutral masses include charged/dimer ions; the -1.54 ppm policy applies only to
timsTOF, with a spectrum-disagreement guard. Rank 1, candidate membership and
models remain fixed. Sweep weights 0, .01, .025, .05, .10, .15 on the existing
100-identity development split plus the familiar 250 NP fitting identities;
the opened M3b test is excluded. Across 727 cases / 350 identities, every arm
has identity-macro MRR **0.465048**, delta exactly zero. At weight .15, 144 lists
change but no truth moves; 600 cases have usable timsTOF masses. Non-tims
NP-proxy cases are inactive controls. Truth lies outside the free band in 8%
of mass-eligible cases, cautioning against an ungated stronger penalty.

Selection freezes weight zero (`assets/b2_run/mass_prior/selection.json`).
Fresh confirmation, deployment build, free commit and scoring submission were
not started because development yielded no candidate. This is a null result
on the engine+popularity proxy, **not** a measured null result on the complete
0.473 neural stack. Before another late-stage ranking trial, build a local
proxy that includes its late neural scoring and verify query exclusion from
the neural training split, using validation checkpoints where available.
Do not use full-refit neural weights on training molecules and call that
independent CV. Keep scored refresh v2 / 0.473 as the deployment control.

**Late-neural validation proxy COMPLETE (6 Nov).**
`scripts/neural_validation_proxy.py`; artifacts `assets/b2_run/neural_proxy/`.
Published v1/long holdout checkpoints verified by SHA and checkpoint stage;
the long-prep molecule table exactly matches v1's 273,833 key/split assignments.
Reproduced the 27,383-molecule neural holdout and excluded its 1,000
checkpoint-selection identities. Frozen fresh dev/confirmation = 100/200
identities, balanced tims-synthetic/public-NP-proxy, intersected with FPNet's
excluded fold. Both splits exclude all previous M3b keys/scaffolds and have
disjoint scaffold groups from each other. Neural training itself is molecular,
not scaffold-disjoint. All selected query spellings match pinned metric keys.

Generated 678 cases / 15,734 metric-deduplicated candidate rows; one empty
case remains in evaluation. The exact source neural scorer processes both
holdout models, then the exact CUSTOM and final-layer functions apply the
frozen consensus/ensemble/documentation weights. Four short single-spectrum
cases retain the source's baseline fallback; 673 nonempty cases use both neural
models. Mean-embedding parity on three multi-spectrum development cases per
model passes (max absolute difference 1.43e-6). Final-layer candidate membership
and CUSTOM leaders are preserved.

Development only: 100 identities / 227 cases, identity-macro MRR engine+pop
**0.471199**, v1 CUSTOM **0.473500**, dual neural + documentation **0.475652**.
Paired late-stage delta **+0.004454**, descriptive identity-bootstrap 95%
interval [+0.000563, +0.009402], 7 improved / 1 worsened identities. Per-regime
MRR/recall tables are saved in `development_summary.csv`. These values are local
proxy diagnostics, not estimates of hidden-test MRR or the scored 0.473 model.
The candidate generator still omits the refreshed second engine, gated PubChem,
simulators, physical leader check and outsider fill; public ranker overlap is
unknown. At proxy completion no weights were fitted, no scoring slot used,
and 200 confirmation identities remained unopened. They were subsequently
opened for the frozen reranking trial below and are no longer fresh.

**Late reranking trials CLOSED (6 Nov), no slot.**

- `scripts/neural_mass_ab.py`: fixed standalone mass penalty on the neural+doc
  final lists, weights 0/.01/.025/.05/.10/.15. All development deltas are exactly
  zero (100 identities / 227 cases, baseline .475652). Strongest arm changes 58
  lists. Of 100 mass-eligible cases, 45 already have truth first, 48 lack truth,
  and 7 have truth in the tail. Six of those seven have only same-formula
  candidates ahead; the other is rank 2 behind the protected leader. Freeze
  mass weight zero. No confirmation was opened for this null trial.
- `scripts/neural_tail_ab.py`: final tail neural RRF weight only, grid
  0/.25/.5/.75/1/1.5, leader/candidates/priors/original CUSTOM consensus fixed.
  The .75 control exactly reproduces the existing proxy. Development chooses
  1.5: .475652 -> .476654 (+.001002), 6 improved / 3 worsened identities,
  nonnegative chemistry-cohort and high-library deltas. Freeze before opening
  the 200-identity / 451-case confirmation population. Confirmation FAILS:
  .497610 -> .497242 (**-.000367**), 95% identity-bootstrap
  [-.002285, +.001782], 6 improved / 12 worsened. NP-proxy delta -.000770,
  synthetic +.000036. Preserve deployed final-tail weight .75.

Artifacts: `assets/b2_run/neural_mass_ab/` and `neural_tail_ab/`; shared
`neural_proxy/confirmation_usage.json` marks the reserved set OPENED. Both
trial scripts refuse another confirmation use. No new kernel push or scoring
submission; best scored control remains .473. Future tuning may use these
opened cases as development, but a new claim needs fresh confirmation keys
and scaffold groups, with the same checkpoint/library exclusion audit.

**Exploratory scoring A/B explicitly authorized after the null trials (6 Nov).**
The user requested submission despite local confirmation failure. Builder
`scripts/build_neural_tail_kernel.py` pins the scored .473 notebook SHA and
changes only the final tail neural RRF weight .75 -> 1.5. Original CUSTOM,
leaders, models, priors, candidates and all eight datasets stay fixed; no mass
overlay. Full write-up discloses the failed local gate. Dedicated kernel
`ravi11dec1990/casmi26-neural-tail-1-50-a-b` v1 COMPLETE. Verified downloaded
400-row CSV (mean1.72 candidates, source 12-query visible smoke), both neural
scorers with zero input failures, final weight1.5 and preserved leaders.
At the user's instruction, **submitted once 6 Nov, ref58062768**. API verified
7 Nov: COMPLETE, **public 0.473**, unchanged at displayed precision versus
the .75 control (ref58046593). Private score remains unexposed. Both list
567,505 output bytes; equal byte counts are expected for a candidate-order
change and do not prove identical predictions. Receipt and notes/cv_lb.csv
updated. No measured leaderboard gain; preserve the .75 control and stop
this scalar tail-weight branch. Do not resubmit this version. This is an
authorized transfer test on the full stack, not a claim that the local gate
passed. Receipts/logs: `assets/b2_run/neural_tail_submission/`.

### Error-funnel audit — 7 Nov, next-work decision

`scripts/audit_candidate_errors.py`; `assets/b2_run/error_audit/`. Reused only
the now-opened 300 neural-proxy identities / 678 cases. Canonicalized all
36,271 unique full-candidate spellings under pinned RDKit: zero changes to
stored candidate metric identities. All empty/fallback cases remain counted.
Full-cache reproduction matches rankings, mass errors, buckets and head
counterfactuals. This is development diagnosis, not new validation.

| Cohort / regime | Cases | Full-candidate recall | Final-list recall | Top1 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| public NP proxy, in pool / library hidden | 150 | .9667 | .9333 | .7400 | .79550 |
| tims synthetic, in pool / library hidden | 150 | 1.0000 | .9933 | .9267 | .95373 |
| public NP proxy, truth removed from pool | 150 | .0667 | .0533 | .0133 | .02165 |
| tims synthetic, truth removed from pool | 150 | .0333 | .0333 | .0067 | .01667 |

NP in-pool errors: 5 missing full candidates, 5 shortlist losses, 29 present
but below the wrong leader (25 same-formula leaders). Ranking accounts for
67.4% of this regime's MRR loss. Synthetic in-pool: 1 shortlist loss and 10
present-but-misranked truths. All five NP full-candidate misses are in the
catalogue, with mass errors +497/+621/-32950/+2827/+1137 ppm; inspect rounded
or inconsistent query metadata, not catalogue expansion or ppm widening.
The cached engine target_mass FEATURE is divided by 1000; the audit rebuilds
the actual target from raw precursors/adducts before computing ppm.

Unconditional ensemble-neural leader promotion fixes 7 / breaks 55 correct
NP in-pool heads, delta MRR -.1600. Requiring both neural heads to agree still
fixes 4 / breaks 13; the existing weak-library gate adds no protection there.
Do not deploy a simple neural argmax/consensus promotion rule. These are
fixed diagnostic counterfactuals on opened labels, not a gate search.

**Next experiment card: neural shortlist recovery, leader fixed.** Score the
engine's existing top60 metric identities with BOTH holdout neural models;
current late-neural scope is top25. Four of the five NP in-pool shortlist
losses are already in top60; the fifth has raw rank83. Keep models, pool,
priors, .75 tail weight, .5/.5 neural ensemble and the existing leader fixed.
Let the additional candidates compete only for tail slots, then dedup to25;
no truth injection, no unfiltered catalogue additions. This is a measured
opportunity, not an established gain. Use the opened population to develop
the implementation, then freeze it and evaluate on new checkpoint-excluded
identities AND scaffold groups outside all previously used populations.
Require positive paired confirmation and cohort protection before a slot.
Any deployment must compute candidates on the incoming hidden test and
explicitly identify how it extends the full .473 recipe's existing outsider
channel; proxy recovery alone is not proof of added full-stack coverage.

**Top60 execution CLOSED, development gate failed.** The user clarified
"train both" as scoring with both existing checkpoints. No training ran.
`scripts/prepare_neural_top60.py` preserves the previous top25 and makes
32,639 scoring rows (16,905 added). `scripts/neural_top60_ab.py` runs the
published scorer with both audited holdout checkpoints, then the exact source
final-layer function at .75/.5 ensemble/documentation settings, locking the
existing leader and allowing top60 candidates to compete for 24 tail slots.
Overlapping scores match the old runs within 1.91e-6 in BOTH models. Same four
minimum-peak fallbacks retained; the empty case stays in the denominator.

Opened-development results: 300 identities / 678 cases, identity-macro MRR
**.490290 -> .489417 (delta -.000874)**, 2 improved / 13 worsened identities.
NP-proxy cohort delta -.000019, synthetic -.001729. In-pool NP MRR
.795501 -> .795119; synthetic .953730 -> .950273. Recovered one previously
unlisted truth but lost one listed truth. No leader changed. This single
fixed expansion failed the gate; no fresh confirmation population was drawn,
no kernel pushed, no scoring slot spent. Preserve the top25 neural scope and
scored .473 control. Artifacts `assets/b2_run/neural_top60/`; logs
`logs/neural_top60_*.log`. Do not describe scoring as training or these opened
development results as independent confirmation.

### Conservative same-formula leader verifier — completed below

Proposed 7 Nov after closing mass, tail-weight and top60 branches. Return to
the margin track's learned-scoring work, targeting a measured failure: 25 of
29 NP in-pool listed-truth leader errors are same-formula. This is a hypothesis
for a new experiment, not evidence that a learned verifier will improve LB.
Keep scored .473, top25 scope and .75 tail weight as the control.

1. **Full-stack feature contract before training.** Identify leader/challenger
   evidence actually exportable by the scored .473 pipeline. Require a no-op
   verifier to reproduce its answers exactly. Train only on features that can
   be computed there at hidden rerun; avoid a v3-only model with no deployment
   mapping. Existing v1/long models remain frozen. Do not represent the smaller
   neural proxy as independent validation of the entire scored stack.
2. **Train a small abstaining leader verifier, not another global ranker.**
   Compare the incumbent with same-formula challengers already in its top25.
   Learn whether a promotion has positive expected reciprocal-rank gain, using
   available candidate evidence and differences in scores/margins/coverage.
   Include correct-incumbent examples at their natural prevalence; preserve
   the incumbent whenever evidence is insufficient. Candidate membership,
   pool and tail policy remain fixed. The prior M3b full-ranker retrain failed;
   this needs a matched control and explicit false-promotion accounting, not
   another unqualified simulator/NN argmax vote.
3. **New train/dev/confirmation identities.** Audit available intersections
   of checkpoint-excluded identities and deployment-compatible features before
   choosing sample sizes. Split by metric identity and scaffold group, exclude
   all previously opened populations from fresh confirmation, and hide every
   query alias from direct/analog references. Keep NP-proxy, tims-synthetic,
   known-library and forced-pool-removal regimes separate. The 250 NP examples
   remain a familiar fitting/regression panel. Do not claim scaffold exclusion
   from backbone training unless its checkpoint provenance proves that.
4. **Gate, then one slot.** Calibrate abstention on dev only; freeze once.
   Require positive MRR delta with paired identity-bootstrap lower bound >0
   on untouched confirmation and protected cohort results. Report corrected
   wrong leaders, broken correct leaders and per-regime MRR. Then verify
   deployment parity, COMPLETE free commit, and one full-stack scoring A/B.
   A failed gate closes this candidate without a slot.

**Execution authorized and started 7 Nov.** Portable module
`scripts/leader_verifier.py`; orchestration `scripts/leader_verifier_experiment.py`;
artifacts `assets/b2_run/leader_verifier/`, logs `logs/leader_verifier_*.log`.
The original scored .473 v2 commit's real neural evidence provides all 27
features. No-op integration reproduces its 400-row CSV exactly; 205 active
same-formula pairs validate the interface. Library confidence is molecule
context, not a candidate-specific spectral match. v3-only and unmatched
simulator fields are excluded from this first model.

The remaining unused audited intersection has 292 NP-proxy and 3,100 tims
synthetic identities after prior keys/scaffolds are removed. Reuse the opened
300 identities for TRAINING only and add 400 fresh training identities; reserve
150 fresh dev and 300 untouched confirmation identities. Fresh NP counts
train/dev/confirm=100/50/100; synthetic=300/100/200. All fresh scaffold groups
are disjoint across splits and from earlier populations. The full library
exclusion remains the FPNet hold+NP identities, including every metric alias.

Design frozen before fresh development evaluation: fixed LightGBM regressors
(rank/context control versus all portable neural features), 120 rounds,
7 leaves, depth3, min leaf80, learning rate .03, L2=10. Equal total training
weight per metric identity, no positive-class oversampling. Target = exact
MRR gain from swapping the incumbent with a same-formula challenger; 30 actual
positive/negative/zero swaps reproduce the target exactly. Dev alone selects
an abstention threshold from the declared grid; a nonpositive or cohort-unsafe
candidate does not open confirmation. Fresh candidate generation is running;
the two neural backbones stay frozen. No scoring submission yet.

**Verifier execution CLOSED: trained, positive point estimate, confirmation
gate not passed.** Both fixed arms trained on 22,640 eligible challenger pairs
from 682 of the 700 training identities (18 have no eligible same-formula
comparison). Targets: 96 positive, 10,584 negative, 11,960 neutral swaps;
no positive-class oversampling. Rank/context control's best dev gain is zero.
Neural verifier at dev-selected threshold **.05** corrects 1 leader / breaks0,
dev macro MRR **.484106 -> .485773**, delta+.001667; no NP/known regression.
The model/threshold and SHA were frozen before opening confirmation once.

Fresh confirmation: 300 identities / 660 cases, macro MRR
**.496396 -> .497229**, delta **+.000833**, paired identity-bootstrap 95%
**[-.001111, +.003056]**. Two leaders corrected, one correct leader broken.
NP-proxy delta0, tims-synthetic+.001250, known-library delta0. This fails the
predeclared lower-bound>0 gate and gives no measured NP-proxy improvement.
Do not deploy or submit this candidate on this evidence. The original .473
control, top25 neural scope and .75 tail weight remain unchanged.

Fresh baseline computation retained 13 empty candidate cases and 6 expected
minimum-peak fallbacks; both frozen model scorers passed parity (max1.43e-6).
Portable-feature no-op and actual-swap reward checks passed. Native booster
files `rank_context.txt` and `neural_verifier.txt`, training pairs, selection,
frozen-candidate SHA, per-query confirmation and gate reports are retained.
All 850 fresh identities now have OPENED labels; the full training/development
union includes the previous 300. Shared `assets/b2_run/validation_usage.json`
lists every opened population for future exclusion. No kernel push or slot.

### Historical 7-Nov card — FIORA scoring model (transfer closed 8 Nov)

Research rechecked 7 Nov against the authors' repository and released model
configuration. After the verifier's confirmation result showed no NP-proxy
gain, prioritize a new learned scoring signal over further scalar/shortlist
variants. FIORA is the first untried architecture from our S3 research ladder;
use it to predict candidate spectra locally and compare with observed spectra.
Whether its scores complement the current stack remains an empirical question.

Primary implementation: https://github.com/BAMeScience/fiora
Training interface: https://github.com/BAMeScience/fiora/blob/main/fiora/cli/train.py
Released configuration: https://github.com/BAMeScience/fiora/blob/main/fiora/resources/models/fiora_OS_v1.0.0_params.json

1. Pin the code and isolate dependencies; reproduce a public example locally.
   Audit open-source checkpoint provenance and train-identity overlap. The
   paper's default NIST-containing training and open MSnLib models differ;
   do not assume identical weights or unrestricted source-data licensing.
   Public weights are an interface/reference test, not automatically a clean
   held-out evaluation backbone. Withdraw the earlier unverified ~64–65%
   MassSpecGym retrieval headline in our notes.
2. Audit timsTOF/energy/adduct support before training. The released OS v1
   configuration is HCD-only and lists protonated/deprotonated and radical
   modes. Do not relabel timsTOF as HCD. Define compatible conditioning and
   preprocessing, initially targeting [M+H]+/[M-H]-. Measure how much observed
   fragment intensity its local-cleavage representation can explain. Benchmark
   memory and throughput on the local16GB GPU before choosing full-run size.
3. Train a new, compact timsTOF-adapted FIORA model on properly excluded local
   competition training data. Retain the .473 pipeline's models/pool as control.
   Compare against the open checkpoint where provenance permits; warm-start
   only after checking checkpoint contamination and input-layer compatibility.
   Do not claim training new weights when merely running pretrained inference.
4. Set the new evaluation design BEFORE fitting. Shared validation_usage.json
   now lists every opened population. Audit remaining untouched NP identities
   under all relevant checkpoint exclusions; if that intersection is too small,
   define a new cross-fitting/backbone scheme rather than recycle opened
   confirmation. Report same-formula discrimination and NP/tims strata. Require
   accurate separation of a component benchmark from full-stack validation.
5. Evaluate frozen predicted-spectrum features against the same candidate lists
   and a matched no-FIORA baseline. Tune integration only on development, freeze,
   confirm once. Then benchmark internet-off T4 inference and use one scored
   A/B only if the local gate and runtime checks pass. Train only locally.

Fallback research branch if FIORA's representation/conditioning fails the
pilot: a DreaMS spectral encoder with a locally trained supervised candidate
or fingerprint head, after its own provenance/compatibility audit. DreaMS
spectral embeddings are not molecular-SMILES embeddings; a structure catalogue
cannot be embedded directly by that spectrum encoder without another model.
Large de novo systems and GLMR reproduction stay behind a bounded new-scorer
pilot. This is the next proposed training project; it has not started.

Blind
neural promotion, mass penalties, scalar tail-weight sweeps and ungated top60
replacement remain closed. Catalogue expansion needs evidence beyond the
artificial truth-removal proxy, since the scored stack already has PubChem.

The forced-pool-removal numbers are synthetic coverage probes. The full .473
stack already has additional engines/PubChem/simulators, so do not transfer
these miss rates or regime proportions to hidden test. No scoring slot used
for this audit; keep .473 / final-tail weight .75 as the control.

Date: 6 Oct 2026. No model has been submitted yet. Public notebook cards sit near **0.33** MRR for analog rankers and near **0.17** for plain retrieval. Those are the two numbers this plan has to beat, in that order.

Entry deadline **7 Dec 2026**. Final **14 Dec 2026**. Five submissions a day, so local validation is the default and Kaggle is the confirmation.

## Decisions locked with the scaffold

| Item | Decision |
| --- | --- |
| S0 | Peak-cosine retrieval, spec in [PIPELINE.md](PIPELINE.md) |
| S1 | Analog ranker on COCONUT + train structures. No PubChem isomer padding |
| S2 | Fingerprint ranker, started only after S1 has a public LB |
| Holdout | The 250 `enveda-np-examples` structures, removed from every library |
| Metric | RDKit 2026.03.3 InChIKey14. Shipped `inchikey14` is debug-only |
| Submission log | `notes/cv_lb.csv` with `runtime_s` |
| Notebook | Internet off. Train and index locally. The kernel only ranks |
| Data | Stays on this SSD. Seagate is reserved for a large fingerprint catalogue |

## Phase gates

| Phase | Dates | Work | Gate |
| --- | --- | --- | --- |
| 0 Scaffold | 6–8 Oct | Docs, validator, profile. Done for the files. | `smoke_local.py` and `validate_submission.py` pass |
| 1 Keys | 8–12 Oct | **Done 20 Oct.** 277,566 structures → 274,195 metric keys (3,371 tautomer collapses, 0 parse failures). Holdout = 250 keys. Leak check CLEAN | Exact match of a held-out spectrum against the index is empty |
| 2 S0 | 13–24 Oct | **Closed 25 Oct.** Index built, holdout gated (cross MRR 0.9133, leak CLEAN), notebook green on Kaggle, **public 0.1–0.2 as predicted** (`notes/S0-SUMMARY.md`) | Public LB exists. Known-NP slice is not ~0 ✓ |
| 3 S1 | 25 Oct–16 Nov | **Track A (entry): in progress** — fork of `sanpier/pubchem-neural025-lb-0-466` (verified 0.466, all-public deps) pushed 29 Oct as `casmi26-fork-neural025-claimtest`; next: verify free run, score on 250-holdout, then submit. **Track B (margin, starts ~1 Nov):** B1 pools, B2 timsTOF fine-tune, B3 GLACIER depth, B4 holdout-fitted calibration | Fork lands ≥0.44 public; each B-track move measured vs holdout before a slot |
| 4 S2 | 17 Nov–30 Nov | Continue B-track; DreaMS channel if it wins different holdout molecules | Beats S1 on molecules S1 misses, or stop |
| 5 Entry freeze | 1–7 Dec | Two diverse finals picks (most-diverse ≠ most-similar; RSNA's most-diverse pick was its best private). No new family | A legal kernel is submitted before 7 Dec |
| 6 Final | 8–14 Dec | Pick the two kernels. Runtime measured on the full 400 | Final 14 Dec |

## Status & milestones (2026-11-03 evening; supersedes the morning status)

**Measured facts that set the plan:**
- Dot-product on the 710k pool scored **0.279**. The same pool through the public v3
  engine + `ranker_0` + `generate=True` scored **0.317** (ref 57945218). The morning
  "pool ceiling" was the dot-product channel. Local n=20: ranker 0.917 vs dot product
  0.644 with own spectra hidden; generation recovers 10/20 (MRR 0.266) once the truth
  is dropped from the pool.
- 0.317 is short of the public FPNet card at 0.358. The gap on this same list is the
  pool-popularity re-rank (~+0.010 in the public writeup; the arrays are not in
  `casmi26-v2-pool`) and the later v4n feature families. GLACIER z-rerank is the
  following step (public +0.03 to +0.07).
- ChEBI pool v2: submissions API reads **0.278** (the 0.269 in the first log line was
  wrong). Delta -0.001. Not the next slot.
- timsTOF fine-tune of fold-0 moved local np_tof by +0.005 and is parked.
- Band velocity unchanged: tie-band top **0.480** (3 Nov). Fork 0.465 decays about
  one medal line per week and stays the entry ticket.

| Milestone | Dates | Deliverable | Gate |
| --- | --- | --- | --- |
| M1 pool v2 | 3 Nov | Done. API 0.278 vs dot-product 0.279. Catalogue adds stop here | measured |
| M2 engine+ranker | 3 Nov | Done. `casmi26-b2-engine` v2, public **0.317**. Generation already runs inside the engine; the ranker sees `is_gen` | scored |
| M2b popularity | 4-6 Nov | **Done 4 Nov, scored 0.332** (+0.015 over 0.317; ref 57971814). Arrays in `dmitriigluzdov/casmi26-pubchem-popularity-prior`, redistributed as `casmi26-poolpop`; hide-all anchor refit mu=0.15, 0.880→0.967 | local class-2 MRR moves ✓, public +0.015 |
| M2c bank A/B | 4-6 Nov | **Done 4 Nov, negative:** fpnet_0-only is worse (base 0.839 vs 0.879; with re-rank 0.950-0.958 vs 0.967). Keep 0+1 bank | no slot ✓ |
| M3 simulator rerank | 7-16 Nov | **Local gate failed 4 Nov (early run):** hand-set ICE/GLA z-fusion is net-negative on every strong-base population (anchor 0.967, degraded 0.890, confidence-gated); +0.08 only on the weak fz base. No slot. Simulators pivot to FEATURES in the M3b ranker retrain (`notes/RANKERS.md` §5-7) | public > 0.35 |
| M3b own ranker | 5-12 Nov | Retrain ranker_0 on our hide-all simulation: truncation 25, sim-score features, hard negatives 1:100, logQ. Gate: anchor MRR > 0.967 | anchor gate, then one slot |
| M4 PubChem gate | 17-30 Nov | Gated popularity prior (rel>150, non-pool only) after the simulator, plus fork refresh | holdout decorrelation vs the engine |
| M5 freeze | 1-7 Dec | Refreshed public base (0.480-family) + best engine kernel = the two finals | both scored before 7 Dec |

Trend duties (standing, parallel): weekly LB pull + kernel sweep; analyze the PMD
family next; fork-refresh decision weekly (free run first, one slot only if the claim
changes decisions).

## Status 20 Oct 2026

- Measured S0 holdout: **cross-mode MRR 0.9133 / top1 0.860** (structure findable in
  public libraries, wrong instrument), **strict-mode MRR 0.0000 with leak check CLEAN**
  (novel-molecule proxy; S1's target). `weights/s0/holdout_eval.json`.
- **Leaderboard moved past the 6-Oct reference bands** (`notes/lb/distribution_2026-10-20.json`):
  3,635 teams, top 0.495, median 0.352, gold 0.454 / silver 0.445 / bronze 0.438.
  The "~0.33 analog ranker" band is now the median; medal needs ~0.44+. Fat tie bands at
  0.451–0.456 (public-fork crowd, RSNA pattern). Skim `/media/ganga/Kaggle/kaggle_skill.md`
  §2 before S1: the claim-testing ladder applies to the ~0.44+ public kernels.
- venv built (`rdkit==2026.3.3` = PyPI normalization of the 2026.03.3 pin).

## Risk register

| Risk (added 3 Nov, from host discussions #750612/#748882/#752541) | Mitigation |
| --- | --- |
| Host reserves the right to REMOVE non-reproducible submissions ("weights need original training code; non-reproducible not eligible to win"). Affects finals picks riding public checkpoints without published training code (e.g. sanpier's casmi-spectrum-model-v1 in the fork chain). | Our own chain is reproducible (b2v3_best: public kit trainer + our scripts). Before M5 finals selection, audit every dataset in the pick's dependency list for published generation code; prefer reproducible members even at equal score. |

| Risk | Mitigation |
| --- | --- |
| Holdout MRR looks strong because the 250 structures remain in GNPS | Leak check in Phase 1 is a gate, not a note |
| Local `inchikey14` MRR disagrees with the leaderboard | Switch the harness to the metric key before a second family |
| 10 ppm window is full of isomers and the true molecule is at rank 80 | Shift by +1.5 ppm first. Rank by analog similarity, not by mass error alone |
| PubChem "just in case" | Leave it out. The public ablation went the wrong way |
| Notebook timeout | S0-only fallback notebook kept submittable from Phase 2 onward |
| De novo paper claims (28% top-1) | Not a schedule item. Revisit only if S2's pool recall is the bottleneck |
| Rules hour-cap or external-data wording we have not re-read | Open the Rules tab before Phase 2's first submit |

## Score accounting

| Config | Target |
| --- | --- |
| S0 retrieval | at least the public plain-retrieval band (~0.17) if the test contains library molecules |
| S1 analog ranker | pass the public ~0.33 cards on the leaderboard, with a higher holdout |
| S1 + S2 | only if the two families miss different holdout molecules |

There is no efficiency prize in the API payload (unlike RSNA). Runtime still matters because a kernels-only notebook that does not finish writes no score.
