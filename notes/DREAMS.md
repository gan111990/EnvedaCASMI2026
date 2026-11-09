# DreaMS — compatibility and head pilot, 8 Nov 2026

## Engine-only residual confirmation — PASSED; scoring pending, 9 Nov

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

**Production-prior diagnostic also passes:** same frozen192-tree model,
OPENED600,MRR.897289033->.913760587,delta+.016471554,
95[+.007043105,+.026340506],NP+.023530410/synthetic+.009412698,
34up/9down,18heads fixed/5broken,zero candidate errors,2unsupported retained.
Thus the known prior mismatch does not explain away the component gain.
This reuses OPENED identities, not a fresh confirmation or full-stack CV.

**Actual-stack validation completed:** private `casmi26-engine-residual-192`
v1 SHADOW COMPLETE/VERIFIED, exact original .473400-row CSV SHA8eee78e5...;
real-input local/T4 feature/order parity max0.0,12queries/11eligible,
10proposals/1head proposal/0applied/0failures, original neural0inputfailures.
Never submit v1. Active v2 COMPLETE/VERIFIED and submitted once, ref58153232.
Same model/runtime; scoring PENDING, no returned score yet.
Same original eight datasets; inline code/model, no new dataset. Only
embedded Engine1 ranking cell instrumented; all later stages stay in place.
Active treatment will transfer its top25 same-formula order onto the original
within-formula score grid so later simulator fusion sees the new rank evidence.
Score multiset/scale, membership and tail26+ are preserved. Shadow leaves the
original scores/order exactly intact. Cached1000 local order parity and local
shadow/forced-order/score-grid checks pass. Exact .473400-row shadow CSV,
real T4-feature local parity and COMPLETE active checks passed before the
single scoring A/B. Source and receipts in
`engine_residual_confirmation_v1/transfer_submission/`.

**Important transfer correction:** the component baseline double-transforms
already-logarithmic pool popularity arrays. Its pass below is against that
compressed-prior proxy, not the scored .473 recipe's prior convention.
Existing `scripts/b2_poolpop_ab.py` explicitly documents ln(1+counts);
scored Engine1 uses supplied arrays directly. Reused recent experiment code
incorrectly added log1p again. Original model/receipts remain preserved.
`scripts/engine_residual_prior_probe.py` tests the frozen192-tree model on
the production-prior baseline, retaining its trained input feature transforms.
This uses the now-OPENED600; no new independent-confirmation claim. No refit,
further fit or slot from this diagnostic alone. Source audit confirms
engine/fpnet bytes and public pool_meta/fp_bits hashes match; full1 weights,
fe_v4 ranker, library cache and downstream stages still differ.

Frozen control192-tree model: **600 identities, MRR .901531294 → .918364532,
delta+.016833238**, paired95[+.007836027,+.026574397], scaffold-cluster95
[+.007689963,+.026623911]. Both cohort gates pass: NP+.028587111,
synthetic+.005079365;34up/9down,16 correct heads gained/4 lost.
Zero candidate errors;2 unsupported identities counted with baseline fallback,
9 rejected views. All613 SIDs are FPNet-held,557203 reference spectra excluded.
All600 are now OPENED/registered, including both older shared reservations.
No refit, push or scoring submission. Receipt: `confirmation_gate.json` and
`per_identity.csv` in `assets/b2_run/engine_residual_confirmation_v1/`.

Actual .473-stack feature/input transfer audit is now active, user-authorized.
The component confirmation is not full-stack CV or a hidden-score estimate.
Different engine feature families/FP bank and later ranking stages need an
explicit transfer contract, offline/T4 parity and COMPLETE free commit before
the conditional single scoring A/B. Preserve .473 until a returned score.

Frozen confirmation design:

User authorized confirmation and conditional actual-stack/T4/submission steps.
`scripts/engine_residual_confirmation.py` freezes and evaluates the selected
control192-tree model; `scripts/run_engine_residual_confirmation.py` handles
resumable stages. Artifacts: `assets/b2_run/engine_residual_confirmation_v1/`;
log: `logs/engine_residual_confirmation_v1.log`.

No model refitting, threshold/weight selection, or query DreaMS inference.
The104 control inputs use engine/context/static bit-prior evidence only.
Extracted static prior and model/source/population hashes are frozen. Control
parity passes all400 OPENED dev identities /6,609 rows: max feature error
5.96e-8; support/per-identity MRR/no-op exact, devMRR.927204545 reproduced.
Same600 unopened reservation,300 per cohort,597 scaffolds. All opened,
ranker-trained and head-trained/selection keys/scaffolds are excluded. Shared
reservations are registered OPENED before reading spectra. Gate: positive
delta and paired identity95/scaffold-cluster95 lower>0, NP>0/synthetic>=0.
All600 stay counted. Component scope/public-ranker overlap caveat remains;
full .473-stack transfer validation is required after any pass. Keep .473.

## Candidate-aware paired ranker — COMPLETE, DreaMS gate failed, 8 Nov

**Result: engine-only residual ranking is promising on development; adding
DreaMS fingerprint features loses against that matched control.** Do not open
confirmation for the failed DreaMS arm. All600 remain RESERVED/unopened;
no kernel push or scoring submission. Keep refresh v2 / **0.473**.

| Arm | Dev400 MRR | Delta vs incumbent | Improved / worsened identities |
| --- | ---: | ---: | ---: |
| Incumbent | .915417396 | 0 | 0 / 0 |
| Engine-only + shared static candidate/prior context | .927204545 | +.011787149 | 15 / 4 |
| Same features + DreaMS compatibility | .923465278 | +.008047882 | 14 / 4 |

DreaMS versus matched control is **-.003739268**, 5 identities improved /6
worsened; NP delta **-.010117424**, synthetic **+.002638889**. The paired
gate fails. Engine-only control versus incumbent gains NP **+.022115965**
and synthetic **+.001458333**. These are development/selection results on
already OPENED identities, not independently confirmed gains or estimates of
hidden-test/actual .473 performance.

Both fixed rankers trained: control selects192 trees, DreaMS91. There are
1,371 eligible training groups /23,622 candidate rows, including1,309 groups
with truth present; the full cache retains all1,500 identities /23,743 rows.
Training and development each have one unsupported identity, baseline fallback
in both arms. Zero candidate-feature errors. All held/NP alias exclusion
removes557,203 library spectra; all2,549 SIDs for the2,500 selected metric
identities are verified FPNet-held.

Development recomputation matched395 lists exactly;5 lists used the frozen
baseline order with metric-identity feature alignment. Zero missing-candidate
fallbacks. All400 final lists/order/spellings match saved baseline exactly;
membership/no-op and sparse-global-slot reward tests pass. Both models reload
with identical per-identity predictions/MRR; source/checkpoint/feature schema
and population hashes pass. Receipts: `training.json`, `development_gate.json`,
`dev_feature_contract.json`, `development_per_identity.csv`,
`independent_population_audit.json`, `final_verification.json`.

**Next proposed experiment:** freeze the already-selected engine-only
control192-tree model for an independent confirmation against the incumbent.
The untouched600 reservation is potentially usable after a new explicit design;
it was not opened by this failed paired gate. Do not select a new model or tune
on confirmation. A passing component confirmation would still need actual-stack
transfer, baseline/input/exclusion audits and T4 parity before a scoring slot.
No such follow-up has started.

Frozen design and execution record:

User explicitly selected engine features alone versus engine plus DreaMS
fingerprint features. Runner: `scripts/dreams_candidate_ranker.py`;
orchestrator: `scripts/run_dreams_candidate_ranker.py`. Frozen design and
artifacts: `assets/b2_run/dreams_candidate_ranker_v1/`; log:
`logs/dreams_candidate_ranker_v1.log`.

The source-availability audit leaves789 previously OPENED NP identities with
eligible positive query spectra, so the frozen training population is750 NP
plus750 synthetic. All1,500 ranker training identities/scaffolds are outside
the fingerprint head's training, checkpoint-selection and confirmation sets.
This avoids using in-sample fingerprint predictions as ranker training data.
Dev400 are reused OPENED fitting identities; confirm600 are the same still
unopened reservation. No fresh confirmation outcomes have been materialized.

Both arms share candidates, all94 engine features, public rank/popularity,
position and static candidate/prior context. Treatment alone adds nine
DreaMS compatibility features (Tanimoto/cosine/likelihood/intersection and
relative-score/confidence context). Frozen encoder and fingerprint head;
only two small LightGBM LambdaRank residual models are trained. Fixed7-leaf
architecture, at most400 trees, patience40, selection by whole-panel MRR.
All same-formula negatives in the existing top25 are retained. Corrections
apply within the incumbent-formula slots, with unchanged candidate membership.
Unsupported queries retain baseline in both arms. No scalar fusion sweep.

Development must beat BOTH incumbent and matched control, with NP positive
and synthetic nonnegative versus each. Only then freeze source/model hashes
and open confirmation; require bootstrap lower95>0 versus both comparators,
NP positive/synthetic nonnegative. The baseline no-op is an explicit option.
The frozen dev candidate lists/order/spellings are preserved from the preceding
trial. An initial recomputation parity assertion stopped at query13: same25
metric identities, positions22–24 reordered, unchanged leader/truth rank in
that diagnostic. Cause is not established. Before either ranker was fitted,
recorded `baseline_alignment_amendment.json`: join recomputed full-engine
features onto the original lists by metric identity. Any unmapped candidate
forces baseline fallback in BOTH arms. Original source is archived. Training
features, model settings, populations and the frozen comparator are unchanged.
Final contracts report exact recomputations versus aligned/fallback queries.
All held/NP aliases remain hidden from direct/analog reference search.

Component scope only: unknown SSL/public-ranker overlap remains, and this is
not the full .473 upstream pipeline. A passing result would require separate
actual-stack transfer and local/T4 validation. No push or scoring submission
is included in this execution; preserve .473.

## Larger ranking trial — COMPLETE, development gate failed, 8 Nov

User authorized and we completed the larger trial. `scripts/dreams_rank.py` freezes the design;
`scripts/run_dreams_rank.py` executes separate-process GPU stages and stops
before confirmation if development fails. Artifacts:
`assets/b2_run/dreams_rank_v1/`; execution log: `logs/dreams_rank_v1.log`.

**Decision: do not deploy this head/fusion. All five nonzero weights fail
development; the 600 confirmation identities remain RESERVED and unopened.**
Keep refresh v2 / **0.473**. No backbone adaptation, kernel push or slot.

Training stopped after 20 epochs (patience10), selecting epoch10. Of 13,800
training identities, 13,784 have supported views. All 400 development
identities remain in ranking, including one unsupported NP query with exact
baseline fallback. Matched supported399 balanced-cohort BCE is
**0.072770 head versus 0.079761 prior**. Selected checkpoint reload error0.
The prior comparison in epoch history includes all400; the denominator-matched
comparison is saved separately in `matched_bce_audit.json`.

| Weight | Development MRR | Delta | Improved / worsened identities |
| --- | ---: | ---: | ---: |
| 0 control | 0.915417396 | 0 | 0 / 0 |
| .05 | 0.915409226 | -.000008170 | 1 / 2 |
| .10 | 0.915341270 | -.000076126 | 1 / 4 |
| .25 | 0.911465359 | -.003952038 | 2 / 9 |
| .50 | 0.870395139 | -.045022257 | 7 / 45 |
| 1.00 | 0.769315689 | -.146101707 | 7 / 107 |

Standalone fingerprint ranking beats the training-only prior: MRR
**.333695 versus .193664** over these same candidate lists. By cohort,
head/prior MRR is .306276/.181748 NP and .361114/.205581 synthetic. That
signal does not improve the stronger matched engine. Engine NP MRR .846876
(185/200 truth-in-list), synthetic .983958 (200/200 truth-in-list).
This result rejects the tested frozen-encoder/2048-bit-head/simple-fusion
configuration, not every possible DreaMS training objective.

Scoring has zero candidate errors, exact weight-zero order and candidate
membership contracts. Before candidate inference, an assertion caught an
accidental inner SID join dropping non-held library rows. Changed to a left
join, preserving the complete SID array; original source and hash amendment
are retained in `source_before_sid_join_fix.py` / `engineering_amendment.json`.
No model/population/statistical-policy change or candidate outcome preceded
that correction. All train/dev keys/scaffolds are registered OPENED; do not
describe them as fresh in a later trial. Confirmation was not materialized.

Frozen design:

- Train: 13,800 new identities (1,800 public-NP proxy / 12,000 synthetic).
- Development: 400 identities (200 per cohort); confirmation: 600 (300 each),
  reserved in the shared validation registry before train/dev materialization.
- Audited scaffold hash partitions: folds 2–4 train, 1 dev, 0 confirmation.
  All previous registered keys/scaffolds excluded, all aliases together.
  An independent post-freeze check passes for all 14,800 identities.
- Frozen SSL encoder; 1,024→512→2,048 Morgan-radius-2 head, dropout .2,
  AdamW, at most 60 epochs / patience 10. Select minimum balanced-cohort dev
  BCE. Identity-averaged endpoint embeddings; train-only normalization/prior.
- Ranking: soft fingerprint Tanimoto, fused only within incumbent-formula
  slots. Fixed development weights .05/.1/.25/.5/1; baseline weight zero
  must reproduce original order exactly. Compare standalone head with prior.
- Matched reference: fold0 FPNet + v3 engine/ranker0/popularity .15, top25,
  with ALL held/NP SID aliases removed from library/analog references.
- Development gate: positive MRR gain, NP positive, synthetic nonnegative,
  standalone head beats constant fingerprint prior. Only then freeze one
  policy/checkpoint and open confirmation. Confirmation requires paired
  bootstrap lower95>0, NP positive, synthetic nonnegative; no retuning.
- Failed views/unsupported identities remain counted, with baseline fallback.

This is component evidence: SSL/public-ranker overlap remains unknown and
broader keys may overlap existing late neural heads. It is not independent
validation of the .473 pipeline. No kernel push or scoring submission is
part of this execution. Preserve the .473 control.

## Earlier engineering gate

The next architecture branch is active after the fixed FIORA transfer trial
closed without a gain. The bounded engineering gate is complete. **No ranking
improvement is established and no kernel or scoring submission was made.**
Keep the original refresh v2 control, public **0.473**.

## Source, weights and scope

- [DreaMS source](https://github.com/pluskal-lab/DreaMS), commit
  `dbec3a0b514a99e5056cfccde4559fda8cfe8129`, MIT.
- Released SSL checkpoint from
  [roman-bushuiev/DreaMS](https://huggingface.co/roman-bushuiev/DreaMS), revision
  `c81a62766b10dd1d39fcda3edec5ef88623e5f6b`; model card MIT.
  `ssl_model.ckpt` is 1,392,710,212 bytes, SHA256
  `4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef`.
- Its serialized preprocessing requires the authors' MIT
  [legacy package](https://github.com/roman-bushuiev/msml_legacy_architectures),
  commit `d35b34b0caee38348098cda852bff30d8b25cd25`. Only this pinned,
  hash-verified checkpoint is loaded with `weights_only=False`.
- Source in `assets/dreams`, legacy code in `assets/dreams_legacy`, weights in
  `assets/dreams_weights`. Separate `.venv-dreams` overlay; the original GPU
  environment remains unchanged. Environment freeze and provenance receipts
  are in `assets/b2_run/dreams_pilot/`.

DreaMS encodes **spectra**. Arbitrary molecular SMILES cannot be embedded by
this encoder alone. Candidate ranking needs a supervised fingerprint/candidate
head, or reference-spectrum embeddings. The released SSL backbone has
95,549,381 retained parameters and produces 1,024-dimensional precursor-token
representations. Its public-library pretraining overlap with competition
queries is unresolved; supervised scaffold exclusion does not remove this
uncertainty. The supervised embedding checkpoints were not used.

## Compatibility and inference

`scripts/dreams_pilot.py` implements `audit`, `prepare`, `population`, `public`,
`smoke` and `export`. Public downloads precede local processing; requests and
socket connections are blocked during inference/training. No competition data
is sent to a hosted model.

The initial guard accepts positive `[M+H]+` spectra, finite precursor mass
within 1,000 Da and at least three finite positive peaks in the supported mass
domain. Official preprocessing retains/pads 100 peaks, normalizes intensity
and prepends the precursor token: float32 batch × 101 × 2. The default forward
has no collision-energy, instrument or adduct conditioning. Other modes and
adducts remain outside this pilot.

The supervised-head representation is the final `model(x)[:,0,:]`. The older
`get_embeddings` helper hooks an intermediate feed-forward output before the
last residual/normalization; it is not interchangeable. On five public
examples, the exact authors' head-forward reference agrees with our output
exactly. CPU/GPU minimum cosine is 0.99999994; maximum absolute difference
6.68e-6. GPU batches 8/16/32 achieved 535/629/660 spectra/s and peaked at
723/1,071/1,768 MiB. These are small public-example measurements on the local
4070 Ti SUPER, not T4 or hidden-test runtime estimates.

**Portable export passed:** `ssl_encoder_torchscript.pt`, 382,335,645 bytes,
SHA256 `e91778d690047d5f16306e510b819df5940e2bf7449c03a7df5196b5d48f2c02`.
Three equivalent export adaptations register the normalization constant as a
movable buffer, remove an unused duplicate Fourier parameter alias and replace
`[..., [0]]` with `[..., 0:1]` to avoid fixed-device index constants. Exact
original/export GPU parity passes. A separate process using only Torch/NumPy
passes CPU and CUDA comparisons at batch sizes 1, 2 and 5, without importing
DreaMS, Lightning or the legacy package (maximum absolute error 1.03e-5,
within the recorded relative/absolute tolerance). Local Torch 2.6 only;
Kaggle Python/Torch/T4 compatibility is still untested.

GPU access works outside the managed device sandbox. Earlier FIORA notes
calling the driver unavailable were an access diagnosis error; no driver
repair was needed or performed.

## Supervised-head engineering smoke

Only previously OPENED identities were used: 128 training and 32 validation,
balanced between public-NP proxy and synthetic cohorts, with metric/scaffold
separation. All 160 identities remain; three of 317 input views fail the
minimum-three-peaks guard, leaving 314 usable views. Rejections are recorded
in `engineering_smoke.json` rather than replaced or silently dropped.

The frozen encoder feeds a new 1,024→256→2,048 MLP predicting radius-2 Morgan
fingerprints of pinned tautomer-canonical structures. Identity-averaged
embeddings, training-only normalization, AdamW and five epochs were used.
Validation BCE falls from 0.698036 to **0.130153**, but a training-only marginal
bit prior achieves **0.095389**, which is better. Sparse-bit BCE reduction is
therefore only an engineering check, not retrieval evidence. Losses/gradients
are finite, checkpoint reload agrees exactly, peak GPU memory is 1,071 MiB.
Only the small head was trained; no backbone adaptation or larger ranking
training has run. `engineering_head.pt` is not a deployment candidate.

## Validation population audit and next gate

Metadata-only audit excludes all registered opened/reserved metric identities
and scaffold groups, requires actual source spectra with positive `[M+H]+`,
and quarantines ten keys with pinned-mapping conflicts (86 spectrum rows).
No fresh query spectra or ranking outcomes were opened or reserved here.

| Available population | Public-NP proxy identities (scaffolds) | Synthetic identities (scaffolds) |
| --- | ---: | ---: |
| Broader FPNet-held | 3,161 (2,891) | 23,345 (20,182) |
| Old joint neural-held intersection | 8 (8) | 1,639 (1,616) |

The final counts enforce positive-mode query availability in the actual
source, superseding earlier less strict metadata counts. Eight NP identities
cannot support another useful joint-intersection confirmation.

The recorded proposal hashes scaffold groups into five partitions, keeping
all metric aliases together: fold 0 confirmation, fold 1 development, folds
2–4 training. This is a partition proposal, not completed cross-fitting.
Before larger training, freeze sample sizes and the evaluation scope, then
materialize only the required train/development spectra. Recompute matched
baseline evidence under the same exclusions. Existing full-refit neural
heads/public ranker may overlap the broader population, so their outputs
cannot establish full-stack independent CV. Either train matching supervised
folds or explicitly keep the result at component scope.

This engineering gate led to the larger fingerprint-head ranking trial
reported above. That trial failed development against the matched baseline;
no actual-stack/T4 deployment trial follows from it. Any different training
objective requires a new frozen experiment. Neither the compatibility pass
nor the metadata audit establishes a scoring-slot gate.

Primary interpretation reference: [official DreaMS documentation](https://dreams-docs.readthedocs.io/en/latest/).
Measured receipts: `source_audit.json`, `checkpoint_audit.json`,
`public_parity.json`, `engineering_smoke.json`, `population_audit.json` and
`export_parity.json` in `assets/b2_run/dreams_pilot/`.
