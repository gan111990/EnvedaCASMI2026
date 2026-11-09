# RANKERS.md — the ranking stack, documented (4 Nov 2026)

**6 Nov audit supersedes the old validation gate:** the training cache's `lib`
is zero for ALL rows (not real source IDs), and its peaks are raw. The engine
uses these labels for NP analog features and representative selection. Also,
the previous hide-all lookup hid just one SID per metric identity; 14 anchor
identities have aliases. Use all SIDs for a key. `b2_poolpop_ab.py` and
`b2_sim_rerank_ab.py` now do this. The latter now saves z(ranker)+prior for
fusion, matching the deployed popularity score. Previously cached simulator
experiments remain historical; regenerate them before a new conclusion.
Actual engine dimensions: 94 available features, 88 consumed by ranker_0,
10,226 selected fingerprint bits. Revised gates: docs/EXECUTION-PLAN.md, 6 Nov.

### Conservative leader verifier — 7 Nov, trained; confirmation gate failed

`scripts/leader_verifier.py` supplies the portable feature extractor and
same-formula swap/abstention operation. `leader_verifier_experiment.py`
prepares exclusions, runs frozen backbones, trains and calibrates two arms,
then evaluates one frozen candidate. Artifacts `assets/b2_run/leader_verifier/`.
The original .473 v2 commit's real neural tables pass the 400-row exact no-op
CSV check; all27 fields are runtime-available, with205 active same-formula
pairs in its12-query smoke. Library confidence is molecule context. No
v3-only engine features or unmatched simulation features enter the verifier.

Training population = opened300 plus fresh400. Fresh dev150 and confirm300
are metric/scaffold-disjoint from training and earlier populations, excluded
from both neural training sets and checkpoint selection, and from FPNet
training. All aliases are hidden in novel-library regimes; known-library
controls retain only other-source references. This is a smaller candidate
proxy, not independent CV of the whole .473 stack.

Two fixed 120-round LightGBM L2 regressors (rank/context versus neural evidence)
train on22,640 pairs from682 eligible identities. There are96 positive,
10,584 negative and11,960 zero-reward pairs. Each identity contributes equal
total weight; no positive oversampling. Reward is the exact MRR difference
from swapping incumbent/challenger, checked against30 actual swaps.

| Population / method | Baseline MRR | Verifier MRR | Delta | Fixed / broken heads |
| --- | ---: | ---: | ---: | ---: |
| dev150, neural verifier, threshold.05 | .484106 | .485773 | +.001667 | 1 / 0 |
| confirmation300, same frozen candidate | .496396 | .497229 | +.000833 | 2 / 1 |

Rank/context control gives no positive dev gain. Confirmation bootstrap95%
[-.001111,+.003056]; NP-proxy delta0, synthetic+.001250, known-library0.
**No positive lower-bound gate; no slot.** No measured NP-proxy gain. Preserve
the .473 control. Model weights and frozen selection remain available for
inspection, not deployment. All850 fresh labels are now opened, recorded in
the proxy usage file and shared `assets/b2_run/validation_usage.json`; future
fresh confirmation must exclude these metric identities AND scaffold groups.

### Opened-case error audit — 7 Nov

`scripts/audit_candidate_errors.py`; artifacts `assets/b2_run/error_audit/`.
678 cases / 300 opened identities; 36,271 unique candidate spellings checked
with pinned metric canonicalization, zero stored-key differences. Error loss
decomposes exactly into missing-full-candidate, shortlist loss, rank2 and
rank3+ terms for every case. Empty/fallback cases remain in denominators.

NP in-pool, library hidden (150): 111 correct leaders, 29 wrong leaders with
truth listed, 5 shortlist losses, 5 missing full candidates. Of those 29
leader errors, 25 are same-formula. MRR .795501; full recall .9667, list recall
.9333, top1 .7400. Ranking contributes 67.4% of MRR loss. Synthetic equivalent
(150): 139 correct, 10 listed-but-misranked truths, 1 shortlist loss, 0 full
misses; MRR .953730. Case tables and counterfactuals are development analysis,
not hidden-test statistics or a new independent validation result.

Every NP full miss is already in pool. Neutral-mass errors range from ~497
to 32,950 ppm absolute, implicating query/precursor metadata. Audit targets
are reconstructed from raw precursor/adduct values: the engine target_mass
feature is scaled by 1/1000. Do not treat these misses as evidence for more
catalogue structures or a wider high-resolution timsTOF mass window.

Naively choosing the ensemble-neural head fixes 7 NP in-pool leaders but
breaks 55 correct ones (delta -.1600). Both neural heads agreeing still gives
4 fixes / 13 breaks. Existing .87 weak-library gating is also negative.
Keep leader protection until a different evidence-based decision passes
fresh validation. Of the 5 NP shortlist losses, 4 remain in the engine top60;
the remaining truth has raw rank83. Next card: score the existing top60 with
both neural models, keep current leader, let additional candidates compete
for tail slots. No gain is claimed; require new confirmation identities and
an explicit comparison with the full scored stack's existing outsider channel.

Full reports: `summary.csv`, `error_counts.csv`, `errors.csv`,
`head_gate_diagnostic.csv`, `report.json`; cached reproduction matches all
case-level and grouped results. No training, kernel push or slot for this audit.

Top60 follow-up executed with existing v1 and long holdout checkpoints (the
user explicitly selected inference over training). Preparation preserves the
old top25 and produces 32,639 scoring rows, adding 16,905. Both model outputs
match their overlapping old candidate scores within 1.91e-6; all four expected
minimum-peak fallbacks remain. The exact source final-layer function retains
the existing leader and selects up to24 tail candidates from the expanded set.
Pool, models, .75 neural weight, .5/.5 ensemble and document priors are fixed.

On all 300 OPENED identities / 678 cases, macro MRR .490290 -> .489417,
delta -.000874; 2 improved / 13 worsened identities. NP-proxy cohort -.000019,
synthetic -.001729. NP in-pool .795501 -> .795119; synthetic in-pool
.953730 -> .950273. One truth recovered from outside the previous list,
one listed truth lost, all leaders unchanged. **Development gate failed.**
No fresh confirmation sample, training, kernel push or scoring slot.
Implementation `scripts/prepare_neural_top60.py`, `scripts/neural_top60_ab.py`;
artifacts `assets/b2_run/neural_top60/`, including per-query results and model
parity receipts. Preserve existing top25 neural scope / scored .473 control.

### Late-neural validation proxy — 6 Nov

Implementation: `scripts/neural_validation_proxy.py`. Artifacts and receipts:
`assets/b2_run/neural_proxy/`; logs: `logs/neural_proxy_*.log`. This runs locally;
no training, Kaggle kernel push or scoring submission is part of this workflow.

The v1 and long checkpoints are **best_validation_model.pt**, stage `holdout`,
epochs 16 and 36. Both submission-time `final_model.pt` checkpoints were refit
on former validation molecules and are deliberately excluded. File hashes match
the publishers' manifests. The long model omits its molecule manifest, so its
published `ahmedberatozer/casmi26-neural-long-prep` output was retrieved: its
273,833 key/split assignments exactly match v1. Replaying the published hash
split with seed 20261023 reproduces all 27,383 validation identities. V1's
2,430,327-row spectrum manifest has no validation keys in training. Long prep
reports one extra spectrum from a duplicate tie; molecular assignments match.
The 1,000 identities used for checkpoint selection are identical in the v1
candidate archive and long validation predictions, and are excluded here.

Fresh proxy population: 100 development and 200 reserved confirmation metric
identities, each balanced between tims-synthetic and public-NP-proxy chemistry.
All come from the intersection of the neural holdout and FPNet's held fold,
outside the previous 950 M3b identities **and** their scaffold groups. Dev and
confirmation use disjoint scaffold groups. This does not imply scaffold
exclusion from the pretrained neural models, whose split is molecular.
Queries span hidden-library full views, truth-removed single-view generation,
and known-library controls using only other-source reference spectra. Alias
exclusion in the hidden-library regimes covers all 55,031 FPNet hold+NP keys /
557,203 spectra. Zero-candidate queries remain in the evaluation denominator.

The scorer, CUSTOM consensus and final-layer functions are extracted from the
source-pinned scored refresh notebook (SHA ae4e0b21909396444d271fd4f1ae8a92c2682e349529b28cb59f79b973d63cf7).
Inference uses every selected query spectrum with the source preprocessing.
Frozen CUSTOM weights are .25 for the leader / .75 for the tail; final tail
neural ranks use a .5/.5 average of standardized v1 and long scores, plus the
unchanged .10/.05/.02 documentation priors and .87 library gate. The source
final function preserves the CUSTOM leader and candidate membership.

**Scope:** fold-safe engine+popularity candidates replace the full refreshed
candidate stack. The second engine, gated PubChem, forward simulators, physical
leader changes and outsider fill are absent. Public candidate-ranker training
overlap is unknown. This is a query-excluded neural-stage proxy, not independent
CV of the complete 0.473 model. Its role is to test late-ranking changes on a
closer local baseline without evaluating full-refit weights on their training
molecules. Confirmation labels stay unopened during proxy construction.

Completed: 678 query cases, 15,734 candidate rows; 677 nonempty cases, 673
active dual-neural cases. Four generated-single queries fail the model's
minimum usable-peak filter and retain the original baseline fallback. All cases,
including the empty case, remain in evaluation. Saved scorer outputs match the
trainer's mean-embedding formula on three multi-spectrum dev cases per model
to maximum absolute error **1.43e-6** (tolerance 1e-4). Final-layer candidate
sets and CUSTOM leaders are unchanged. Source code hashes and model/input/output
receipts are in `audit.json`, `parity.json`, and `late_report.json`.

Development only (100 identities / 227 cases):

| Method | Identity-macro MRR@25 |
| --- | ---: |
| fold-safe engine + popularity | 0.471199 |
| source v1 CUSTOM consensus | 0.473500 |
| source dual-neural tail + documentation priors | 0.475652 |

Paired final-stage delta vs engine+popularity: **+0.004454**, descriptive
identity-bootstrap 95% [+0.000563, +0.009402]; 7 identities improve, 1 worsens.
No weights were fitted. This diagnostic shows the late stage changes rankings
on a closer proxy; it does not validate any new proposed ranking change or
estimate its leaderboard gain. Detailed cohort/regime recall and MRR are in
`development_summary.csv`. The 200 confirmation identities were unopened at
proxy construction; the subsequent frozen tail-weight trial below opened them.

Late reranking trials (6 Nov): `scripts/neural_mass_ab.py` and
`scripts/neural_tail_ab.py`, corresponding artifact directories under
`assets/b2_run/`. Mass penalty sweep .01-.15 is again exactly neutral on
development, despite changing up to 58 lists. In the 7 mass-eligible true-tail
cases, 6 have only same-formula predecessors and 1 is rank 2 behind the protected
leader. This policy has no observed opportunity to improve truth ranks here.

The final neural tail-weight sweep holds all candidates, leaders, documentation
priors and original CUSTOM consensus fixed. It uses the exact final source
function; weight .75 reproduces the frozen baseline exactly. Development
selects 1.5 from the predeclared 0/.25/.5/.75/1/1.5 grid:

| Population | Baseline .75 | Candidate 1.5 | Paired delta |
| --- | ---: | ---: | ---: |
| dev, 100 identities / 227 cases | .475652 | .476654 | +.001002 |
| confirmation, 200 identities / 451 cases | .497610 | .497242 | -.000367 |

Confirmation bootstrap 95% [-.002285, +.001782]; 6 identities improve,
12 worsen. NP-proxy delta -.000770, synthetic +.000036. **Gate failed; no
slot. Keep .75.** Confirmation is now OPENED, recorded in
`neural_proxy/confirmation_usage.json`; future ablations require fresh
confirmation identities/scaffolds. Both scripts guard against reusing this
population as an untouched holdout. These numbers are proxy measurements,
not leaderboard scores. Current scored best remains .473.

**Exploratory scored result, verified 7 Nov:** at the user's explicit request,
the final tail weight1.5 candidate was submitted as kernel
`casmi26-neural-tail-1-50-a-b` v1, ref58062768. API COMPLETE, public **.473**,
same displayed score as control ref58046593. Private score is not exposed.
There is no measured leaderboard gain; preserve final-tail weight .75 and
close this scalar-weight branch. Equal output size (567,505 bytes in both
listings) does not establish identical predictions for a permutation-only
change. Hidden runtime was not available; ledger/runtime remains blank.

Reproduce downloads with the CPU environment (Kaggle client), then compute in
the GPU environment:

```bash
source /media/ganga/Kaggle/kaggle.key
.venv/bin/python scripts/neural_validation_proxy.py fetch
# Run each stage separately; prepare/report intentionally refuse replacement.
.venv-gpu/bin/python scripts/neural_validation_proxy.py audit
.venv-gpu/bin/python scripts/neural_validation_proxy.py prepare
.venv-gpu/bin/python scripts/neural_validation_proxy.py features
.venv-gpu/bin/python scripts/neural_validation_proxy.py evidence
.venv-gpu/bin/python scripts/neural_validation_proxy.py v1
.venv-gpu/bin/python scripts/neural_validation_proxy.py long
.venv-gpu/bin/python scripts/neural_validation_proxy.py parity
.venv-gpu/bin/python scripts/neural_validation_proxy.py late
.venv-gpu/bin/python scripts/neural_validation_proxy.py report
```

### M2d cache-contract A/B — 6 Nov

`scripts/b2_cache_audit.py` builds isolated work directories, verifies metadata
alignment against every official row, and saves incremental per-identity results
under `assets/b2_run/cache_audit/`. Same pool, fpnet_0+1, ranker_0 and mu=0.15.
All runs use RDKit 2026.03.3. This first table uses leave-one-identity-out
exclusion including ALL aliases; it is a fitting experiment, not whole-panel CV.

| cache | MRR@25 | top1 / 250 | paired delta | paired bootstrap 95% interval |
| --- | ---: | ---: | ---: | --- |
| shipped raw / zero library labels | 0.963222 | 237 | 0 | — |
| raw / restored library labels | 0.960286 | 234 | -0.002937 | [-0.01960, +0.01462] |
| reference-cleaned / restored labels | 0.952280 | 230 | -0.010942 | [-0.02894, +0.00636] |

Truth is in the full candidate set for all 250 in every arm. Metadata changes
improve 10 / worsen 10 identities; cleaned cache improves 10 / worsens 13.
Intervals are descriptive paired bootstrap intervals over this familiar anchor;
neither candidate establishes an improvement. **No slot for this experiment.**
The shipped path is retained. Correct metadata/cleaning may still be appropriate
for a jointly retrained ranker; this A/B does not establish their general harm.

Strict panel exclusion hides 250 metric identities / 265 SIDs / 57,273 spectra
simultaneously. `b2_poolpop_ab.py` with B2_AB_HIDE=1 and simulator phase1 now use
this stricter protocol by default. Explicit B2_AB_PANEL=0 / B2_SIM_PANEL=0 select
per-query fitting instead. New simulator cache default `base_lists_panel_v2.json`
keeps old experiment artifacts separate.

Strict whole-panel A/B finished: shipped **0.952933 / 232 top1**, restored
metadata **0.951210 / 230 top1** (250 each). Delta -0.001724; paired bootstrap
95% [-0.02096, +0.01840], 13 improved / 13 worsened. Full candidate recall
1.0 for both. **No positive gate on either protocol; no submission.** Inference
330s / 326s at 8 CPU threads. The strict baseline is now 0.952933 for this
configuration, not the historical fitted/leaky 0.9665. It is still a familiar
development anchor, not an independent estimate of hidden-test performance.
Machine-readable paired reports:
`assets/b2_run/cache_audit/report_shipped_metadata_clean_full.json` and
`report_shipped_metadata_panel_full.json`.

### M3b fold-safe ranker pilot — 6 Nov, CLOSED without a slot

Implementation `scripts/m3b_pilot.py`, artifacts `assets/b2_run/m3b_pilot/`.
400/100/200 head train/dev/test identities, scaffold-disjoint, all from the
FPNet checkpoint's excluded fold; 250 familiar NP identities reported separately.
55,031 hold+NP identities / 557,203 reference spectra excluded, aliases included.
Known-library controls explicitly permit only other-source spectra of their own
identity. Same backbone, full candidate groups, no forced truth insertion into
the simulator shortlist. 2,063 query cases / 240,389 candidate rows. ICE/GLA
scored 78,157/78,159 and 78,468/78,470 attempted candidates finitely; uncovered
queries retain explicit missing features. Public simulator checkpoint molecule
overlap is unknown. Public ranker's own fold safety is not established.

Fixed arms: 88-feature control, +popularity, +popularity+simulator mean/z/rank/
coverage. LambdaRank truncation 30, 15 leaves, L2=5, max 800 rounds; dev MRR
early stopping selected 81 / 89 / 49 rounds. No test-guided weight sweep.

| held-out test, macro over 200 identities | MRR@25 |
| --- | ---: |
| frozen public ranker + popularity | 0.485813 |
| own control | 0.483076 |
| own + popularity | 0.487723 |
| own + popularity + simulators | 0.482579 |

Simulator arm delta vs control -0.000497 (identity bootstrap 95%
[-0.010833,+0.010303]); vs popularity-only -0.005144
[-0.016733,+0.006002]; vs operational baseline -0.003234
[-0.020592,+0.013902]. **Gate fails; no own-model upload or submission.**

The gain/demotion pattern is informative: public-library proxy hidden-full
MRR control 0.7911 -> sim 0.8103, tims synthetic 0.9321 -> 0.9029. On the
familiar NP panel, truth-removed generation improves 0.1130 -> 0.1268, but
the independent aggregate does not improve. In the deliberately truth-removed
test, generation candidate recall is only 0.12 (NP proxy) / 0.02 (synthetic).
These are artificial generation bounds, NOT estimates of hidden-test pool recall.
Do not compare these single fold-safe-backbone numbers to the deployed 0+1
bank's 0.9529 fitting baseline.

Park this configuration. Do not tune again on this opened test and claim an
independent result. Prioritize public-base refresh and candidate-coverage
diagnostics for gated channels; a revised learned head needs a fresh confirmation
set. Preserve the small models, schema, frozen source, manifest and per-query
scores for later error analysis.

One-stop documentation of every ranking algorithm in our pipeline, the public
recipes we measured, and the own-ranker spec. Feature dump (exact order):
`notes/ranker0_dump.json`. Implementation: `scripts/b2_engine_rank.py`
(engine + ranker + popularity re-rank, shared by local A/Bs and the kernel),
`scripts/b2_poolpop_ab.py` (popularity A/B + the hide-all protocol),
`scripts/b2_sim_rerank_ab.py` (simulator fusion A/B).

## 1. The shipped v3 stack (public LB 0.332, ref 57971814)

```
query spectra (per molecule, ≤16)
  -> Engine.run (public v3 code, our pool): ±10 ppm window (ppm center shifted
     −1.5 ppm), library spectral search, analog propagation (200 Da, top-100),
     FPNet fingerprints per spectrum + merged view (fpnet_0 + fpnet_1 averaged),
     fragmentation + subformula explanation, derivative generation (generate=True)
  -> 88-feature matrix per candidate          [§2]
  -> ranker_0: 4× LightGBM lambdarank boosters [§3]
  -> metric-key dedup, cap 60
  -> pool-popularity re-rank (E006 v28)       [§4]
  -> top 25 SMILES
```

## 2. The 88 ranker features (grouped)

| family | features | what it measures |
| --- | --- | --- |
| library search (9) | `lib_max, lib_mean, lib_top3, lib_nspec, lib_cos, lib_gap, lib_grp_max, lib_hit, lib_same_adduct` | direct spectral matches of the candidate's structure in the train library (entropy-cosine), per query spectrum |
| analog channel (13) | `ap, a1, best_tan, top_tan, mean_tan, ap_gap, ap_grp_max, top_sim, ap_np, best_tan_np, top_sim_np, ap_np_gap, ap_sum` | mass-shifted analog search quality; Tanimoto between query-predicted FP and analog FPs; NP-source variants |
| fingerprint dot (12) | `fz, fz_z, fz_rank, fz_gap, fz_norm, fz_top, fz_softmax, fz_grp_ent, fz_grp_gap, fz_single, fz_single_gap, fz_merged, fz_merged_gap` | the B2 channel: FPNet-predicted fingerprint vs pool fingerprints (raw, z, rank, softmax, group stats) — this feature family ALONE scored 0.279 |
| fp agreement (5) | `fp_cos, fp_tan, fp_ll, fp_ll_gap` + `fp_bits` | predicted-FP vs candidate-FP similarity variants |
| composition (4) | `el_c, el_n, el_o, el_sum` | elemental makeup plausibility |
| fragmentation (9) | `fr_int, fr_int_mean, fr_cnt, fr_top10, fr_strict, fr_gap, fr_z, fr_n` | how much of the query spectrum the candidate's fragments explain |
| subformula (5) | `sf_int, sf_cnt, sf_top10, sf_gap` | fragment-mass → subformula explanation rate |
| formula context (6) | `formula_share, n_formula, formula_is_top, mass_ppm, n_heavy, n_cand` | mass-window composition; how crowded the isomer group is |
| query context (6) | `n_query, n_pos, n_neg, target_mass, q_npeaks` | query shape |
| cross-channel (4) | `lib_x_fz, ap_x_fz, agree_lib, agree_ap` | do independent channels agree on this candidate |
| generated (7) | `is_gen, gen_parent_sim, gen_steps, gen_parent_tan, n_gen, gen_rank_fz` | provenance of generated (novel) candidates |
| extra scorer (8) | `xs_max, xs_mean, xs_merged, xs_gap, xs_rank, xs_z, xs_top, xs_grp_gap` | optional XScorer channel (unused in our runs) |

## 3. ranker_0 (public checkpoint, `casmi26-v3-models/ranker_0.pkl`)

LightGBM **lambdarank**, 4 bagged boosters × 500 rounds, majority→mean of
boosters. Params: `lr 0.03, num_leaves 63, min_data_in_leaf 40,
feature_fraction 0.7, bagging 0.8@1, lambda_l2 1.0,
lambdarank_truncation_level 30, label_gain [0,1]` (binary gains — NDCG-style
over relevant/not). Trained by the public author on their simulation of
library-hidden queries. Our warm-start reproduction of their fold-safe
training matched published evals (hold 0.7875 vs 0.7885) — the local stack is
faithful (`assets/foldsafe_kit`, `scripts/b2_train_local.py`).

## 4. Pool-popularity re-rank (E006 "v28", ours since kernel v3)

On the deduped top-60: `z(ranker score) + 0.15·(lsid + lpmid)` where
`pool_lsid/pool_lpmid` = ln(1+PubChem substances) / ln(1+PubMed articles)
row-aligned to the 710,701-row pool (`pid == row index`, 679,471 matched
PubChem). Generated candidates keep their slots; pool rows re-sort among
themselves. Measured: hide-all anchor 0.880→0.967 MRR, top1 208→238;
**LB 0.317→0.332** (public claimed ~+0.010). mu sweep on the anchor: 0.15
optimal (0.25 close); lsid-only worse (pmid matters); lotus/patent/synonym
channels add nothing. Arrays: `assets/pool_pop/`, redistributed as
`ravi11dec1990/casmi26-poolpop`.

## 5. Simulator z-fusion (E006 v4h/v29 recipe) — measured verdict 4 Nov: NEGATIVE on our base

Recipe: predict each candidate's MS/MS (ICEBERG = fragment-level sim; GLACIER =
single-stage, arXiv:2606.29161) at the query's adduct/instrument/CE bucket;
score = mean entropy similarity; fuse inside same-formula groups:
`z(pop-fused score) + 0.5·z(ice) + 0.5·z(gl)`, slot-preserving
(`rerank_multi`). GLACIER on [M+H]+-only spectra; [M+H]+-blind molecules get
N1A proxies: [M+NH4]+ M=prec−18.033823, [M−H2O+H]+ M=prec+18.010565−1.007276,
proxy prec = M+1.007276, peaks ≥ proxy-prec−1.5 dropped, relabelled [M+H]+.

Our A/B (hide-all anchor, both runners healthy, 239 preds/s local,
`scripts/b2_sim_rerank_ab.py`):

| base order | base MRR | best fusion | verdict |
| --- | --- | --- | --- |
| v3 shipped (full queries) | 0.967 | −0.021 (ice.5) … −0.030 (i+g) | net negative |
| v3 shipped (single-spectrum queries) | 0.890 | −0.006 … −0.011 | net negative |
| confidence-gated (fuse only margin<p10%) | 0.890–0.967 | −0.003 … −0.008 | gate does not rescue |
| **fz dot-product (weak base)** | 0.582–0.591 | **+0.080 (gl.5) … +0.093 (i1+g1)** | **strongly positive** |

Fix/demote accounting on the strong base: fusion fixes 2–11 wrong molecules
but demotes 9–18 correct rank-1s (simulators are MassSpecGym-trained —
timsTOF domain shift). The +0.03..0.07 public claims came from 0.358-0.42
bases — weaker than our v3. GLACIER > ICEBERG consistently.

**Decision: no slot for hand-set fusion.** The simulators' +0.08 signal on
weak bases is real → carry `ice_ex_mean`/`gl_ex_mean` (+ per-spectrum max/min)
as FEATURES into the retrained ranker (§6) and let the model learn the
trust boundary. Runners: `assets/iceberg/`, `assets/glacier/` (MIT; own RDKit
2025.03.6 site, subprocess-isolated; venv needs `tqdm`, `pyyaml`).

## 6. Eval protocol (the part everyone gets wrong)

- **Saturation trap:** on the plain np-examples anchor the engine is 250/250
  rank-1 — the analog channel identifies the truth through its ~55,599
  foreign-library spectra (kit `lib` column = source-library id, NOT a holdout
  flag). Hide EVERY spectrum of the truth (`Engine.run(exclude=mask_on_sid)`)
  before any ranking A/B. Baseline drops to 0.880 → discriminative.
- The hide-all anchor is a FITTING anchor (mu, fusion weights, gates) — its
  ΔMRR overestimates LB Δ (0.087 local → 0.015 LB for popularity).
- Difficulty knobs for population shaping: single-spectrum queries (0.890),
  fz ordering (0.58, LB-like). Negative-mode/NO-adduct molecules are
  simulator-blind by construction (ranker order kept).

## 7. Own-ranker spec (next; lit-review-backed, notes/LITERATURE.md §survey)

Retrain ranker_0 locally on OUR simulation (leave-one-structure-out, timsTOF
queries, truth spectra hidden — the RSNA "label iteration" analog):

1. `lambdarank_truncation_level` 30 → **25** (match MRR@25); keep binary
   `label_gain` (already [0,1] — audit confirmed correct).
2. **Simulator features**: ice_ex_mean / gl_ex_mean / per-spectrum max +
   coverage counts into the feature table (the §5 pivot).
3. **Hard negatives**: same-formula isomers + mass-window neighbors at
   ~1:100 hard:random (Facebook EBR: all-hard training cut recall 55%).
4. **logQ reweighting** by structure spectrum-count (2.54M spectra skew).
5. Optional: multiplicative popularity prior (MSNovelist-style) vs our
   additive mu — one-line A/B.
6. Gate: hide-all anchor MRR must beat 0.967 before any slot.
