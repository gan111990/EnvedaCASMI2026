# Public-code scan — Kaggle kernels, datasets, open source

## Review 9 Nov 2026 — .482/.483 claims and newer .484 external-library branch

User requested a fresh public-code review while engine-residual ref58153232
scores. Six sources and metadata pulled via the authenticated Kaggle API;
competition listing and full public leaderboard archived. This review opens no
new heldout query outcomes and starts no training, free kernel or scoring slot.
Artifacts: `assets/b2_run/public_review_20261109/`, including source hashes,
extracted readable cells, dataset manifests/configs and leaderboard cross-check.
One additional .482 mass-prior fork pull timed out; it is not reviewed here.

**Recommendation:** next reproduction candidate is Alex Chilton's .484
external-library recipe. First build a source-pinned free T4 smoke, count
which overlays actually run and validate the final file. This is a proposed
next experiment, not a measured gain, authorization for another scoring slot,
or a replacement for the pending engine-residual A/B. Keep our .473 control.

| Public notebook | Actual incremental code | Current author/team best (API snapshot) | Assessment |
| --- | --- | ---: | --- |
| [Helios .482](https://www.kaggle.com/code/heliosli/casmi26-0-482) | Same-formula graph/transformer fragment scorer; training structures frozen in place; strong-library gate; self-test | .495 | One blank dataset ref; requires rr3_config.json, encoder and checkpoint. Explicitly skips if config absent. No matching model dataset found in returned public owner listing. Dependency unresolved; team best does not verify this notebook. |
| [Roman .482](https://www.kaggle.com/code/romanrozen/0-482-casmi-from-peaks-to-structures) | Mass tail/head rules plus embedded LightGBM isomer ranker from 1/2-bond fragment and neutral-loss features; training structures frozen | .481 | Inference model/features embedded despite deleted kernel input. Code unchanged since our6Nov archive. Training/split provenance of embedded ranker not established by this review. |
| [Raja .483 ensemble](https://www.kaggle.com/code/rajrajak99/casmi26-apex-v2110-v5-neural-ensemble-483) | .65*z(public neural)+.35*z(bgunshui v5), stronger NP/document priors and promotion logic | .477 | Public v5 weights/config/source accessible; title .483 not supported by current author team best. Defaults to fast dummy commit; cannot use that as inference validation. |
| [Alex .484 + ExtLib](https://www.kaggle.com/code/alexchilton/casmi26-lb-0-484-peaks-to-structures-extlib) | Roman-style mass/isomer stack plus direct external measured-spectrum leader promotion | .484 | Strongest next reproduction candidate; all11 named datasets API-readable, library manifests/schema inspected. Exact notebook/version score remains unverified on our account. |
| [Özer .485+](https://www.kaggle.com/code/ozertuu/0-485-sota-casmi26-from-peaks-to-structures) | Same executable code as Alex except external-hit cosine threshold .85 instead of .80 | .482 | Higher title is not evidence of a higher score; only one code-line difference found. |
| [Peaks to Structures v2](https://www.kaggle.com/code/zz3t3rn41/casmi26-peaks-to-structures-v2) | External-library branch plus bgunshui v2 checkpoint and extra candidate handling | .481 | Useful comparison source, lower priority than faithful .484 reproduction. |

Author/team bests are not notebook-version scores. Other authors may reproduce a
recipe differently. No .482/.483/.484 recipe has been scored by us in this review.
All six embed exactly the same original engine notebook as our .473 control
(SHA d1e757c2...); shared helper sources also hash-identical. Gains claimed here
come from later layers/assets, not a newly published base engine. The .484
branch uses v1 plus optional auto-discovered private scorer, not our explicitly
pinned v1+long combination; do not describe it as an isolated extlib A/B against
our .473 or combine every layer with the pending residual model.

### External-library path: what actually runs

- `takumuhata/casmi26-extlib`: metadata inspected,200724 reference spectra,
  144924 rows in a separate structure/mass table. Dataset is labelled CC0;
  catalogue subtitle identifies merged GNPS/MassBank/MoNA. Source reference
  licenses/identity overlap still need auditing before an independent local
  ranking experiment. Counts are not novel metric identities or hidden recall.
- MassBank harmonized:139744 spectra; actual file has all requested columns.
  Overlay removes rows flagged `is_casmi_subset`. This flag alone is not proof
  that every query metric identity has been excluded from a local holdout.
- Runtime thresholds in Alex:cosine>=.80,>=4 matched peaks, same ion mode,
  precursor window10ppm+0.002Da,fragment tolerance.015Da. Existing library
  confidence>=.90 protects the current list. Header says .85 but code is .80.
- Adduct is not required to match. Source B reconstructs protonated/deprotonated
  precursor from exact_mass rather than using its supplied precursor/adduct.
  Source A reads real precursor. Query neutral mass is calculated but unused
  by the actual match loop. These are hypotheses for false positives, not a
  measured failure rate.
- Promotion only removes an identical SMILES string. It runs after prior
  metric dedup and can reintroduce tautomer/connectivity duplicates; metric-key
  hygiene must be checked in any operational wrapper. Silent per-reference/
  per-query exceptions mean COMPLETE alone cannot prove the layer ran.
- `ext_mass.parquet` has `mono_mass`, not `exact_mass`, and differs in row
  count from the spectral metadata. The current code bypasses its mass-table
  filter because exact_mass is absent; do not fix it by positional assignment.

The .484, Roman and Raja sources default to `COMMIT_MODE='fast'`: their
visible commit writes dummy candidates and skips real engine/neural stages.
Any reproduction must change to smoke/full validation and assert actual neural,
ranker and external-layer health before a scoring decision. Source metadata
includes inherited stale kernel-source fields; actual runtime reads and named
attached dependencies determine requirements.

### Public v5 checkpoint and model-evaluation scope

`bgunshui/casmi26-scorer-v5-model` is public,23.2MB uncompressed checkpoint,
width320/8heads/3layers/embedding320,200-epoch schedule (best187). Config,
model.py,data_audit,training_result and README downloaded. It uses the same
public spectrum/candidate training kit as our neural models; no DreaMS encoder.
The receipt explicitly says final_model.pt is refit on full data including
former validation identities. Its diagnostic MRR.6484 is not independent
validation of that final model, and our official-train panels overlap its
training population. Availability establishes an inference trial path, not
fresh heldout evidence or a .483 gain. No checkpoint training is needed to
reproduce the released ensemble.

Last pending-experiment check in this review:ref58153232 API PENDING at
07:34:48UTC9Nov; no score returned. Its original acceptance and ledger remain.


## Refresh 6 Nov 2026

**Scored outcome:** our `casmi26-evidence-gap-refresh` v2 returned **0.473**,
API COMPLETE, ref 58046593. New account best, +0.008 over the old 0.465 fork.
This is the returned score, not a notebook-title claim. Ledger and receipt are
updated; this version is the new public-base control. Scoring runtime was not
exposed in the submissions listing and is left unfilled.

API snapshot: top 0.536; largest tie 503 teams at 0.480; our best 0.465,
rank 1,464/4,832. Archived code + metadata under
`notes/public_kernels/refresh_20261106/`:

- `heliosli/casmi26-0-482`: two blank entries in returned dataset_sources;
  inspect unresolved dependencies before claiming reproducibility. Its title
  is not a returned score from our account. Author's current team best is
  0.490, which does not establish this notebook version's score.
- `flexonafft/casmi26-closing-the-evidence-gap`: 8 named dependencies; source
  describes fragment-check / neural-tail merge, document priors, a second
  long-schedule spectrum model, and leader-preserving consensus. Author's
  current team best 0.479. Public recipe improvements now extend beyond the
  old v3 + simulator description; do not spend a week reconstructing only
  the Oct-20 stack and assume that catches the band.

No refreshed fork has been pushed or submitted as part of this scan.

Execution follow-up 6 Nov: all 8 named dependencies of the flexonafft recipe
are accessible. Source-pinned operational wrapper built by
`scripts/build_refresh_kernel.py` and pushed as private free commit v1:
`ravi11dec1990/casmi26-evidence-gap-refresh`. Adds first-cell fallback,
isolated work directory and valid stage checkpoint copies; recipe logic stays
unchanged. Local tests verify all 25 upstream cells, the single ROOT adaptation,
and rejection of incomplete files. No slot spent at push. Visible commit is
the upstream 12-query smoke; it is not full hidden-scale validation.

**Neural checkpoint provenance resolved:** `sanpier/casmi-spectrum-model-v1`
now exposes train.py, prepare.py, config.json and environment.json; the long
model dataset exposes the same trainer and config_long.json. Downloaded trainer
copies are byte-identical (SHA256
6204c62462be4f686fa2e1d46d7d42b994c0087ee8e51fc84208e299d72081d2).
Long-model config uses only official train input and an empty external_paths
list; README identifies the public cache preparation notebook. This supersedes
the earlier specific concern that these two weights lack a published training
path, without asserting that every other dependency has been reproduced.
Provenance files and component-license notices are archived under
`assets/b2_run/public_refresh/provenance/`.

Additional current source archived under `refresh_20261106/roman/`:
`romanrozen/0-482-casmi-from-peaks-to-structures` v9 describes a timsTOF
mass-confidence layer and a same-formula physical-feature ranker with conservative
rails on top of the v22 recipe. It has nine named datasets and a deleted kernel
input in metadata, but the ranker model is embedded in the notebook: the deleted
input alone is NOT evidence that inference is asset-locked. Audit actual runtime
reads and training-code provenance before a future claim test. Its title is not
an account-returned score for us; author's current team best in the snapshot is
0.481. No fork or slot was spent on this source during the current refresh.

PubChemLite diagnostic: `scripts/m4_pclite_coverage.py`, verified CC0 metadata
from `franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints`. Scoped
mass-window metric canonicalization changes 913/21,931 supplied keys. Forced
main-pool-truth-removal coverage: opened NP-proxy test 32%, synthetic 0%, familiar
NP panel 96.8%; not hidden-test recall or a ranking gain. Its 6,930-bit arrays
cannot be used with our 10,226-bit FPNet bank. Fresh confirmation and a gated
scoring experiment are required before any catalogue-channel submission.

**Own-engine audit:** the library cache used by our kernel is the public
FPNet-training rebuild with raw spectra and lib=0 placeholders. It is not the
reference engine's cleaned, source-labelled cache. Fourteen NP anchor metric
keys also have SID aliases missed by the previous hide-all lookup. These
must be resolved before ranker fitting; see docs/EXECUTION-PLAN.md (6 Nov).

Scanned 20 Oct 2026 (16 kernels pulled and read, LB cross-referenced by author),
**re-scanned 29 Oct** (band moved; new best base). Key kernels archived in
`notes/public_kernels/`. Real scores below are the authors' **leaderboard entries**
(`notes/lb/`), not title claims.

## 0. Update 3 Nov evening: our v3 engine scored 0.317

`ravi11dec1990/casmi26-b2-engine` v2 (ref 57945218) runs `Engine` + `ranker_0.pkl`
with `EngineCfg(generate=True)` and `ModelBank(fpnet_0, fpnet_1)`, compute-at-rerun.
Public **0.317**, +0.038 over our dot-product kernel (0.279) and 0.041 short of the
public FPNet card (0.358).

What that settles from the list in §5:
- Item 2 (a trained fingerprint ranker) is no longer missing. The dot-product
  kernel was one feature (`fz`) of this engine. Local n=20 with own spectra hidden:
  ranker MRR 0.917 vs dot product 0.644 in-pool; generation recovers 10/20 (MRR 0.266)
  with the truth dropped.
- Item 5 (ChEBI tail) was scored. Submissions API: pool v2 **0.278** vs 0.279.
  The 0.269 first written into `notes/cv_lb.csv` does not match the API.

What is still missing, in order, on this same candidate list:
1. ~~Pool-popularity re-rank~~ **resolved 4 Nov**: the arrays live in
   `dmitriigluzdov/casmi26-pubchem-popularity-prior` (not in v2-pool). Local refit
   on the hide-all 250 anchor: mu=0.15 optimal, +0.087 MRR (0.880→0.967, top1
   208→238), easy population untouched. Shipped in `casmi26-b2-engine` v3.
   Bonus channels measured NOT worth it: lsid-only worse, lotus/patent add nothing.
2. The v4n feature families wrapped around this engine (the 0.358 → ~0.42 step).
3. GLACIER/ICEBERG z-rerank (item 1 below), then the gated PubChem channel (item 4).

**Local-eval trap (measured 4 Nov):** the engine saturates 250/250 rank-1 on the
np-examples anchor because the analog channel identifies the truth through its
foreign-library spectra (all 250 structures also occur in ~55,599 spectra
elsewhere, and the kit's `lib` column is a source-library id, not a holdout
flag). Any ranking A/B on this anchor must hide EVERY spectrum of the truth
(`Engine.run(exclude=mask_on_sid)`); that protocol (baseline MRR 0.8796) is the
fitting anchor for re-rank work. `scripts/b2_poolpop_ab.py` implements it
(B2_AB_MODE=np B2_AB_HIDE=1).

## 0. Update 30 Oct: what our 0.465 fork actually is

Claim-test result: fork scored **0.465** (author 0.466, Δ −0.001). But
`execution_receipt.json` from our run: `is_full_run: false, processed_molecules: 12`.
**The recipe is a cache-assembler**: the engines (FPNet rankers, GLACIER/ICEBERG
scoring, PubChem promotion) ran on the author's side; the kernel assembles frozen
artifact lists shipped inside its datasets. Our 20-minute run recomputed 12 molecules.
Implications:
- The assembly layer (frozen lists + rerank weights + gates) is the cheap surface to
  modify; the engine layer is not running and cannot be improved without full runs
  (the flexonafft v80 class, ~6–9 h T4×2).
- The frozen final lists are **median-1 candidate** (mean 1.72/25, ≥75% single-SMILES
  rows) — an extremely confident top-1-bet shape. Under MRR@25 this leaves pure upside:
  appending deduped candidates can never lower the score. Their lists + our S0 tail =
  the hybrid-padding kernel (`casmi26-s1-hybrid-pad`, ready 30 Oct; base order
  preserved 400/400, mean candidates 1.72 → 23.95).
- Frozen artifacts live in our pack: `weights/fork_base/` (baseline_submission.csv +
  frozen_candidate_evidence.parquet, 688 rows with metric_key/ice/gl/rank columns —
  usable offline for assembly experiments without any Kaggle run).

## 0. Update 29 Oct: the band moved again

- Best public base is now `sanpier/pubchem-neural025-lb-0-466` — **author-verified
  0.466**, "PubChem + Neural025" recipe (their own `casmi-spectrum-model-v1` +
  `catalogue-experiment-saner` datasets + the dmitriigluzdov assets). Notebooks
  archived: `notes/public_kernels/sanpier-pubchem-neural025-lb0466.ipynb`.
  Forked 29 Oct as `ravi11dec1990/casmi26-fork-neural025-claimtest`
  (deps enumerated via `kernels pull --metadata`; pinned docker image preserved).
- LB velocity: biggest tie band 0.456 (20 Oct) → 0.464/326 teams (25 Oct) →
  **0.477/268 teams (29 Oct)**; gold cutoff 0.454 → 0.472. The E006 lineage below
  is now two generations old — kept for mechanism reference only.
- `kernels pull <slug> --metadata` is the canonical way to enumerate a public
  kernel's dataset dependencies (its glob-based asset discovery is too tangled
  to reverse-engineer reliably).

## 1. Where the public score actually comes from (the fork tree)

```
[0.239] prvsiyan/analog-propagation            (analog propagation baseline)
   |-> [0.339] haideptry 4-channel retrieval + neural FP ranker (V17, LB 0.433)
   |-> [0.358] ahmedberatozer FPNet 6,930-bit deep fingerprints + LightGBM
   |     |-> v3/v4b models, v4n engine 1  (~0.36-0.42 line)
   |-> [0.373] dmitriigluzdov adds ICEBERG + GLACIER rerankers
   |-> [0.386] seyitkaangunes engine fusion (BIO + AFIX dual rankers)
   |-> [0.409] dmitriigluzdov PubChem popularity prior (105M substances)
   |-> [~0.42] "v4n fusion + PubChem" family (huseyinemreaksoy 0.421 ...)
   |-> [0.436] flexonafft v80 recipe  <-- THE BASE EVERYONE RIDES
   |-> [0.442] E006 (antriksharya e2rank2; canqiang window-40 reproduction)
   |-> [0.446] + PubChem promotion rel>150   (seyitkaangunes)
   |-> [0.452] + N1A GLACIER NH4/water-loss proxies + ChEBI CC-BY swap (seyitkaangunes)
   |-> [0.455-0.456] the medal tie bands (~620 teams; saddle/dossier variants)
```

Authors' real LB entries: Hongbin Gu 0.456, Xander 0.456, Maman Salto 0.456,
Seyit kaan Gunes 0.456, Ahmed Berat Özer 0.455, wang penghua 0.455, Dmitrii
Gluzdov 0.455, Igor Zharov (flexonafft) 0.454, easonyanyan 0.455, Octavi Grau
0.456, Raja Rajak 0.451 (his "Apex v180" title claims more — title inflation again).
Skill §1/§2 fully confirmed: the 0.45 band is adoption, not invention.

## 2. The v80/E006 recipe (what the 0.455 crowd actually runs)

From seyitkaangunes E006+ChEBI (0.452) pipeline doc and canqiang's cell-exact v80
reproduction:

```
Engine 2 (subprocess): two-ranker (BIO+AFIX) over COCONUT + ChEBI/LIPID MAPS + train
Engine 1 (subprocess): ahmedberatozer v4n — FPNet 6,930-bit FP + LightGBM, ~711k pool,
                       generated candidates, top-60, pool-popularity re-rank
PubChem channel (subprocess): f·z + 0.25·(log1p SID + log1p PMID) prior, non-pool only
ICEBERG + GLACIER: z-score rerank of every candidate from all three sources
                   final ≈ z(ranker) + 0.5·z(ICEBERG) + 0.5·z(GLACIER)
N1A: GLACIER on [M+NH4]+ / [M-H2O+H]+ converted to [M+H]+ proxies when no [M+H]+
Gated PubChem merge + promotion to rank 1 when PubChem rel > 150
Reciprocal-rank fusion of engines; GLACIER re-rank inside same-formula groups
Metric-identity fusion: one vote per metric key per engine, 40-candidate window
E006 delta: ICEBERG fallback where GLACIER has no scores
Tail: dedupe on official metric identity, fill slots
```

"Window 40" = candidate window for metric-identity fusion, not a ppm window.

## 3. Component inventory (all public datasets, 20 Oct)

| Dataset | Size | Role |
| --- | --- | --- |
| `prvsiyan/coconut-casmi26-candidates` | 148 MB | COCONUT 2.0 pool + fingerprints |
| `prvsiyan/casmi26-fp-models-v2/v4/v6` | 0.27–2.6 GB | fingerprint rankers (single/merged/ensemble) |
| `prvsiyan/casmi26-ranker-features` | 10 MB | candidate-ranker training features |
| `ahmedberatozer/casmi26-v4b-models` / `fpnet-full1` / `v3-models` | 0.19–1.2 GB | FPNet engine weights |
| `ahmedberatozer/casmi26-iceberg` | 64 MB | ICEBERG runner |
| `ahmedberatozer/casmi26-glacier` | 56 MB | GLACIER runner |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` | 2.65 GB | 105M PubChem SID+PMID prior |
| `sergiomalv/casmi-chebi-lmsd-structures` | ~98k strucs | ChEBI/LIPID MAPS CC-BY 4.0 tail |
| `kitopl/casmi-2026-scoring-keys-and-contamination-map` | — | metric keys (we rebuilt: 274,195) |
| `kitopl/casmi-2026-candidate-pool-fingerprints` | — | COCONUT+train pool |
| `samartalwar/casmi-2026-spectral-library-massbankharmonized` | 38 MB | harmonized MassBank |
| `kozykappa/casmi26-formula-and-fragmentation` | 12 MB | formula & fragmentation features |
| `casmi26-offline-rdkit-2026033` | — | pinned RDKit wheel |

Licenses mostly unstated (usability 0.625 on ahmedberatozer's). The ChEBI swap was
done explicitly for CC BY 4.0 compliance — check the Rules' external-data license
wording before attaching any of these to a scored kernel.

## 4. Open-source engines behind the names

- **GLACIER** — "Rethinking Mass Spectrum Prediction as an Object Detection Problem",
  Coley group, [arXiv:2606.29161](https://arxiv.org/abs/2606.29161) (Jun 2026, v2 Oct).
  Single-stage forward simulator, faster + more accurate than ICEBERG (70.0% top-1
  retrieval on their benchmarks). Code: [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred)
  (GLACIER, ICEBERG, MARASON, SCARF). Predominantly an [M+H]+ scorer — the public
  N1A trick proxies [M+NH4]+ / [M-H2O+H]+ queries into [M+H]+.
- **DreaMS** — Bushuiev et al., Nature Biotechnology 2026
  ([paper](https://www.nature.com/articles/s41587-025-02663-3),
  [pluskal-lab/DreaMS](https://github.com/pluskal-lab/DreaMS)). Self-supervised
  spectral foundation model; precomputed pool embeddings (`dreams_np_*.npy`) used as
  a retrieval channel. Note: pluskal's library is inside our train table already.
- **ICEBERG** — Coley group fragment-level simulator; now the *fallback* engine.

## 5. What we are missing (ranked by leverage)

1. **Forward-simulation rerankers.** Our ladder parked ICEBERG under "Later". Public
   evidence: worth ~+0.03-0.07 as a z-score reranker over ALL channels (not just
   isomer groups). GLACIER > ICEBERG and both are attachable, not trainable.
2. **A trained neural fingerprint ranker.** Our S2 = "MIST-style, train ourselves".
   Public: FPNet-style 6,930-bit FP + LightGBM with public checkpoints exists
   (ahmedberatozer v4b). Claim-test before training anything.
3. **DreaMS embedding channel.** Not in our ladder at all; precomputable offline for
   any pool; cosine in embedding space as an additional retrieval/fusion vote.
4. **PubChem popularity prior + gated promotion.** Our hard rule #5 ("no PubChem")
   is too blunt. Measured public deltas: prior at 0.25 weight (+~0.02), rel>150
   promotion (+~0.01), vs kitopl's unfiltered-padding ablation (negative). Correct
   rule: no *unfiltered isomer padding*; *gated, popularity-weighted* PubChem helps.
5. **ChEBI/LIPID MAPS CC-BY tail pool** (98k structures). Cheap pool addition.
6. **Adduct proxy conversion** ([M+NH4]+/[M-H2O+H]+ → [M+H]+) so GLACIER covers
   non-protonated molecules. Our tier system covers matching; proxies add coverage.
7. **Reciprocal-rank + metric-identity fusion across engines** with per-engine votes
   in a 40-candidate window — a cleaner version of what our tier/key merge does.
8. **Process isolation per engine** (dependency clashes: pinned RDKit vs engine
   package pins — one kernel runs three casmi environments in subprocesses).

## 6. Playbook verdict (updated 24 Oct with RSNA final results)

- The 0.455 band is a **fork crowd on flexonafft v80**. All 16 datasets are public,
  no private locks. Skill §2: claim-test the base, fork + free sample run, then decide.
- **But the RSNA post-mortem rewrites what this means** (kaggle_skill.md v1.2 §1/§10,
  RSNA `docs/CAMPAIGN-RETROSPECTIVE.md`): in RSNA the same reading — "the 0.951+ top is
  asset-locked" — was WRONG. The top-10 played **label engineering**, a game that never
  shows in public kernels because nobody publishes labels early. "No public path above X"
  can mean the technique lives in private pipelines, not that none exists.
- **CASMI translation:** the fork band tops out at ~0.456 while the LB head is 0.495 —
  a ~0.04 gap, the same shape as RSNA's private-technique gap. The invisible-game
  candidates here: **candidate-pool engineering** (NP catalogues beyond COCONUT/ChEBI,
  analog generation), **timsTOF-domain-adapted scoring** (public FPNet rankers trained
  on mixed libraries; fine-tuning on our 1.15M timsTOF refs is the "label iteration"
  analog), **deeper GLACIER rerank coverage** (public caps at a 40-60 candidate window),
  and **holdout-fitted calibration** (the crowd's rel>150 / 0.25 prior / window-40
  parameters were tuned on the public LB; ours can be fitted on the 250-structure
  anchor instead).
- **Tie-band math (skill §6.6/§6.8):** ~620 teams sit at 0.451–0.456. RSNA's public→
  private shift was −0.015 for everyone and nothing reshuffled in favor of tie-band
  residents — being IN the band is a lottery, and stacking more same-family E006
  variants adds ≈ nothing (winner-confirmed). Forking the base is the ENTRY TICKET
  (it clears bronze 0.438 and reaches silver/gold edge publicly); medaling requires
  margin ABOVE the band, which means moving the best MEMBER (pool/scoring quality),
  not the blend.
- Watch `flexonafft` and `seyitkaangunes` kernel versions + the `casmi26-*` dataset
  list weekly (`pull_leaderboard.py` cadence) for asset windows and recipe bumps.
