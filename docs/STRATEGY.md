# CASMI 2026 — research, models, and execution

Local path: `/media/ganga/Kaggle/EnvedaCASMI2026-MoleculeIDFromMassSpectra`  
Reference repo: `/media/ganga/Kaggle/RSNA-KneeAbnormalityDetection`  
Competition: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra

Today: **6 Oct 2026**. Enter by **7 Dec 2026 23:59 UTC**. Final submit **14 Dec 2026 23:59 UTC**.

---

## 1. Problem

Predict the 2D structure of a small molecule from its LC-MS/MS spectra. The hidden test is unpublished timsTOF data Enveda acquired for this challenge: natural products and their analogs. Training mixes open spectral libraries with Enveda-180, a large synthetic timsTOF set.

The submission is a ranked list, not a single SMILES. For each `molecule_id`, up to 25 candidate SMILES, best first, joined by semicolons. The score is mean reciprocal rank at 25. Kaggle's metric name is `CASMI: Mean Average Precision`; with one relevant structure that is the same number. Details and rejection rules: [notes/METRIC.md](../notes/METRIC.md).

A hit at rank 1 is worth as much as 25 hits at rank 25. Duplicate tautomers and near-duplicate isomers burn the slots that create the score.

### What the local files actually contain

Measured 6 Oct 2026. Full tables in [notes/DATA.md](../notes/DATA.md).

| Split | Spectra | Molecules | Instrument |
| --- | ---: | ---: | --- |
| Train | 2,539,608 | 275,810 structures, 51,291 formulas | mixed; timsTOF is enveda-180 + 250 NP examples |
| Test | 1,213 | 400 | timsTOF only, precursor m/z 245–460 |

Each test molecule has 1–9 spectra (median 3), often more than one adduct or collision energy, sometimes both ion modes. The model emits one list per molecule.

Press-release round numbers (~2,500 test spectra, ~184,330 Enveda-180 molecules) do not match the file. Trust the parquet.

### Competition constraints

Confirmed from the Kaggle API on 6 Oct 2026 unless noted.

| Rule | Value |
| --- | --- |
| Type | Featured, kernels submissions only |
| Entry / team merger | 7 Dec 2026 23:59 UTC |
| Final deadline | 14 Dec 2026 23:59 UTC |
| Team size | 5 |
| Submissions | 5 per day |
| Output | `submission.csv` with `molecule_id,smiles` |
| License on the competition data | CC BY-NC 4.0 |
| Prizes | $50,000: 16k / 12k / 9k / 7k / 6k |
| Points and medals | yes |
| Internet in the scored notebook | disabled (public notebooks ship an offline RDKit wheel; re-read Rules for the hour cap) |
| Metric pin | RDKit 2026.03.3 tautomer canonicalization, then InChIKey14 |
| Our train box | same GPU machine as RSNA when a model needs it; S0 retrieval is CPU |

**Do not train inside the scored notebook.** Build the index and any weights locally, attach them, and only retrieve and rank at submit time.

Read the Rules tab before sending any spectrum or structure from this dataset to a hosted API. The RSNA competition treated that as transmitting competition data.

Winning methods are to be open-sourced, and Enveda intends to keep the test as a standing benchmark (Business Wire, 15 Sep 2026).

---

## 2. Hard constraints from the data

1. **Instrument match is narrow.** Every test row is timsTOF. The only timsTOF training spectra are `enveda-180` (182,941 synthetic structures) and `enveda-np-examples` (250 structures). GNPS, MassBank, MoNA, RIKEN, and the rest are mostly Orbitrap or QTOF.
2. **Chemistry match is the opposite.** The test is natural products and analogs. enveda-180 is synthetic. The 250 NP examples are the only slice that matches both instrument and chemistry, and every one of those structures also appears in other libraries (55,599 spectra). Dropping the library tag does not drop the answer.
3. **Hold out structures, then prove the index cannot exact-match them.** Same role as the RSNA gold-leakage rule.
4. **Precursor mass is biased, not noisy in a symmetric way.** Median error +1.54 ppm on the NP timsTOF slice, +0.98 ppm on enveda-180. Shift the window. Widening it pulls in isomers.
5. **Fuse spectra before ranking.** A molecule with nine spectra still gets one list of 25.
6. **Dedup on the metric key**, not on the shipped `inchikey14` and not on raw SMILES text.
7. **Catalogue ranking beats de novo** on every public number we trust. De novo fills leftover slots.
8. **PubChem isomer padding hurts; gated PubChem helps.** Unfiltered isomer
   padding dropped Class-2 MRR 0.521→0.350 (kitopl ablation). But the public 0.44+
   family gains from a **gated** PubChem channel: popularity prior
   `0.25·(log1p SID + log1p PMID)`, promotion to rank 1 only when PubChem `rel>150`,
   non-pool structures only. Both facts stand — the gate is the difference.
   Full inventory of what the 0.455 fork crowd runs: [notes/PUBLIC-CODE.md](../notes/PUBLIC-CODE.md).
9. **Log CV against LB** in `notes/cv_lb.csv`. If the NP holdout and the public score diverge, stop tuning the holdout.
10. **RDKit in the notebook is a wheel**, version 2026.03.3. A newer or older tautomer enumerator silently changes the metric.

---

## 3. Where the public score is coming from

Code-tab cards around 6 Oct 2026, not an official leaderboard export:

| Notebook | Public score seen | Idea |
| --- | --- | --- |
| Analog propagation baseline | 0.335 | nearest spectral neighbor, then analogs |
| Four-channel / quad-channel rankers | ~0.328 | several evidence channels, then a ranker |
| Analog ranker titled 0.336 | card 0.319 on one version | same family; title and scored version differ |
| Community analog ranker | 0.236, T4×2, 55 min | fingerprints + offline RDKit + extra candidate sets |
| Plain retrieval | 0.174 | spectral match without the analog step |

**Leaderboard velocity (weekly snapshots, `scripts/pull_leaderboard.py`):**

| Date | Teams | Top | Gold | Silver | Bronze | Biggest tie band |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 20 Oct | 3,635 | 0.495 | 0.454 | 0.445 | 0.438 | 177 @ 0.456 |
| 25 Oct | — | — | 0.464 | 0.456 | 0.441 | 326 @ 0.464 |
| 29 Oct | 4,307 | 0.516 | 0.472 | 0.465 | 0.452 | 268 @ 0.477 |

The fork band compounds roughly **+0.01/week** — a static fork decays from gold to
bronze in about a week. Re-pull the distribution and re-identify the best public
base immediately before any fork attempt; the E006/0.452 analysis of 20 Oct was
already two generations stale when Track A started (best base on 29 Oct:
`sanpier/pubchem-neural025-lb-0-466`, author-verified 0.466, all 7 datasets public,
forked as `casmi26-fork-neural025-claimtest`). Before building S1 from scratch, run the claim-testing ladder from
`/media/ganga/Kaggle/kaggle_skill.md` §2 over the top public kernels (grep for asset
locks, fork, free sample run; slots only if a true claim changes decisions).

The jump from ~0.17 to ~0.33 is the analog step, not a bigger backbone. S0 exists to measure a clean retrieval floor. S1 copies the analog ranker. A new network is justified only after both have a public LB and an honest NP-holdout MRR.

Class language used by those notebooks: Class 1 is a molecule whose structure is already in a library; Class 2 is a novel structure that has to be ranked out of a formula/mass neighbourhood. The host has not published the test mix. Build both channels and score them separately on the holdout.

---

## 4. Model ladder

**9-Nov campaign constraint (user):** reproduce Alex's public recipe once as an
instrumented reference, then pursue measured independent improvements. No serial
fork/weight loop. Source/pool novelty and actual deployed-stage errors determine
whether the next substantial intervention is external spectral evidence, gated
NP/analog coverage, or candidate-aware timsTOF scoring. Freeze matching supervised
folds and a genuinely untouched confirmation before new training claims; public
full-refit checkpoint overlap must be accounted for. The public reference is a
baseline. Advancement requires new coverage or better ranking under comparable
exclusions, plus deployment and returned-score evidence. Execution contract in
`assets/b2_run/alex_reproduction_v1/research_contract.json` and the current plan.


Train or index **one family at a time**. Parallel GPU jobs only when `nvidia-smi` shows the headroom.

| ID | Model | Where it runs | Role |
| --- | --- | --- | --- |
| **S0** | Peak cosine retrieval. timsTOF index first, public libraries as a second channel. Top 200 peaks. Precursor window centered at +1.5 ppm. | CPU | Floor + private holdout harness. Submit first. Built (cross MRR 0.9133). |
| **S1** | **Claim-test the public E006/v80 base** (skill §2 ladder: grep assets → fork → free run → decide). All 16 datasets it rides are public. Our value-add on top: metric-key hygiene (274,195 keys), 250-structure holdout discipline, NP-specific tuning. | CPU + attached packs | The scoring path to the 0.44+ medal band |
| **S1b** | If building ourselves: FPNet-style fingerprint ranker over COCONUT+train+ChEBI pool. Public checkpoints exist (`casmi26-v4b-models`) — attach before training. | CPU | Fallback if the fork path fails |
| **S2** | Forward-simulation rerank: GLACIER (arXiv 2606.29161, [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred)) z-scored over all channels, ICEBERG fallback, N1A adduct proxies ([M+NH4]+/[M-H2O+H]+ → [M+H]+). Worth ~+0.03–0.07 public. | T4 | The rerank layer the whole 0.45 band uses |
| **S3** | **FIORA** positive-mode scratch model trained on the frozen10k-identity panel, best epoch29. Fixed.25 same-formula integration passes600-identity engine-proxy confirmation: MRR+.007870, CI[+.003842,+.012699], NP+.011407. Full-stack transfer API-verified8Nov: .472 vs .473 control (ref58099256), no gain. Head-only followup is exploratory: fresh200 proxy+.003333, CI[0,+.0075], NP0; strict gate fails; head-only v1 ref58112206 API COMPLETE/public.473, matches control at displayed precision. No measured gain; fixed.25 trial closed. Earlier ~64–65% retrieval claim remains withdrawn. See notes/FIORA.md | CPU/T4 | Component gain did not transfer; keep.473, head-only.473 matched control; retain original refresh v2, fixed-model A/B closed |
| Skip for now | Training a PRISM-scale foundation model | — | We do not have a billion spectra or the months |
| Skip for now | Unfiltered PubChem isomer expansion | — | Measured to lower Class-2 MRR (gated channel is S1 territory) |

**Active transfer A/B, 9 Nov:** larger DreaMS fingerprint fusion failed its
development gate; candidate-aware DreaMS features also failed against the
engine-only residual ranker. The selected fixed192-tree engine-only model
passed600-identity confirmation (+.016833 MRR,95% CI[+.007836,+.026574]).
A discovered double-log popularity mismatch limits that original comparator;
the same model also gains on a corrected native-prior baseline on the now-opened
panel (+.016472), a diagnostic rather than new confirmation. Actual .473-stack
shadow reproduces control exactly; active T4/local parity and output contracts
pass. Version2 submitted once, ref58153232,API PENDING. Keep refresh v2 .473
until a returned score. No full-stack or hidden-test gain claimed.
See [DREAMS.md](../notes/DREAMS.md).

S0 index:

```
query spectra for one molecule_id
  → adduct-matched timsTOF references inside the shifted m/z window
  → sqrt-intensity peak cosine (src/casmi/spectra.py), top 200 peaks
  → max across the query's spectra
  → one score per metric InChIKey14
  → 25 SMILES
```

S1, once S0 has a public number:

```
S0 neighbor
  → candidates: COCONUT 2.0 + train structures, 100–1300 Da, no salts,
    deduped on the metric key
  → 10 ppm window around precursor × (1 + 1.5 ppm)
  → drop PubChem
  → rank by similarity to the neighbor, not by "another isomer of the neighbor"
  → 25 SMILES
```

---

## 5. Strategy after the RSNA finals (added 24 Oct 2026)

The RSNA campaign closed 22 Oct: **0.957 public → 0.942 private, outside the medals**.
The post-mortem (RSNA `docs/CAMPAIGN-RETROSPECTIVE.md`; playbook v1.2+) changed three
assumptions this repo was built on:

1. **The visible game is not the whole game.** RSNA's top-10 won on label engineering —
   a technique that never appears in public kernels. The analogous gap here: the public
   fork band tops at ~0.456 while the LB head is **0.495**. Assume that ~0.04 is a
   private-technique gap (pools / domain-adapted scoring / rerank depth), not asset locks.
2. **Tie bands are lotteries.** ~620 teams sit at 0.451–0.456; RSNA's private shift
   (−0.015, uniform) redistributed the identical-score bands by earliest-achievement.
   Fork-quality gets us INTO the band; only a better MEMBER (not blend variants —
   same-family ensembles measured ≈ nothing private) gets us ABOVE it.
3. **The anchor set is for fitting, not just scoring.** RSNA's single cheapest missed
   trick (+0.010) was calibrating against the gold anchor they already held. Our
   250-structure holdout is currently eval-only — same trap. Windows, tier penalties,
   fusion weights, prior/promotion gates get FITTED on it, and the crowd's public-LB-
   tuned constants (rel>150, prior 0.25, window 40) are re-fit, not inherited.

**Dual-track plan (this supersedes the "copy the analog ranker" framing):**

| Track | What | Why (evidence) |
| --- | --- | --- |
| A. Entry ticket | ~~Submit S0~~ **done 24–25 Oct, public 0.1–0.2 as predicted** (floor + infra proof). Now: claim-test the current best public base — forked `sanpier/pubchem-neural025-lb-0-466` (verified 0.466) as `casmi26-fork-neural025-claimtest`; when its free run completes, score its output on OUR 250-holdout before any slot | Forks clear the band on arrival; free runs verify; slots only for measured deltas; band velocity means the fork target must be re-checked weekly |
| B. Margin above the band | B1 pool engineering (ChEBI/LOTUS/NP catalogues, license-checked), B2 timsTOF domain adaptation of the FP-ranker (fine-tune on our 1.15M timsTOF refs — the "label iteration" analog), B3 deeper GLACIER coverage than window-40, B4 holdout-fitted calibration of every gate | RSNA winner pattern: single-member quality via inputs+labels ≫ blend composition; 2–4 iteration rounds, each an LB-class measurement |
| C. Discipline | Two diverse finals picks (RSNA: most-diverse pick was also the best private); sample-verify every kernel; never submit unverified (RSNA lost ~6/20 slots to infra); keep climbing the PUBLIC LB to the last week; **constraint audit** — the "no hosted APIs" rule is inherited from RSNA, verify against CASMI's competition-specific rules/Q&A once (skill v1.5 lesson) | Skill §3/§6, all winner-confirmed |



## 6. Copy the RSNA operations, not the RSNA model

| RSNA | Here |
| --- | --- |
| `docs/STRATEGY.md`, `PIPELINE.md`, `EXECUTION-PLAN.md` | same roles |
| `notes/cv_lb.csv` | same; columns in the file header |
| `scripts/build_kaggle_pack.sh` | pack `src/casmi`, the RDKit wheel, and the index |
| `scripts/push_kaggle.sh` | dataset version, then `kaggle kernels push` |
| Internet-off T4 kernel | `notebooks/kaggle_kernel/kernel-metadata.json` |
| Reports used only as labels | There is no report. Spectra are the input and the index. |
| Gold-58 scored out of fold | 250 NP structures removed from the index by key |
| Do not vendor numpy / torch | Same. Do vendor RDKit 2026.03.3, which the image lacks. |

Training runs locally on the machine's RTX 4070 Ti SUPER (`.venv-gpu`; see AGENTS.md). The old `casmi-gpu` SSH alias is dead and `scripts/sync_to_remote.sh` has been removed.

---

## 7. Execution sequence

### This week

1. Rules are already accepted on this Kaggle account (`userHasEntered` on 6 Oct). Re-read the hour limit and the external-data paragraph before the first real submit.
2. `python scripts/smoke_local.py` and `python scripts/validate_submission.py`.
3. Install RDKit **2026.03.3** locally, or use the public wheel. Build the metric-key column. Until that exists, an `inchikey14` MRR is a debug number.
4. Write the structure holdout and the S0 index. Spec: [PIPELINE.md](PIPELINE.md).

### Then

1. S0 on the holdout. If adduct-matched timsTOF cosine cannot rank a known NP structure near the top when that structure's *other* spectra are still in GNPS, the peak matching is wrong. Fix that before any network.
2. Pack, push, submit S0. Record public LB, holdout MRR, runtime.
3. S1: claim-test the public E006/v80 base ([notes/PUBLIC-CODE.md](../notes/PUBLIC-CODE.md)) — fork, free sample run, verify its holdout behaviour against our 250-structure split, then decide fork-vs-build. Submit when our holdout moves, not when the code runs.
4. S2 GLACIER/ICEBERG rerank layer and S3 DreaMS channel only after S1 has a public score. Ensemble by rank average of families whose holdout errors differ.
5. Freeze new families by 7 Dec. 8–14 Dec is for selecting the two kernels, not for a new architecture.

### Two notebooks, same as RSNA

- **Accuracy:** S1, plus S2 if it wins different molecules. Write `submission.csv` as soon as the first full pass exists, then replace it.
- **Fast fallback:** S0 index only, so a timeout still produces a legal file.

---

## 8. First commands

```bash
python scripts/smoke_local.py
python scripts/validate_submission.py
# full metadata recount, a few minutes, peak arrays skipped:
python scripts/profile_tables.py
```

CPU packages are in `requirements.txt` (venv at `.venv/`, pinned `rdkit==2026.3.3` on PyPI = the 2026.03.3 scorer pin). Keep a CUDA env separate if S2 training starts; do not install CUDA torch into a notebook-matching CPU venv.

`kaggle-submit-s0.ipynb` exists (20 Oct): loads the pack index, retrieves, writes a checkpoint-safe `submission.csv` (local dry run: 400 rows, 0 placeholders, 97 s). `scripts/push_kaggle.sh` stages the offline pack dataset then pushes the kernel. The push spends no slot. `kaggle competitions submit` does. Description write-up, the commit-run check, and the hidden-test rerun: [SUBMISSION.md](SUBMISSION.md).
