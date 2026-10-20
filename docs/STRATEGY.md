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
8. **PubChem isomer dumps hurt** the current public analog ranker (Class-2 MRR 0.521 → 0.350 on the kitopl write-up). COCONUT plus the train structures is the pool to start from.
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

**Leaderboard distribution, 20 Oct 2026** (`notes/lb/distribution_2026-10-20.json`,
weekly snapshots via `scripts/pull_leaderboard.py`): 3,635 teams, top **0.495**,
median **0.352**, gold **0.454** / silver **0.445** / bronze **0.438**; largest tie
bands 177 teams at 0.456 and 171 at 0.451 (public-fork crowd). The 6-Oct card table
above is now stale context: the ~0.33 analog band is the median, and medal territory
is ~0.44+. Before building S1 from scratch, run the claim-testing ladder from
`/media/ganga/Kaggle/kaggle_skill.md` §2 over the top public kernels (grep for asset
locks, fork, free sample run; slots only if a true claim changes decisions).

The jump from ~0.17 to ~0.33 is the analog step, not a bigger backbone. S0 exists to measure a clean retrieval floor. S1 copies the analog ranker. A new network is justified only after both have a public LB and an honest NP-holdout MRR.

Class language used by those notebooks: Class 1 is a molecule whose structure is already in a library; Class 2 is a novel structure that has to be ranked out of a formula/mass neighbourhood. The host has not published the test mix. Build both channels and score them separately on the holdout.

---

## 4. Model ladder

Train or index **one family at a time**. Parallel GPU jobs only when `nvidia-smi` shows the headroom.

| ID | Model | Where it runs | Role |
| --- | --- | --- | --- |
| **S0** | Peak cosine retrieval. timsTOF index first, public libraries as a second channel. Top 200 peaks. Precursor window centered at +1.5 ppm. | CPU | Floor. Submit it. |
| **S1** | Analog ranker. Nearest neighbor, then COCONUT+train candidates in a shifted 10 ppm window, deduped on the metric key, ranked by fingerprint similarity to the neighbor plus adduct-matched cosine. | CPU + attached fingerprints | Copy the public 0.33 pack |
| **S2** | Spectrum → fingerprint (MIST or a small transformer), then Tanimoto rank inside the same pool. | GPU train, CPU or T4 infer | The channel that can beat a pure analog of the neighbor |
| Later | ICEBERG or another forward simulator as a reranker on the top ~200 candidates | T4 | Only if S2's errors are "right pool, wrong order" |
| Later | DiffMS / MADGEN-style generator | GPU | Slots 15–25 when the pool recall is short |
| Skip for now | Training a PRISM-scale foundation model | — | We do not have a billion spectra or the months |
| Skip for now | PubChem isomer expansion | — | Measured to lower Class-2 MRR |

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

## 5. Copy the RSNA operations, not the RSNA model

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

Remote GPU, when S2 needs it, uses the same SSH pattern as [the RSNA strategy](../../RSNA-KneeAbnormalityDetection/docs/STRATEGY.md) section 7. Host alias `casmi-gpu`. `scripts/sync_to_remote.sh` pushes code only. Data is small enough to rsync on purpose; it is excluded by default so a sync cannot clobber the parquet.

---

## 6. Execution sequence

### This week

1. Rules are already accepted on this Kaggle account (`userHasEntered` on 6 Oct). Re-read the hour limit and the external-data paragraph before the first real submit.
2. `python scripts/smoke_local.py` and `python scripts/validate_submission.py`.
3. Install RDKit **2026.03.3** locally, or use the public wheel. Build the metric-key column. Until that exists, an `inchikey14` MRR is a debug number.
4. Write the structure holdout and the S0 index. Spec: [PIPELINE.md](PIPELINE.md).

### Then

1. S0 on the holdout. If adduct-matched timsTOF cosine cannot rank a known NP structure near the top when that structure's *other* spectra are still in GNPS, the peak matching is wrong. Fix that before any network.
2. Pack, push, submit S0. Record public LB, holdout MRR, runtime.
3. S1 analog ranker on the attached COCONUT pool. Submit when holdout Class-2 MRR moves, not when the code runs.
4. S2 fingerprint ranker only after S1 has a public score. Ensemble by rank average of families whose holdout errors differ.
5. Freeze new families by 7 Dec. 8–14 Dec is for selecting the two kernels, not for a new architecture.

### Two notebooks, same as RSNA

- **Accuracy:** S1, plus S2 if it wins different molecules. Write `submission.csv` as soon as the first full pass exists, then replace it.
- **Fast fallback:** S0 index only, so a timeout still produces a legal file.

---

## 7. First commands

```bash
python scripts/smoke_local.py
python scripts/validate_submission.py
# full metadata recount, a few minutes, peak arrays skipped:
python scripts/profile_tables.py
```

CPU packages are in `requirements.txt` (venv at `.venv/`, pinned `rdkit==2026.3.3` on PyPI = the 2026.03.3 scorer pin). Keep a CUDA env separate if S2 training starts; do not install CUDA torch into a notebook-matching CPU venv.

`kaggle-submit-s0.ipynb` exists (20 Oct): loads the pack index, retrieves, writes a checkpoint-safe `submission.csv` (local dry run: 400 rows, 0 placeholders, 97 s). `scripts/push_kaggle.sh` stages the offline pack dataset then pushes the kernel; it consumes no submission slot — only the web "Submit" click does.
