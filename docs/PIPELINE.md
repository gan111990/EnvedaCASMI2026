# Frozen pipeline — S0 retrieval

Date: 6 Oct 2026. Tables: `data/extracted/` (train 2,539,608 rows, test 1,213 rows / 400 molecules).
**Status 20 Oct: built.** `weights/s0/` holds blockA (timsTOF, 1,154,901 rows) and
blockB (public libraries, 1,337,293 rows), top-200 float32 peaks, sorted by precursor,
with a `holdout` flag per row. Retrieval lives in `src/casmi/retrieval.py` (shared by
eval, `scripts/predict_test.py`, and the notebook — one implementation, not three).

The scored notebook only looks up a prebuilt index. It does not fit a model and it does not call the network.

---

## 1. Split: hold out structures

`enveda-np-examples` is the only train slice on timsTOF whose chemistry matches the test description. It has 250 structures and 1,184 spectra.

Those 250 `inchikey14` values also occur in 55,599 spectra outside that library. The holdout key set is the 250 structures, removed from **every** library before a query is scored.

After the index is built, an exact peak-list match from a held-out spectrum against the index must return nothing. If it returns the answer, the split is leaked and the MRR is void. Same standard as the RSNA gold-58 rule.

Score two slices of that holdout separately:

| Slice | Question it answers |
| --- | --- |
| Structure present in GNPS / MassBank / MoNA / RIKEN under a different spectrum | Can retrieval find a known molecule on the wrong instrument? |
| Structure whose only spectra were the held-out timsTOF rows | This is the novel-molecule proxy. Retrieval should miss. The analog ranker is for this slice. |

Until RDKit 2026.03.3 is installed, report both shipped-`inchikey14` MRR and, once available, metric-key MRR. Only the second is comparable to the leaderboard.

Folds for a later learned ranker are groups of `inchikey14`, not random spectra. A spectrum-level random split memorizes the molecule.

---

## 2. Query fusion

One test molecule, many rows. Group by `molecule_id`.

For each query spectrum keep:

- `precursor_mz`
- `adduct`, `ionization_mode`
- `collision_energy_ev` (20, 40, 60, or the merged triple)
- top 200 peaks by normalized intensity (train median is 42 peaks; the max is 73,318, so a cap is required)

Candidate reference window, timsTOF:

```
center = precursor_mz * (1 - 1.54 / 1e6)
keep references with |mz - center| / center * 1e6 <= 10
```

The 1.54 ppm shift is the median `precursor_error_ppm` on `enveda-np-examples`. enveda-180's median is +0.98. Use +1.54 when the reference is also an Enveda timsTOF spectrum; do not "correct" a library that already stores its own ppm column without checking the sign.

Prefer the same adduct. If fewer than 25 adduct-matched structures survive, fill from the same ion mode, then from any adduct inside the window. `[M+H]+` and `[M-H]-` dominate both test and enveda-180. Dimers (`[2M+H]+`, `[2M+Na]+`) are common in enveda-180 and rare in test; do not let a dimer match outrank a protonated match.

Aggregate to one score per structure:

```
score(structure) = max over query spectra of max over that structure's reference spectra of peak_cosine
```

`peak_cosine` is sqrt-intensity cosine with a 0.01 Da match tolerance (`src/casmi/spectra.py`). Unmatched peaks stay in the norms. This is the S0 similarity. A precursor-shifted GNPS modified cosine is an ablation, not the default.

Collapse candidates that share a metric InChIKey14. Keep the SMILES with the best score. Emit 25.

---

## 3. Index contents

Build two blocks.

| Block | Rows | Why |
| --- | --- | --- |
| A. timsTOF | enveda-180, minus holdout keys | Same instrument as test. Synthetic chemistry, so it is the neighbor source for analogs more than the answer list. |
| B. public MS/MS | GNPS, MassBank, MoNA, RIKEN, MS-DIAL, pluskal, drug_plus, Masaryk, spectraverse, minus holdout keys | Where a known natural product actually has a spectrum. |

Store per reference spectrum: `inchikey14`, canonical SMILES, adduct, precursor m/z, top-200 peaks, library name. Store the metric key beside `inchikey14` once RDKit has been run. The index is an artifact under `weights/s0/` (gitignored) and is what the notebook mounts.

Peak arrays are not rewritten into the index as the raw 73k-length lists.

---

## 4. What S0 is not

| Idea | Use in S0? | Why |
| --- | --- | --- |
| Peak cosine, two indexes, shifted window | Yes | Measures the retrieval floor |
| COCONUT expansion, analog generation | S1 | Public lift from ~0.17 to ~0.33 lives here |
| MIST / fingerprint network | S2 | Needs a GPU and an attached checkpoint |
| De novo SMILES decoder | Later, tail slots | Reproduced MassSpecGym top-1 is a few percent |
| PubChem isomer padding | No | Lowers Class-2 MRR in the public analog ranker |
| Hosted LLM over the spectrum text | No | Reads the Rules first; it is also the wrong tool |

---

## 5. Notebook contract

Push, the description write-up, and the scoring rerun are in [SUBMISSION.md](SUBMISSION.md). This section is the S0 kernel only.

`notebooks/kaggle_kernel/kernel-metadata.json` is internet-off, T4, competition data plus `ravi11dec1990/casmi26-offline-pack`.

The notebook:

1. Loads `src/casmi` + the S0 index from the pack. **RDKit is not installed at
   inference**: metric-key dedup and canonical-SMILES selection were done offline with
   the pinned RDKit 2026.03.3, so the index ships one stable canonical SMILES per key.
   (Deviation from the original contract line "installs RDKit 2026.03.3 from the pack" —
   same metric correctness, faster cold start, one less failure mode. Revisit only if a
   future channel needs on-line chemistry.)
2. Reads `/kaggle/input/.../test.parquet`.
3. Writes `/kaggle/working/submission.csv` in the first code cell, one legal SMILES per id in the test file it was given, then rewrites that full id list as retrieval finishes. The visible file has 400 ids. The scoring rerun may not. A timeout still leaves a legal file.
4. On any molecule that produces no candidate, keeps a single legal SMILES placeholder as a last resort and counts those molecules in the log. A missing `molecule_id` rejects the whole file.

`scripts/validate_submission.py` must pass on the local copy before `scripts/push_kaggle.sh`.

## 6. Evaluation semantics (implemented in `scripts/eval_holdout.py`)

| Mode | Block A (timsTOF) | Block B (public) | Question | Measured 20 Oct |
| --- | --- | --- | --- | --- |
| strict | holdout dropped | holdout dropped | Leak gate + novel-molecule proxy | MRR 0.0000, leak check CLEAN |
| cross | holdout dropped | holdout kept | Find a known molecule on the wrong instrument | MRR 0.9133, top1 0.860 |

Slices (per PIPELINE section 1): `known_elsewhere` = the structure has spectra in block B
(all 250); `novel_proxy` = only the held-out timsTOF rows exist (0 structures in this
train release). Strict-mode MRR is expected to stay ~0 — that slice is what S1 must move.

---

## 7. Build order

1. ~~Metric-key table for the structures (RDKit 2026.03.3).~~ Done 20 Oct: 274,195 keys.
2. ~~Holdout key file: the 250 `enveda-np-examples` structures, plus their metric keys.~~ Done: `weights/s0/holdout_keys.txt`.
3. ~~Index A and index B without those keys.~~ Done with holdout *flagged*, not removed (query-time filter keeps eval/predict on one artifact). Leak check: exact match of a held-out spectrum is empty — CLEAN.
4. ~~Score the 250.~~ Done: cross 0.9133 / strict 0.0000, adduct-tier ranking.
5. ~~Fix tolerance / peak cap / ppm shift if known-molecule MRR near 0.~~ Not needed.
6. Pack (`scripts/build_kaggle_pack.sh`), submit, append `notes/cv_lb.csv`. Pack staged 20 Oct; push + scored submit pending.
