#!/usr/bin/env python
"""Generate notebooks/eda/casmi26-data-explainer.ipynb (then execute with nbclient).

The notebook explains the CASMI26 dataset and the S0 experiment with live
measurements from data/extracted + weights/. Regenerate: python scripts/build_eda_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "eda" / "casmi26-data-explainer.ipynb"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": source.splitlines(keepends=True)}


cells = [
    md("""# Enveda CASMI 2026 — dataset explanation + S0 experiment notebook

**Task.** Each test `molecule_id` has 1–9 LC-MS/MS spectra (timsTOF). We must emit up to
25 candidate SMILES, ranked best-first. Score = MRR@25 on **connectivity**: both guess and
truth go through RDKit **2026.03.3** `TautomerEnumerator().Canonicalize()` → InChIKey14.
Rank 1 scores 1.0, rank 25 scores 0.04, a miss scores 0 — duplicate tautomers/isomers only
burn slots.

**This notebook** walks the measured facts the S0 retrieval baseline is built on, and runs
the key experiments live against `data/extracted/` and the built index in `weights/s0/`.
Everything here re-derives numbers that live in `notes/DATA.md`, `notes/METRIC.md` and
`docs/PIPELINE.md` — if a number below disagrees with those docs, trust the notebook and
fix the docs.

Run from the repo root with the project venv (`python scripts/build_eda_notebook.py`
regenerates and re-executes it)."""),

    code("""import sys, json
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from casmi.paths import TEST_PARQUET, TRAIN_PARQUET

pd.set_option("display.width", 120)
plt.rcParams["figure.dpi"] = 110
print("train:", TRAIN_PARQUET)
print("test :", TEST_PARQUET)"""),

    md("""## 1. What the tables hold

`train.parquet` = 2,539,608 reference spectra across **11 libraries** with known structures.
`test.parquet` = 1,213 spectra over **400 molecules**, no structures. Key columns:
`ms2_mzs` / `ms2_normalized_intensities` (the peak lists), `precursor_mz`, `adduct`,
`ionization_mode`, `instrument_type`."""),

    code("""train_meta = pd.read_parquet(TRAIN_PARQUET, columns=["ingest_lib", "instrument_type", "ionization_mode", "precursor_mz", "num_peaks", "inchikey14"])
test = pd.read_parquet(TEST_PARQUET, columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz", "collision_energy_orig", "instrument_type"])

summary = pd.DataFrame({
    "spectra": train_meta.groupby("ingest_lib").size(),
    "structures": train_meta.groupby("ingest_lib")["inchikey14"].nunique(),
}).sort_values("spectra", ascending=False)
summary.loc["TOTAL", :] = [len(train_meta), train_meta["inchikey14"].nunique()]
summary"""),

    code("""timstof = train_meta[train_meta["instrument_type"] == "timsTOF"]
print(f"timsTOF train spectra: {len(timstof):,} ({len(timstof)/len(train_meta):.1%})")
print(timstof.groupby("ingest_lib").size().to_string())
print(f"\\ntest instrument: {test['instrument_type'].unique()}, {len(test)} spectra / {test['molecule_id'].nunique()} molecules")"""),

    md("""**The instrument/chemistry mismatch that defines the problem.** Every test row is
timsTOF. The only timsTOF training data is `enveda-180` (~1.15M spectra of **synthetic**
molecules) and `enveda-np-examples` (1,184 spectra, **250 natural-product structures** —
the only slice matching both the test instrument *and* its chemistry). GNPS/MassBank/
MoNA/RIKEN/... have the natural products but were measured on Orbitrap/QTOF instruments."""),

    md("""## 2. Experiment — precursor bias and the shifted window

The timsTOF precursor masses are biased high. If the median error is +1.54 ppm, a ±10 ppm
candidate window centred on the raw precursor misses half of what it should catch at the
low edge. S0 shifts the window centre **down** by the measured bias instead of widening
the window (widening pulls in isomers)."""),

    code("""ppm = pd.read_parquet(TRAIN_PARQUET, columns=["ingest_lib", "precursor_error_ppm"])
clipped = ppm["precursor_error_ppm"].clip(-20, 20)

for lib in ("enveda-np-examples", "enveda-180"):
    sl = ppm.loc[ppm["ingest_lib"] == lib, "precursor_error_ppm"]
    print(f"{lib:>20}: median {sl.median():+.2f} ppm  (n={len(sl):,}; raw mean is useless — outliers reach 1e8 ppm)")

fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(clipped[ppm["ingest_lib"] == "enveda-np-examples"], bins=80, alpha=0.6, label="enveda-np-examples (timsTOF, NP)")
ax.hist(clipped[ppm["ingest_lib"] == "enveda-180"], bins=80, alpha=0.6, label="enveda-180 (timsTOF, synthetic)")
ax.axvline(1.54, color="k", ls="--", lw=1); ax.axvline(0.98, color="k", ls=":", lw=1)
ax.set_yscale("log"); ax.set_xlabel("clipped precursor_error_ppm"); ax.legend(); ax.set_title("timsTOF precursor bias: +1.54 / +0.98 ppm medians")
plt.show()"""),

    code("""fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(train_meta.loc[train_meta["instrument_type"] == "timsTOF", "precursor_mz"].clip(0, 1200), bins=60, alpha=0.6, label="train timsTOF")
ax.hist(test["precursor_mz"], bins=60, alpha=0.6, label="test")
ax.set_xlabel("precursor m/z"); ax.legend(); ax.set_title("test precursors (245–460 Da) sit inside the timsTOF reference range")
plt.show()"""),

    md("""## 3. Experiment — why peaks are capped at top-200

Most spectra are small (median 42 peaks) but the tail reaches 73,318 peaks. The index keeps
the top 200 peaks by intensity per spectrum (float32) — enough for cosine, small enough to
fit the 2.5M-spectrum index on disk and in a Kaggle kernel."""),

    code("""npk = train_meta["num_peaks"]
print(npk.describe(percentiles=[0.5, 0.75, 0.9, 0.99]).round(1).to_string())
capped = np.minimum(npk, 200).sum()
print(f"\\ntotal peaks {npk.sum():,} -> capped at 200/spectrum: {capped:,} ({capped/npk.sum():.0%})")

fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(npk.clip(0, 500), bins=100)
ax.axvline(200, color="r", ls="--", lw=1, label="cap")
ax.set_yscale("log"); ax.set_xlabel("peaks per spectrum (clipped display at 500)"); ax.legend()
plt.show()"""),

    md("""## 4. Experiment — the metric key is not the shipped `inchikey14`

The scorer canonicalizes **tautomers** before taking InChIKey14. The train table's
`inchikey14` column skips that step, so structures that differ only by tautomer spelling
must collapse to ONE candidate — otherwise they waste slots. We precomputed the metric key
for all 277,566 unique train structures with the pinned RDKit (`weights/metric_keys.parquet`)."""),

    code("""keys = pd.read_parquet(ROOT / "weights" / "metric_keys.parquet")
n_struct = len(keys)
n_keys = keys["metric_key"].nunique()
print(f"{n_struct:,} unique normalized SMILES -> {n_keys:,} metric keys ({n_struct - n_keys:,} tautomer collapses)")

collapses = keys[keys.duplicated("metric_key", keep=False) & (keys["metric_key"] != "")].sort_values("metric_key")
example = collapses.groupby("metric_key").filter(lambda g: len(g) >= 2).head(2)
for key, group in example.groupby("metric_key"):
    print(f"\\nmetric key {key}:")
    for s in group["normalized_smiles"].head(3):
        print(f"   {s}")"""),

    md("""## 5. Experiment — the 250-structure holdout and the leak gate

Our local validation holds out the **structures** of `enveda-np-examples` — removed from
*every* library, not just that tag. This matters because all 250 structures also occur
under other libraries (~55,599 other spectra): dropping only `ingest_lib ==
enveda-np-examples` would leave the answers inside the index. Every index row carries a
`holdout` flag; evaluation filters it at query time.

Two evaluation modes (built into `scripts/eval_holdout.py`):
- **strict** — holdout removed everywhere. Expected MRR ≈ 0 (the novel-molecule proxy;
  this is what the analog/rerank work must move) and carries the **leak check**: an exact
  peak-list match of a held-out spectrum against the index must return nothing.
- **cross** — holdout removed from timsTOF only. Asks: can retrieval find a *known*
  molecule from its wrong-instrument library spectra?"""),

    code("""blockB_meta = pd.read_parquet(ROOT / "weights" / "s0" / "blockB_meta.parquet")
holdout_rows = blockB_meta[blockB_meta["holdout"] == 1]
print(f"blockB rows that are holdout structures under OTHER libraries: {len(holdout_rows):,}")
print(holdout_rows.groupby("ingest_lib").size().sort_values(ascending=False).to_string())

eval_results = json.load(open(ROOT / "weights" / "s0" / "holdout_eval.json"))
rows = [eval_results[k] for k in sorted(eval_results)]
pd.DataFrame(rows)[["mode", "n_structures", "mrr", "top1", "mrr_known_elsewhere"]].round(4)"""),

    md("""## 6. S0 retrieval, live

S0 = sqrt-intensity peak cosine against two prebuilt blocks, ±10 ppm window **shifted down
by +1.54 ppm** on the timsTOF block, adduct tiers (same adduct → same ion mode → any), max
over the molecule's spectra, dedup on the metric key. Let's run one test molecule through
the exact code the Kaggle notebook ships (`src/casmi/retrieval.py`)."""),

    code("""from casmi.constants import TIMSTOF_PRECURSOR_OFFSET_PPM
from casmi.retrieval import IndexBlock, QuerySpectrum, retrieve_molecule, rows_to_queries
from casmi.paths import TEST_PARQUET

blocks = [
    IndexBlock.load(ROOT / "weights" / "s0" / "blockA", "blockA", shift_ppm=TIMSTOF_PRECURSOR_OFFSET_PPM),
    IndexBlock.load(ROOT / "weights" / "s0" / "blockB", "blockB", shift_ppm=0.0),
]
for b in blocks:
    b.exclude_holdout = False   # holdout structures are legal candidates for the test
    print(f"{b.name}: {len(b.meta):,} rows, {len(b.mz):,} peaks")

qframe = pd.read_parquet(TEST_PARQUET, columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
grouped = rows_to_queries(qframe)
mid, specs = next(iter(grouped.items()))
print(f"\\ndemo molecule {mid}: {len(specs)} spectra, adducts {sorted({s.adduct for s in specs})}")

ranked = retrieve_molecule(specs, blocks, topn=5)
demo = pd.DataFrame(ranked, columns=["metric_key", "canonical_smiles", "cosine", "tier"])
demo["tier"] = demo["tier"].map({0: "same adduct", 1: "same ion mode", 2: "any"})
demo.round({"cosine": 4})"""),

    md("""Tier-0 (same-adduct) candidates always outrank tier-1 — that is how a dimer match
(`[2M+H]+` reference against an `[M+H]+` query) can never displace a protonated match."""),

    md("""## 7. The submission artifact

`scripts/predict_test.py` produced `submission.csv` (all 400 molecules, 0 placeholders,
361 full 25-candidate lists, 97 s end-to-end locally). The Kaggle notebook
(`notebooks/kaggle_kernel/kaggle-submit-s0.ipynb`) writes the same file with a
checkpoint-safe loop: all 400 ids are pre-filled with a legal placeholder and the CSV is
rewritten every 50 molecules, so even a killed kernel leaves a scorable file."""),

    code("""sub = pd.read_csv(ROOT / "submission.csv")
n = sub["smiles"].str.split(";").str.len()
print(f"rows={len(sub)}  candidates: min={n.min()} median={n.median():.0f} max={n.max()}")
print(f"placeholder-only rows: {(n == 1).sum()}")
sub.head(2)"""),

    md("""## 8. Where the score sits (2026-10-24)

S0 is the retrieval floor, not the scoring path. The public LB median is 0.352, the medal
cutoffs ~0.438–0.454, and the top is **0.495** — the ~0.455 band is a fork crowd on one
public recipe (see `notes/PUBLIC-CODE.md`), while the head presumably runs private
pool/scoring technique (the RSNA-final lesson: the visible game is not the whole game).
Strategy: `docs/STRATEGY.md` §5 — fork base as the entry ticket, margin-above-the-band
work on pools / timsTOF-adapted scoring / deeper GLACIER / holdout-fitted calibration.

**This notebook's reproducibility contract:** every number above is computed from the
local tables and index on each run. If `weights/s0/` is missing, rebuild with
`scripts/build_metric_keys.py` → `scripts/build_s0_index.py`; evaluation numbers come from
`scripts/eval_holdout.py`."""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3 (casmi venv)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1))
print(f"wrote {OUT} ({len(cells)} cells)")
