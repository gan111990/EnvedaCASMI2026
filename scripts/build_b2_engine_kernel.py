#!/usr/bin/env python
"""Build the B2 engine kernel: public v3 Engine + ranker_0, compute-at-rerun.

Inference functions are copied from scripts/b2_engine_rank.py so the notebook
and the local smoke share one implementation. Writes
notebooks/kaggle_kernel_b2_engine/.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "scripts" / "b2_engine_rank.py").read_text()
FUNCS = SRC[SRC.index("POOL_FILES ="):SRC.index("def main")]
OUT = ROOT / "notebooks" / "kaggle_kernel_b2_engine"
OUT.mkdir(parents=True, exist_ok=True)

MD = """# CASMI26 B2 - public engine + ranker + pool-popularity re-rank

**What this measures.** The B2 kernel that scored 0.279 ranked the 710k pool by
fingerprint dot product inside a ±10 ppm window. The public FPNet line (0.358)
is the rest of that model, which this notebook runs unchanged:

library spectral search, analog propagation, FPNet on every spectrum and on the
merged view (`fpnet_0` + `fpnet_1`), fragmentation, subformula explanation, and
derivative generation (`EngineCfg(generate=True)`). `ranker_0.pkl` (4 LightGBM
boosters, 88 features) orders the list. Top 25 SMILES per molecule.

**Added step (public v28 rule).** The deduped top-60 list is re-ranked by

`z(ranker) + 0.15 * (ln(1+PubChem substances) + ln(1+PubMed articles))`

on pool rows only; generated candidates keep their slots. The two prior arrays
are row-aligned to the 710,701-row candidate pool and are redistributed from
`dmitriigluzdov/casmi26-pubchem-popularity-prior` (CC-BY-style public Kaggle
dataset; see the attribution file in the poolpop dataset). Public writeup claims
about +0.010 LB for this step; our local refit on a 250-structure anchor with
every truth spectrum hidden chose mu = 0.15 as optimal.

Nothing is cached against the visible test. The scoring rerun may substitute a
hidden test.parquet; every row is computed from the file this run receives.
A complete placeholder `submission.csv` is written before the library loads, so
a later failure still returns a valid file.

No training, no internet. RDKit 2026.03.3 is installed from the offline wheel
because generation canonicalizes with the pinned build.
"""

SETUP = r"""import os, sys, time, subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/kaggle/input/datasets')

def mount(owner, slug):
    for cand in (ROOT / owner / slug, Path('/kaggle/input') / slug):
        if cand.is_dir():
            return cand
    raise SystemExit(f'mount missing: {owner}/{slug}; root: {os.listdir("/kaggle/input")}')

KIT  = mount('vedrinjeliazkov', 'casmi26-fpnet-foldsafe-1029')
POOL = mount('ahmedberatozer', 'casmi26-v2-pool')
MOD  = mount('ahmedberatozer', 'casmi26-v3-models')
RDK  = mount('tngmai20042005', 'casmi26-offline-rdkit-2026033')
POP  = mount('ravi11dec1990', 'casmi26-poolpop')
COMP = next(p for p in (
    Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
    Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra')) if p.is_dir())
sys.path.insert(0, str(MOD / 'code'))

py = f'cp{sys.version_info.major}{sys.version_info.minor}'
whls = sorted(RDK.glob(f'rdkit-2026.3.3-{py}-*.whl'))
if not whls:
    raise SystemExit(f'no rdkit wheel for {py} in {list(RDK.iterdir())[:12]}')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-index', str(whls[0])])
import rdkit
print('rdkit', rdkit.__version__)

OUT_CSV = Path('/kaggle/working/submission.csv')
frame = pd.read_parquet(
    COMP / 'test.parquet',
    columns=['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz',
             'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev'],
)
TEST_IDS = list(dict.fromkeys(frame.molecule_id.astype(str)))
print('test:', len(frame), 'spectra /', len(TEST_IDS), 'molecules')
pd.DataFrame({'molecule_id': TEST_IDS, 'smiles': ['CCO'] * len(TEST_IDS)}).to_csv(OUT_CSV, index=False)
print('placeholder submission written')
"""

RUN = r"""work = Path('/kaggle/working/engine_work')
assemble_work(work, KIT, POOL)
engine, ranker = load_stack(
    work,
    [str(MOD / 'fpnet_0.pt'), str(MOD / 'fpnet_1.pt')],
    str(MOD / 'ranker_0.pkl'),
    device='cuda' if __import__('torch').cuda.is_available() else 'cpu',
)
pool_pop = (np.load(POP / 'pool_lsid.npy').astype(np.float64)
            + np.load(POP / 'pool_lpmid.npy').astype(np.float64))
n_pool = len(pd.read_parquet(POOL / 'pool_meta.parquet', columns=['key']))
assert len(pool_pop) == n_pool == 710701, (len(pool_pop), n_pool)
print('pool popularity prior loaded, mu', POOLPOP_MU)
groups = {m: g for m, g in frame.groupby('molecule_id', sort=False)}
answers = {mid: 'CCO' for mid in TEST_IDS}
t0, fails = time.time(), 0
for done, mid in enumerate(TEST_IDS, start=1):
    try:
        smiles, info = rank_molecule(engine, ranker, groups[mid], pool_pop=pool_pop)
        answers[mid] = ';'.join(smiles)
    except Exception as e:
        fails += 1
        print('molecule failed:', mid, repr(e)[:160], flush=True)
    if done % 25 == 0 or done == len(TEST_IDS):
        pd.DataFrame({'molecule_id': TEST_IDS,
                      'smiles': [answers[m] for m in TEST_IDS]}).to_csv(OUT_CSV, index=False)
        print(f'{done}/{len(TEST_IDS)} fails={fails} rate={done / max(time.time() - t0, 1e-9):.2f}/s',
              flush=True)
"""

VALIDATE = r"""out = pd.read_csv(OUT_CSV)
n = out.smiles.astype(str).str.split(';').str.len()
assert len(out) == len(TEST_IDS) and out.molecule_id.is_unique
assert set(out.molecule_id.astype(str)) == set(TEST_IDS)
assert not out[['molecule_id', 'smiles']].isna().any().any()
assert (n <= 25).all() and (n >= 1).all()
print(f'rows={len(out)} | candidates mean {n.mean():.2f} median {n.median():.0f} full25={(n == 25).sum()}')
print('submission.csv OK')
"""


def cell(source: str, kind: str = "code") -> dict:
    lines = source.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


nb = {
    "cells": [cell(MD, "markdown"), cell(SETUP), cell(FUNCS), cell(RUN), cell(VALIDATE)],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
(OUT / "kaggle-b2-engine-submit.ipynb").write_text(json.dumps(nb, indent=1))
meta = {
    "id": "ravi11dec1990/casmi26-b2-engine",
    "title": "CASMI26 B2 Engine",
    "code_file": "kaggle-b2-engine-submit.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": False,
    "dataset_sources": [
        "vedrinjeliazkov/casmi26-fpnet-foldsafe-1029",
        "ahmedberatozer/casmi26-v2-pool",
        "ahmedberatozer/casmi26-v3-models",
        "tngmai20042005/casmi26-offline-rdkit-2026033",
        "ravi11dec1990/casmi26-poolpop",
    ],
    "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", OUT)
