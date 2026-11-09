#!/usr/bin/env python
"""Build the B2 inference kernel: compute-at-rerun FP-ranker submission.

Loads the fine-tuned FPNet + the public structure pool, reads whatever test
parquet the run is given (visible or hidden), scores pool candidates in the
+-10 ppm neutral-mass window per molecule, writes top-25 SMILES. No caches,
no frozen ids (rule 6b): every row is computed live from the test file.
Writes notebooks/kaggle_kernel_b2/ + metadata.
"""
import json
from pathlib import Path

OUT = Path("notebooks/kaggle_kernel_b2")
OUT.mkdir(parents=True, exist_ok=True)

MD = """# CASMI26 B2 - FP-ranker submission (compute-at-rerun)

**Architecture:** for every molecule in the test file this kernel is given, all of its
spectra are merged per ionization mode, embedded by a fine-tuned FPNet
(spectrum -> fingerprint logits), and every structure in the public 710k pool whose
neutral mass falls in the +-10 ppm window of the adduct-corrected precursor is scored
by fingerprint dot-product. Top-25 SMILES per molecule, written live. Nothing is
cached against the visible test: the scoring rerun may substitute a different hidden
test.parquet and this kernel computes on whatever arrives (v6 lesson).

**Model:** b2v3_best.pt - the public fold-safe FPNet (Apache-2.0 lineage:
ahmedberatozer code+pool, vedrinjeliazkov checkpoints, dmitriigluzdov folds) warm-started
from fpnet_fold0_last and fine-tuned 2000 steps with rehearsal mixing (50% timsTOF
slice / 50% full fold-safe set, LR 1e-5, patience early-stop). Local selection metric
(np-fold structures ranked from their own timsTOF spectra, MRR@25): warm 0.5327 ->
best 0.5378; guard metrics flat. Fold-safe end to end: identity fold 0 and all
np-example structures were held out of every training step.

No training here, no internet, no submission caches."""

SETUP = """import os, sys, time
from pathlib import Path

ROOT = Path('/kaggle/input/datasets')
def mount(owner, slug):
    for cand in (ROOT / owner / slug, Path('/kaggle/input') / slug):
        if cand.is_dir():
            return cand
    raise SystemExit(f'mount missing: {owner}/{slug}; root: {os.listdir("/kaggle/input")}')

POOL  = mount('ahmedberatozer', 'casmi26-v2-pool')
CODE  = mount('ahmedberatozer', 'casmi26-v3-models')
B2    = mount('ravi11dec1990', 'casmi26-b2-models')
COMP  = next(p for p in (Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
                          Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra')) if p.is_dir())
sys.path.insert(0, str(CODE / 'code'))

import numpy as np
import pandas as pd
import torch
from casmi import fpnet
from casmi.chem import neutral_mass, adduct_index
from casmi.spectra import merge_spectra

OUT_CSV = Path('/kaggle/working/submission.csv')

frame = pd.read_parquet(
    COMP / 'test.parquet',
    columns=['molecule_id', 'adduct', 'ionization_mode', 'precursor_mz',
             'ms2_mzs', 'ms2_normalized_intensities', 'collision_energy_ev'],
)
TEST_IDS = list(dict.fromkeys(frame.molecule_id.astype(str)))
print('test:', len(frame), 'spectra /', len(TEST_IDS), 'molecules')

# Legal-from-minute-one placeholder: every id pre-filled, rewritten as molecules finish.
pd.DataFrame({'molecule_id': TEST_IDS, 'smiles': ['CCO'] * len(TEST_IDS)}).to_csv(OUT_CSV, index=False)
print('placeholder submission written')"""

LOAD = """dev = 'cuda'
t0 = time.time()
meta = pd.read_parquet(POOL / 'pool_meta.parquet', columns=['key', 'smiles', 'mass'])
order = np.argsort(meta.mass.values, kind='stable')
meta = meta.iloc[order].reset_index(drop=True)
pmass = meta.mass.values.astype(np.float64)
pkey = meta.key.values
psmiles = meta.smiles.values
PFP = torch.from_numpy(np.load(POOL / 'pool_fp.npy', mmap_mode='r')[order]).to(dev)
nbits = int(np.load(POOL / 'fp_bits.npy').shape[0])
model = fpnet.load_model(str(B2 / 'b2v3_best.pt'), dev)
model.eval()
print(f'pool {len(meta):,} sorted {time.time()-t0:.0f}s | nbits {nbits} | params {sum(p.numel() for p in model.parameters()):,}')"""

INFER = """PPM = 10.0
rows, done = [], 0
t0 = time.time()
groups = {m: g for m, g in frame.groupby('molecule_id', sort=False)}
for mid in TEST_IDS:
    g = groups[mid]
    try:
        # one merged view per (mode); z averaged across modes (ModelBank convention)
        zs, nm = [], []
        for mode, gm in g.groupby('ionization_mode'):
            mz, it = [], []
            for r in gm.itertuples(index=False):
                mz.append(np.asarray(r.ms2_mzs, dtype=np.float64))
                it.append(np.asarray(r.ms2_normalized_intensities, dtype=np.float64))
            if len(mz) == 1:
                mmz, mit = mz[0], it[0]
            else:
                mmz, mit = merge_spectra(list(zip(mz, it)))
            prec = float(gm.precursor_mz.iloc[0])
            ces = np.asarray([c for col in gm.collision_energy_ev for c in (col if col is not None else [])], dtype=np.float64)
            ce = float(np.nanmean(ces)) if len(ces) and np.isfinite(ces).any() else float('nan')
            pm_, pi_ = fpnet.prep_peaks(mmz, mit, prec)
            item = dict(mz=pm_, it=pi_, prec=prec,
                        adduct_ix=0, ce=0.0 if np.isnan(ce) else ce,
                        ce_known=0.0 if np.isnan(ce) else 1.0,
                        n_merged=min(len(mz), 8), mode=1.0 if mode == 'positive' else 0.0)
            item['adduct_ix'] = adduct_index(str(gm.adduct.iloc[0]))
            inp = fpnet.collate([item], dev)
            with torch.no_grad(), torch.autocast('cuda', dtype=fpnet.autocast_dtype(dev)):
                z = model(*inp)[0].float()
            zs.append(z[0])
            nm.append(float(np.median(neutral_mass(gm.precursor_mz.values, gm.adduct.astype(str).values))))
        z = torch.stack(zs).mean(0)
        m = float(np.median(nm))
        tol = m * PPM * 1e-6
        lo = int(np.searchsorted(pmass, m - tol, 'left'))
        hi = int(np.searchsorted(pmass, m + tol, 'right'))
        if hi - lo < 1:
            tol = m * 50e-6  # sparse window fallback
            lo = int(np.searchsorted(pmass, m - tol, 'left'))
            hi = int(np.searchsorted(pmass, m + tol, 'right'))
        with torch.no_grad():
            sc = fpnet.unpack_gpu(PFP[lo:hi], nbits) @ z
        top = torch.topk(sc, min(25, len(sc))).indices.cpu().numpy()
        cands, seen = [], set()
        for ti in top:
            s = psmiles[lo + ti]
            k = pkey[lo + ti]
            if k in seen or s in seen:
                continue
            seen.add(k); seen.add(s)
            cands.append(s)
            if len(cands) >= 25:
                break
        smiles = ';'.join(cands[:25]) if cands else 'CCO'
    except Exception as e:
        print('molecule failed:', mid, repr(e)[:120])
        smiles = 'CCO'
    rows.append((mid, smiles))
    done += 1
    if done % 50 == 0 or done == len(TEST_IDS):
        pd.DataFrame(rows, columns=['molecule_id', 'smiles']).to_csv(OUT_CSV, index=False)
        print(f'{done}/{len(TEST_IDS)} rate={done/max(time.time()-t0,1e-9):.2f}/s', flush=True)"""

VALIDATE = """out = pd.read_csv(OUT_CSV)
n = out.smiles.str.split(';').str.len()
assert len(out) == len(TEST_IDS) and out.molecule_id.is_unique
assert set(out.molecule_id) == set(TEST_IDS)
assert not out[['molecule_id', 'smiles']].isna().any().any()
assert (n <= 25).all() and (n >= 1).all()
print(f'rows={len(out)} | candidates mean {n.mean():.2f} median {n.median():.0f} full25={(n==25).sum()}')
print('submission.csv OK')"""

nb = {
 "cells": [
   {"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(keepends=True)},
   {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": SETUP.splitlines(keepends=True)},
   {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": LOAD.splitlines(keepends=True)},
   {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": INFER.splitlines(keepends=True)},
   {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": VALIDATE.splitlines(keepends=True)},
 ],
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.11"}},
 "nbformat": 4, "nbformat_minor": 4,
}
(OUT / "kaggle-b2-fpranker-submit.ipynb").write_text(json.dumps(nb, indent=1))

meta_json = {
  "id": "ravi11dec1990/casmi26-b2-fpranker",
  "title": "CASMI26 B2 Fpranker",
  "code_file": "kaggle-b2-fpranker-submit.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_internet": False,
  "dataset_sources": [
    "ahmedberatozer/casmi26-v2-pool",
    "ahmedberatozer/casmi26-v3-models",
    "ravi11dec1990/casmi26-b2-models"
  ],
  "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"]
}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta_json, indent=2))
print("B2 inference kernel written to", OUT)
