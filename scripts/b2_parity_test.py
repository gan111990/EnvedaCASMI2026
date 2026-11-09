#!/usr/bin/env python
"""Parity test: run the B2 kernel's EXACT inference path on the 250 np-examples.

Compares against the oracle window_eval (np_tof 0.5378) to split
  (a) inference-pipeline bug (parity MRR collapses), vs
  (b) hidden-test pool-recall ceiling (parity MRR ~ oracle; 0.279 is real).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(".").resolve() / "assets/code_v3models/code"))

import numpy as np
import pandas as pd
import torch

from casmi import fpnet
from casmi.chem import neutral_mass, adduct_index
from casmi.spectra import merge_spectra

import sys as _s; _ROOT = Path(_s.argv[1]).resolve() if len(_s.argv) > 1 else Path("assets/pool_v1").resolve()
POOL = _ROOT
CKPT = Path("assets/ckpts/fpnet_fold0_last.pt").resolve()
B2 = Path("assets/b2_run/b2v3_best.pt").resolve()
TRAIN = Path("data/extracted/train.parquet").resolve()

dev = "cuda"

meta = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key", "smiles", "mass"])
order = np.argsort(meta.mass.values, kind="stable")
meta = meta.iloc[order].reset_index(drop=True)
pmass = meta.mass.values.astype(np.float64)
pkey = meta.key.values
PFP = torch.from_numpy(np.load(POOL / "pool_fp.npy", mmap_mode="r")[order]).to(dev)
nbits = int(np.load(POOL / "fp_bits.npy").shape[0])
model = fpnet.load_model(str(B2), dev)
model.eval()
print(f"pool {len(meta):,} nbits {nbits}")

q = pd.read_parquet(
    TRAIN,
    columns=["ingest_lib", "normalized_smiles", "adduct", "ionization_mode",
             "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
    filters=[("ingest_lib", "==", "enveda-np-examples")],
)
keys = pd.read_parquet(POOL / "train_structs.parquet", columns=["sid", "key"])
smi2key = dict(zip(keys.sid, keys.key)) if "sid" in keys else None
# map structure -> truth key via metric-key table (key = pool key of the structure)
mk = pd.read_parquet("weights/metric_keys.parquet",
                     columns=["normalized_smiles", "metric_key"])
truth_of = dict(zip(mk.normalized_smiles, mk.metric_key))
q["truth_key"] = q.normalized_smiles.map(truth_of)
print(f"queries: {len(q)} spectra / {q.normalized_smiles.nunique()} structures; truth keys resolved: {q.truth_key.notna().all()}")

k2pid_pos = {k: i for i, k in enumerate(pkey)}  # key -> position in sorted pool (first hit)

PPM = 10.0
ranks, in_window, fails = [], 0, 0
key_resolved = key_found = 0
t0 = __import__("time").time()
for si, (smi, g) in enumerate(q.groupby("normalized_smiles", sort=False), start=1):
    try:
        zs, nm = [], []
        for mode, gm in g.groupby("ionization_mode"):
            mz = [np.asarray(a, dtype=np.float64) for a in gm.ms2_mzs]
            it = [np.asarray(a, dtype=np.float64) for a in gm.ms2_normalized_intensities]
            if len(mz) == 1:
                mmz, mit = mz[0], it[0]
            else:
                mmz, mit = merge_spectra(list(zip(mz, it)))
            prec = float(gm.precursor_mz.iloc[0])
            ces = np.asarray([c for col in gm.collision_energy_ev for c in (col if col is not None else [])], dtype=np.float64)
            ce = float(np.nanmean(ces)) if len(ces) and np.isfinite(ces).any() else float("nan")
            pm_, pi_ = fpnet.prep_peaks(mmz, mit, prec)
            item = dict(mz=pm_, it=pi_, prec=prec, adduct_ix=adduct_index(str(gm.adduct.iloc[0])),
                        ce=0.0 if np.isnan(ce) else ce, ce_known=0.0 if np.isnan(ce) else 1.0,
                        n_merged=min(len(mz), 8), mode=1.0 if mode == "positive" else 0.0)
            inp = fpnet.collate([item], dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=fpnet.autocast_dtype(dev)):
                z = model(*inp)[0].float()
            zs.append(z[0])
            nm.append(float(np.median(neutral_mass(gm.precursor_mz.values, gm.adduct.astype(str).values))))
        z = torch.stack(zs).mean(0)
        m = float(np.median(nm))
        tol = m * PPM * 1e-6
        lo = int(np.searchsorted(pmass, m - tol, "left"))
        hi = int(np.searchsorted(pmass, m + tol, "right"))
        tk = g.truth_key.iloc[0]
        if isinstance(tk, str) and tk:
            key_resolved += 1
        tk_pos = k2pid_pos.get(tk)
        if tk_pos is None or not (lo <= tk_pos < hi):
            in_window += int(tk_pos is not None and lo <= tk_pos < hi)
            ranks.append(0)
            continue
        key_found += 1
        in_window += 1
        with torch.no_grad():
            sc = fpnet.unpack_gpu(PFP[lo:hi], nbits) @ z
        pos_in_window = tk_pos - lo
        rank = int((sc > sc[pos_in_window]).sum().item()) + 1
        ranks.append(1.0 / rank if rank <= 25 else 0.0)
    except Exception as e:
        fails += 1
        ranks.append(0.0)
        print("fail", si, repr(e)[:100])

ranks = np.array(ranks)
print(f"\nn={len(ranks)} fails={fails} | truth_key resolved {key_resolved} | key found in pool {key_found} | in window {in_window}")
print(f"truth IN window: {in_window}/{len(ranks)} ({in_window/len(ranks):.1%})")
print(f"PARITY MRR@25 (kernel-exact path): {ranks.mean():.4f}")
print(f"top1-ish (rr==1): {(ranks==1).mean():.3f}")
print(f"oracle window_eval reference: np_tof 0.5378 (warm 0.5327)")
