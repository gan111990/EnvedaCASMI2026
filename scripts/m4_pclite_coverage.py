#!/usr/bin/env python
"""Metric-safe mass-window coverage diagnostic for the public PubChemLite tail.

No padding, ranking, training, or submission. Only metadata/masses are needed;
the public 6,930-bit fingerprints are incompatible with our 10,226-bit bank.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets/code_v3models/code"))
from casmi import chem  # noqa: E402

DATA = ROOT / "assets/pubchemlite"
OUT = ROOT / "assets/b2_run/m4_pclite"


class MetadataReader(pickle.Unpickler):
    """Read the source's dictionary of NumPy arrays without arbitrary globals."""
    def find_class(self, module, name):
        allowed = {("numpy._core.multiarray", "_reconstruct"),
                   ("numpy.core.multiarray", "_reconstruct"),
                   ("numpy", "ndarray"), ("numpy", "dtype")}
        if (module, name) not in allowed:
            raise ValueError(f"unexpected metadata global: {module}.{name}")
        return super().find_class(module, name)


def main() -> None:
    import rdkit

    assert rdkit.__version__ == "2026.03.3"
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((DATA / "MANIFEST.json").read_text())
    for name in ("pubchemlite_mass.npy", "pubchemlite_meta.pkl"):
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == manifest["files"][name]["sha256"]
    with (DATA / "pubchemlite_meta.pkl").open("rb") as f:
        meta = MetadataReader(f).load()
    mass = np.load(DATA / "pubchemlite_mass.npy", mmap_mode="r")
    assert len(mass) == len(meta["smiles"]) == manifest["rows"]
    assert np.all(mass[1:] >= mass[:-1])
    q = pd.read_parquet(ROOT / "assets/b2_run/m3b_pilot/queries.parquet")
    pool_keys = set(pd.read_parquet(ROOT / "assets/pool_v1/pool_meta.parquet", columns=["key"]).key)
    jobs, wanted = [], set()
    for key, g in q.groupby("key", sort=True):
        for shift in (0., 1.54):
            nm = chem.neutral_mass(g.precursor_mz.to_numpy() * (1 - shift / 1e6), g.adduct.to_numpy())
            target = float(np.nanmedian(nm))
            lo, hi = np.searchsorted(mass, [target * (1-10e-6), target * (1+10e-6)])
            ids = list(range(int(lo), int(hi)))
            wanted.update(ids)
            jobs.append(dict(key=key, split=str(g.split.iloc[0]), cohort=str(g.cohort.iloc[0]),
                             shift_ppm=shift, rows=ids))
    ids = sorted(wanted)
    print(f"canonicalizing {len(ids)} unique window candidates for {len(jobs)} query/shift cases", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as executor:
        keys = list(executor.map(chem.score_key, [str(meta["smiles"][i]) for i in ids], chunksize=100))
    lookup = dict(zip(ids, keys))
    records = []
    for job in jobs:
        present = {lookup[i] for i in job["rows"] if lookup[i] is not None}
        # Class-3 simulation: truth is removed from main pool, retained if it
        # independently exists in this external catalogue. Other pool rows skip.
        nonpool = {k for k in present if k not in pool_keys or k == job["key"]}
        records.append({k:v for k,v in job.items() if k != "rows"} |
                       dict(external_truth_present=job["key"] in present,
                            window_candidates=len(present), nonpool_candidates=len(nonpool)))
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "per_identity.csv", index=False)
    summary = frame.groupby(["split", "cohort", "shift_ppm"]).agg(
        identities=("key", "size"), external_truth_recall=("external_truth_present", "mean"),
        mean_window_candidates=("window_candidates", "mean"),
        mean_nonpool_candidates=("nonpool_candidates", "mean"))
    summary.to_csv(OUT / "summary.csv")
    report = dict(source=manifest["source"], rdkit=rdkit.__version__, rows=len(mass),
                  canonicalized_window_rows=len(ids), canonicalization_failures=sum(k is None for k in keys),
                  source_key_differences=sum(str(meta["keys"][i]) != k for i,k in zip(ids, keys)),
                  seconds=round(time.time()-t0, 2),
                  note="Known-label development coverage under forced main-pool truth removal; not hidden-test recall. No candidates appended or ranked.")
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(summary.to_string(), flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
