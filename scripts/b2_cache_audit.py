#!/usr/bin/env python
"""A/B the FPNet training cache against the v3 engine's cache contract.

All anchor aliases are hidden by metric identity. Outputs are incremental and
local; this never changes the shipped cache or starts a Kaggle submission.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets/code_v3models/code"))
sys.path.insert(0, str(ROOT / "scripts"))

from b2_engine_rank import (  # noqa: E402
    KIT, MODELS, POOL, WORK, _order_scores, assemble_work, dedup_poolpop,
    load_stack, spectra_and_target,
)

OUT = ROOT / "assets/b2_run/cache_audit"


def build_metadata(work: Path) -> None:
    """Restore official library labels after checking full cache row alignment."""
    from casmi.build import LIB_IX, instr_family
    from casmi.chem import adduct_index

    assemble_work(work, KIT, POOL)
    raw = pd.read_parquet(
        ROOT / "data/extracted/train.parquet",
        columns=["inchikey14", "ingest_lib", "instrument_type", "precursor_mz",
                 "adduct", "ionization_mode"],
    )
    meta = pd.read_parquet(KIT / "spec_meta.parquet")
    st = pd.read_parquet(POOL / "train_structs.parquet")
    assert len(raw) == len(meta)
    assert np.array_equal(st.inchikey14.to_numpy()[meta.sid], raw.inchikey14.to_numpy())
    assert np.array_equal(meta.precursor_mz, raw.precursor_mz)
    assert np.array_equal(meta.adduct_ix, raw.adduct.map(adduct_index))
    assert np.array_equal(meta["mode"], np.where(raw.ionization_mode == "positive", 1, -1))
    labels = raw.ingest_lib.map(LIB_IX)
    assert labels.notna().all()
    meta["lib"] = labels.astype(np.int8)
    meta["instr"] = raw.instrument_type.map(instr_family).astype(np.int8)
    meta["n_clean"] = np.diff(np.load(KIT / "spec_off.npy", mmap_mode="r")).astype(np.int32)
    meta.to_parquet(work / "spec_meta.parquet", index=False)
    print("metadata aligned on every row; restored labels:",
          raw.ingest_lib.value_counts().to_dict(), flush=True)


def build_clean(work: Path) -> None:
    """Use the public engine's own cleaner, leaving the training cache intact."""
    from casmi.build import build_spec_cache

    work.mkdir(parents=True, exist_ok=True)
    for name in ("pool_meta.parquet", "pool_fp.npy", "pool_frag_off.npy",
                 "pool_frag_mass.npy", "fp_bits.npy", "train_structs.parquet", "train_fp_sel.npy"):
        dst = work / name
        if not dst.exists():
            dst.symlink_to((POOL / name).resolve())
    build_spec_cache(str(ROOT / "data/extracted/train.parquet"), str(work))
    (work / "complete.json").write_text(json.dumps({"cleaner": "casmi.build.build_spec_cache",
                                                  "rows": 2539608}))


def rr(rank: int | None) -> float:
    return 1.0 / rank if rank is not None and rank <= 25 else 0.0


def evaluate(n: int, arms: list[str], single: bool, panel: bool = False) -> None:
    from casmi.engine import FEATURES

    pop = sum(np.load(ROOT / f"assets/pool_pop/{name}.npy").astype(np.float64)
              for name in ("pool_lsid", "pool_lpmid"))
    q = pd.read_parquet(ROOT / "data/extracted/train.parquet", filters=[("ingest_lib", "==", "enveda-np-examples")])
    mk = pd.read_parquet(ROOT / "weights/metric_keys.parquet")
    truth = dict(zip(mk.normalized_smiles, mk.metric_key))
    groups = list(q.groupby("normalized_smiles", sort=False))[:n]
    panel_keys = set(q.normalized_smiles.map(truth))
    assert None not in panel_keys and len(panel_keys) == 250
    st = pd.read_parquet(POOL / "train_structs.parquet")
    sid_keys = st.key.to_numpy()
    workdirs = {"shipped": WORK, "metadata": OUT / "metadata_work", "clean": OUT / "clean_work"}
    results = {}
    for arm in arms:
        work = workdirs[arm]
        if arm == "shipped":
            assemble_work(work, KIT, POOL)
        engine, ranker = load_stack(work, [str(MODELS / f"fpnet_{i}.pt") for i in (0, 1)],
                                    str(MODELS / "ranker_0.pkl"))
        spec_key = sid_keys[engine.L.sid]
        panel_mask = np.isin(spec_key, list(panel_keys)) if panel else None
        records = []
        t0 = time.time()
        for i, (smi, g) in enumerate(groups):
            tk = truth[smi]
            g = g.head(1) if single else g
            spectra, target = spectra_and_target(g)
            mask = panel_mask if panel else spec_key == tk
            assert mask.any()
            assert not np.any(spec_key[~mask] == tk)
            c, x, info = engine.run(spectra, target, exclude=mask)
            score = _order_scores(x, FEATURES, ranker)
            order = dedup_poolpop(c.key, c.pid, score, pop)
            rank = next((r for r, j in enumerate(order, 1) if c.key[j] == tk), None)
            rec = {"key": tk, "rank": rank, "rr": rr(rank), "n_cand": len(c.pid),
                   "n_aliases": int((sid_keys == tk).sum()), "hidden_spectra": int(mask.sum()),
                   "truth_in_candidates": tk in c.key, "n_gen": int(info.get("n_gen", 0))}
            records.append(rec)
            suffix = ("panel_" if panel else "") + ("single" if single else "full")
            (OUT / f"{arm}_{suffix}.json").write_text(json.dumps(records, indent=2))
            if (i + 1) % 25 == 0 or i + 1 == n:
                elapsed = time.time() - t0
                print(f"{arm} {suffix} {i+1}/{n} MRR={np.mean([r['rr'] for r in records]):.5f} "
                      f"{elapsed:.0f}s ETA={elapsed/max(i+1,1)*(n-i-1):.0f}s", flush=True)
        results[arm] = records
        del engine, ranker
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    summarize(results, single, panel)


def summarize(results: dict[str, list[dict]], single: bool, panel: bool = False) -> None:
    """Paired, identity-aligned comparison; can be rerun without GPU inference."""
    report = {}
    arms = list(results)
    baseline = results[arms[0]]
    for arm, records in results.items():
        assert [r["key"] for r in records] == [r["key"] for r in baseline]
        d = np.array([r["rr"] - b["rr"] for r, b in zip(records, baseline)])
        rng = np.random.default_rng(20261106)
        boot = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(5000)])
        report[arm] = {"n": len(records), "mrr": float(np.mean([r["rr"] for r in records])),
                       "top1": sum(r["rank"] == 1 for r in records),
                       "recall_candidates": float(np.mean([r["truth_in_candidates"] for r in records])),
                       "delta": float(d.mean()), "delta_ci95": np.quantile(boot, [.025, .975]).tolist(),
                       "improved": int((d > 0).sum()), "worsened": int((d < 0).sum())}
    dest = OUT / (f"report_{'_'.join(arms)}_" + ("panel_" if panel else "")
                  + ("single.json" if single else "full.json"))
    dest.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--build", choices=["metadata", "clean"])
    p.add_argument("--n", type=int, default=250)
    p.add_argument("--arms", default="shipped,metadata,clean")
    p.add_argument("--single", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--panel", action="store_true",
                   help="Hide all 250 anchor identities together (strict panel protocol).")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        suffix = ("panel_" if a.panel else "") + ("single" if a.single else "full")
        results = {arm: json.loads((OUT / f"{arm}_{suffix}.json").read_text())
                   for arm in a.arms.split(",")}
        assert all(len(r) == a.n for r in results.values()), "incomplete run"
        summarize(results, a.single, a.panel)
    elif a.build == "metadata":
        build_metadata(OUT / "metadata_work")
    elif a.build == "clean":
        build_clean(OUT / "clean_work")
    else:
        evaluate(a.n, a.arms.split(","), a.single, a.panel)


if __name__ == "__main__":
    main()
