#!/usr/bin/env python
"""M2b A/B: pool-popularity re-rank of the v3-engine ranker list (E006 v28 rule).

Public recipe (e006-v80 notebook, "v28", claimed +0.010 LB): after the ranker
orders the deduped top-60 candidates, re-rank pool rows among themselves by

    f = z(ranker score) + mu * (pool_lsid + pool_lpmid)     # arrays are ln(1+count)

with generated candidates (pid = -1) pinned to their slots. Arrays come from
`dmitriigluzdov/casmi26-pubchem-popularity-prior` (assets/pool_pop/), row-aligned
to the 710,701-row pool (verified: pid == row index).

Runs the exact `b2_engine_rank` inference path on enveda-np-examples queries
(class-2: truth structure in the pool, own spectra lib=0 in the fold-safe cache)
and sweeps mu plus alternate evidence channels. Truth MRR@25 per arm; the gate
is a class-2 MRR move vs mu=0.

Usage (gpu venv):
    .venv-gpu/bin/python scripts/b2_poolpop_ab.py [N]   # default 40 molecules
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets" / "code_v3models" / "code"))
sys.path.insert(0, str(ROOT / "scripts"))

from b2_engine_rank import (  # noqa: E402
    KIT, MODELS, POOL, ROOT as ER_ROOT, WORK,
    assemble_work, load_stack, spectra_and_target, poolpop_order,
)

POPDIR = ROOT / "assets" / "pool_pop"
TOPN = 60            # E006 re-ranks the deduped top-60 list
MU_GRID = (0.05, 0.10, 0.15, 0.25, 0.40)


def load_pop() -> dict[str, np.ndarray]:
    """Evidence channels as float64; lsid/lpmid are already ln(1+count)."""
    out = {}
    for n in ("pool_lsid", "pool_lpmid", "pool_lpatent", "pool_lmesh", "pool_lsynonyms"):
        out[n] = np.load(POPDIR / f"{n}.npy").astype(np.float64)
    lotus = np.load(POPDIR / "pool_lotus_refs.npy").astype(np.float64)  # raw count
    out["pool_lotus"] = np.log1p(lotus)
    return out


def rr(rank: int | None) -> float:
    return 1.0 / rank if rank is not None and rank <= 25 else 0.0


def truth_rank(order: np.ndarray, keys: np.ndarray, truth: str | None) -> int | None:
    if truth is None:
        return None
    for r, i in enumerate(order, start=1):
        if keys[i] == truth:
            return r
    return None


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("B2_AB_N", "40"))
    mode = os.environ.get("B2_AB_MODE", "np")   # np = enveda-np-examples (saturated) | loo = leave-one-structure-out
    pop = load_pop()
    channels = {
        "pub (lsid+lpmid)": pop["pool_lsid"] + pop["pool_lpmid"],
        "lsid only": pop["pool_lsid"],
        "lsid+lpmid+lotus+patent": pop["pool_lsid"] + pop["pool_lpmid"] + pop["pool_lotus"] + pop["pool_lpatent"],
    }
    arms = [("mu=0 (baseline)", "pub (lsid+lpmid)", 0.0)]
    arms += [(f"pub mu={mu:g}", "pub (lsid+lpmid)", mu) for mu in MU_GRID]
    arms += [("lsid-only mu=0.15", "lsid only", 0.15),
             ("4ch mu=0.15", "lsid+lpmid+lotus+patent", 0.15)]

    assemble_work(WORK, KIT, POOL)
    dev = "cuda"
    import torch
    if not torch.cuda.is_available():
        dev = "cpu"
        print("cuda unavailable, running on cpu", flush=True)
    bank = os.environ.get("B2_AB_BANK", "0,1")   # M2c: "0" = fpnet_0 only, "0,1" = kernel bank
    model_paths = [str(MODELS / f"fpnet_{i}.pt") for i in bank.split(",")]
    engine, ranker = load_stack(
        WORK,
        model_paths,
        str(MODELS / "ranker_0.pkl"),
        device=dev,
    )
    from casmi.engine import FEATURES
    from b2_engine_rank import _order_scores

    spec_sid = None
    panel_sids = None

    if mode == "np":
        q = pd.read_parquet(
            ER_ROOT / "data" / "extracted" / "train.parquet",
            columns=["ingest_lib", "normalized_smiles", "adduct", "ionization_mode",
                     "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
            filters=[("ingest_lib", "==", "enveda-np-examples")],
        )
        mk = pd.read_parquet(ER_ROOT / "weights" / "metric_keys.parquet",
                             columns=["normalized_smiles", "metric_key"])
        truth = dict(zip(mk.normalized_smiles, mk.metric_key))
        # hide-everything mode (B2_AB_HIDE=1): also mask every foreign-library spectrum of
        # the truth structure (sid lookup), else the analog channel trivially IDs the 250
        hide = os.environ.get("B2_AB_HIDE", "0") == "1"
        if hide:
            ts = pd.read_parquet(POOL / "train_structs.parquet", columns=["sid", "key"])
            key2sid = ts.groupby("key").sid.apply(list).to_dict()
            if os.environ.get("B2_AB_PANEL", "1") != "0":
                panel_keys = {truth[smi] for smi in q.normalized_smiles.unique()}
                panel_sids = ts.loc[ts.key.isin(panel_keys), "sid"].to_numpy()
                print(f"strict panel exclusion: {len(panel_keys)} identities / "
                      f"{len(panel_sids)} structure IDs", flush=True)
            queries = [(smi, truth.get(smi), key2sid.get(truth.get(smi)), g)
                       for smi, g in q.groupby("normalized_smiles", sort=False)]
        else:
            queries = [(smi, truth.get(smi), None, g) for smi, g in q.groupby("normalized_smiles", sort=False)]
        queries = queries[:n]
    else:
        # leave-one-structure-out: random train structures, truth kept in the pool,
        # every spectrum of the truth hidden via the exclude mask (analog + library).
        rng = np.random.default_rng(int(os.environ.get("B2_AB_SEED", "2026")))
        cols = ["ingest_lib", "normalized_smiles", "adduct", "ionization_mode",
                "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
        q = pd.read_parquet(ER_ROOT / "data" / "extracted" / "train.parquet", columns=cols)
        q = q[q.ingest_lib != "enveda-np-examples"]
        counts = q.normalized_smiles.value_counts()
        keep = counts[(counts >= 2)].index
        q = q[q.normalized_smiles.isin(keep)]
        mk = pd.read_parquet(ER_ROOT / "weights" / "metric_keys.parquet",
                             columns=["normalized_smiles", "metric_key"])
        truth = dict(zip(mk.normalized_smiles, mk.metric_key))
        pm = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key", "train_sid"])
        key2pid = {}
        for i, k in enumerate(pm.key.values):
            key2pid.setdefault(k, i)
        ts = pd.read_parquet(POOL / "train_structs.parquet", columns=["sid", "key"])
        key2sid = ts.groupby("key").sid.apply(list).to_dict()
        # oversample shuffled candidates, one groupby pass, keep those with truth in pool
        cand_smis = [s for s in keep if truth.get(s) in key2pid and truth[s] in key2sid]
        rng.shuffle(cand_smis)
        cand_smis = cand_smis[: n * 2]
        wanted = set(cand_smis)
        got = {}
        for smi, g in q.groupby("normalized_smiles", sort=False):
            if smi in wanted:
                got[smi] = g
        queries = [(smi, truth[smi], key2sid[truth[smi]], got[smi])
                   for smi in cand_smis if smi in got][:n]
        print(f"loo mode: {len(queries)} structures sampled (>=2 non-holdout spectra, truth in pool)",
              flush=True)

    recs = {name: {} for name, _, _ in arms}    # arm -> {smiles: RR}
    base_ranks = {}
    in_list = rows = 0
    t0 = time.time()
    for si, (smi, tk, tsid, g) in enumerate(queries):
        spectra, target = spectra_and_target(g)
        exclude = None
        if tsid is not None:
            if spec_sid is None:
                spec_sid = pd.read_parquet(WORK / "spec_meta.parquet", columns=["sid"]).sid.values
            exclude = np.zeros(len(spec_sid), bool)
            exclude[np.isin(spec_sid, panel_sids if panel_sids is not None else tsid)] = True
        if not spectra or not np.isfinite(target):
            for name, _, _ in arms:
                recs[name][smi] = 0.0
            base_ranks[smi] = None
            rows += 1
            continue
        cands, x, info = engine.run(spectra, target, exclude=exclude)
        info = dict(info)
        if len(cands.pid) == 0:
            for name, _, _ in arms:
                recs[name][smi] = 0.0
            base_ranks[smi] = None
            rows += 1
            continue
        score = _order_scores(x, FEATURES, ranker)
        info["score"] = score
        # dedup by metric key in ranker order, cap at TOPN (the E006 base list)
        pid = np.asarray(cands.pid)
        keys = np.asarray(cands.key, dtype=object)
        order0, seen = [], set()
        for i in np.argsort(-np.asarray(score, np.float64), kind="stable"):
            k = keys[i]
            if k in seen:
                continue
            seen.add(k)
            order0.append(int(i))
            if len(order0) >= TOPN:
                break
        idx = np.asarray(order0)
        present = tk in seen
        in_list += int(present)
        for name, ch, mu in arms:
            order = poolpop_order(pid[idx], score[idx], channels[ch], mu) if mu else np.arange(len(idx))
            rk = truth_rank(order, keys[idx], tk) if present else None
            recs[name][smi] = rr(rk)
        base_ranks[smi] = truth_rank(np.arange(len(idx)), keys[idx], tk) if present else None
        rows += 1
        print(f"{si + 1}/{len(queries)} {time.time() - t0:.0f}s cand {info.get('n_cand')} "
              f"gen {info.get('n_gen')} base_rank {base_ranks.get(smi)}", flush=True)

    print(f"\n=== M2b pool-popularity A/B | mode={mode} | bank={bank} | n={rows} molecules | "
          f"truth in list {in_list}/{rows} | wall {time.time() - t0:.0f}s", flush=True)
    base = recs["mu=0 (baseline)"]
    hist = {}
    for r in base_ranks.values():
        b = 26 if r is None else min(r, 26)
        hist[b] = hist.get(b, 0) + 1
    print("base rank histogram (26 = >25/absent):", dict(sorted(hist.items())))
    hard = [s for s in base_ranks if base_ranks[s] is None or base_ranks[s] > 1]
    print(f"hard population (base_rank>1 or absent): {len(hard)}")
    base_m = np.mean(list(base.values()))
    print(f"{'arm':24s} {'MRR@25':>8s} {'top1':>6s} {'ΔMRR':>8s} {'ΔMRR_hard':>9s}")
    for name, _, _ in arms:
        v = recs[name]
        top1 = sum(1 for x in v.values() if x == 1.0)
        m = np.mean(list(v.values()))
        hm = np.mean([v[s] for s in hard]) if hard else float("nan")
        print(f"{name:24s} {m:8.4f} {top1:6d} {m - base_m:+8.4f} {hm - np.mean([base[s] for s in hard]) if hard else 0:+9.4f}")


if __name__ == "__main__":
    main()
