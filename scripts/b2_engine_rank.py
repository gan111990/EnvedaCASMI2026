#!/usr/bin/env python
"""Public v3 evidence engine + LightGBM ranker (the 0.358 FPNet line).

The B2 kernel that scored 0.279 ranked a ±10 ppm pool window by fingerprint
dot product. This is the rest of that model: library search, analog
propagation, per-spectrum and merged FPNet views, fragmentation, subformula,
derivative generation, then ranker_0 (4 LightGBM boosters) over the 88
engine features.

`assemble_work` + `load_stack` + `rank_molecule` are the inference path.
The `__main__` block is a local smoke on enveda-np-examples (truth in the
pool): it reports window recall and MRR for the ranker against raw fz.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "assets" / "code_v3models" / "code"
KIT = ROOT / "assets" / "foldsafe_kit"
POOL = ROOT / "assets" / "pool_v1"
MODELS = ROOT / "assets" / "code_v3models"
WORK = ROOT / "assets" / "b2_run" / "engine_work"

POOL_FILES = (
    "pool_meta.parquet",
    "pool_fp.npy",
    "pool_frag_off.npy",
    "pool_frag_mass.npy",
    "fp_bits.npy",
    "train_structs.parquet",
    "train_fp_sel.npy",
)
PEAK_FILES = ("spec_off.npy", "spec_mz.npy", "spec_it.npy")


def _link(src: Path, dst: Path) -> None:
    if dst.is_symlink() or dst.exists():
        return
    dst.symlink_to(src.resolve())


def assemble_work(work: Path, kit: Path, pool: Path) -> Path:
    """Symlink the public pool and the cleaned spectrum cache. spec_meta in the
    foldsafe kit has no n_clean/instr; Library requires both. n_clean is the
    peak count (diff of the CSR offsets). instr is unused by Engine."""
    work.mkdir(parents=True, exist_ok=True)
    for name in POOL_FILES:
        _link(pool / name, work / name)
    for name in PEAK_FILES:
        _link(kit / name, work / name)
    meta_path = work / "spec_meta.parquet"
    if not meta_path.exists():
        meta = pd.read_parquet(kit / "spec_meta.parquet")
        off = np.load(kit / "spec_off.npy", mmap_mode="r")
        if len(off) != len(meta) + 1:
            raise RuntimeError(f"spec_off {len(off)} != spec rows {len(meta)} + 1")
        if "n_clean" not in meta.columns:
            meta["n_clean"] = np.diff(np.asarray(off)).astype(np.int32)
        if "instr" not in meta.columns:
            meta["instr"] = np.zeros(len(meta), np.int8)
        meta.to_parquet(meta_path, index=False)
        print(f"spec_meta patched -> {meta_path} ({len(meta):,} rows)", flush=True)
    return work


def spectra_and_target(sub: pd.DataFrame):
    """One molecule's spectra in the v3.6 order, capped at 16, plus the median
    adduct-corrected neutral mass (the engine's single target)."""
    from casmi import chem

    nm = chem.neutral_mass(sub.precursor_mz.to_numpy(dtype=np.float64), sub.adduct.to_numpy())
    finite = nm[np.isfinite(nm)]
    target = float(np.median(finite)) if len(finite) else float("nan")
    spectra = []
    for r in sub.itertuples(index=False):
        ce = r.collision_energy_ev
        ce_arr = np.atleast_1d(np.asarray(ce if ce is not None else [], dtype=float))
        ce_arr = ce_arr[np.isfinite(ce_arr)]
        spectra.append(dict(
            mz=np.asarray(r.ms2_mzs, np.float64),
            it=np.asarray(r.ms2_normalized_intensities, np.float64),
            mode=1 if r.ionization_mode == "positive" else -1,
            adduct=str(r.adduct),
            prec=float(r.precursor_mz),
            ce=float(ce_arr.mean()) if len(ce_arr) else float("nan"),
            ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
        ))
    return spectra[:16], target


def load_stack(work: Path, model_paths: list[str], ranker_path: str, device: str = "cuda"):
    from casmi import fpnet
    from casmi.engine import FEATURES, Engine, EngineCfg
    from casmi.library import Library
    from casmi.pool import Pool
    from casmi.ranker import RankerBag

    t0 = time.time()
    library = Library(str(work))
    pool = Pool(str(work))
    train_fp = np.load(work / "train_fp_sel.npy", mmap_mode="r")
    bank = fpnet.ModelBank(model_paths, device=device)
    engine = Engine(library, pool, train_fp, EngineCfg(generate=True), bank)
    ranker = RankerBag.load(ranker_path)
    missing = [f for f in ranker.features if f not in FEATURES]
    if missing:
        raise RuntimeError(f"ranker features absent from the engine: {missing}")
    print(f"stack ready {time.time() - t0:.0f}s | models {len(model_paths)} | "
          f"ranker feats {len(ranker.features)} boosters {len(ranker.boosters)}", flush=True)
    return engine, ranker


def _order_scores(X, names, ranker) -> np.ndarray:
    pos = {n: i for i, n in enumerate(names)}
    cols = [pos[f] for f in ranker.features]
    xs = np.ascontiguousarray(X[:, cols], dtype=np.float32)
    return ranker.predict(xs)


def dedup_order(keys, score) -> list[int]:
    """Candidate indices, best score first, one row per metric key."""
    order = np.argsort(-np.asarray(score), kind="stable")
    out, seen = [], set()
    for i in order:
        k = keys[i]
        if k in seen:
            continue
        seen.add(k)
        out.append(int(i))
    return out


def top_smiles(keys, smiles, score, topn: int = 25) -> list[str]:
    return [smiles[i] for i in dedup_order(keys, score)[:topn]]


POOLPOP_MU = 0.15   # E006 v28 public value; locally refit on the 250 anchor (hide-all
                    # protocol, scripts/b2_poolpop_ab.py): mu=0.15 optimal, +0.087 MRR


def poolpop_order(pid: np.ndarray, score: np.ndarray, pop: np.ndarray, mu: float) -> np.ndarray:
    """E006 v28 pool-popularity re-rank of one molecule's deduped candidate list:
    z(ranker) + mu * ln(1+SID) + ln(1+PMID) on pool rows (pid >= 0), generated
    rows (pid = -1) pinned to their slots. `pop` is row-aligned to the pool."""
    s = np.asarray(score, np.float64)
    z = (s - s.mean()) / (s.std() + 1e-9)
    isg = np.asarray(pid) < 0
    f = z + mu * np.where(isg, 0.0, pop[np.maximum(pid, 0)])
    out = np.empty(len(pid), np.int64)
    pool_i = np.where(~isg)[0]
    out[isg] = np.where(isg)[0]
    out[~isg] = pool_i[np.argsort(-f[pool_i], kind="stable")]
    return out


def dedup_poolpop(keys, pid, score, pop: np.ndarray, mu: float = POOLPOP_MU,
                  cap: int = 60) -> list[int]:
    """Dedup by metric key in ranker order (cap `cap`), then re-rank pool rows by
    popularity. Returns candidate indices in final order (E006 v28 pipeline)."""
    score = np.asarray(score)
    order0, seen = [], set()
    for i in np.argsort(-score.astype(np.float64), kind="stable"):
        k = keys[i]
        if k in seen:
            continue
        seen.add(k)
        order0.append(int(i))
        if len(order0) >= cap:
            break
    idx = np.asarray(order0)
    if len(idx) <= 1:
        return order0
    o = poolpop_order(np.asarray(pid)[idx], score[idx], pop, mu)
    return [int(idx[j]) for j in o]


def dedup_rank(keys, score, truth) -> int | None:
    """1-based rank of truth after metric-key dedup. None if truth is absent."""
    if truth is None:
        return None
    for rank, i in enumerate(dedup_order(keys, score), start=1):
        if keys[i] == truth:
            return rank
    return None


def rank_molecule(engine, ranker, sub: pd.DataFrame, topn: int = 25,
                  pool_pop: np.ndarray | None = None, poolpop_mu: float = POOLPOP_MU,
                  exclude: np.ndarray | None = None):
    """Returns (smiles list, info). info['score'] and info['cands'] support the smoke.
    pool_pop: optional popularity prior row-aligned to the pool (E006 v28 re-rank)."""
    from casmi.engine import FEATURES

    spectra, target = spectra_and_target(sub)
    if not spectra or not np.isfinite(target):
        return ["CCO"], dict(n_cand=0, n_gen=0, target=target)
    cands, x, info = engine.run(spectra, target, exclude=exclude)
    info = dict(info)
    info["target"] = target
    if len(cands.pid) == 0:
        return ["CCO"], info
    score = _order_scores(x, FEATURES, ranker)
    if pool_pop is not None:
        order = dedup_poolpop(cands.key, cands.pid, score, pool_pop, poolpop_mu)
        smiles = [cands.smiles[i] for i in order[:topn]]
    else:
        smiles = top_smiles(cands.key, cands.smiles, score, topn)
    info["cands"] = cands
    info["score"] = score
    info["x"] = x
    return smiles or ["CCO"], info


def main() -> None:
    """Smoke: ranker vs raw fingerprint dot-product on the first N np-examples."""
    n = int(os.environ.get("B2_SMOKE_N", "6"))
    sys.path.insert(0, str(CODE))
    assemble_work(WORK, KIT, POOL)
    dev = "cuda"
    import torch
    if not torch.cuda.is_available():
        dev = "cpu"
        print("cuda unavailable, running on cpu", flush=True)
    engine, ranker = load_stack(
        WORK,
        [str(MODELS / "fpnet_0.pt"), str(MODELS / "fpnet_1.pt")],
        str(MODELS / "ranker_0.pkl"),
        device=dev,
    )
    q = pd.read_parquet(
        ROOT / "data" / "extracted" / "train.parquet",
        columns=["ingest_lib", "normalized_smiles", "adduct", "ionization_mode",
                 "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        filters=[("ingest_lib", "==", "enveda-np-examples")],
    )
    mk = pd.read_parquet(ROOT / "weights" / "metric_keys.parquet",
                         columns=["normalized_smiles", "metric_key"])
    truth = dict(zip(mk.normalized_smiles, mk.metric_key))
    from casmi.engine import COL

    def rr(rank):
        return 1.0 / rank if rank is not None and rank <= 25 else 0.0

    rr_ranker, rr_fz, in_list, rows = [], [], 0, 0
    t0 = time.time()
    for si, (smi, g) in enumerate(q.groupby("normalized_smiles", sort=False)):
        if si >= n:
            break
        tk = truth.get(smi)
        t1 = time.time()
        if tk is None:
            raise RuntimeError(f"missing metric key for query: {smi}")
        # One scored identity may span several structure IDs (tautomer aliases).
        # Mask all of them in direct search AND analog propagation.
        exclude = engine.L.struct_key[engine.L.sid] == tk
        _smiles, info = rank_molecule(engine, ranker, g, exclude=exclude)
        cands = info.get("cands")
        if cands is None:
            rk = rf = None
        else:
            rk = dedup_rank(cands.key, info["score"], tk)
            rf = dedup_rank(cands.key, info["x"][:, COL["fz"]], tk)
        rr_ranker.append(rr(rk))
        rr_fz.append(rr(rf))
        in_list += int(rk is not None)
        rows += 1
        print(f"{si + 1}/{n} {time.time() - t1:.1f}s cand {info.get('n_cand')} "
              f"gen {info.get('n_gen')} ranker {rk} fz {rf}", flush=True)
    print(f"\nsmoke n={rows} | truth in candidate list {in_list}/{rows} | "
          f"ranker MRR@25 {float(np.mean(rr_ranker)):.4f} | "
          f"fz-only MRR@25 {float(np.mean(rr_fz)):.4f} | "
          f"wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
