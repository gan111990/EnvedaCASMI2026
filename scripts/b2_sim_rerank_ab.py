#!/usr/bin/env python
"""M3 A/B: ICEBERG + GLACIER z-rerank on the engine shortlist (E006 v4h/v29 rule).

Phase 1 (GPU, our venv): the shipped v3 path — hide-all anchor -> engine ->
ranker_0 -> E006 v28 popularity re-rank — saving each molecule's ordered top-60
(smiles / metric keys / POST-POPULARITY fused scores / formulas, generated rows
suffixed '|gen') plus its raw query spectra. Saved to
assets/b2_run/sim_ab/base_lists.json.

Phase 2 (fresh process, GPU free for the runners): build simulator inputs
(covered = positive [M+H]+/[M+Na]+), run the public subprocess runners
(`run_ice`, then `run_gl` on [M+H]+-only items + N1A proxies for [M+H]+-blind
molecules), then sweep the fusion

    z(pop-fused ranker score) + lam_ice * z(ice) + lam_gl * z(gl)

inside same-formula groups (slot-preserving, gl_fuse.rerank_multi) and report
MRR@25 / top1 vs the shipped v3 order.

Usage:
    .venv-gpu/bin/python scripts/b2_sim_rerank_ab.py 1 [N]     # phase 1, default 250
    .venv-gpu/bin/python scripts/b2_sim_rerank_ab.py 2          # phase 2
"""
from __future__ import annotations

import json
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
    KIT, MODELS, POOL, ROOT as ER_ROOT, WORK, POOLPOP_MU,
    assemble_work, load_stack, spectra_and_target, poolpop_order,
)

ICE = ROOT / "assets" / "iceberg"
GL = ROOT / "assets" / "glacier"
OUTDIR = ROOT / "assets" / "b2_run" / "sim_ab"
LISTS = OUTDIR / "base_lists_panel_v2.json"
TOPN = 60
PROTON, NH4_M, H2O_M = 1.007276, 18.033823, 18.010565


def phase1(n: int = 250) -> None:
    from casmi.engine import FEATURES, COL
    from b2_engine_rank import _order_scores

    pop = (np.load(ROOT / "assets/pool_pop/pool_lsid.npy").astype(np.float64)
           + np.load(ROOT / "assets/pool_pop/pool_lpmid.npy").astype(np.float64))
    assemble_work(WORK, KIT, POOL)
    engine, ranker = load_stack(
        WORK,
        [str(MODELS / "fpnet_0.pt"), str(MODELS / "fpnet_1.pt")],
        str(MODELS / "ranker_0.pkl"),
        device="cuda",
    )
    q = pd.read_parquet(
        ER_ROOT / "data" / "extracted" / "train.parquet",
        columns=["ingest_lib", "normalized_smiles", "adduct", "ionization_mode",
                 "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
                 "instrument_type"],
        filters=[("ingest_lib", "==", "enveda-np-examples")],
    )
    mk = pd.read_parquet(ER_ROOT / "weights" / "metric_keys.parquet",
                         columns=["normalized_smiles", "metric_key"])
    truth = dict(zip(mk.normalized_smiles, mk.metric_key))
    ts = pd.read_parquet(POOL / "train_structs.parquet", columns=["sid", "key"])
    key2sid = ts.groupby("key").sid.apply(list).to_dict()
    spec_sid = pd.read_parquet(WORK / "spec_meta.parquet", columns=["sid"]).sid.values
    panel_mask = None
    if os.environ.get("B2_SIM_PANEL", "1") != "0":
        panel_keys = {truth[smi] for smi in q.normalized_smiles.unique()}
        panel_sids = ts.loc[ts.key.isin(panel_keys), "sid"].to_numpy()
        panel_mask = np.isin(spec_sid, panel_sids)
        print(f"strict panel exclusion: {len(panel_keys)} identities / "
              f"{len(panel_sids)} SIDs / {int(panel_mask.sum())} spectra", flush=True)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    degrade = os.environ.get("B2_SIM_DEGRADE") == "1"   # single-spectrum queries -> LB-like base difficulty
    lists_path = OUTDIR / (os.environ.get("B2_SIM_LISTS", LISTS.name))
    out, t0 = [], time.time()
    for si, (smi, g) in enumerate(q.groupby("normalized_smiles", sort=False)):
        if si >= n:
            break
        if degrade:
            g = g.head(1)
        tk = truth.get(smi)
        tsid = key2sid.get(tk)
        exclude = panel_mask if panel_mask is not None else np.zeros(len(spec_sid), bool)
        if panel_mask is None and tsid is not None:
            exclude[np.isin(spec_sid, tsid)] = True
        rec = dict(mid=str(si), smiles_smi=smi, truth=tk, spectra=[])
        for r in g.itertuples(index=False):
            ce = np.atleast_1d(np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [], float))
            ce = ce[np.isfinite(ce)]
            rec["spectra"].append(dict(
                mz=[float(v) for v in r.ms2_mzs], it=[float(v) for v in r.ms2_normalized_intensities],
                prec=float(r.precursor_mz), adduct=str(r.adduct), mode=str(r.ionization_mode),
                instrument=str(r.instrument_type), ce_ev=[float(v) for v in ce]))
        spectra, target = spectra_and_target(g)
        if not spectra or not np.isfinite(target):
            out.append(rec)
            continue
        cands, x, _info = engine.run(spectra, target, exclude=exclude)
        if len(cands.pid) == 0:
            out.append(rec)
            continue
        score = _order_scores(x, FEATURES, ranker)
        fz = np.asarray(x[:, COL["fz"]], np.float64)
        pid = np.asarray(cands.pid)
        keys = np.asarray(cands.key, dtype=object)
        # dedup by metric key in ranker order, cap TOPN (E006 base list)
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
        # v28 popularity re-rank; scs (pop-fused scores, E006 feeds these to the simulators)
        o = poolpop_order(pid[idx], score[idx], pop, POOLPOP_MU) if len(idx) > 1 else np.arange(len(idx))
        s = np.asarray(score[idx], np.float64)
        mu_pop = POOLPOP_MU * np.where(pid[idx] < 0, 0.0, pop[np.maximum(pid[idx], 0)])
        rec["smiles"] = [str(cands.smiles[idx[j]]) for j in o]
        rec["keys"] = [str(keys[idx[j]]) for j in o]
        rec["forms"] = [str(cands.formula[idx[j]]) + ("|gen" if pid[idx[j]] < 0 else "") for j in o]
        z = (s - s.mean()) / (s.std() + 1e-9)
        rec["scs"] = [float(z[j] + mu_pop[j]) for j in o]
        # raw ranker score + fz (dot product) aligned to the same order, for weak-base fusion arms
        rec["raw"] = [float(s[j]) for j in o]
        rec["fz"] = [float(fz[idx[j]]) for j in o]
        out.append(rec)
        if (si + 1) % 25 == 0:
            print(f"{si + 1} {time.time() - t0:.0f}s", flush=True)
    json.dump(out, open(lists_path, "w"))
    n_listed = sum(1 for r in out if r.get("scs"))
    print(f"phase1 done: {n_listed}/{len(out)} molecules with lists -> {lists_path} ({time.time() - t0:.0f}s)")


def n1a_proxies(spectra: list[dict]) -> list[dict]:
    """[M+NH4]+ / [M-H2O+H]+ -> [M+H]+ proxies (E006 N1A), for molecules with no real [M+H]+."""
    if any(s["adduct"] == "[M+H]+" for s in spectra):
        return []
    out = []
    for s in spectra:
        if s["adduct"] == "[M+NH4]+":
            m = s["prec"] - NH4_M
            prec = m + PROTON
            keep = [(mz, it) for mz, it in zip(s["mz"], s["it"]) if mz < prec - 1.5]
        elif s["adduct"] == "[M-H2O+H]+":
            m = s["prec"] + H2O_M - PROTON
            prec = m + PROTON
            keep = [(mz, it) for mz, it in zip(s["mz"], s["it"]) if mz < s["prec"] - 1.5]
        else:
            continue
        if not keep:
            continue
        out.append(dict(mz=[mz for mz, _ in keep], it=[it for _, it in keep], prec=prec,
                        adduct="[M+H]+", mode=s["mode"], instrument=s["instrument"], ce_ev=s["ce_ev"]))
    return out


def phase2() -> None:
    sys.path.insert(0, str(ICE))
    sys.path.insert(0, str(GL))
    import fuse as ice_fuse
    import gl_fuse

    lists_path = OUTDIR / (os.environ.get("B2_SIM_LISTS", LISTS.name))
    stem = lists_path.stem
    recs = json.load(open(lists_path))
    recs = [r for r in recs if r.get("scs")]
    cache = OUTDIR / f"sim_scores_{stem}.json"
    if os.environ.get("B2_SIM_REUSE") == "1" and cache.exists():
        cached = json.load(open(cache))
        ice_scores, gl_scores = cached["ice"], cached["gl"]
        print(f"reusing cached simulator scores ({len(ice_scores)} ice / {len(gl_scores)} gl)")
    else:
        # ICE items: covered spectra only; candidates = same-formula groups with >=2 members (the only movable ones)
        items = []
        for r in recs:
            cands = ice_fuse.ice_candidates(r["smiles"], r["forms"], TOPN)
            spectra = [s for s in r["spectra"] if s["mode"] == "positive" and s["adduct"] in ("[M+H]+", "[M+Na]+")]
            if cands and spectra:
                items.append(dict(mid=r["mid"], spectra=spectra, cands=cands))
        print(f"ICE items: {len(items)}/{len(recs)} molecules (covered spectra + movable groups)", flush=True)
        t0 = time.time()
        ice_scores = ice_fuse.run_ice(str(ICE), items, workdir=str(OUTDIR / "ice_work"),
                                      device="cuda", budget_s=1800, site=str(OUTDIR / "ice_site"))
        print(f"ICE done {time.time() - t0:.0f}s, molecules scored: {len(ice_scores)}", flush=True)

        # GLACIER items: [M+H]+-only spectra (v29) + N1A proxies for blind molecules
        gl_items = []
        for it in items:
            sp = [s for s in it["spectra"] if s["adduct"] == "[M+H]+"]
            gl_items.append(dict(mid=it["mid"], spectra=sp, cands=it["cands"]))
        covered_gl = {it["mid"] for it in gl_items if it["spectra"]}
        for r in recs:
            if r["mid"] in covered_gl:
                continue
            cands = ice_fuse.ice_candidates(r["smiles"], r["forms"], TOPN)
            px = n1a_proxies(r["spectra"])
            if cands and px:
                gl_items.append(dict(mid=r["mid"], spectra=px, cands=cands))
        gl_items = [it for it in gl_items if it["spectra"]]
        print(f"GLA items: {len(gl_items)} molecules ([M+H]+ or proxy)", flush=True)
        t0 = time.time()
        gl_scores = gl_fuse.run_gl(str(GL), gl_items, workdir=str(OUTDIR / "gl_work"),
                                   device="cuda", budget_s=1800, site=str(OUTDIR / "ice_site"),
                                   wheels=str(ICE / "wheels"), extra_args=["--any-rdkit"])
        print(f"GLA done {time.time() - t0:.0f}s, molecules scored: {len(gl_scores)}", flush=True)
        json.dump({"ice": ice_scores, "gl": gl_scores}, open(cache, "w"))

    # ---- fusion sweep ---------------------------------------------------------------
    def rr(rank):
        return 1.0 / rank if rank is not None and rank <= 25 else 0.0

    def rank_of(order, keys, truth):
        for i, j in enumerate(order, start=1):
            if keys[j] == truth:
                return i
        return None

    def fz_key(r):
        """Reorder one molecule's lists by fz (weak base) and return the reordered fields."""
        order = sorted(range(len(r["keys"])), key=lambda j: -r["fz"][j])
        return dict(mid=r["mid"], truth=r["truth"], smiles=[r["smiles"][j] for j in order],
                    keys=[r["keys"][j] for j in order], forms=[r["forms"][j] for j in order],
                    scs=[r["fz"][j] for j in order])

    # (name, score_field, lam_ice, lam_gl): score_field 'scs' = shipped pop-fused, 'fz' = weak dot-product base
    arms = [("v3 shipped", "scs", 0.0, 0.0),
            ("+ice.1", "scs", 0.1, 0.0), ("+ice.2", "scs", 0.2, 0.0), ("+ice.5", "scs", 0.5, 0.0),
            ("+gl.5", "scs", 0.0, 0.5), ("+i.5+g.5", "scs", 0.5, 0.5),
            ("fz base", "fz", 0.0, 0.0),
            ("fz+ice.5", "fz", 0.5, 0.0), ("fz+gl.5", "fz", 0.0, 0.5), ("fz+i.5+g.5", "fz", 0.5, 0.5),
            ("fz+i1+g1", "fz", 1.0, 1.0)]
    res = {name: {} for name, *_ in arms}
    for r in recs:
        truth = r["truth"]
        ice_d = dict(ice_scores.get(r["mid"], {}))
        gl_d = dict(gl_scores.get(r["mid"], {}))
        variants = {"scs": r, "fz": fz_key(r)}
        for name, fld, li, lg in arms:
            v = variants[fld]
            dicts, lams = [], []
            if li:
                dicts.append(ice_d); lams.append(li)
            if lg:
                dicts.append(gl_d); lams.append(lg)
            if not dicts:
                o = list(range(len(v["keys"])))
            else:
                try:
                    o = gl_fuse.rerank_multi(v["smiles"], v["keys"], v["scs"], v["forms"], dicts, lams, top_n=TOPN)
                except Exception as e:
                    print("rerank failed", r["mid"], repr(e))
                    o = list(range(len(v["keys"])))
            res[name][r["mid"]] = rank_of(o, v["keys"], truth)
    base_ranks = res["v3 shipped"]
    hard = {m: b for m, b in base_ranks.items() if b is None or b > 1}
    print(f"\n=== M3 simulator fusion A/B | n={len(recs)} | v3-hard {len(hard)} ===")
    bm = np.mean([rr(b) for b in base_ranks.values()])
    print(f"{'arm':12s} {'MRR@25':>8s} {'top1':>5s} {'ΔMRR':>8s} {'impr':>4s} {'wors':>4s}")
    for name, *_ in arms:
        rk = res[name]
        v = np.array([rr(x) for x in rk.values()])
        impr = sum(1 for m in rk if rk[m] and base_ranks[m] and rk[m] < base_ranks[m])
        wors = sum(1 for m in rk if rk[m] and base_ranks[m] and rk[m] > base_ranks[m])
        print(f"{name:12s} {v.mean():8.4f} {int((v == 1).sum()):5d} {v.mean() - bm:+8.4f} {impr:4d} {wors:4d}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["1"]:
        phase1(int(sys.argv[2]) if len(sys.argv) > 2 else 250)
    else:
        phase2()
