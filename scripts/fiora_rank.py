#!/usr/bin/env python
"""Development-only FIORA same-formula ranking on a matched engine proxy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "assets/code_v3models/code")]
from fiora_train import OUT, encoders, save, sha


def query_path(split: str) -> Path:
    return OUT / ("queries.parquet" if split == "dev" else "confirmation_queries.parquet")


def stage_path(stage: str, split: str) -> Path:
    return OUT / stage if split == "dev" else OUT / "confirmation" / stage


def candidates(split: str = "dev") -> None:
    import torch
    torch.set_num_threads(4)
    from b2_engine_rank import assemble_work, load_stack, KIT, POOL, MODELS, WORK, spectra_and_target, _order_scores, dedup_poolpop
    from casmi.engine import FEATURES
    q = pd.read_parquet(query_path(split))
    q = q[q.split.eq(split)]
    identities = pd.read_parquet(OUT / "identities.parquet")
    assert set(q.key) == set(identities.loc[identities.split.eq(split), "key"])
    st = pd.read_parquet(POOL / "train_structs.parquet").merge(pd.read_parquet(ROOT / "assets/ckpts/split.parquet"), on="sid", how="left", validate="one_to_one")
    assert np.array_equal(st.sid.to_numpy(), np.arange(len(st)))
    engine, ranker = load_stack(assemble_work(WORK, KIT, POOL), [str(ROOT / "assets/ckpts/fpnet_fold0_last.pt")], str(MODELS / "ranker_0.pkl"))
    hidden = st.fold.notna()
    excluded = hidden.to_numpy()[engine.L.sid]
    assert st.loc[hidden, "key"].isin(q.key).sum() >= len(q.key.unique())
    assert not set(st.key.to_numpy()[engine.L.sid[~excluded]]) & set(q.key)
    pop = sum(np.log1p(np.load(ROOT / f"assets/pool_pop/{name}.npy").astype(np.float64)) for name in ["pool_lsid", "pool_lpmid"])
    dest = stage_path("candidates", split); dest.mkdir(parents=True, exist_ok=True)
    started = time.time()
    for i, (key, g) in enumerate(q.groupby("key", sort=True)):
        path = dest / (key + ".json")
        if path.exists(): continue
        spectra, mass = spectra_and_target(g)
        c, x, info = engine.run(spectra, mass, exclude=excluded)
        score = _order_scores(x, FEATURES, ranker) if len(c.pid) else np.zeros(0)
        ix = dedup_poolpop(c.key, c.pid, score, pop, cap=60)[:25] if len(c.pid) else []
        save(path, dict(key=key, cohort=str(g.cohort.iloc[0]), smiles=[str(c.smiles[j]) for j in ix],
                        engine_keys=[str(c.key[j]) for j in ix], full_candidates=len(c.pid)))
        if (i+1) % 20 == 0:
            print("candidates", i+1, "of", q.key.nunique(), "elapsed", round(time.time()-started), flush=True)
    save(stage_path("candidate_contract.json", split), dict(excluded_spectra=int(excluded.sum()), identities=q.key.nunique(), split=split,
         backbone="FPNet fold0 excluded query identities; all held and NP aliases hidden from direct/analog references",
         baseline="v3 raw shipped cache + ranker0 + pool popularity .15, fixed top25, generate=True",
         scope="engine-only proxy; public ranker training overlap unknown, not .473 full-stack validation"))


def cosine(observed_mz, observed_it, predicted: dict) -> float:
    """Strict20ppm one-to-one sqrt cosine; unmatched peaks stay in both norms."""
    om, oi = np.asarray(observed_mz, float), np.asarray(observed_it, float)
    pm, pi = np.asarray(predicted["mz"], float), np.asarray(predicted["intensity"], float)
    good = np.isfinite(om) & np.isfinite(oi) & (om > 0) & (oi > 0)
    om, oi = om[good], oi[good]
    # Multiple cleavage paths predicting the same ion contribute once after sum.
    rounded = np.round(pm, 8); unique, inv = np.unique(rounded, return_inverse=True)
    pi = np.bincount(inv, weights=pi); pm = unique
    denominator = np.sqrt(oi.sum()*pi.sum())
    if not denominator: return 0.
    edges = []
    for i, mass in enumerate(om):
        for j in np.where(abs(pm-mass) <= mass*20e-6)[0]:
            edges.append((float(np.sqrt(oi[i]*pi[j])), i, int(j)))
    used_o, used_p, numerator = set(), set(), 0.
    for weight, i, j in sorted(edges, reverse=True):
        if i not in used_o and j not in used_p:
            numerator += weight; used_o.add(i); used_p.add(j)
    return numerator/denominator


def score(split: str = "dev") -> None:
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from fiora.MOL.Metabolite import Metabolite
    from fiora.GNN.FioraModel import FioraModel
    from fiora.MS.SimulationFramework import SimulationFramework
    assert (OUT / "training_complete.json").exists()
    torch.set_num_threads(4); RDLogger.DisableLog("rdApp.*")
    selected = json.loads((OUT / "selection.json").read_text())
    assert sha(OUT / "best_state.pt") == selected["state_sha256"]
    if split == "confirm":
        frozen = json.loads((OUT / "confirmation_frozen.json").read_text())
        assert sha(OUT / "best_state.pt") == frozen["state_sha256"]
    model = FioraModel.load_from_state_dict(str(OUT / "best.pt")).cuda().eval()
    sim = SimulationFramework(None, dev="cuda:0")
    node, bond, cov, rt = encoders()
    enum = rdMolStandardize.TautomerEnumerator()
    q = pd.read_parquet(query_path(split)); q = q[q.split.eq(split)]
    dest = stage_path("scores", split); dest.mkdir(parents=True, exist_ok=True)
    for n, (key, g) in enumerate(q.groupby("key", sort=True)):
        path = dest / (key + ".json")
        if path.exists(): continue
        candidates = json.loads((stage_path("candidates", split) / path.name).read_text())
        result, errors = [], []
        for position, smiles in enumerate(candidates["smiles"], 1):
            try:
                cm = Chem.MolFromSmiles(smiles)
                metric_key = Chem.MolToInchiKey(enum.Canonicalize(cm))[:14]
                assert metric_key == candidates["engine_keys"][position-1], "candidate metric identity mismatch"
                formula = rdMolDescriptors.CalcMolFormula(cm)
                mol = Metabolite(smiles); mol.create_molecular_structure_graph(); mol.compute_graph_attributes(node, bond); mol.fragment_MOL(depth=1)
                scores = []
                for r in g.itertuples(index=False):
                    mol.add_metadata(dict(name=key, collision_energy=float(r.ce), precursor_mode="[M+H]+", instrument=r.instrument, precursor_mz=float(r.precursor_mz)), cov, rt)
                    with torch.no_grad():
                        predicted = sim.simulate_and_score(mol, model=model, query_peaks=None, as_batch=True, min_intensity=.00001)["sim_peaks"]
                    mz = np.asarray(r.ms2_mzs); it = np.asarray(r.ms2_normalized_intensities)
                    mask = mz <= r.precursor_mz+2
                    valid_indices = np.argsort(-it[mask], kind="stable")[:512]
                    scores.append(cosine(mz[mask][valid_indices], it[mask][valid_indices], predicted))
                result.append(dict(position=position, smiles=smiles, metric_key=metric_key, formula=formula, fiora=float(np.mean(scores))))
            except (ValueError, AssertionError, RuntimeError, IndexError, KeyError) as exc:
                errors.append(dict(position=position, error=str(exc)[:300]))
        # Partial scoring falls back to the entire existing list, preserving tails.
        save(path, dict(key=key, cohort=str(g.cohort.iloc[0]), candidates=result, errors=errors,
                        fallback=bool(errors), original=candidates))
        if (n+1) % 20 == 0: print("scored", n+1, flush=True)


def evaluate() -> None:
    paths = sorted((OUT / "scores").glob("*.json"))
    assert len(paths) == 200
    rows = []
    for path in paths:
        item = json.loads(path.read_text()); c = item["candidates"]
        for weight in (0., .05, .1, .25, .5, 1.):
            original = item["original"]["engine_keys"]
            if item["fallback"] or not c:
                keys = original
            else:
                keys = [r["metric_key"] for r in c]
                # Changes compete only in positions of the incumbent's formula.
                group = [i for i,r in enumerate(c) if r["formula"] == c[0]["formula"]]
                values = np.array([c[i]["fiora"] for i in group])
                z = (values-values.mean())/(values.std()+1e-9)
                combined = -np.log1p(np.asarray(group)) + weight*z
                order = np.argsort(-combined, kind="stable")
                output = keys.copy()
                for i, j in zip(group, order): output[i] = keys[group[j]]
                keys = output
            seen = set(); keys = [k for k in keys if not (k in seen or seen.add(k))]
            rr = next((1./i for i,k in enumerate(keys[:25],1) if k == item["key"]), 0.)
            rows.append(dict(key=item["key"], cohort=item["cohort"], weight=weight, rr=rr, fallback=item["fallback"], truth_in_list=item["key"] in keys))
    frame = pd.DataFrame(rows); frame.to_csv(OUT / "dev_ranking.csv", index=False)
    base = frame.query("weight == 0").set_index("key").rr
    summaries = []
    for weight, g in frame.groupby("weight"):
        g = g.copy(); g["baseline"] = g.key.map(base); g["delta"] = g.rr-g.baseline
        summaries.append(dict(weight=float(weight), mrr=float(g.rr.mean()), delta=float(g.delta.mean()),
            cohorts=g.groupby("cohort").delta.mean().to_dict(), up=int((g.delta>0).sum()), down=int((g.delta<0).sum())))
    choices = [r for r in summaries if r["weight"] > 0 and r["delta"] > 0 and r["cohorts"]["public_np_proxy"] > 0 and r["cohorts"]["tims_synthetic"] >= 0]
    chosen = max(choices, key=lambda r:(r["delta"], -r["weight"])) if choices else None
    save(OUT / "development_gate.json", dict(identities=200, arms=summaries, selected=chosen,
         passed=chosen is not None, confirmation_opened=False,
         caveat="engine-only query-excluded candidate proxy, not full-stack CV; public ranker overlap unknown"))
    print((OUT / "development_gate.json").read_text(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["candidates", "score", "evaluate"])
    p.add_argument("--split", choices=["dev", "confirm"], default="dev"); a = p.parse_args()
    if a.stage == "evaluate":
        assert a.split == "dev", "Use fiora_confirmation.py for frozen confirmation evaluation"
        evaluate()
    else:
        {"candidates":candidates, "score":score}[a.stage](a.split)
