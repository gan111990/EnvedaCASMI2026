#!/usr/bin/env python
"""Decompose opened neural-proxy errors; no fitting, holdout claim or submission."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "assets/code_v3models/code")]
from b2_engine_rank import dedup_poolpop  # noqa: E402
from casmi import chem  # noqa: E402

PROXY = ROOT / "assets/b2_run/neural_proxy"
OUT = ROOT / "assets/b2_run/error_audit"


def main() -> None:
    assert rdkit.__version__ == "2026.03.3"
    assert (PROXY / "confirmation_usage.json").exists(), "audit only already-opened data"
    OUT.mkdir(exist_ok=True)
    if (OUT / "report.json").exists():
        raise RuntimeError("audit frozen; preserve existing results")
    schema = json.loads((PROXY / "feature_schema.json").read_text())["engine_features"]
    col = {name: i for i, name in enumerate(schema)}
    cache = json.loads((PROXY / "candidate_identities.json").read_text())
    if (OUT / "metric_cache.json").exists():
        cache.update(json.loads((OUT / "metric_cache.json").read_text()))
    taut = rdMolStandardize.TautomerEnumerator()
    def metric(s):
        if s not in cache:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                raise ValueError(f"invalid candidate SMILES: {s}")
            Chem.RemoveStereochemistry(mol)
            cache[s] = Chem.MolToInchiKey(taut.Canonicalize(mol))[:14]
        return cache[s]
    @lru_cache(maxsize=100000)
    def formula(s):
        mol = Chem.MolFromSmiles(s)
        assert mol is not None
        return rdMolDescriptors.CalcMolFormula(mol)
    def answers(path):
        return pd.read_csv(path, dtype=str).set_index("molecule_id").smiles.to_dict()
    final = answers(PROXY / "late/submission.csv")
    baseline = answers(PROXY / "baseline.csv")
    custom = answers(PROXY / "late/variants/submission_CUSTOM.csv")
    neural = {}
    for tag in ("v1", "long"):
        f = pd.read_parquet(PROXY / f"neural_{tag}.parquet")
        neural[tag] = {mid: g.sort_values("baseline_rank", kind="stable") for mid, g in f.groupby("molecule_id", sort=False)}
    pool = pd.read_parquet(ROOT / "assets/pool_v1/pool_meta.parquet", columns=["key", "mass"])
    pool_mass = pool.drop_duplicates("key").set_index("key").mass.to_dict()
    pop = sum(np.load(ROOT / f"assets/pool_pop/{n}.npy").astype(float) for n in ("pool_lsid", "pool_lpmid"))
    queries = pd.read_parquet(PROXY / "queries.parquet", columns=["key", "normalized_smiles"])
    truth_smi = queries.drop_duplicates("key").set_index("key").normalized_smiles.to_dict()
    paths = sorted((PROXY / "groups").glob("*.json"))
    rows = []
    t0 = time.monotonic()
    for number, path in enumerate(paths, 1):
        rec = json.loads(path.read_text())
        d = np.load(path.with_suffix(".npz"))
        keys = np.asarray([metric(str(s)) for s in d["smiles"]])
        target = rec["key"]
        assert metric(truth_smi[target]) == target
        indices = np.flatnonzero(keys == target)
        present = bool(len(indices))
        def sequence(mapping):
            return mapping[rec["gid"]].split(";") if rec["gid"] in mapping else []
        smis, bs, cs = sequence(final), sequence(baseline), sequence(custom)
        fkeys = [metric(s) for s in smis]
        assert len(fkeys) == len(set(fkeys))
        def rank(s):
            return next((i for i, x in enumerate(s, 1) if metric(x) == target), 0)
        rank_final, rank_base = rank(smis), rank(bs)
        rr = 1. / rank_final if rank_final else 0.
        if rank_final == 1: bucket = "correct_leader"
        elif rank_final == 2: bucket = "truth_rank2"
        elif rank_final > 2: bucket = "truth_rank3plus"
        elif present: bucket = "shortlist_loss"
        else: bucket = "candidate_missing"
        assert not rank_final or present
        unique_order = []
        seen = set()
        for i in np.argsort(-d["score"], kind="stable"):
            if keys[i] not in seen:
                seen.add(keys[i]); unique_order.append(int(i))
        rank_engine = next((i for i, j in enumerate(unique_order, 1) if keys[j] == target), 0)
        order60 = dedup_poolpop(d["keys"], d["pid"], d["score"], pop) if len(d["pid"]) else []
        in60 = any(keys[i] == target for i in order60)
        leader = smis[0] if smis else ""
        li = next((i for i, k in enumerate(keys) if leader and k == metric(leader)), None)
        ti = int(indices[0]) if present else None
        nm = chem.neutral_mass(np.array([s["prec"] for s in rec["spectra"]]),
                               np.array([s["adduct"] for s in rec["spectra"]]))
        nm = nm[np.isfinite(nm)]
        target_mass = float(np.median(nm)) if len(nm) else None
        if len(keys) and target_mass is not None:
            assert abs(float(d["x"][0, col["target_mass"]])*1000-target_mass) < .0001
        true_mass = float(pool_mass[target]) if target in pool_mass else None
        ppm = (true_mass-target_mass)/target_mass*1e6 if true_mass and target_mass else None
        leader_library = float(d["x"][li, col["lib_max"]]) if li is not None else 0.
        truth_library = float(d["x"][ti, col["lib_max"]]) if ti is not None else 0.
        row = dict(gid=rec["gid"], key=target, split=rec["split"], cohort=rec["cohort"], regime=rec["regime"],
                   bucket=bucket, rr=rr, loss=1-rr, n_candidates=len(keys), final_candidates=len(smis),
                   full_recall=int(present), shortlist_recall=int(rank_final > 0), top1=int(rank_final == 1),
                   final_rank=rank_final, engine_rank=rank_engine, engine_top60=int(in60),
                   baseline_rank=rank_base, custom_rank=rank(cs), pool_present=int(target in pool_mass),
                   truth_pool_removed=rec["regime"] == "generated_single", truth_ppm=ppm,
                   same_formula_leader=bool(leader and formula(leader) == formula(truth_smi[target])),
                   leader_library=leader_library, truth_library=truth_library,
                   raw_metric_mismatches=int(np.sum(keys != d["keys"])),
                   missing_loss=float(not present), shortlist_loss=float(present and not rank_final),
                   rank2_loss=.5 if rank_final == 2 else 0.,
                   rank3plus_loss=1-rr if rank_final > 2 else 0.)
        for field in ("fz", "ap", "fr_int", "sf_int", "mass_ppm", "is_gen"):
            row[f"leader_{field}"] = float(d["x"][li, col[field]]) if li is not None else None
            row[f"truth_{field}"] = float(d["x"][ti, col[field]]) if ti is not None else None
        row["neural_active"] = False
        heads = {}
        for tag in ("v1", "long", "ensemble"):
            row[f"{tag}_truth_rank"] = 0
            row[f"{tag}_head_rr"] = rr
            row[f"{tag}_fix_head"] = False
            row[f"{tag}_break_head"] = False
        if leader:
            groups = [neural[tag][rec["gid"]] for tag in ("v1", "long")]
            active = all(g.neural_ok.all() for g in groups)
            row["neural_active"] = bool(active)
            if active:
                assert groups[0].smiles.tolist() == groups[1].smiles.tolist()
                names = groups[0].smiles.tolist()
                scores = {tag: neural[tag][rec["gid"]].neural_score.to_numpy() for tag in ("v1", "long")}
                z = lambda a: (a-a.mean()) / max(float(a.std()), 1e-9)
                scores["ensemble"] = .5*z(scores["v1"]) + .5*z(scores["long"])
                for tag, values in scores.items():
                    order = np.argsort(-values, kind="stable")
                    ranked = [names[i] for i in order]
                    nr = rank(ranked)
                    head = ranked[0]
                    heads[tag] = metric(head)
                    new = [head] + [s for s in smis if s != head]
                    assert sorted(new) == sorted(smis)
                    new_rank = rank(new)
                    new_rr = 1./new_rank if new_rank else 0.
                    row[f"{tag}_truth_rank"] = nr
                    row[f"{tag}_head_rr"] = new_rr
                    row[f"{tag}_fix_head"] = rank_final != 1 and metric(head) == target
                    row[f"{tag}_break_head"] = rank_final == 1 and metric(head) != target
        row["neural_heads_agree"] = bool(heads and heads["v1"] == heads["long"])
        assert abs(row["loss"] - sum(row[k] for k in ("missing_loss", "shortlist_loss", "rank2_loss", "rank3plus_loss"))) < 1e-12
        rows.append(row)
        if number % 100 == 0:
            elapsed = time.monotonic()-t0
            (OUT / "metric_cache.json").write_text(json.dumps(cache))
            print(f"audit {number}/{len(paths)} {elapsed:.0f}s ETA={elapsed/number*(len(paths)-number):.0f}s", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "per_query.csv", index=False)
    frame[frame.bucket.ne("correct_leader")].to_csv(OUT / "errors.csv", index=False)
    summary = frame.groupby(["cohort", "regime"]).agg(
        cases=("gid", "size"), mrr=("rr", "mean"), top1=("top1", "mean"),
        full_recall=("full_recall", "mean"), shortlist_recall=("shortlist_recall", "mean"),
        missing_loss=("missing_loss", "mean"), shortlist_loss=("shortlist_loss", "mean"),
        rank2_loss=("rank2_loss", "mean"), rank3plus_loss=("rank3plus_loss", "mean"))
    summary.to_csv(OUT / "summary.csv")
    buckets = pd.crosstab([frame.cohort, frame.regime], frame.bucket)
    buckets.to_csv(OUT / "error_counts.csv")
    counterfactual = frame.groupby(["cohort", "regime"])[
        [f"{tag}_{suffix}" for tag in ("v1", "long", "ensemble") for suffix in ("head_rr", "fix_head", "break_head")]].agg(["mean", "sum"])
    counterfactual.to_csv(OUT / "neural_head_diagnostic.csv")
    gates = []
    for (cohort, regime), g in frame.groupby(["cohort", "regime"]):
        for name, mask in (("all", pd.Series(True, index=g.index)),
                           ("weak_library", g.leader_library.lt(.87)),
                           ("agreement", g.neural_heads_agree),
                           ("agreement_weak_library", g.neural_heads_agree & g.leader_library.lt(.87))):
            active = g[mask]
            gates.append(dict(cohort=cohort, regime=regime, gate=name, eligible=len(active),
                              fixes=int(active.ensemble_fix_head.sum()), breaks=int(active.ensemble_break_head.sum()),
                              delta_over_all_cases=float((active.ensemble_head_rr-active.rr).sum()/len(g))))
    pd.DataFrame(gates).to_csv(OUT / "head_gate_diagnostic.csv", index=False)
    source_files = [PROXY / "manifest.json", PROXY / "late/submission.csv", PROXY / "neural_v1.parquet", PROXY / "neural_long.parquet"]
    report = dict(cases=len(frame), identities=frame.key.nunique(), bucket_counts=frame.bucket.value_counts().to_dict(),
                  metric_rows_changed=int(frame.raw_metric_mismatches.sum()), metric_cache_structures=len(cache),
                  seconds=time.monotonic()-t0, labels="all 300 identities are opened development now",
                  policy="fixed .75 neural-tail proxy; full metric recanonicalization; zero/fallback cases retained",
                  mass_coordinate="target reconstructed from raw precursors/adducts; engine target_mass feature is divided by 1000",
                  sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                  limitation="Regimes are synthetic interventions, not hidden-test proportions. Smaller engine omits strong-stack channels; public ranker overlap unknown. No validation gain claim.")
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    (OUT / "metric_cache.json").write_text(json.dumps(cache))
    print(summary.to_string(), flush=True)
    print(buckets.to_string(), flush=True)
    print("AUDIT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
