#!/usr/bin/env python
"""Diagnose frozen FIORA on opened, query-excluded late-neural candidates.

This is development evidence: candidate generation is the smaller audited
engine proxy, not the complete scored recipe. No fresh labels are claimed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/b2_run/fiora_diagnosis"
MODEL = ROOT / "assets/b2_run/fiora_train_v1"
POPULATIONS = {"old300": ROOT / "assets/b2_run/neural_proxy",
               "opened850": ROOT / "assets/b2_run/leader_verifier/proxy"}
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "assets/fiora")]


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare() -> None:
    """Audit and freeze development inputs before inspecting FIORA outcomes."""
    if (OUT / "design.json").exists():
        raise RuntimeError("Diagnosis design exists; resume scoring rather than overwrite")
    train = pd.read_parquet(MODEL / "identities.parquet")
    train = train[train.split.eq("train")]
    audits = {}
    for name, folder in POPULATIONS.items():
        ids = pd.read_parquet(folder / "identities.parquet")
        assert not set(ids.key) & set(train.key), "FIORA training identity overlap"
        clean = ids[~ids.scaffold_group.isin(train.scaffold_group)]
        assert not set(clean.scaffold_group) & set(train.scaffold_group)
        audit = json.loads((folder / "audit.json").read_text())
        assert audit["passed"] and audit["identical_neural_splits"]
        files = ["cases.parquet", "case_queries.parquet", "late/submission.csv",
                 "baseline.csv", "identities.parquet", "audit.json", "manifest.json"]
        audits[name] = dict(identities=len(clean), excluded_training_scaffold_overlap=len(ids)-len(clean),
                            eligible_keys=sorted(clean.key), cases=len(pd.read_parquet(folder / "cases.parquet")),
                            files={n:digest(folder / n) for n in files})
    save(OUT / "design.json", dict(
        state_sha256=digest(MODEL / "best_state.pt"), populations=audits,
        weight=.25, arms=["control", "fiora_full", "fiora_tail_only", "fiora_head_only"],
        purpose="Attribute fixed .25 head and tail effects after the existing neural stage",
        exclusion="FIORA train keys/scaffolds excluded; previously audited holdout neural weights and FPNet-held queries",
        labels="All populations already opened. Development diagnosis only; no independent confirmation.",
        caveat="Exact late-neural/priors functions on smaller candidate engine; physical/second-engine/PubChem/outsider stages absent. Public ranker overlap unknown.",
        policy="No weight sweep. Head-only moves proposed new leader to rank1 while preserving all other relative order. Tail-only fixes incumbent leader."))


_SCORER = None
_INPUTS = {}


def initialize() -> None:
    global _SCORER
    from fiora_runtime import Scorer
    import torch
    _SCORER = Scorer(MODEL, "cpu")
    torch.set_num_threads(1)
    for name, folder in POPULATIONS.items():
        q = pd.read_parquet(folder / "case_queries.parquet")
        _INPUTS[name] = {str(k):g for k,g in q.groupby("molecule_id", sort=False)}


def job(task):
    from fiora_runtime import supported_views
    name, record, text = task
    dest = OUT / "scores" / name / (record["gid"] + ".json")
    if dest.exists():
        return "cached"
    result = dict(record, population=name, original=text.split(";") if text else [],
                  candidates=[], views=0, error=None)
    try:
        original = result["original"]
        q = _INPUTS[name].get(str(record["gid"]))
        if len(original)>1 and q is not None:
            views = supported_views(q)
            result["views"] = len(views)
            if len(views):
                ids = [_SCORER.identity(s) for s in original]
                assert len({k for k,_ in ids}) == len(original)
                # Different-formula candidates never compete; no simulation needed.
                relevant = [s for s,(_,f) in zip(original,ids) if f == ids[0][1]]
                simulated = {r["smiles"]:r["fiora"] for r in _SCORER.scores(relevant,views)} if len(relevant)>1 else {}
                result["candidates"] = [dict(position=i,smiles=s,metric_key=k,formula=f,fiora=simulated.get(s,0.))
                                         for i,(s,(k,f)) in enumerate(zip(original,ids),1)]
    except Exception as exc:
        result["error"] = repr(exc)[:500]
    save(dest,result)
    return "error" if result["error"] else "scored"


def score(workers: int) -> None:
    design = json.loads((OUT / "design.json").read_text())
    assert digest(MODEL / "best_state.pt") == design["state_sha256"]
    tasks = []
    for name, folder in POPULATIONS.items():
        for n,h in design["populations"][name]["files"].items():
            assert digest(folder / n) == h, (name,n)
        answers = pd.read_csv(folder / "late/submission.csv",dtype=str).set_index("molecule_id").smiles.to_dict()
        for r in pd.read_parquet(folder / "cases.parquet").to_dict("records"):
            if r["key"] in design["populations"][name]["eligible_keys"]:
                tasks.append((name,r,answers.get(r["gid"],"")))
    started = time.monotonic(); counts = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for n,status in enumerate(pool.map(job,tasks,chunksize=4),1):
            counts[status] = counts.get(status,0)+1
            if n%50 == 0 or n==len(tasks):
                elapsed = time.monotonic()-started
                print(f"FIORA diagnosis {n}/{len(tasks)} {elapsed:.0f}s ETA {elapsed/n*(len(tasks)-n):.0f}s {counts}",flush=True)
    save(OUT / "scoring_complete.json",dict(cases=len(tasks),counts=counts,seconds=time.monotonic()-started))


def variants(item):
    from fiora_runtime import reorder
    original = item["original"]
    result = {"control":original}
    c = item["candidates"]
    full = reorder(c,.25) if c and not item["error"] else original
    tail = original.copy(); head = original.copy()
    if original:
        tail = [original[0]] + [s for s in full if s != original[0]]
        head = [full[0]] + [s for s in original if s != full[0]]
    result.update(fiora_full=full,fiora_tail_only=tail,fiora_head_only=head)
    return result


def report() -> None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*"); enum = rdMolStandardize.TautomerEnumerator(); keys = {}
    # Reuse the pinned identities already canonicalized by the audited public
    # scorer, checking them against every new portable-scorer identity.
    for folder in POPULATIONS.values():
        keys.update(json.loads((folder / "candidate_identities.json").read_text()))
    assert (OUT / "scoring_complete.json").exists()
    rows = []
    for path in sorted((OUT / "scores").glob("*/*.json")):
        item = json.loads(path.read_text())
        for candidate in item["candidates"]:
            assert keys[candidate["smiles"]] == candidate["metric_key"]
        for s in item["original"]:
            if s not in keys:
                mol=Chem.MolFromSmiles(s); assert mol is not None
                keys[s]=Chem.MolToInchiKey(enum.Canonicalize(mol))[:14]
        base = item["original"]
        for arm,smiles in variants(item).items():
            rr = next((1./i for i,s in enumerate(smiles,1) if keys[s]==item["key"]),0.)
            rows.append({k:item[k] for k in ["population","gid","key","cohort","split","regime","views","error"]} |
                        dict(arm=arm,rr=rr,changed=smiles!=base,head_changed=bool(smiles and smiles[0]!=base[0]),
                             truth_in_list=any(keys[s]==item["key"] for s in base)))
    frame=pd.DataFrame(rows); frame.to_csv(OUT / "per_case.csv",index=False)
    baseline=frame[frame.arm.eq("control")].set_index(["population","gid"]).rr
    frame["baseline"]=[baseline.loc[(r.population,r.gid)] for r in frame.itertuples()]
    frame["delta"]=frame.rr-frame.baseline
    macro=frame.groupby(["arm","key","cohort"],as_index=False)[["rr","baseline","delta"]].mean()
    summaries=[]
    for arm,g in macro.groupby("arm"):
        delta=g.delta.to_numpy(); rng=np.random.default_rng(20261108)
        boots=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(10000)])
        cg=frame[frame.arm.eq(arm)]
        summaries.append(dict(arm=arm,identities=len(g),mrr=float(g.rr.mean()),baseline=float(g.baseline.mean()),
                             delta=float(g.delta.mean()),descriptive_ci=np.quantile(boots,[.025,.975]).tolist(),
                             cohorts=g.groupby("cohort").delta.mean().to_dict(),up=int((g.delta>0).sum()),down=int((g.delta<0).sum()),
                             cases_changed=int(cg.changed.sum()),heads_changed=int(cg.head_changed.sum()),
                             correct_heads_broken=int(((cg.baseline==1)&(cg.rr<1)).sum()),
                             heads_fixed=int(((cg.baseline<1)&(cg.rr==1)).sum())))
    save(OUT / "diagnosis.json",dict(arms=summaries,cases=frame.gid.nunique(),
         scoring_errors=int(frame[frame.arm.eq("control")].error.notna().sum()),
         caveat=json.loads((OUT / "design.json").read_text())["caveat"],
         labels="Previously opened development identities; descriptive CIs, no fresh confirmation"))
    print(json.dumps(summaries,indent=2),flush=True)


def matched() -> None:
    """Compare the frozen overlay before/after late ranking on identical cases.

    Only cases with the same incumbent formula can reuse the saved partial
    simulations. Report exclusions rather than assigning unscored values zero.
    """
    from fiora_runtime import reorder
    maps = {}; baselines = {}
    for name,folder in POPULATIONS.items():
        maps[name] = json.loads((folder / "candidate_identities.json").read_text())
        baselines[name] = pd.read_csv(folder / "baseline.csv",dtype=str).set_index("molecule_id").smiles.to_dict()
    rows=[]; excluded=0
    for path in sorted((OUT / "scores").glob("*/*.json")):
        item=json.loads(path.read_text()); name=item["population"];late=item["original"]
        text=baselines[name].get(item["gid"],"");base=text.split(";") if text else []
        assert sorted(base)==sorted(late)
        candidates={r["smiles"]:r for r in item["candidates"]}
        if candidates and candidates[base[0]]["formula"]!=candidates[late[0]]["formula"]:
            excluded+=1;continue
        for stage,original in [("engine_pop",base),("late_neural_doc",late)]:
            scored=[dict(candidates[s],position=i) for i,s in enumerate(original,1)] if candidates else []
            proposed=reorder(scored,.25) if scored and not item["error"] else original
            for arm,smiles in [("control",original),("fiora_full",proposed)]:
                rr=next((1./i for i,s in enumerate(smiles,1) if maps[name][s]==item["key"]),0.)
                rows.append(dict(population=name,gid=item["gid"],key=item["key"],cohort=item["cohort"],stage=stage,arm=arm,rr=rr))
    frame=pd.DataFrame(rows);frame.to_csv(OUT / "matched_stages.csv",index=False)
    summary=[]
    for stage,g in frame.groupby("stage"):
        p=g.groupby(["key","cohort","arm"]).rr.mean().unstack("arm").reset_index()
        delta=p.fiora_full-p.control
        summary.append(dict(stage=stage,identities=len(p),baseline=float(p.control.mean()),
                            mrr=float(p.fiora_full.mean()),delta=float(delta.mean()),
                            cohorts=delta.groupby(p.cohort).mean().to_dict(),up=int((delta>0).sum()),down=int((delta<0).sum())))
    save(OUT / "matched_stage_diagnosis.json",dict(stages=summary,
         excluded_incumbent_formula_mismatch_cases=excluded,
         scope="Matched opened cases and candidate sets; no fresh labels, smaller engine/late-neural proxy"))
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","score","report","matched"])
    p.add_argument("--workers",type=int,default=4);a=p.parse_args()
    if a.stage=="score":score(a.workers)
    else:globals()[a.stage]()
