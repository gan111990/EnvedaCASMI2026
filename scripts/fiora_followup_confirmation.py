#!/usr/bin/env python
"""One-shot fresh confirmation for a diagnosis-selected frozen FIORA policy.

CPU execution uses the audited holdout checkpoints, never full-refit weights.
This is a late-neural proxy, not complete scored-stack CV.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "assets/fiora"),
               str(ROOT / "assets/code_v3models/code")]
import neural_validation_proxy as proxy
import m3b_pilot
from fiora_diagnosis import save, digest, variants

OUT = ROOT / "assets/b2_run/fiora_followup"
BASE = ROOT / "assets/b2_run/neural_proxy"
MODEL = ROOT / "assets/b2_run/fiora_train_v1"


def prepare(arm: str) -> None:
    if (OUT / "selection.json").exists():
        raise RuntimeError("Selection and confirmation population already frozen")
    st=m3b_pilot.tables()
    scaff=pd.read_parquet(ROOT / "assets/foldsafe_kit/structures.parquet",
                          columns=["inchikey14","scaffold_group"]).drop_duplicates("inchikey14").set_index("inchikey14").scaffold_group
    st["scaffold_group"]=st.inchikey14.map(scaff)
    usage=json.loads((ROOT / "assets/b2_run/validation_usage.json").read_text())
    opened=pd.concat([pd.read_parquet(ROOT / p["identities"]) for p in usage["populations"]])
    for r in usage.get("reservations",[]):
        x=pd.read_parquet(ROOT/r["identities"])
        if "split_column" in r:x=x[x[r["split_column"]].eq(r["split_value"])]
        opened=pd.concat([opened,x])
    mol=pd.read_parquet(proxy.V1 / "molecules.parquet")
    used=np.load(proxy.V1 / "validation_candidates.npz")
    eligible=set(mol.loc[mol.split.eq("validation"),"key"])-set(mol.iloc[[int(x) for x in used.files]].key)
    pool=pd.read_parquet(m3b_pilot.POOL / "pool_meta.parquet",columns=["key"])
    c=st[st.fold.eq("hold") & st.key.isin(eligible) & st.key.isin(pool.key)
         & st.mass.between(230,460) & ~st.key.isin(opened.key)
         & ~st.scaffold_group.isin(opened.scaffold_group)].sort_values("n_spec",ascending=False).drop_duplicates("key").copy()
    mask=sum(1<<i for i in (2,3,4,5,6,7,10))
    c=c[c.n_tims.gt(0) | ((c.libmask.astype(np.int64)&mask)!=0)].copy()
    c["cohort"]=np.where(c.n_tims.gt(0),"tims_synthetic","public_np_proxy")
    c["order"]=c.key.map(lambda k:hashlib.sha256(("20261108-followup:"+k).encode()).hexdigest())
    chosen=[];blocked=set()
    # Only 39 genuinely public-NP identities survive the library-mask filter.
    # Freeze a small scoped check, retaining nine unused NP identities rather
    # than claiming the depleted joint holdout is a representative NP panel.
    for cohort,count in [("public_np_proxy",30),("tims_synthetic",170)]:
        g=c[c.cohort.eq(cohort)&~c.scaffold_group.isin(blocked)].sort_values("order").drop_duplicates("scaffold_group").head(count)
        assert len(g)==count,(cohort,len(g))
        chosen.append(g);blocked.update(g.scaffold_group)
    ids=pd.concat(chosen).drop(columns="order");ids["head_split"]="confirm"
    assert len(ids)==200 and ids.scaffold_group.is_unique and ids.key.is_unique
    assert not set(ids.key)&set(opened.key) and not set(ids.scaffold_group)&set(opened.scaffold_group)
    OUT.mkdir(parents=True,exist_ok=True);ids.to_parquet(OUT / "identities.parquet",index=False)
    save(OUT / "selection.json",dict(arm=arm,weight=.25,state_sha256=digest(MODEL / "best_state.pt"),
         diagnosis_sha256=digest(ROOT / "assets/b2_run/fiora_diagnosis/diagnosis.json"),
         identities_sha256=digest(OUT / "identities.parquet"),counts=ids.cohort.value_counts().to_dict(),
         selection="Frozen before reading fresh spectra or computing outcomes. No tuning after confirmation.",
         gate="Overall paired identity bootstrap lower95>0, NP delta>0, synthetic delta>=0",
         scope="query-excluded late-neural proxy, not full-stack CV; public ranker overlap unknown; only30 public-NP identities, low NP power"))
    usage.setdefault("reservations",[]).append(dict(identities="assets/b2_run/fiora_followup/identities.parquet",status="RESERVED; fixed FIORA followup confirmation, labels not opened"))
    save(ROOT / "assets/b2_run/validation_usage.json",usage)
    # Materialize only after reservation and policy freeze.
    wanted=st[st.key.isin(ids.key)]
    cols=["ingest_lib","inchikey14","normalized_smiles","instrument_type","adduct","ionization_mode",
          "precursor_mz","collision_energy_ev","ms2_mzs","ms2_normalized_intensities"]
    q=pd.read_parquet(ROOT / "data/extracted/train.parquet",columns=cols,
                      filters=[("inchikey14","in",wanted.inchikey14.tolist())])
    q["key"]=q.inchikey14.map(st.set_index("inchikey14").key)
    metric=pd.read_parquet(ROOT / "weights/metric_keys.parquet",columns=["normalized_smiles","metric_key"])
    assert np.array_equal(q.key,q.normalized_smiles.map(metric.set_index("normalized_smiles").metric_key))
    from casmi.build import LIB_IX
    lookup=ids.set_index("key");rows=[]
    for key,g in q.groupby("key",sort=True):
        info=lookup.loc[key]
        source="enveda-180" if info.cohort=="tims_synthetic" else g.ingest_lib.value_counts().index[0]
        g=g[g.ingest_lib.eq(source)].copy();g["ce_tag"]=g.collision_energy_ev.map(str)
        g=g.drop_duplicates(["adduct","ionization_mode","ce_tag"]).head(6)
        assert len(g)
        for r in g.drop(columns="ce_tag").to_dict("records"):
            r.update(split="confirm",cohort=info.cohort,source_lib=LIB_IX[source]);rows.append(r)
    pd.DataFrame(rows).to_parquet(OUT / "queries.parquet",index=False)
    shutil.copy2(BASE / "audit.json",OUT / "audit.json")
    for name in ["source","priors"]:
        (OUT / name).symlink_to(BASE / name,target_is_directory=True)
    save(OUT / "manifest.json",dict(checkpoint_sha256=digest(m3b_pilot.CKPT),
         query_sha256=digest(OUT / "queries.parquet"),audit_sha256=digest(OUT / "audit.json"),
         exclusion="all registered opened/reserved keys/scaffolds; neural training and checkpoint-selection; FPNet hold",
         counts=ids.cohort.value_counts().to_dict()))
    print("FOLLOWUP RESERVED",len(ids),"identities",len(rows),"spectra",flush=True)


def features() -> None:
    import torch
    torch.set_num_threads(4)
    # Reuse the audited candidate implementation with an explicit CPU device.
    original=m3b_pilot.load_stack
    def cpu_stack(*args,**kwargs):
        return original(*args,**dict(kwargs,device="cpu"))
    m3b_pilot.load_stack=cpu_stack;m3b_pilot.OUT=OUT
    m3b_pilot.features()


def neural() -> None:
    import torch
    torch.set_num_threads(4);proxy.OUT=OUT
    proxy.evidence()
    sys.path.insert(0,str(OUT / "source"))
    from neural_scores import score
    audit=json.loads((OUT / "audit.json").read_text())
    for tag,bundle in [("v1",proxy.V1),("long",proxy.LONG)]:
        assert digest(bundle / "best_validation_model.pt")==audit["files"][f"{tag}/best_validation_model.pt"]
        score(bundle,"best_validation_model.pt",OUT/"evidence.parquet",OUT/"case_queries.parquet",
              OUT/f"neural_{tag}.parquet","cpu")
        errors=json.loads((OUT/f"neural_{tag}.parquet.errors.json").read_text())
        assert all(e["error"]=="No usable spectra after the training preprocessing filters" for e in errors),errors
    proxy.late()


def confirm() -> None:
    from fiora_runtime import Scorer,supported_views
    if (OUT / "confirmation_opened.json").exists():
        raise RuntimeError("Confirmation already opened; do not rerun selection")
    selected=json.loads((OUT / "selection.json").read_text())
    assert selected["state_sha256"]==digest(MODEL / "best_state.pt")
    save(OUT / "confirmation_opened.json",dict(selection_sha256=digest(OUT / "selection.json"),arm=selected["arm"]))
    usage_path=ROOT / "assets/b2_run/validation_usage.json";usage=json.loads(usage_path.read_text())
    usage["populations"].append(dict(identities="assets/b2_run/fiora_followup/identities.parquet",status="OPENED for fixed FIORA followup confirmation"))
    for r in usage["reservations"]:
        if r["identities"]=="assets/b2_run/fiora_followup/identities.parquet":r["status"]="OPENED once for frozen followup"
    save(usage_path,usage)
    scorer=Scorer(MODEL,"cpu");q=pd.read_parquet(OUT / "case_queries.parquet")
    groups={str(k):g for k,g in q.groupby("molecule_id")}
    answers=pd.read_csv(OUT / "late/submission.csv",dtype=str).set_index("molecule_id").smiles.to_dict()
    cases=pd.read_parquet(OUT / "cases.parquet");rows=[];start=time.monotonic()
    for n,r in enumerate(cases.to_dict("records"),1):
        text=answers.get(r["gid"],"");original=text.split(";") if text else []
        item=dict(r,original=original,candidates=[],error=None)
        try:
            views=supported_views(groups[r["gid"]]) if r["gid"] in groups else pd.DataFrame()
            if len(original)>1 and len(views):item["candidates"]=scorer.scores(original,views)
        except Exception as exc:item["error"]=repr(exc)[:500]
        output=variants(item)[selected["arm"]]
        for arm,smiles in [("control",original),(selected["arm"],output)]:
            keys=[scorer.identity(s)[0] for s in smiles]
            rr=next((1./i for i,k in enumerate(keys,1) if k==r["key"]),0.)
            rows.append(dict(key=r["key"],cohort=r["cohort"],gid=r["gid"],regime=r["regime"],arm=arm,rr=rr,error=item["error"]))
        save(OUT / "scores" / (r["gid"]+".json"),item)
        if n%25==0:print("confirm inference",n,"/",len(cases),round(time.monotonic()-start),"s",flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(OUT / "confirmation_per_case.csv",index=False)
    table=frame.pivot(index=["key","cohort","gid"],columns="arm",values="rr").reset_index()
    table["delta"]=table[selected["arm"]]-table.control
    macro=table.groupby(["key","cohort"],as_index=False)[["control",selected["arm"],"delta"]].mean()
    rng=np.random.default_rng(20261108);d=macro.delta.to_numpy()
    ci=np.quantile([rng.choice(d,len(d),replace=True).mean() for _ in range(10000)],[.025,.975]).tolist()
    cohorts=macro.groupby("cohort").delta.mean().to_dict()
    result=dict(arm=selected["arm"],identities=len(macro),cases=len(cases),baseline=float(macro.control.mean()),
                mrr=float(macro[selected["arm"]].mean()),delta=float(macro.delta.mean()),ci95=ci,
                cohorts=cohorts,up=int((d>0).sum()),down=int((d<0).sum()),
                errors=int(frame.error.notna().sum()/2),
                passed=bool(ci[0]>0 and cohorts["public_np_proxy"]>0 and cohorts["tims_synthetic"]>=0),
                scope=selected["scope"])
    save(OUT / "confirmation_gate.json",result);print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","features","neural","confirm"])
    p.add_argument("--arm",choices=["fiora_tail_only","fiora_head_only"],default="fiora_head_only")
    a=p.parse_args()
    if a.stage=="prepare":prepare(a.arm)
    else:globals()[a.stage]()
