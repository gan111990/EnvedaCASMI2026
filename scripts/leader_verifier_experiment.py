#!/usr/bin/env python
"""Audited training experiment for a portable, abstaining leader verifier."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "assets/code_v3models/code")]
import m3b_pilot
import neural_validation_proxy as proxy
from leader_verifier import pairs, apply, BASE_FEATURES, FEATURES

OLD = ROOT / "assets/b2_run/neural_proxy"
OUT = ROOT / "assets/b2_run/leader_verifier"
FRESH = OUT / "proxy"
SEED = 20261112


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name, value):
    p = OUT / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); tmp.replace(p)


def prepare():
    from casmi.build import LIB_IX
    if (FRESH / "manifest.json").exists():
        raise RuntimeError("splits already frozen")
    FRESH.mkdir(exist_ok=True)
    mol = pd.read_parquet(proxy.V1 / "molecules.parquet")
    used = np.load(proxy.V1 / "validation_candidates.npz")
    eligible = set(mol.loc[mol.split.eq("validation"), "key"])-set(mol.iloc[[int(i) for i in used.files]].key)
    st = m3b_pilot.tables()
    scaffold = pd.read_parquet(ROOT / "assets/foldsafe_kit/structures.parquet",
                              columns=["inchikey14", "scaffold_group"]).drop_duplicates("inchikey14").set_index("inchikey14").scaffold_group
    st["scaffold_group"] = st.inchikey14.map(scaffold)
    old = pd.concat([pd.read_parquet(ROOT / "assets/b2_run/m3b_pilot/identities.parquet"),
                     pd.read_parquet(OLD / "identities.parquet")])
    pool = pd.read_parquet(m3b_pilot.POOL / "pool_meta.parquet", columns=["key"])
    c = st[(st.fold == "hold") & st.key.isin(eligible) & st.mass.between(230,460)
           & st.key.isin(pool.key) & ~st.key.isin(old.key) & ~st.scaffold_group.isin(old.scaffold_group)]
    c = c.sort_values("n_spec", ascending=False).drop_duplicates("key").copy()
    mask = sum(1 << i for i in (2,3,4,5,6,7,10))
    c = c[(c.n_tims > 0) | ((c.libmask.astype(np.int64) & mask) != 0)].copy()
    c["cohort"] = np.where(c.n_tims > 0, "tims_synthetic", "public_np_proxy")
    def split(scaffold):
        h = int(hashlib.sha256(f"{SEED}:{int(scaffold)}".encode()).hexdigest()[:8],16)%100
        return "train" if h < 40 else "dev" if h < 60 else "confirm"
    c["head_split"] = c.scaffold_group.map(split)
    chosen = []
    for head, np_count, tims_count in (("train",100,300),("dev",50,100),("confirm",100,200)):
        for cohort, count in (("public_np_proxy",np_count),("tims_synthetic",tims_count)):
            g = c[c.head_split.eq(head) & c.cohort.eq(cohort)]
            assert len(g) >= count, (head,cohort,len(g),count)
            chosen.append(g.sample(count,random_state=SEED))
    ids = pd.concat(chosen,ignore_index=True)
    assert ids.groupby("scaffold_group").head_split.nunique().max() == 1
    assert not set(ids.scaffold_group) & set(old.scaffold_group)
    assert not set(ids.key) & set(old.key)
    wanted = st[st.key.isin(ids.key)]
    columns = ["ingest_lib","inchikey14","normalized_smiles","instrument_type","adduct","ionization_mode",
               "precursor_mz","collision_energy_ev","ms2_mzs","ms2_normalized_intensities"]
    q = pd.read_parquet(ROOT / "data/extracted/train.parquet",columns=columns,
                        filters=[("inchikey14","in",wanted.inchikey14.tolist())])
    q["key"] = q.inchikey14.map(st.set_index("inchikey14").key)
    metric = pd.read_parquet(ROOT / "weights/metric_keys.parquet",columns=["normalized_smiles","metric_key"])
    assert np.array_equal(q.key,q.normalized_smiles.map(metric.set_index("normalized_smiles").metric_key))
    lookup = ids.set_index("key"); rows = []
    for key,g in q.groupby("key",sort=True):
        info = lookup.loc[key];source = "enveda-180" if info.cohort == "tims_synthetic" else g.ingest_lib.value_counts().index[0]
        g = g[g.ingest_lib.eq(source)].copy();g["ce_tag"] = g.collision_energy_ev.map(str)
        g = g.drop_duplicates(["adduct","ionization_mode","ce_tag"]).head(6)
        assert len(g)
        for r in g.drop(columns="ce_tag").to_dict("records"):
            r.update(split=info.head_split,cohort=info.cohort,source_lib=LIB_IX[source]);rows.append(r)
    pd.DataFrame(rows).to_parquet(FRESH / "queries.parquet",index=False)
    ids.to_parquet(FRESH / "identities.parquet",index=False)
    shutil.copy2(OLD / "audit.json",FRESH / "audit.json")
    for name in ("source","priors"):
        if not (FRESH/name).exists():(FRESH/name).symlink_to(OLD/name,target_is_directory=True)
    manifest = dict(seed=SEED,checkpoint_sha256=sha(m3b_pilot.CKPT),audit_sha256=sha(FRESH/"audit.json"),
        query_sha256=sha(FRESH/"queries.parquet"),old_opened_training_identities=300,
        counts={"/".join(k):int(v) for k,v in ids.groupby(["head_split","cohort"]).size().items()},
        exclusion="all old M3b and neural-proxy keys/scaffolds; both neural train sets and selection1000; FPNet held fold",
        caveat="query-excluded smaller candidate proxy, not full-stack CV")
    (FRESH/"manifest.json").write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2),flush=True)


def baseline():
    proxy.OUT = FRESH
    proxy.evidence()
    proxy.score("v1")
    proxy.score("long")
    proxy.parity()
    proxy.late()


def contract():
    p = OUT / "contract"
    sub = pd.read_csv(p/"submission.csv",dtype=str)
    v1 = pd.read_parquet(p/"neural_candidate_features.parquet")
    long = pd.read_parquet(p/"neural_candidate_features_long.parquet")
    candidates = pairs(sub,v1,long)
    result = apply(sub,candidates)
    assert result.equals(sub)
    assert result.to_csv(index=False) == (p/"submission.csv").read_text()
    assert np.isfinite(candidates[FEATURES].to_numpy()).all()
    candidates.to_parquet(p/"feature_pairs.parquet",index=False)
    save("contract.json",dict(passed=True,kernel="casmi26-evidence-gap-refresh",version=2,public_score=.473,
         rows=len(sub),active_molecules=candidates.molecule_id.nunique(),same_formula_pairs=len(candidates),
         features=FEATURES,no_op_exact_csv_match=True,
         library_confidence="library_max is molecule context, not candidate-specific",
         excluded_features="v3 engine-only fields; ice/gl not trained without matching proxy observations",
         scope="visible12-query commit validates interface/no-op, not accuracy or full hidden runtime"))
    print("FULL-STACK CONTRACT PASSED",len(sub),"rows",len(candidates),"same-formula pairs",flush=True)


def labelled(folder, splits, force_train=False):
    cases = pd.read_parquet(folder/"cases.parquet")
    cases = cases if force_train else cases[cases.split.isin(splits)]
    cases = cases.copy()
    if force_train:cases["split"]="train"
    sub = pd.read_csv(folder/"late/submission.csv",dtype=str)
    sub = sub[sub.molecule_id.isin(cases.gid)]
    v1=pd.read_parquet(folder/"neural_v1.parquet");long=pd.read_parquet(folder/"neural_long.parquet")
    v1=v1[v1.molecule_id.isin(cases.gid)];long=long[long.molecule_id.isin(cases.gid)]
    pp=pairs(sub,v1,long)
    ids=json.loads((folder/"candidate_identities.json").read_text())
    pp=pp.merge(cases[["gid","key","split","cohort","regime"]],left_on="molecule_id",right_on="gid",validate="many_to_one")
    head=pp.leader.map(ids).eq(pp.key).astype(float)
    challenger=pp.challenger.map(ids).eq(pp.key).astype(float)
    pp["reward"]=(challenger-head)*(1-1/pp.position)
    return pp,cases,sub,ids


def evaluate_pairs(model, threshold, features, pp, cases, sub, ids):
    out=apply(sub,pp,model,threshold,features)
    before=sub.set_index("molecule_id").smiles.to_dict();after=out.set_index("molecule_id").smiles.to_dict()
    rows=[]
    for r in cases.itertuples(index=False):
        def rr(mapping):
            smis=mapping[r.gid].split(";") if r.gid in mapping else []
            return next((1./j for j,s in enumerate(smis,1) if ids[s]==r.key),0.)
        b,a=rr(before),rr(after)
        rows.append(dict(gid=r.gid,key=r.key,cohort=r.cohort,regime=r.regime,baseline=b,rr=a,delta=a-b,
                         fixed_head=b!=1 and a==1,broken_head=b==1 and a!=1))
    return pd.DataFrame(rows)


def summarize(frame):
    by=frame.groupby("key")[["baseline","rr","delta"]].mean()
    cohort=frame.groupby(["cohort","key"]).delta.mean().groupby("cohort").mean().to_dict()
    known=frame[frame.regime.eq("known_other_source")].delta.mean()
    return dict(identities=len(by),cases=len(frame),baseline=float(by.baseline.mean()),mrr=float(by.rr.mean()),
         delta=float(by.delta.mean()),cohort_deltas=cohort,fixed_heads=int(frame.fixed_head.sum()),
         broken_heads=int(frame.broken_head.sum()),known_library_delta=float(known) if np.isfinite(known) else 0.)


def train():
    import lightgbm as lgb
    assert json.loads((OUT/"contract.json").read_text())["passed"]
    if (OUT/"selection.json").exists() or (OUT/"training.json").exists():
        raise RuntimeError("training/development already frozen")
    old,_,_,_=labelled(OLD,set(),force_train=True)
    fresh,cases,sub,ids=labelled(FRESH,{"train","dev"})
    training=pd.concat([old,fresh[fresh.split.eq("train")]],ignore_index=True)
    development=fresh[fresh.split.eq("dev")].copy()
    devcases=cases[cases.split.eq("dev")];devsub=sub[sub.molecule_id.isin(devcases.gid)]
    assert not set(training.key)&set(devcases.key)
    assert not set(training.key)&set(pd.read_parquet(FRESH/"identities.parquet").query('head_split == "confirm"').key)
    weights=1/training.groupby("key").key.transform("size").to_numpy()
    weights*=len(weights)/weights.sum()
    params=dict(objective="regression",metric="l2",num_leaves=7,max_depth=3,min_data_in_leaf=80,
                learning_rate=.03,lambda_l2=10.,verbosity=-1,num_threads=4,seed=SEED,deterministic=True,force_col_wise=True)
    thresholds=(0.,.0025,.005,.01,.025,.05,.1,.25)
    save("training.json",dict(params=params,num_boost_round=120,thresholds=thresholds,
         target="exact MRR gain from swapping incumbent with same-formula challenger",
         weighting="one equal total contribution per metric identity; no positive-class oversampling",
         train_identities=training.key.nunique(),train_pairs=len(training),positive_pairs=int(training.reward.gt(0).sum()),
         negative_pairs=int(training.reward.lt(0).sum()),zero_pairs=int(training.reward.eq(0).sum()),
         dev_identities=devcases.key.nunique(),features=FEATURES,confirmation_opened=False))
    training.to_parquet(OUT/"training_pairs.parquet",index=False)
    development.to_parquet(OUT/"development_pairs.parquet",index=False)
    reports=[]
    for name,features in (("rank_context",BASE_FEATURES),("neural_verifier",FEATURES)):
        data=lgb.Dataset(training[features].to_numpy(float),label=training.reward.to_numpy(),weight=weights,feature_name=features)
        model=lgb.train(params,data,num_boost_round=120)
        model.save_model(str(OUT/f"{name}.txt"))
        for threshold in thresholds:
            f=evaluate_pairs(model,threshold,features,development,devcases,devsub,ids)
            summary=summarize(f);summary.update(model=name,threshold=threshold)
            reports.append(summary)
        print("TRAINED",name,"pairs",len(training),flush=True)
    eligible=[r for r in reports if r["delta"]>0 and min(r["cohort_deltas"].values())>=-1e-12 and r["known_library_delta"]>=-1e-12]
    chosen=max(eligible,key=lambda r:(r["delta"],r["model"]=="rank_context",r["threshold"])) if eligible else None
    save("selection.json",dict(eligible_for_confirmation=bool(chosen),chosen=chosen,development_arms=reports,
         confirmation_opened=False,caveat="dev-selected query-excluded proxy, not full-stack CV"))
    print("DEVELOPMENT SELECTION",json.dumps(chosen),flush=True)


def confirm():
    import lightgbm as lgb
    if (OUT/"confirmation_opened.json").exists():raise RuntimeError("confirmation already opened")
    selection=json.loads((OUT/"selection.json").read_text());assert selection["eligible_for_confirmation"]
    chosen=selection["chosen"];model=lgb.Booster(model_file=str(OUT/f'{chosen["model"]}.txt'))
    features=BASE_FEATURES if chosen["model"]=="rank_context" else FEATURES
    save("confirmation_opened.json",dict(selection_sha256=sha(OUT/"selection.json"),chosen=chosen))
    pp,cases,sub,ids=labelled(FRESH,{"confirm"})
    frame=evaluate_pairs(model,chosen["threshold"],features,pp,cases,sub,ids)
    frame.to_csv(OUT/"confirmation_per_query.csv",index=False)
    report=summarize(frame);delta=frame.groupby("key").delta.mean().to_numpy();rng=np.random.default_rng(SEED)
    boot=np.array([rng.choice(delta,len(delta),replace=True).mean() for _ in range(5000)])
    ci=np.quantile(boot,[.025,.975]).tolist()
    passed=ci[0]>0 and min(report["cohort_deltas"].values())>=-1e-12 and report["known_library_delta"]>=-1e-12
    save("gate.json",dict(report,passed=bool(passed),ci95=ci,chosen=chosen,
         caveat="query-excluded candidate proxy; full-stack A/B needed for transfer"))
    print("CONFIRMATION",json.dumps(dict(report,passed=bool(passed),ci95=ci)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("stage",choices=["prepare","features","baseline","contract","train","confirm"]);a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.stage == "prepare":prepare()
    elif a.stage == "features":m3b_pilot.OUT=FRESH;m3b_pilot.features()
    elif a.stage == "baseline":baseline()
    elif a.stage == "contract":contract()
    elif a.stage == "train":train()
    else:confirm()


if __name__ == "__main__":main()
