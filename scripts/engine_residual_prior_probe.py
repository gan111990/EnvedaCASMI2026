#!/usr/bin/env python
"""Fixed-model production-prior diagnostic on the now-opened confirmation panel.

The parent proxy double-transformed already-logarithmic pool prior arrays.
Preserve its receipts, apply the actual single-log baseline convention, and
measure the SAME selected192-tree model, with no fitting or parameter search.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import engine_residual_confirmation as control

OUT=control.OUT/'production_prior_probe'


def save(name,value):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def run() -> None:
    import lightgbm as lgb
    import torch
    from rdkit import Chem,RDLogger
    from rdkit.Chem import rdMolDescriptors
    control.verify();control.parent.fp.pilot.disable_network();torch.set_num_threads(4);RDLogger.DisableLog('rdApp.*')
    OUT.mkdir(exist_ok=True)
    digest=control.parent.sha(Path(__file__))
    if not (OUT/'design.json').exists():
        save('design.json',dict(source_sha256=digest,model_sha256=control.read('design.json')['model_sha256'],
            policy='Keep control192 fixed. Baseline uses supplied ln(1+count) arrays directly, as scored .473 Engine1. Preserve trained feature transforms, including log1p on supplied arrays.',
            population='Same600 now OPENED; post-confirmation transfer diagnostic, not new fresh confirmation',
            gate='Native-prior correction must improve native-prior baseline; identity95 lower>0, NP>0, synthetic>=0. No refit/sweep.',
            source_evidence='scripts/b2_poolpop_ab.py lines1-8,46-48; pinned .473 embedded Engine1 cell39 POOL_POP=np.load(lsid)+np.load(lpmid)',
            arrays={n:dict(sha256=control.parent.sha(ROOT/f'assets/pool_pop/{n}.npy')) for n in ['pool_lsid','pool_lpmid']}))
    assert json.loads((OUT/'design.json').read_text())['source_sha256']==digest
    sys.path.insert(0,str(ROOT/'assets/code_v3models/code'))
    from b2_engine_rank import assemble_work,load_stack,KIT,POOL,MODELS,spectra_and_target,_order_scores,dedup_poolpop
    from casmi.engine import FEATURES
    q=pd.read_parquet(control.OUT/'confirm_queries.parquet')
    model=lgb.Booster(model_file=str(control.OUT/'control192.txt'));assert model.num_trees()==192
    engine,ranker=load_stack(assemble_work(control.OUT/'engine_work',KIT,POOL),[str(ROOT/'assets/ckpts/fpnet_fold0_last.pt')],str(MODELS/'ranker_0.pkl'))
    st=pd.read_parquet(POOL/'train_structs.parquet').merge(pd.read_parquet(ROOT/'assets/ckpts/split.parquet'),on='sid',how='left',validate='one_to_one')
    assert np.array_equal(st.sid.to_numpy(),np.arange(len(st)))
    excluded=st.fold.notna().to_numpy()[engine.L.sid]
    assert not set(st.key.to_numpy()[engine.L.sid[~excluded]])&set(q.key)
    supplied=np.stack([np.load(ROOT/f'assets/pool_pop/{n}.npy').astype(float) for n in ['pool_lsid','pool_lpmid']],axis=1)
    feature_priors=np.log1p(supplied)  # Intentionally retain model's trained input scale.
    marginal=np.load(control.OUT/'prior.npy');dest=OUT/'groups';dest.mkdir(exist_ok=True)
    start=time.time()
    for n,(key,g) in enumerate(q.groupby('key',sort=True),1):
        path=dest/f'{key}.json'
        if path.exists():continue
        spectra,mass=spectra_and_target(g);c,x,_=engine.run(spectra,mass,exclude=excluded)
        scores=_order_scores(x,FEATURES,ranker) if len(c.pid) else np.zeros(0)
        ix=np.array(dedup_poolpop(c.key,c.pid,scores,supplied.sum(1),cap=60)[:25],int) if len(c.pid) else np.zeros(0,int)
        keys=[str(c.key[j]) for j in ix];smiles=[str(c.smiles[j]) for j in ix]
        supported,rejected=control.guard(g);errors=[];positions=[];out=keys.copy()
        if len(ix) and supported:
            try:
                bits=control.parent.fp.fingerprints(smiles,keys)
                forms=[rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles]
                positions=[j for j,v in enumerate(forms) if v==forms[0]]
                isp=np.asarray(c.pid)[ix]>=0;pop=np.zeros((len(ix),2))
                pop[isp]=feature_priors[np.asarray(c.pid)[ix][isp]]
                common=control.common_features(x[ix],np.arange(len(ix)),len(ix),control.parent.zscore(scores)[ix],pop,isp,bits,marginal)
                slots=np.array(positions,int)
                if len(slots)>=2:
                    residual=model.predict(common[slots],num_threads=6)
                    order=np.argsort(-(-np.log1p(slots)+residual),kind='stable')
                    for slot,j in zip(slots,order):out[slot]=keys[slots[j]]
            except (ValueError,AssertionError,RuntimeError) as exc:
                out=keys.copy();errors.append(str(exc))
        assert len(keys)==len(set(keys)) and set(out)==set(keys)
        save(Path('groups')/path.name,dict(key=key,cohort=str(g.cohort.iloc[0]),baseline=control.parent.fp.rr(keys,key),
            control=control.parent.fp.rr(out,key),unsupported=not supported,errors=errors,
            baseline_keys=keys,control_keys=out,changed=keys!=out))
        if n%20==0:
            elapsed=time.time()-start;print('NATIVE PRIOR',n,'/600',round(elapsed),'s ETA',round(elapsed/n*(600-n)),flush=True)
    rows=[json.loads(p.read_text()) for p in sorted(dest.glob('*.json'))];assert len(rows)==600
    frame=pd.DataFrame([{k:r[k] for k in ['key','cohort','baseline','control','unsupported','changed']} for r in rows])
    frame.to_csv(OUT/'per_identity.csv',index=False)
    s=control.parent.summary(frame,'control','baseline');a=(frame.control-frame.baseline).to_numpy();rng=np.random.default_rng(20261110)
    boot=np.concatenate([a[rng.integers(0,len(a),(1000,len(a)))].mean(1) for _ in range(10)])
    ci=np.quantile(boot,[.025,.975]).tolist()
    passed=control.parent.positive(s) and ci[0]>0
    save('transfer_gate.json',dict(passed=bool(passed),summary=s,ci95=ci,identities=600,
        errors=sum(bool(r['errors']) for r in rows),unsupported=int(frame.unsupported.sum()),
        fixed_heads=int(((frame.baseline<1)&frame.control.eq(1)).sum()),broken_heads=int((frame.baseline.eq(1)&(frame.control<1)).sum()),
        scope='Opened600 production-prior diagnostic, same engine/bank/cache as component proxy; NOT full .473-stack CV or fresh confirmation',
        model_unchanged=True,original_confirmation_receipts_preserved=True))
    print('NATIVE PRIOR RESULT',json.dumps(json.loads((OUT/'transfer_gate.json').read_text()),indent=2),flush=True)


if __name__=='__main__':run()
