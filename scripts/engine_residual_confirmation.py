#!/usr/bin/env python
"""One-shot confirmation of the selected engine-only 192-tree residual ranker.

No fitting, query DreaMS encoder/head, kernel push, or scoring submission here.
Freeze source/model/population, verify against opened development, then register
the original unopened600 before materializing their spectra. Failures remain.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import dreams_candidate_ranker as parent

OUT = ROOT / 'assets/b2_run/engine_residual_confirmation_v1'
OLD = parent.OUT
USAGE = parent.USAGE
SEED = 20261109
SCOPE = ('Independent confirmation of a dev-selected engine residual model on reserved600. '
         'FPNet-held, all held/NP alias references excluded. Public-ranker/SSL provenance overlap '
         'remains unknown. Engine-only candidate proxy, not CV or hidden-MRR estimate of the .473 stack.')


def save(name: str | Path, value: dict) -> None:
    path = name if isinstance(name, Path) else OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); tmp.replace(path)


def read(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def verify() -> dict:
    d = read('design.json')
    assert parent.sha(Path(__file__)) == d['source_sha256']
    for path, digest in d['files'].items(): assert parent.sha(ROOT / path) == digest, path
    return d


def guard(group: pd.DataFrame) -> tuple[bool, list[dict]]:
    """Preserve the prior trial's supported-positive-view policy, without encoding."""
    errors = []; supported = False
    for r in group.itertuples(index=False):
        try:
            peaks = parent.fp.pilot.guarded_peaks(r)
            normalized = np.array(peaks, copy=True)
            normalized[1] /= normalized[1].max()
            assert np.isfinite(normalized.astype(np.float32)).all()
            supported = True
        except (ValueError, AssertionError) as exc:
            errors.append(dict(row_id=int(r.row_id), error=str(exc)))
    return supported, errors


def common_features(engine_features, positions, list_size, public_z, popularity, is_pool, bits, prior):
    """Build exactly the frozen control's104 inference inputs; no truth features."""
    inter = bits @ prior
    tani = inter / (bits.sum(1) + prior.sum() - inter + 1e-9)
    ll = (bits @ np.log(prior) + (1-bits) @ np.log1p(-prior)) / 2048
    return np.column_stack([engine_features, positions, np.full(len(positions), list_size),
        -np.log1p(positions), public_z, popularity, is_pool.astype(float), bits.sum(1), tani, ll]).astype(np.float32)


def freeze() -> None:
    import torch
    import lightgbm as lgb
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'design.json').exists(): raise RuntimeError('Confirmation already frozen; resume saved stages')
    parent.verify()
    assert not (OLD / 'confirmation_frozen.json').exists()
    assert not (parent.fp.OUT / 'confirm_queries.parquet').exists()
    training = parent.read('training.json'); selected = training['arms']['control']
    assert selected['best_iteration'] == 192 and parent.sha(OLD / 'control.txt') == selected['sha256']
    dev = parent.read('development_gate.json')['control_vs_incumbent']
    assert parent.positive(dev), 'Control has no positive cohort-safe development gate'
    ids = pd.read_parquet(OLD / 'confirm_identities.parquet')
    assert len(ids) == 600 and ids.key.is_unique and ids.scaffold_group.notna().all()
    assert ids.cohort.value_counts().to_dict() == {c:300 for c in parent.COHORTS}
    usage = json.loads(USAGE.read_text())
    opened = pd.concat([pd.read_parquet(ROOT / x['identities'])[['key', 'scaffold_group']] for x in usage['populations']])
    assert not set(ids.key) & set(opened.key) and not set(ids.scaffold_group) & set(opened.scaffold_group)
    source_ids = pd.read_parquet(OLD / 'identities.parquet')
    train_dev = source_ids[~source_ids.split.eq('confirm')]
    assert not set(ids.scaffold_group) & set(train_dev.scaffold_group)
    head = pd.read_parquet(parent.fp.OUT / 'identities.parquet')
    assert not set(ids.scaffold_group) & set(head.loc[~head.split.eq('confirm'), 'scaffold_group'])
    ids.to_parquet(OUT / 'identities.parquet', index=False)
    views = pd.read_parquet(OLD / 'view_manifest.parquet').query('split == "confirm"')
    assert set(views.key) == set(ids.key)
    views.to_parquet(OUT / 'view_manifest.parquet', index=False)
    shutil.copy2(OLD / 'control.txt', OUT / 'control192.txt')
    ck = torch.load(parent.fp.OUT / 'best.pt', weights_only=True)
    np.save(OUT / 'prior.npy', ck['prior'].numpy().clip(1e-6, 1-1e-6))
    schema = parent.read('feature_schema.json')['common']
    model = lgb.Booster(model_file=str(OUT / 'control192.txt'))
    assert model.num_trees() == 192 and model.feature_name() == schema
    save('feature_schema.json', dict(common=schema, query_dreams_features=False))
    files = [OUT / n for n in ['identities.parquet', 'view_manifest.parquet', 'control192.txt', 'prior.npy', 'feature_schema.json']]
    files += [Path(parent.__file__), Path(parent.fp.__file__), Path(parent.fp.pilot.__file__),
        OLD / 'training.json', OLD / 'design.json', ROOT / 'scripts/b2_engine_rank.py',
        ROOT / 'assets/ckpts/fpnet_fold0_last.pt', ROOT / 'assets/code_v3models/ranker_0.pkl']
    files += [ROOT / f'assets/code_v3models/code/casmi/{n}' for n in ['engine.py','ranker.py','fpnet.py','library.py','pool.py','chem.py']]
    save('design.json', dict(source_sha256=parent.sha(Path(__file__)), files={str(p.relative_to(ROOT)):parent.sha(p) for p in files},
        model_selected_on='OPENED development400,192 trees; no retraining or retuning',
        model_sha256=selected['sha256'], identities=600, cohorts={c:300 for c in parent.COHORTS},
        scaffold_clusters=int(ids.scaffold_group.nunique()), comparator='same v3 engine + z(ranker)+.15 popularity top25, all held/NP SIDs excluded',
        policy='add frozen residual to -log(1+zero_based_position); incumbent-formula slots only; unsupported/errors retain entire baseline',
        bootstrap=dict(seed=SEED, samples=10000, primary='paired identity macro MRR', sensitivity='paired scaffold-cluster bootstrap, weighted by identity counts'),
        gate='delta>0; identity95 lower>0 AND scaffold95 lower>0; NP delta>0; synthetic delta>=0; all600 retained',
        confirmation_status='FROZEN metadata only; unopened until parity passes and registry updated',
        scope=SCOPE, authorized_followup='Only after pass: actual .473-stack transfer audit/parity, COMPLETE T4 commit, one scoring submission if supported'))
    print('FROZEN control192;', len(ids), 'identities;', ids.scaffold_group.nunique(), 'scaffolds', flush=True)


def parity() -> None:
    import lightgbm as lgb
    verify()
    q = pd.read_parquet(OLD / 'dev_queries.parquet')
    supports = {k:guard(g)[0] for k,g in q.groupby('key')}
    prior = np.load(OUT / 'prior.npy'); schema = parent.read('feature_schema.json')['common']
    pos = {n:i for i,n in enumerate(schema)}; groups = parent.load_groups('dev')
    maximum = 0.; rows = 0
    for g in groups:
        r = g['record']; assert supports[r['key']] == r['supported'], 'Input-guard parity'
        slots = np.array(r['positions'], int)
        if not len(slots): continue
        bits = parent.fp.fingerprints([r['smiles'][i] for i in slots], [r['keys'][i] for i in slots])
        x = g['x']; new = common_features(x[:,:94], slots, len(r['keys']), x[:,pos['public_score_z']],
            x[:,[pos['log_sid'],pos['log_pmid']]], x[:,pos['is_pool']].astype(bool), bits, prior)
        np.testing.assert_allclose(new, x, rtol=1e-6, atol=1e-7, equal_nan=True)
        maximum = max(maximum, float(np.nanmax(abs(new-x))))
        g['x'] = new; rows += len(slots)
    model = lgb.Booster(model_file=str(OUT / 'control192.txt'))
    prediction = parent.predictions(groups, model, False)
    reference = pd.read_csv(OLD / 'development_per_identity.csv').set_index('key')
    np.testing.assert_allclose(prediction, reference.loc[[g['record']['key'] for g in groups], 'control'], rtol=0, atol=1e-15)
    assert all(parent.group_rr(g,np.zeros(len(g['y']))) == g['record']['baseline'] for g in groups)
    save('parity.json', dict(passed=True, identities=400, rows=rows, control_feature_max_abs=maximum,
        guard_support_exact=True, per_identity_mrr_exact=True, no_op_exact=True, model_trees=model.num_trees(),
        dev_mrr=float(np.mean(prediction)), query_encoder_or_fingerprint_head_run=False))
    print('CONTROL PARITY PASS',read('parity.json'),flush=True)


def materialize() -> None:
    before = parent.fp.OUT
    try:
        parent.fp.OUT = OUT; parent.fp.materialize('confirm')
    finally: parent.fp.OUT = before


def open_confirmation() -> None:
    verify(); assert read('parity.json')['passed']
    if (OUT / 'confirmation_opened.json').exists(): raise RuntimeError('Already opened; resume saved stages')
    ids = pd.read_parquet(OUT / 'identities.parquet')
    usage = json.loads(USAGE.read_text())
    opened = pd.concat([pd.read_parquet(ROOT / x['identities'])[['key','scaffold_group']] for x in usage['populations']])
    assert not set(ids.key)&set(opened.key) and not set(ids.scaffold_group)&set(opened.scaffold_group)
    usage['populations'].append(dict(identities=str((OUT / 'identities.parquet').relative_to(ROOT)),
        status='OPENED once for frozen192-tree engine-only residual confirmation,9Nov2026'))
    for r in usage.get('reservations',[]):
        if r['identities'] in [str((OLD / 'confirm_identities.parquet').relative_to(ROOT)),str((parent.fp.OUT / 'confirm_identities.parquet').relative_to(ROOT))]:
            r['status']='OPENED for engine-only residual confirmation; no longer fresh; DreaMS arm remains closed'
    save(USAGE,usage)
    save('confirmation_opened.json',dict(opened=True,model_sha256=read('design.json')['model_sha256'],
        design_sha256=parent.sha(OUT / 'design.json'),registry_updated_before_materialization=True))
    materialize()


def features() -> None:
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    verify(); assert (OUT / 'confirmation_opened.json').exists()
    parent.fp.pilot.disable_network(); torch.set_num_threads(4); RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0,str(ROOT / 'assets/code_v3models/code'))
    from b2_engine_rank import assemble_work, load_stack, KIT, POOL, MODELS, spectra_and_target, _order_scores, dedup_poolpop
    from casmi.engine import FEATURES
    assert list(FEATURES)+parent.EXTRA == read('feature_schema.json')['common']
    q = pd.read_parquet(OUT / 'confirm_queries.parquet')
    ids = pd.read_parquet(OUT / 'identities.parquet'); assert set(q.key)==set(ids.key)
    engine, ranker = load_stack(assemble_work(OUT / 'engine_work',KIT,POOL),
        [str(ROOT / 'assets/ckpts/fpnet_fold0_last.pt')],str(MODELS / 'ranker_0.pkl'))
    st = pd.read_parquet(POOL / 'train_structs.parquet').merge(pd.read_parquet(ROOT / 'assets/ckpts/split.parquet'),on='sid',how='left',validate='one_to_one')
    assert np.array_equal(st.sid.to_numpy(),np.arange(len(st)))
    excluded = st.fold.notna().to_numpy()[engine.L.sid]
    assert st.loc[st.key.isin(ids.key),'fold'].eq('hold').all()
    assert not set(st.key.to_numpy()[engine.L.sid[~excluded]])&set(ids.key)
    pops = np.stack([np.log1p(np.load(ROOT / f'assets/pool_pop/{n}.npy').astype(float)) for n in ['pool_lsid','pool_lpmid']],axis=1)
    prior = np.load(OUT / 'prior.npy'); dest = OUT / 'groups';dest.mkdir(exist_ok=True)
    started = time.time()
    for n,(key,g) in enumerate(q.groupby('key',sort=True),1):
        path=dest/f'{key}.npz';recpath=path.with_suffix('.json')
        if path.exists() and recpath.exists():continue
        spectra,mass=spectra_and_target(g);c,x,_=engine.run(spectra,mass,exclude=excluded)
        score=_order_scores(x,FEATURES,ranker) if len(c.pid) else np.zeros(0)
        ix=np.array(dedup_poolpop(c.key,c.pid,score,pops.sum(1),cap=60)[:25],int) if len(c.pid) else np.zeros(0,int)
        keys=[str(c.key[j]) for j in ix];smiles=[str(c.smiles[j]) for j in ix]
        assert len(keys)==len(set(keys))
        supported,rejections=guard(g);errors=[];slots=[];common=np.zeros((0,104),np.float32)
        if len(ix):
            try:
                bits=parent.fp.fingerprints(smiles,keys)
                forms=[rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles]
                slots=[j for j,v in enumerate(forms) if v==forms[0]]
                isp=np.asarray(c.pid)[ix]>=0;popularity=np.zeros((len(ix),2))
                popularity[isp]=pops[np.asarray(c.pid)[ix][isp]]
                full=common_features(x[ix],np.arange(len(ix)),len(ix),parent.zscore(score)[ix],popularity,isp,bits,prior)
                assert full.shape==(len(ix),104) and not np.isinf(full).any()
                common=full[np.asarray(slots,int)]
            except (ValueError,AssertionError,RuntimeError) as exc:
                supported=False;errors.append(str(exc));slots=[]
        r=dict(key=key,cohort=str(g.cohort.iloc[0]),keys=keys,smiles=smiles,positions=slots,
            baseline=parent.fp.rr(keys,key),supported=bool(supported),errors=errors,rejected_views=rejections)
        idx=np.asarray(slots,int)
        if not len(slots):common=np.zeros((0,104),np.float32)
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as stream:np.savez_compressed(stream,common=common,labels=np.array([keys[j]==key for j in slots],np.int8),base=-np.log1p(idx))
        tmp.replace(path);save(recpath,r)
        if n%20==0:
            elapsed=time.time()-started
            print('CONFIRM FEATURES',n,'/600',round(elapsed),'s; ETA',round(elapsed/n*(600-n)),flush=True)
    records=[json.loads(p.read_text()) for p in dest.glob('*.json')];assert len(records)==600
    save('feature_contract.json',dict(identities=600,rows=sum(len(r['positions']) for r in records),
        unsupported=sum(not r['supported'] for r in records),errors=[r for r in records if r['errors']],
        rejected_views=sum(len(r['rejected_views']) for r in records),excluded_spectra=int(excluded.sum()),
        selected_alias_sids=int(st.key.isin(ids.key).sum()),query_encoder_or_fingerprint_head_run=False))


def evaluate() -> None:
    import lightgbm as lgb
    verify()
    if (OUT / 'confirmation_gate.json').exists():raise RuntimeError('Confirmation already evaluated; preserve result')
    groups=[]
    for path in sorted((OUT / 'groups').glob('*.npz')):
        r=json.loads(path.with_suffix('.json').read_text());d=np.load(path)
        groups.append(dict(record=r,x=d['common'],y=d['labels'],base=d['base']))
    assert len(groups)==600
    model=lgb.Booster(model_file=str(OUT / 'control192.txt'))
    assert model.num_trees()==192
    result=parent.predictions(groups,model,False)
    ids=pd.read_parquet(OUT / 'identities.parquet').set_index('key')
    frame=pd.DataFrame([dict(key=g['record']['key'],cohort=g['record']['cohort'],
        scaffold_group=int(ids.loc[g['record']['key'],'scaffold_group']),baseline=g['record']['baseline'],
        control=rr,supported=g['record']['supported'],fallback=bool(g['record']['errors'])) for g,rr in zip(groups,result)])
    assert frame.key.is_unique and frame.cohort.value_counts().to_dict()=={c:300 for c in parent.COHORTS}
    assert all(parent.group_rr(g,np.zeros(len(g['y'])))==g['record']['baseline'] for g in groups)
    frame['delta']=frame.control-frame.baseline
    frame.to_csv(OUT / 'per_identity.csv',index=False)
    summary=parent.summary(frame,'control','baseline');a=frame.delta.to_numpy();rng=np.random.default_rng(SEED)
    boot=np.concatenate([a[rng.integers(0,len(a),(1000,len(a)))].mean(1) for _ in range(10)])
    ci=np.quantile(boot,[.025,.975]).tolist()
    cluster=frame.groupby('scaffold_group').delta.agg(['sum','count'])
    sums=cluster['sum'].to_numpy();counts=cluster['count'].to_numpy();samples=[]
    for _ in range(10):
        ix=rng.integers(0,len(cluster),(1000,len(cluster)));samples.extend(sums[ix].sum(1)/counts[ix].sum(1))
    cci=np.quantile(samples,[.025,.975]).tolist()
    passed=parent.positive(summary) and ci[0]>0 and cci[0]>0
    save('confirmation_gate.json',dict(passed=bool(passed),summary=summary,ci95=ci,scaffold_ci95=cci,
        identities=600,scaffolds=len(cluster),unsupported=int((~frame.supported).sum()),errors=int(frame.fallback.sum()),
        fixed_heads=int(((frame.baseline<1)&frame.control.eq(1)).sum()),broken_heads=int((frame.baseline.eq(1)&(frame.control<1)).sum()),
        no_op_exact=True,membership_preserved=True,confirmation_opened=True,scope=SCOPE))
    print('CONFIRMATION RESULT',json.dumps(read('confirmation_gate.json'),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','parity','open','queries','features','evaluate']);a=p.parse_args()
    {'freeze':freeze,'parity':parity,'open':open_confirmation,'queries':materialize,'features':features,'evaluate':evaluate}[a.stage]()
