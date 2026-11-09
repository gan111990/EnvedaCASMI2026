#!/usr/bin/env python
"""Paired engine-only / engine+DreaMS residual rankers on identical candidates.

The encoder and fingerprint head are frozen. Ranker training queries are
outside both fingerprint-head training and selection scaffolds. Confirmation
is reused from an unopened reservation only after a positive development gate.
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
sys.path.insert(0, str(ROOT / 'scripts'))
import dreams_rank as fp

OLD = fp.OUT
OUT = ROOT / 'assets/b2_run/dreams_candidate_ranker_v1'
SEED = 20261118
COHORTS = fp.COHORTS
USAGE = fp.USAGE
SCOPE = ('Paired component ranking trial on FPNet-held queries, all held/NP SID aliases excluded. '
         'Frozen DreaMS encoder/head; head-supervised train/selection scaffolds excluded from ranker training/confirmation. '
         'Development400 reused as fitting data. SSL/public-ranker overlap unknown; not independent full .473-stack CV.')
EXTRA = ['base_position', 'list_size', 'base_log_rank', 'public_score_z',
         'log_sid', 'log_pmid', 'is_pool', 'morgan_bits', 'prior_tanimoto', 'prior_ll']
DREAM = ['dream_tanimoto', 'dream_cosine', 'dream_ll', 'dream_intersection_fraction',
         'dream_tanimoto_z', 'dream_rank', 'dream_delta_leader', 'dream_entropy', 'dream_expected_bits']


def sha(path: Path) -> str:
    return fp.sha(path)


def save(name: str | Path, value: dict) -> None:
    path = name if isinstance(name, Path) else OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); tmp.replace(path)


def read(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def verify() -> dict:
    d = read('design.json')
    assert sha(Path(__file__)) == d['source_sha256']
    for name, digest in d['files'].items(): assert sha(OUT / name) == digest, name
    assert sha(OLD / 'best.pt') == d['head_sha256']
    assert sha(fp.pilot.OUT / 'ssl_encoder_torchscript.pt') == d['encoder_sha256']
    assert sha(Path(fp.__file__)) == d['fingerprint_helpers_sha256']
    assert sha(Path(fp.pilot.__file__)) == d['preprocessing_helpers_sha256']
    return d


def materialize(split: str) -> None:
    # Reuse the audited streaming/metric-key source-row materializer, with an
    # explicit destination override; no original experiment files are changed.
    prior = fp.OUT
    try:
        fp.OUT = OUT; fp.materialize(split)
    finally: fp.OUT = prior


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'design.json').exists(): raise RuntimeError('Design already frozen')
    fp.verify()
    assert not (OLD / 'confirmation_frozen.json').exists()
    assert not (OLD / 'confirm_queries.parquet').exists()
    usage = json.loads(USAGE.read_text())
    opened = pd.concat([pd.read_parquet(ROOT / x['identities'])[['key', 'scaffold_group']] for x in usage['populations']])
    old_opened = pd.concat([pd.read_parquet(ROOT / x['identities'])[['key', 'scaffold_group']]
                           for x in usage['populations'] if 'dreams_rank_v1' not in x['identities']])
    headids = pd.read_parquet(OLD / 'identities.parquet')
    dev = headids[headids.split.eq('dev')].copy()
    confirm = headids[headids.split.eq('confirm')].copy()
    assert not set(confirm.key) & set(opened.key)
    assert not set(confirm.scaffold_group) & set(opened.scaffold_group)
    st = pd.read_parquet(ROOT / 'assets/pool_v1/train_structs.parquet').merge(
        pd.read_parquet(ROOT / 'assets/ckpts/split.parquet'), on='sid', how='left', validate='one_to_one')
    sc = pd.read_parquet(ROOT / 'assets/foldsafe_kit/structures.parquet', columns=['inchikey14', 'scaffold_group']).drop_duplicates('inchikey14')
    st = st.merge(sc, on='inchikey14', validate='many_to_one')
    assert st.groupby('key').scaffold_group.nunique().max() == 1
    conflicts = json.loads((ROOT / 'assets/b2_run/fiora_train_v1/identity_conflicts.json').read_text())['affected_keys']
    bad_scaffolds = st.loc[st.key.isin(conflicts), 'scaffold_group']
    c = st[st.fold.eq('hold') & st.mass.between(230, 460) & st.key.isin(old_opened.key)
           & ~st.scaffold_group.isin(headids.scaffold_group) & ~st.scaffold_group.isin(bad_scaffolds)].copy()
    c = c.sort_values('n_spec', ascending=False).drop_duplicates('key')
    c['cohort'] = np.where(c.n_tims.gt(0), 'tims_synthetic', 'public_np_proxy')
    cols = ['normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'collision_energy_ev', 'ingest_lib', 'instrument_type']
    meta = pd.read_parquet(ROOT / 'data/extracted/train.parquet', columns=cols)
    meta['row_id'] = np.arange(len(meta))
    metric = pd.read_parquet(ROOT / 'weights/metric_keys.parquet', columns=['normalized_smiles', 'metric_key']).set_index('normalized_smiles').metric_key
    meta['key'] = meta.normalized_smiles.map(metric)
    meta = meta[meta.key.isin(c.key) & meta.adduct.eq('[M+H]+') & meta.ionization_mode.eq('positive')
                & meta.precursor_mz.between(0, 1000, inclusive='right')].copy()
    meta['cohort'] = meta.key.map(c.set_index('key').cohort)
    sources = ['riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'masaryk']
    meta = meta[(meta.cohort.eq(COHORTS[1]) & meta.ingest_lib.eq('enveda-180') & meta.instrument_type.eq('timsTOF')) |
                (meta.cohort.eq(COHORTS[0]) & meta.ingest_lib.isin(sources))].copy()
    c = c[c.key.isin(meta.key)].copy()
    c['order'] = c.key.map(lambda k: hashlib.sha256(f'{SEED}:{k}'.encode()).hexdigest())
    selected = []
    for cohort in COHORTS:
        g = c[c.cohort.eq(cohort)].sort_values('order').head(750).copy()
        assert len(g) == 750, (cohort, len(g)); selected.append(g)
    train = pd.concat(selected).drop(columns='order'); train['split'] = 'train'
    ids = pd.concat([train, dev, confirm], ignore_index=True)
    assert ids.key.is_unique and ids.groupby('scaffold_group').split.nunique().max() == 1
    assert not set(train.scaffold_group) & set(headids.scaffold_group)
    ids.to_parquet(OUT / 'identities.parquet', index=False)
    meta = meta[meta.key.isin(train.key)].copy()
    def ce(value):
        v = np.asarray(value if value is not None else [], float).reshape(-1)
        return float(np.mean(v[np.isfinite(v)])) if np.isfinite(v).any() else -1.
    meta['ce'] = meta.collision_energy_ev.map(ce)
    meta = meta.sort_values(['key', 'ce', 'ingest_lib', 'row_id'])
    views = pd.concat([meta.groupby('key').head(1), meta.groupby('key').tail(1)]).drop_duplicates('row_id')
    views['split'] = 'train'
    oldviews = pd.read_parquet(OLD / 'view_manifest.parquet')
    views = pd.concat([views, oldviews[oldviews.split.isin(['dev', 'confirm'])]], ignore_index=True)
    assert set(views.key) == set(ids.key)
    views.to_parquet(OUT / 'view_manifest.parquet', index=False)
    for split in ['train', 'dev', 'confirm']:
        ids[ids.split.eq(split)].to_parquet(OUT / f'{split}_identities.parquet', index=False)
    for name in ['dev_queries.parquet', 'dev_embeddings.npz']:
        shutil.copy2(OLD / name, OUT / name)
    save('design.json', dict(seed=SEED, source_sha256=sha(Path(__file__)),
        head_sha256=sha(OLD / 'best.pt'), encoder_sha256=sha(fp.pilot.OUT / 'ssl_encoder_torchscript.pt'),
        fingerprint_helpers_sha256=sha(Path(fp.__file__)), preprocessing_helpers_sha256=sha(Path(fp.pilot.__file__)),
        counts={'/'.join(k):int(v) for k,v in ids.groupby(['split', 'cohort']).size().items()},
        files={n:sha(OUT / n) for n in ['identities.parquet', 'view_manifest.parquet', 'dev_queries.parquet', 'dev_embeddings.npz']},
        selection='Fixed two LightGBM residual LambdaRank arms. Per-arm best whole-panel dev MRR, <=400 trees, patience40. Baseline is an explicit no-op fallback.',
        params=dict(objective='lambdarank', metric='None', label_gain=[0, 1], lambdarank_truncation_level=25,
            learning_rate=.03, num_leaves=7, min_data_in_leaf=80, lambda_l2=10., feature_fraction=1.,
            bagging_fraction=1., num_threads=6, verbosity=-1, seed=SEED, deterministic=True, force_col_wise=True),
        common_features='All94 engine features + public score/popularity/position and static candidate bit-prior context',
        treatment_features=DREAM, policy='Residual to -log(1+zero_based_position); reorder incumbent-formula slots only. Stable ties. Unsupported/failed queries retain baseline in both arms.',
        training='1500 previously OPENED identities, balanced cohorts, outside ALL fingerprint-head train/selection/confirm scaffolds; complete same-formula negative groups, no mined ratio. Positive-query-source audit leaves789 NP identities; choose750 per cohort before outcomes.',
        development='Reused OPENED400, also fingerprint-head checkpoint selection population; fitting only',
        development_gate='Treatment improves incumbent AND matched control, NP positive and synthetic nonnegative versus each; no further hyperparameter sweep',
        confirmation_gate='Same frozen model/source, paired identity bootstrap lower95>0 versus both incumbent/control, NP positive and synthetic nonnegative versus each',
        confirmation='Reuses the600 RESERVED/unopened identities; not consumed by earlier failed trial',
        registry_before_sha256=sha(USAGE), scope=SCOPE))
    for split in ['train', 'dev']:
        usage['populations'].append(dict(identities=str((OUT / f'{split}_identities.parquet').relative_to(ROOT)), status='REUSED OPENED for DreaMS candidate-ranker '+split))
    usage['reservations'].append(dict(identities=str((OUT / 'confirm_identities.parquet').relative_to(ROOT)), status='RESERVED same unopened600 for gated DreaMS candidate-ranker; shared with dreams_rank_v1'))
    save(USAGE, usage); materialize('train')
    print('DESIGN FROZEN',read('design.json')['counts'],flush=True)


def embed(split: str) -> None:
    import torch
    from dreams.utils.data import SpectrumPreprocessor
    from dreams.utils.dformats import DataFormatA
    verify(); fp.pilot.disable_network(); torch.set_num_threads(4)
    path = OUT / f'{split}_embeddings.npz'
    if path.exists(): return
    if split == 'confirm': assert (OUT / 'confirmation_frozen.json').exists()
    model = torch.jit.load(str(fp.pilot.OUT / 'ssl_encoder_torchscript.pt'), map_location='cuda').eval()
    prep = SpectrumPreprocessor(DataFormatA(), n_highest_peaks=100)
    q = pd.read_parquet(OUT / f'{split}_queries.parquet')
    vectors = []; keys = []; errors = []; batch = []; batchkeys = []
    def flush():
        if not batch: return
        with torch.inference_mode(): v = model(torch.tensor(np.stack(batch),device='cuda'))[:,0,:].cpu().numpy()
        assert np.isfinite(v).all()
        vectors.extend(v); keys.extend(batchkeys); batch.clear(); batchkeys.clear()
    for n,r in enumerate(q.itertuples(index=False),1):
        try:
            x = prep(fp.pilot.guarded_peaks(r),float(r.precursor_mz),high_form=False)
            assert np.isfinite(x).all(); batch.append(x);batchkeys.append(r.key)
        except (ValueError,AssertionError) as exc: errors.append(dict(key=r.key,row_id=int(r.row_id),error=str(exc)))
        if len(batch)==32: flush()
        if n%1000==0: print('EMBED',split,n,'/',len(q),flush=True)
    flush()
    f = pd.DataFrame(np.stack(vectors),index=keys).groupby(level=0).mean()
    ids = pd.read_parquet(OUT / 'identities.parquet'); ids=ids[ids.split.eq(split)].sort_values('key')
    supported=ids.key.isin(f.index).to_numpy()
    np.savez_compressed(path,keys=ids.key.to_numpy(dtype=str),x=f.reindex(ids.key).fillna(0).to_numpy(np.float32),supported=supported)
    save(f'{split}_input_audit.json',dict(identities=len(ids),unsupported_keys=ids.loc[~supported,'key'].tolist(),rejected_views=errors,retained_views=len(keys)))


def zscore(values):
    v=np.asarray(values,float); return (v-v.mean())/(v.std()+1e-9)


def features(split: str) -> None:
    import torch
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    verify(); fp.pilot.disable_network();torch.set_num_threads(4);RDLogger.DisableLog('rdApp.*')
    sys.path.insert(0,str(ROOT / 'assets/code_v3models/code'))
    from b2_engine_rank import assemble_work,load_stack,KIT,POOL,MODELS,spectra_and_target,_order_scores,dedup_poolpop
    from casmi.engine import FEATURES
    q=pd.read_parquet(OUT / f'{split}_queries.parquet')
    f=np.load(OUT / f'{split}_embeddings.npz'); lookup={k:i for i,k in enumerate(f['keys'])}
    ck=torch.load(OLD / 'best.pt',weights_only=True);head=fp.make_head().eval();head.load_state_dict(ck['head'])
    with torch.inference_mode():pred=torch.sigmoid(head((torch.tensor(f['x'])-ck['mean'])/ck['scale'])).numpy()
    prior=ck['prior'].numpy().clip(1e-6,1-1e-6)
    engine,ranker=load_stack(assemble_work(OUT / 'engine_work',KIT,POOL),[str(ROOT / 'assets/ckpts/fpnet_fold0_last.pt')],str(MODELS / 'ranker_0.pkl'))
    st=pd.read_parquet(POOL / 'train_structs.parquet').merge(pd.read_parquet(ROOT / 'assets/ckpts/split.parquet'),on='sid',how='left',validate='one_to_one')
    assert np.array_equal(st.sid.to_numpy(),np.arange(len(st)))
    hidden=st.fold.notna().to_numpy()[engine.L.sid]
    allids=pd.read_parquet(OUT / 'identities.parquet')
    assert not set(st.key.to_numpy()[engine.L.sid[~hidden]]) & set(allids.key)
    pops=np.stack([np.log1p(np.load(ROOT / f'assets/pool_pop/{n}.npy').astype(float)) for n in ['pool_lsid','pool_lpmid']],axis=1)
    dest=OUT / f'{split}_groups';dest.mkdir(exist_ok=True)
    started=time.time()
    for n,(key,g) in enumerate(q.groupby('key',sort=True),1):
        path=dest / f'{key}.npz';recpath=path.with_suffix('.json')
        if path.exists() and recpath.exists():continue
        spectra,mass=spectra_and_target(g);c,x,_=engine.run(spectra,mass,exclude=hidden)
        score=_order_scores(x,FEATURES,ranker) if len(c.pid) else np.zeros(0)
        ix=np.asarray(dedup_poolpop(c.key,c.pid,score,pops.sum(1),cap=60)[:25],dtype=int) if len(c.pid) else np.zeros(0,int)
        keys=[str(c.key[j]) for j in ix];smiles=[str(c.smiles[j]) for j in ix]
        assert len(keys)==len(set(keys))
        alignment='exact';missing=[]
        if split=='dev':
            saved=json.loads((OLD / 'dev_candidates' / f'{key}.json').read_text())
            if keys!=saved['engine_keys'] or smiles!=saved['smiles']:
                # The comparator is the already frozen baseline, including its
                # tail ties/spellings. Join inference features by metric identity;
                # never choose a new baseline using the query's correctness.
                bykey={str(c.key[j]):int(j) for j in np.argsort(score,kind='stable')}
                missing=[k for k in saved['engine_keys'] if k not in bykey]
                keys=saved['engine_keys'];smiles=saved['smiles']
                ix=np.array([bykey.get(k,-1) for k in keys],dtype=int)
                alignment='fallback_unmapped' if missing else 'original_order_reused'
            assert keys==saved['engine_keys'] and smiles==saved['smiles']
        row=lookup[key];supported=bool(f['supported'][row]);errors=[]
        if missing:
            supported=False;errors.append('Saved metric candidates unavailable in recomputed full candidate set')
        common=np.zeros((len(ix),len(FEATURES)+len(EXTRA)),np.float32)
        extra=np.zeros((len(ix),len(DREAM)),np.float32);positions=[]
        if len(ix) and not missing:
            try:
                bits=fp.fingerprints(smiles,keys)
                forms=[rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles]
                positions=[i for i,v in enumerate(forms) if v==forms[0]]
                p=pred[row].clip(1e-6,1-1e-6)
                def tani(p):
                    inter=bits@p;return inter/(bits.sum(1)+p.sum()-inter+1e-9)
                def ll(p):return (bits@np.log(p)+(1-bits)@np.log1p(-p))/2048
                sims=tani(p);inter=bits@p
                ranks=np.empty(len(ix),float);ranks[np.argsort(-sims,kind='stable')]=np.arange(len(ix))
                popularity=np.zeros((len(ix),2));ispool=np.asarray(c.pid)[ix]>=0
                popularity[ispool]=pops[np.asarray(c.pid)[ix][ispool]]
                common=np.column_stack([x[ix],np.arange(len(ix)),np.full(len(ix),len(ix)),
                    -np.log1p(np.arange(len(ix))),zscore(score)[ix],popularity,ispool.astype(float),
                    bits.sum(1),tani(prior),ll(prior)]).astype(np.float32)
                entropy=float(-(p*np.log(p)+(1-p)*np.log1p(-p)).mean())
                extra=np.column_stack([sims,inter/(np.linalg.norm(bits,axis=1)*np.linalg.norm(p)+1e-9),
                    ll(p),inter/(bits.sum(1)+1e-9),zscore(sims),ranks/max(1,len(ix)-1),
                    sims-sims[0],np.full(len(ix),entropy),np.full(len(ix),p.sum())]).astype(np.float32)
                assert common.shape[1]==len(FEATURES)+len(EXTRA) and extra.shape[1]==len(DREAM)
                assert np.isfinite(extra).all()
            except (ValueError,AssertionError,RuntimeError) as exc:
                supported=False;errors.append(str(exc));positions=[]
        assert not np.isinf(common).any()
        idx=np.asarray(positions,dtype=int)
        record=dict(key=key,cohort=str(g.cohort.iloc[0]),keys=keys,smiles=smiles,positions=positions,
            baseline=fp.rr(keys,key),supported=supported,errors=errors,n_candidates=len(keys),baseline_parity=split=='dev',
            baseline_alignment=alignment,unmapped_metric_keys=missing)
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as stream:np.savez_compressed(stream,common=common[idx],dream=extra[idx],
            labels=np.array([keys[j]==key for j in positions],np.int8),base=-np.log1p(idx))
        tmp.replace(path);save(recpath,record)
        if n%20==0:
            elapsed=time.time()-started
            print('FEATURES',split,n,'/',q.key.nunique(),'seconds',round(elapsed),'ETA',round(elapsed/n*(q.key.nunique()-n)),flush=True)
    names=list(FEATURES)+EXTRA
    if (OUT / 'feature_schema.json').exists():assert read('feature_schema.json')['common']==names
    else:save('feature_schema.json',dict(common=names,dream=DREAM,truth_columns_excluded=True))
    records=[json.loads(p.read_text()) for p in sorted(dest.glob('*.json'))]
    assert len(records)==q.key.nunique()
    save(f'{split}_feature_contract.json',dict(identities=len(records),rows=sum(len(r['positions']) for r in records),
        errors=[r for r in records if r['errors']],unsupported=sum(not r['supported'] for r in records),
        excluded_spectra=int(hidden.sum()),frozen_baseline_preserved_all=split=='dev',
        baseline_alignment_counts=pd.Series([r.get('baseline_alignment','exact') for r in records]).value_counts().to_dict(),
        source_sha256=sha(Path(__file__))))


def load_groups(split: str):
    groups=[]
    for path in sorted((OUT / f'{split}_groups').glob('*.npz')):
        r=json.loads(path.with_suffix('.json').read_text());d=np.load(path)
        groups.append(dict(record=r,x=d['common'],dream=d['dream'],y=d['labels'],base=d['base']))
    expected={'train':1500,'dev':400,'confirm':600}[split]
    assert len(groups)==expected
    return groups


def active(groups):
    return [g for g in groups if g['record']['supported'] and len(g['y'])>=2]


def group_rr(group, residual):
    r=group['record']
    if len(group['y'])<2 or not r['supported']:return r['baseline']
    positions=np.asarray(r['positions']);order=np.argsort(-(group['base']+residual),kind='stable')
    out=r['keys'].copy()
    for slot,j in zip(positions,order):out[slot]=r['keys'][positions[j]]
    assert len(out)==len(set(out)) and set(out)==set(r['keys'])
    return fp.rr(out,r['key'])


def matrix(groups, dream: bool):
    return np.concatenate([np.column_stack([g['x'],g['dream']]) if dream else g['x'] for g in groups]).astype(np.float32)


def predictions(groups,model,dream):
    selected=active(groups);values=model.predict(matrix(selected,dream),num_threads=6) if selected else np.zeros(0)
    bykey={};offset=0
    for g in selected:
        n=len(g['y']);bykey[g['record']['key']]=values[offset:offset+n];offset+=n
    return [group_rr(g,bykey.get(g['record']['key'],np.zeros(len(g['y'])))) for g in groups]


def summary(frame: pd.DataFrame, column: str, base: str) -> dict:
    d=frame[column]-frame[base]
    return dict(mrr=float(frame[column].mean()),baseline=float(frame[base].mean()),delta=float(d.mean()),
        cohorts={c:float(d[frame.cohort.eq(c)].mean()) for c in COHORTS},
        up=int((d>1e-12).sum()),down=int((d < -1e-12).sum()))


def positive(result):
    return result['delta']>1e-12 and result['cohorts'][COHORTS[0]]>1e-12 and result['cohorts'][COHORTS[1]]>=-1e-12


def fit() -> None:
    import lightgbm as lgb
    verify();fp.pilot.disable_network()
    if (OUT / 'training.json').exists():raise RuntimeError('Arms already fitted; preserve results')
    train=load_groups('train');dev=load_groups('dev');tg=active(train);dg=active(dev)
    assert all(group_rr(g,np.zeros(len(g['y'])))==g['record']['baseline'] for g in train+dev)
    baseline=float(np.mean([g['record']['baseline'] for g in dev]));assert abs(baseline-.9154173961251167)<1e-12
    frame=pd.DataFrame([dict(key=g['record']['key'],cohort=g['record']['cohort'],baseline=g['record']['baseline']) for g in dev])
    training={};params=read('design.json')['params']
    schema=read('feature_schema.json')
    for name,dream in [('control',False),('dream',True)]:
        def dataset(groups):
            return lgb.Dataset(matrix(groups,dream),label=np.concatenate([g['y'] for g in groups]),
                group=[len(g['y']) for g in groups],init_score=np.concatenate([g['base'] for g in groups]),
                feature_name=schema['common']+(schema['dream'] if dream else []),free_raw_data=False)
        trainset=dataset(tg);devset=dataset(dg)
        def metric(pred,ds):
            # LightGBM custom evaluation includes init_score; recover residual
            # so whole-panel MRR uses the actual unchanged global slots.
            residual=pred-np.concatenate([g['base'] for g in dg]);offset=0;rr=[]
            for g in dg:
                n=len(g['y']);rr.append(group_rr(g,residual[offset:offset+n]));offset+=n
            fixed=sum(g['record']['baseline'] for g in dev if not(g['record']['supported'] and len(g['y'])>=2))
            return 'whole_panel_mrr25',(sum(rr)+fixed)/len(dev),True
        model=lgb.train(params,trainset,num_boost_round=400,valid_sets=[devset],feval=metric,
            callbacks=[lgb.early_stopping(40,verbose=False),lgb.log_evaluation(50)])
        path=OUT / f'{name}.txt';model.save_model(str(path));reloaded=lgb.Booster(model_file=str(path))
        values=predictions(dev,reloaded,dream)
        expected=model.best_score['valid_0']['whole_panel_mrr25']
        assert abs(np.mean(values)-expected)<1e-10, 'init_score/prediction/reload parity failure'
        frame[name]=values
        training[name]=dict(best_iteration=model.best_iteration,dev_mrr=float(np.mean(values)),sha256=sha(path),reload_metric_parity=True)
        print('TRAINED',name,json.dumps(training[name]),flush=True)
    frame.to_csv(OUT / 'development_per_identity.csv',index=False)
    control=summary(frame,'control','baseline');incumbent=summary(frame,'dream','baseline');paired=summary(frame,'dream','control')
    passed=positive(incumbent) and positive(paired)
    save('training.json',dict(arms=training,train_groups=len(tg),train_rows=sum(len(g['y']) for g in tg),
        train_truth_present_groups=sum(bool(g['y'].any()) for g in tg),frozen_encoder_and_head=True,scope=SCOPE))
    save('development_gate.json',dict(passed=bool(passed),control_vs_incumbent=control,dream_vs_incumbent=incumbent,
         dream_vs_control=paired,confirmation_opened=False,scope=SCOPE))
    print('DEVELOPMENT GATE',json.dumps(read('development_gate.json'),indent=2),flush=True)


def open_confirmation() -> None:
    verify();assert read('development_gate.json')['passed']
    if (OUT / 'confirmation_frozen.json').exists():raise RuntimeError('Confirmation already frozen/opened')
    training=read('training.json')
    save('confirmation_frozen.json',dict(models={a:training['arms'][a]['sha256'] for a in ['control','dream']},
        head_sha256=sha(OLD / 'best.pt'),source_sha256=sha(Path(__file__)),development_gate_sha256=sha(OUT / 'development_gate.json'),
        bootstrap_seed=SEED,bootstrap_samples=10000,policy='No more fitting or selection; compare dream versus incumbent AND control',scope=SCOPE))
    usage=json.loads(USAGE.read_text())
    ids=pd.read_parquet(OUT / 'confirm_identities.parquet')
    opened=pd.concat([pd.read_parquet(ROOT / p['identities'])[['key','scaffold_group']] for p in usage['populations']])
    assert not set(ids.key)&set(opened.key) and not set(ids.scaffold_group)&set(opened.scaffold_group)
    usage['populations'].append(dict(identities=str((OUT / 'confirm_identities.parquet').relative_to(ROOT)),status='OPENED once for frozen DreaMS candidate-ranker confirmation'))
    for r in usage.get('reservations',[]):
        if r['identities'] in [str((OUT / 'confirm_identities.parquet').relative_to(ROOT)),str((OLD / 'confirm_identities.parquet').relative_to(ROOT))]:
            r['status']='OPENED for frozen DreaMS candidate-ranker confirmation; no longer fresh'
    save(USAGE,usage);materialize('confirm')


def evaluate_confirmation() -> None:
    import lightgbm as lgb
    verify()
    if (OUT / 'confirmation_gate.json').exists():raise RuntimeError('Confirmation already evaluated')
    frozen=read('confirmation_frozen.json');groups=load_groups('confirm')
    frame=pd.DataFrame([dict(key=g['record']['key'],cohort=g['record']['cohort'],baseline=g['record']['baseline']) for g in groups])
    for name,dream in [('control',False),('dream',True)]:
        path=OUT / f'{name}.txt';assert sha(path)==frozen['models'][name]
        frame[name]=predictions(groups,lgb.Booster(model_file=str(path)),dream)
    frame.to_csv(OUT / 'confirmation_per_identity.csv',index=False)
    results={};rng=np.random.default_rng(SEED)
    for base in ['baseline','control']:
        result=summary(frame,'dream',base);a=(frame.dream-frame[base]).to_numpy()
        boot=np.concatenate([a[rng.integers(0,len(a),(1000,len(a)))].mean(1) for _ in range(10)])
        result['ci95']=np.quantile(boot,[.025,.975]).tolist();results[base]=result
    passed=all(positive(v) and v['ci95'][0]>0 for v in results.values())
    save('confirmation_gate.json',dict(passed=bool(passed),comparisons=results,identities=600,scope=SCOPE,confirmation_opened=True))
    print('CONFIRMATION GATE',json.dumps(read('confirmation_gate.json'),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','embed','features','fit','open-confirmation','evaluate-confirmation'])
    p.add_argument('--split',choices=['train','dev','confirm'],default='dev');a=p.parse_args()
    if a.stage in ['embed','features']:globals()[a.stage](a.split)
    else:globals()[a.stage.replace('-','_')]()
