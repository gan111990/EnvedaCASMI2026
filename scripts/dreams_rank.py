#!/usr/bin/env python
"""Frozen DreaMS fingerprint-head component trial; no hosted inference or submission.

Prepare registers fresh confirmation before materializing train/dev. Confirmation
is opened only after cohort-safe development; all failures remain in denominators.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import dreams_pilot as pilot

OUT = ROOT / 'assets/b2_run/dreams_rank_v1'
USAGE = ROOT / 'assets/b2_run/validation_usage.json'
SEED = 20261108
COHORTS = ['public_np_proxy', 'tims_synthetic']
SCOPE = ('Frozen SSL DreaMS + new supervised head, FPNet-held engine-only proxy. '
         'SSL/public-ranker overlap unknown; existing late neural heads may overlap. '
         'Not independent CV of the scored .473 stack.')


def sha(path: Path) -> str:
    return pilot.sha(path)


def save(name: str | Path, value: dict) -> None:
    path = name if isinstance(name, Path) else OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def read(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def verify() -> dict:
    design = read('design.json')
    for name, digest in design['hashes'].items():
        assert sha(OUT / name) == digest, name
    assert sha(Path(__file__)) == design['script_sha256'], 'trial source changed'
    assert sha(pilot.OUT / 'ssl_encoder_torchscript.pt') == design['encoder_sha256']
    return design


def register(ids: pd.DataFrame, split: str, opened: bool) -> None:
    path = OUT / f'{split}_identities.parquet'
    ids[ids.split.eq(split)].to_parquet(path, index=False)
    usage = json.loads(USAGE.read_text())
    relative = str(path.relative_to(ROOT))
    bucket = 'populations' if opened else 'reservations'
    if not any(x['identities'] == relative for x in usage.get(bucket, [])):
        usage.setdefault(bucket, []).append(dict(identities=relative,
            status=f'DreaMS rank v1 {split}: ' + ('OPENED' if opened else 'RESERVED; outcomes unopened')))
    save(USAGE, usage)


def materialize(split: str) -> None:
    """Stream source, retaining only the frozen rows for this split."""
    manifest = pd.read_parquet(OUT / 'view_manifest.parquet')
    views = manifest[manifest.split.eq(split)].copy()
    cols = ['inchikey14', 'normalized_smiles', 'ingest_lib', 'instrument_type',
            'adduct', 'ionization_mode', 'collision_energy_ev', 'precursor_mz',
            'ms2_mzs', 'ms2_normalized_intensities']
    selected = views.row_id.to_numpy(); chunks = []; offset = 0
    for batch in pq.ParquetFile(ROOT / 'data/extracted/train.parquet').iter_batches(batch_size=16384, columns=cols):
        rows = np.arange(offset, offset + len(batch)); offset += len(batch)
        mask = np.isin(rows, selected)
        if mask.any():
            frame = batch.filter(mask).to_pandas(); frame['row_id'] = rows[mask]; chunks.append(frame)
    q = pd.concat(chunks, ignore_index=True).merge(views[['row_id', 'key', 'split', 'cohort']], on='row_id', validate='one_to_one')
    assert len(q) == len(views)
    ids = pd.read_parquet(OUT / 'identities.parquet')
    assert set(q.key) == set(ids.loc[ids.split.eq(split), 'key'])
    q.to_parquet(OUT / f'{split}_queries.parquet', index=False)
    print('MATERIALIZED', split, q.key.nunique(), 'identities', len(q), 'views', flush=True)


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'design.json').exists():
        raise RuntimeError('Design frozen already; resume downstream stages')
    audit = json.loads((pilot.OUT / 'population_audit.json').read_text())
    assert sha(USAGE) == audit['registered_usage_sha256'], 'Population audit stale; re-audit before selection'
    assert json.loads((pilot.OUT / 'export_parity.json').read_text())['passed']
    c = pd.read_parquet(pilot.OUT / 'metadata_candidates.parquet')
    c['order'] = c.key.map(lambda k: hashlib.sha256(f'dreams-rank-v1:{k}'.encode()).hexdigest())
    parts = []
    for split, folds, counts in [('confirm', [0], [300, 300]), ('dev', [1], [200, 200]), ('train', [2, 3, 4], [1800, 12000])]:
        for cohort, count in zip(COHORTS, counts):
            frame = c[c.proposed_fold.isin(folds) & c.cohort.eq(cohort)].sort_values('order')
            if split != 'train':
                frame = frame.drop_duplicates('scaffold_group')
            frame = frame.head(count).copy(); assert len(frame) == count, (split, cohort, len(frame))
            frame['split'] = split; parts.append(frame)
    ids = pd.concat(parts, ignore_index=True).drop(columns='order')
    assert ids.key.is_unique and ids.groupby('scaffold_group').split.nunique().max() == 1
    ids.to_parquet(OUT / 'identities.parquet', index=False)
    # Scalar source metadata only; all aliases map through the pinned metric.
    cols = ['normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'collision_energy_ev', 'instrument_type', 'ingest_lib']
    meta = pd.read_parquet(ROOT / 'data/extracted/train.parquet', columns=cols)
    meta['row_id'] = np.arange(len(meta))
    metric = pd.read_parquet(ROOT / 'weights/metric_keys.parquet').set_index('normalized_smiles').metric_key
    meta['key'] = meta.normalized_smiles.map(metric)
    meta = meta[meta.key.isin(ids.key) & meta.adduct.eq('[M+H]+') & meta.ionization_mode.eq('positive') & meta.precursor_mz.between(0, 1000, inclusive='right')].copy()
    meta['cohort'] = meta.key.map(ids.set_index('key').cohort)
    sources = ['riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'masaryk']
    meta = meta[(meta.cohort.eq('tims_synthetic') & meta.ingest_lib.eq('enveda-180') & meta.instrument_type.eq('timsTOF')) |
                (meta.cohort.eq('public_np_proxy') & meta.ingest_lib.isin(sources))].copy()
    def ce(value):
        a = np.asarray(value if value is not None else [], float).reshape(-1)
        return float(np.mean(a[np.isfinite(a)])) if np.isfinite(a).any() else -1.
    meta['ce'] = meta.collision_energy_ev.map(ce)
    meta['split'] = meta.key.map(ids.set_index('key').split)
    meta = meta.sort_values(['key', 'ce', 'ingest_lib', 'row_id'])
    views = pd.concat([meta.groupby('key').head(1), meta.groupby('key').tail(1)]).drop_duplicates('row_id')
    assert set(views.key) == set(ids.key)
    views.to_parquet(OUT / 'view_manifest.parquet', index=False)
    save('design.json', dict(seed=SEED, counts={
        '/'.join(k): int(v) for k, v in ids.groupby(['split', 'cohort']).size().items()},
        hashes={n: sha(OUT / n) for n in ['identities.parquet', 'view_manifest.parquet']},
        script_sha256=sha(Path(__file__)), pilot_script_sha256=sha(Path(pilot.__file__)),
        registry_before_sha256=sha(USAGE), encoder_sha256=sha(pilot.OUT / 'ssl_encoder_torchscript.pt'),
        architecture=dict(input=1024, hidden=512, bits=2048, dropout=.2, radius=2),
        training=dict(epochs=60, patience=10, batch_size=256, lr=.001, weight_decay=.001,
            selection='minimum balanced-cohort identity-macro development BCE; fixed one-head configuration'),
        ranking=dict(weights=[0., .05, .1, .25, .5, 1.],
            feature='soft Tanimoto of sigmoid fingerprint and candidate Morgan2048; z-score within incumbent-formula group',
            policy='reorder incumbent-formula slots by -log(1+zero_based_position)+weight*z; stable ties',
            dev_gate='positive MRR delta, NP positive, synthetic nonnegative; head standalone MRR > train-only bit-prior MRR',
            confirmation_gate='frozen policy, paired bootstrap95 lower>0, NP positive, synthetic nonnegative'),
        exclusions='All prior registered keys/scaffolds removed. Scaffold hash folds0confirm/1dev/2-4train, aliases together. FPNet fold0 held; reference library removes all FPNet-held/NP SIDs.',
        scope=SCOPE, confirmation='RESERVED metadata only; no fresh confirmation outcomes materialized'))
    register(ids, 'confirm', False)
    for split in ['train', 'dev']:
        register(ids, split, True); materialize(split)
    print('DESIGN FROZEN', read('design.json')['counts'], flush=True)


def embed(split: str) -> None:
    import torch
    from dreams.utils.data import SpectrumPreprocessor
    from dreams.utils.dformats import DataFormatA
    verify(); pilot.disable_network(); torch.set_num_threads(4)
    if split == 'confirm':
        assert (OUT / 'confirmation_frozen.json').exists()
    path = OUT / f'{split}_embeddings.npz'
    if path.exists():
        print('REUSE EMBEDDINGS', split, flush=True); return
    model = torch.jit.load(str(pilot.OUT / 'ssl_encoder_torchscript.pt'), map_location='cuda').eval()
    prep = SpectrumPreprocessor(DataFormatA(), n_highest_peaks=100)
    q = pd.read_parquet(OUT / f'{split}_queries.parquet')
    vectors = []; keys = []; errors = []; batch = []; batchkeys = []
    start = time.time()
    def flush():
        if not batch: return
        with torch.inference_mode():
            output = model(torch.tensor(np.stack(batch), device='cuda'))[:, 0, :].cpu().numpy()
        assert np.isfinite(output).all()
        vectors.extend(output); keys.extend(batchkeys); batch.clear(); batchkeys.clear()
    for n, row in enumerate(q.itertuples(index=False), 1):
        try:
            x = prep(pilot.guarded_peaks(row), float(row.precursor_mz), high_form=False)
            assert np.isfinite(x).all()
            batch.append(x); batchkeys.append(row.key)
        except (ValueError, AssertionError) as exc:
            errors.append(dict(key=row.key, row_id=int(row.row_id), error=str(exc)))
        if len(batch) == 32: flush()
        if n % 1000 == 0:
            elapsed = time.time()-start
            print('EMBED', split, n, '/', len(q), 'seconds', round(elapsed), 'ETA', round(elapsed/n*(len(q)-n)), flush=True)
    flush()
    f = pd.DataFrame(np.stack(vectors), index=keys).groupby(level=0).mean()
    ids = pd.read_parquet(OUT / 'identities.parquet'); ids = ids[ids.split.eq(split)].sort_values('key')
    missing = ~ids.key.isin(f.index)
    # Entirely unsupported identities remain explicit zero-input fallbacks.
    x = f.reindex(ids.key).fillna(0).to_numpy(dtype=np.float32)
    np.savez_compressed(path, keys=ids.key.to_numpy(dtype=str), x=x, supported=~missing.to_numpy())
    save(f'{split}_input_audit.json', dict(identities=len(ids), retained_views=len(keys), rejected_views=errors,
        unsupported_keys=ids.loc[missing, 'key'].tolist(), elapsed_s=time.time()-start,
        embeddings_sha256=sha(path), backbone_frozen=True))
    print('EMBED COMPLETE', split, len(ids), 'unsupported', int(missing.sum()), flush=True)


def fingerprints(smiles: list[str], expected: list[str] | None = None) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    import rdkit
    assert rdkit.__version__ == '2026.03.3'
    RDLogger.DisableLog('rdApp.*')
    enum = rdMolStandardize.TautomerEnumerator()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s); assert mol is not None
        mol = enum.Canonicalize(mol)
        if expected is not None:
            assert Chem.MolToInchiKey(mol)[:14] == expected[i], (s, expected[i])
        rows.append(gen.GetFingerprintAsNumPy(mol))
    return np.stack(rows).astype(np.float32) if rows else np.zeros((0, 2048), np.float32)


def make_head():
    import torch
    return torch.nn.Sequential(torch.nn.Linear(1024, 512), torch.nn.GELU(), torch.nn.Dropout(.2), torch.nn.Linear(512, 2048))


def train() -> None:
    import torch
    verify(); pilot.disable_network(); torch.set_num_threads(4)
    torch.manual_seed(SEED); np.random.seed(SEED); torch.cuda.manual_seed_all(SEED)
    ids = pd.read_parquet(OUT / 'identities.parquet').set_index('key')
    arrays = {}
    for split in ['train', 'dev']:
        f = np.load(OUT / f'{split}_embeddings.npz')
        y = fingerprints(ids.loc[f['keys'], 'smiles'].tolist(), f['keys'].tolist())
        arrays[split] = dict(x=torch.tensor(f['x'], device='cuda'), y=torch.tensor(y, device='cuda'),
            supported=torch.tensor(f['supported'], device='cuda'), cohorts=ids.loc[f['keys'], 'cohort'].to_numpy())
    t, d = arrays['train'], arrays['dev']
    mean = t['x'][t['supported']].mean(0); scale = t['x'][t['supported']].std(0).clamp_min(1e-5)
    for a in arrays.values(): a['x'] = (a['x']-mean)/scale
    prior = t['y'][t['supported']].mean(0).clamp(1e-5, 1-1e-5)
    head = make_head().cuda(); optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.001)
    best, stale, first, history = float('inf'), 0, 1, []
    if (OUT / 'last.pt').exists():
        ck = torch.load(OUT / 'last.pt', weights_only=False)
        head.load_state_dict(ck['head']); optimizer.load_state_dict(ck['optimizer'])
        best, stale, first, history = ck['best'], ck['stale'], ck['epoch']+1, ck['history']
        torch.set_rng_state(ck['rng']); torch.cuda.set_rng_state(ck['cuda_rng'])
    start = time.time()
    for epoch in range(first, 61):
        if stale >= 10: break
        head.train(); losses = []
        ix = torch.where(t['supported'])[0]; ix = ix[torch.randperm(len(ix), device='cuda')]
        for batch in ix.split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(t['x'][batch]), t['y'][batch])
            assert torch.isfinite(loss); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 5.); optimizer.step()
            losses.append(float(loss.detach()))
        head.eval()
        with torch.inference_mode():
            per = torch.nn.functional.binary_cross_entropy_with_logits(head(d['x']), d['y'], reduction='none').mean(1)
            cohort_losses = {c: float(per[torch.tensor((d['cohorts']==c), device='cuda') & d['supported']].mean()) for c in COHORTS}
            val = float(np.mean(list(cohort_losses.values())))
            prior_bce = float(torch.nn.functional.binary_cross_entropy(prior.expand_as(d['y']), d['y']))
        assert np.isfinite(val)
        if val < best:
            best, stale = val, 0
            state = dict(head={k:v.cpu() for k,v in head.state_dict().items()}, mean=mean.cpu(), scale=scale.cpu(), prior=prior.cpu())
            tmp = OUT / 'best.tmp'; torch.save(state, tmp); tmp.replace(OUT / 'best.pt')
            save('selection.json', dict(epoch=epoch, balanced_dev_bce=val, state_sha256=sha(OUT / 'best.pt'), confirmation_opened=False))
        else: stale += 1
        rec = dict(epoch=epoch, train_bce=float(np.mean(losses)), dev_bce=val, cohort_bce=cohort_losses,
                   prior_dev_bce=prior_bce, elapsed_s=time.time()-start, stale=stale)
        history.append(rec)
        tmp = OUT / 'last.tmp'; torch.save(dict(head=head.state_dict(), optimizer=optimizer.state_dict(), best=best, stale=stale,
             epoch=epoch, history=history, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), tmp); tmp.replace(OUT / 'last.pt')
        save('history.json', dict(epochs=history)); print('EPOCH', json.dumps(rec), flush=True)
    # Check selected checkpoint reload and finite outputs independently.
    selected = torch.load(OUT / 'best.pt', weights_only=True)
    head.load_state_dict(selected['head']); head.eval(); new = make_head().cuda().eval(); new.load_state_dict(selected['head'])
    with torch.inference_mode():
        error = float((head(d['x'])-new(d['x'])).abs().max())
    assert error == 0
    save('training_complete.json', dict(completed=True, epochs=len(history), selected=read('selection.json'),
        reload_max_abs=error, backbone_frozen=True, confirmation_opened=False, scope=SCOPE))


def candidates(split: str) -> None:
    import torch
    torch.set_num_threads(4)
    verify(); pilot.disable_network()
    sys.path.insert(0, str(ROOT / 'assets/code_v3models/code'))
    from b2_engine_rank import assemble_work, load_stack, KIT, POOL, MODELS, spectra_and_target, _order_scores, dedup_poolpop
    from casmi.engine import FEATURES
    ids = pd.read_parquet(OUT / 'identities.parquet')
    q = pd.read_parquet(OUT / f'{split}_queries.parquet')
    assert set(q.key) == set(ids.loc[ids.split.eq(split), 'key'])
    st = pd.read_parquet(POOL / 'train_structs.parquet').merge(pd.read_parquet(ROOT / 'assets/ckpts/split.parquet'), on='sid', how='left', validate='one_to_one')
    assert np.array_equal(st.sid.to_numpy(), np.arange(len(st)))
    engine, ranker = load_stack(assemble_work(OUT / 'engine_work', KIT, POOL),
        [str(ROOT / 'assets/ckpts/fpnet_fold0_last.pt')], str(MODELS / 'ranker_0.pkl'))
    excluded = st.fold.notna().to_numpy()[engine.L.sid]
    assert not set(st.key.to_numpy()[engine.L.sid[~excluded]]) & set(ids.key)
    pop = sum(np.log1p(np.load(ROOT / f'assets/pool_pop/{n}.npy').astype(np.float64)) for n in ['pool_lsid', 'pool_lpmid'])
    dest = OUT / f'{split}_candidates'; dest.mkdir(exist_ok=True)
    start = time.time()
    for i, (key, g) in enumerate(q.groupby('key', sort=True), 1):
        path = dest / f'{key}.json'
        if path.exists(): continue
        spectra, mass = spectra_and_target(g)
        c, x, info = engine.run(spectra, mass, exclude=excluded)
        scores = _order_scores(x, FEATURES, ranker) if len(c.pid) else np.zeros(0)
        ix = dedup_poolpop(c.key, c.pid, scores, pop, cap=60)[:25] if len(c.pid) else []
        save(path, dict(key=key, cohort=str(g.cohort.iloc[0]), smiles=[str(c.smiles[j]) for j in ix],
            engine_keys=[str(c.key[j]) for j in ix], full_candidates=len(c.pid)))
        if i % 20 == 0:
            elapsed = time.time()-start
            print('CANDIDATES', split, i, '/', q.key.nunique(), 'seconds', round(elapsed), 'ETA', round(elapsed/i*(q.key.nunique()-i)), flush=True)
    save(f'{split}_candidate_contract.json', dict(identities=q.key.nunique(), excluded_spectra=int(excluded.sum()),
         exclusion='ALL held and NP SID aliases; same mask for baseline and trial', fpnet_sha256=sha(ROOT / 'assets/ckpts/fpnet_fold0_last.pt'),
         ranker_sha256=sha(MODELS / 'ranker_0.pkl'), baseline='v3 engine generate=True + z(ranker)+.15 popularity, top25', scope=SCOPE))


def rr(keys: list[str], truth: str) -> float:
    return next((1./i for i,k in enumerate(keys[:25], 1) if k == truth), 0.)


def score(split: str) -> None:
    import torch
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    verify(); pilot.disable_network(); torch.set_num_threads(4)
    checkpoint = torch.load(OUT / 'best.pt', weights_only=True)
    assert sha(OUT / 'best.pt') == read('selection.json')['state_sha256']
    head = make_head().eval(); head.load_state_dict(checkpoint['head'])
    f = np.load(OUT / f'{split}_embeddings.npz')
    with torch.inference_mode():
        x = (torch.tensor(f['x'])-checkpoint['mean'])/checkpoint['scale']
        pred = torch.sigmoid(head(x)).numpy()
    prior = checkpoint['prior'].numpy()
    weights = read('design.json')['ranking']['weights'] if split == 'dev' else [0., read('confirmation_frozen.json')['weight']]
    rows = []; failures = []
    for i, key in enumerate(f['keys']):
        item = json.loads((OUT / f'{split}_candidates/{key}.json').read_text())
        original = item['engine_keys']; keys = original.copy(); fallback = not f['supported'][i]
        scores = np.zeros(len(keys)); priors = np.zeros(len(keys)); group = []
        if keys:
            try:
                bits = fingerprints(item['smiles'], keys)
                def sim(p):
                    intersection = bits @ p
                    return intersection/(bits.sum(1)+p.sum()-intersection+1e-9)
                scores = sim(pred[i]); priors = sim(prior)
                forms = [rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)) for s in item['smiles']]
                group = [j for j,v in enumerate(forms) if v == forms[0]]
            except (ValueError, AssertionError, RuntimeError) as exc:
                fallback = True; failures.append(dict(key=key, error=str(exc)))
        standalone = [keys[j] for j in np.argsort(-scores, kind='stable')] if not fallback else keys
        prior_order = [keys[j] for j in np.argsort(-priors, kind='stable')]
        for weight in weights:
            output = keys.copy()
            if not fallback and weight and group:
                values = scores[group]; z = (values-values.mean())/(values.std()+1e-9)
                order = np.argsort(-(-np.log1p(np.asarray(group))+weight*z), kind='stable')
                for a,b in zip(group, order): output[a] = keys[group[b]]
            assert len(output) == len(set(output)) and set(output) == set(original)
            if weight == 0: assert output == original
            rows.append(dict(key=key, cohort=item['cohort'], weight=weight, baseline=rr(original,key), rr=rr(output,key),
                standalone_rr=rr(standalone,key), prior_rr=rr(prior_order,key), supported=bool(f['supported'][i]),
                fallback=bool(fallback), truth_in_list=key in keys, changed=output!=original))
    frame = pd.DataFrame(rows); frame.to_csv(OUT / f'{split}_ranking.csv', index=False)
    save(f'{split}_scoring_audit.json', dict(identities=len(f['keys']), failures=failures,
        unsupported=int((~f['supported']).sum()), no_op_exact=True, membership_exact=True))
    print('SCORING COMPLETE', split, len(f['keys']), 'failures', len(failures), flush=True)


def evaluate(split: str) -> None:
    verify()
    frame = pd.read_csv(OUT / f'{split}_ranking.csv')
    summaries = []
    expected = 400 if split == 'dev' else 600
    for weight, g in frame.groupby('weight'):
        assert len(g) == expected and g.key.is_unique
        g = g.copy(); g['delta'] = g.rr-g.baseline
        summaries.append(dict(weight=float(weight), baseline=float(g.baseline.mean()), mrr=float(g.rr.mean()),
            delta=float(g.delta.mean()), cohorts=g.groupby('cohort').delta.mean().to_dict(),
            standalone_mrr=float(g.standalone_rr.mean()), prior_mrr=float(g.prior_rr.mean()),
            up=int((g.delta>0).sum()), down=int((g.delta<0).sum()), changed=int(g.changed.sum())))
    if split == 'dev':
        choices = [s for s in summaries if s['weight']>0 and s['delta']>0 and s['cohorts'][COHORTS[0]]>0
                   and s['cohorts'][COHORTS[1]]>=0 and s['standalone_mrr']>s['prior_mrr']]
        selected = max(choices, key=lambda s:(s['delta'], -s['weight'])) if choices else None
        save('development_gate.json', dict(passed=bool(choices), selected=selected, arms=summaries,
             confirmation_opened=False, scope=SCOPE))
        print(json.dumps(read('development_gate.json'), indent=2), flush=True)
    else:
        if (OUT / 'confirmation_gate.json').exists(): raise RuntimeError('Confirmation evaluated already')
        frozen = read('confirmation_frozen.json')
        assert sha(OUT / 'best.pt') == frozen['state_sha256']
        g = frame[frame.weight.ne(0)].copy(); a = (g.rr-g.baseline).to_numpy()
        rng = np.random.default_rng(SEED+1)
        boot = np.concatenate([a[rng.integers(0,len(a),(1000,len(a)))].mean(1) for _ in range(10)])
        ci = np.quantile(boot,[.025,.975]).tolist()
        result = next(s for s in summaries if s['weight']!=0)
        passed = result['delta']>0 and ci[0]>0 and result['cohorts'][COHORTS[0]]>0 and result['cohorts'][COHORTS[1]]>=0
        save('confirmation_gate.json', dict(passed=bool(passed), selected=result, ci95=ci, confirmation_opened=True, scope=SCOPE))
        print(json.dumps(read('confirmation_gate.json'),indent=2),flush=True)


def open_confirmation() -> None:
    verify(); assert read('development_gate.json')['passed']
    if (OUT / 'confirmation_frozen.json').exists():
        raise RuntimeError('Confirmation frozen/opened already; resume saved stages')
    gate = read('development_gate.json')
    save('confirmation_frozen.json', dict(weight=gate['selected']['weight'], state_sha256=sha(OUT / 'best.pt'),
        source_sha256=sha(Path(__file__)), development_gate_sha256=sha(OUT / 'development_gate.json'),
        gate='bootstrap95 lower>0, NP>0, synthetic>=0; no retuning', scope=SCOPE))
    ids = pd.read_parquet(OUT / 'identities.parquet'); register(ids,'confirm',True)
    usage = json.loads(USAGE.read_text())
    for r in usage.get('reservations',[]):
        if r['identities']==str((OUT / 'confirm_identities.parquet').relative_to(ROOT)): r['status']='OPENED for frozen DreaMS confirmation'
    save(USAGE,usage); materialize('confirm')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage',choices=['prepare','embed','train','candidates','score','evaluate','open-confirmation'])
    p.add_argument('--split',choices=['train','dev','confirm'],default='dev'); args=p.parse_args()
    if args.stage in ['embed','candidates','score','evaluate']:
        if args.stage != 'embed': assert args.split!='train'
        globals()[args.stage](args.split)
    elif args.stage=='open-confirmation': open_confirmation()
    else: globals()[args.stage]()
