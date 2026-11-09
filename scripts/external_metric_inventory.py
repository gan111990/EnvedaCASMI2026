#!/usr/bin/env python
"""Metadata-only metric identity inventory; never reads query spectra/outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets/b2_run/alex_reproduction_v1/metric_inventory'


def initialize():
    global Chem, ENUMERATOR
    from rdkit import Chem, RDLogger, rdBase
    from rdkit.Chem.MolStandardize import rdMolStandardize
    assert rdBase.rdkitVersion == '2026.03.3', rdBase.rdkitVersion
    RDLogger.DisableLog('rdApp.*')
    ENUMERATOR = rdMolStandardize.TautomerEnumerator()


def metric(smiles):
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return smiles, '', 'parse_failed'
        key = Chem.MolToInchiKey(ENUMERATOR.Canonicalize(molecule))[:14]
        return smiles, key, 'ok' if len(key) == 14 else 'key_failed'
    except Exception as exc:
        return smiles, '', type(exc).__name__


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    initialize()
    samples = ROOT / 'assets/b2_run/public_review_20261109/dataset_samples'
    sources = {
        'train': ROOT / 'weights/metric_keys.parquet',
        'pool': ROOT / 'assets/pool_v1/pool_meta.parquet',
        'external': samples / 'casmi26-extlib/ext_meta.parquet',
        'massbank': samples / 'massbank/spectra.parquet',
    }
    frames = {
        'train': pd.read_parquet(sources['train']),
        'pool': pd.read_parquet(sources['pool'], columns=['key', 'smiles']),
        'external': pd.read_parquet(sources['external'], columns=['inchikey14', 'normalized_smiles']),
        'massbank': pd.read_parquet(sources['massbank'], columns=['inchikey', 'smiles', 'is_casmi_subset']),
    }
    smiles = {
        'train': frames['train'].normalized_smiles,
        'pool': frames['pool'].smiles,
        'external': frames['external'].normalized_smiles,
        'massbank': frames['massbank'].smiles,
    }
    values = sorted(set().union(*(set(series.dropna().astype(str)) for series in smiles.values())))
    seed = frames['train']
    seed = seed[seed.status.eq('ok') & seed.metric_key.notna()]
    cached = dict(zip(seed.normalized_smiles.astype(str), seed.metric_key.astype(str)))
    todo = [s for s in values if s not in cached]
    OUT.mkdir(parents=True, exist_ok=True)
    design = dict(scope='Metadata-only exact pinned-metric inventory, no query spectra/ranking outcomes',
                  rdkit='2026.03.3', inputs={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in sources.items()},
                  unique_smiles=len(values), reusable_train_smiles=len(cached), todo_smiles=len(todo),
                  query_outcomes_opened=False)
    design_path = OUT / 'design.json'
    if design_path.exists():
        assert json.loads(design_path.read_text()) == design, 'Input design changed'
    else:
        design_path.write_text(json.dumps(design, indent=2))
    batches = [todo[i:i + 2000] for i in range(0, len(todo), 2000)]
    start = time.monotonic()
    complete = 0
    with Pool(args.workers, initializer=initialize) as workers:
        for i, batch in enumerate(batches):
            path = OUT / f'chunk_{i:04}.parquet'
            if not path.exists():
                records = workers.map(metric, batch, chunksize=25)
                frame = pd.DataFrame(records, columns=['smiles', 'metric_key', 'status'])
                assert frame.smiles.tolist() == batch
                temp = path.with_suffix('.tmp')
                frame.to_parquet(temp, index=False)
                temp.replace(path)
                complete += len(batch)
                elapsed = time.monotonic() - start
                rate = complete / elapsed
                print(f'CANONICALIZED {i + 1}/{len(batches)} batches; {rate:.1f} structures/s; ETA {(len(todo) - (i + 1)*2000)/max(rate,1):.0f}s', flush=True)
    parts = [pd.read_parquet(OUT / f'chunk_{i:04}.parquet') for i in range(len(batches))]
    table = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=['smiles', 'metric_key', 'status'])
    failed = table[~table.status.eq('ok')]
    cached.update(dict(zip(table.loc[table.status.eq('ok'), 'smiles'], table.loc[table.status.eq('ok'), 'metric_key'])))
    keysets = {name: {cached[s] for s in series.dropna().astype(str) if s in cached} for name, series in smiles.items()}
    summary = dict(design, metric_keys={k: len(v) for k, v in keysets.items()},
                   external_keys_absent_train=len(keysets['external'] - keysets['train']),
                   external_keys_absent_main_pool=len(keysets['external'] - keysets['pool']),
                   massbank_keys_absent_main_pool=len(keysets['massbank'] - keysets['pool']),
                   union_external_massbank_absent_main_pool=len((keysets['external'] | keysets['massbank']) - keysets['pool']),
                   status_counts=table.status.value_counts().to_dict(), failed_smiles=len(failed),
                   unresolved_smiles_by_source={k: sum(s not in cached for s in set(v.dropna().astype(str))) for k, v in smiles.items()},
                   interpretation='Catalogue/source inventory only. Does not establish measured-spectrum provenance, hidden recall or ranking improvement.')
    failed.to_parquet(OUT / 'failures.parquet', index=False)
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    print('METRIC INVENTORY COMPLETE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
