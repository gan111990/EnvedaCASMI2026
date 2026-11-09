#!/usr/bin/env python
"""Read-only monitoring and artifact verification of the free Alex reference run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import pandas as pd
import requests

_send = requests.sessions.Session.send


def _bounded(self, request, **kwargs):
    if kwargs.get('timeout') is None:
        kwargs['timeout'] = (15, 60)
    return _send(self, request, **kwargs)


requests.sessions.Session.send = _bounded
from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets/b2_run/alex_reproduction_v1'
KERNEL = 'ravi11dec1990/casmi26-alex-extlib-reference-audit'


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / name
    temp = target.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str))
    temp.replace(target)


def fetch(api, version, download=False):
    status = str(api.kernels_status(KERNEL + '/' + str(version)).status)
    save(f'status_v{version}.json', dict(kernel=KERNEL, version=version, status=status))
    print(status, flush=True)
    req = ApiListKernelSessionOutputRequest()
    req.user_name, req.kernel_slug = KERNEL.split('/')
    req.version_label = api._kernel_version_label(str(version))
    req.page_size = 200
    wanted = {'submission.csv', 'alex_run/execution_receipt.json',
              'alex_run/apex_extlib_audit.json', 'alex_run/v8_report.json',
              'alex_run/submission_neural.log', 'alex_run/merge_report.json'}
    for _ in range(25 if download else 1):
        with api.build_kaggle_client() as client:
            response = client.kernels.kernels_api_client.list_kernel_session_output(req)
        if response.log:
            log = ''.join(x.get('data', '') for x in json.loads(response.log))
            (OUT / f'commit_v{version}.log').write_text(log)
        if download:
            for file in response.files:
                if file.file_name not in wanted and not file.file_name.startswith('alex_audit/'):
                    continue
                rel = Path(file.file_name)
                assert not rel.is_absolute() and '..' not in rel.parts
                target = OUT / f'output_v{version}' / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.stat().st_size:
                    continue
                for attempt in range(3):
                    try:
                        result = requests.get(file.url, timeout=(15, 60))
                        result.raise_for_status()
                        temp = target.with_suffix('.download')
                        temp.write_bytes(result.content)
                        temp.replace(target)
                        print('DOWNLOADED', file.file_name, flush=True)
                        break
                    except requests.RequestException as exc:
                        print('DOWNLOAD RETRY', file.file_name, type(exc).__name__, flush=True)
                        if attempt == 2:
                            raise RuntimeError('Download failed: ' + file.file_name) from None
        if not download or not response.next_page_token:
            break
        req.page_token = response.next_page_token
    return status


def verify(api, version):
    status = fetch(api, version, download=True)
    assert 'COMPLETE' in status, status
    log = (OUT / f'commit_v{version}.log').read_text()
    assert 'ALEX_REPRODUCTION_COMPLETE' in log
    folder = OUT / f'output_v{version}'
    health = json.loads((folder / 'alex_audit/health.json').read_text())
    assert health['status'] == 'complete' and not health['invalid_smiles']
    assert all(health[k] for k in ['pipeline', 'neural', 'outsiders', 'consensus'])
    assert not health['extlib']['query_errors'] and not health['extlib']['source_errors']
    assert all(health['extlib'][k] > 0 for k in ['source_a_references', 'source_b_references'])
    assert health['isomer']['status'] == 'ran' and not health['isomer'].get('failed')
    frame = pd.read_csv(folder / 'submission.csv', dtype=str, keep_default_na=False)
    ids = pd.read_parquet(ROOT / 'data/extracted/test.parquet', columns=['molecule_id']).molecule_id.astype(str).unique()
    assert list(frame.columns) == ['molecule_id', 'smiles']
    assert frame.molecule_id.is_unique and set(frame.molecule_id) == set(ids)
    assert frame.smiles.str.split(';').str.len().between(1, 25).all()
    assert (folder / 'submission.csv').read_bytes() == (folder / 'alex_audit/external_library.csv').read_bytes()
    receipt = json.loads((folder / 'alex_run/execution_receipt.json').read_text())
    assert receipt['processed_molecules'] > 0
    stages = json.loads((folder / 'alex_audit/stages.json').read_text())
    result = dict(verified=True, kernel=KERNEL, version=version, rows=len(frame), health=health,
                  engine_receipt=receipt, stages=stages,
                  csv_sha256=hashlib.sha256((folder / 'submission.csv').read_bytes()).hexdigest(),
                  scoring_ready=False, scoring_slot_spent=False,
                  interpretation='Free visible smoke only; inspect layer activation and metric duplicates before scoring decision')
    save(f'verified_v{version}.json', result)
    print('VERIFIED', json.dumps(result, default=str), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['status', 'watch', 'verify'])
    parser.add_argument('--version', type=int, default=1)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    if args.stage == 'verify':
        verify(api, args.version)
    elif args.stage == 'status':
        fetch(api, args.version)
    else:
        for _ in range(160):
            try:
                status = fetch(api, args.version)
                if any(x in status for x in ['COMPLETE', 'ERROR', 'CANCEL']):
                    save(f'terminal_v{args.version}.json', dict(status=status, version=args.version))
                    return
            except Exception as exc:
                print('READ-ONLY STATUS RETRY', type(exc).__name__, flush=True)
            time.sleep(45)
        raise TimeoutError('Watcher ended; inspect current status before rerunning')


if __name__ == '__main__':
    main()
