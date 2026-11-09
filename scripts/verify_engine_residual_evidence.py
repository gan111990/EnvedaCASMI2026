#!/usr/bin/env python
"""Local LightGBM parity on downloaded real T4 features; no Kaggle dependency."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from engine_residual_runtime import EngineResidual

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'assets/b2_run/engine_residual_confirmation_v1/transfer_submission'


def verify(version: int) -> None:
    evidence=ART/f'output_v{version}/engine_residual_evidence'
    report=json.loads((evidence/'report.json').read_text())
    schema=json.loads((ART/'local_bundle/schema.json').read_text())
    local=EngineResidual(ART/'local_bundle',schema[:94],np.load(ROOT/'assets/pool_pop/pool_lsid.npy'),
        np.load(ROOT/'assets/pool_pop/pool_lpmid.npy'),active=report['active'],evidence_dir=ART/'local_t4_parity')
    maximum=0.;count=0
    for path in sorted(evidence.glob('*.npz')):
        r=json.loads(path.with_suffix('.json').read_text());f=np.load(path)
        order,residual=local.order_for(f['x'],r['positions'],len(r['baseline_keys']))
        np.testing.assert_allclose(residual,f['residual'],rtol=0,atol=1e-12)
        if len(residual):maximum=max(maximum,float(abs(residual-f['residual']).max()))
        assert order==r['proposed_order']
        expected=[r['baseline_keys'][j] for j in order] if report['active'] else r['baseline_keys']
        assert expected==r['output_keys'] and sorted(expected)==sorted(r['baseline_keys'])
        assert expected[25:]==r['baseline_keys'][25:]
        assert sorted(r['output_scores'])==sorted(r['baseline_scores'])
        expected_scores=list(r['baseline_scores'])
        if report['active'] and order!=list(range(len(order))):
            grid=sorted([expected_scores[j] for j in r['positions']],reverse=True)
            for slot,value in zip(r['positions'],grid):expected_scores[slot]=value
        assert expected_scores==r['output_scores'],'score-grid assignment differs'
        count+=1
    assert count==report['queries']
    (ART/f'local_t4_parity_v{version}.json').write_text(json.dumps(dict(passed=True,version=version,
        queries=count,max_abs=maximum,real_input_order_exact=True,score_multiset_and_tail_preserved=True),indent=2))
    print('REAL T4 INPUT PARITY PASSED',version,count,maximum,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('version',type=int);a=p.parse_args();verify(a.version)
