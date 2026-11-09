#!/usr/bin/env python
"""Run the fixed paired candidate-ranker trial in isolated local processes."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / 'assets/b2_run/dreams_candidate_ranker_v1'


def stage(*args: str) -> None:
    print('START STAGE',*args,flush=True)
    subprocess.run([sys.executable,'-u',str(ROOT / 'scripts/dreams_candidate_ranker.py'),*args],cwd=ROOT,check=True)
    print('COMPLETE STAGE',*args,flush=True)


def run() -> None:
    started=time.time()
    if not (OUT / 'design.json').exists():stage('prepare')
    for split in ['train','dev']:
        stage('embed','--split',split);stage('features','--split',split)
    if not (OUT / 'training.json').exists():stage('fit')
    gate=json.loads((OUT / 'development_gate.json').read_text())
    if gate['passed']:
        if not (OUT / 'confirmation_frozen.json').exists():stage('open-confirmation')
        for name in ['embed','features']:stage(name,'--split','confirm')
        if not (OUT / 'confirmation_gate.json').exists():stage('evaluate-confirmation')
    result=dict(completed=True,elapsed_s=time.time()-started,development_passed=gate['passed'],
                confirmation_opened=(OUT / 'confirmation_frozen.json').exists(),kernel_pushed=False,scoring_submission=False)
    (OUT / 'run_complete.json').write_text(json.dumps(result,indent=2))
    print('TRIAL COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':run()
