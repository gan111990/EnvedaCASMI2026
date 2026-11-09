#!/usr/bin/env python
"""Execute the frozen engine-only confirmation; no fitting or Kaggle actions."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/b2_run/engine_residual_confirmation_v1'


def stage(name: str) -> None:
    print('START',name,flush=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'scripts/engine_residual_confirmation.py'),name],cwd=ROOT,check=True)
    print('COMPLETE',name,flush=True)


def run() -> None:
    started=time.time()
    if not (OUT/'design.json').exists():stage('freeze')
    if not (OUT/'parity.json').exists():stage('parity')
    if not (OUT/'confirmation_opened.json').exists():stage('open')
    elif not (OUT/'confirm_queries.parquet').exists():stage('queries')
    stage('features')
    if not (OUT/'confirmation_gate.json').exists():stage('evaluate')
    result=dict(completed=True,elapsed_s=time.time()-started,gate=json.loads((OUT/'confirmation_gate.json').read_text()),
        training=False,kernel_pushed=False,scoring_submission=False)
    (OUT/'run_complete.json').write_text(json.dumps(result,indent=2))
    print('CONFIRMATION COMPLETE',flush=True)


if __name__=='__main__':run()
