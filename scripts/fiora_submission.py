#!/usr/bin/env python
"""Read/verify the FIORA free commit, submit once, and reconcile actual score."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import pandas as pd
import requests
from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest

# SDK calls otherwise use unbounded socket timeouts. Preserve explicit file
# download limits while bounding status/auth/submit requests in this process.
_session_send = requests.sessions.Session.send
def _bounded_send(self, request, **kwargs):
    if kwargs.get('timeout') is None: kwargs['timeout']=(15,120)
    return _session_send(self,request,**kwargs)
requests.sessions.Session.send = _bounded_send

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/b2_run/fiora_submission"
KERNEL = "ravi11dec1990/casmi26-fiora-positive-025"
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
VERSION = 3
TARGETS = {"submission.csv","refresh_run/submission_before_fiora.csv","refresh_run/fiora_report.json",
           "refresh_run/fiora_noop.csv","refresh_run/final_layer_report.json"}


def save(name: str, obj) -> None:
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/name).write_text(json.dumps(obj,indent=2,default=str))


def api() -> KaggleApi:
    a=KaggleApi();a.authenticate();return a


def output(a: KaggleApi, download: bool = False) -> tuple[str,set[str]]:
    req=ApiListKernelSessionOutputRequest();req.user_name,req.kernel_slug=KERNEL.split('/')
    req.version_label=a._kernel_version_label(str(VERSION));req.page_size=200
    log,found='',set()
    for _ in range(30 if download else 1):
        with a.build_kaggle_client() as client:
            result=client.kernels.kernels_api_client.list_kernel_session_output(req)
        if result.log:
            log=''.join(x.get('data','') for x in json.loads(result.log))
            (OUT/'commit.log').write_text(log)
        if download:
            for f in result.files:
                if f.file_name in TARGETS:
                    response=requests.get(f.url,timeout=120);response.raise_for_status()
                    dest=OUT/'output'/f.file_name;dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(response.content);found.add(f.file_name)
        if not download or TARGETS <= found or not result.next_page_token:break
        req.page_token=result.next_page_token
    return log,found


def status() -> None:
    a=api();s=str(a.kernels_status(KERNEL+'/'+str(VERSION)).status)
    save('status.json',dict(kernel=KERNEL,version=VERSION,status=s,checked_utc=datetime.now(timezone.utc).isoformat()))
    save(f'status_v{VERSION}.json',dict(kernel=KERNEL,version=VERSION,status=s,checked_utc=datetime.now(timezone.utc).isoformat()))
    print('KAGGLE',s,flush=True)
    try:
        log,_=output(a);print('\n'.join(line[:500] for line in log.splitlines()[-8:]),flush=True)
    except Exception as exc:
        print('Commit log unavailable:',type(exc).__name__,str(exc)[:200],flush=True)


def watch() -> None:
    for _ in range(180):
        try:
            status()
            s=json.loads((OUT/f'status_v{VERSION}.json').read_text())['status']
            if any(x in s for x in ['COMPLETE','ERROR','CANCEL']):return
        except Exception as exc:
            print('STATUS RETRY',type(exc).__name__,str(exc)[:250],flush=True)
        time.sleep(30)
    raise TimeoutError('Commit watcher limit reached; inspect before any submit')


def verify() -> None:
    a=api();s=str(a.kernels_status(KERNEL+'/'+str(VERSION)).status);assert 'COMPLETE' in s,s
    log,found=output(a,download=True);assert TARGETS<=found,(TARGETS-found)
    assert 'FIORA_COMMIT_OK' in log and 'refresh submission.csv OK:' in log
    report=json.loads((OUT/'output/refresh_run/fiora_report.json').read_text())
    assert report['weight']==.25 and report['status']=='applied' and not report['failures']
    assert report['scored']>0
    assert report['benchmark']['candidates']==200 and report['benchmark']['projected400x25_seconds']<1800
    final_report=json.loads((OUT/'output/refresh_run/final_layer_report.json').read_text())
    assert final_report['status']=='applied' and final_report['ensemble_rows']>0
    p=OUT/'output/refresh_run';assert (p/'fiora_noop.csv').read_bytes()==(p/'submission_before_fiora.csv').read_bytes()
    before=pd.read_csv(p/'submission_before_fiora.csv',dtype=str,keep_default_na=False)
    final=pd.read_csv(OUT/'output/submission.csv',dtype=str,keep_default_na=False)
    ids=pd.read_parquet(ROOT/'data/extracted/test.parquet',columns=['molecule_id']).molecule_id.astype(str).unique()
    assert list(final.columns)==['molecule_id','smiles'] and final.molecule_id.is_unique
    assert set(final.molecule_id)==set(ids) and final.molecule_id.equals(before.molecule_id)
    assert final.smiles.str.split(';').str.len().between(1,25).all()
    assert all(sorted(a.split(';'))==sorted(b.split(';')) for a,b in zip(before.smiles,final.smiles))
    save('commit_verified.json',dict(verified=True,kernel=KERNEL,version=VERSION,status=s,
         checked_utc=datetime.now(timezone.utc).isoformat(),rows=len(final),mean_candidates=float(final.smiles.str.split(';').str.len().mean()),
         no_op_exact=True,membership_preserved=True,report=report,final_report=final_report,
         visible_scope='original12-query smoke plus8x25 FIORA stress; not full hidden runtime',
         csv_sha256=hashlib.sha256((OUT/'output/submission.csv').read_bytes()).hexdigest()))
    print('COMMIT VERIFIED',json.dumps(report),flush=True)


def submit() -> None:
    if (OUT/'submission_intent.json').exists() or (OUT/'submission_receipt.json').exists():
        raise RuntimeError('submission attempted already; reconcile API before any retry')
    verified=json.loads((OUT/'commit_verified.json').read_text());assert verified['verified']
    assert verified['kernel']==KERNEL and verified['version']==VERSION
    assert json.loads((OUT/'parity.json').read_text())['passed']
    assert json.loads((OUT/'kaggle_parity.json').read_text())['passed']
    assert json.loads((ROOT/'assets/b2_run/fiora_train_v1/confirmation_gate.json').read_text())['passed']
    dataset=json.loads((OUT/'dataset_receipt.json').read_text())
    assert datetime.now(timezone.utc)>=datetime.fromisoformat(dataset['earliest_submit_utc']), 'new dataset must age at least one hour after READY'
    from kaggle_job_gate import assert_kaggle_idle
    a=api();assert_kaggle_idle(a);assert 'COMPLETE' in str(a.kernels_status(KERNEL+'/'+str(VERSION)).status)
    message=(ROOT/'notebooks/kaggle_kernel_fiora/submission-message.txt').read_text().strip()
    recent=a.competition_submissions(COMP,page_size=50)
    assert not any(r.description==message for r in (recent or [])),'matching submission already exists'
    now=datetime.now(timezone.utc)
    intent=dict(kernel=KERNEL,version=VERSION,filename='submission.csv',message=message,
                created_utc=now.isoformat(),authorization='user explicitly requested integration and submission',dataset=dataset)
    save('submission_intent.json',intent)
    response=a.competition_submit_code(file_name='submission.csv',message=message,competition=COMP,kernel=KERNEL,kernel_version=VERSION)
    receipt=dict(intent,ref=response.ref,api_message=response.message,status='accepted; scoring pending',public_score=None,runtime_s=None)
    save('submission_receipt.json',receipt);assert response.ref is not None,response.message
    with (ROOT/'notes/cv_lb.csv').open('a',newline='') as f:
        csv.writer(f,lineterminator='\n').writerow([now.date().isoformat(),response.ref,'FIORA-positive-025',
            '.947527933 (600-identity engine-proxy confirmation)','','',
            message+f' Kernel {KERNEL} v{VERSION}; verified COMPLETE commit, {verified["rows"]} rows; '
            'same-formula fixed-membership postprocessor, epoch29 scratch model, private offline pack aged>=1h after READY. '
            'Component delta+.007870 CI[+.003842,+.012699], not full-stack CV. '
            'Local/T4 exact output parity and offline runtime verified. Scoring pending; hidden runtime unavailable.'])
    print(json.dumps(receipt,indent=2),flush=True)


def wait_submit() -> None:
    """Execute the explicitly authorized one-shot submit when the age gate opens."""
    dataset=json.loads((OUT/'dataset_receipt.json').read_text())
    earliest=datetime.fromisoformat(dataset['earliest_submit_utc'])
    while True:
        remaining=(earliest-datetime.now(timezone.utc)).total_seconds()
        if remaining<=0:break
        print('AGE GATE WAIT',round(remaining),'seconds; verified version',VERSION,flush=True)
        time.sleep(min(30,remaining))
    submit()


def score() -> None:
    receipt=json.loads((OUT/'submission_receipt.json').read_text());a=api()
    rows=a.competition_submissions(COMP,page_size=50)
    row=next(r for r in rows if str(r.ref)==str(receipt['ref']))
    status=str(row.status);public=row.public_score
    receipt.update(status=status,public_score=public,checked_utc=datetime.now(timezone.utc).isoformat(),
                   total_bytes=getattr(row,'total_bytes',None))
    save('submission_receipt.json',receipt)
    if 'COMPLETE' in status and public is not None:
        path=ROOT/'notes/cv_lb.csv'
        with path.open(newline='') as f:ledger=list(csv.reader(f))
        for item in ledger:
            if len(item)>1 and item[1]==str(receipt['ref']):
                item[4]=str(public)
                item[6]=item[6].replace('Scoring pending; hidden runtime unavailable.',
                    f'API COMPLETE: public {public}; hidden runtime unavailable from listing.')
        with path.open('w',newline='') as f:csv.writer(f,lineterminator='\n').writerows(ledger)
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['status','watch','verify','submit','wait_submit','score']);args=p.parse_args()
    globals()[args.stage]()
