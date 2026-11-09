#!/usr/bin/env python
"""Verify shadow/active T4 transfer and submit the active version at most once."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import requests

# Set bounded requests before importing the SDK (which authenticates on import).
_send=requests.sessions.Session.send
def _bounded(self,request,**kw):
    if kw.get('timeout') is None:kw['timeout']=(15,90)
    return _send(self,request,**kw)
requests.sessions.Session.send=_bounded

from kaggle.api.kaggle_api_extended import KaggleApi,ApiListKernelSessionOutputRequest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from engine_residual_runtime import EngineResidual

MODEL=ROOT/'assets/b2_run/engine_residual_confirmation_v1'
OUT=MODEL/'transfer_submission'
NB=ROOT/'notebooks/kaggle_kernel_engine_residual'
KERNEL='ravi11dec1990/casmi26-engine-residual-192'
COMP='enveda-CASMI26-molecule-id-mass-spectra'


def save(name,value):
    OUT.mkdir(exist_ok=True);p=OUT/name;tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,default=str));tmp.replace(p)


def api():
    a=KaggleApi();a.authenticate();return a


def fetch(version,download=False,a=None):
    a=api() if a is None else a
    status=str(a.kernels_status(KERNEL+'/'+str(version)).status)
    save(f'status_v{version}.json',dict(status=status,kernel=KERNEL,version=version,checked_utc=datetime.now(timezone.utc).isoformat()))
    print('KAGGLE',version,status,flush=True)
    req=ApiListKernelSessionOutputRequest();req.user_name,req.kernel_slug=KERNEL.split('/')
    req.version_label=a._kernel_version_label(str(version));req.page_size=200
    log='';found=set()
    for _ in range(25 if download else 1):
        with a.build_kaggle_client() as client:r=client.kernels.kernels_api_client.list_kernel_session_output(req)
        if r.log:
            log=''.join(x.get('data','') for x in json.loads(r.log));(OUT/f'commit_v{version}.log').write_text(log)
        if download:
            for f in r.files:
                if f.file_name.startswith('engine_residual_evidence/') or f.file_name in ['submission.csv','refresh_run/final_layer_report.json']:
                    assert '..' not in Path(f.file_name).parts and not Path(f.file_name).is_absolute()
                    path=OUT/f'output_v{version}'/f.file_name;path.parent.mkdir(parents=True,exist_ok=True)
                    if path.exists() and path.stat().st_size:
                        found.add(f.file_name);continue
                    for attempt in range(3):
                        try:
                            response=requests.get(f.url,timeout=(15,90));response.raise_for_status()
                            tmp=path.with_suffix(path.suffix+'.download');tmp.write_bytes(response.content);tmp.replace(path)
                            found.add(f.file_name)
                            print('DOWNLOADED',f.file_name,flush=True);break
                        except requests.RequestException as exc:
                            print('ARTIFACT RETRY',f.file_name,attempt+1,type(exc).__name__,flush=True)
                            if attempt==2:raise RuntimeError('Artifact download failed: '+f.file_name) from None
                            time.sleep(2)
        if not download or not r.next_page_token:break
        req.page_token=r.next_page_token
    print('\n'.join(line[:350] for line in log.splitlines()[-5:]),flush=True)
    return status,log,found


def verify(version,active):
    status,log,found=fetch(version,download=True)
    assert 'COMPLETE' in status,status
    assert 'ENGINE_RESIDUAL_COMMIT_OK' in log and 'refresh submission.csv OK:' in log
    output=OUT/f'output_v{version}';evidence=output/'engine_residual_evidence'
    report=json.loads((evidence/'report.json').read_text())
    assert report['active']==active and report['queries']>0 and report['eligible']>0 and not report['failures']
    assert report['model_sha256']==hashlib.sha256((MODEL/'control192.txt').read_bytes()).hexdigest()
    final=json.loads((output/'refresh_run/final_layer_report.json').read_text());assert final['status']=='applied'
    # Same model and schema, using exported REAL Kaggle inputs, no local engine
    # proxy, query caches or hosted inference.
    subprocess.run([str(ROOT/'.venv-dreams/bin/python'),str(ROOT/'scripts/verify_engine_residual_evidence.py'),str(version)],check=True)
    parity=json.loads((OUT/f'local_t4_parity_v{version}.json').read_text());assert parity['passed']
    maximum=parity['max_abs']
    frame=pd.read_csv(output/'submission.csv',dtype=str,keep_default_na=False)
    ids=pd.read_parquet(ROOT/'data/extracted/test.parquet',columns=['molecule_id']).molecule_id.astype(str).unique()
    assert list(frame.columns)==['molecule_id','smiles'] and frame.molecule_id.is_unique and set(frame.molecule_id)==set(ids)
    assert frame.smiles.str.split(';').str.len().between(1,25).all()
    if not active:
        reference=ROOT/'assets/b2_run/leader_verifier/contract/submission.csv'
        assert (output/'submission.csv').read_bytes()==reference.read_bytes(),'shadow differs from original scored .473 control'
    else:
        assert json.loads((OUT/'shadow_verified.json').read_text())['verified']
    result=dict(verified=True,kernel=KERNEL,version=version,active=active,status=status,rows=len(frame),
        real_input_local_t4_max_abs=maximum,real_input_local_t4_order_exact=True,score_multiset_and_tail_preserved=True,
        exact_original_control=not active,report=report,final_report=final,
        csv_sha256=hashlib.sha256((output/'submission.csv').read_bytes()).hexdigest(),
        scope='Inherited12-query visible smoke and portable-model real-feature parity; not hidden accuracy or full runtime')
    save('active_verified.json' if active else 'shadow_verified.json',result)
    print('TRANSFER VERIFIED',json.dumps(result),flush=True)


def submit(version):
    from kaggle_job_gate import assert_kaggle_idle
    if (OUT/'submission_intent.json').exists() or (OUT/'submission_receipt.json').exists():raise RuntimeError('Already attempted; reconcile API before retry')
    verified=json.loads((OUT/'active_verified.json').read_text());assert verified['verified'] and verified['version']==version and verified['active']
    assert json.loads((OUT/'shadow_verified.json').read_text())['exact_original_control']
    assert json.loads((MODEL/'confirmation_gate.json').read_text())['passed']
    assert json.loads((MODEL/'production_prior_probe/transfer_gate.json').read_text())['passed']
    assert json.loads((OUT/'dataset_age_gate.json').read_text())['passed'],'Input dataset age gate not verified'
    source=json.loads((NB/'source-receipt.json').read_text());assert source['active'] and not source['new_datasets']
    assert source['notebook_sha256']==hashlib.sha256((NB/'engine-residual-submit.ipynb').read_bytes()).hexdigest()
    a=api();assert_kaggle_idle(a);assert 'COMPLETE' in str(a.kernels_status(KERNEL+'/'+str(version)).status)
    message=(NB/'submission-message.txt').read_text().strip()
    recent=a.competition_submissions(COMP,page_size=50)
    assert not any(r.description==message for r in recent),'Matching submission exists'
    now=datetime.now(timezone.utc)
    intent=dict(kernel=KERNEL,version=version,message=message,filename='submission.csv',created_utc=now.isoformat(),
        authorization='User approved confirmation, conditional full-pipeline transfer/T4 validation and single scoring A/B',
        source=source)
    save('submission_intent.json',intent)
    response=a.competition_submit_code(file_name='submission.csv',message=message,competition=COMP,kernel=KERNEL,kernel_version=version)
    receipt=dict(intent,ref=response.ref,api_message=response.message,status='accepted; scoring pending',public_score=None,runtime_s=None)
    save('submission_receipt.json',receipt);save('submission_api_acceptance.json',receipt);assert response.ref is not None
    with (ROOT/'notes/cv_lb.csv').open('a',newline='') as stream:
        csv.writer(stream,lineterminator='\n').writerow([now.date().isoformat(),response.ref,'engine-residual192-transfer',
            '.918364532 (600-identity compressed-prior proxy; native-prior diagnostic .913760587)','','',
            message+' Confirmation delta+.016833 CI[+.007836,+.026574]; native-prior opened-panel diagnostic delta+.016472 CI[+.007043,+.026341]. '
            'Actual full1/fe_v4/clean-cache source transfer unmeasured; production score-grid projection, core code/pool hashes match. '
            f'Shadow exact .473 control; active COMPLETE v{version}, local/T4 real-feature/order parity, score-multiset/tail/no-op checks pass. '
            'No new dataset. Scoring pending; hidden runtime unavailable.'])
    print('SUBMITTED ONCE',json.dumps(receipt),flush=True)


def score():
    receipt=json.loads((OUT/'submission_receipt.json').read_text());ref=int(receipt['ref']);a=api()
    rows=a.competition_submissions(COMP,page_size=100);row=next(x for x in rows if int(x.ref)==ref)
    r=dict(ref=ref,status=str(row.status),public_score=row.public_score,total_bytes=getattr(row,'total_bytes',None),
        checked_utc=datetime.now(timezone.utc).isoformat(),runtime_s=None)
    save('score.json',r);print(json.dumps(r),flush=True)
    receipt.update(r);save('submission_receipt.json',receipt)
    if 'COMPLETE' in str(row.status) and row.public_score is not None and str(row.public_score).strip()!='':
        path=ROOT/'notes/cv_lb.csv'
        with path.open(newline='') as stream:ledger=list(csv.reader(stream))
        for x in ledger[1:]:
            if x[1]==str(ref):x[4]=str(row.public_score)
        with path.open('w',newline='') as stream:csv.writer(stream,lineterminator='\n').writerows(ledger)


def watch(version):
    a=api()
    for _ in range(160):
        try:
            status,_,_=fetch(version,a=a)
            if any(word in status for word in ['COMPLETE','ERROR','CANCEL']):
                save(f'terminal_v{version}.json',dict(version=version,status=status));return
        except Exception as exc:
            print('READ-ONLY STATUS RETRY',type(exc).__name__,str(exc)[:200],flush=True)
        time.sleep(45)
    raise TimeoutError('T4 watcher timed out; inspect current status before acting')


def age():
    a=api();now=datetime.now(timezone.utc);rows=[]
    refs=json.loads((NB/'kernel-metadata.json').read_text())['dataset_sources']
    for ref in refs:
        owner,slug=ref.split('/')
        found=a.dataset_list(search=slug,user=owner) or []
        d=next(x for x in found if x and x.ref.lower()==ref.lower())
        updated=d.last_updated
        if updated.tzinfo is None:updated=updated.replace(tzinfo=timezone.utc)
        seconds=(now-updated).total_seconds()
        rows.append(dict(dataset=ref,latest_version=d.current_version_number,last_updated_utc=updated.isoformat(),age_seconds=seconds))
        print('DATASET AGE',ref,round(seconds/3600,1),'hours',flush=True)
    save('dataset_age_gate.json',dict(passed=all(r['age_seconds']>=3600 for r in rows),checked_utc=now.isoformat(),datasets=rows,
        reasoning='Latest visible dataset versions aged>=1h after active kernel push; mounted versions cannot be newer than these. No new dataset uploaded.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['status','watch','age','verify-shadow','verify-active','submit','score']);p.add_argument('--version',type=int,default=1);a=p.parse_args()
    if a.stage=='status':fetch(a.version)
    elif a.stage=='watch':watch(a.version)
    elif a.stage=='age':age()
    elif a.stage=='verify-shadow':verify(a.version,False)
    elif a.stage=='verify-active':verify(a.version,True)
    elif a.stage=='submit':submit(a.version)
    else:score()
