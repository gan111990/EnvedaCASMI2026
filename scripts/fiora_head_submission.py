#!/usr/bin/env python
"""Verify the frozen head-only free commit and submit the requested A/B once."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pandas as pd

import fiora_submission as common
from fiora_policy import restrict, contract

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "assets/b2_run/fiora_head_submission"
KERNEL="ravi11dec1990/casmi26-fiora-head-only-025"
VERSION=1
NB=ROOT / "notebooks/kaggle_kernel_fiora_head"
TARGETS={"submission.csv","refresh_run/submission_before_fiora.csv",
         "refresh_run/submission_fiora_full_proposal.csv","refresh_run/fiora_head_report.json",
         "refresh_run/fiora_report.json","refresh_run/fiora_noop.csv",
         "refresh_run/final_layer_report.json"}
common.OUT,common.KERNEL,common.VERSION,common.TARGETS=OUT,KERNEL,VERSION,TARGETS


def save(name,value):
    common.save(name,value)


def verify() -> None:
    a=common.api();status=str(a.kernels_status(KERNEL+"/"+str(VERSION)).status)
    assert "COMPLETE" in status,status
    log,found=common.output(a,download=True);assert TARGETS<=found,TARGETS-found
    assert "FIORA_HEAD_COMMIT_OK" in log and "FIORA_COMMIT_OK" in log and "refresh submission.csv OK:" in log
    base=OUT / "output/refresh_run"
    fiora=json.loads((base / "fiora_report.json").read_text())
    head=json.loads((base / "fiora_head_report.json").read_text())
    final=json.loads((base / "final_layer_report.json").read_text())
    assert fiora["status"]=="applied" and fiora["weight"]==.25 and not fiora["failures"]
    assert fiora["scored"]>0 and fiora["benchmark"]["candidates"]==200
    assert fiora["benchmark"]["projected400x25_seconds"]<1800
    assert final["status"]=="applied" and final["ensemble_rows"]>0
    assert head["arm"]=="fiora_head_only" and head["weight"]==.25 and head["contract"]["passed"]
    before=pd.read_csv(base / "submission_before_fiora.csv",dtype=str,keep_default_na=False)
    proposed=pd.read_csv(base / "submission_fiora_full_proposal.csv",dtype=str,keep_default_na=False)
    actual=pd.read_csv(OUT / "output/submission.csv",dtype=str,keep_default_na=False)
    expected,_=restrict(before,proposed,"fiora_head_only")
    assert expected.equals(actual) and expected.to_csv(index=False)==(OUT / "output/submission.csv").read_text()
    assert (base / "fiora_noop.csv").read_bytes()==(base / "submission_before_fiora.csv").read_bytes()
    assert (base / "submission_before_fiora.csv").read_bytes()==(ROOT / "assets/b2_run/leader_verifier/contract/submission.csv").read_bytes()
    ids=pd.read_parquet(ROOT / "data/extracted/test.parquet",columns=["molecule_id"]).molecule_id.astype(str).unique()
    assert list(actual.columns)==["molecule_id","smiles"] and actual.molecule_id.is_unique
    assert set(actual.molecule_id)==set(ids) and actual.smiles.str.split(";").str.len().between(1,25).all()
    assert json.loads((OUT / "policy_parity.json").read_text())["passed"]
    # Recompute the model locally on the actual T4 input, then the restriction.
    env=dict(os.environ,PYTHONPATH=str(ROOT / "assets/fiora"),MPLCONFIGDIR="/tmp/casmi-mpl")
    with (OUT / "local_parity.log").open("w") as log_file:
        subprocess.run([str(ROOT / ".venv-fiora/bin/python"),str(ROOT / "scripts/fiora_runtime.py"),
                        "--test",str(ROOT / "data/extracted/test.parquet"),
                        "--input",str(base / "submission_before_fiora.csv"),
                        "--output",str(OUT / "local_fiora_proposal.csv"),
                        "--model-dir",str(ROOT / "assets/b2_run/fiora_train_v1"),
                        "--report",str(OUT / "local_fiora_report.json"),"--device","cpu"],
                       env=env,stdout=log_file,stderr=subprocess.STDOUT,check=True)
    local_proposal=pd.read_csv(OUT / "local_fiora_proposal.csv",dtype=str,keep_default_na=False)
    assert local_proposal.equals(proposed),"Local/T4 FIORA proposal differs"
    local,_=restrict(before,local_proposal,"fiora_head_only")
    assert local.to_csv(index=False)==(OUT / "output/submission.csv").read_text()
    local.to_csv(OUT / "local_final.csv",index=False)
    save("commit_verified.json",dict(verified=True,kernel=KERNEL,version=VERSION,status=status,
         checked_utc=datetime.now(timezone.utc).isoformat(),rows=len(actual),
         head=head,fiora=fiora,original_final=final,local_t4_exact=True,no_op_exact=True,
         exact_control_before=True,policy_contract=contract(),
         csv_sha256=hashlib.sha256((OUT / "output/submission.csv").read_bytes()).hexdigest(),
         scope="12-query visible smoke plus new-layer8x25 stress; not hidden runtime"))
    print("HEAD COMMIT VERIFIED",json.dumps(head),flush=True)


def submit() -> None:
    if (OUT / "submission_intent.json").exists() or (OUT / "submission_receipt.json").exists():
        raise RuntimeError("Submission attempted already; reconcile existing receipt, never retry blindly")
    verified=json.loads((OUT / "commit_verified.json").read_text())
    assert verified["verified"] and verified["kernel"]==KERNEL and verified["version"]==VERSION
    assert verified["local_t4_exact"] and verified["exact_control_before"]
    confirmation=json.loads((ROOT / "assets/b2_run/fiora_followup/confirmation_gate.json").read_text())
    assert confirmation["arm"]=="fiora_head_only" and confirmation["identities"]==200
    assert json.loads((ROOT / "assets/b2_run/fiora_followup/exclusion_verified.json").read_text())["passed"]
    # Explicit user request authorizes a disclosed exploratory A/B. A failed
    # local gate must remain visible; do not label it a confirmed improvement.
    description="".join(json.loads((NB / "fiora-head-submit.ipynb").read_text())["cells"][0]["source"])
    assert "exploratory" in description and "no confirmed full-stack gain" in (NB / "submission-message.txt").read_text()
    source=json.loads((NB / "source-receipt.json").read_text())
    assert source["notebook_sha256"]==hashlib.sha256((NB / "fiora-head-submit.ipynb").read_bytes()).hexdigest()
    assert source["selection_sha256"]==hashlib.sha256((ROOT / "assets/b2_run/fiora_followup/selection.json").read_bytes()).hexdigest()
    pack=json.loads((ROOT / "assets/b2_run/fiora_submission/dataset_receipt.json").read_text())
    assert datetime.now(timezone.utc)>=datetime.fromisoformat(pack["earliest_submit_utc"])
    from kaggle_job_gate import assert_kaggle_idle
    a=common.api();assert_kaggle_idle(a);assert "COMPLETE" in str(a.kernels_status(KERNEL+"/"+str(VERSION)).status)
    message=(NB / "submission-message.txt").read_text().strip()
    recent=a.competition_submissions(common.COMP,page_size=50)
    assert not any(r.description==message for r in recent),"Matching submission already exists"
    now=datetime.now(timezone.utc)
    intent=dict(kernel=KERNEL,version=VERSION,filename="submission.csv",message=message,
                created_utc=now.isoformat(),authorization="user requested diagnosis and new submission",confirmation=confirmation)
    save("submission_intent.json",intent)
    response=a.competition_submit_code(file_name="submission.csv",message=message,competition=common.COMP,
                                      kernel=KERNEL,kernel_version=VERSION)
    receipt=dict(intent,ref=response.ref,api_message=response.message,status="accepted; scoring pending",public_score=None,runtime_s=None)
    save("submission_receipt.json",receipt);assert response.ref is not None,response.message
    with (ROOT / "notes/cv_lb.csv").open("a",newline="") as f:
        csv.writer(f,lineterminator="\n").writerow([now.date().isoformat(),response.ref,"FIORA-head-only-025",
            f'{confirmation["mrr"]:.9f} (200-identity late-neural proxy confirmation)',"","",
            message+f' Kernel {KERNEL} v{VERSION}; frozen scratch epoch29, positive[M+H]+, weight0.25. '
            f'Fresh confirmation delta{confirmation["delta"]:+.6f}, CI{confirmation["ci95"]}, gate_passed={confirmation["passed"]}; '
            '30NP/170synthetic, smaller candidate proxy, not full-stack CV. User requested exploratory scoring A/B. '
            'COMPLETE T4 commit; exact pre-FIORA0.473 control, policy membership/relative-order/no-op and local/T4 parity passed. '
            'No new dataset. Scoring pending; hidden runtime unavailable.'])
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["status","watch","verify","submit","score"])
    a=p.parse_args()
    if a.stage in ["status","watch","score"]:getattr(common,a.stage)()
    else:globals()[a.stage]()
