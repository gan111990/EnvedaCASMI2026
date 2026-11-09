#!/usr/bin/env python
"""Build a conservative frozen-model FIORA head-only transfer experiment."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from build_refresh_kernel import cell
from build_fiora_kernel import BASE_SHA

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "notebooks/kaggle_kernel_fiora_head"
ART=ROOT / "assets/b2_run/fiora_head_submission"
KERNEL="ravi11dec1990/casmi26-fiora-head-only-025"


def main() -> None:
    source=ROOT / "notebooks/kaggle_kernel_fiora/fiora-submit.ipynb"
    parent_receipt=json.loads((ROOT / "assets/b2_run/fiora_submission/push_receipt.json").read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==parent_receipt["notebook_sha256"]
    base=ROOT / "notebooks/kaggle_kernel_refresh/refresh-submit.ipynb"
    assert hashlib.sha256(base.read_bytes()).hexdigest()==BASE_SHA
    selection=json.loads((ROOT / "assets/b2_run/fiora_followup/selection.json").read_text())
    assert selection["arm"]=="fiora_head_only" and selection["weight"]==.25
    diagnosis=json.loads((ROOT / "assets/b2_run/fiora_diagnosis/diagnosis.json").read_text())
    dev=next(x for x in diagnosis["arms"] if x["arm"]=="fiora_head_only")
    confirmation_path=ROOT / "assets/b2_run/fiora_followup/confirmation_gate.json"
    confirmation=json.loads(confirmation_path.read_text()) if confirmation_path.exists() else None
    confirm_text=(f"Fresh scoped confirmation: {json.dumps(confirmation,sort_keys=True)}.\n"
                  if confirmation else "Fresh scoped confirmation is logged separately before scoring submission; its results cannot change this frozen policy. No confirmation gain is claimed here.\n")
    description=f"""# CASMI26 — FIORA head-only, preserve the existing tail order

This is an exploratory transfer A/B against `casmi26-evidence-gap-refresh` v2,
public0.473 (ref58046593). Our full FIORA0.25 postprocessor v3 scored0.472
(ref58099256). This candidate tests whether removing FIORA tail reordering
retains useful head corrections. No new leaderboard gain is claimed.

The complete original two-engine/library/analog/FPNet, gated PubChem, ICEBERG,
GLACIER, fragment checks, v1 and long `final_model.pt` neural models, document
priors and final-tail weight0.75 run unchanged. Original attribution follows.
The same scratch FIORA `best_state.pt`, epoch29, SHA256
cfbdee59c95ed18dcebc47f8fd9c5bef001c241bd3fb39cf32e16454379379b9,
proposes same-formula ranking using -log(position)+0.25*z(strict20ppm sqrt
cosine) on supported positive[M+H]+ single-energy endpoint views.

Only its proposed rank1 can move: move that structure to the front of the
original final list, preserving the original relative order of every other
candidate. If the proposed leader is unchanged, output is exactly the control.
Membership stays fixed. Unsupported inputs or a scoring exception retain the
control. No model retraining, weight sweep or candidate expansion is used.

Diagnosis on1000 previously opened, FIORA-training-scaffold-excluded identities
gives head-only delta{dev['delta']:+.6f}, descriptive95%CI{dev['descriptive_ci']},
NP delta0, six heads fixed/two broken across2198 smaller-proxy cases. These
are development results, not independent evidence of a full-stack gain.
{confirm_text}
The proxy omits several actual upstream candidate/physical/outsider stages;
the public candidate-ranker's training overlap remains unknown. The fresh
panel has only30 NP identities and170 synthetic identities, so NP power is low.
The user requested diagnosis and a new submission; this is an exploratory test,
not a claimed gate-passing deployment. Keep0.473 as the scored control.

FIORA authors' MIT code is pinned to BAMeScience/fiora commit
e19ef82c9a6cb9dbac92bce23e914008f1aeb44e. The existing private offline pack
casmi26-fiora-positive-v1 v1 contains the state, inference/training recipe and
dependency wheels; no new dataset upload or training occurs here.

The scoring rerun can replace test.parquet: every answer is computed from the
incoming file, with no visible-ID caches. Internet is disabled. A complete
submission.csv is written in the first code cell and after valid stage
checkpoints. The visible commit is a12-query smoke plus25-candidate FIORA
stress, not a full hidden-runtime measurement. Original v3 scoring machinery
and its input/fallback guards are retained before the head-only restriction.
"""
    nb=json.loads(source.read_text()); original=copy.deepcopy(nb["cells"])
    nb["cells"][0]=cell(description,"markdown")
    policy=(ROOT / "scripts/fiora_policy.py").read_text()
    addition=f"""# Frozen head-only restriction: preserve all other relative order.
_head_policy_scope = {{}}
exec(compile({policy!r}, 'fiora_policy.py', 'exec'), _head_policy_scope)
_head_contract = _head_policy_scope['contract']()
assert _head_contract['passed'] and _head_contract['no_op_exact']
_head_before = pd.read_csv(_fiora_before, dtype=str, keep_default_na=False)
_head_proposed = pd.read_csv(ROOT/'submission.csv', dtype=str, keep_default_na=False)
shutil.copy2(ROOT/'submission.csv', ROOT/'submission_fiora_full_proposal.csv')
_head_output, HEAD_REPORT = _head_policy_scope['restrict'](_head_before, _head_proposed, 'fiora_head_only')
HEAD_REPORT.update(weight=.25, state_sha256=FIORA_REPORT['state_sha256'], contract=_head_contract)
_head_tmp = ROOT/'submission.head.tmp'
_head_output.to_csv(_head_tmp,index=False)
_head_tmp.replace(ROOT/'submission.csv')
(ROOT/'fiora_head_report.json').write_text(json.dumps(HEAD_REPORT,indent=2))
print('FIORA_HEAD_COMMIT_OK',json.dumps(HEAD_REPORT),flush=True)
"""
    s="".join(nb["cells"][-1]["source"])
    anchor="_refresh_checkpoint(final=True)\n"
    assert s.count(anchor)==1
    nb["cells"][-1]=cell(s.replace(anchor,addition+anchor))
    assert nb["cells"][1:-1]==original[1:-1]
    for i,c in enumerate(nb["cells"]):
        if c["cell_type"]=="code":compile("".join(c["source"]),f"cell{i}","exec")
    meta=json.loads((ROOT / "notebooks/kaggle_kernel_fiora/kernel-metadata.json").read_text())
    meta.pop("id_no",None)
    meta.update(id=KERNEL,title="CASMI26 FIORA Head Only 025",code_file="fiora-head-submit.ipynb")
    assert not meta["enable_internet"] and meta["enable_gpu"] and meta["is_private"]
    OUT.mkdir(parents=True,exist_ok=True);ART.mkdir(parents=True,exist_ok=True)
    (OUT/meta["code_file"]).write_text(json.dumps(nb,indent=1))
    assert (OUT/meta["code_file"]).stat().st_size<1000000
    message="FIORA head-only0.25 exploratory A/B vs0.473 refresh: same frozen model as0.472 full-FIORA, preserve all other candidate order; no confirmed full-stack gain."
    (OUT/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))
    (OUT/"submission-message.txt").write_text(message+"\n")
    receipt=dict(kernel=KERNEL,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 base_sha256=BASE_SHA,policy_sha256=hashlib.sha256(policy.encode()).hexdigest(),
                 notebook_sha256=hashlib.sha256((OUT/meta['code_file']).read_bytes()).hexdigest(),
                 selection_sha256=hashlib.sha256((ROOT/'assets/b2_run/fiora_followup/selection.json').read_bytes()).hexdigest(),
                 development=dev,confirmation=confirmation,arm=selection["arm"],datasets_unchanged=True)
    (OUT/"source-receipt.json").write_text(json.dumps(receipt,indent=2))
    print("Built",KERNEL,(OUT/meta['code_file']).stat().st_size,"bytes",flush=True)


if __name__=="__main__":main()
