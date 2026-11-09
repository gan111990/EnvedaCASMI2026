#!/usr/bin/env python
"""Build shadow/active transfer commits from the exact scored .473 source."""
from __future__ import annotations

import argparse
import ast
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import zipfile

from build_refresh_kernel import cell

ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/'assets/b2_run/engine_residual_confirmation_v1'
BASE=ROOT/'notebooks/kaggle_kernel_refresh'
OUT=ROOT/'notebooks/kaggle_kernel_engine_residual'
ART=MODEL/'transfer_submission'
KERNEL='ravi11dec1990/casmi26-engine-residual-192'
BASE_SHA='6fb0a41186848235558c04ee6fda034b15ee358213b1a2c4737807a1ecb6f4e1'


def build(active: bool) -> None:
    assert json.loads((MODEL/'confirmation_gate.json').read_text())['passed']
    assert json.loads((MODEL/'production_prior_probe/transfer_gate.json').read_text())['passed']
    if active:
        checked=json.loads((ART/'shadow_verified.json').read_text())
        assert checked['verified'] and checked['exact_original_control'] and checked['real_input_local_t4_order_exact']
        assert json.loads((ART/'runtime_contract.json').read_text())['full60_candidate_metadata_tail_exact']
    source=BASE/'refresh-submit.ipynb';assert hashlib.sha256(source.read_bytes()).hexdigest()==BASE_SHA
    nb=json.loads(source.read_text());original=copy.deepcopy(nb['cells'])
    index=next(i for i,c in enumerate(nb['cells']) if 'FROZEN_B64 =' in ''.join(c['source']))
    text=''.join(nb['cells'][index]['source']);tree=ast.parse(text)
    values={}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in ['FROZEN_B64','FROZEN_SHA256']:
                    values[target.id]=ast.literal_eval(node.value)
    raw=base64.b64decode(values['FROZEN_B64']);assert hashlib.sha256(raw).hexdigest()==values['FROZEN_SHA256']
    frozen=json.loads(raw);body=''.join(frozen['cells'][39]['source'])
    anchor='    BASE[mid] = (smis, keys, lib_max, scs, forms)'
    assert body.count(anchor)==1
    files={'engine_residual_runtime.py':(ROOT/'scripts/engine_residual_runtime.py').read_bytes(),
        'control192.txt':(MODEL/'control192.txt').read_bytes(),'prior.npy':(MODEL/'prior.npy').read_bytes(),
        'schema.json':json.dumps(json.loads((MODEL/'feature_schema.json').read_text())['common']).encode()}
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for n,data in files.items():z.writestr(n,data)
    blob=base64.b64encode(buf.getvalue()).decode()
    setup=f'''# Fixed local residual model; no fitting/network/query encoder.
import base64 as _erb64, io as _erio, zipfile as _erzip
_erfolder=Path('/kaggle/working/engine_residual_model');_erfolder.mkdir(exist_ok=True)
with _erzip.ZipFile(_erio.BytesIO(_erb64.b64decode({blob!r}))) as _erz:
    assert set(_erz.namelist())=={set(files)!r}
    _erz.extractall(_erfolder)
_ermanifest={dict((n,hashlib.sha256(v).hexdigest()) for n,v in files.items())!r}
assert all(sha256(str(_erfolder/n))==h for n,h in _ermanifest.items())
sys.path.insert(0,str(_erfolder))
from engine_residual_runtime import EngineResidual
_er_layer=EngineResidual(_erfolder,FEATURES,np.load(find('pool_lsid.npy')),np.load(find('pool_lpmid.npy')),active={active!r})
'''
    frozen['cells'][39]['source']=(setup+body.replace(anchor,
        "    _er_original=(smis,keys,lib_max,scs,forms)\n"
        "    if len(smis):\n"
        "        smis,keys,lib_max,scs,forms=_er_layer.correct(mid,sub,C,X,score,_er_original)\n"+anchor)).splitlines(keepends=True)
    new=json.dumps(frozen,separators=(',',':')).encode();newsha=hashlib.sha256(new).hexdigest()
    encoded=base64.b64encode(new).decode()
    # Replace only literal assignments; retain all runner/orchestration modules.
    for key,value in [('FROZEN_B64',encoded),('FROZEN_SHA256',newsha)]:
        node=next(x for x in ast.parse(text).body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id==key for t in x.targets))
        lines=text.splitlines(keepends=True);lines[node.lineno-1:node.end_lineno]=[f'{key} = {value!r}\n'];text=''.join(lines)
    nb['cells'][index]['source']=text.splitlines(keepends=True)
    mode='ACTIVE transfer A/B' if active else 'SHADOW audit, incumbent unchanged'
    description=f'''# CASMI26 — frozen engine residual192, {mode}

Control: casmi26-evidence-gap-refresh v2, public0.473, ref58046593.
This adds a locally trained192-tree LightGBM residual within Engine1 top25
incumbent-formula slots, before the original simulator/engine/neural stages.
Its predicted order is transferred to the original same-formula score grid,
preserving the score multiset/scale so later simulator fusion receives the
new ranking evidence. This integration is a transfer experiment, not full-stack CV.
All original models, pool, popularity ordering, later stages and final tail.75
remain in place. No new candidates; slots26+ are preserved. Unsupported/query
or candidate errors retain the incumbent. Active={active}.

Model SHA56b0e26a8c20a974cb0fc6f6d328382b50208ecdc80b751c0b1d5f21b6dbd7c9.
Trained locally on1500 previously opened identities, selected192trees on400
development identities; confirmation600 key/scaffold disjoint. Component
MRR+.016833,95[+.007836,+.026574]. Audit found the proxy compressed already-log
popularity arrays; unchanged-model diagnostic with production-prior convention
still gives+.016472,95[+.007043,+.026341]. That diagnostic reuses opened600;
neither is full-stack CV or a hidden-score estimate. Core engine/fpnet/pool
hashes match, but actual full1 weights, fe_v4 score, library cache and later
stages differ: transfer remains unmeasured. No new score claimed.

The104 inputs include engine evidence, baseline-position/popularity and a
static Morgan-bit prior. The new layer runs neither the DreaMS encoder nor
its fingerprint head; the original FPNet models remain unchanged.
The production baseline keeps its original single-log prior; trained feature
transforms stay frozen. Compact actual feature matrices/proposals are exported
for local/T4 parity. Shadow mode must reproduce saved0.473 control exactly.

No training/network calls. Hidden rerun receives a replacement test.parquet;
all received IDs are computed, with first-code-cell complete fallback and
complete checkpoints. Existing eight aged datasets only; model/code inline.
Visible commit is the inherited12-query smoke, not hidden accuracy/runtime.
Original source attribution follows.
'''
    nb['cells'][0]=cell(description,'markdown')
    nb['cells'].append(cell(f'''import json as _erj
_er_path=Path('/kaggle/working/engine_residual_evidence/report.json')
_er_report=(_erj.loads(_er_path.read_text()) if _er_path.exists() else
            {{'active':{active!r},'queries':0,'eligible':0,'failures':[],'status':'no engine candidates; incumbent retained'}})
assert _er_report['active']=={active!r}
if not IS_RERUN:
    assert _er_path.exists() and _er_report['queries']>0 and _er_report['eligible']>0 and not _er_report['failures'],_er_report
assert NEURAL_OK and LONG_OK
assert FINAL_REPORT.get('status')=='applied'
_refresh_checkpoint(final=True)
print('ENGINE_RESIDUAL_COMMIT_OK',_erj.dumps(_er_report),flush=True)
'''))
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec')
    assert all(nb['cells'][i]==original[i] for i in range(1,len(original)) if i!=index)
    meta=json.loads((BASE/'kernel-metadata.json').read_text())
    meta.update(id=KERNEL,title='CASMI26 Engine Residual 192',code_file='engine-residual-submit.ipynb')
    OUT.mkdir(exist_ok=True);ART.mkdir(exist_ok=True)
    path=OUT/meta['code_file'];path.write_text(json.dumps(nb,indent=1))
    assert path.stat().st_size<1000000,path.stat().st_size
    (OUT/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    receipt=dict(active=active,base_sha256=BASE_SHA,frozen_original_sha256=values['FROZEN_SHA256'],
        frozen_modified_sha256=newsha,notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        modified_original_cell39_only=True,all_other_root_cells_exact=True,new_datasets=[],inline_model_files={n:hashlib.sha256(v).hexdigest() for n,v in files.items()})
    (OUT/'source-receipt.json').write_text(json.dumps(receipt,indent=2))
    (ART/('active_source_receipt.json' if active else 'shadow_source_receipt.json')).write_text(json.dumps(receipt,indent=2))
    message='Engine residual192 transfer A/B on scored0.473 refresh; Engine1 same-formula top25 correction, other stages unchanged. Component confirmation only, full-stack gain unmeasured.'
    (OUT/'submission-message.txt').write_text(message+'\n')
    print('BUILT',mode,'bytes',path.stat().st_size,'inline pack',len(buf.getvalue()),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--active',action='store_true');a=p.parse_args();build(a.active)
