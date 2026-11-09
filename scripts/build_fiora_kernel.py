#!/usr/bin/env python
"""Build a source-pinned FIORA transfer kernel with a private offline pack."""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pandas as pd

from build_refresh_kernel import cell

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/kaggle_kernel_refresh"
BASE_SHA = "6fb0a41186848235558c04ee6fda034b15ee358213b1a2c4737807a1ecb6f4e1"
MODEL = ROOT / "assets/b2_run/fiora_train_v1"
ART = ROOT / "assets/b2_run/fiora_submission"
OUT = ROOT / "notebooks/kaggle_kernel_fiora"
KERNEL = "ravi11dec1990/casmi26-fiora-positive-025"
CLAIM = "FIORA transfer A/B: frozen scratch positive model, same-formula weight0.25 after scored0.473 refresh; models/pool/priors unchanged. Component confirmation delta+0.007870, not full-stack CV."
DESCRIPTION = """# CASMI26 — trained FIORA positive-mode scoring, transfer A/B

This tests one additional candidate-spectrum scoring model on top of
`ravi11dec1990/casmi26-evidence-gap-refresh` v2, public0.473 (ref58046593).
The original two-engine/library/analog/FPNet rankers, gated PubChem, ICEBERG,
GLACIER, fragment leader check, v1+long final_model.pt neural scorers, document
priors and final tail weight0.75 are unchanged. Original attribution follows.

After the original final candidate list, our locally trained FIORA model
`best_state.pt` (epoch29; SHA256
cfbdee59c95ed18dcebc47f8fd9c5bef001c241bd3fb39cf32e16454379379b9)
predicts positive [M+H]+ spectra at supported single energies. Strict20ppm
one-to-one sqrt cosine is averaged over at most two endpoint-energy views.
Only candidates sharing the incumbent's formula compete for their existing
positions: -log(original position)+0.25*z(FIORA score). Candidate membership
stays fixed. Unsupported/no-usable inputs or a candidate-scoring error retain
the full original answer. The FIORA layer can change rank1.

The model was trained from random initialization locally on official competition
train data: frozen10k identities (8k tims,2k public proxy), 9,919 with usable
labels, 30epochs, best epoch29 by development KL. Train/dev/confirmation metric
identities and scaffolds are disjoint. Fixed0.25 integration passed600-identity
engine-only confirmation: MRR0.939658->0.947528, delta+0.007870,
95%[+0.003842,+0.012699], NP+0.011407, synthetic+0.004333, six leaders fixed,
none broken. This is a smaller query-excluded candidate proxy, not full-stack
CV or a hidden-test score prediction; public ranker training overlap is unknown.
No new score is claimed. FIORA authors' MIT code is pinned to
BAMeScience/fiora commit e19ef82c9a6cb9dbac92bce23e914008f1aeb44e.
 The private offline pack includes the inference code, local training recipe/design,
state-only checkpoint, licensing and pure-Python offline dependency wheels.

There is no training or network access in this notebook. The hidden scoring
rerun may replace test.parquet: every answer is computed from the file received,
without visible-ID prediction caches in the new layer. A complete valid
submission.csv is written before heavy work; all later checkpoints retain every
incoming ID. Existing base checkpoints survive a later FIORA failure. The
inherited visible run is a12-query smoke; an additional25-candidate FIORA
stress benchmark checks the new layer's T4 runtime, not complete hidden runtime.
All eight existing input datasets are retained. The new private
`ravi11dec1990/casmi26-fiora-positive-v1` supplies only the offline model/code
pack. It must age at least one hour after processing before scoring submission.
"""


def bundle() -> tuple[bytes, dict]:
    files = {}
    source = ROOT / "assets/fiora/fiora"
    for p in sorted(source.rglob("*.py")):
        files[str(Path("code/fiora") / p.relative_to(source))] = p.read_bytes()
    files["LICENSE-FIORA"] = (ROOT / "assets/fiora/LICENSE").read_bytes()
    files["code/fiora_runtime.py"] = (ROOT / "scripts/fiora_runtime.py").read_bytes()
    for name in ["best_state.pt","best_params.json","model_card.json","design.json","training_complete.json","confirmation_gate.json"]:
        files["model/"+name] = (MODEL / name).read_bytes()
    for name in ["fiora_train.py","fiora_rank.py","fiora_confirmation.py","reproduce_fiora_training.py"]:
        files["training_recipe/"+name] = (ROOT / "scripts" / name).read_bytes()
    q = pd.read_parquet(MODEL / "queries.parquet",columns=["row_id","key","split","cohort","ce","instrument"])
    q["group_id"] = q.key.map({k:i for i,k in enumerate(sorted(q.key.unique()))})
    files["training_recipe/frozen_rows.csv"] = q.drop(columns="key").to_csv(index=False).encode()
    for p in sorted((ART / "wheels").glob("*.whl")):
        files["wheels/"+p.name] = p.read_bytes()
    assert len([n for n in files if n.endswith(".whl")]) == 3
    manifest = {name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
    files["manifest.json"] = json.dumps(manifest,indent=2).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items(): z.writestr(name,data)
    return buf.getvalue(),manifest


def main() -> None:
    source = BASE / "refresh-submit.ipynb"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == BASE_SHA
    assert json.loads((MODEL / "confirmation_gate.json").read_text())["passed"]
    if (ART / "offline_pack.zip").exists():
        payload = (ART / "offline_pack.zip").read_bytes()
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            manifest = json.loads(z.read("manifest.json"))
            assert manifest["code/fiora_runtime.py"] == hashlib.sha256((ROOT/"scripts/fiora_runtime.py").read_bytes()).hexdigest()
    else:
        payload,manifest = bundle()
    digest = hashlib.sha256(payload).hexdigest()
    nb = json.loads(source.read_text()); original = copy.deepcopy(nb["cells"])
    nb["cells"][0] = cell(DESCRIPTION,"markdown")
    setup = f"""# Private offline pack, no network.
import hashlib as _fhash, zipfile as _fzip
_fiora_pack = Path('/kaggle/working/fiora_pack')
_fiora_pack.mkdir(exist_ok=True)
_fiora_mount = next(p for p in (INPUT/'datasets/ravi11dec1990/casmi26-fiora-positive-v1',
                               INPUT/'casmi26-fiora-positive-v1') if p.exists())
if (_fiora_mount/'model/best_state.pt').exists():
    shutil.copytree(_fiora_mount,_fiora_pack,dirs_exist_ok=True)
else:
    _fiora_zip = _fiora_mount/'fiora_pack.zip'
    assert _fhash.sha256(_fiora_zip.read_bytes()).hexdigest() == {digest!r}
    with _fzip.ZipFile(_fiora_zip) as _z:
        assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in _z.namelist())
        _z.extractall(_fiora_pack)
_fiora_manifest = json.loads((_fiora_pack / 'manifest.json').read_text())
assert all(_fhash.sha256((_fiora_pack/n).read_bytes()).hexdigest()==h for n,h in _fiora_manifest.items())
_fiora_vendor = _fiora_pack / 'vendor'
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--target',str(_fiora_vendor),
               *map(str,sorted((_fiora_pack/'wheels').glob('*.whl')))],check=True)
_fiora_env = dict(os.environ, PYTHONPATH=str(_fiora_vendor)+os.pathsep+str(_fiora_pack/'code'))
_fiora_before = ROOT / 'submission_before_fiora.csv'
shutil.copy2(ROOT/'submission.csv',_fiora_before)
_fiora_common = [sys.executable,str(_fiora_pack/'code/fiora_runtime.py'),'--test',str(COMP/'test.parquet'),
                 '--input',str(_fiora_before),'--model-dir',str(_fiora_pack/'model')]
subprocess.run(_fiora_common+['--output',str(ROOT/'fiora_noop.csv'),'--report',str(ROOT/'fiora_noop_report.json'),
                            '--weight','0'],env=_fiora_env,check=True)
assert (ROOT/'fiora_noop.csv').read_bytes()==_fiora_before.read_bytes(), 'FIORA no-op differs'
subprocess.run(_fiora_common+['--output',str(ROOT/'submission.csv'),'--report',str(ROOT/'fiora_report.json'),
                            '--weight','0.25',*(['--benchmark'] if not IS_RERUN else [])],env=_fiora_env,check=True)
FIORA_REPORT = json.loads((ROOT/'fiora_report.json').read_text())
assert FIORA_REPORT['status']=='applied' and FIORA_REPORT['weight']==.25
if not IS_RERUN:
    assert not FIORA_REPORT['failures'], FIORA_REPORT
    assert FIORA_REPORT['scored']>0, 'commit did not exercise FIORA'
    assert FIORA_REPORT['benchmark']['candidates']==200
    assert FIORA_REPORT['benchmark']['projected400x25_seconds']<1800
assert NEURAL_OK and LONG_OK, 'both original neural models required'
assert FINAL_REPORT.get('status')=='applied', FINAL_REPORT
_refresh_checkpoint(final=True)
print('FIORA_COMMIT_OK',json.dumps(FIORA_REPORT),flush=True)
"""
    nb["cells"].append(cell(setup))
    assert nb["cells"][1:len(original)] == original[1:]
    for i,c in enumerate(nb["cells"]):
        if c["cell_type"] == "code": compile("".join(c["source"]),f"cell_{i}","exec")
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    meta['dataset_sources'].append('ravi11dec1990/casmi26-fiora-positive-v1')
    meta.update(id=KERNEL,title="CASMI26 FIORA Positive 025",code_file="fiora-submit.ipynb")
    remote_meta = ART/'remote/kernel-metadata.json'
    if remote_meta.exists():
        remote = json.loads(remote_meta.read_text())
        assert remote['id'] == KERNEL
        meta['id_no'] = remote['id_no']
    OUT.mkdir(exist_ok=True); ART.mkdir(exist_ok=True)
    (OUT / "fiora-submit.ipynb").write_text(json.dumps(nb,indent=1))
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta,indent=2))
    (OUT / "submission-message.txt").write_text(CLAIM+"\n")
    (ART / "offline_pack.zip").write_bytes(payload)
    (OUT / "source-receipt.json").write_text(json.dumps(dict(base_sha256=BASE_SHA,all_inherited_code_exact=True,
        runtime_sha256=manifest["code/fiora_runtime.py"],pack_sha256=digest,pack_bytes=len(payload),
        model_state_sha256=manifest["model/best_state.pt"],new_datasets=['ravi11dec1990/casmi26-fiora-positive-v1'],claim=CLAIM),indent=2))
    print("BUILT",OUT,"external offline pack",len(payload),"bytes; inherited code exact")


if __name__ == "__main__": main()
