#!/usr/bin/env python
"""Build a source-pinned Alex reproduction with per-layer evidence, no refit."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from build_refresh_kernel import BOOTSTRAP, cell

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/b2_run/public_review_20261109/alexchilton"
OUT = ROOT / "notebooks/kaggle_kernel_alex"
SHA = "5ca30854be8f92e84a1510996ba71504537b849d3e7e2e77fd7c50ae2c1bf69c"

DESCRIPTION = """# CASMI26 — Alex external-library reproduction and layer audit

Reference reproduction of Alex Chilton's public .484-titled recipe, compared
with our scored refresh v2 control (.473). Neither .484 reproduction nor a new
gain is claimed. Original author attribution and recipe follow below.

Runs the pinned public engine stack (FPNet, library/analog/generated candidates,
GLACIER/ICEBERG and PubChem), v1 spectrum-candidate final_model.pt, original
consensus/document priors, embedded Roman LightGBM isomer model, mass rules,
and Alex's external measured-spectrum promotion at cosine .80. No additional
private neural checkpoint is attached. Model auto-discovery is reported.

Changes are operational: smoke rather than dummy commit, isolated work folder,
early complete fallback, per-stage snapshots, source/error/hit counters and
final metric-identity diagnostics. Original scoring formulas and thresholds
stay fixed. No training or network runs. The scoring rerun may replace
test.parquet; computation uses the received file, never a visible-ID cache.
A complete submission.csv is written in the first code cell and checkpointed.

This bounded reproduction establishes an auditable reference for our own
candidate-coverage and timsTOF-scoring research. A successful visible smoke
proves execution, not hidden accuracy or full-scale runtime. No scoring slot
is automatically authorized or spent by this free commit.
"""

AUDIT_SETUP = '''import json as _alex_json
import hashlib as _alex_hash
_alex_audit_dir = _RefreshPath('/kaggle/working/alex_audit')
_alex_audit_dir.mkdir(exist_ok=True)
_alex_stages = []
def _alex_snapshot(name):
    _refresh_checkpoint()
    if not _refresh_internal.exists():
        return
    frame = _refresh_pd.read_csv(_refresh_internal, dtype=str, keep_default_na=False)
    assert set(frame.molecule_id) == set(_refresh_ids)
    path = _alex_audit_dir / (name + '.csv')
    frame.to_csv(path, index=False)
    rec = dict(stage=name, rows=len(frame), sha256=_alex_hash.sha256(path.read_bytes()).hexdigest())
    if _alex_stages:
        previous = _refresh_pd.read_csv(_alex_audit_dir / (_alex_stages[-1]['stage'] + '.csv'), dtype=str).set_index('molecule_id').smiles
        now = frame.set_index('molecule_id').smiles.reindex(previous.index)
        rec.update(changed_rows=int((previous != now).sum()), changed_heads=int((previous.str.split(';').str[0] != now.str.split(';').str[0]).sum()))
    _alex_stages.append(rec)
    (_alex_audit_dir / 'stages.json').write_text(_alex_json.dumps(_alex_stages, indent=2))
'''

FINAL = '''_refresh_checkpoint(final=True)
assert PIPELINE_DONE and NEURAL_OK and CONSENSUS_OK and OUTSIDERS_OK
assert MERGE_REPORT['status'] == 'applied', MERGE_REPORT
assert MASS_REPORT['status'] not in ('off in this preset',), MASS_REPORT
assert RR8_REPORT['status'] == 'ran' and not RR8_REPORT.get('failed'), RR8_REPORT
assert _alex_extlib_report['source_a_references'] > 0 and _alex_extlib_report['source_b_references'] > 0
assert not _alex_extlib_report['source_errors'] and not _alex_extlib_report['query_errors'], _alex_extlib_report
from rdkit import Chem as _alex_Chem, rdBase as _alex_rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize as _alex_standard
assert _alex_rdBase.rdkitVersion == '2026.03.3', _alex_rdBase.rdkitVersion
_alex_enum = _alex_standard.TautomerEnumerator()
_alex_keys = {}
_alex_final = _refresh_pd.read_csv(_refresh_output, dtype=str, keep_default_na=False)
_alex_duplicates = []
_alex_invalid = []
for _mid, _joined in zip(_alex_final.molecule_id, _alex_final.smiles):
    _ks = []
    for _s in _joined.split(';'):
        if _s not in _alex_keys:
            _m = _alex_Chem.MolFromSmiles(_s)
            _alex_keys[_s] = _alex_Chem.MolToInchiKey(_alex_enum.Canonicalize(_m))[:14] if _m is not None else None
        _k = _alex_keys[_s]
        if not _k:
            _alex_invalid.append(dict(molecule_id=_mid, smiles=_s))
        _ks.append(_k)
    if len(set(_ks)) != len(_ks):
        _alex_duplicates.append(dict(molecule_id=_mid, keys=_ks))
_alex_health = dict(status='complete', pipeline=bool(PIPELINE_DONE), neural=bool(NEURAL_OK),
    outsiders=bool(OUTSIDERS_OK), consensus=bool(CONSENSUS_OK), rows=len(_alex_final),
    merge=MERGE_REPORT, mass=MASS_REPORT, mass_lead=MASS_LEAD_REPORT, isomer=RR8_REPORT,
    extlib=_alex_extlib_report, metric_duplicate_rows=_alex_duplicates, invalid_smiles=_alex_invalid,
    public_bundle=str(PUB_BUNDLE), selected_bundle=str(OURS_BUNDLE),
    private_checkpoint_found=str(PUB_BUNDLE) != str(OURS_BUNDLE),
    visible_smoke_only=not IS_RERUN,
    interpretation='Execution and stage attribution only; no ranking gain or hidden runtime established')
(_alex_audit_dir / 'health.json').write_text(_alex_json.dumps(_alex_health, indent=2, default=str))
assert not _alex_invalid, _alex_invalid[:3]
print('ALEX_REPRODUCTION_COMPLETE', _alex_json.dumps(_alex_health, default=str))
'''


def replace_once(source: str, old: str, new: str) -> str:
    assert source.count(old) == 1, old[:100]
    return source.replace(old, new)


def instrument_external(source: str) -> str:
    """Counters/traces only: preserve every threshold and ranking operation."""
    patches = [
        ("    refs = []  #", "    _source_errors, _query_errors, _hit_records = [], [], []\n    _a_count = 0\n    refs = []  #"),
        ("    # Check Source B:", "    _a_count = len(refs)\n    # Check Source B:"),
        ("print(f'[apex-extlib] Source A loading error: {e}')", "print(f'[apex-extlib] Source A loading error: {e}')\n            _source_errors.append(dict(source='A', error=repr(e)))"),
        ("print(f'[apex-extlib] Source B loading error: {e}')", "print(f'[apex-extlib] Source B loading error: {e}')\n            _source_errors.append(dict(source='B', error=repr(e)))"),
        ("                hits_count += 1", "                hits_count += 1\n                _hit_records.append(dict(molecule_id=mid, cosine=float(best_cos), matched_peaks=int(best_k), smiles=match_smi, old_leader=smis[0] if smis else None))"),
        ("        except Exception as exc:\n            new_smis = smis", "        except Exception as exc:\n            _query_errors.append(dict(molecule_id=mid, error=repr(exc)))\n            new_smis = smis"),
        ("    audit = dict(molecules=len(sub), hits=hits_count, promoted=promoted_count, elapsed_s=elapsed)", "    audit = dict(molecules=len(sub), hits=hits_count, promoted=promoted_count, elapsed_s=elapsed, source_a_references=_a_count, source_b_references=len(refs)-_a_count, source_errors=_source_errors, query_errors=_query_errors, hit_records=_hit_records)\n    global _alex_extlib_report\n    _alex_extlib_report = audit"),
        ("    _apex_extlib_overlay()", "    _apex_extlib_overlay(work=str(ROOT))"),
    ]
    for old, new in patches:
        source = replace_once(source, old, new)
    return source


def main() -> None:
    path = SOURCE / "casmi26-lb-0-484-peaks-to-structures-extlib.ipynb"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    access = json.loads((SOURCE.parent / 'alex_dependency_access.json').read_text())
    assert len(access) == 11 and all(x['accessible'] for x in access)
    notebook = json.loads(path.read_text())
    original = copy.deepcopy(notebook['cells'])
    bootstrap = BOOTSTRAP.replace('refresh_run', 'alex_run')
    result = [cell(DESCRIPTION, 'markdown'), cell(bootstrap + '\n' + AUDIT_SETUP)]
    changes = []
    snapshots = {15: 'neural_consensus', 21: 'document_merge', 23: 'mass_isomer', 24: 'external_library'}
    for i, source_cell in enumerate(original):
        current = copy.deepcopy(source_cell)
        source = ''.join(current['source'])
        if i == 5:
            source = replace_once(source, "COMMIT_MODE = 'fast'", "COMMIT_MODE = 'smoke'")
        if i == 6:
            source = replace_once(source, "ROOT = Path('/kaggle/working');", "ROOT = Path('/kaggle/working/alex_run');")
        if i == 24:
            source = instrument_external(source)
        if source != ''.join(source_cell['source']):
            changes.append(i)
        current['source'] = source.splitlines(keepends=True)
        if current['cell_type'] == 'code':
            current.update(execution_count=None, outputs=[])
            compile(source, f'upstream_cell_{i}', 'exec')
        result.append(current)
        if i in snapshots:
            result.append(cell(f"_alex_snapshot('{snapshots[i]}')\n"))
        elif current['cell_type'] == 'code':
            result.append(cell('_refresh_checkpoint()\n'))
    assert changes == [5, 6, 24], changes
    result.append(cell(FINAL))
    notebook['cells'] = result
    # Inherited notebook kaggle datasource metadata is stale; authoritative
    # dependencies are the pulled sidecar with eleven public named datasets.
    notebook.get('metadata', {}).pop('kaggle', None)
    meta = json.loads((SOURCE / 'kernel-metadata.json').read_text())
    meta.pop('id_no', None)
    meta.update(id='ravi11dec1990/casmi26-alex-extlib-reference-audit',
                title='CASMI26 Alex ExtLib Reference Audit', code_file='alex-submit.ipynb',
                is_private=True, enable_gpu=True, enable_internet=False)
    OUT.mkdir(exist_ok=True)
    target = OUT / meta['code_file']
    target.write_text(json.dumps(notebook, indent=1))
    assert target.stat().st_size < 1_000_000, target.stat().st_size
    (OUT / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    receipt = dict(source=str(path.relative_to(ROOT)), source_sha256=SHA,
                   notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                   changed_upstream_cells=changes, new_datasets=[],
                   ranking_parameters_unchanged=True, smoke_not_full_runtime=True,
                   scoring_submission_authorized=False)
    (OUT / 'source-receipt.json').write_text(json.dumps(receipt, indent=2))
    compile(bootstrap + '\n' + AUDIT_SETUP, 'bootstrap', 'exec')
    compile(FINAL, 'final', 'exec')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
