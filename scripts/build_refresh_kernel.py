#!/usr/bin/env python
"""Build an attributed, source-pinned public-base refresh with an early fallback."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "notes/public_kernels/refresh_20261106/flexonafft"
SOURCE_SHA = "ae4e0b21909396444d271fd4f1ae8a92c2682e349529b28cb59f79b973d63cf7"
OUT = ROOT / "notebooks/kaggle_kernel_refresh"

DESCRIPTION = """# CASMI26 — public-base refresh, source-pinned reproduction

This tests the current public recipe against our previously scored 0.465 fork.
It reproduces flexonafft's `casmi26-closing-the-evidence-gap`, with its embedded
public engine stack, fragment leader check, neural-tail consensus, document
priors, and v1 + long-schedule spectrum models. All original attribution and
recipe cells follow below. No new score is claimed.

Only operations are adapted: the recipe works in a fresh subdirectory, and a
complete submission is written in the first code cell and copied after valid
stage checkpoints. Ranking code and weights are unchanged. The archived source
SHA-256 is ae4e0b21909396444d271fd4f1ae8a92c2682e349529b28cb59f79b973d63cf7.

No training or internet calls run. The scoring rerun computes from the test file
it receives. The upstream visible commit runs a 12-molecule smoke subset; that
commit verifies infrastructure, not the full hidden-test runtime or accuracy.
"""

BOOTSTRAP = """from pathlib import Path as _RefreshPath
import pandas as _refresh_pd
import shutil as _refresh_shutil

_refresh_comp = next(p for p in (
    _RefreshPath('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
    _RefreshPath('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra'),
    _RefreshPath('/kaggle/input/enveda-casmi26-molecule-id-mass-spectra'))
    if (p / 'test.parquet').exists())
_refresh_ids = _refresh_pd.read_parquet(_refresh_comp / 'test.parquet',
                                      columns=['molecule_id']).molecule_id.astype(str).unique().tolist()
_refresh_output = _RefreshPath('/kaggle/working/submission.csv')
_refresh_internal = _RefreshPath('/kaggle/working/refresh_run/submission.csv')
_refresh_internal.parent.mkdir(parents=True, exist_ok=True)
# The pinned recipe writes simulator work under absolute /kaggle/working
# paths but its final health audit reads those same paths relatively.
for _refresh_name in ('ice_work', 'gl_work'):
    _refresh_link = _refresh_internal.parent / _refresh_name
    if not _refresh_link.exists() and not _refresh_link.is_symlink():
        _refresh_link.symlink_to(_RefreshPath('/kaggle/working') / _refresh_name,
                                target_is_directory=True)
_refresh_pd.DataFrame({'molecule_id': _refresh_ids, 'smiles': ['CCO'] * len(_refresh_ids)}).to_csv(
    _refresh_output, index=False)
print('complete fallback written:', len(_refresh_ids), 'ids')

def _refresh_checkpoint(final=False):
    if not _refresh_internal.exists():
        if final:
            raise RuntimeError('recipe did not write a submission')
        return
    frame = _refresh_pd.read_csv(_refresh_internal, dtype=str)
    valid = (set(frame.columns) == {'molecule_id', 'smiles'}
             and len(frame) == len(_refresh_ids) and frame.molecule_id.is_unique
             and set(frame.molecule_id) == set(_refresh_ids)
             and not frame.isna().any().any()
             and frame.smiles.str.split(';').str.len().between(1, 25).all()
             and frame.smiles.str.len().gt(0).all())
    if not valid:
        if final:
            raise RuntimeError('recipe output does not match incoming test ids/schema')
        print('intermediate file not yet complete; previous checkpoint retained')
        return
    _refresh_shutil.copy2(_refresh_internal, _refresh_output)
    if final:
        print('refresh submission.csv OK:', len(frame), 'rows; mean candidates',
              frame.smiles.str.split(';').str.len().mean())
"""


def cell(source: str, kind: str = "code") -> dict:
    d = dict(cell_type=kind, metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        d.update(execution_count=None, outputs=[])
    return d


def main():
    access = json.loads((ROOT / "assets/b2_run/public_refresh/dependency_access.json").read_text())
    assert len(access) == 8 and all(x["accessible"] for x in access)
    source = SOURCE / "casmi26-closing-the-evidence-gap.ipynb"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE_SHA
    nb = json.loads(source.read_text())
    original = copy.deepcopy(nb["cells"])
    anchor = "ROOT = Path('/kaggle/working'); ROOT.mkdir(parents=True, exist_ok=True); os.chdir(ROOT)"
    replacement = "ROOT = Path('/kaggle/working/refresh_run'); ROOT.mkdir(parents=True, exist_ok=True); os.chdir(ROOT)"
    assert sum("".join(c["source"]).count(anchor) for c in original) == 1
    result = [cell(DESCRIPTION, "markdown"), cell(BOOTSTRAP)]
    for c in original:
        c = copy.deepcopy(c)
        s = "".join(c["source"])
        c["source"] = s.replace(anchor, replacement).splitlines(keepends=True)
        if c["cell_type"] == "code":
            c["execution_count"], c["outputs"] = None, []
        result.append(c)
        if c["cell_type"] == "code":
            result.append(cell("_refresh_checkpoint()\n"))
    result.append(cell("_refresh_checkpoint(final=True)\n"))
    nb["cells"] = result
    meta = json.loads((SOURCE / "kernel-metadata.json").read_text())
    meta.pop("id_no", None)
    meta.update(id="ravi11dec1990/casmi26-evidence-gap-refresh", title="CASMI26 Evidence Gap Refresh",
                code_file="refresh-submit.ipynb", is_private=True, enable_internet=False)
    OUT.mkdir(exist_ok=True)
    (OUT / meta["code_file"]).write_text(json.dumps(nb, indent=1))
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (OUT / "source-receipt.json").write_text(json.dumps(dict(source=str(source.relative_to(ROOT)),
        sha256=SOURCE_SHA, adaptations=["first-cell fallback", "isolated ROOT",
            "simulator work-directory links", "valid stage checkpoint copy"]), indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
