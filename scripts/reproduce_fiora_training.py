#!/usr/bin/env python
"""Reconstruct frozen training inputs using official table row IDs, then fit.

The pack includes no competition spectra/SMILES. Supply the original official
train.parquet and the unpacked offline pack. Training requires a local CUDA box.
Install the training dependencies from the original FIORA project first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--train",type=Path,required=True)
    p.add_argument("--pack",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--prepare-only",action="store_true"); a = p.parse_args()
    sys.path[:0] = [str(a.pack/'code'),str(a.pack/'training_recipe')]
    import fiora_train as recipe
    recipe.OUT = a.output; a.output.mkdir(parents=True,exist_ok=True)
    manifest = pd.read_csv(a.pack/'training_recipe/frozen_rows.csv').set_index('row_id')
    chunks,offset = [],0
    cols = ['normalized_smiles','ms2_mzs','ms2_normalized_intensities','precursor_mz','adduct','ionization_mode','instrument_type','collision_energy_ev']
    assert pq.ParquetFile(a.train).metadata.num_rows == 2539608
    for batch in pq.ParquetFile(a.train).iter_batches(batch_size=16384,columns=cols):
        rid = np.arange(offset,offset+len(batch)); offset+=len(batch)
        mask = np.isin(rid,manifest.index.to_numpy())
        if mask.any():
            b = batch.filter(mask).to_pandas();b['row_id']=rid[mask];chunks.append(b)
    q = pd.concat(chunks,ignore_index=True).merge(manifest.reset_index(),on='row_id',validate='one_to_one')
    assert len(q)==len(manifest)
    # Opaque frozen group IDs reproduce identity-balanced weights without
    # requiring a published list of competition structures or prior experiments.
    q['key']=q.group_id.astype(str)
    q.to_parquet(a.output/'queries.parquet',index=False)
    ids=q[['key','split','cohort']].drop_duplicates('key');ids.to_parquet(a.output/'identities.parquet',index=False)
    design=json.loads((a.pack/'model/design.json').read_text())
    design['identities_sha256']=hashlib.sha256((a.output/'identities.parquet').read_bytes()).hexdigest()
    (a.output/'design.json').write_text(json.dumps(design,indent=2))
    recipe.model_params=lambda:json.loads((a.pack/'model/best_params.json').read_text())
    if not a.prepare_only:
        recipe.cache();recipe.train()
    print('Frozen row reconstruction complete:',len(q),'spectra',len(ids),'identity groups')


if __name__=='__main__': main()
