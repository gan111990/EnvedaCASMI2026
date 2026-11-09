#!/usr/bin/env python
"""B1: extend the v2 candidate pool with COCONUT + ChEBI/bio structures.

Recomputes fingerprints in OUR pool's bit space (chem.raw_fingerprint ->
fp[fp_bits]) with the pinned RDKit, canonicalizes keys the metric way
(tautomer-canonical InChIKey14 - verified == pool key space on all 250/251
holdout structures), dedups against the existing pool, and writes a new
sorted pool: pool_v2_meta.parquet + pool_v2_fp.npy + fp_bits.npy (copy).

Run: .venv-gpu/bin/python scripts/b1_extend_pool.py
Output: assets/pool_v2/ (repo-relative)
"""

import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT / "assets" / "code_v3models" / "code"))

ROOT = Path(__file__).resolve().parents[1]
POOL = ROOT / "assets" / "pool_v1"
B1 = ROOT / "assets" / "b1_sources"
OUT = ROOT / "assets" / "pool_v2"
OUT.mkdir(parents=True, exist_ok=True)

FP_BITS = np.load(POOL / "fp_bits.npy")
WORKERS = 22
CHUNK = 5000


def canon_one(smiles: str):
    """(metric_key, canonical_smiles, formula, mass, fp_packed) or None."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from casmi import chem

    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        canon = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        key = Chem.MolToInchiKey(canon)
        if not key:
            return None
        props = chem.mol_props(Chem.MolToSmiles(canon))
        if props is None:
            return None
        formula, mass = props[0], props[1]
        raw = chem.raw_fingerprint(smiles)
        if raw is None:
            return None
        packed = np.packbits(raw[FP_BITS])
        return key[:14], Chem.MolToSmiles(canon), formula, float(mass), packed
    except Exception:
        return None


def main() -> None:
    existing = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key", "smiles", "mass", "formula"])
    known = set(existing.key.values)
    print(f"existing pool: {len(existing):,} structures", flush=True)

    new_smiles = []
    with open(B1 / "coco_meta.pkl", "rb") as f:
        coco = pickle.load(f)
    coco_smiles = [str(s) for s in coco["smiles"]]
    print(f"COCONUT smiles: {len(coco_smiles):,}", flush=True)
    new_smiles.extend(("coco", s) for s in coco_smiles)

    bio = pd.read_parquet(B1 / "bio_structures.parquet", columns=["smiles"])
    print(f"bio/ChEBI smiles: {len(bio):,}", flush=True)
    new_smiles.extend(("bio", s) for s in bio.smiles.astype(str).tolist())

    seen_str = set()
    todo = []
    for src, s in new_smiles:
        if s in seen_str:
            continue
        seen_str.add(s)
        todo.append((src, s))
    print(f"unique new smiles to fingerprint: {len(todo):,}", flush=True)

    started = time.time()
    parts = []
    done = 0
    with Pool(WORKERS) as pool:
        for chunk_start in range(0, len(todo), CHUNK):
            chunk = todo[chunk_start : chunk_start + CHUNK]
            results = pool.map(canon_one, [s for _src, s in chunk], chunksize=100)
            rows = [
                (src, r[0], r[1], r[2], r[3], r[4])
                for (src, _s), r in zip(chunk, results)
                if r is not None and r[0] not in known
            ]
            # first-wins dedup by key inside the chunk batch
            keys = set()
            kept = []
            for row in rows:
                if row[1] in keys:
                    continue
                keys.add(row[1])
                known.add(row[1])
                kept.append(row)
            parts.append(kept)
            done += len(chunk)
            rate = done / max(time.time() - started, 1e-9)
            print(f"{done}/{len(todo)} rate={rate:.0f}/s eta={(len(todo) - done) / max(rate, 1e-9) / 60:.1f}min "
                  f"kept_so_far={sum(len(p) for p in parts):,}", flush=True)

    src_col, key_col, smi_col, formula_col, mass_col, fp_col = [], [], [], [], [], []
    for part in parts:
        for src, k, smi, f, m, fp in part:
            src_col.append(src)
            key_col.append(k)
            smi_col.append(smi)
            formula_col.append(f)
            mass_col.append(m)
            fp_col.append(fp)

    new_df = pd.DataFrame(dict(src=src_col, key=key_col, smiles=smi_col,
                               formula=formula_col, mass=mass_col))
    print(f"new structures kept (parse + dedup vs pool): {len(new_df):,}", flush=True)

    merged = pd.concat([
        existing.assign(src="train"),
        new_df,
    ], ignore_index=True)
    order = np.argsort(merged.mass.values, kind="stable")
    merged = merged.iloc[order].reset_index(drop=True)

    rowbytes = (len(FP_BITS) + 7) // 8
    fp_new_packed = np.zeros((len(fp_col), rowbytes), dtype=np.uint8)
    for i, fp in enumerate(fp_col):
        fp_new_packed[i] = fp
    # existing pool fp rows in ORIGINAL order, then remap to merged order
    old_fp = np.load(POOL / "pool_fp.npy", mmap_mode="r")
    n_old = len(existing)
    assert old_fp.shape == (n_old, rowbytes), old_fp.shape
    all_fp = np.zeros((len(merged), rowbytes), dtype=np.uint8)
    pos_of_old = np.empty(n_old, dtype=np.int64)
    pos_of_new = np.empty(len(new_df), dtype=np.int64)
    # merged order: positions where src=='train' correspond to old rows in original order
    is_old = (merged.src.values == "train")
    pos_of_old = np.where(is_old)[0]          # ascending, aligned with old row order (stable sort)
    pos_of_new = np.where(~is_old)[0]
    all_fp[pos_of_old] = np.asarray(old_fp)
    all_fp[pos_of_new] = fp_new_packed

    merged[["key", "smiles", "mass", "formula", "src"]].to_parquet(OUT / "pool_meta.parquet", index=False)
    np.save(OUT / "pool_fp.npy", all_fp)
    np.save(OUT / "fp_bits.npy", FP_BITS)
    print(f"wrote {OUT}: rows={len(merged):,} (old {n_old:,} + new {len(new_df):,}), "
          f"pool_fp {all_fp.nbytes / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
