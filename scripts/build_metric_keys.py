#!/usr/bin/env python
"""Metric-key table for every unique train structure (Phase 1 gate).

metric key = InChIKey[:14] of RDKit (pinned 2026.03.3)
TautomerEnumerator().Canonicalize(MolFromSmiles(normalized_smiles)).
The shipped train.inchikey14 skips the tautomer step and is debug-only.

Output: weights/metric_keys.parquet
    normalized_smiles, inchikey14, metric_key, canonical_smiles, status
status: ok | parse_failed | tautomer_failed
Representative canonical_smiles per metric key is the lexicographically
smallest RDKit canonical SMILES of the canonical tautomer.
"""

from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.constants import RDKIT_VERSION  # noqa: E402
from casmi.paths import TRAIN_PARQUET  # noqa: E402

OUT = ROOT / "weights" / "metric_keys.parquet"
CHUNK = 20_000


def canon_one(smiles: str) -> tuple[str, str, str]:
    """(metric_key, canonical_smiles, status) for one input SMILES."""
    from rdkit import Chem
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", "", "parse_failed"
    try:
        canon = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    except Exception:
        canon = mol
        key = Chem.MolToInchiKey(mol)
        if not key:
            return "", "", "tautomer_failed"
        return key[:14], Chem.MolToSmiles(mol), "tautomer_failed"
    key = Chem.MolToInchiKey(canon)
    if not key:
        return "", "", "tautomer_failed"
    return key[:14], Chem.MolToSmiles(canon), "ok"


def main() -> None:
    import rdkit

    if rdkit.__version__ != RDKIT_VERSION:
        print(f"WARNING rdkit {rdkit.__version__} != pinned {RDKIT_VERSION}; keys may differ from the scorer")

    frame = pd.read_parquet(
        TRAIN_PARQUET, columns=["normalized_smiles", "inchikey14"]
    )
    uniq = frame.drop_duplicates("normalized_smiles").reset_index(drop=True)
    print(f"{len(frame)} rows -> {len(uniq)} unique structures", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    parts: list[pd.DataFrame] = []
    done = 0
    with Pool(processes=22) as pool:
        for chunk_start in range(0, len(uniq), CHUNK):
            chunk = uniq.iloc[chunk_start : chunk_start + CHUNK]
            results = pool.map(canon_one, chunk.normalized_smiles.tolist(), chunksize=200)
            part = chunk.assign(
                metric_key=[r[0] for r in results],
                canonical_smiles=[r[1] for r in results],
                status=[r[2] for r in results],
            )
            parts.append(part)
            done += len(part)
            rate = done / max(time.time() - started, 1e-9)
            eta = (len(uniq) - done) / max(rate, 1e-9)
            print(f"{done}/{len(uniq)} rate={rate:.0f}/s eta={eta:.0f}s", flush=True)
            frame_out = pd.concat(parts, ignore_index=True)
            frame_out.to_parquet(OUT, index=False)  # rewrite is the checkpoint

    out = pd.concat(parts, ignore_index=True)
    # Complete per-SMILES mapping: every unique normalized_smiles keeps its row.
    # canonical_smiles is the representative (smallest ok-status canonical tautomer)
    # of the structure's metric key, broadcast to all SMILES that share the key,
    # so the index emits one stable SMILES per key while no train row is lost.
    out["_rank"] = out.status.map({"ok": 0, "tautomer_failed": 1, "parse_failed": 2})
    reps = (
        out.sort_values(["metric_key", "_rank", "canonical_smiles"])
        .drop_duplicates("metric_key")
        .set_index("metric_key")["canonical_smiles"]
    )
    out["canonical_smiles"] = out["metric_key"].map(reps)
    out = out.drop(columns=["_rank"]).reset_index(drop=True)
    out.to_parquet(OUT, index=False)

    n_keys = out["metric_key"].nunique()
    n_collapsed = len(out) - n_keys - int((out.status == "parse_failed").sum())
    print(
        f"wrote {OUT}: {len(out)} structures -> {n_keys} metric keys "
        f"({n_collapsed} tautomer collapses), "
        f"parse_failed={int((out.status=='parse_failed').sum())} "
        f"tautomer_failed={int((out.status=='tautomer_failed').sum())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
