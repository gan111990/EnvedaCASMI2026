#!/usr/bin/env python
"""Holdout evaluation for S0 (PIPELINE.md section 1, build order 3-4).

Modes:
  strict  - holdout structures removed from every block. Retrieval MRR is
            expected ~0 here; this mode carries the leak check: an exact
            peak-list match of a held-out spectrum against the index must
            return nothing.
  cross   - holdout removed from timsTOF block A only. Measures "can
            retrieval find a known molecule on the wrong instrument" (the
            250 structures keep their Orbitrap/QTOF library spectra).

Usage: python scripts/eval_holdout.py [--mode strict|cross|both] [--limit N]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.constants import TIMSTOF_PRECURSOR_OFFSET_PPM  # noqa: E402
from casmi.metric import reciprocal_rank  # noqa: E402
from casmi.paths import TRAIN_PARQUET  # noqa: E402
from casmi.retrieval import IndexBlock, QuerySpectrum, retrieve_molecule  # noqa: E402

S0 = ROOT / "weights" / "s0"
KEYS_PATH = ROOT / "weights" / "metric_keys.parquet"


def load_block(name: str, holdout: str) -> IndexBlock:
    """holdout: 'drop' excludes holdout rows as candidates, 'keep' scores them."""
    shift = TIMSTOF_PRECURSOR_OFFSET_PPM if name == "blockA" else 0.0
    block = IndexBlock.load(S0 / name, name, shift_ppm=shift)
    block.exclude_holdout = holdout == "drop"
    return block


def holdout_queries() -> pd.DataFrame:
    keys = pd.read_parquet(KEYS_PATH)
    truth_of = dict(zip(keys["normalized_smiles"], keys["metric_key"]))
    frame = pd.read_parquet(
        TRAIN_PARQUET,
        columns=[
            "ingest_lib",
            "normalized_smiles",
            "adduct",
            "ionization_mode",
            "precursor_mz",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
        filters=[("ingest_lib", "==", "enveda-np-examples")],
    )
    frame = frame.assign(molecule_id=frame["normalized_smiles"].map(truth_of))
    missing = frame["molecule_id"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} holdout rows have no metric key; rebuild metric keys")
    return frame


def leak_check(queries: pd.DataFrame, blocks: list[IndexBlock]) -> list[str]:
    """Exact peak-list matches of held-out spectra against non-holdout rows."""
    problems: list[str] = []
    query_hashes = set()
    for row in queries.itertuples(index=False):
        spec = QuerySpectrum.from_row(row)
        digest = hashlib.md5(np.asarray(spec.mz, np.float32).tobytes()).hexdigest()
        query_hashes.add(digest)
    for block in blocks:
        meta = block.meta
        for row in np.nonzero(meta["holdout"].to_numpy() == 0)[0]:
            lo, hi = int(block.offsets[row]), int(block.offsets[row + 1])
            digest = hashlib.md5(block.mz[lo:hi].tobytes()).hexdigest()
            if digest in query_hashes:
                problems.append(f"{block.name} row {row} exactly matches a held-out spectrum")
                if len(problems) >= 5:
                    return problems
    return problems


def run_mode(mode: str, queries: pd.DataFrame, limit: int | None) -> dict:
    blocks = [
        load_block("blockA", "drop"),
        load_block("blockB", "drop" if mode == "strict" else "keep"),
    ]
    if mode == "strict":
        started = time.time()
        problems = leak_check(queries, blocks)
        print(f"leak check ({time.time() - started:.0f}s): {'CLEAN' if not problems else problems}", flush=True)

    grouped: dict[str, list[QuerySpectrum]] = {}
    for row in queries.itertuples(index=False):
        grouped.setdefault(row.molecule_id, []).append(QuerySpectrum.from_row(row))
    if limit:
        grouped = dict(list(grouped.items())[:limit])

    # slices: does the structure still have spectra in block B (cross mode)?
    b_keys = set(blocks[1].meta["metric_key"]) if len(blocks) > 1 else set()

    hit_lists: list[list[bool]] = []
    slices = {"known_elsewhere": [], "novel_proxy": []}
    started = time.time()
    for i, (true_key, specs) in enumerate(grouped.items(), start=1):
        ranked = retrieve_molecule(specs, blocks, topn=25)
        pred_keys = [key for key, _smiles, _score, _tier in ranked]
        hits = [key == true_key for key in pred_keys]
        hit_lists.append(hits)
        bucket = "known_elsewhere" if true_key in b_keys else "novel_proxy"
        slices[bucket].append(reciprocal_rank(hits))
        if i % 25 == 0 or i == len(grouped):
            rate = i / max(time.time() - started, 1e-9)
            print(f"  {mode} {i}/{len(grouped)} rate={rate:.1f}/s eta={(len(grouped) - i) / max(rate, 1e-9):.0f}s", flush=True)

    def mrr(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "mode": mode,
        "n_structures": len(grouped),
        "mrr": mrr([reciprocal_rank(h) for h in hit_lists]),
        "mrr_known_elsewhere": mrr(slices["known_elsewhere"]),
        "n_known_elsewhere": len(slices["known_elsewhere"]),
        "mrr_novel_proxy": mrr(slices["novel_proxy"]),
        "n_novel_proxy": len(slices["novel_proxy"]),
        "top1": sum(1 for h in hit_lists if h and h[0]) / len(hit_lists) if hit_lists else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["strict", "cross", "both"], default="both")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    queries = holdout_queries()
    print(f"holdout queries: {len(queries)} spectra / {queries['molecule_id'].nunique()} structures", flush=True)

    modes = ["strict", "cross"] if args.mode == "both" else [args.mode]
    results = []
    for mode in modes:
        result = run_mode(mode, queries, args.limit)
        results.append(result)
        print(
            f"[{mode}] MRR={result['mrr']:.4f} top1={result['top1']:.3f} "
            f"known_elsewhere={result['mrr_known_elsewhere']:.4f} (n={result['n_known_elsewhere']}) "
            f"novel_proxy={result['mrr_novel_proxy']:.4f} (n={result['n_novel_proxy']})",
            flush=True,
        )
    out = S0 / "holdout_eval.json"
    pd.Series(results[0] if len(results) == 1 else results).to_json(out, indent=2)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
