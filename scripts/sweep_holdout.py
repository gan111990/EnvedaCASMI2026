#!/usr/bin/env python
"""B4-lite: one-factor-at-a-time calibration sweep of S0 on the 250-holdout.

Cross mode (holdout kept in blockB) is the meaningful signal — strict mode is
0 by construction. Fits window ppm / blockA ppm shift / cosine tolerance on
OUR anchor instead of inheriting public-LB-tuned constants (RSNA anchor-
calibration lesson). Writes weights/s0/sweep_results.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.metric import reciprocal_rank  # noqa: E402
from casmi.retrieval import IndexBlock, QuerySpectrum, retrieve_molecule  # noqa: E402

S0 = ROOT / "weights" / "s0"

CONFIGS = [
    dict(name="baseline", ppm=10.0, shift=1.54, tol=0.01),
    dict(name="ppm05", ppm=5.0, shift=1.54, tol=0.01),
    dict(name="ppm15", ppm=15.0, shift=1.54, tol=0.01),
    dict(name="ppm20", ppm=20.0, shift=1.54, tol=0.01),
    dict(name="shift0.0", ppm=10.0, shift=0.0, tol=0.01),
    dict(name="shift0.98", ppm=10.0, shift=0.98, tol=0.01),
    dict(name="shift2.0", ppm=10.0, shift=2.0, tol=0.01),
    dict(name="tol0.005", ppm=10.0, shift=1.54, tol=0.005),
    dict(name="tol0.02", ppm=10.0, shift=1.54, tol=0.02),
]


def queries_() -> dict[str, list[QuerySpectrum]]:
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_holdout import holdout_queries

    frame = holdout_queries()
    grouped: dict[str, list[QuerySpectrum]] = {}
    for row in frame.itertuples(index=False):
        grouped.setdefault(row.molecule_id, []).append(QuerySpectrum.from_row(row))
    return grouped


def main() -> None:
    grouped = queries_()
    print(f"{len(grouped)} holdout structures", flush=True)
    results = []
    for cfg in CONFIGS:
        blocks = [
            IndexBlock.load(S0 / "blockA", "blockA", shift_ppm=cfg["shift"]),
            IndexBlock.load(S0 / "blockB", "blockB", shift_ppm=0.0),
        ]
        blocks[0].exclude_holdout = True   # cross mode: holdout dropped from timsTOF
        blocks[1].exclude_holdout = False  # ...kept in the public libraries
        started = time.time()
        rrs, top1 = [], 0
        for true_key, specs in grouped.items():
            ranked = retrieve_molecule(
                specs, blocks, topn=25, window_ppm=cfg["ppm"], tol_da=cfg["tol"]
            )
            hits = [key == true_key for key, _s, _c, _t in ranked]
            rr = reciprocal_rank(hits)
            rrs.append(rr)
            top1 += bool(hits and hits[0])
        row = {
            **cfg,
            "mrr": round(sum(rrs) / len(rrs), 4),
            "top1": round(top1 / len(rrs), 3),
            "seconds": round(time.time() - started, 1),
        }
        results.append(row)
        print(json.dumps(row), flush=True)
    (S0 / "sweep_results.json").write_text(json.dumps(results, indent=2))
    best = max(results, key=lambda r: r["mrr"])
    print(f"\nBEST: {best['name']} mrr={best['mrr']} (baseline "
          f"{results[0]['mrr']})", flush=True)


if __name__ == "__main__":
    main()
