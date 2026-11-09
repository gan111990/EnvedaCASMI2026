#!/usr/bin/env python
"""Pad the fork's frozen candidate lists with our S0 tail (metric-key deduped).

MRR@25 math: appending distinct candidates after the existing list never lowers
the score (misses cost nothing) and converts some wrong-top-1 molecules into
1/rank points. Their 0.465 lists are median-1 candidate, so the headroom is
maximal. Their order is preserved 1:1; our tail is ordered by S0 cosine with
tol_da=0.005 (holdout-sweep winner, MRR 0.9217 vs 0.9133 at 0.01).

Inputs: the fork kernel output dir (baseline_submission.csv + frozen evidence)
        and weights/s0. Output: padded_submission.csv + padding_report.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.constants import TIMSTOF_PRECURSOR_OFFSET_PPM  # noqa: E402
from casmi.paths import TEST_PARQUET  # noqa: E402
from casmi.retrieval import IndexBlock, QuerySpectrum, retrieve_molecule, rows_to_queries  # noqa: E402

S0 = ROOT / "weights" / "s0"
TOL_DA = 0.005  # holdout sweep winner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fork-out", type=Path, default=Path("/tmp/fork_out"))
    parser.add_argument("--out", type=Path, default=ROOT / "padded_submission.csv")
    args = parser.parse_args()

    frozen = pd.read_csv(args.fork_out / "baseline_submission.csv", dtype=str, keep_default_na=False)
    frozen_keys = pd.read_parquet(args.fork_out / "frozen_candidate_evidence.parquet")
    key_of = {}
    for row in frozen_keys.itertuples(index=False):
        key_of[(row.molecule_id, row.smiles)] = row.metric_key

    blocks = [
        IndexBlock.load(S0 / "blockA", "blockA", shift_ppm=TIMSTOF_PRECURSOR_OFFSET_PPM),
        IndexBlock.load(S0 / "blockB", "blockB", shift_ppm=0.0),
    ]
    for b in blocks:
        b.exclude_holdout = False

    frame = pd.read_parquet(
        TEST_PARQUET,
        columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
    grouped = rows_to_queries(frame)

    rows, report = [], []
    started = time.time()
    for i, (mid, base_text) in enumerate(frozen.itertuples(index=False), start=1):
        base = base_text.split(";")
        base_set = set(base)
        base_keys = {key_of.get((mid, s)) for s in base}
        specs = grouped[mid]
        tail = []
        for key, smiles, _score, _tier in retrieve_molecule(specs, blocks, topn=200, tol_da=TOL_DA):
            if smiles in base_set or key in base_keys:
                continue
            base_set.add(smiles)
            base_keys.add(key)
            tail.append(smiles)
            if len(base) + len(tail) >= 25:
                break
        padded = (base + tail)[:25]
        rows.append((mid, ";".join(padded)))
        report.append(
            dict(molecule_id=mid, base_count=len(base), tail_added=len(padded) - len(base),
                 final_count=len(padded))
        )
        if i % 100 == 0 or i == len(frozen):
            print(f"{i}/{len(frozen)} rate={i / max(time.time() - started, 1e-9):.1f}/s", flush=True)

    out = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    out.to_csv(args.out, index=False)
    rep = pd.DataFrame(report)
    summary = dict(
        rows=len(out),
        base_mean=round(rep.base_count.mean(), 2),
        tail_mean=round(rep.tail_added.mean(), 2),
        full25=int((rep.final_count == 25).sum()),
        unchanged=int((rep.tail_added == 0).sum()),
        tol_da=TOL_DA,
    )
    (args.out.parent / "padding_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
