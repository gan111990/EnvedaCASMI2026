#!/usr/bin/env python
"""S0 inference on test.parquet -> submission.csv (PIPELINE.md section 5).

Holdout rows stay in the index: they are legal candidates for the hidden
test, which shares no molecules with the 250-structure holdout.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.constants import TIMSTOF_PRECURSOR_OFFSET_PPM  # noqa: E402
from casmi.paths import TEST_PARQUET  # noqa: E402
from casmi.retrieval import IndexBlock, retrieve_molecule, rows_to_queries  # noqa: E402
from casmi.submit import submission_frame  # noqa: E402

S0 = ROOT / "weights" / "s0"
PLACEHOLDER = "CCO"


def load_blocks(index_dir: Path) -> list[IndexBlock]:
    # Holdout rows are legal candidates for the hidden test: it shares no
    # molecules with the 250-structure holdout.
    blocks = [
        IndexBlock.load(index_dir / "blockA", "blockA", shift_ppm=TIMSTOF_PRECURSOR_OFFSET_PPM),
        IndexBlock.load(index_dir / "blockB", "blockB", shift_ppm=0.0),
    ]
    for block in blocks:
        block.exclude_holdout = False
    return blocks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "submission.csv")
    parser.add_argument("--index-dir", type=Path, default=S0)
    args = parser.parse_args()

    started = time.time()
    blocks = load_blocks(args.index_dir)
    print(f"index loaded in {time.time() - started:.0f}s", flush=True)

    frame = pd.read_parquet(
        TEST_PARQUET,
        columns=["molecule_id", "adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
    grouped = rows_to_queries(frame)
    print(f"queries: {len(frame)} spectra / {len(grouped)} molecules", flush=True)

    rows: list[tuple[str, list[str]]] = []
    placeholders = 0
    full_lists = 0
    started = time.time()
    for i, (molecule_id, specs) in enumerate(grouped.items(), start=1):
        ranked = retrieve_molecule(specs, blocks, topn=25)
        candidates = [smiles for _key, smiles, _score, _tier in ranked]
        if not candidates:
            candidates = [PLACEHOLDER]
            placeholders += 1
        if len(candidates) >= 25:
            full_lists += 1
        rows.append((molecule_id, candidates))
        if i % 50 == 0 or i == len(grouped):
            rate = i / max(time.time() - started, 1e-9)
            print(f"  {i}/{len(grouped)} rate={rate:.2f}/s eta={(len(grouped) - i) / max(rate, 1e-9):.0f}s", flush=True)

    out_frame = submission_frame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_frame.to_csv(args.out, index=False)
    elapsed = time.time() - started
    print(
        f"wrote {args.out}: {len(out_frame)} rows, placeholders={placeholders}, "
        f"full-25 lists={full_lists}, {elapsed:.0f}s ({elapsed / len(grouped):.2f}s/molecule)",
        flush=True,
    )


if __name__ == "__main__":
    main()
