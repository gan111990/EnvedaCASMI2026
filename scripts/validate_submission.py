#!/usr/bin/env python
"""Check a submission CSV against the CASMI schema and the local test molecules."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.constants import ID_COL, MAX_CANDIDATES, PRED_COL  # noqa: E402
from casmi.metric import split_smiles  # noqa: E402
from casmi.paths import SAMPLE_SUBMISSION, TEST_PARQUET  # noqa: E402


def molecule_ids(test_parquet: Path) -> set[str]:
    frame = pd.read_parquet(test_parquet, columns=[ID_COL])
    return set(frame[ID_COL].astype(str))


def validate_submission(csv_path: Path, test_parquet: Path | None = None) -> list[str]:
    errors: list[str] = []
    frame = pd.read_csv(csv_path)
    if list(frame.columns) != [ID_COL, PRED_COL]:
        errors.append(f"columns={list(frame.columns)} expected={[ID_COL, PRED_COL]}")
        return errors
    if frame.empty:
        errors.append("submission is empty")
        return errors
    if frame[ID_COL].isna().any() or frame[PRED_COL].isna().any():
        errors.append("null in molecule_id or smiles")
    if frame[ID_COL].astype(str).duplicated().any():
        errors.append("molecule_id is not unique")
    lengths = frame[PRED_COL].map(lambda value: len(split_smiles(value, limit=MAX_CANDIDATES + 1)))
    too_many = int((lengths > MAX_CANDIDATES).sum())
    empty = int((lengths == 0).sum())
    if too_many:
        errors.append(f"{too_many} rows have more than {MAX_CANDIDATES} SMILES")
    if empty:
        errors.append(f"{empty} rows have an empty smiles field")

    if test_parquet is not None and test_parquet.exists():
        expected = molecule_ids(test_parquet)
        got = set(frame[ID_COL].astype(str))
        missing = sorted(expected - got)
        extra = sorted(got - expected)
        if missing:
            errors.append(f"missing {len(missing)} molecule ids (e.g. {missing[:3]})")
        if extra:
            errors.append(f"{len(extra)} extra molecule ids")
        if len(got) != len(expected):
            errors.append(f"row count {len(frame)} vs {len(expected)} molecules")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?", type=Path, default=SAMPLE_SUBMISSION)
    parser.add_argument("--test-parquet", type=Path, default=TEST_PARQUET)
    args = parser.parse_args()
    errors = validate_submission(args.csv, args.test_parquet)
    if errors:
        print("INVALID")
        for error in errors:
            print(" -", error)
        sys.exit(1)
    print(f"OK {args.csv}")


if __name__ == "__main__":
    main()
