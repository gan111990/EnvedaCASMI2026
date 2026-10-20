#!/usr/bin/env python
"""Metadata profile of train.parquet and test.parquet. Skips peak arrays."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.paths import TEST_PARQUET, TRAIN_PARQUET, resolve_repo_root  # noqa: E402

TRAIN_COLS = [
    "ingest_lib",
    "inchikey14",
    "molecular_formula",
    "ionization_mode",
    "instrument_type",
    "adduct",
    "precursor_mz",
    "precursor_error_ppm",
    "num_peaks",
    "collision_energy_orig_units",
]
TEST_COLS = [
    "molecule_id",
    "adduct",
    "ionization_mode",
    "instrument_type",
    "precursor_mz",
    "collision_energy_orig",
    "collision_energy_orig_units",
]


def _top(series, n: int = 15) -> dict:
    counts = series.astype("string").fillna("<NA>").value_counts()
    return {
        "nunique": int(counts.shape[0]),
        "top": {str(key): int(value) for key, value in counts.head(n).items()},
    }


def main() -> None:
    out = resolve_repo_root() / "notebooks" / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    test = pq.read_table(TEST_PARQUET, columns=TEST_COLS).to_pandas()
    train = pq.read_table(TRAIN_PARQUET, columns=TRAIN_COLS).to_pandas()
    per_mol = test.groupby("molecule_id").size()
    summary = {
        "test": {
            "rows": int(len(test)),
            "molecules": int(test.molecule_id.nunique()),
            "spectra_per_molecule": per_mol.describe().round(3).to_dict(),
            "adduct": _top(test.adduct),
            "ionization_mode": _top(test.ionization_mode),
            "instrument_type": _top(test.instrument_type),
            "collision_energy_orig": _top(test.collision_energy_orig),
            "precursor_mz": test.precursor_mz.describe().round(4).to_dict(),
        },
        "train": {
            "rows": int(len(train)),
            "unique_inchikey14": int(train.inchikey14.nunique()),
            "unique_formula": int(train.molecular_formula.nunique()),
            "ingest_lib": _top(train.ingest_lib, 20),
            "ionization_mode": _top(train.ionization_mode),
            "instrument_type": _top(train.instrument_type, 15),
            "adduct": _top(train.adduct, 15),
            "num_peaks": train.num_peaks.describe().round(2).to_dict(),
            "precursor_mz": train.precursor_mz.describe().round(4).to_dict(),
        },
    }
    dest = out / "profile_summary.json"
    dest.write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {dest}")
    print(
        f"train rows={summary['train']['rows']} structures={summary['train']['unique_inchikey14']} "
        f"test spectra={summary['test']['rows']} molecules={summary['test']['molecules']}"
    )


if __name__ == "__main__":
    main()
