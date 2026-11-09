"""S0 retrieval over a prebuilt peak index. Query-side only; no training.

The index is built by scripts/build_s0_index.py as, per block,
`weights/s0/<block>_meta.parquet` + `weights/s0/<block>_peaks.npz`.
Blocks: A = timsTOF references (enveda-180), B = public MS/MS libraries.
Rows whose structure belongs to the 250-structure holdout carry holdout=1 and
are filtered here for evaluation; test prediction keeps them (they are legal
candidates for the hidden test, which shares no molecules with the holdout).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import TIMSTOF_PRECURSOR_OFFSET_PPM
from .spectra import peak_cosine

WINDOW_PPM = 10.0
TOP_K_PEAKS = 200
# Tiers for adduct preference: 0 same adduct, 1 same ion mode, 2 anything.
# A dimer reference ([2M+H]+ vs query [M+H]+) lands in tier 1 and can never
# outrank a protonated match (PIPELINE.md section 2).
TIER_ADDUCT, TIER_ION, TIER_ANY = 0, 1, 2

META_COLUMNS = [
    "metric_key",
    "canonical_smiles",
    "adduct",
    "ionization_mode",
    "precursor_mz",
    "ingest_lib",
    "holdout",
]


@dataclass
class IndexBlock:
    name: str
    meta: pd.DataFrame
    precursor: np.ndarray  # float64, sorted ascending (row order of meta)
    mz: np.ndarray  # float32 concatenated peaks
    ints: np.ndarray  # float32 concatenated peaks
    offsets: np.ndarray  # int64, len(rows) + 1
    # Block-A references are Enveda timsTOF like the queries, so the query's
    # +1.54 ppm bias applies to the window centre. Public libraries store
    # their own precursor values and are not shifted (PIPELINE.md section 2).
    shift_ppm: float = TIMSTOF_PRECURSOR_OFFSET_PPM
    # If True, holdout-tagged rows are skipped as candidates at query time.
    # meta/precursor/offsets always stay aligned; filtering never reindexes.
    exclude_holdout: bool = True

    @classmethod
    def load(cls, stem: str | Path, name: str, shift_ppm: float) -> "IndexBlock":
        stem = Path(stem)
        meta = pd.read_parquet(stem.with_name(f"{stem.name}_meta.parquet"))
        with np.load(stem.with_name(f"{stem.name}_peaks.npz")) as npz:
            mz = npz["mz"]
            ints = npz["ints"]
            offsets = npz["offsets"]
        precursor = meta["precursor_mz"].to_numpy(dtype=np.float64)
        block = cls(name, meta, precursor, mz, ints, offsets, shift_ppm)
        block.check()
        return block

    def check(self) -> None:
        assert len(self.meta) == len(self.precursor) == len(self.offsets) - 1
        assert np.all(np.diff(self.precursor) >= 0), "precursor must be sorted"
        assert self.offsets[-1] == len(self.mz) == len(self.ints)

    def window_rows(self, center_mz: float, ppm: float = WINDOW_PPM) -> np.ndarray:
        """Reference row indices with |precursor - center|/center*1e6 <= ppm."""
        half = center_mz * ppm / 1e6
        lo = int(np.searchsorted(self.precursor, center_mz - half, side="left"))
        hi = int(np.searchsorted(self.precursor, center_mz + half, side="right"))
        return np.arange(lo, hi)

    def spectrum(self, row: int) -> tuple[list[float], list[float]]:
        lo, hi = int(self.offsets[row]), int(self.offsets[row + 1])
        return self.mz[lo:hi].tolist(), self.ints[lo:hi].tolist()


@dataclass
class QuerySpectrum:
    precursor_mz: float
    adduct: str
    ionization_mode: str
    mz: list[float]
    ints: list[float]

    @classmethod
    def from_row(cls, row) -> "QuerySpectrum":
        mz = list(row.ms2_mzs) if row.ms2_mzs is not None else []
        ints = list(row.ms2_normalized_intensities) if row.ms2_normalized_intensities is not None else []
        if len(mz) > TOP_K_PEAKS:
            idx = np.argpartition(np.asarray(ints), len(mz) - TOP_K_PEAKS)[-TOP_K_PEAKS:]
            idx.sort()
            mz = [mz[i] for i in idx]
            ints = [ints[i] for i in idx]
        pairs = sorted(
            (m, i) for m, i in zip(mz, ints) if m > 0.0 and i > 0.0
        )
        return cls(
            precursor_mz=float(row.precursor_mz),
            adduct=str(row.adduct),
            ionization_mode=str(row.ionization_mode),
            mz=[p[0] for p in pairs],
            ints=[p[1] for p in pairs],
        )


def _tier(ref_adducts, ref_ions, query: QuerySpectrum) -> np.ndarray:
    same_adduct = ref_adducts == query.adduct
    same_ion = ref_ions == query.ionization_mode
    return np.where(same_adduct, TIER_ADDUCT, np.where(same_ion, TIER_ION, TIER_ANY))


def retrieve_molecule(
    queries: list[QuerySpectrum],
    blocks: list[IndexBlock],
    topn: int = 25,
    window_ppm: float = WINDOW_PPM,
    tol_da: float = 0.01,
) -> list[tuple[str, str, float, int]]:
    """Ranked (metric_key, canonical_smiles, score, tier), best first.

    score = max over query spectra of peak cosine (tol_da match tolerance)
    against the structure's references inside the shifted precursor window.
    Tiers fill in order: same adduct first, then same ion mode, then anything
    in the window. A block's exclude_holdout flag decides whether holdout-tagged
    reference rows may be scored.
    """
    best: dict[str, tuple[float, int, str]] = {}
    for tier_limit in (TIER_ADDUCT, TIER_ION, TIER_ANY):
        for block in blocks:
            meta = block.meta
            adducts = meta["adduct"].to_numpy()
            ions = meta["ionization_mode"].to_numpy()
            holdout = meta["holdout"].to_numpy() if "holdout" in meta else None
            for query in queries:
                center = query.precursor_mz * (1.0 - block.shift_ppm / 1e6)
                rows = block.window_rows(center, window_ppm)
                if len(rows) == 0:
                    continue
                if block.exclude_holdout and holdout is not None:
                    rows = rows[holdout[rows] == 0]
                tiers = _tier(adducts[rows], ions[rows], query)
                rows = rows[tiers == tier_limit]
                qmz, qint = query.mz, query.ints
                for row in rows:
                    score = peak_cosine(qmz, qint, *block.spectrum(row), tol_da=tol_da)
                    if score <= 0.0:
                        continue
                    key = meta["metric_key"].iat[row]
                    prev = best.get(key)
                    if prev is None or score > prev[0]:
                        smiles = meta["canonical_smiles"].iat[row]
                        best[key] = (score, tier_limit, smiles)
        if len(best) >= topn:
            break
    ranked = sorted(best.items(), key=lambda kv: (kv[1][1], -kv[1][0]))
    return [(key, smiles, score, tier) for key, (score, tier, smiles) in ranked[:topn]]


def rows_to_queries(frame: pd.DataFrame) -> dict[str, list[QuerySpectrum]]:
    """Group a query parquet frame by its id column (molecule_id or a key)."""
    grouped: dict[str, list[QuerySpectrum]] = {}
    for row in frame.itertuples(index=False):
        grouped.setdefault(str(row.molecule_id), []).append(QuerySpectrum.from_row(row))
    return grouped
