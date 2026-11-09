"""Portable mass-confidence tail reranker; used verbatim locally and on Kaggle.

Adduct definitions are supplied from the existing v3 chemistry helper, avoiding
an independent set of rounded mass constants. No model or candidate generation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MassConfig:
    center_ppm: float = -1.54
    free_ppm: float = 3.0
    full_ppm: float = 8.0
    weight: float = 0.0
    rrf_offset: float = 3.0
    max_spread_ppm: float = 5.0

    def __post_init__(self) -> None:
        if not (0 <= self.weight <= .25 and 0 <= self.free_ppm < self.full_ppm):
            raise ValueError("invalid mass penalty")
        if self.rrf_offset < 0 or self.max_spread_ppm <= 0:
            raise ValueError("invalid rank or spread parameter")


def mass_summary(frame: pd.DataFrame, adducts: Mapping) -> dict:
    """Robust neutral mass and inter-spectrum IQR, including charged/dimer ions."""
    n_rows = len(frame)
    instrument = "instrument_type" if "instrument_type" in frame else "instrument"
    if instrument not in frame:
        return dict(neutral_mass=None, spread_ppm=None, n_valid=0, n_rows=n_rows)
    frame = frame[frame[instrument].astype(str).str.contains("tims", case=False)]
    values = []
    for mz, adduct in zip(frame.precursor_mz, frame.adduct):
        definition = adducts.get(str(adduct))
        if definition is None or not np.isfinite(float(mz)):
            continue
        n_molecule, charge, delta, _polarity = definition
        mass = (float(mz) * charge - delta) / n_molecule
        if np.isfinite(mass) and mass > 0:
            values.append(mass)
    if not values:
        return dict(neutral_mass=None, spread_ppm=None, n_valid=0, n_rows=n_rows)
    median = float(np.median(values))
    spread = float(np.subtract(*np.percentile(values, [75, 25])) / median * 1e6)
    return dict(neutral_mass=median, spread_ppm=spread, n_valid=len(values), n_rows=n_rows)


@lru_cache(maxsize=200000)
def exact_mass(smiles: str) -> float | None:
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    if rdkit.__version__ != "2026.03.3":
        raise RuntimeError(f"metric RDKit pin required; found {rdkit.__version__}")
    mol = Chem.MolFromSmiles(smiles)
    return float(Descriptors.ExactMolWt(mol)) if mol is not None else None


def mass_tail_order(candidates: Sequence[str], summary: dict, config: MassConfig) -> tuple[list[int], dict]:
    """Reorder positions 2..25 only; preserve leader, membership and stable ties."""
    n = len(candidates)
    order = list(range(n))
    report = dict(changed=False, penalised=0, reason="unchanged")
    if n < 3 or config.weight == 0:
        report["reason"] = "short_list_or_disabled"
        return order, report
    target = summary["neutral_mass"]
    if target is None or summary["spread_ppm"] > config.max_spread_ppm:
        report["reason"] = "missing_or_inconsistent_query_mass"
        return order, report
    values = [exact_mass(str(s)) for s in candidates]
    if any(m is None for m in values):
        report["reason"] = "invalid_candidate_mass"
        return order, report
    ppm = (np.asarray(values, np.float64) - target) / target * 1e6
    distance = np.abs(ppm - config.center_ppm)
    penalty = np.clip((distance - config.free_ppm) / (config.full_ppm - config.free_ppm), 0., 1.)
    base = 1. / (config.rrf_offset + np.arange(1, n + 1))
    score = base - config.weight * penalty
    tail = 1 + np.argsort(-score[1:], kind="stable")
    order = [0] + tail.tolist()
    assert order[0] == 0 and sorted(order) == list(range(n))
    report.update(changed=order != list(range(n)), penalised=int((penalty[1:] > 0).sum()),
                  reason="applied", candidate_ppm=ppm.tolist())
    return order, report


def apply_mass_rerank(submission: pd.DataFrame, queries: pd.DataFrame,
                      config: MassConfig, adducts: Mapping) -> tuple[pd.DataFrame, dict]:
    """Apply a fixed policy to whatever molecule IDs this run receives."""
    assert submission.molecule_id.is_unique
    summaries = {str(mid): mass_summary(g, adducts)
                 for mid, g in queries.groupby("molecule_id", sort=False)}
    out = submission.copy()
    changed = penalised = missing = invalid = 0
    for idx, row in submission.iterrows():
        smis = str(row.smiles).split(";")
        mid = str(row.molecule_id)
        summary = summaries.get(mid)
        if summary is None:
            missing += 1
            continue
        order, info = mass_tail_order(smis, summary, config)
        new = [smis[i] for i in order]
        assert new[0] == smis[0] and sorted(new) == sorted(smis)
        changed += int(info["changed"])
        penalised += info["penalised"]
        invalid += int(info["reason"] == "invalid_candidate_mass")
        missing += int(info["reason"] == "missing_or_inconsistent_query_mass")
        out.at[idx, "smiles"] = ";".join(new)
    assert out.molecule_id.equals(submission.molecule_id)
    assert len(out) == len(submission)
    return out, dict(rows=len(out), changed_rows=changed, penalised_tail_candidates=penalised,
                     skipped_missing_or_inconsistent=missing, invalid_candidate_rows=invalid,
                     top1_changed=0, candidate_sets_preserved=True, config=asdict(config))
