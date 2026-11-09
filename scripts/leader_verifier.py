"""Portable, abstaining same-formula leader verifier. No training at inference."""
from __future__ import annotations

from functools import lru_cache
import numpy as np
import pandas as pd

BASE_FEATURES = ["position", "list_size", "leader_base_rank", "challenger_base_rank",
                 "base_rank_delta", "library_max", "n_spectra", "n_adducts"]
NEURAL_FEATURES = [f"{tag}_{name}" for tag in ("v1", "long")
                   for name in ("leader_z", "challenger_z", "z_delta", "leader_rank", "challenger_rank",
                                "rank_delta", "cos_delta", "fp_delta", "std_delta")]
FEATURES = BASE_FEATURES + NEURAL_FEATURES + ["both_prefer_challenger"]


@lru_cache(maxsize=100000)
def molecular_formula(smiles: str) -> str:
    import rdkit
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    if rdkit.__version__ != "2026.03.3":
        raise RuntimeError("pinned RDKit required")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid candidate SMILES")
    return rdMolDescriptors.CalcMolFormula(mol)


def pairs(submission: pd.DataFrame, v1: pd.DataFrame, long: pd.DataFrame) -> pd.DataFrame:
    """Feature rows contain observable inputs only, never correctness labels."""
    required = {"molecule_id", "smiles", "baseline_rank", "processed", "library_max", "neural_ok",
                "neural_score", "neural_cos", "neural_fp", "neural_std", "n_spectra", "n_adducts"}
    assert required <= set(v1) and required <= set(long)
    maps = [{str(mid): g.sort_values("baseline_rank", kind="stable")
             for mid, g in f.groupby("molecule_id", sort=False)} for f in (v1, long)]
    rows = []
    for r in submission.itertuples(index=False):
        mid, smis = str(r.molecule_id), str(r.smiles).split(";")
        groups = [m.get(mid) for m in maps]
        if any(g is None or not g.neural_ok.all() or not g.processed.all() for g in groups):
            continue
        if any(smis[0] not in set(g.smiles) for g in groups):
            continue  # Physical/outsider leader lacks neural evidence: abstain.
        tables = []
        for g in groups:
            g = g.copy()
            score = g.neural_score.to_numpy(float)
            g["z"] = (score-score.mean()) / max(float(score.std()), 1e-9)
            rank = np.empty(len(g), int)
            rank[np.argsort(-score, kind="stable")] = np.arange(1, len(g)+1)
            g["nn_rank"] = rank
            tables.append(g.set_index("smiles"))
        head = smis[0]
        hf = molecular_formula(head)
        for pos, candidate in enumerate(smis[1:], 2):
            if molecular_formula(candidate) != hf or any(candidate not in t.index for t in tables):
                continue
            h, c = tables[0].loc[head], tables[0].loc[candidate]
            row = dict(molecule_id=mid, leader=head, challenger=candidate, position=pos,
                       list_size=len(smis), leader_base_rank=float(h.baseline_rank),
                       challenger_base_rank=float(c.baseline_rank), base_rank_delta=float(h.baseline_rank-c.baseline_rank),
                       library_max=float(h.library_max), n_spectra=float(h.n_spectra), n_adducts=float(h.n_adducts))
            prefer = []
            for tag, table in zip(("v1", "long"), tables):
                h, c = table.loc[head], table.loc[candidate]
                prefer.append(c.neural_score > h.neural_score)
                values = dict(leader_z=h.z, challenger_z=c.z, z_delta=c.z-h.z,
                              leader_rank=h.nn_rank, challenger_rank=c.nn_rank, rank_delta=h.nn_rank-c.nn_rank,
                              cos_delta=c.neural_cos-h.neural_cos, fp_delta=c.neural_fp-h.neural_fp,
                              std_delta=c.neural_std-h.neural_std)
                row.update({f"{tag}_{name}": float(value) for name, value in values.items()})
            row["both_prefer_challenger"] = float(all(prefer))
            rows.append(row)
    return pd.DataFrame(rows, columns=["molecule_id", "leader", "challenger"] + FEATURES)


def apply(submission: pd.DataFrame, candidates: pd.DataFrame, model=None,
          threshold: float = float("inf"), features: list[str] | None = None) -> pd.DataFrame:
    """Swap leader/challenger only when predicted reciprocal-rank gain clears gate."""
    result = submission.copy()
    if model is None or candidates.empty or not np.isfinite(threshold):
        return result
    candidates = candidates.copy()
    candidates["gain"] = model.predict(candidates[features or FEATURES].to_numpy(float))
    chosen = {}
    for mid, g in candidates.groupby("molecule_id", sort=False):
        row = g.iloc[np.argmax(g.gain.to_numpy())]
        if row.gain > threshold:
            chosen[str(mid)] = str(row.challenger)
    for idx, r in result.iterrows():
        original = str(r.smiles).split(";")
        challenger = chosen.get(str(r.molecule_id))
        if challenger is None:
            continue
        j = original.index(challenger)
        new = list(original)
        new[0], new[j] = new[j], new[0]
        assert molecular_formula(new[0]) == molecular_formula(original[0])
        assert sorted(new) == sorted(original)
        result.at[idx, "smiles"] = ";".join(new)
    return result
