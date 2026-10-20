"""Turn a ranked SMILES list into the submission cell."""

from __future__ import annotations

import pandas as pd

from .constants import ID_COL, MAX_CANDIDATES, PRED_COL


def join_smiles(candidates: list[str], limit: int = MAX_CANDIDATES) -> str:
    """Keep first occurrence of each exact string. Tautomer dedup is separate."""
    kept: list[str] = []
    seen: set[str] = set()
    for raw in candidates:
        smiles = str(raw).strip()
        if not smiles or smiles in seen:
            continue
        seen.add(smiles)
        kept.append(smiles)
        if len(kept) == limit:
            break
    if not kept:
        raise ValueError("candidate list is empty")
    return ";".join(kept)


def submission_frame(rows: list[tuple[str, list[str]]]) -> pd.DataFrame:
    data = [{ID_COL: molecule_id, PRED_COL: join_smiles(candidates)} for molecule_id, candidates in rows]
    frame = pd.DataFrame(data, columns=[ID_COL, PRED_COL])
    if frame[ID_COL].duplicated().any():
        raise ValueError("molecule_id repeated before write")
    return frame
