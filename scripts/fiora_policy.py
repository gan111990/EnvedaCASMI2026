#!/usr/bin/env python
"""Restrict a complete frozen-FIORA proposal to head or tail changes."""
from __future__ import annotations

import pandas as pd


def restrict(before: pd.DataFrame, proposed: pd.DataFrame, arm: str):
    """Preserve every ID and candidate; apply only the specified part of a move."""
    assert arm in {"fiora_head_only", "fiora_tail_only"}
    assert list(before.columns) == list(proposed.columns) == ["molecule_id", "smiles"]
    assert before.molecule_id.is_unique and before.molecule_id.equals(proposed.molecule_id)
    output = before.copy()
    report = dict(arm=arm, rows=len(before), changed=0, heads_changed=0, full_proposal_changed=0)
    for index, old_text, new_text in zip(output.index, before.smiles, proposed.smiles):
        old, new = old_text.split(";"), new_text.split(";")
        assert len(old) == len(set(old)) and sorted(old) == sorted(new)
        if arm == "fiora_head_only":
            result = [new[0]] + [s for s in old if s != new[0]]
            assert [s for s in result if s != new[0]] == [s for s in old if s != new[0]]
        else:
            result = [old[0]] + [s for s in new if s != old[0]]
            assert result[0] == old[0]
        assert sorted(result) == sorted(old) and len(result) <= 25
        output.at[index, "smiles"] = ";".join(result)
        report["changed"] += int(result != old)
        report["heads_changed"] += int(result[0] != old[0])
        report["full_proposal_changed"] += int(new != old)
    return output, report


def contract() -> dict:
    """Exercise a head move, a pure tail move, a singleton and an exact no-op."""
    before = pd.DataFrame(dict(molecule_id=["a", "b", "c", "d"],
                               smiles=["CCO;CCN;CCC;CO", "CCO;CCN;CCC", "CCO", "CO;CCC"]))
    proposed = before.copy()
    proposed.smiles = ["CCC;CO;CCN;CCO", "CCO;CCC;CCN", "CCO", "CO;CCC"]
    head, hr = restrict(before, proposed, "fiora_head_only")
    tail, tr = restrict(before, proposed, "fiora_tail_only")
    assert head.smiles.tolist() == ["CCC;CCO;CCN;CO", "CCO;CCN;CCC", "CCO", "CO;CCC"]
    assert tail.smiles.tolist() == ["CCO;CCC;CO;CCN", "CCO;CCC;CCN", "CCO", "CO;CCC"]
    for arm in ("fiora_head_only", "fiora_tail_only"):
        noop, _ = restrict(before, before, arm)
        assert noop.to_csv(index=False) == before.to_csv(index=False)
    return dict(passed=True, head=hr, tail=tr, no_op_exact=True)
