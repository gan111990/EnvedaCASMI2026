"""MRR@25, which is MAP@25 when each molecule has one correct structure."""

from __future__ import annotations

from .constants import MAX_CANDIDATES, METRIC_K


def split_smiles(field: str, limit: int = MAX_CANDIDATES) -> list[str]:
    if field is None:
        return []
    parts = [part.strip() for part in str(field).split(";")]
    return [part for part in parts if part][:limit]


def reciprocal_rank(hits: list[bool], k: int = METRIC_K) -> float:
    """1/rank of the first True, else 0. Rank is 1-based and capped at k."""
    for rank, hit in enumerate(hits[:k], start=1):
        if hit:
            return 1.0 / rank
    return 0.0


def first_hit_rank(pred_keys: list[str], true_key: str, k: int = METRIC_K) -> int | None:
    for rank, key in enumerate(pred_keys[:k], start=1):
        if key == true_key:
            return rank
    return None


def mrr_at_k(hit_lists: list[list[bool]], k: int = METRIC_K) -> float:
    if not hit_lists:
        return 0.0
    return sum(reciprocal_rank(hits, k) for hits in hit_lists) / len(hit_lists)


def self_check() -> None:
    assert reciprocal_rank([True]) == 1.0
    assert reciprocal_rank([False, True]) == 0.5
    assert abs(reciprocal_rank([False] * 24 + [True]) - 0.04) < 1e-12
    assert reciprocal_rank([False] * 25) == 0.0
    assert reciprocal_rank([False] * 25 + [True]) == 0.0
    assert first_hit_rank(["a", "b", "a"], "a") == 1
    assert first_hit_rank(["a", "b"], "c") is None
    assert mrr_at_k([[True], [False, True], [False]]) == (1.0 + 0.5 + 0.0) / 3
