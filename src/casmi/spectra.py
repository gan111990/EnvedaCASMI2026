"""Sqrt-intensity peak cosine. Top-k the peak list before calling this on long spectra."""

from __future__ import annotations

import math


def peak_cosine(
    mz_a: list[float],
    int_a: list[float],
    mz_b: list[float],
    int_b: list[float],
    tol_da: float = 0.01,
) -> float:
    """Cosine over greedily matched peaks. Unmatched peaks stay in the norms."""
    if len(mz_a) != len(int_a) or len(mz_b) != len(int_b):
        raise ValueError("m/z and intensity lists differ in length")
    if not mz_a or not mz_b:
        return 0.0

    left = sorted(zip(mz_a, int_a), key=lambda row: row[0])
    right = sorted(zip(mz_b, int_b), key=lambda row: row[0])
    used = [False] * len(right)
    dot = 0.0
    j0 = 0
    for mz, intensity in left:
        weight = math.sqrt(max(intensity, 0.0))
        if weight == 0.0:
            continue
        while j0 < len(right) and right[j0][0] < mz - tol_da:
            j0 += 1
        best_j = -1
        best_product = 0.0
        j = j0
        while j < len(right) and right[j][0] <= mz + tol_da:
            if not used[j]:
                other = math.sqrt(max(right[j][1], 0.0))
                product = weight * other
                if product > best_product:
                    best_product = product
                    best_j = j
            j += 1
        if best_j >= 0:
            used[best_j] = True
            dot += best_product

    norm_a = math.sqrt(sum(max(v, 0.0) for v in int_a))
    norm_b = math.sqrt(sum(max(v, 0.0) for v in int_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
