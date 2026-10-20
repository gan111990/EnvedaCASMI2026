#!/usr/bin/env python
"""Local checks that do not need RDKit or the full train table."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.metric import self_check  # noqa: E402
from casmi.spectra import peak_cosine  # noqa: E402
from casmi.submit import join_smiles  # noqa: E402


def main() -> None:
    self_check()
    assert join_smiles(["CCO", "CCO", "CC"]) == "CCO;CC"
    same = peak_cosine([50.0, 100.0], [1.0, 1.0], [50.0, 100.0], [1.0, 1.0])
    assert abs(same - 1.0) < 1e-9, same
    miss = peak_cosine([50.0], [1.0], [80.0], [1.0])
    assert miss == 0.0

    import numpy as np
    import pandas as pd

    from casmi.retrieval import IndexBlock, QuerySpectrum, retrieve_molecule

    meta = pd.DataFrame(
        {
            "metric_key": ["KEYA", "KEYB"],
            "canonical_smiles": ["CCO", "CCC"],
            "adduct": ["[M+H]+", "[M+Na]+"],
            "ionization_mode": ["positive", "positive"],
            "precursor_mz": [46.0, 100.0],
            "ingest_lib": ["lib", "lib"],
            "holdout": [0, 0],
        }
    )
    block = IndexBlock(
        name="t",
        meta=meta,
        precursor=meta["precursor_mz"].to_numpy(),
        mz=np.array([45.0, 60.0, 99.0], dtype=np.float32),
        ints=np.array([1.0, 0.5, 1.0], dtype=np.float32),
        offsets=np.array([0, 2, 3], dtype=np.int64),
    )
    block.check()
    query = QuerySpectrum(46.0, "[M+H]+", "positive", [45.0, 60.0], [1.0, 0.5])
    ranked = retrieve_molecule([query], [block], topn=5)
    assert ranked[0][0] == "KEYA" and ranked[0][1] == "CCO" and abs(ranked[0][2] - 1.0) < 1e-9
    assert len(block.window_rows(46.0)) == 1
    # holdout-tagged rows must disappear from candidates when excluded; the
    # tier-1 same-ion-mode reference then carries the molecule
    meta2 = meta.assign(precursor_mz=[46.0, 46.0], holdout=[1, 0])
    block2 = IndexBlock(
        name="t2", meta=meta2, precursor=meta2["precursor_mz"].to_numpy(),
        mz=np.array([45.0, 60.0, 45.0], dtype=np.float32),
        ints=np.array([1.0, 0.5, 0.9], dtype=np.float32),
        offsets=np.array([0, 2, 3], dtype=np.int64), exclude_holdout=True,
    )
    assert [k for k, _s, _c, _t in retrieve_molecule([query], [block2], topn=5)] == ["KEYB"]
    block2.exclude_holdout = False
    assert retrieve_molecule([query], [block2], topn=5)[0][0] == "KEYA"
    print("OK smoke")


if __name__ == "__main__":
    main()
