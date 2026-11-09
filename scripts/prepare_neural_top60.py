#!/usr/bin/env python
"""Prepare existing top60 candidates; no training, inference or label evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from b2_engine_rank import dedup_poolpop  # noqa: E402

PROXY = ROOT / "assets/b2_run/neural_proxy"
OUT = ROOT / "assets/b2_run/neural_top60"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    if (OUT / "prepared.json").exists():
        raise RuntimeError("top60 preparation already frozen")
    audit = json.loads((ROOT / "assets/b2_run/error_audit/report.json").read_text())
    assert audit["metric_rows_changed"] == 0
    keys = json.loads((ROOT / "assets/b2_run/error_audit/metric_cache.json").read_text())
    schema = json.loads((PROXY / "feature_schema.json").read_text())["engine_features"]
    lib_col = schema.index("lib_max")
    pop = sum(np.load(ROOT / f"assets/pool_pop/{n}.npy").astype(float)
              for n in ("pool_lsid", "pool_lpmid"))
    old = pd.read_parquet(PROXY / "evidence.parquet")
    old_groups = {mid: g for mid, g in old.groupby("molecule_id", sort=False)}
    leaders = pd.read_csv(PROXY / "late/submission.csv", dtype=str).set_index("molecule_id").smiles.str.split(";").str[0]
    rows, cases = [], []
    paths = sorted((PROXY / "groups").glob("*.json"))
    for number, path in enumerate(paths, 1):
        rec = json.loads(path.read_text())
        d = np.load(path.with_suffix(".npz"))
        order = dedup_poolpop(d["keys"], d["pid"], d["score"], pop) if len(d["pid"]) else []
        seen, kept = set(), []
        for i in order:
            s = str(d["smiles"][i]); key = keys[s]
            if key not in seen:
                seen.add(key); kept.append((s, key))
            if len(kept) == 60:
                break
        mid = rec["gid"]
        if kept:
            original = old_groups[mid].sort_values("baseline_rank", kind="stable")
            assert [s for s, _ in kept[:25]] == original.smiles.tolist()
            assert str(leaders[mid]) in [s for s, _ in kept]
            library = float(d["x"][:, lib_col].max())
            for rank, (s, key) in enumerate(kept, 1):
                rows.append(dict(molecule_id=mid, smiles=s, key=key, baseline_rank=rank,
                                 processed=True, library_max=library))
        else:
            assert mid not in old_groups
        cases.append(dict(gid=mid, split=rec["split"], cohort=rec["cohort"], regime=rec["regime"],
                          n_candidates=len(kept), baseline_leader=str(leaders.get(mid, ""))))
        if number % 100 == 0:
            print(f"prepared {number}/{len(paths)} groups", flush=True)
    evidence = pd.DataFrame(rows)
    assert evidence.groupby("molecule_id").size().le(60).all()
    evidence.to_parquet(OUT / "evidence.parquet", index=False)
    pd.DataFrame(cases).to_parquet(OUT / "cases.parquet", index=False)
    queries = OUT / "case_queries.parquet"
    if not queries.exists():
        queries.symlink_to(PROXY / "case_queries.parquet")
    inputs = [PROXY / "manifest.json", PROXY / "evidence.parquet", PROXY / "case_queries.parquet",
              PROXY / "late/submission.csv", ROOT / "assets/b2_run/error_audit/metric_cache.json"]
    report = dict(prepared=True, groups=len(cases), evidence_rows=len(evidence),
                  previous_rows=len(old), added_rows=len(evidence)-len(old),
                  old_top25_preserved=True, existing_leaders_in_expanded_candidates=True,
                  training_started=False, inference_started=False, labels_evaluated=False,
                  population="300 already-opened identities; development only",
                  sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    (OUT / "prepared.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
