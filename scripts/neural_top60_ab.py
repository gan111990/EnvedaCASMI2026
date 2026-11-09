#!/usr/bin/env python
"""Leader-preserving neural top60 shortlist experiment on opened proxy data."""
from __future__ import annotations

import argparse
import ast
from functools import lru_cache
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from neural_validation_proxy import SOURCE, SOURCE_SHA, V1, LONG  # noqa: E402

PROXY = ROOT / "assets/b2_run/neural_proxy"
OUT = ROOT / "assets/b2_run/neural_top60"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name: str, value) -> None:
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def score(tag: str) -> None:
    sys.path.insert(0, str(PROXY / "source"))
    from neural_scores import score as public_score
    bundle = V1 if tag == "v1" else LONG
    audit = json.loads((PROXY / "audit.json").read_text())
    assert sha(bundle / "best_validation_model.pt") == audit["files"][f"{tag}/best_validation_model.pt"]
    public_score(bundle, "best_validation_model.pt", OUT / "evidence.parquet", OUT / "case_queries.parquet",
                 OUT / f"neural_{tag}.parquet", "cuda")


def merge() -> None:
    if (OUT / "merge_report.json").exists():
        raise RuntimeError("expanded shortlist already frozen")
    assert sha(SOURCE) == SOURCE_SHA
    prepared = json.loads((OUT / "prepared.json").read_text())
    for name, expected in prepared["sha256"].items():
        assert sha(ROOT / name) == expected, name
    dest = OUT / "late"
    dest.mkdir(exist_ok=True)
    (dest / "variants").mkdir(exist_ok=True)
    evidence = pd.read_parquet(OUT / "evidence.parquet")
    original = pd.read_csv(PROXY / "late/submission.csv", dtype=str)
    leaders = original.set_index("molecule_id").smiles.str.split(";").str[0].to_dict()
    parity = {}
    for tag, bundle in (("v1", V1), ("long", LONG)):
        audit = json.loads((PROXY / "audit.json").read_text())
        assert sha(bundle / "best_validation_model.pt") == audit["files"][f"{tag}/best_validation_model.pt"]
        frame = pd.read_parquet(OUT / f"neural_{tag}.parquet")
        assert frame[evidence.columns].equals(evidence)
        assert np.isfinite(frame.neural_score).all()
        old = pd.read_parquet(PROXY / f"neural_{tag}.parquet")
        overlap = old.merge(frame, on=["molecule_id", "smiles"], suffixes=("_old", "_new"), validate="one_to_one")
        assert len(overlap) == len(old)
        assert overlap.neural_ok_old.equals(overlap.neural_ok_new)
        diff = float(np.abs(overlap.neural_score_old-overlap.neural_score_new).max())
        assert diff < 1e-4, (tag, diff)
        expected_errors = json.loads((PROXY / f"neural_{tag}.parquet.errors.json").read_text())
        errors = json.loads((OUT / f"neural_{tag}.parquet.errors.json").read_text())
        assert errors == expected_errors, errors
        parity[tag] = dict(max_overlap_score_difference=diff, preprocessing_fallbacks=len(errors),
                           checkpoint_sha256=sha(bundle / "best_validation_model.pt"))
        target = "neural_candidate_features.parquet" if tag == "v1" else "neural_candidate_features_long.parquet"
        shutil.copy2(OUT / f"neural_{tag}.parquet", dest / target)
    groups = {mid: g.sort_values("baseline_rank", kind="stable")
              for mid, g in evidence.groupby("molecule_id", sort=False)}
    rows = []
    for mid in original.molecule_id:
        names = groups[mid].smiles.tolist()
        lead = leaders[mid]
        assert lead in names
        rows.append((mid, ";".join([lead] + [s for s in names if s != lead])))
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(dest / "submission.csv", index=False)
    shutil.copy2(PROXY / "late/variants/submission_CUSTOM.csv", dest / "variants/submission_CUSTOM.csv")
    nb = json.loads(SOURCE.read_text())
    cfg = {}
    exec(compile("".join(nb["cells"][1]["source"]), str(SOURCE), "exec"), cfg)
    tree = ast.parse("".join(nb["cells"][18]["source"]))
    functions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
    identities = evidence.drop_duplicates("smiles").set_index("smiles").key.to_dict()
    scope = dict(cfg, Path=Path, np=np, pd=pd, hashlib=hashlib, lru_cache=lru_cache,
                 glob=glob, os=os, ROOT=dest, INPUT=PROXY / "priors", LONG_OK=True,
                 SAMPLE_IDS=original.molecule_id.tolist(), identity_map=lambda: identities, OUTSIDER_FILL=False)
    exec(compile(functions, str(SOURCE), "exec"), scope)
    report = scope["_final_layer"]()
    assert report["status"] == "applied" and report["top1_changed"] == 0
    result = pd.read_csv(dest / "submission.csv", dtype=str)
    assert result.molecule_id.equals(original.molecule_id)
    assert result.smiles.str.split(";").str[0].equals(original.smiles.str.split(";").str[0])
    for r in result.itertuples(index=False):
        names = r.smiles.split(";")
        assert 1 <= len(names) <= 25 and set(names) <= set(groups[r.molecule_id].smiles)
        assert len({identities[s] for s in names}) == len(names)
    save("merge_report.json", dict(final=report, overlap_parity=parity,
         old_shortlist_rows=prepared["previous_rows"], scored_rows=len(evidence),
         leaders_preserved=True, original_tail_weight=.75, ensemble_weight=.5,
         changed_rows=int(result.smiles.ne(original.smiles).sum()), fitting_performed=False,
         candidate_source="existing engine top60, no truth injection", source_sha256=SOURCE_SHA))
    save("candidate_identities.json", identities)
    print("TOP60 MERGE COMPLETE", len(result), "nonempty cases; leaders preserved", flush=True)


def evaluate() -> None:
    if (OUT / "development_report.json").exists():
        raise RuntimeError("opened-development evaluation already recorded")
    merge_report = json.loads((OUT / "merge_report.json").read_text())
    assert merge_report["leaders_preserved"]
    cases = pd.read_parquet(PROXY / "cases.parquet")
    identities = json.loads((OUT / "candidate_identities.json").read_text())
    def answers(path):
        return pd.read_csv(path, dtype=str).set_index("molecule_id").smiles.to_dict()
    before, after = answers(PROXY / "late/submission.csv"), answers(OUT / "late/submission.csv")
    rows = []
    for r in cases.itertuples(index=False):
        def rr(mapping):
            smis = mapping[r.gid].split(";") if r.gid in mapping else []
            return next((1./i for i, s in enumerate(smis, 1) if identities[s] == r.key), 0.)
        b, a = rr(before), rr(after)
        assert (b == 1) == (a == 1)
        rows.append(dict(gid=r.gid, key=r.key, cohort=r.cohort, regime=r.regime, old_split=r.split,
                         baseline=b, rr=a, delta=a-b, recovered=b == 0 and a > 0,
                         lost=b > 0 and a == 0, top1=int(a == 1)))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "development_per_query.csv", index=False)
    summary = frame.groupby(["cohort", "regime"]).agg(cases=("gid", "size"), baseline=("baseline", "mean"),
        mrr=("rr", "mean"), delta=("delta", "mean"), recovered=("recovered", "sum"), lost=("lost", "sum"))
    summary.to_csv(OUT / "development_summary.csv")
    identity = frame.groupby("key")[["baseline", "rr", "delta"]].mean()
    cohort = frame.groupby(["cohort", "key"]).delta.mean().groupby("cohort").mean().to_dict()
    eligible = identity.delta.mean() > 0 and min(cohort.values()) >= -1e-12
    save("development_report.json", dict(identities=len(identity), cases=len(frame),
         baseline=float(identity.baseline.mean()), mrr=float(identity.rr.mean()), delta=float(identity.delta.mean()),
         cohort_deltas=cohort, improved_identities=int(identity.delta.gt(0).sum()),
         worsened_identities=int(identity.delta.lt(0).sum()), recovered_cases=int(frame.recovered.sum()),
         lost_cases=int(frame.lost.sum()), eligible_for_fresh_confirmation=bool(eligible),
         population="all 300 identities already opened; development diagnosis only",
         next_gate="fresh checkpoint-excluded keys/scaffolds, frozen candidate, paired CI lower >0 and cohort protection",
         scoring_slots_spent=0))
    print(summary.to_string(), flush=True)
    print("DEVELOPMENT DELTA", float(identity.delta.mean()), "fresh-confirmation eligible", bool(eligible), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["v1", "long", "merge", "evaluate"])
    a = p.parse_args()
    if a.stage in ("v1", "long"): score(a.stage)
    elif a.stage == "merge": merge()
    else: evaluate()


if __name__ == "__main__":
    main()
