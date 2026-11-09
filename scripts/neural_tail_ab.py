#!/usr/bin/env python
"""Calibrate only the final tail neural weight using the pinned source function."""
from __future__ import annotations

import argparse
import ast
from functools import lru_cache
import glob
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from neural_mass_ab import PROXY, inputs, statistics  # noqa: E402
from neural_validation_proxy import SOURCE, SOURCE_SHA  # noqa: E402

OUT = ROOT / "assets/b2_run/neural_tail_ab"
WEIGHTS = (0., .25, .5, .75, 1., 1.5)
BASE_WEIGHT = .75


def save(name: str, data) -> None:
    p = OUT / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(p)


def frozen_inputs() -> dict:
    files = ("neural_long.parquet", "late/variants/submission_CUSTOM.csv", "priors/pool_popularity.csv")
    return inputs() | {n: hashlib.sha256((PROXY / n).read_bytes()).hexdigest() for n in files}


def evaluate(split: str, weights: tuple[float, ...]) -> pd.DataFrame:
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA
    cases = pd.read_parquet(PROXY / "cases.parquet")
    cases = cases[cases.split.eq(split)].copy()
    chosen = set(cases.gid)
    dest = OUT / split
    dest.mkdir(exist_ok=True)
    (dest / "variants").mkdir(exist_ok=True)
    def subset_csv(path):
        f = pd.read_csv(path, dtype=str)
        return f[f.molecule_id.isin(chosen)].reset_index(drop=True)
    baseline = subset_csv(PROXY / "late/submission.csv")
    custom = subset_csv(PROXY / "late/variants/submission_CUSTOM.csv")
    custom.to_csv(dest / "variants/submission_CUSTOM.csv", index=False)
    for tag, target in (("v1", "neural_candidate_features.parquet"),
                        ("long", "neural_candidate_features_long.parquet")):
        nf = pd.read_parquet(PROXY / f"neural_{tag}.parquet")
        nf[nf.molecule_id.isin(chosen)].to_parquet(dest / target, index=False)
    identities = json.loads((PROXY / "candidate_identities.json").read_text())
    nb = json.loads(SOURCE.read_text())
    cfg = {}
    exec(compile("".join(nb["cells"][1]["source"]), str(SOURCE), "exec"), cfg)
    tree = ast.parse("".join(nb["cells"][18]["source"]))
    functions = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
    scope = dict(cfg, Path=Path, np=np, pd=pd, hashlib=hashlib, lru_cache=lru_cache,
                 glob=glob, os=os, ROOT=dest, INPUT=PROXY / "priors", LONG_OK=True,
                 SAMPLE_IDS=baseline.molecule_id.tolist(), identity_map=lambda: identities, OUTSIDER_FILL=False)
    exec(compile(functions, str(SOURCE), "exec"), scope)
    priors = scope["_fl_prior"]()
    scope["_fl_prior"] = lambda: priors
    nf = pd.read_parquet(PROXY / "neural_v1.parquet", columns=["molecule_id", "library_max"])
    library = nf.groupby("molecule_id").library_max.max().to_dict()
    original = baseline.set_index("molecule_id").smiles.to_dict()
    rows = []
    for weight in weights:
        baseline.to_csv(dest / "submission.csv", index=False)
        scope["CUSTOM"] = dict(cfg["CUSTOM"], w_mid=weight)
        report = scope["_final_layer"]()
        assert report["status"] == "applied" and report["top1_changed"] == report["dup_removed"] == 0
        result = pd.read_csv(dest / "submission.csv", dtype=str)
        if weight == BASE_WEIGHT:
            assert result.equals(baseline), "control does not reproduce frozen proxy"
        answers = result.set_index("molecule_id").smiles.to_dict()
        result.to_csv(dest / f"weight_{weight:g}.csv", index=False)
        for r in cases.itertuples(index=False):
            old = original.get(r.gid, "").split(";") if r.gid in original else []
            new = answers.get(r.gid, "").split(";") if r.gid in answers else []
            assert sorted(old) == sorted(new) and (not old or old[0] == new[0])
            def rr(smis):
                return next((1. / pos for pos, s in enumerate(smis, 1) if identities[s] == r.key), 0.)
            base, score = rr(old), rr(new)
            rows.append(dict(gid=r.gid, key=r.key, cohort=r.cohort, regime=r.regime, weight=weight,
                             baseline=base, rr=score, delta=score-base, changed=old != new,
                             mass_eligible=False, high_library=library.get(r.gid, 0.) >= .9))
    return pd.DataFrame(rows)


def select() -> None:
    if (OUT / "selection.json").exists():
        raise RuntimeError("development choice frozen")
    hashes = frozen_inputs()
    save("design.json", dict(weights=WEIGHTS, baseline_weight=BASE_WEIGHT, input_sha256=hashes,
         change="only final-layer tail neural RRF strength; source function used verbatim",
         fixed="leader, candidates, original CUSTOM consensus, .5/.5 neural ensemble, documentation priors",
         gate="positive dev macro delta; no cohort/high-library regression; fresh confirmation CI lower >0",
         confirmation_labels_opened=False))
    frame = evaluate("dev", WEIGHTS)
    frame.to_csv(OUT / "development_per_query.csv", index=False)
    reports = {str(w): statistics(f) for w, f in frame.groupby("weight", sort=True)}
    eligible = [w for w in WEIGHTS if w != BASE_WEIGHT and reports[str(w)]["delta"] > 0
                and min(reports[str(w)]["cohort_deltas"].values()) >= -1e-12
                and reports[str(w)]["high_library_delta"] >= -1e-12]
    weight = max(eligible, key=lambda w: (reports[str(w)]["delta"], -abs(w-BASE_WEIGHT))) if eligible else BASE_WEIGHT
    assert hashes == frozen_inputs()
    save("selection.json", dict(tail_neural_weight=weight, baseline_weight=BASE_WEIGHT, arms=reports,
         input_sha256=hashes, eligible_for_confirmation=bool(eligible), confirmation_labels_opened=False,
         scoring_slots_spent=0))
    print(json.dumps(dict(selected_weight=weight, arms=reports), indent=2), flush=True)


def confirm() -> None:
    if (OUT / "confirmation_opened.json").exists() or (PROXY / "confirmation_usage.json").exists():
        raise RuntimeError("confirmation already opened; no repeated evaluation or tuning")
    selection = json.loads((OUT / "selection.json").read_text())
    assert selection["eligible_for_confirmation"], "no positive development gate"
    assert selection["input_sha256"] == frozen_inputs()
    weight = float(selection["tail_neural_weight"])
    save("confirmation_opened.json", dict(tail_neural_weight=weight,
         selection_sha256=hashlib.sha256((OUT / "selection.json").read_bytes()).hexdigest()))
    (PROXY / "confirmation_usage.json").write_text(json.dumps(dict(
        experiment="neural_tail_ab", tail_neural_weight=weight,
        selection_sha256=hashlib.sha256((OUT / "selection.json").read_bytes()).hexdigest(),
        status="opened", reuse_as_untouched_holdout=False), indent=2))
    frame = evaluate("confirm", (BASE_WEIGHT, weight))
    frame.to_csv(OUT / "confirmation_per_query.csv", index=False)
    active = frame[frame.weight.eq(weight)]
    report = statistics(active)
    delta = active.groupby("key").delta.mean().to_numpy()
    rng = np.random.default_rng(20261110)
    boot = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(5000)])
    ci = np.quantile(boot, [.025, .975]).tolist()
    passed = ci[0] > 0 and min(report["cohort_deltas"].values()) >= -1e-12 and report["high_library_delta"] >= -1e-12
    save("gate.json", dict(report, passed=bool(passed), ci95=ci, tail_neural_weight=weight,
         confirmation_labels_opened=True, scoring_slots_spent=0,
         limitation="Local neural-stage proxy; full-stack transfer requires a scored A/B."))
    print(json.dumps(dict(report, passed=bool(passed), ci95=ci), indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select", "confirm"])
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    select() if a.stage == "select" else confirm()


if __name__ == "__main__":
    main()
