#!/usr/bin/env python
"""Development-select and once-confirm a mass tail overlay on the neural proxy."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "assets/code_v3models/code")]
from casmi import chem  # noqa: E402
from mass_rerank import MassConfig, mass_summary, mass_tail_order  # noqa: E402

PROXY = ROOT / "assets/b2_run/neural_proxy"
OUT = ROOT / "assets/b2_run/neural_mass_ab"
WEIGHTS = (0., .01, .025, .05, .10, .15)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name: str, data) -> None:
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def inputs() -> dict:
    names = ("manifest.json", "parity.json", "cases.parquet", "case_queries.parquet",
             "late/submission.csv", "candidate_identities.json", "neural_v1.parquet")
    return {n: sha(PROXY / n) for n in names} | {"mass_policy": sha(ROOT / "scripts/mass_rerank.py")}


def evaluate(split: str, weights: tuple[float, ...]) -> pd.DataFrame:
    assert json.loads((PROXY / "parity.json").read_text())["passed"]
    cases = pd.read_parquet(PROXY / "cases.parquet")
    cases = cases[cases.split.eq(split)].copy()
    assert len(cases), split
    query = pd.read_parquet(PROXY / "case_queries.parquet")
    query = query[query.molecule_id.isin(cases.gid)]
    summaries = {mid: mass_summary(g, chem.ADDUCTS) for mid, g in query.groupby("molecule_id", sort=False)}
    answers = pd.read_csv(PROXY / "late/submission.csv", dtype=str).set_index("molecule_id").smiles.to_dict()
    identity = json.loads((PROXY / "candidate_identities.json").read_text())
    nf = pd.read_parquet(PROXY / "neural_v1.parquet", columns=["molecule_id", "library_max"])
    library = nf.groupby("molecule_id").library_max.max().to_dict()
    rows = []
    for r in cases.itertuples(index=False):
        smis = answers[r.gid].split(";") if r.gid in answers else []
        keys = [identity[s] for s in smis]
        def rr(order):
            return next((1. / rank for rank, i in enumerate(order, 1) if keys[i] == r.key), 0.)
        baseline = rr(range(len(keys)))
        summary = summaries.get(r.gid, dict(neutral_mass=None, spread_ppm=None))
        for weight in weights:
            order, report = mass_tail_order(smis, summary, MassConfig(weight=weight))
            assert sorted(order) == list(range(len(smis)))
            assert not order or order[0] == 0
            score = rr(order)
            rows.append(dict(gid=r.gid, key=r.key, cohort=r.cohort, regime=r.regime, weight=weight,
                             baseline=baseline, rr=score, delta=score-baseline, changed=report["changed"],
                             mass_eligible=summary["neutral_mass"] is not None,
                             high_library=library.get(r.gid, 0.) >= .9, reason=report["reason"],
                             truth_present=baseline > 0, truth_in_tail=0 < baseline < 1,
                             penalised=report["penalised"]))
    return pd.DataFrame(rows)


def statistics(frame: pd.DataFrame) -> dict:
    identity = frame.groupby("key")[["rr", "baseline", "delta"]].mean()
    high = frame.loc[frame.high_library, "delta"].mean()
    return dict(identities=len(identity), cases=len(frame), mrr=float(identity.rr.mean()),
                baseline=float(identity.baseline.mean()), delta=float(identity.delta.mean()),
                improved_identities=int(identity.delta.gt(0).sum()),
                worsened_identities=int(identity.delta.lt(0).sum()), changed_queries=int(frame.changed.sum()),
                mass_eligible_queries=int(frame.mass_eligible.sum()),
                cohort_deltas=frame.groupby(["cohort", "key"]).delta.mean().groupby("cohort").mean().to_dict(),
                high_library_delta=float(high) if np.isfinite(high) else 0.)


def select() -> None:
    if (OUT / "selection.json").exists():
        raise RuntimeError("development choice frozen; do not overwrite")
    frozen_inputs = inputs()
    save("design.json", dict(weights=WEIGHTS, input_sha256=frozen_inputs,
         policy="same standalone mass-tail policy as previous trial, applied after neural+documentation final order",
         constraints="rank1 and candidate membership fixed; timsTOF only; 5ppm mass-spread guard",
         gate="positive dev macro delta, nonnegative cohort and high-library deltas; confirm CI lower >0",
         confirmation_labels_opened=False))
    frame = evaluate("dev", WEIGHTS)
    frame.to_csv(OUT / "development_per_query.csv", index=False)
    reports = {str(w): statistics(f) for w, f in frame.groupby("weight", sort=True)}
    eligible = [w for w in WEIGHTS if w > 0 and reports[str(w)]["delta"] > 0
                and min(reports[str(w)]["cohort_deltas"].values()) >= -1e-12
                and reports[str(w)]["high_library_delta"] >= -1e-12]
    weight = max(eligible, key=lambda w: (reports[str(w)]["delta"], -w)) if eligible else 0.
    assert frozen_inputs == inputs(), "proxy inputs changed during sweep"
    save("selection.json", dict(config=asdict(MassConfig(weight=weight)), arms=reports,
         input_sha256=frozen_inputs, eligible_for_confirmation=bool(eligible),
         confirmation_labels_opened=False, scoring_slots_spent=0))
    print(json.dumps({"selected_weight": weight, "arms": reports}, indent=2), flush=True)


def confirm() -> None:
    if (OUT / "confirmation_opened.json").exists() or (PROXY / "confirmation_usage.json").exists():
        raise RuntimeError("confirmation already opened; no further tuning")
    selection = json.loads((OUT / "selection.json").read_text())
    assert selection["eligible_for_confirmation"], "no positive development gate; leave confirmation unopened"
    assert selection["input_sha256"] == inputs(), "frozen proxy changed"
    weight = float(selection["config"]["weight"])
    # Record the opening before computing results, so an interrupted run is auditable.
    save("confirmation_opened.json", dict(config=selection["config"], selection_sha256=sha(OUT / "selection.json")))
    (PROXY / "confirmation_usage.json").write_text(json.dumps(dict(
        experiment="neural_mass_ab", selection_sha256=sha(OUT / "selection.json"),
        status="opened", reuse_as_untouched_holdout=False), indent=2))
    frame = evaluate("confirm", (weight,))
    frame.to_csv(OUT / "confirmation_per_query.csv", index=False)
    report = statistics(frame)
    values = frame.groupby("key").delta.mean().to_numpy()
    rng = np.random.default_rng(20261109)
    boots = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(5000)])
    ci = np.quantile(boots, [.025, .975]).tolist()
    passed = ci[0] > 0 and min(report["cohort_deltas"].values()) >= -1e-12 and report["high_library_delta"] >= -1e-12
    save("gate.json", dict(report, passed=bool(passed), ci95=ci, config=selection["config"],
         confirmation_labels_opened=True, scoring_slots_spent=0,
         limitation="Query-excluded neural-stage proxy; a scored A/B is required to establish full-stack transfer."))
    print(json.dumps(dict(report, passed=bool(passed), ci95=ci), indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select", "confirm"])
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    select() if a.stage == "select" else confirm()


if __name__ == "__main__":
    main()
