#!/usr/bin/env python
"""Calibrate a fixed tail mass penalty, then confirm on untouched identities."""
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
sys.path.insert(0, str(ROOT / "assets/code_v3models/code"))
sys.path.insert(0, str(ROOT / "scripts"))
from casmi import chem  # noqa: E402
from b2_engine_rank import POOL, dedup_poolpop  # noqa: E402
from mass_rerank import MassConfig, exact_mass, mass_summary, mass_tail_order  # noqa: E402
import m3b_pilot  # noqa: E402

OUT = ROOT / "assets/b2_run/mass_prior"
OLD = ROOT / "assets/b2_run/m3b_pilot"
WEIGHTS = (0., .01, .025, .05, .10, .15)


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def reciprocal(keys, order, truth) -> float:
    return next((1./r for r,i in enumerate(order, 1) if keys[i] == truth), 0.)


def evaluate(folder: Path, weights: tuple[float, ...], selected_splits: set[str]) -> pd.DataFrame:
    pop = sum(np.load(ROOT / f"assets/pool_pop/{n}.npy").astype(float)
              for n in ("pool_lsid", "pool_lpmid"))
    schema = json.loads((folder / "feature_schema.json").read_text())
    lib_col = schema["engine_features"].index("lib_max")
    truth_frame = pd.read_parquet(folder / "queries.parquet", columns=["key", "normalized_smiles"])
    truth_smiles = truth_frame.drop_duplicates("key").set_index("key").normalized_smiles.to_dict()
    rows = []
    for path in sorted((folder / "groups").glob("*.json")):
        rec = json.loads(path.read_text())
        if rec["split"] not in selected_splits:
            continue
        data = np.load(path.with_suffix(".npz"))
        base = dedup_poolpop(data["keys"], data["pid"], data["score"], pop)[:25] if len(data["pid"]) else []
        smis, keys = data["smiles"][base], data["keys"][base]
        query = pd.DataFrame(rec["spectra"]).rename(columns={"prec": "precursor_mz", "instrument": "instrument_type"})
        summary = mass_summary(query, chem.ADDUCTS)
        truth_mass = exact_mass(truth_smiles[rec["key"]])
        truth_ppm = ((truth_mass - summary["neutral_mass"]) / summary["neutral_mass"] * 1e6
                     if truth_mass is not None and summary["neutral_mass"] is not None else None)
        baseline = reciprocal(keys, range(len(keys)), rec["key"])
        high_library = bool(base and data["x"][base[0], lib_col] >= .9)
        for weight in weights:
            config = MassConfig(weight=weight)
            order, info = mass_tail_order(smis, summary, config)
            score = reciprocal(keys, order, rec["key"])
            assert not order or order[0] == 0
            rows.append(dict(gid=rec["gid"], key=rec["key"], split=rec["split"],
                             cohort=rec["cohort"], regime=rec["regime"], weight=weight,
                             baseline=baseline, rr=score, delta=score-baseline,
                             changed=info["changed"], high_library=high_library,
                             penalised=info["penalised"], mass_eligible=summary["neutral_mass"] is not None,
                             truth_ppm=truth_ppm,
                             truth_outside_free_band=(abs(truth_ppm + 1.54) > 3 if truth_ppm is not None else False),
                             reason=info["reason"]))
    return pd.DataFrame(rows)


def select() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "selection.json").exists():
        raise RuntimeError("development choice already frozen")
    # Existing NP panel is explicitly a fitting anchor, not confirmation data.
    frame = evaluate(OLD, WEIGHTS, {"dev", "np_panel"})
    frame.to_csv(OUT / "development_per_query.csv", index=False)
    reports = {}
    for weight, f in frame.groupby("weight", sort=True):
        per_identity = f.groupby("key")[["rr", "baseline", "delta"]].mean()
        cohorts = f.groupby(["cohort", "key"]).delta.mean().groupby("cohort").mean().to_dict()
        high = f[f.high_library].delta.mean()
        eligible_mass = f[f.mass_eligible]
        reports[str(weight)] = dict(mrr=float(per_identity.rr.mean()), delta=float(per_identity.delta.mean()),
                                    changed_queries=int(f.changed.sum()), cohort_deltas=cohorts,
                                    high_library_delta=float(high) if np.isfinite(high) else 0.,
                                    truth_outside_band_rate=float(eligible_mass.truth_outside_free_band.mean()) if len(eligible_mass) else None)
    eligible = [(w, reports[str(w)]) for w in WEIGHTS if w > 0
                and reports[str(w)]["delta"] > 0
                and all(x >= -1e-12 for x in reports[str(w)]["cohort_deltas"].values())
                and reports[str(w)]["high_library_delta"] >= -1e-12]
    best = max(eligible, key=lambda v: (v[1]["delta"], -v[0]))[0] if eligible else 0.
    report = dict(config=asdict(MassConfig(weight=best)), arms=reports,
                  development="M3b dev + familiar NP fitting panel; M3b test excluded",
                  eligible_for_confirmation=best > 0,
                  policy="timsTOF only; ranks 2..25; rank 1 and candidate sets fixed; no retrieval change")
    save(OUT / "selection.json", report)
    print(json.dumps(report, indent=2), flush=True)


def prepare(n: int) -> None:
    selection = json.loads((OUT / "selection.json").read_text())
    assert selection["eligible_for_confirmation"], "no development gain; no confirmation job needed"
    if (OUT / "manifest.json").exists():
        raise RuntimeError("fresh confirmation already prepared")
    st = m3b_pilot.tables()
    scaffold = pd.read_parquet(ROOT / "assets/foldsafe_kit/structures.parquet",
                               columns=["inchikey14", "scaffold_group"]).drop_duplicates("inchikey14")
    st = st.merge(scaffold, on="inchikey14", how="left", validate="one_to_one")
    old = pd.read_parquet(OLD / "identities.parquet")
    pool = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key"])
    candidates = st[(st.fold == "hold") & st.mass.between(230, 460)
                    & ~st.key.isin(old.key) & ~st.scaffold_group.isin(old.scaffold_group)
                    & st.key.isin(pool.key)].sort_values("n_spec", ascending=False).drop_duplicates("key").copy()
    np_mask = sum(1 << i for i in (2, 3, 4, 5, 6, 7, 10))
    candidates = candidates[(candidates.n_tims > 0) | ((candidates.libmask.astype(np.int64) & np_mask) != 0)]
    candidates["cohort"] = np.where(candidates.n_tims > 0, "tims_synthetic", "public_np_proxy")
    selected = pd.concat([candidates[candidates.cohort == c].sample(n//2, random_state=20261107)
                          for c in ("tims_synthetic", "public_np_proxy")], ignore_index=True)
    assert len(selected) == n and not set(selected.scaffold_group) & set(old.scaffold_group)
    selected["head_split"] = "confirm"
    selected.to_parquet(OUT / "identities.parquet", index=False)
    wanted = st[st.key.isin(selected.key)]
    cols = ["ingest_lib", "inchikey14", "normalized_smiles", "instrument_type", "adduct", "ionization_mode",
            "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    q = pd.read_parquet(ROOT / "data/extracted/train.parquet", columns=cols,
                        filters=[("inchikey14", "in", wanted.inchikey14.tolist())])
    q["key"] = q.inchikey14.map(st.set_index("inchikey14").key)
    metric = pd.read_parquet(ROOT / "weights/metric_keys.parquet", columns=["normalized_smiles", "metric_key"])
    official = q.normalized_smiles.map(metric.set_index("normalized_smiles").metric_key)
    assert np.array_equal(q.key, official), "metric identity mismatch"
    selected = selected.set_index("key")
    result = []
    from casmi.build import LIB_IX
    for key, g in q.groupby("key", sort=True):
        info = selected.loc[key]
        source = "enveda-180" if info.cohort == "tims_synthetic" else g.ingest_lib.value_counts().index[0]
        g = g[g.ingest_lib == source].copy()
        g["ce_tag"] = g.collision_energy_ev.map(str)
        g = g.drop_duplicates(["adduct", "ionization_mode", "ce_tag"]).head(6)
        for r in g.to_dict("records"):
            r.update(split="confirm", cohort=info.cohort, source_lib=LIB_IX[source])
            result.append(r)
    pd.DataFrame(result).drop(columns="ce_tag").to_parquet(OUT / "queries.parquet", index=False)
    old_manifest = json.loads((OLD / "manifest.json").read_text())
    save(OUT / "manifest.json", dict(checkpoint_sha256=old_manifest["checkpoint_sha256"], n=n,
         config=selection["config"], seed=20261107,
         exclusion="all previous 950 identities AND scaffold groups; FPNet hold fold only",
         caveat="fold-safe candidate proxy; not independent CV of the entire 0.473 public stack"))
    print("fresh confirmation prepared:", len(selected), "identities", flush=True)


def confirm() -> None:
    if (OUT / "gate.json").exists():
        raise RuntimeError("confirmation already opened; do not tune on it")
    selection = json.loads((OUT / "selection.json").read_text())
    if not selection["eligible_for_confirmation"]:
        raise RuntimeError("no development gain; confirmation is not authorized by the gate")
    config = selection["config"]
    weight = float(config["weight"])
    frame = evaluate(OUT, (0., weight), {"confirm"})
    frame.to_csv(OUT / "confirmation_per_query.csv", index=False)
    active = frame[frame.weight == weight]
    identity = active.groupby("key").delta.mean()
    rng = np.random.default_rng(20261107)
    boot = np.array([rng.choice(identity.to_numpy(), len(identity), replace=True).mean() for _ in range(5000)])
    ci = np.quantile(boot, [.025, .975]).tolist()
    cohort = active.groupby(["cohort", "key"]).delta.mean().groupby("cohort").mean().to_dict()
    high = active[active.high_library].delta.mean()
    passed = ci[0] > 0 and all(v >= -1e-12 for v in cohort.values()) and (not np.isfinite(high) or high >= -1e-12)
    report = dict(passed=bool(passed), config=config, n_identities=len(identity),
                  delta=float(identity.mean()), ci95=ci, cohort_deltas=cohort,
                  high_library_delta=float(high) if np.isfinite(high) else 0.,
                  changed_queries=int(active.changed.sum()), improved_identities=int((identity>0).sum()),
                  worsened_identities=int((identity<0).sum()), top1_changed=0,
                  truth_outside_band_rate_by_cohort=active[active.mass_eligible].groupby("cohort").truth_outside_free_band.mean().to_dict(),
                  caveat="proxy confirmation only; scored A/B needed for transfer to 0.473")
    save(OUT / "gate.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["select", "prepare", "features", "confirm"])
    p.add_argument("--n", type=int, default=400)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "select": select()
    elif a.stage == "prepare": prepare(a.n)
    elif a.stage == "features":
        m3b_pilot.OUT = OUT
        m3b_pilot.features()
    else: confirm()


if __name__ == "__main__":
    main()
