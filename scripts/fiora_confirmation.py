#!/usr/bin/env python
"""Open the one frozen FIORA component confirmation after positive development."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from fiora_train import ROOT, OUT, save, sha


def prepare() -> None:
    if (OUT / "confirmation_opened.json").exists():
        raise RuntimeError("confirmation already opened; reuse saved queries, never resample")
    gate = json.loads((OUT / "development_gate.json").read_text())
    assert gate["passed"]
    selected = json.loads((OUT / "selection.json").read_text())
    assert sha(OUT / "best_state.pt") == selected["state_sha256"]
    save(OUT / "confirmation_frozen.json", dict(weight=gate["selected"]["weight"], state_sha256=selected["state_sha256"],
         model_params_sha256=sha(OUT / "best_params.json"), source_sha256=sha(ROOT / "scripts/fiora_rank.py"),
         gate="delta>0, paired identity-bootstrap95 lower>0, NP delta>0, synthetic delta>=0",
         bootstrap_seed=20261110, bootstrap_samples=10000,
         scope="600 identities, engine-only query-excluded proxy; public ranker overlap unknown; not independent full-stack CV"))
    views = pd.read_parquet(OUT / "view_manifest.parquet").query('split == "confirm"').set_index("row_id")
    ids = pd.read_parquet(OUT / "identities.parquet").query('split == "confirm"')
    assert len(ids) == 600 and set(views.key) == set(ids.key)
    save(OUT / "confirmation_opened.json", dict(status="OPENED ONCE for frozen .25 FIORA ranking", frozen_sha256=sha(OUT / "confirmation_frozen.json")))
    # Register before reading outcomes; interrupted execution must not make this
    # population appear fresh to another experiment.
    ids.to_parquet(OUT / "confirmation_identities.parquet", index=False)
    usage_path = ROOT / "assets/b2_run/validation_usage.json"
    usage = json.loads(usage_path.read_text())
    usage["populations"].append(dict(identities="assets/b2_run/fiora_train_v1/confirmation_identities.parquet", status="OPENED for frozen FIORA .25 confirmation"))
    for item in usage.get("reservations", []):
        if item["identities"] == "assets/b2_run/fiora_train_v1/identities.parquet": item["status"] = "OPENED once for frozen FIORA confirmation"
    save(usage_path, usage)
    cols = ["inchikey14", "normalized_smiles", "ingest_lib", "instrument_type", "adduct", "collision_energy_ev", "precursor_mz", "ionization_mode", "ms2_mzs", "ms2_normalized_intensities"]
    chunks, offset = [], 0
    for batch in pq.ParquetFile(ROOT / "data/extracted/train.parquet").iter_batches(batch_size=16384, columns=cols):
        rid = np.arange(offset, offset+len(batch)); offset += len(batch)
        mask = np.isin(rid, views.index.to_numpy())
        if mask.any():
            b = batch.filter(mask).to_pandas(); b["row_id"] = rid[mask]; chunks.append(b)
    q = pd.concat(chunks, ignore_index=True).merge(views.reset_index()[["row_id", "key", "ce", "instrument", "cohort", "split"]], on="row_id", validate="one_to_one")
    assert len(q) == len(views)
    q.to_parquet(OUT / "confirmation_queries.parquet", index=False)
    print("CONFIRMATION PREPARED", len(ids), "identities", len(q), "spectra", flush=True)


def evaluate() -> None:
    if (OUT / "confirmation_gate.json").exists(): raise RuntimeError("confirmation evaluated already")
    frozen = json.loads((OUT / "confirmation_frozen.json").read_text())
    assert sha(OUT / "best_state.pt") == frozen["state_sha256"]
    assert sha(ROOT / "scripts/fiora_rank.py") == frozen["source_sha256"]
    paths = sorted((OUT / "confirmation/scores").glob("*.json")); assert len(paths) == 600
    rows = []
    for path in paths:
        item = json.loads(path.read_text()); c = item["candidates"]
        for weight in (0., frozen["weight"]):
            if item["fallback"] or not c:
                keys = item["original"]["engine_keys"]
            else:
                keys = [r["metric_key"] for r in c]
                group = [i for i,r in enumerate(c) if r["formula"] == c[0]["formula"]]
                values = np.array([c[i]["fiora"] for i in group]); z = (values-values.mean())/(values.std()+1e-9)
                order = np.argsort(-(-np.log1p(np.asarray(group))+weight*z), kind="stable")
                output = keys.copy()
                for i,j in zip(group,order): output[i] = keys[group[j]]
                keys = output
            seen = set(); keys = [k for k in keys if not (k in seen or seen.add(k))]
            rr = next((1./i for i,k in enumerate(keys[:25],1) if k == item["key"]), 0.)
            rows.append(dict(key=item["key"], cohort=item["cohort"], weight=weight, rr=rr, fallback=item["fallback"]))
    frame = pd.DataFrame(rows); frame.to_csv(OUT / "confirmation_per_query.csv", index=False)
    base = frame.query("weight == 0").set_index("key").rr
    g = frame[frame.weight.ne(0)].copy(); g["baseline"] = g.key.map(base); g["delta"] = g.rr-g.baseline
    a = g.delta.to_numpy(); rng = np.random.default_rng(frozen["bootstrap_seed"])
    boot = a[rng.integers(0,len(a),size=(10000,len(a)))].mean(axis=1)
    ci = np.quantile(boot,[.025,.975]).tolist(); cohorts = g.groupby("cohort").delta.mean().to_dict()
    passed = a.mean()>0 and ci[0]>0 and cohorts["public_np_proxy"]>0 and cohorts["tims_synthetic"]>=0
    save(OUT / "confirmation_gate.json", dict(identities=len(g), weight=frozen["weight"], baseline=float(g.baseline.mean()), mrr=float(g.rr.mean()),
         delta=float(a.mean()), ci95=ci, cohort_deltas=cohorts, up=int((a>0).sum()), down=int((a<0).sum()),
         fixed_heads=int(((g.baseline<1)&g.rr.eq(1)).sum()), broken_heads=int((g.baseline.eq(1)&(g.rr<1)).sum()),
         passed=bool(passed), confirmation_opened=True, scope=frozen["scope"]))
    print((OUT / "confirmation_gate.json").read_text(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["prepare", "evaluate"]); a = p.parse_args()
    {"prepare":prepare,"evaluate":evaluate}[a.stage]()
