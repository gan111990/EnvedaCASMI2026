#!/usr/bin/env python
"""Resumable fold-safe ranker pilot: prepare -> features -> simulate -> fit.

All head splits come from FPNet's excluded fold, with scaffold-disjoint head
splits. NP examples are a separate, already-familiar development panel. No
competition data is sent to a service. No Kaggle submission is made here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assets/code_v3models/code"))
sys.path.insert(0, str(ROOT / "scripts"))
from b2_engine_rank import (  # noqa: E402
    MODELS, POOL, _order_scores, dedup_order, dedup_poolpop, load_stack,
    spectra_and_target,
)

OUT = ROOT / "assets/b2_run/m3b_pilot"
WORK = ROOT / "assets/b2_run/cache_audit/metadata_work"
CKPT = ROOT / "assets/ckpts/fpnet_fold0_last.pt"
SEED = 20261106


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def tables():
    st = pd.read_parquet(POOL / "train_structs.parquet")
    split = pd.read_parquet(ROOT / "assets/ckpts/split.parquet")
    st = st.merge(split, on="sid", how="left", validate="one_to_one")
    st["fold"] = st.fold.fillna("train")
    assert st.groupby("key").fold.nunique().max() == 1
    assert np.array_equal(st.sid.to_numpy(), np.arange(len(st)))
    return st


def prepare(ntrain: int, ndev: int, ntest: int) -> None:
    from casmi.build import LIB_IX

    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "manifest.json").exists():
        raise RuntimeError("manifest exists; use saved split or a new output directory")
    expected = json.loads((ROOT / "assets/ckpts/MANIFEST.json").read_text())
    digest = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    assert digest == expected["ckpt_shas"][CKPT.name]
    st = tables()
    scaff = pd.read_parquet(ROOT / "assets/foldsafe_kit/structures.parquet",
                           columns=["inchikey14", "scaffold_group"])
    scaff = scaff.drop_duplicates("inchikey14").set_index("inchikey14").scaffold_group
    st["scaffold_group"] = st.inchikey14.map(scaff)
    assert st.scaffold_group.notna().all()
    assert st.groupby("key").scaffold_group.nunique().max() == 1
    # Every selected query must have an in-pool structure before class-3 removal.
    pool = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key"])
    held = st[(st.fold == "hold") & st.mass.between(230, 460) & st.key.isin(pool.key)]
    # Use one SID only to choose a query spelling, but hide ALL SIDs of its key.
    held = held.sort_values("n_spec", ascending=False).drop_duplicates("key").copy()
    held["cohort"] = np.where(held.n_tims > 0, "tims_synthetic", "public_np_proxy")
    np_mask = sum(1 << i for i in (2, 3, 4, 5, 6, 7, 10))
    held = held[(held.n_tims > 0) | ((held.libmask.astype(np.int64) & np_mask) != 0)]
    def head_split(group):
        value = int(hashlib.sha256(f"{SEED}:{int(group)}".encode()).hexdigest()[:8], 16) % 100
        return "train" if value < 60 else "dev" if value < 75 else "test"
    held["head_split"] = held.scaffold_group.map(head_split)
    chosen = []
    for split, count in (("train", ntrain), ("dev", ndev), ("test", ntest)):
        for cohort in ("tims_synthetic", "public_np_proxy"):
            candidates = held[(held.head_split == split) & (held.cohort == cohort)]
            take = count // 2 + int(cohort == "tims_synthetic" and count % 2)
            assert len(candidates) >= take, (split, cohort, len(candidates), take)
            chosen.append(candidates.sample(take, random_state=SEED))
    selected = pd.concat(chosen, ignore_index=True)
    assert selected.groupby("scaffold_group").head_split.nunique().max() == 1
    np_keys = set(st.loc[st.fold == "np", "key"])
    panel = st[st.key.isin(np_keys)].drop_duplicates("key").copy()
    panel["head_split"] = "np_panel"
    panel["cohort"] = "np_tims"
    selected = pd.concat([selected, panel], ignore_index=True)
    selected.to_parquet(OUT / "identities.parquet", index=False)
    # Filter by all spellings of selected identities so tautomer aliases stay grouped.
    wanted = st[st.key.isin(selected.key)]
    columns = ["ingest_lib", "inchikey14", "normalized_smiles", "instrument_type",
               "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev",
               "ms2_mzs", "ms2_normalized_intensities"]
    q = pd.read_parquet(ROOT / "data/extracted/train.parquet", columns=columns,
                        filters=[("inchikey14", "in", wanted.inchikey14.tolist())])
    q["key"] = q.inchikey14.map(st.set_index("inchikey14").key)
    metric = pd.read_parquet(ROOT / "weights/metric_keys.parquet",
                             columns=["normalized_smiles", "metric_key"])
    official = q.normalized_smiles.map(metric.set_index("normalized_smiles").metric_key)
    assert np.array_equal(q.key.to_numpy(), official.to_numpy()), "selected metric identity mismatch"
    identities = selected.set_index("key")
    rows = []
    for key, g in q.groupby("key", sort=True):
        info = identities.loc[key]
        if info.head_split == "np_panel":
            source = "enveda-np-examples"
        elif info.cohort == "tims_synthetic":
            source = "enveda-180"
        else:
            source = g.ingest_lib.value_counts().index[0]
        g = g[g.ingest_lib == source]
        # Limit duplicated energy/adduct views; preserve both polarities if present.
        g = g.copy()
        g["ce_tag"] = g.collision_energy_ev.map(lambda v: str(v))
        g = g.drop_duplicates(["adduct", "ionization_mode", "ce_tag"]).head(6)
        if g.empty:
            raise RuntimeError(f"query selection empty: {key}")
        for r in g.to_dict("records"):
            r["split"] = info.head_split
            r["cohort"] = info.cohort
            r["source_lib"] = LIB_IX[source]
            rows.append(r)
    queries = pd.DataFrame(rows).drop(columns=["ce_tag"])
    queries.to_parquet(OUT / "queries.parquet", index=False)
    manifest = dict(seed=SEED, ntrain=ntrain, ndev=ndev, ntest=ntest,
                    checkpoint=str(CKPT.relative_to(ROOT)), checkpoint_sha256=digest,
                    feature_backbone="foldsafe_0_only", cache="raw_with_restored_metadata",
                    head_split="scaffold-group hash, all head queries from FPNet hold fold",
                    reference_exclusion="all FPNet hold and NP identities; aliases included",
                    simulators="frozen public pretrained; molecule-training overlap not established",
                    simulator_shortlist="top 60 unique identities by fold-safe FP dot score; no truth injection",
                    group_policy="full candidate groups; zero-candidate evaluation queries retained",
                    counts=selected.groupby(["head_split", "cohort"]).size().to_dict())
    manifest["counts"] = {"/".join(k): int(v) for k, v in manifest["counts"].items()}
    write_json(OUT / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def query_spectra(g):
    result = []
    for r in g.itertuples(index=False):
        ce = np.atleast_1d(np.asarray(r.collision_energy_ev if r.collision_energy_ev is not None else [], float))
        result.append(dict(mz=[float(x) for x in r.ms2_mzs],
                           it=[float(x) for x in r.ms2_normalized_intensities],
                           prec=float(r.precursor_mz), adduct=str(r.adduct),
                           mode=str(r.ionization_mode), instrument=str(r.instrument_type),
                           ce_ev=[float(x) for x in ce if np.isfinite(x)]))
    return result


def features(limit: int = 0) -> None:
    from casmi.engine import FEATURES, COL
    from b2_sim_rerank_ab import n1a_proxies

    manifest = json.loads((OUT / "manifest.json").read_text())
    assert hashlib.sha256(CKPT.read_bytes()).hexdigest() == manifest["checkpoint_sha256"]
    engine, ranker = load_stack(WORK, [str(CKPT)], str(MODELS / "ranker_0.pkl"))
    q = pd.read_parquet(OUT / "queries.parquet")
    st = tables()
    spec_keys = st.key.to_numpy()[engine.L.sid]
    hidden = set(st.loc[st.fold != "train", "key"])
    # np.isin on object strings can take the O(rows * keys) path. Hash on the
    # structure table once, then gather by integer SID for spectrum alignment.
    excluded = st.key.isin(hidden).to_numpy()[engine.L.sid]
    assert not set(spec_keys[~excluded]) & hidden
    print("reference exclusion:", len(hidden), "identities;", int(excluded.sum()), "spectra", flush=True)
    pop = np.stack([np.load(ROOT / f"assets/pool_pop/{name}.npy").astype(np.float32)
                    for name in ("pool_lsid", "pool_lpmid")], axis=1)
    dest = OUT / "groups"
    dest.mkdir(exist_ok=True)
    jobs = []
    key_libraries = {}
    for k, libmask in zip(st.key, st.libmask):
        key_libraries[k] = key_libraries.get(k, 0) | int(libmask)
    for key, g in q.groupby("key", sort=True):
        for regime in ("hidden_full", "generated_single"):
            jobs.append((key, regime, g if regime == "hidden_full" else g.head(1)))
        # A known-library control keeps only OTHER-source reference spectra.
        if g.split.iloc[0] != "np_panel":
            other = key_libraries[key] & ~(1 << int(g.source_lib.iloc[0]))
            if other:
                jobs.append((key, "known_other_source", g))
    if limit:
        jobs = jobs[:limit]
    t0 = time.time()
    for i, (key, regime, g) in enumerate(jobs):
        gid = f"{key}_{regime}"
        target_path = dest / f"{gid}.npz"
        if target_path.exists() and target_path.with_suffix(".json").exists():
            continue
        mask = excluded
        if regime == "known_other_source":
            mask = excluded.copy()
            mask[(spec_keys == key) & (engine.L.lib != int(g.source_lib.iloc[0]))] = False
        else:
            assert np.all(mask[spec_keys == key])
        spectra, mass = spectra_and_target(g)
        drop = engine.pool.key2pid.get(key, -1) if regime == "generated_single" else -1
        c, x, info = engine.run(spectra, mass, exclude=mask, drop_pid=drop)
        score = _order_scores(x, FEATURES, ranker) if len(c.pid) else np.zeros(0)
        pid = np.asarray(c.pid)
        popularity = np.full((len(pid), 2), np.nan, np.float32)
        popularity[pid >= 0] = pop[pid[pid >= 0]]
        ids = dedup_order(c.key, x[:, COL["fz"]])[:60] if len(pid) else []
        smis = [str(c.smiles[j]) for j in ids]
        sp = query_spectra(g)
        ice_sp = [s for s in sp if s["mode"] == "positive" and s["adduct"] in ("[M+H]+", "[M+Na]+")]
        gl_sp = [s for s in sp if s["mode"] == "positive" and s["adduct"] == "[M+H]+"]
        gl_sp = gl_sp or n1a_proxies(sp)
        rec = dict(gid=gid, key=key, split=str(g.split.iloc[0]), cohort=str(g.cohort.iloc[0]),
                   regime=regime, spectra=sp, ice_spectra=ice_sp, gl_spectra=gl_sp,
                   sim_candidates=smis, candidate_recall=key in c.key,
                   n_cand=len(pid), n_gen=int(info.get("n_gen", 0)))
        np.savez_compressed(target_path, x=x, score=score, pid=pid,
                            keys=np.asarray(c.key, dtype=str), smiles=np.asarray(c.smiles, dtype=str),
                            y=np.asarray([k == key for k in c.key], np.int8), pop=popularity)
        write_json(dest / f"{gid}.json", rec)
        if (i + 1) % 25 == 0 or i + 1 == len(jobs):
            elapsed = time.time() - t0
            print(f"features {i+1}/{len(jobs)} {elapsed:.0f}s ETA={elapsed/(i+1)*(len(jobs)-i-1):.0f}s", flush=True)
    write_json(OUT / "feature_schema.json", dict(engine_features=FEATURES,
                                               control_features=ranker.features, n_jobs=len(jobs)))
    print("FEATURES COMPLETE", len(jobs), flush=True)


def simulate(which: str, chunk_size: int = 40, watch_pid: int = 0) -> None:
    sys.path.insert(0, str(ROOT / "assets/iceberg"))
    sys.path.insert(0, str(ROOT / "assets/glacier"))
    import fuse
    import gl_fuse

    dest = OUT / "sim" / which
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    done = 0
    while True:
        paths = sorted((OUT / "groups").glob("*.json"))
        pending = [p for p in paths if not (dest / p.name).exists()]
        alive = False
        if watch_pid:
            try:
                os.kill(watch_pid, 0)
                alive = True
            except ProcessLookupError:
                pass
        if len(pending) < chunk_size and alive:
            time.sleep(2)
            continue
        if not pending:
            schema = json.loads((OUT / "feature_schema.json").read_text())
            assert len(paths) == schema["n_jobs"], "feature process ended before completion"
            break
        chunk = [json.loads(p.read_text()) for p in pending[:chunk_size]]
        items = [dict(mid=r["gid"], spectra=r[f"{which}_spectra"], cands=r["sim_candidates"])
                 for r in chunk if r[f"{which}_spectra"] and r["sim_candidates"]]
        scores = {}
        if items:
            common = dict(workdir=str(dest / "work"), device="cuda", budget_s=3600,
                          site=str(ROOT / "assets/b2_run/sim_ab/ice_site"))
            if which == "ice":
                scores = fuse.run_ice(str(ROOT / "assets/iceberg"), items, **common)
            else:
                scores = gl_fuse.run_gl(str(ROOT / "assets/glacier"), items, **common,
                                       wheels=str(ROOT / "assets/iceberg/wheels"), extra_args=["--any-rdkit"])
            missing = {r["mid"] for r in items} - set(scores)
            if missing:
                raise RuntimeError(f"{which} runner omitted {len(missing)} queries; refusing silent feature loss")
        for r in chunk:
            write_json(dest / f"{r['gid']}.json", scores.get(r["gid"], {}))
        done += len(chunk)
        elapsed = time.time() - t0
        print(f"{which} processed {done}; currently queued {len(pending)-len(chunk)}; "
              f"{elapsed:.0f}s", flush=True)
    print(which, "COMPLETE", flush=True)


def rr(keys, score, truth) -> float:
    for rank, i in enumerate(dedup_order(keys, score), 1):
        if keys[i] == truth:
            return 1.0 / rank if rank <= 25 else 0.0
    return 0.0


def grouped_mrr(pred: np.ndarray, labels: np.ndarray, sizes: np.ndarray) -> float:
    """Mean reciprocal rank, counting truth-absent candidate groups as zero."""
    assert int(np.sum(sizes)) == len(pred) == len(labels)
    start, vals = 0, []
    for n in sizes:
        order = np.argsort(-pred[start:start+n], kind="stable")
        hit = np.flatnonzero(labels[start:start+n][order] > 0)
        vals.append(1.0/(hit[0]+1) if len(hit) and hit[0] < 25 else 0.0)
        start += n
    return float(np.mean(vals))


def fit() -> None:
    import lightgbm as lgb

    if (OUT / "gate.json").exists():
        raise RuntimeError("pilot test already opened; preserve frozen results and use a fresh confirmation set")
    schema = json.loads((OUT / "feature_schema.json").read_text())
    pos = {n: i for i, n in enumerate(schema["engine_features"])}
    control_cols = [pos[n] for n in schema["control_features"]]
    xs, ys, groups, records, raw, keys_all = [], [], [], [], [], []
    for path in sorted((OUT / "groups").glob("*.npz")):
        rec = json.loads(path.with_suffix(".json").read_text())
        d = np.load(path)
        n = len(d["y"])
        extra = [d["pop"], (d["pid"] >= 0).astype(np.float32)[:, None]]
        for which in ("ice", "gl"):
            sc = json.loads((OUT / "sim" / which / f"{path.stem}.json").read_text())
            v = np.array([sc.get(s) if sc.get(s) is not None else np.nan for s in d["smiles"]], np.float32)
            ok = np.isfinite(v)
            z = np.full(n, np.nan, np.float32)
            rank = np.full(n, np.nan, np.float32)
            if ok.any():
                z[ok] = (v[ok] - v[ok].mean()) / (v[ok].std() + 1e-9)
                idx = np.where(ok)[0]
                rank[idx[np.argsort(-v[ok], kind="stable")]] = np.arange(ok.sum()) / max(1, ok.sum()-1)
            extra.append(np.column_stack([v, z, rank, ok.astype(float), np.full(n, ok.sum())]))
        x = np.column_stack([d["x"][:, control_cols]] + extra).astype(np.float32)
        xs.append(x); ys.append(d["y"]); groups.append(n); records.append(rec)
        raw.append(d["score"]); keys_all.append(d["keys"])
    assert len(records) == schema["n_jobs"], "feature extraction incomplete"
    X = np.concatenate(xs); y = np.concatenate(ys)
    counts = np.array(groups)
    offsets = np.r_[0, np.cumsum(counts)]
    split = np.array([r["split"] for r in records])
    train_groups = np.where((split == "train") & (counts > 0))[0]
    dev_groups = np.where((split == "dev") & (counts > 0))[0]
    def dataset(gids, cols):
        rows = np.concatenate([np.arange(offsets[i], offsets[i+1]) for i in gids])
        return lgb.Dataset(X[rows, :cols], label=y[rows], group=counts[gids], free_raw_data=False)
    def metric(pred, ds):
        return "mrr25", grouped_mrr(pred, ds.get_label(), ds.get_group()), True
    predictions = {"public_ranker": raw}
    pop = sum(np.load(ROOT / f"assets/pool_pop/{n}.npy").astype(float) for n in ("pool_lsid", "pool_lpmid"))
    # Frozen public ranker is an operational comparator; its fold provenance is unknown.
    predictions["public_ranker_pop"] = []
    for path, rec, score in zip(sorted((OUT / "groups").glob("*.npz")), records, raw):
        d = np.load(path)
        order = dedup_poolpop(d["keys"], d["pid"], score, pop) if len(score) else []
        s = np.full(len(score), -1e9)
        for r, i in enumerate(order): s[i] = -r
        predictions["public_ranker_pop"].append(s)
    params = dict(objective="lambdarank", metric="None", label_gain=[0, 1],
                  lambdarank_truncation_level=30, learning_rate=.03, num_leaves=15,
                  min_data_in_leaf=80, lambda_l2=5., feature_fraction=.8,
                  bagging_fraction=.8, bagging_freq=1, num_threads=8, verbosity=-1,
                  seed=SEED, deterministic=True, force_col_wise=True)
    names = schema["control_features"] + ["pool_lsid", "pool_lpmid", "has_pool_pop"]
    for which in ("ice", "gl"):
        names += [f"{which}_{suffix}" for suffix in ("mean", "z", "rank", "covered", "ncovered")]
    write_json(OUT / "ranker_schema.json", dict(features=names, params=params,
                arm_columns=dict(control=len(control_cols), pop=len(control_cols)+3, pop_sim=len(names))))
    training = {}
    for name, cols in (("control", len(control_cols)), ("pop", len(control_cols)+3), ("pop_sim", X.shape[1])):
        model = lgb.train(params, dataset(train_groups, cols), num_boost_round=800,
                          valid_sets=[dataset(dev_groups, cols)], feval=metric,
                          callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)])
        model.save_model(str(OUT / f"{name}.txt"))
        training[name] = dict(best_iteration=model.best_iteration,
                             best_dev_mrr=float(model.best_score["valid_0"]["mrr25"]))
        pred = model.predict(X[:, :cols], num_threads=8)
        predictions[name] = [pred[offsets[i]:offsets[i+1]] for i in range(len(records))]
        print(name, "best iteration", model.best_iteration, "dev", model.best_score, flush=True)
    write_json(OUT / "training.json", training)
    frame = pd.DataFrame([{k:r[k] for k in ("gid", "key", "split", "cohort", "regime", "candidate_recall", "n_cand")}
                          for r in records])
    for name, scores in predictions.items():
        frame[name] = [rr(k, s, r["key"]) for k, s, r in zip(keys_all, scores, records)]
    frame.to_csv(OUT / "per_query.csv", index=False)
    summary = frame.groupby(["split", "cohort", "regime"])[list(predictions)+["candidate_recall"]].mean()
    summary.to_csv(OUT / "summary.csv")
    # Bootstrap over identity clusters (not correlated query views), test opened once.
    test = frame[frame.split == "test"]
    identity = test.groupby("key")[list(predictions)].mean()
    gate = {}
    for base in ("control", "pop", "public_ranker_pop"):
        delta = (identity.pop_sim - identity[base]).to_numpy()
        rng = np.random.default_rng(SEED)
        boot = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(5000)])
        gate[base] = dict(delta=float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())
    passed = all(v["ci95"][0] > 0 for v in gate.values())
    write_json(OUT / "gate.json", dict(passed=passed, paired_test=gate,
               criterion="identity-cluster bootstrap lower bound >0 versus control, pop and operational baseline",
               limitation="simulator training overlap unknown; public ranker comparator not proven fold-safe"))
    print(summary.to_string(), flush=True)
    print("GATE", json.dumps(gate), "PASS" if passed else "FAIL", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "features", "ice", "gl", "fit"])
    p.add_argument("--train", type=int, default=400)
    p.add_argument("--dev", type=int, default=100)
    p.add_argument("--test", type=int, default=200)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--watch-pid", type=int, default=0)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "prepare": prepare(a.train, a.dev, a.test)
    elif a.stage == "features": features(a.limit)
    elif a.stage in ("ice", "gl"): simulate(a.stage, watch_pid=a.watch_pid)
    else: fit()


if __name__ == "__main__":
    main()
