#!/usr/bin/env python
"""Frozen, resumable positive-mode FIORA component training and development.

Confirmation is reserved in metadata only and is never loaded by these stages.
No released weights, hosted API, Kaggle push, or scoring submission is used.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/b2_run/fiora_train_v1"
PIN = "e19ef82c9a6cb9dbac92bce23e914008f1aeb44e"
SEED = 20261109
INSTRUMENTS = ["timsTOF", "Orbitrap", "other"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def order(value) -> str:
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def ce_value(value) -> float:
    a = np.asarray(value if value is not None else [], dtype=float).reshape(-1)
    return float(a[0]) if len(a) == 1 and np.isfinite(a[0]) else float("nan")


def prepare() -> None:
    """Freeze selection by metadata before training; materialize train/dev only."""
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "design.json").exists():
        raise RuntimeError("design already frozen; use saved data")
    assert subprocess.check_output(["git", "-C", str(ROOT / "assets/fiora"), "rev-parse", "HEAD"], text=True).strip() == PIN
    st = pd.read_parquet(ROOT / "assets/pool_v1/train_structs.parquet")
    f = pd.read_parquet(ROOT / "assets/ckpts/split.parquet")
    st = st.merge(f, on="sid", how="left", validate="one_to_one")
    sc = pd.read_parquet(ROOT / "assets/foldsafe_kit/structures.parquet", columns=["inchikey14", "scaffold_group"]).drop_duplicates("inchikey14")
    st = st.merge(sc, on="inchikey14", validate="many_to_one")
    assert st.scaffold_group.notna().all()
    assert st.groupby("key").scaffold_group.nunique().max() == 1
    usage = json.loads((ROOT / "assets/b2_run/validation_usage.json").read_text())
    opened = pd.concat([pd.read_parquet(ROOT / p["identities"]) for p in usage["populations"]])
    # Scalar metadata, including CE arrays, is inspected for availability only.
    cols = ["inchikey14", "normalized_smiles", "ingest_lib", "instrument_type", "adduct", "collision_energy_ev", "precursor_mz", "ionization_mode"]
    meta = pd.read_parquet(ROOT / "data/extracted/train.parquet", columns=cols)
    meta["row_id"] = np.arange(len(meta), dtype=np.int64)
    meta["key"] = meta.inchikey14.map(st.set_index("inchikey14").key)
    meta["ce"] = meta.collision_energy_ev.map(ce_value)
    meta = meta[meta.adduct.eq("[M+H]+") & meta.ionization_mode.eq("positive") & meta.ce.between(0, 100)].copy()
    metric = pd.read_parquet(ROOT / "weights/metric_keys.parquet", columns=["normalized_smiles", "metric_key"])
    official = meta.normalized_smiles.map(metric.set_index("normalized_smiles").metric_key)
    assert official.notna().all()
    bad = meta.key.ne(official)
    quarantine = set(meta.loc[bad, "key"]) | set(official[bad])
    quarantine_scaffolds = set(st.loc[st.key.isin(quarantine), "scaffold_group"])
    save(OUT / "identity_conflicts.json", dict(spectra=int(bad.sum()), raw_ids=sorted(meta.loc[bad, "inchikey14"].unique()),
         affected_keys=sorted(quarantine), policy="quarantine affected metric identities and all their scaffold groups; use pinned metric mapping"))
    meta["key"] = official
    meta["instrument"] = np.where(meta.instrument_type.eq("timsTOF"), "timsTOF", np.where(meta.instrument_type.eq("Orbitrap"), "Orbitrap", "other"))
    meta["cohort"] = np.where(meta.instrument.eq("timsTOF"), "tims_synthetic", "public_np_proxy")
    info = st.sort_values("n_spec", ascending=False).drop_duplicates("key").copy()
    np_panel = st.loc[st.fold.eq("np")]
    # Synthetic queries come from enveda-180; non-tims spectra of tims identities
    # never become an NP proxy or a training duplicate from another instrument.
    meta = meta[meta.key.isin(info.key)]
    has_tims = set(info.loc[info.n_tims.gt(0), "key"])
    meta = meta[(meta.cohort.eq("tims_synthetic") & meta.ingest_lib.eq("enveda-180")) |
                (meta.cohort.eq("public_np_proxy") & ~meta.key.isin(has_tims))]
    available = info[info.key.isin(meta.key) & ~info.key.isin(np_panel.key)
                     & ~info.key.isin(quarantine) & ~info.scaffold_group.isin(quarantine_scaffolds)].copy()
    available["cohort"] = np.where(available.n_tims.gt(0), "tims_synthetic", "public_np_proxy")
    available["h"] = available.key.map(order)
    # All evaluation queries are FPNet-held for later engine-only integration.
    panel = available[available.fold.eq("hold") & available.mass.between(230, 460)]
    dev_parts = []
    for cohort in ("public_np_proxy", "tims_synthetic"):
        c = panel[panel.cohort.eq(cohort) & panel.key.isin(opened.key)].sort_values("h")
        c = c.drop_duplicates("scaffold_group").head(100)
        assert len(c) == 100, (cohort, len(c))
        dev_parts.append(c)
    dev = pd.concat(dev_parts).copy()
    dev["split"] = "dev"
    confirm_parts = []
    eligible = panel[~panel.key.isin(opened.key) & ~panel.scaffold_group.isin(opened.scaffold_group)
                     & ~panel.scaffold_group.isin(dev.scaffold_group)]
    for cohort in ("public_np_proxy", "tims_synthetic"):
        c = eligible[eligible.cohort.eq(cohort)].sort_values("h").drop_duplicates("scaffold_group").head(300)
        assert len(c) == 300, (cohort, len(c))
        confirm_parts.append(c)
        eligible = eligible[~eligible.scaffold_group.isin(c.scaffold_group)]
    confirm = pd.concat(confirm_parts).copy()
    confirm["split"] = "confirm"
    forbidden_scaffolds = set(dev.scaffold_group) | set(confirm.scaffold_group) | set(np_panel.scaffold_group)
    training = available[~available.scaffold_group.isin(forbidden_scaffolds)].copy()
    train_parts = []
    for cohort, count in (("tims_synthetic", 8000), ("public_np_proxy", 2000)):
        c = training[training.cohort.eq(cohort) & training.mass.between(150, 650)].sort_values("h").head(count)
        assert len(c) == count, (cohort, len(c))
        train_parts.append(c)
    training = pd.concat(train_parts).copy()
    training["split"] = "train"
    identities = pd.concat([training, dev, confirm], ignore_index=True).drop(columns="h")
    assert identities.key.is_unique
    assert identities.groupby("scaffold_group").split.nunique().max() == 1
    assert not set(confirm.key) & set(opened.key)
    assert not set(confirm.scaffold_group) & set(opened.scaffold_group)
    identities.to_parquet(OUT / "identities.parquet", index=False)
    meta = meta[meta.key.isin(identities.key)].copy()
    meta["split"] = meta.key.map(identities.set_index("key").split)
    # Two views at opposite energy endpoints; deterministic source/row tie break.
    meta = meta.sort_values(["key", "ce", "ingest_lib", "row_id"]).drop_duplicates(["key", "ce"])
    views = pd.concat([meta.groupby("key").head(1), meta.groupby("key").tail(1)]).drop_duplicates("row_id")
    views.to_parquet(OUT / "view_manifest.parquet", index=False)
    save(OUT / "design.json", dict(seed=SEED, source_commit=PIN, initialization="random; no public checkpoint",
         counts={"/".join(k): int(v) for k, v in identities.groupby(["split", "cohort"]).size().items()},
         architecture=dict(depth=4, hidden_dimension=96, embedding_dimension=96, dense_dim=128, dense_layers=2),
         training=dict(epochs=30, patience=6, batch_size=32, lr=.0002, weight_decay=.00001, selection="minimum identity-macro dev graphwise KL; frozen configuration"),
         input="positive [M+H]+, single CE eV/100, 2 endpoint views, top512 stable intensity peaks <=precursor+2, strict20ppm no .01Da floor",
         instruments=INSTRUMENTS, confirmation_status="RESERVED; metadata availability only; spectra/outcomes unopened",
         exclusion="Metric aliases and scaffold groups disjoint train/dev/confirm; NP250 identities/scaffolds removed from training; all evaluation queries FPNet hold.",
         scope="Scratch FIORA component and later engine-only proxy. Frozen v1/long neural training overlap is possible; NOT independent CV of .473 stack. Public ranker overlap unknown.",
         confirmation_gate="after positive cohort-safe dev ranking: freeze integration once; identity-bootstrap lower95>0, NP delta>0, synthetic nonnegative; keep every empty/failed query",
         identities_sha256=sha(OUT / "identities.parquet"), views_sha256=sha(OUT / "view_manifest.parquet")))
    # Confirmation spectra are not read. Stream row batches and save train/dev.
    selected = views[~views.split.eq("confirm")].set_index("row_id")
    chunks, offset = [], 0
    allcols = cols + ["ms2_mzs", "ms2_normalized_intensities"]
    for batch in pq.ParquetFile(ROOT / "data/extracted/train.parquet").iter_batches(batch_size=16384, columns=allcols):
        rid = np.arange(offset, offset + len(batch)); offset += len(batch)
        mask = np.isin(rid, selected.index.to_numpy())
        if mask.any():
            b = batch.filter(mask).to_pandas(); b["row_id"] = rid[mask]
            chunks.append(b)
    q = pd.concat(chunks, ignore_index=True).merge(selected.reset_index()[["row_id", "key", "ce", "instrument", "cohort", "split"]], on="row_id", validate="one_to_one")
    assert len(q) == len(selected)
    assert not set(q.key) & set(confirm.key)
    q.to_parquet(OUT / "queries.parquet", index=False)
    print("FROZEN", json.dumps(json.loads((OUT / "design.json").read_text())["counts"]), "spectra", len(q), flush=True)


def encoders():
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    node = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    cov = CovariateFeatureEncoder(sets_overwrite={"instrument": INSTRUMENTS, "precursor_mode": ["[M+H]+"]})
    rt = CovariateFeatureEncoder(feature_list=["molecular_weight", "precursor_mode", "instrument", "element_composition"], sets_overwrite={"instrument": INSTRUMENTS, "precursor_mode": ["[M+H]+"]})
    return node, bond, cov, rt


def graph(record: dict):
    """Build a counted graph; expected chemical failures are recorded explicitly."""
    import torch
    from rdkit import RDLogger
    import fiora.MOL.FragmentationTree as tree_module
    from fiora.MOL.Metabolite import Metabolite
    torch.set_num_threads(1)
    RDLogger.DisableLog("rdApp.*")
    tree_module.do_mz_values_match = lambda mz, other, tolerance, **kw: abs(mz-other) <= tolerance*mz
    node, bond, cov, rt = encoders()
    r = record
    receipt = dict(row_id=int(r["row_id"]), key=r["key"], split=r["split"], cohort=r["cohort"])
    try:
        mol = Metabolite(r["normalized_smiles"])
        mol.create_molecular_structure_graph(); mol.compute_graph_attributes(node, bond)
        mol.add_metadata(dict(name=r["key"], collision_energy=float(r["ce"]), precursor_mode="[M+H]+", instrument=r["instrument"], precursor_mz=float(r["precursor_mz"])), cov, rt)
        mol.set_id(int(r["row_id"])); mol.set_loss_weight(1.)
        mol.fragment_MOL(depth=1)
        mz = np.asarray(r["ms2_mzs"], float); it = np.asarray(r["ms2_normalized_intensities"], float)
        valid = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= r["precursor_mz"]+2)
        mz, it = mz[valid], it[valid]
        ix = np.argsort(-it, kind="stable")[:512]; mz, it = mz[ix], it[ix]
        if not len(mz):
            return None, dict(receipt, status="no_valid_peaks")
        mol.match_fragments_to_peaks(mz.tolist(), it.tolist(), tolerance=.00002)
        data = mol.as_geometric_data()
        if not torch.isfinite(data.compiled_probsALL).all() or data.compiled_probsALL.sum() <= 0:
            return None, dict(receipt, status="no_finite_labels")
        receipt.update(status="ok", coverage=float(mol.match_stats["coverage"]), n_peaks=len(mz))
        return data, receipt
    except (ValueError, AssertionError, ZeroDivisionError, IndexError, RuntimeError) as exc:
        return None, dict(receipt, status=type(exc).__name__, error=str(exc)[:300])


def cache() -> None:
    import torch
    q = pd.read_parquet(OUT / "queries.parquet").sort_values("row_id")
    dest = OUT / "graphs"; dest.mkdir(exist_ok=True)
    start = time.time(); done = 0
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i in range(0, len(q), 256):
            path = dest / f"{i//256:04d}.pt"
            if path.exists():
                done += len(q.iloc[i:i+256]); continue
            results = list(pool.map(graph, q.iloc[i:i+256].to_dict("records"), chunksize=8))
            tmp = path.with_suffix(".tmp"); torch.save(results, tmp); tmp.replace(path)
            done += len(results)
            elapsed = time.time()-start
            print(f"graphs {done}/{len(q)} {elapsed:.0f}s ETA {elapsed/max(done,1)*(len(q)-done):.0f}s", flush=True)
    receipts = [r for path in sorted(dest.glob("*.pt")) for _, r in torch.load(path, weights_only=False)]
    pd.DataFrame(receipts).to_parquet(OUT / "graph_receipts.parquet", index=False)
    print("GRAPH CACHE COMPLETE", pd.Series([r["status"] for r in receipts]).value_counts().to_dict(), flush=True)


def model_params() -> dict:
    node, bond, cov, rt = encoders()
    p = json.loads((ROOT / "assets/fiora/fiora/resources/models/fiora_OS_v1.0.0_params.json").read_text())
    p.update(json.loads((OUT / "design.json").read_text())["architecture"])
    p.update(node_feature_layout=node.feature_numbers, edge_feature_layout=bond.feature_numbers,
             static_feature_dimension=cov.encoding_dim, static_rt_feature_dimension=rt.encoding_dim,
             setup_features_categorical_set=cov.categorical_sets, setup_features=cov.feature_list,
             layer_stacking=False, version="CASMI scratch positive v1", training_library="CASMI frozen training split only")
    return p


def train() -> None:
    import torch
    from torch_geometric.loader import DataLoader
    from fiora.GNN.FioraModel import FioraModel
    from fiora.GNN.Losses import GraphwiseKLLoss
    torch.set_num_threads(4)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    design = json.loads((OUT / "design.json").read_text())
    assert sha(OUT / "identities.parquet") == design["identities_sha256"]
    records = [pair for path in sorted((OUT / "graphs").glob("*.pt")) for pair in torch.load(path, weights_only=False)]
    data = {split: [(d, r) for d, r in records if d is not None and r["split"] == split] for split in ["train", "dev"]}
    assert not any(r["split"] == "confirm" for _, r in records)
    # One total unit per identity, regardless of its number of retained views.
    counts = pd.Series([r["key"] for _, r in data["train"]]).value_counts()
    loader = DataLoader([d for d, _ in data["train"]], batch_size=32, shuffle=True, num_workers=0)
    devloader = DataLoader([d for d, _ in data["dev"]], batch_size=32, shuffle=False, num_workers=0)
    byrow = {r["row_id"]: r for _, r in records}
    model = FioraModel(model_params()).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.00001)
    lossfn = GraphwiseKLLoss(reduction="sum")
    best, stale, start_epoch, history = float("inf"), 0, 0, []
    if (OUT / "last.pt").exists():
        ck = torch.load(OUT / "last.pt", weights_only=False)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        best, stale, start_epoch, history = ck["best"], ck["stale"], ck["epoch"], ck["history"]
        torch.set_rng_state(ck["rng"].cpu()); torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
    started = time.time()
    for epoch in range(start_epoch+1, 31):
        model.train(); losses = []
        for batch in loader:
            batch = batch.cuda(); optimizer.zero_grad(set_to_none=True)
            pred = model(batch, with_RT=False, with_CCS=False)
            terms = []
            for j, row in enumerate(batch.group_id.tolist()):
                l, r = pred["segment_ptr"][j:j+2].tolist()
                term = lossfn(pred["fragment_probs"][l:r], batch.compiled_probsALL[l:r], torch.tensor([0, r-l], device="cuda"))
                terms.append(term / counts[byrow[row]["key"]])
            loss = torch.stack(terms).mean()
            assert torch.isfinite(loss), (epoch, batch.group_id)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
            losses.append(float(loss.detach()))
        model.eval(); valrows = []
        with torch.no_grad():
            for batch in devloader:
                batch = batch.cuda(); pred = model(batch, with_RT=False, with_CCS=False)
                for j, row in enumerate(batch.group_id.tolist()):
                    l, r = pred["segment_ptr"][j:j+2].tolist()
                    value = float(lossfn(pred["fragment_probs"][l:r], batch.compiled_probsALL[l:r], torch.tensor([0,r-l],device="cuda")))
                    assert np.isfinite(value)
                    valrows.append(dict(key=byrow[row]["key"], cohort=byrow[row]["cohort"], kl=value))
        vf = pd.DataFrame(valrows)
        val = float(vf.groupby("key").kl.mean().mean())
        if val < best:
            best, stale = val, 0
            tmp = OUT / "best_state.tmp"; torch.save({k:v.cpu() for k,v in model.state_dict().items()}, tmp); tmp.replace(OUT / "best_state.pt")
            save(OUT / "best_params.json", model.model_params)
            save(OUT / "selection.json", dict(epoch=epoch, dev_identity_macro_kl=val, state_sha256=sha(OUT / "best_state.pt"), confirmation_opened=False))
        else:
            stale += 1
        rec = dict(epoch=epoch, train_weighted_kl=float(np.mean(losses)), dev_kl=val,
                   cohort_kl=vf.groupby(["cohort", "key"]).kl.mean().groupby("cohort").mean().to_dict(),
                   elapsed_s=time.time()-started, peak_gpu_bytes=torch.cuda.max_memory_allocated())
        history.append(rec)
        tmp = OUT / "last.tmp"
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, best=best, stale=stale, history=history, rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), tmp)
        tmp.replace(OUT / "last.pt"); save(OUT / "history.json", dict(epochs=history))
        print("EPOCH", json.dumps(rec), "best", best, "stale", stale, flush=True)
        if stale >= 6:
            break
    save(OUT / "training_complete.json", dict(completed=True, epochs=len(history), best=json.loads((OUT / "selection.json").read_text()), confirmation_opened=False))
    print("TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "cache", "train", "run"])
    a = p.parse_args()
    if a.stage == "prepare": prepare()
    elif a.stage == "cache": cache()
    elif a.stage == "train": train()
    else:
        if not (OUT / "design.json").exists(): prepare()
        cache(); train()
