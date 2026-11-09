#!/usr/bin/env python
"""Bounded FIORA compatibility audit; no fitting or fresh confirmation labels.

Public examples test the released weights. Representation coverage uses already
opened development queries, independent of weights, with polarity-correct ions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/fiora"
OUT = ROOT / "assets/b2_run/fiora_pilot"
PIN = "e19ef82c9a6cb9dbac92bce23e914008f1aeb44e"


def save(name: str, value: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(OUT / name)


def audit() -> None:
    """Count unused eligible identities without inspecting fresh query outcomes."""
    commit = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    assert commit == PIN, commit
    params = json.loads((SOURCE / "fiora/resources/models/fiora_OS_v1.0.0_params.json").read_text())
    usage = json.loads((ROOT / "assets/b2_run/validation_usage.json").read_text())
    opened = pd.concat([pd.read_parquet(ROOT / p["identities"]) for p in usage["populations"]])
    st = pd.read_parquet(ROOT / "assets/pool_v1/train_structs.parquet")
    folds = pd.read_parquet(ROOT / "assets/ckpts/split.parquet")
    st = st.merge(folds, on="sid", validate="one_to_one", how="left")
    scaff = pd.read_parquet(ROOT / "assets/foldsafe_kit/structures.parquet",
                           columns=["inchikey14", "scaffold_group"]).drop_duplicates("inchikey14")
    st = st.merge(scaff, on="inchikey14", validate="many_to_one")
    assert st.scaffold_group.notna().all()
    assert st.groupby("key").scaffold_group.nunique().max() == 1
    mol = pd.read_parquet(ROOT / "assets/b2_run/neural_proxy/bundles/v1/casmi_spectrum_model_v1/molecules.parquet")
    with np.load(ROOT / "assets/b2_run/neural_proxy/bundles/v1/casmi_spectrum_model_v1/validation_candidates.npz") as selection:
        eligible = set(mol.loc[mol.split.eq("validation"), "key"]) - set(mol.iloc[[int(i) for i in selection.files]].key)
    pool = pd.read_parquet(ROOT / "assets/pool_v1/pool_meta.parquet", columns=["key"])
    c = st[st.fold.eq("hold") & st.key.isin(eligible) & st.mass.between(230, 460)
           & st.key.isin(pool.key) & ~st.key.isin(opened.key)
           & ~st.scaffold_group.isin(opened.scaffold_group)]
    c = c.sort_values("n_spec", ascending=False).drop_duplicates("key").copy()
    mask = sum(1 << i for i in (2, 3, 4, 5, 6, 7, 10))
    c = c[(c.n_tims > 0) | ((c.libmask.astype(np.int64) & mask) != 0)].copy()
    c["cohort"] = np.where(c.n_tims > 0, "tims_synthetic", "public_np_proxy")
    files = ["fiora_OS_v1.0.0_params.json", "fiora_OS_v1.0.0_state.pt"]
    hashes = {name: hashlib.sha256((SOURCE / "fiora/resources/models" / name).read_bytes()).hexdigest() for name in files}
    save("audit.json", dict(commit=commit, model_sha256=hashes, released_conditioning=params["setup_features_categorical_set"],
         opened_identities=int(opened.key.nunique()), unused_eligible=c.groupby("cohort").size().to_dict(),
         unused_scaffolds=c.groupby("cohort").scaffold_group.nunique().to_dict(),
         pretrained_overlap="Unresolved: released training identity manifest not yet compared. No clean evaluation or warm-start authorized by this audit.",
         training_contract="Scratch timsTOF category; explicit metric-key groups and externally frozen splits; CE in eV /100, reject unsupported adducts; positive/negative matching separately.",
         caveat="Counts inherit current proxy exclusions, not full-stack checkpoint independence; no fresh candidate outcomes read."))
    print((OUT / "audit.json").read_text(), flush=True)


def example(device: str) -> None:
    """Reproduce authors' expected spectra and measure inference/backward costs."""
    import torch
    from fiora.cli.predict import build_metabolites
    from fiora.GNN.FioraModel import FioraModel
    from fiora.IO import mgfReader
    from fiora.MS.SimulationFramework import SimulationFramework
    from fiora.MS.spectral_scores import spectral_cosine

    torch.set_num_threads(4)
    model = FioraModel.load_from_state_dict(str(SOURCE / "fiora/resources/models/fiora_OS_v1.0.0.pt")).to(device).eval()
    inp = pd.read_csv(SOURCE / "examples/example_input.csv")
    t0 = time.perf_counter()
    df, invalid = build_metabolites(inp.copy(), model.model_params)
    assert invalid.empty
    graph_s = time.perf_counter() - t0
    sim = SimulationFramework(None, dev=device)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    result = sim.simulate_all(df, model, groundtruth=False, min_intensity=.001)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    infer_s = time.perf_counter() - t0
    expected = mgfReader.read(str(SOURCE / "examples/expected_output.mgf"), as_df=True)
    assert len(result) == len(expected) == len(inp)
    cosines = [float(spectral_cosine(expected.iloc[i]["peaks"], result.iloc[i]["sim_peaks"], transform=np.sqrt)) for i in range(len(inp))]
    assert min(cosines) > .99, cosines
    # A single backward pass on a public example tests feasibility only. No step,
    # no optimization, no competition labels, and the released weights stay fixed.
    model.train()
    t0 = time.perf_counter()
    pred = sim.predict_metabolite_property(df.iloc[0].Metabolite, model, as_batch=True)
    loss = pred["fragment_probs"].square().sum()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    backward_s = time.perf_counter() - t0
    save("example_" + device.split(":")[0] + ".json", dict(device=device, examples=len(inp), minimum_sqrt_cosine=min(cosines),
         graph_seconds=graph_s, inference_seconds=infer_s, candidates_per_second=len(inp)/infer_s,
         single_public_backward_seconds=backward_s, peak_allocated_bytes=torch.cuda.max_memory_allocated() if device.startswith("cuda") else None,
         torch=torch.__version__, fitted=False, scope="10 public examples, sequential inference; not a T4/full-pool runtime benchmark"))
    print((OUT / ("example_" + device.split(":")[0] + ".json")).read_text(), flush=True)


def representation() -> None:
    """Weight-free oracle mass coverage on opened NP/tims development spectra."""
    from fiora.MOL.Metabolite import Metabolite
    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    node = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])

    q = pd.read_parquet(ROOT / "assets/b2_run/neural_proxy/queries.parquet")
    # Deterministic, already OPENED identities. Keep intensity and no-match cases.
    rows = []
    for cohort, g in q.groupby("cohort"):
        g = g[g.adduct.isin(["[M+H]+", "[M-H]-"])].sort_values("key").drop_duplicates("key").head(32)
        for r in g.itertuples(index=False):
            mol = Metabolite(r.normalized_smiles)
            mol.create_molecular_structure_graph()
            mol.compute_graph_attributes(node, bond)
            mol.fragment_MOL(depth=1)
            polarity = "+" if r.adduct.endswith("+") else "-"
            fragments = {id(f): f for pair in mol.fragmentation_tree.edge_map.values()
                         for f in (pair.values() if isinstance(pair, dict) else [pair]) if f is not None}
            theoretical = np.array(sorted({mz for f in fragments.values() for mode, mz in f.mz.items() if mode.endswith(polarity)}))
            mz = np.asarray(r.ms2_mzs, dtype=float)
            intensity = np.asarray(r.ms2_normalized_intensities, dtype=float)
            valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0) & (mz <= r.precursor_mz + 2)
            mz, intensity = mz[valid], intensity[valid]
            dist = np.min(abs(mz[:, None]-theoretical[None, :])/theoretical[None, :]*1e6, axis=1) if len(mz) else np.array([])
            nonprec = abs(mz-r.precursor_mz) > r.precursor_mz * 20e-6
            for ppm in (10, 20):
                matched = dist <= ppm
                rows.append(dict(key=r.key, cohort=cohort, adduct=r.adduct, ppm=ppm, peaks=len(mz),
                     coverage=float(intensity[matched].sum()/intensity.sum()) if intensity.sum() else 0.,
                     nonprec_coverage=float(intensity[matched & nonprec].sum()/intensity[nonprec].sum()) if intensity[nonprec].sum() else 0.))
            print("representation", cohort, len(rows)//2, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "representation.csv", index=False)
    summary = frame.groupby(["cohort", "ppm"])[["coverage", "nonprec_coverage"]].agg(["mean", "median"])
    summary.to_csv(OUT / "representation_summary.csv")
    save("representation.json", dict(identities=int(frame.key.nunique()), rows=len(frame),
         method="Depth1 union of same-polarity fragment ion masses, unique peaks; intensity weighted; exclude precursor +-20ppm for nonprec coverage; no precursor bias correction.",
         limitation="Oracle mass coverage is a representation upper bound, not predicted-spectrum accuracy or ranking gain; opened development only."))
    print(summary.to_string(), flush=True)


def scratch() -> None:
    """Two-epoch positive timsTOF engineering smoke; no fresh outcome access."""
    import torch
    import fiora.MOL.FragmentationTree as tree_module
    from fiora.cli import train

    torch.set_num_threads(4)
    dest = OUT / "scratch"
    dest.mkdir(exist_ok=True)
    if (dest / "history.json").exists():
        scratch_report()
        return
    ids = pd.read_parquet(ROOT / "assets/b2_run/neural_proxy/identities.parquet")
    q = pd.read_parquet(ROOT / "assets/b2_run/neural_proxy/queries.parquet")
    q = q[q.instrument_type.eq("timsTOF") & q.adduct.eq("[M+H]+")].copy()
    def single_ce(value):
        values = np.asarray(value, dtype=float).reshape(-1)
        return float(values[0]) if len(values) == 1 else np.nan
    q["ce"] = q.collision_energy_ev.map(single_ce)
    q = q[q.ce.between(0, 100)]
    rows, selected = [], []
    for old_split, label, limit in (("confirm", "training", 32), ("dev", "validation", 16)):
        keys = sorted(set(ids.loc[ids.head_split.eq(old_split), "key"]) & set(q.key))[:limit]
        assert len(keys) == limit, (label, len(keys))
        chosen = ids[ids.key.isin(keys)].copy()
        chosen["smoke_split"] = label
        selected.append(chosen)
        for key in keys:
            views = q[q.key.eq(key)].sort_values("ce").drop_duplicates("ce").head(2)
            for r in views.itertuples(index=False):
                mz = np.asarray(r.ms2_mzs, dtype=float)
                intensity = np.asarray(r.ms2_normalized_intensities, dtype=float)
                valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0) & (mz <= r.precursor_mz + 2)
                assert valid.any()
                rows.append(dict(SMILES=r.normalized_smiles, group_id=sorted(set(q.key)).index(key), datasplit=label,
                     summary=json.dumps(dict(name=key, collision_energy=float(r.ce), instrument="timsTOF", precursor_mode="[M+H]+", precursor_mz=float(r.precursor_mz))),
                     peaks=json.dumps(dict(mz=mz[valid].tolist(), intensity=intensity[valid].tolist()))))
    selected = pd.concat(selected)
    assert selected.groupby("key").smoke_split.nunique().max() == 1
    assert selected.groupby("scaffold_group").smoke_split.nunique().max() == 1
    selected.to_parquet(dest / "identities.parquet", index=False)
    pd.DataFrame(rows).to_csv(dest / "input.csv", index=False)
    params = dict(depth=3, hidden_dimension=64, embedding_dimension=64, dense_dim=64,
                  dense_layers=1, layer_stacking=False, version_number="1.0.0", pooling_func="avg")
    (dest / "params.json").write_text(json.dumps(params, indent=2))
    # Upstream's ppm is a fraction, despite its CLI name. Disable its 0.01 Da
    # floor for this run, leaving the pinned checkout unchanged.
    def strict_match(mz, other, tolerance, **kwargs):
        return abs(mz-other) <= tolerance * mz
    tree_module.do_mz_values_match = strict_match
    save("scratch_design.json", dict(purpose="engineering smoke only, not independent CV or a submission gate", epochs=2,
         seed=20261107, initialization="random; no released weights", instrument="timsTOF", adduct="[M+H]+",
         training_identities=32, validation_identities=16, input_spectra=len(rows),
         split="old OPENED neural-proxy confirm -> train; old OPENED dev -> validation; metric/scaffold disjoint",
         matching="strict20ppm, no 0.01Da floor; all positive default fragment modes; no precursor shift applied to fragments",
         params=params, excluded_fresh_confirmation=True))
    sys.argv = ["fiora-train", "-i", str(dest / "input.csv"), "-o", str(dest / "model.pt"),
                "--no-index-col", "--model-params", str(dest / "params.json"), "--device", "cuda:0",
                "--epochs", "2", "--batch-size", "8", "--num-workers", "0", "--no-use-frag-index",
                "--instruments", "timsTOF", "--precursor-modes", "[M+H]+", "--ppm", "0.00002",
                "--min-peak-matches", "1", "--seed", "20261107", "--history-out", str(dest / "history.json")]
    t0 = time.perf_counter()
    train.main()
    scratch_report(time.perf_counter()-t0)


def scratch_report(seconds: float | None = None) -> None:
    """Validate saved smoke artifacts without refitting; epoch0 train is absent."""
    import torch
    from fiora.GNN.FioraModel import FioraModel
    from fiora.cli.predict import build_metabolites
    from fiora.MS.SimulationFramework import SimulationFramework

    torch.set_num_threads(4)
    dest = OUT / "scratch"
    history = json.loads((dest / "history.json").read_text())
    assert history["epoch"] == [0, 1, 2]
    assert np.isfinite(history["train_error"][1:]).all()
    assert np.isfinite(history["val_error"]).all()
    clean = {k: [float(x) if np.isfinite(x) else None for x in v] for k, v in history.items()}
    model = FioraModel.load_from_state_dict(str(dest / "model.pt")).eval()
    row = pd.read_csv(dest / "input.csv").iloc[0]
    metadata = json.loads(row.summary)
    inp = pd.DataFrame([dict(Name=metadata["name"], SMILES=row.SMILES, CE=metadata["collision_energy"],
                             Instrument_type=metadata["instrument"], Precursor_type=metadata["precursor_mode"])])
    df, invalid = build_metabolites(inp, model.model_params)
    assert invalid.empty
    with torch.no_grad():
        pred = SimulationFramework(None, dev="cpu").predict_metabolite_property(df.iloc[0].Metabolite, model, as_batch=True)
    assert torch.isfinite(pred["fragment_probs"]).all()
    save("scratch_result.json", dict(completed=True, seconds=seconds, history=clean, reload_finite_prediction=True,
         checkpoint_sha256=hashlib.sha256((dest / "model_state.pt").read_bytes()).hexdigest(),
         scope="2-epoch engineering smoke only, not independent ranking evidence; no full adaptation yet"))
    print((OUT / "scratch_result.json").read_text(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["audit", "example", "representation", "scratch"])
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "audit":
        audit()
    elif args.stage == "example":
        example(args.device)
    elif args.stage == "representation":
        representation()
    else:
        scratch()
