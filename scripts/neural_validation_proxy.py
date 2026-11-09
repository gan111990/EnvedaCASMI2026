#!/usr/bin/env python
"""Audit and run a query-excluded proxy of the refresh's late neural stage.

No fitting or submission. Public holdout checkpoints replace full-refit weights;
the fold-safe engine supplies candidates. This is not CV of the entire 0.473 stack.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/b2_run/neural_proxy"
SOURCE = ROOT / "notes/public_kernels/refresh_20261106/flexonafft/casmi26-closing-the-evidence-gap.ipynb"
SOURCE_SHA = "ae4e0b21909396444d271fd4f1ae8a92c2682e349529b28cb59f79b973d63cf7"
V1 = OUT / "bundles/v1/casmi_spectrum_model_v1"
LONG = OUT / "bundles/long"
SEED = 20261108
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "assets/code_v3models/code")]
import m3b_pilot  # noqa: E402
from b2_engine_rank import POOL, dedup_poolpop  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name: str, value) -> None:
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def fetch() -> None:
    """Download only public model/provenance files; never upload local spectra."""
    from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest
    import requests

    api = KaggleApi()
    api.authenticate()
    common = ["features.py", "model.py", "inference.py", "prepare.py", "config.json",
              "best_validation_model.pt", "training_result.json", "training_history.json"]
    extras = {"v1": ["molecules.parquet", "validation_candidates.npz", "data_audit.json",
                     "spectrum_split_manifest.parquet", "sha256.json"],
              "long": ["validation_predictions.csv", "SHA256SUMS.txt"]}
    receipts = []
    for tag, dataset, prefix in (("v1", "sanpier/casmi-spectrum-model-v1", "casmi_spectrum_model_v1/"),
                                  ("long", "ahmedberatozer/casmi26-spectrum-model-long", "")):
        bundle = V1 if tag == "v1" else LONG
        for name in common + extras[tag]:
            if not (bundle / name).exists():
                api.dataset_download_file(dataset, prefix + name, path=str(OUT / "bundles" / tag),
                                          unzip=True, quiet=True)
            receipts.append(dict(dataset=dataset, file=prefix + name, sha256=sha(bundle / name)))
    dest = OUT / "long_prep"
    dest.mkdir(exist_ok=True)
    if not (dest / "molecules.parquet").exists():
        r = ApiListKernelSessionOutputRequest()
        r.user_name, r.kernel_slug, r.page_size = "ahmedberatozer", "casmi26-neural-long-prep", 200
        with api.build_kaggle_client() as client:
            output = client.kernels.kernels_api_client.list_kernel_session_output(r)
        target = next(f for f in output.files if f.file_name == "cache/molecules.parquet")
        response = requests.get(target.url, timeout=120)
        response.raise_for_status()
        (dest / "molecules.parquet").write_bytes(response.content)
    receipts.append(dict(kernel="ahmedberatozer/casmi26-neural-long-prep", file="cache/molecules.parquet",
                         sha256=sha(dest / "molecules.parquet")))
    priors = OUT / "priors"
    if not (priors / "pool_popularity.csv").exists():
        api.dataset_download_file("dmitriigluzdov/casmi26-pubchem-popularity-prior", "pool_popularity.csv",
                                  path=str(priors), unzip=True, quiet=True)
    receipts.append(dict(dataset="dmitriigluzdov/casmi26-pubchem-popularity-prior", file="pool_popularity.csv",
                         sha256=sha(priors / "pool_popularity.csv")))
    save("public_assets_receipt.json", receipts)
    print("PUBLIC ASSETS READY", len(receipts), "files", flush=True)


def audit() -> None:
    import rdkit
    import torch

    assert rdkit.__version__ == "2026.03.3"
    assert sha(SOURCE) == SOURCE_SHA
    v1_hashes = json.loads((V1 / "sha256.json").read_text())
    long_hashes = {line.split()[1]: line.split()[0]
                   for line in (LONG / "SHA256SUMS.txt").read_text().splitlines() if line.strip()}
    files = {}
    for tag, bundle, expected in (("v1", V1, v1_hashes), ("long", LONG, long_hashes)):
        for name in ("features.py", "model.py", "prepare.py", "config.json", "best_validation_model.pt",
                     "training_result.json", "training_history.json"):
            digest = sha(bundle / name)
            assert digest == expected[name], (tag, name)
            files[f"{tag}/{name}"] = digest
        checkpoint = torch.load(bundle / "best_validation_model.pt", map_location="cpu", weights_only=True)
        assert checkpoint["stage"] == "holdout", tag
        assert checkpoint["epoch"] == json.loads((bundle / "training_result.json").read_text())["best_epoch"]
    for name in ("molecules.parquet", "validation_candidates.npz", "spectrum_split_manifest.parquet"):
        assert sha(V1 / name) == v1_hashes[name]
        files[f"v1/{name}"] = sha(V1 / name)
    a = pd.read_parquet(V1 / "molecules.parquet")
    b = pd.read_parquet(OUT / "long_prep/molecules.parquet")
    assert a[["key", "split"]].equals(b[["key", "split"]])
    assert a.key.is_unique
    cfg = json.loads((V1 / "config.json").read_text())
    lc = json.loads((ROOT / "assets/b2_run/public_refresh/provenance/long/config_long.json").read_text())
    assert cfg["seed"] == lc["seed"] and cfg["val_fraction"] == lc["val_fraction"]
    assert not cfg["external_paths"] and not lc["external_paths"]
    ordered = sorted(a.key, key=lambda k: hashlib.sha256((str(cfg["seed"]) + k).encode()).hexdigest())
    held = set(ordered[:int(len(a) * cfg["val_fraction"])])
    assert held == set(a.loc[a.split.eq("validation"), "key"])
    spec = pd.read_parquet(V1 / "spectrum_split_manifest.parquet", columns=["key", "split"])
    assert not set(spec.loc[spec.split.eq("train"), "key"]) & held
    assert set(spec.loc[spec.split.eq("validation"), "key"]) == held
    selection = np.load(V1 / "validation_candidates.npz")
    used = set(a.iloc[[int(i) for i in selection.files]].key)
    assert used == set(pd.read_csv(LONG / "validation_predictions.csv").key)
    for name in ("features.py", "model.py", "prepare.py"):
        assert sha(V1 / name) == sha(LONG / name)
    # Extract literal source strings only; do not execute the notebook's pipeline.
    dest = OUT / "source"
    dest.mkdir(exist_ok=True)
    for c in json.loads(SOURCE.read_text())["cells"]:
        if c["cell_type"] != "code":
            continue
        for node in ast.parse("".join(c["source"])).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                t = node.targets[0]
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "MODULES":
                    name = ast.literal_eval(t.slice)
                    if name in ("neural_scores.py", "consensus.py", "ranking.py"):
                        (dest / name).write_text(ast.literal_eval(node.value))
    save("audit.json", dict(passed=True, rdkit=rdkit.__version__, torch=torch.__version__,
         source_sha256=SOURCE_SHA, files=files, neural_identities=len(a), neural_holdout=len(held),
         checkpoint_selection_identities=len(used), identical_neural_splits=True,
         long_prep_molecules_sha256=sha(OUT / "long_prep/molecules.parquet"),
         long_split_provenance="published long-prep output; deterministic split reproduced; identical key/split table",
         checkpoints={"v1": "holdout epoch 16", "long": "holdout epoch 36"},
         candidate_checkpoint="FPNet fold0 excluded fold; public ranker training overlap unknown",
         limitation="Neural/FPNet query identities excluded; public candidate-ranker overlap unknown. No full-stack CV claim."))
    print("AUDIT PASSED: identical 27,383-identity neural holdouts; exclude 1,000 checkpoint-selection identities", flush=True)


def prepare(ndev: int, nconfirm: int) -> None:
    from casmi.build import LIB_IX

    assert json.loads((OUT / "audit.json").read_text())["passed"]
    if (OUT / "manifest.json").exists():
        raise RuntimeError("split frozen; reuse manifest rather than resample")
    assert ndev > 0 and nconfirm > 0 and ndev % 2 == nconfirm % 2 == 0
    mol = pd.read_parquet(V1 / "molecules.parquet")
    selection = np.load(V1 / "validation_candidates.npz")
    used = set(mol.iloc[[int(i) for i in selection.files]].key)
    held = set(mol.loc[mol.split.eq("validation"), "key"]) - used
    st = m3b_pilot.tables()
    scaff = pd.read_parquet(ROOT / "assets/foldsafe_kit/structures.parquet",
                           columns=["inchikey14", "scaffold_group"]).drop_duplicates("inchikey14")
    st["scaffold_group"] = st.inchikey14.map(scaff.set_index("inchikey14").scaffold_group)
    assert st.scaffold_group.notna().all()
    assert st.groupby("key").scaffold_group.nunique().max() == 1
    old = pd.read_parquet(ROOT / "assets/b2_run/m3b_pilot/identities.parquet")
    pool = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key"])
    candidates = st[(st.fold == "hold") & st.key.isin(held) & st.mass.between(230, 460)
                    & st.key.isin(pool.key) & ~st.key.isin(old.key)
                    & ~st.scaffold_group.isin(old.scaffold_group)].sort_values("n_spec", ascending=False).drop_duplicates("key").copy()
    np_mask = sum(1 << i for i in (2, 3, 4, 5, 6, 7, 10))
    candidates = candidates[(candidates.n_tims > 0) | ((candidates.libmask.astype(np.int64) & np_mask) != 0)].copy()
    candidates["cohort"] = np.where(candidates.n_tims > 0, "tims_synthetic", "public_np_proxy")
    def split(group):
        digest = hashlib.sha256(f"{SEED}:{int(group)}".encode()).hexdigest()
        return "dev" if int(digest[:8], 16) % 3 == 0 else "confirm"
    candidates["head_split"] = candidates.scaffold_group.map(split)
    chosen = []
    for head, count in (("dev", ndev), ("confirm", nconfirm)):
        for cohort in ("tims_synthetic", "public_np_proxy"):
            c = candidates[(candidates.head_split == head) & (candidates.cohort == cohort)]
            assert len(c) >= count // 2, (head, cohort, len(c))
            chosen.append(c.sample(count // 2, random_state=SEED))
    ids = pd.concat(chosen, ignore_index=True)
    assert ids.groupby("scaffold_group").head_split.nunique().max() == 1
    assert not set(ids.key) & (set(old.key) | used | set(mol.loc[mol.split.eq("train"), "key"]))
    wanted = st[st.key.isin(ids.key)]
    columns = ["ingest_lib", "inchikey14", "normalized_smiles", "instrument_type", "adduct", "ionization_mode",
               "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    q = pd.read_parquet(ROOT / "data/extracted/train.parquet", columns=columns,
                        filters=[("inchikey14", "in", wanted.inchikey14.tolist())])
    q["key"] = q.inchikey14.map(st.set_index("inchikey14").key)
    metric = pd.read_parquet(ROOT / "weights/metric_keys.parquet", columns=["normalized_smiles", "metric_key"])
    assert np.array_equal(q.key, q.normalized_smiles.map(metric.set_index("normalized_smiles").metric_key))
    lookup = ids.set_index("key")
    rows = []
    for key, g in q.groupby("key", sort=True):
        info = lookup.loc[key]
        source = "enveda-180" if info.cohort == "tims_synthetic" else g.ingest_lib.value_counts().index[0]
        g = g[g.ingest_lib.eq(source)].copy()
        g["ce_tag"] = g.collision_energy_ev.map(str)
        g = g.drop_duplicates(["adduct", "ionization_mode", "ce_tag"]).head(6)
        assert len(g), key
        for rec in g.drop(columns="ce_tag").to_dict("records"):
            rec.update(split=info.head_split, cohort=info.cohort, source_lib=LIB_IX[source])
            rows.append(rec)
    queries = pd.DataFrame(rows)
    assert set(queries.key) == set(ids.key)
    ids.to_parquet(OUT / "identities.parquet", index=False)
    queries.to_parquet(OUT / "queries.parquet", index=False)
    save("manifest.json", dict(seed=SEED, ndev=ndev, nconfirm=nconfirm,
         checkpoint_sha256=sha(m3b_pilot.CKPT), audit_sha256=sha(OUT / "audit.json"),
         exclusion="both neural training sets, checkpoint-selection 1000, all old M3b keys/scaffolds; FPNet hold only",
         counts={"/".join(k): int(v) for k, v in ids.groupby(["head_split", "cohort"]).size().items()},
         query_sha256=sha(OUT / "queries.parquet"), candidate_policy="existing fold-safe engine, no truth injection",
         scoring_policy="source neural scorer + source final layer; frozen CUSTOM .25/.75 and documentation priors",
         confirmation_policy="generate and score features without evaluating confirm labels; report dev only",
         caveat="Candidate engine omits refreshed second engine/PubChem, physical, simulators and outsider fill; not full-stack CV"))
    print("SPLIT FROZEN", len(ids), "identities;", len(queries), "spectra", flush=True)


def evidence() -> None:
    """Convert engine groups to the frozen neural scorer's exact input schema."""
    from casmi.engine import FEATURES
    sys.path.insert(0, str(OUT / "source"))
    import neural_scores
    _, feat, _ = neural_scores.load_model(V1, "best_validation_model.pt", "cpu")
    pop = sum(np.load(ROOT / f"assets/pool_pop/{n}.npy").astype(float) for n in ("pool_lsid", "pool_lpmid"))
    queries = pd.read_parquet(OUT / "queries.parquet")
    entries, base, query_rows, cases = [], [], [], []
    lib_col = FEATURES.index("lib_max")
    identity_cache = {}
    paths = sorted((OUT / "groups").glob("*.json"))
    started = time.monotonic()
    for number, path in enumerate(paths, 1):
        rec = json.loads(path.read_text())
        data = np.load(path.with_suffix(".npz"))
        order = dedup_poolpop(data["keys"], data["pid"], data["score"], pop) if len(data["pid"]) else []
        kept, seen = [], set()
        for i in order:
            s = str(data["smiles"][i])
            if s not in identity_cache:
                identity_cache[s] = feat.structure(s)[0]
            key = identity_cache[s]
            if key not in seen:
                seen.add(key)
                kept.append((i, s, key))
            if len(kept) == 25:
                break
        cases.append({k: rec[k] for k in ("gid", "key", "split", "cohort", "regime")} | dict(
            n_candidates=len(kept), candidate_recall=rec["key"] in seen,
            engine_candidate_recall=bool(rec["candidate_recall"])))
        if not kept:
            continue
        gid = rec["gid"]
        base.append(dict(molecule_id=gid, smiles=";".join(s for _, s, _ in kept)))
        library = float(data["x"][:, lib_col].max())
        for rank, (i, s, key) in enumerate(kept, 1):
            entries.append(dict(molecule_id=gid, smiles=s, key=key, baseline_rank=rank,
                                processed=True, library_max=library))
        q = queries[queries.key.eq(rec["key"])]
        if rec["regime"] == "generated_single":
            q = q.head(1)
        q = q.copy()
        q["molecule_id"] = gid
        query_rows.append(q)
        if number % 50 == 0:
            elapsed = time.monotonic() - started
            print(f"evidence {number}/{len(paths)} {elapsed:.0f}s ETA={elapsed / number * (len(paths)-number):.0f}s", flush=True)
    pd.DataFrame(entries).to_parquet(OUT / "evidence.parquet", index=False)
    pd.DataFrame(base).to_csv(OUT / "baseline.csv", index=False)
    pd.concat(query_rows, ignore_index=True).to_parquet(OUT / "case_queries.parquet", index=False)
    pd.DataFrame(cases).to_parquet(OUT / "cases.parquet", index=False)
    save("candidate_identities.json", identity_cache)
    print("EVIDENCE COMPLETE", len(cases), "cases", len(entries), "candidates; empty cases retained for evaluation", flush=True)


def score(tag: str) -> None:
    sys.path.insert(0, str(OUT / "source"))
    from neural_scores import score as public_score
    bundle = V1 if tag == "v1" else LONG
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert sha(OUT / "queries.parquet") == manifest["query_sha256"]
    assert sha(OUT / "audit.json") == manifest["audit_sha256"]
    assert sha(bundle / "best_validation_model.pt") == json.loads((OUT / "audit.json").read_text())["files"][f"{tag}/best_validation_model.pt"]
    public_score(bundle, "best_validation_model.pt", OUT / "evidence.parquet", OUT / "case_queries.parquet",
                 OUT / f"neural_{tag}.parquet", "cuda")
    errors = json.loads((OUT / f"neural_{tag}.parquet.errors.json").read_text())
    # Keep the source's explicit baseline fallback for unusable peak lists.
    # These cases remain in all denominators; do not select nicer spectra.
    assert all(e["error"] == "No usable spectra after the training preprocessing filters" for e in errors), errors
    print("expected preprocessing fallbacks retained:", len(errors), flush=True)


def late() -> None:
    """Run the pinned CUSTOM consensus and final-layer functions, not a rewrite."""
    import shutil
    sys.path.insert(0, str(OUT / "source"))
    from consensus import build_variants

    assert list((OUT / "priors").rglob("pool_popularity.csv")), "documentation-prior table missing"
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert sha(OUT / "queries.parquet") == manifest["query_sha256"]
    assert sha(OUT / "audit.json") == manifest["audit_sha256"]
    dest = OUT / "late"
    dest.mkdir(exist_ok=True)
    cfg = {}
    nb = json.loads(SOURCE.read_text())
    exec(compile("".join(nb["cells"][1]["source"]), str(SOURCE), "exec"), cfg)
    assert cfg["CUSTOM"] == dict(w_top=.25, w_mid=.75, rescue=0)
    reports, moves = build_variants(OUT / "neural_v1.parquet", OUT / "baseline.csv", dest / "variants",
                                   presets={"CUSTOM": cfg["CUSTOM"]}, offset=cfg["RRF_OFFSET"])
    moves.to_parquet(dest / "custom_moves.parquet", index=False)
    shutil.copy2(dest / "variants/submission_CUSTOM.csv", dest / "submission.csv")
    shutil.copy2(OUT / "neural_v1.parquet", dest / "neural_candidate_features.parquet")
    shutil.copy2(OUT / "neural_long.parquet", dest / "neural_candidate_features_long.parquet")
    final_tree = ast.parse("".join(nb["cells"][18]["source"]))
    functions = ast.Module(body=[n for n in final_tree.body if isinstance(n, ast.FunctionDef)], type_ignores=[])
    identity = json.loads((OUT / "candidate_identities.json").read_text())
    base = pd.read_csv(OUT / "baseline.csv", dtype=str)
    scope = dict(cfg, Path=Path, np=np, pd=pd, hashlib=hashlib, lru_cache=lru_cache,
                 glob=__import__("glob"), os=__import__("os"), ROOT=dest, INPUT=OUT / "priors",
                 LONG_OK=True, SAMPLE_IDS=base.molecule_id.tolist(), identity_map=lambda: identity,
                 OUTSIDER_FILL=False)
    exec(compile(functions, str(SOURCE), "exec"), scope)
    report = scope["_final_layer"]()
    nf = pd.read_parquet(OUT / "neural_v1.parquet")
    lf = pd.read_parquet(OUT / "neural_long.parquet")
    inactive = set(nf.loc[~nf.neural_ok, "molecule_id"])
    assert inactive == set(lf.loc[~lf.neural_ok, "molecule_id"])
    assert report["status"] == "applied" and report["ensemble_rows"] == len(base) - len(inactive)
    assert report["dup_removed"] == report["top1_changed"] == report["outsider_fills"] == 0
    final = pd.read_csv(dest / "submission.csv", dtype=str)
    custom = pd.read_csv(dest / "variants/submission_CUSTOM.csv", dtype=str)
    assert final.molecule_id.equals(base.molecule_id)
    for b, c, f in zip(base.smiles, custom.smiles, final.smiles):
        assert sorted(b.split(";")) == sorted(f.split(";"))
        assert c.split(";")[0] == f.split(";")[0]
    save("late_report.json", dict(source_sha256=SOURCE_SHA, consensus=reports, final=report,
         neural_scorer_sha256=sha(OUT / "source/neural_scores.py"),
         final_function_source_sha256=hashlib.sha256(ast.unparse(functions).encode()).hexdigest(),
         preprocessing_fallback_cases=sorted(inactive),
         candidate_sets_preserved=True, physical_leader_changes=False, outsider_fill=False,
         limitation="Exact late source functions and frozen weights; upstream candidate stack and full-refit models replaced by query-excluded proxy."))
    print("LATE LAYER COMPLETE", len(base), "nonempty cases; dual-neural ensemble and documentation priors", flush=True)


def parity() -> None:
    """Compare saved public-scorer outputs with the trainer's mean-embedding math."""
    import torch
    sys.path.insert(0, str(OUT / "source"))
    from neural_scores import load_model

    cases = pd.read_parquet(OUT / "cases.parquet")
    queries = pd.read_parquet(OUT / "case_queries.parquet")
    dev = set(cases.loc[cases.split.eq("dev"), "gid"])
    counts = queries.groupby("molecule_id").size()
    selected = [mid for mid in counts[counts.gt(1)].index if mid in dev][:3]
    assert len(selected) == 3
    errors = {}
    evidence = pd.read_parquet(OUT / "evidence.parquet")
    receipts = {}
    torch.set_num_threads(4)
    with torch.inference_mode():
        for tag, bundle in (("v1", V1), ("long", LONG)):
            model, feat, cfg = load_model(bundle, "best_validation_model.pt", "cuda")
            saved = pd.read_parquet(OUT / f"neural_{tag}.parquet")
            assert saved[evidence.columns].equals(evidence)
            assert np.isfinite(saved[["neural_cos", "neural_fp", "neural_score"]].to_numpy()).all()
            fallback = json.loads((OUT / f"neural_{tag}.parquet.errors.json").read_text())
            assert all(e["error"] == "No usable spectra after the training preprocessing filters" for e in fallback)
            receipts[tag] = dict(checkpoint_sha256=sha(bundle / "best_validation_model.pt"),
                                 output_sha256=sha(OUT / f"neural_{tag}.parquet"),
                                 fallback_cases=[e["molecule_id"] for e in fallback])
            for mid in selected:
                g = saved[saved.molecule_id.eq(mid)].sort_values("baseline_rank", kind="stable")
                q = queries[queries.molecule_id.eq(mid)]
                records = []
                for row in q.itertuples(index=False):
                    peaks, n = feat.peaks(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz, cfg["max_peaks"])
                    if n >= cfg["min_peaks"]:
                        meta, adduct = feat.metadata(row.precursor_mz, row.adduct, row.ionization_mode, row.collision_energy_ev)
                        records.append((peaks, n, meta, adduct))
                assert len(records) > 1
                z, p = model.encode_spectra(
                    torch.tensor(np.stack([r[0] for r in records]), device="cuda"),
                    torch.tensor([r[1] for r in records], device="cuda"),
                    torch.tensor(np.stack([r[2] for r in records]), device="cuda"),
                    torch.tensor([r[3] for r in records], device="cuda"))
                fp = torch.tensor(np.stack([feat.structure(s, cfg["fp_bits"])[-1] for s in g.smiles]),
                                  device="cuda", dtype=torch.float32)
                reference = ((model.encode_molecules(fp) @ z.mean(0)) / cfg["temperature"]
                             + cfg["fp_score_weight"] * (fp @ p.mean(0)) / cfg["fp_bits"]).cpu().numpy()
                difference = float(np.max(np.abs(reference - g.neural_score.to_numpy())))
                assert difference < 1e-4, (tag, mid, difference)
                errors[f"{tag}/{mid}"] = difference
            del model
            torch.cuda.empty_cache()
    save("parity.json", dict(passed=True, multi_spectrum_cases_per_model=3, max_absolute_errors=errors,
                              scorer_sha256=sha(OUT / "source/neural_scores.py"),
                              evidence_sha256=sha(OUT / "evidence.parquet"),
                              query_sha256=sha(OUT / "case_queries.parquet"), models=receipts,
                              reference="trainer mean-spectrum-embedding formula, same float32 inference preprocessing",
                              tolerance=1e-4, confirmation_labels_opened=False))
    print("SCORER PARITY PASSED", max(errors.values()), flush=True)


def report_dev() -> None:
    """Open only development labels; preserve fresh confirmation for later A/B."""
    path = OUT / "development_report.json"
    if path.exists():
        raise RuntimeError("development report exists; preserve frozen artifacts")
    assert json.loads((OUT / "parity.json").read_text())["passed"]
    cases = pd.read_parquet(OUT / "cases.parquet")
    dev = cases[cases.split.eq("dev")].copy()
    identity = json.loads((OUT / "candidate_identities.json").read_text())
    methods = {"engine_pop": OUT / "baseline.csv",
               "v1_custom": OUT / "late/variants/submission_CUSTOM.csv",
               "dual_neural_doc": OUT / "late/submission.csv"}
    rows = []
    for name, filename in methods.items():
        answers = pd.read_csv(filename, dtype=str).set_index("molecule_id").smiles.to_dict()
        for r in dev.itertuples(index=False):
            text = answers.get(r.gid, "")
            keys = [identity[s] for s in text.split(";")] if text else []
            rr = next((1. / i for i, k in enumerate(keys, 1) if k == r.key), 0.)
            rows.append(dict(gid=r.gid, key=r.key, cohort=r.cohort, regime=r.regime, method=name,
                             rr=rr, top1=int(rr == 1), shortlist_recall=int(r.candidate_recall),
                             engine_candidate_recall=int(r.engine_candidate_recall), n_candidates=r.n_candidates))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "development_per_query.csv", index=False)
    summary = frame.groupby(["method", "cohort", "regime"]).agg(
        cases=("gid", "size"), mrr=("rr", "mean"), top1=("top1", "mean"),
        shortlist_recall=("shortlist_recall", "mean"), engine_recall=("engine_candidate_recall", "mean"))
    summary.to_csv(OUT / "development_summary.csv")
    macro = frame.groupby(["method", "key"]).rr.mean().groupby("method").mean().to_dict()
    wide = frame.pivot(index=["gid", "key"], columns="method", values="rr")
    delta = (wide.dual_neural_doc - wide.engine_pop).groupby(level="key").mean()
    rng = np.random.default_rng(SEED)
    boot = np.array([rng.choice(delta.values, len(delta), replace=True).mean() for _ in range(5000)])
    cids = set(cases.loc[cases.split.eq("confirm"), "key"])
    assert not set(frame.key) & cids
    save("development_report.json", dict(identities=dev.key.nunique(), cases=len(dev), macro_mrr=macro,
         paired_delta=float(delta.mean()), ci95=np.quantile(boot, [.025, .975]).tolist(),
         improved_identities=int(delta.gt(0).sum()), worsened_identities=int(delta.lt(0).sum()),
         confirmation_identities=len(cids), confirmation_labels_opened=False,
         no_scoring_slot=True, no_fitting=True,
         interpretation="Development diagnostic of a query-excluded late-neural proxy, not an estimate of 0.473 leaderboard performance."))
    print(summary.to_string(), flush=True)
    print("DEVELOPMENT REPORT COMPLETE; confirmation labels unopened", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["fetch", "audit", "prepare", "features", "evidence", "v1", "long", "late", "parity", "report"])
    p.add_argument("--ndev", type=int, default=100)
    p.add_argument("--nconfirm", type=int, default=200)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "fetch": fetch()
    elif a.stage == "audit": audit()
    elif a.stage == "prepare": prepare(a.ndev, a.nconfirm)
    elif a.stage == "features":
        m3b_pilot.OUT = OUT
        m3b_pilot.features()
    elif a.stage == "evidence": evidence()
    elif a.stage == "late": late()
    elif a.stage == "parity": parity()
    elif a.stage == "report": report_dev()
    else: score(a.stage)


if __name__ == "__main__":
    main()
