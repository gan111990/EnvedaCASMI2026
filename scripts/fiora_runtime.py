#!/usr/bin/env python
"""Portable frozen FIORA positive-mode postprocessor for complete submissions."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

STATE_SHA = "cfbdee59c95ed18dcebc47f8fd9c5bef001c241bd3fb39cf32e16454379379b9"
INSTRUMENTS = ["timsTOF", "Orbitrap", "other"]


def cosine(observed_mz, observed_it, predicted: dict) -> float:
    """Strict20ppm one-to-one sqrt cosine, identical to the confirmed scorer."""
    om, oi = np.asarray(observed_mz, float), np.asarray(observed_it, float)
    pm, pi = np.asarray(predicted["mz"], float), np.asarray(predicted["intensity"], float)
    good = np.isfinite(om) & np.isfinite(oi) & (om > 0) & (oi > 0)
    om, oi = om[good], oi[good]
    unique, inv = np.unique(np.round(pm, 8), return_inverse=True)
    pi = np.bincount(inv, weights=pi); pm = unique
    denominator = np.sqrt(oi.sum()*pi.sum())
    if not denominator: return 0.
    edges = []
    for i, mass in enumerate(om):
        for j in np.where(abs(pm-mass) <= mass*20e-6)[0]:
            edges.append((float(np.sqrt(oi[i]*pi[j])), i, int(j)))
    used_o, used_p, numerator = set(), set(), 0.
    for value, i, j in sorted(edges, reverse=True):
        if i not in used_o and j not in used_p:
            numerator += value; used_o.add(i); used_p.add(j)
    return numerator/denominator


def supported_views(g: pd.DataFrame) -> pd.DataFrame:
    """Use at most two single-energy positive protonated endpoint views."""
    g = g[g.adduct.eq("[M+H]+") & g.ionization_mode.eq("positive")].copy()
    def single(value):
        a = np.asarray(value if value is not None else [], dtype=float).reshape(-1)
        return float(a[0]) if len(a) == 1 and np.isfinite(a[0]) else np.nan
    g["ce"] = g.collision_energy_ev.map(single)
    g = g[g.ce.between(0,100)].sort_values("ce", kind="stable").drop_duplicates("ce")
    if len(g) > 2: g = pd.concat([g.head(1),g.tail(1)])
    g["instrument"] = np.where(g.instrument_type.eq("timsTOF"), "timsTOF", np.where(g.instrument_type.eq("Orbitrap"), "Orbitrap", "other"))
    return g


class Scorer:
    """Load the state-only checkpoint once; never train or access a network."""
    def __init__(self, model_dir: Path, device: str = "cuda:0") -> None:
        import rdkit
        import torch
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize
        from fiora.GNN.FioraModel import FioraModel
        from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
        from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
        from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
        from fiora.MS.SimulationFramework import SimulationFramework
        assert rdkit.__version__ == "2026.03.3", rdkit.__version__
        assert hashlib.sha256((model_dir / "best_state.pt").read_bytes()).hexdigest() == STATE_SHA
        torch.set_num_threads(4); RDLogger.DisableLog("rdApp.*")
        self.model = FioraModel.load_from_state_dict(str(model_dir / "best.pt")).to(device).eval()
        self.sim = SimulationFramework(None, dev=device)
        self.node = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
        self.bond = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
        self.cov = CovariateFeatureEncoder(sets_overwrite={"instrument":INSTRUMENTS,"precursor_mode":["[M+H]+"]})
        self.rt = CovariateFeatureEncoder(feature_list=["molecular_weight","precursor_mode","instrument","element_composition"], sets_overwrite={"instrument":INSTRUMENTS,"precursor_mode":["[M+H]+"]})
        self.Chem, self.formula_fn, self.taut = Chem, rdMolDescriptors.CalcMolFormula, rdMolStandardize.TautomerEnumerator()

    @lru_cache(maxsize=1024)
    def identity(self, smiles: str) -> tuple[str, str]:
        mol = self.Chem.MolFromSmiles(smiles)
        if mol is None: raise ValueError("invalid candidate SMILES")
        return self.Chem.MolToInchiKey(self.taut.Canonicalize(mol))[:14], self.formula_fn(mol)

    @lru_cache(maxsize=64)
    def molecule(self, smiles: str):
        from fiora.MOL.Metabolite import Metabolite
        mol = Metabolite(smiles); mol.create_molecular_structure_graph()
        mol.compute_graph_attributes(self.node,self.bond); mol.fragment_MOL(depth=1)
        return mol

    def scores(self, smiles: list[str], views: pd.DataFrame) -> list[dict]:
        import torch
        result = []
        for position, s in enumerate(smiles,1):
            key, formula = self.identity(s); mol = self.molecule(s); values = []
            for r in views.itertuples(index=False):
                mol.add_metadata(dict(name="incoming",collision_energy=float(r.ce),precursor_mode="[M+H]+",instrument=r.instrument,precursor_mz=float(r.precursor_mz)),self.cov,self.rt)
                with torch.no_grad():
                    predicted = self.sim.simulate_and_score(mol,model=self.model,query_peaks=None,as_batch=True,min_intensity=.00001)["sim_peaks"]
                mz = np.asarray(r.ms2_mzs); it = np.asarray(r.ms2_normalized_intensities)
                mask = mz <= r.precursor_mz+2; ix = np.argsort(-it[mask],kind="stable")[:512]
                values.append(cosine(mz[mask][ix],it[mask][ix],predicted))
            score = float(np.mean(values))
            if not np.isfinite(score): raise ValueError("nonfinite FIORA similarity")
            result.append(dict(position=position,smiles=s,metric_key=key,formula=formula,fiora=score))
        return result


def reorder(scored: list[dict], weight: float) -> list[str]:
    """Compete only in existing positions of the incumbent's formula."""
    if not scored: return []
    group = [i for i,r in enumerate(scored) if r["formula"] == scored[0]["formula"]]
    values = np.array([scored[i]["fiora"] for i in group]); z = (values-values.mean())/(values.std()+1e-9)
    order = np.argsort(-(-np.log1p(np.asarray(group))+weight*z),kind="stable")
    output = [r["smiles"] for r in scored]
    for i,j in zip(group,order): output[i] = scored[group[j]]["smiles"]
    assert sorted(output) == sorted(r["smiles"] for r in scored)
    return output


def apply(frame: pd.DataFrame, queries: pd.DataFrame, model_dir: Path,
          weight: float = .25, device: str = "cuda:0", checkpoint=None) -> tuple[pd.DataFrame, dict]:
    """Preserve all IDs and membership; any molecule error keeps its full list."""
    assert list(frame.columns) == ["molecule_id","smiles"] and frame.molecule_id.is_unique
    out = frame.copy(); report = dict(weight=weight,rows=len(frame),eligible=0,scored=0,reordered=0,leaders_changed=0,
                                    unsupported=0,singleton=0,no_same_formula=0,failures=[],state_sha256=STATE_SHA)
    if weight == 0:
        report["status"] = "exact_noop"; return out, report
    started = time.perf_counter(); scorer = Scorer(model_dir,device)
    byid = {str(k):g for k,g in queries.groupby("molecule_id",sort=False)}
    for n,(index,r) in enumerate(frame.iterrows(),1):
        original = r.smiles.split(";")
        if len(original) < 2:
            report["singleton"] += 1; continue
        g = byid.get(str(r.molecule_id))
        if g is None:
            report["unsupported"] += 1; continue
        try:
            views = supported_views(g)
            if views.empty:
                report["unsupported"] += 1; continue
            ids = [scorer.identity(s) for s in original]
            assert len({k for k,_ in ids}) == len(original), "duplicate metric identity in base list"
            if sum(f == ids[0][1] for _,f in ids) < 2:
                report["no_same_formula"] += 1; continue
            report["eligible"] += 1
            scored = scorer.scores(original,views); new = reorder(scored,weight)
            report["scored"] += 1
            assert set(new) == set(original) and len(new) == len(original) <= 25
            out.at[index,"smiles"] = ";".join(new)
            report["reordered"] += int(new != original)
            report["leaders_changed"] += int(new[0] != original[0])
        except Exception as exc:
            # Reversible per-molecule fallback, with an explicit, counted receipt.
            report["failures"].append(dict(molecule_id=str(r.molecule_id),error=repr(exc)[:400]))
            print("FIORA INPUT FAILURE",r.molecule_id,repr(exc),flush=True)
        if n % 20 == 0:
            if checkpoint is not None: checkpoint(out)
            print("FIORA",n,"/",len(frame),"scored",report["scored"],"elapsed",round(time.perf_counter()-started),flush=True)
    report.update(status="applied",seconds=time.perf_counter()-started)
    assert out.molecule_id.equals(frame.molecule_id)
    assert all(sorted(a.split(";")) == sorted(b.split(";")) for a,b in zip(frame.smiles,out.smiles))
    return out,report


def benchmark(queries: pd.DataFrame, candidates: list[str], model_dir: Path, device: str) -> dict:
    """Benchmark25-candidate workloads; no answers are changed by this test."""
    scorer = Scorer(model_dir,device); candidates = list(dict.fromkeys(candidates))[:25]
    assert len(candidates) == 25
    jobs = []
    for _,g in queries.groupby("molecule_id",sort=False):
        views = supported_views(g)
        if not views.empty: jobs.append(views)
        if len(jobs) == 8: break
    started = time.perf_counter(); rows = 0
    for views in jobs:
        rows += len(scorer.scores(candidates,views))
    seconds = time.perf_counter()-started
    return dict(molecules=len(jobs),candidates=rows,seconds=seconds,
                projected400x25_seconds=seconds/max(len(jobs),1)*400,
                scope="8 actual query groups x25 candidates; runtime stress only, no ranking/accuracy claim")


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--test",type=Path,required=True)
    p.add_argument("--input",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True); p.add_argument("--report",type=Path,required=True)
    p.add_argument("--device",default="cuda:0"); p.add_argument("--weight",type=float,default=.25)
    p.add_argument("--benchmark",action="store_true"); a = p.parse_args()
    frame = pd.read_csv(a.input,dtype=str,keep_default_na=False)
    cols = ["molecule_id","adduct","ionization_mode","collision_energy_ev","instrument_type","precursor_mz","ms2_mzs","ms2_normalized_intensities"]
    q = pd.read_parquet(a.test,columns=cols)
    assert set(frame.molecule_id) == set(q.molecule_id.astype(str))
    def write(out):
        tmp = a.output.with_suffix(".fiora.tmp"); out.to_csv(tmp,index=False); tmp.replace(a.output)
    out,rep = apply(frame,q,a.model_dir,a.weight,a.device,checkpoint=write); write(out)
    if a.benchmark:
        smiles = [s for row in frame.smiles for s in row.split(";")]
        rep["benchmark"] = benchmark(q,smiles,a.model_dir,a.device)
    a.report.write_text(json.dumps(rep,indent=2,allow_nan=False))
    print("FIORA_RUNTIME_OK",json.dumps(rep),flush=True)


if __name__ == "__main__": main()
