#!/usr/bin/env python
"""Bounded DreaMS compatibility and supervised-head engineering pilot.

Use public examples and previously OPENED competition identities only.
No fresh query outcomes, hosted inference, submission, or backbone fine-tuning.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "assets/b2_run/dreams_pilot"
SOURCE=ROOT / "assets/dreams"
PIN="dbec3a0b514a99e5056cfccde4559fda8cfe8129"
LEGACY=ROOT / "assets/dreams_legacy"
LEGACY_PIN="d35b34b0caee38348098cda852bff30d8b25cd25"
STATE=ROOT / "assets/dreams_weights/ssl_model.ckpt"
STATE_SHA="4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"
SEED=20261108
sys.path[:0]=[str(SOURCE),str(LEGACY),str(ROOT / "scripts")]


def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()


def save(name,value) -> None:
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/name;tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(p)


def audit() -> None:
    assert subprocess.check_output(["git","-C",str(SOURCE),"rev-parse","HEAD"],text=True).strip()==PIN
    assert subprocess.check_output(["git","-C",str(LEGACY),"rev-parse","HEAD"],text=True).strip()==LEGACY_PIN
    hashes={str(p.relative_to(SOURCE)):sha(p) for p in [SOURCE / "LICENSE",SOURCE / "setup.py",
        SOURCE / "dreams/models/dreams/dreams.py",SOURCE / "dreams/utils/data.py",
        SOURCE / "dreams/utils/dformats.py",SOURCE / "dreams/models/dreams/layers.py",SOURCE / "dreams/models/heads/heads.py"]}
    hashes["legacy/LICENSE"]=sha(LEGACY / "LICENSE")
    save("source_audit.json",dict(source_commit=PIN,source_url="https://github.com/pluskal-lab/DreaMS",files=hashes,
         legacy_commit=LEGACY_PIN,legacy_source="https://github.com/roman-bushuiev/msml_legacy_architectures",legacy_license="MIT",
         code_license="MIT",weights="roman-bushuiev/DreaMS ssl_model.ckpt; model card MIT; revision and hash in checkpoint_receipt.json",
         representation="Spectrum encoder; cannot encode molecular SMILES without another model/head",
         conditioning="DataFormatA training charge+1, precursor/fragment mass ceiling1000; no CE/adduct/instrument input in default forward",
         initial_guard="positive[M+H]+ only; finite positive mass/intensities, >=3 cleaned peaks, precursor and fragments<=1000",
         provenance="GeMS self-supervised pretraining; overlap with official GNPS/MoNA/public queries unresolved. Do not claim backbone identity/scaffold exclusion.",
         scope="Compatibility and engineering only, using opened labels; no independent ranking evidence"))


def prepare() -> None:
    """Freeze a compact already-opened train/validation split before fitting."""
    if (OUT / "engineering_design.json").exists():raise RuntimeError("Engineering design already frozen")
    folder=ROOT / "assets/b2_run/fiora_train_v1"
    ids=pd.read_parquet(folder / "identities.parquet")
    parts=[]
    for split,count in [("train",128),("dev",32)]:
        for cohort in ["public_np_proxy","tims_synthetic"]:
            c=ids[ids.split.eq(split)&ids.cohort.eq(cohort)].copy()
            c["order"]=c.key.map(lambda k:hashlib.sha256(f"{SEED}:{k}".encode()).hexdigest())
            c=c.sort_values("order").drop_duplicates("scaffold_group").head(count//2)
            assert len(c)==count//2
            parts.append(c.drop(columns="order"))
    chosen=pd.concat(parts,ignore_index=True)
    assert chosen.groupby("scaffold_group").split.nunique().max()==1
    assert not chosen.split.eq("confirm").any()
    chosen.to_parquet(OUT / "engineering_identities.parquet",index=False)
    save("engineering_design.json",dict(seed=SEED,identities=160,train=128,val=32,
         identities_sha256=sha(OUT / "engineering_identities.parquet"),backbone="frozen released SSL DreaMS",
         head=dict(hidden=256,output_bits=2048,radius=2,epochs=5,batch_size=32,lr=.001,weight_decay=.0001),
         sampling="One total weight per identity; two endpoint views averaged before head fitting",
         exclusion="Head train/validation scaffold and metric-key disjoint; both already OPENED; no fresh confirmation",
         claim="Finite gradients, reload parity and input engineering only; no CV or ranking improvement claim"))
    q=pd.read_parquet(folder / "queries.parquet")
    q=q[q.key.isin(chosen.key)].copy()
    assert set(q.key)==set(chosen.key)
    q.to_parquet(OUT / "engineering_queries.parquet",index=False)
    print("ENGINEERING SPLIT FROZEN",len(chosen),"identities",len(q),"spectra",flush=True)


def population() -> None:
    """Inspect scalar metadata only; freeze a new scaffold-fold proposal.

    Do not reserve or open new confirmation spectra in a compatibility pilot.
    """
    if (OUT / "population_audit.json").exists():raise RuntimeError("Population audit frozen already")
    st=pd.read_parquet(ROOT / "assets/pool_v1/train_structs.parquet").merge(
        pd.read_parquet(ROOT / "assets/ckpts/split.parquet"),on="sid",how="left",validate="one_to_one")
    sc=pd.read_parquet(ROOT / "assets/foldsafe_kit/structures.parquet",columns=["inchikey14","scaffold_group"]).drop_duplicates("inchikey14")
    st=st.merge(sc,on="inchikey14",validate="many_to_one")
    assert st.scaffold_group.notna().all() and st.groupby("key").scaffold_group.nunique().max()==1
    usage=json.loads((ROOT / "assets/b2_run/validation_usage.json").read_text())
    opened=pd.concat([pd.read_parquet(ROOT / p["identities"]) for p in usage["populations"]])
    for item in usage.get("reservations",[]):
        x=pd.read_parquet(ROOT / item["identities"])
        if "split_column" in item:x=x[x[item["split_column"]].eq(item["split_value"])]
        opened=pd.concat([opened,x])
    columns=["inchikey14","normalized_smiles","instrument_type","ingest_lib","adduct","ionization_mode","precursor_mz"]
    q=pd.read_parquet(ROOT / "data/extracted/train.parquet",columns=columns)
    q=q[q.adduct.eq("[M+H]+")&q.ionization_mode.eq("positive")&q.precursor_mz.between(0,1000,inclusive="right")].copy()
    metric=pd.read_parquet(ROOT / "weights/metric_keys.parquet",columns=["normalized_smiles","metric_key"]).set_index("normalized_smiles").metric_key
    q["key"]=q.normalized_smiles.map(metric);assert q.key.notna().all()
    old_key=q.inchikey14.map(st.set_index("inchikey14").key)
    conflicts=q.key.ne(old_key);quarantine=set(q.loc[conflicts,"key"])|set(old_key[conflicts])
    quarantine_scaffolds=set(st.loc[st.key.isin(quarantine),"scaffold_group"])
    info=st.sort_values("n_spec",ascending=False).drop_duplicates("key").copy()
    tims_keys=set(info.loc[info.n_tims.gt(0),"key"])
    synthetic=set(q.loc[q.ingest_lib.eq("enveda-180")&q.instrument_type.eq("timsTOF"),"key"])
    np_sources=["riken","gnps","massbank","mona","spectraverse","msdial","masaryk"]
    natural=set(q.loc[~q.key.isin(tims_keys)&q.ingest_lib.isin(np_sources),"key"])
    c=info[info.fold.eq("hold")&info.mass.between(230,460)&info.key.isin(synthetic|natural)
           &~info.key.isin(quarantine)&~info.scaffold_group.isin(quarantine_scaffolds)
           &~info.key.isin(opened.key)&~info.scaffold_group.isin(opened.scaffold_group)].copy()
    np_library_mask=sum(1<<i for i in (2,3,4,5,6,7,10))
    c=c[c.key.isin(synthetic)|((c.libmask.astype(np.int64)&np_library_mask)!=0)].copy()
    c["cohort"]=np.where(c.key.isin(synthetic),"tims_synthetic","public_np_proxy")
    mol=pd.read_parquet(ROOT / "assets/b2_run/neural_proxy/bundles/v1/casmi_spectrum_model_v1/molecules.parquet")
    selected=np.load(ROOT / "assets/b2_run/neural_proxy/bundles/v1/casmi_spectrum_model_v1/validation_candidates.npz")
    neural_held=set(mol.loc[mol.split.eq("validation"),"key"])-set(mol.iloc[[int(i) for i in selected.files]].key)
    c["old_neural_held"]=c.key.isin(neural_held)
    c["proposed_fold"]=c.scaffold_group.map(lambda s:int(hashlib.sha256(f"dreams-crossfit-v1:{int(s)}".encode()).hexdigest()[:8],16)%5)
    assert c.groupby("scaffold_group").proposed_fold.nunique().max()==1
    assert not set(c.key)&set(opened.key) and not set(c.scaffold_group)&set(opened.scaffold_group)
    c.to_parquet(OUT / "metadata_candidates.parquet",index=False)
    def counts(g):return {k:dict(identities=len(v),scaffolds=int(v.scaffold_group.nunique())) for k,v in g.groupby("cohort")}
    save("population_audit.json",dict(metadata_only=True,fresh_outcomes_opened=False,
         registered_usage_sha256=sha(ROOT / "assets/b2_run/validation_usage.json"),
         broader_fpnet_held=counts(c),old_joint_neural_intersection=counts(c[c.old_neural_held]),
         metric_conflict_spectra=int(conflicts.sum()),quarantined_keys=len(quarantine),
         np_cohort="non-tims identities with positive[M+H]+ in an actual query source riken/GNPS/MassBank/MoNA/spectraverse/MSDIAL/masaryk, plus library-mask bits2,3,4,5,6,7,10",
         proposed_folds={f"{cohort}/{fold}":int(n) for (cohort,fold),n in c.groupby(["cohort","proposed_fold"]).size().items()},
         gate="Do not carve another tiny old-joint NP confirmation. New head-supervised train/dev/confirmation must split all metric aliases and scaffolds before fitting.",
         proposal="New five-fold scaffold scheme for own supervised heads; fold0 confirmation,fold1 dev,fold2-4 train, sample sizes frozen before spectra materialization. Recompute matching baseline evidence on those same exclusions.",
         provenance="Frozen SSL pretraining exposure remains unknown. Existing full-refit neural heads and public candidate ranker may overlap broader keys; cannot claim full-stack CV by reusing their outputs.",
         next_gate="Resolve evaluation scope and freeze populations; require fresh NP/cohort-safe ranking improvement, matched baseline, offline/T4 parity before deployment. This metadata audit does not authorize a scoring slot."))
    print(json.dumps(json.loads((OUT / "population_audit.json").read_text()),indent=2),flush=True)


def disable_network() -> None:
    import requests
    import socket
    def forbidden(*args,**kwargs):raise RuntimeError("Network disabled during local DreaMS inference/training")
    requests.sessions.Session.request=forbidden;socket.create_connection=forbidden


def guarded_peaks(row):
    """Return finite positive peaks inside the initial supported input domain."""
    if row.adduct!="[M+H]+" or row.ionization_mode!="positive":
        raise ValueError("unsupported adduct or ion mode")
    if not np.isfinite(row.precursor_mz) or not 0<row.precursor_mz<=1000:
        raise ValueError("precursor outside finite (0,1000] domain")
    mz=np.asarray(row.ms2_mzs,float);it=np.asarray(row.ms2_normalized_intensities,float)
    if mz.shape!=it.shape:raise ValueError("peak mass/intensity shape mismatch")
    ok=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(mz<=1000)&(it>0)
    if ok.sum()<3:raise ValueError(f"only{int(ok.sum())} finite positive peaks within mass domain; require>=3")
    return np.stack([mz[ok],it[ok]])


def load_model():
    import torch
    from dreams.models.dreams.dreams import DreaMS
    assert subprocess.check_output(["git","-C",str(LEGACY),"rev-parse","HEAD"],text=True).strip()==LEGACY_PIN
    assert sha(STATE)==STATE_SHA
    # The verified authors' Lightning checkpoint includes custom preprocessing
    # objects. This explicit load is restricted to the pinned/checksummed file.
    checkpoint=torch.load(STATE,map_location="cpu",weights_only=False)
    hp=checkpoint["hyper_parameters"]
    model=DreaMS(**hp)
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    for name in ["ff_out","mz_masking_loss","ro_out"]:
        if hasattr(model,name):delattr(model,name)
    model.eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    args=hp["args"]
    save("checkpoint_audit.json",dict(sha256=STATE_SHA,parameters=sum(p.numel() for p in model.parameters()),
         dimension=model.d_model,layers=model.n_layers,heads=model.n_heads,
         charge_feature=bool(model.charge_feature),train_objective=model.train_objective,
         precision=str(next(model.parameters()).dtype),args={k:str(v) for k,v in vars(args).items()},
         legacy_commit=LEGACY_PIN,legacy_license="MIT",legacy_serialized_preprocessor=str(type(hp["spec_preproc"])),
         note="Released pretraining identity overlap unresolved; loaded self-supervised checkpoint, not supervised embedding head"))
    return model


def public() -> None:
    import torch
    from pyteomics import mgf
    from dreams.utils.data import SpectrumPreprocessor
    from dreams.utils.dformats import DataFormatA
    disable_network();torch.set_num_threads(4)
    assert torch.cuda.is_available(),"Run with GPU device access outside sandbox"
    model=load_model();prep=SpectrumPreprocessor(DataFormatA(),n_highest_peaks=100)
    # Upstream examples use NAME rather than TITLE; sequential MGF parsing
    # avoids an empty TITLE-based index in pyteomics' default IndexedMGF.
    rows=list(mgf.MGF(str(SOURCE / "data/examples/example_5_spectra.mgf")))
    assert len(rows)==5
    x=torch.tensor(np.stack([prep(np.stack([r['m/z array'],r['intensity array']]),
                                 float(r['params']['pepmass'][0]),high_form=False) for r in rows]))
    # The old get_embeddings helper hooks a feed-forward sublayer BEFORE its
    # residual/final normalization. For a trained head use the official
    # FineTuningHead.forward(no_head=True) representation instead.
    tree=ast.parse((SOURCE / "dreams/models/heads/heads.py").read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="FineTuningHead")
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="forward")
    scope={};exec(compile(ast.Module(body=[fn],type_ignores=[]),"official_head_forward","exec"),scope)
    with torch.inference_mode():
        cpu=model(x)[:,0,:].numpy()
        ref=scope["forward"](SimpleNamespace(backbone=model,precursor_emb=True),x,no_head=True).numpy()
    assert np.isfinite(cpu).all() and np.max(abs(cpu-ref))<1e-5
    model=model.cuda();torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():gpu=model(x.cuda())[:,0,:].cpu().numpy()
    similarity=(cpu*gpu).sum(1)/(np.linalg.norm(cpu,axis=1)*np.linalg.norm(gpu,axis=1))
    assert np.min(similarity)>.99999
    sizes=[]
    for batch in [8,16,32]:
        y=x.repeat((int(np.ceil(batch/len(x))),1,1))[:batch].cuda()
        torch.cuda.synchronize();start=time.perf_counter()
        with torch.inference_mode():
            for _ in range(3):model(y)
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        sizes.append(dict(batch=batch,spectra_per_second=3*batch/seconds,peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2))
    np.save(OUT / "public_embeddings.npy",gpu)
    save("public_parity.json",dict(passed=True,examples=len(rows),shape=list(gpu.shape),
         official_helper_max_abs=float(np.max(abs(cpu-ref))),cpu_gpu_min_cosine=float(similarity.min()),
         cpu_gpu_max_abs=float(np.max(abs(cpu-gpu))),gpu=torch.cuda.get_device_name(),benchmarks=sizes,
         note="Public example parity against authors' FineTuningHead no_head path, not intermediate FF hooks; no published golden vectors or ranking evidence"))
    print("PUBLIC PARITY PASSED",json.dumps(sizes),flush=True)


def smoke() -> None:
    import torch
    from rdkit import Chem,RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from dreams.utils.data import SpectrumPreprocessor
    from dreams.utils.dformats import DataFormatA
    disable_network();torch.set_num_threads(4);torch.manual_seed(SEED);np.random.seed(SEED);RDLogger.DisableLog("rdApp.*")
    assert json.loads((OUT / "public_parity.json").read_text())["passed"]
    design=json.loads((OUT / "engineering_design.json").read_text())
    assert sha(OUT / "engineering_identities.parquet")==design["identities_sha256"]
    model=load_model().cuda();prep=SpectrumPreprocessor(DataFormatA(),n_highest_peaks=100)
    queries=pd.read_parquet(OUT / "engineering_queries.parquet")
    chosen=pd.read_parquet(OUT / "engineering_identities.parquet").set_index("key")
    peak_inputs=[];kept=[];failures=[]
    for r in queries.itertuples(index=False):
        try:
            peak_inputs.append(prep(guarded_peaks(r),float(r.precursor_mz),high_form=False))
            kept.append(dict(key=r.key,smiles=r.normalized_smiles))
        except (ValueError,AssertionError) as exc:failures.append(dict(key=r.key,error=repr(exc)))
    start=time.perf_counter();features=[]
    for i in range(0,len(peak_inputs),16):
        with torch.inference_mode():features.append(model(torch.tensor(np.stack(peak_inputs[i:i+16]),device="cuda"))[:,0,:].cpu().numpy())
        print("DREAMS EMBED",min(i+16,len(peak_inputs)),"/",len(peak_inputs),flush=True)
    embedding_seconds=time.perf_counter()-start
    f=pd.DataFrame(np.concatenate(features),index=[x["key"] for x in kept]).groupby(level=0).mean().sort_index()
    keys=f.index.tolist()
    save("engineering_input_audit.json",dict(identities=len(keys),spectra=len(kept),failures=failures))
    assert len(keys)==len(chosen),"Engineering identities missing after preprocessing; see engineering_input_audit.json"
    enum=rdMolStandardize.TautomerEnumerator();fpgen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
    bykey={x["key"]:x["smiles"] for x in kept};labels=[]
    for key in keys:
        mol=enum.Canonicalize(Chem.MolFromSmiles(bykey[key]));assert Chem.MolToInchiKey(mol)[:14]==key
        labels.append(fpgen.GetFingerprintAsNumPy(mol).astype(np.float32))
    x=torch.tensor(f.to_numpy(),device="cuda");y=torch.tensor(np.stack(labels),device="cuda")
    train=torch.tensor(chosen.loc[keys,"split"].eq("train").to_numpy(),device="cuda");val=~train
    mean=x[train].mean(0);scale=x[train].std(0).clamp_min(1e-5);x=(x-mean)/scale
    head=torch.nn.Sequential(torch.nn.Linear(x.shape[1],256),torch.nn.GELU(),torch.nn.Linear(256,2048)).cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.0001)
    history=[]
    with torch.no_grad():initial=float(torch.nn.functional.binary_cross_entropy_with_logits(head(x[val]),y[val]))
    with torch.no_grad():
        marginal=y[train].mean(0).clamp(1e-5,1-1e-5)
        marginal_bce=float(torch.nn.functional.binary_cross_entropy(marginal.expand_as(y[val]),y[val]))
    for epoch in range(1,6):
        head.train();losses=[]
        indices=torch.where(train)[0][torch.randperm(int(train.sum()),device="cuda")]
        for batch in indices.split(32):
            opt.zero_grad();loss=torch.nn.functional.binary_cross_entropy_with_logits(head(x[batch]),y[batch])
            assert torch.isfinite(loss);loss.backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in head.parameters())
            opt.step();losses.append(float(loss.detach()))
        head.eval()
        with torch.no_grad():val_loss=float(torch.nn.functional.binary_cross_entropy_with_logits(head(x[val]),y[val]))
        history.append(dict(epoch=epoch,train_bce=float(np.mean(losses)),val_bce=val_loss));print(history[-1],flush=True)
    state={k:v.cpu() for k,v in head.state_dict().items()};torch.save(dict(state_dict=state,mean=mean.cpu(),scale=scale.cpu(),dimension=x.shape[1],bits=2048),OUT / "engineering_head.pt")
    new=torch.nn.Sequential(torch.nn.Linear(x.shape[1],256),torch.nn.GELU(),torch.nn.Linear(256,2048)).cuda();new.load_state_dict(state);new.eval()
    with torch.no_grad():reload_error=float((head(x[val])-new(x[val])).abs().max())
    assert reload_error==0 and all(np.isfinite(r['val_bce']) for r in history)
    save("engineering_smoke.json",dict(passed=True,identities=len(keys),train=int(train.sum()),val=int(val.sum()),
         spectra=len(kept),preprocessing_failures=failures,embedding_seconds=embedding_seconds,
         initial_val_bce=initial,history=history,reload_max_abs=reload_error,
         train_only_marginal_bit_prior_val_bce=marginal_bce,
         backbone_frozen=True,head_trained=True,head_sha256=sha(OUT / "engineering_head.pt"),
         peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,
         caveat="Engineering only on opened identities; decreasing unweighted sparse-bit BCE is not retrieval/ranking improvement. Pretraining overlap unknown."))
    print("DREAMS ENGINEERING SMOKE COMPLETE",flush=True)


def export() -> None:
    """Export source-free inference and verify a separate Torch-only process."""
    import torch
    from pyteomics import mgf
    from dreams.utils.data import SpectrumPreprocessor
    from dreams.utils.dformats import DataFormatA
    disable_network();torch.set_num_threads(4)
    assert json.loads((OUT / "public_parity.json").read_text())["passed"]
    rows=list(mgf.MGF(str(SOURCE / "data/examples/example_5_spectra.mgf")))
    prep=SpectrumPreprocessor(DataFormatA(),n_highest_peaks=100)
    x=torch.tensor(np.stack([prep(np.stack([r['m/z array'],r['intensity array']]),
                                 float(r['params']['pepmass'][0]),high_form=False) for r in rows]))
    model=load_model().cuda();gx=x.cuda()
    with torch.inference_mode():reference=model(gx).cpu()
    # The source constructs a device-specific constant inside forward. Move
    # that exact constant to a buffer so map_location and .to() also move it.
    model.register_buffer("_export_mass_scale",torch.tensor([model.dformat.max_mz,1.],device="cuda"))
    def normalize(self,spec):return spec/self._export_mass_scale
    model._DreaMS__normalize_spec=MethodType(normalize,model)
    # Upstream registers the same Fourier tensor under both b and a second
    # unused alias. Tracing rejects that alias; forward references b only.
    assert model.fourier_enc._parameters["Fourier frequencies"] is model.fourier_enc.b
    del model.fourier_enc._parameters["Fourier frequencies"]
    # Advanced [...,[0]] indexing bakes a CUDA index tensor into tracing.
    # Equivalent [...,0:1] slicing keeps the serialized graph device-neutral.
    tree=ast.parse((SOURCE / "dreams/models/dreams/dreams.py").read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="DreaMS")
    forward=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="forward")
    edits=0
    for node in ast.walk(forward):
        if isinstance(node,ast.Subscript) and isinstance(node.slice,ast.Tuple):
            last=node.slice.elts[-1]
            if isinstance(last,ast.List) and len(last.elts)==1 and isinstance(last.elts[0],ast.Constant) and last.elts[0].value==0:
                node.slice.elts[-1]=ast.Slice(lower=ast.Constant(0),upper=ast.Constant(1));edits+=1
        if isinstance(node,ast.Attribute) and node.attr=="__normalize_spec":
            node.attr="_DreaMS__normalize_spec"
    assert edits==2
    tree=ast.fix_missing_locations(ast.Module(body=[forward],type_ignores=[]))
    scope=dict(vars(importlib.import_module("dreams.models.dreams.dreams")))
    exec(compile(tree,"device_neutral_forward","exec"),scope)
    model.forward=MethodType(scope["forward"],model)
    with torch.inference_mode():adapted=model(gx).cpu()
    torch.testing.assert_close(adapted,reference,rtol=0,atol=0)
    with torch.inference_mode():
        traced=model.to_torchscript(method="trace",example_inputs=gx,check_inputs=[(gx[:1],),(gx[:2],)])
        output=traced(gx).cpu()
    torch.testing.assert_close(output,reference,rtol=1e-4,atol=1e-5)
    path=OUT / "ssl_encoder_torchscript.pt";torch.jit.save(traced,str(path))
    np.save(OUT / "public_inputs.npy",x.numpy());np.save(OUT / "public_reference_tokens.npy",reference.numpy())
    probe='''import json,sys,torch,numpy as np
from pathlib import Path
torch.set_num_threads(4)
p=Path(sys.argv[1]);x=torch.tensor(np.load(p/'public_inputs.npy'));ref=np.load(p/'public_reference_tokens.npy')
report={}
for device in ['cpu','cuda:0']:
 m=torch.jit.load(str(p/'ssl_encoder_torchscript.pt'),map_location=device).eval()
 errors=[]
 for count in [1,2,5]:
  with torch.inference_mode():y=m(x[:count].to(device)).cpu().numpy()
  np.testing.assert_allclose(y,ref[:count],rtol=1e-4,atol=1e-5);errors.append(float(abs(y-ref[:count]).max()))
 report[device]=errors
assert not any(n=='dreams' or n.startswith('dreams.') or n=='msml' or n.startswith('msml.') or n=='pytorch_lightning' or n.startswith('pytorch_lightning.') for n in sys.modules)
(p/'standalone_probe.json').write_text(json.dumps(dict(passed=True,errors=report,torch=torch.__version__,source_imports=False),indent=2))
print('STANDALONE TORCH CPU/GPU PARITY PASSED',report)
'''
    env=dict(os.environ,PYTHONPATH="",MPLCONFIGDIR="/tmp/casmi-mpl")
    with (OUT / "standalone_probe.log").open("w") as f:
        subprocess.run([str(ROOT / ".venv-gpu/bin/python"),"-c",probe,str(OUT)],
                       env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    save("export_parity.json",dict(passed=True,artifact=path.name,sha256=sha(path),bytes=path.stat().st_size,
         normalization_buffer_max_abs=float((adapted-reference).abs().max()),
         export_adaptations=["normalization constant registered as movable buffer","remove unused duplicate Fourier parameter alias; retain b","replace equivalent [...,[0]] with [...,0:1] to avoid fixed-device indices"],
         trace_max_abs=float((output-reference).abs().max()),
         standalone=json.loads((OUT / "standalone_probe.json").read_text()),
         input_contract="float32 batch x101x2; top100 peaks, precursor token; output batch x101x1024, use[:,0,:]",
         note="No DreaMS/Lightning/legacy imports at inference. Local Torch2.6 CPU/GPU only; Kaggle Python3.13/Torch/T4 still untested."))
    print("PORTABLE EXPORT PASSED",path.stat().st_size,"bytes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["audit","prepare","population","public","smoke","export"]);a=p.parse_args()
    globals()[a.stage]()
