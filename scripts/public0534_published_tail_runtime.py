"""Fixed published 12-model tail with first prediction protected."""
from pathlib import Path
import json,os,signal,subprocess,sys,time,traceback,hashlib,importlib.util
import numpy as np
import pandas as pd
OLD=['_v10_out','_v9_out','_cp_out','_v11_out']
PACKAGE_PINS={'specconv_fp_v1.pt': '3b34de5925fa126c8e0d1c2514c41b4aa56018ff2ddf2eba8c2d88cc1a86f969', 'em_fpformer_v1.pt': '45cf7364f12cf33b0586852e76bfe9b5c2d7ab8226682ef49ac3c454390b6934', 'cross_attn_v3.pt': '7b190ca153ec72e95b3c6871430cb6ffedd0071bf8e375fe4575735669c6d3fb', 'isoset_crossattn_v2.pt': 'ac389eddc462ce4fc4c9d6abcdf44a2c671ffb3ae62eb2d1b8a97d79f7f6957b', 'atompeak_bridge_v1.pt': '58ad01a1cb493a814eaaed0f2f09ab4c8bd1452ed882dff7573845823131ac5a', 'molgraph_2d_v2.pt': 'c4609a5462208b7e126640c1beb862b9101554fbf149d02d07486b2c88bae67f', 'fragdiff_v2.pt': '63f21731abffc0777feabbccc78ac6c007f22786c0716fd1f37d65e5005a7a0b', 'fragdiff_bridge_v1.pt': '5c59bce77ccaa45fa4cb9be6bf08e45c578a12865f0b64e1277aa25dce4faf29', 'neon_5neural_fusion.py': 'fde22eff4a45b84a657f0148b767c1d76b39ad5b4d34ebb33feebf2b98f0cf1f', 'neon5_molgraph_fusion.py': 'bd2067b94df863d485d97770762af5311df507a9d5df1f9621ad2dcc13e6db54', 'neon17_e160_12arch_fdb_fusion.py': '7053a276bd17d6d177e526fb43a08290a81bd228156fd2e4dc6ec55973701a7f', 'neon6_fragdiff_fusion.py': '6d43c0c1778c40e89bd36ca8dcf96769113fc48e846f7b620f8de265210284ab', 'neon4_isoset_fusion.py': '8793372cde496166fd534af81431a709547570c895f6077c88be8f07c262bb1a'}
EXPORT_INSERT='\n    assert len(model_scores)==8 and audit["all_eight_self_ok"], "All8 expert scores required"\n    assert audit["graph_fail"]==0 and audit["fp_stats"].get("rdkit_fail",0)==0\n    exported={}\n    for _name,_maps in model_scores.items():\n        assert set(_maps)==set(active_mids)\n        exported[_name]={}\n        for _mid,_values in _maps.items():\n            _a=np.asarray(_values,dtype=np.float64)\n            assert _a.shape==(len(all_cands_by_mid[_mid][:25]),) and np.isfinite(_a).all()\n            exported[_name][_mid]=_a.tolist()\n    (work_dir/"expert_scores.json").write_text(json.dumps(exported,allow_nan=False))\n    (work_dir/"expert_candidates.json").write_text(json.dumps({m:all_cands_by_mid[m][:25] for m in active_mids}))\n    audit.update(status="SCORES_EXPORTED_NO_FUSION",no_submission_write=True)\n    (work_dir/"expert_scoring_audit.json").write_text(json.dumps(audit,indent=2))\n    return audit\n'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
 p=Path(p);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');os.replace(temp,p)
from typing import Optional,List
from types import SimpleNamespace
import re,math
def _zscore(v: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v) if valid is None else (np.isfinite(v) & np.asarray(valid, dtype=bool))
    if ok.sum() < 2:
        return np.zeros(len(v), dtype=np.float64)
    sd = float(v[ok].std())
    if sd < 1e-8:
        return np.zeros(len(v), dtype=np.float64)
    out = np.zeros(len(v), dtype=np.float64)
    out[ok] = (v[ok] - float(v[ok].mean())) / sd
    return out
def _rrf_of_cols(mat: np.ndarray, valid: np.ndarray, k_rrf: float = 4.0) -> np.ndarray:
    """Reciprocal-rank fusion across M model columns, z-scored over valid candidates."""
    K, M = mat.shape
    out = np.zeros(K, dtype=np.float64)
    for j in range(M):
        o = np.argsort(-mat[:, j], kind="stable")
        rk = np.empty(K, dtype=np.float64)
        rk[o] = np.arange(K, dtype=np.float64)
        out += 1.0 / (k_rrf + rk)
    ok = np.asarray(valid, dtype=bool) & np.isfinite(out)
    if ok.sum() < 2:
        return np.zeros(K, dtype=np.float64)
    sd = float(out[ok].std())
    if sd < 1e-8:
        return np.zeros(K, dtype=np.float64)
    res = np.zeros(K, dtype=np.float64)
    res[ok] = (out[ok] - float(out[ok].mean())) / sd
    return res
def _zscore_dict_for_cands(cands: List[str], score_dict: Optional[dict]) -> Optional[np.ndarray]:
    if not score_dict:
        return None
    vals = np.full(len(cands), np.nan, dtype=np.float64)
    for i, s in enumerate(cands):
        v = score_dict.get(s)
        if v is not None:
            try:
                fv = float(v)
                if math.isfinite(fv):
                    vals[i] = fv
            except (TypeError, ValueError):
                pass
    ok = np.isfinite(vals)
    if int(ok.sum()) < 2:
        return None
    sd = float(np.std(vals[ok]))
    if sd < 1e-9:
        return None
    return np.where(ok, (vals - float(np.mean(vals[ok]))) / sd, 0.0)

def decide(base,scores,slates,existing,lib):
    used_weights=dict(em_fpformer=.19,specconv=.15,cross_attn=.10,isoset_crossattn=.07,molgraph_2d=.07,atompeak_bridge=.11,fragdiff_emformer=.21,fragdiff_bridge=.10)
    assert set(scores)==set(used_weights)
    model_scores={n:{mid:np.asarray(v,dtype=np.float64) for mid,v in maps.items()} for n,maps in scores.items()}
    all_cands_by_mid={r.molecule_id:r.smiles.split(';') for r in base.itertuples(index=False)}
    active_mids=[m for m in all_cands_by_mid if m in slates and lib.get(m,0)<.80]
    for m in active_mids:
        assert all_cands_by_mid[m]==slates[m]
        assert all(x[m].shape==(len(slates[m]),) and np.isfinite(x[m]).all() for x in model_scores.values())
    jn4_cache={n:existing[k] for n,k in zip(['v10','v9','cp','v11'],OLD)}
    audit={}; sub_df=sub_orig=base; col='smiles'
    seps_by_mid={m:';' for m in all_cands_by_mid}
    fp_by_mol={m:(None,np.ones(len(cs),dtype=bool)) for m,cs in all_cands_by_mid.items()}
    n5=SimpleNamespace(_zscore=_zscore); n7=SimpleNamespace(_rrf_of_cols=_rrf_of_cols)
    alpha_jn=.45; w_log=.31; rrf_alpha=.25
    w_sum = sum(used_weights.values())
    norm_w = {k: v / w_sum for k, v in used_weights.items()}
    model_names = list(norm_w.keys())
    active_set = set(active_mids)

    jn4_weights = [("v10", 0.48), ("v9", 0.22), ("cp", 0.16), ("v11", 0.14)]
    jn4_src = jn4_cache if isinstance(jn4_cache, dict) else {}
    audit["jn4_cache_keys"] = {k: len(jn4_src.get(k) or {}) for k, _ in jn4_weights}

    new_preds: List[str] = []
    n_reranked = 0
    n_r1_moved = 0
    n_top5_changed = 0
    n_jn4_used = 0
    n_jn4_full4 = 0

    for row in sub_df.itertuples(index=False):
        mid = str(row.molecule_id)
        cands = all_cands_by_mid[mid]
        sep = seps_by_mid[mid]
        if mid not in active_set:
            new_preds.append(sep.join(cands))
            continue
        top25 = cands[:25]
        K = len(top25)
        _, valid = fp_by_mol[mid]
        cols_self = [model_scores[nm][mid] for nm in model_names]
        comb_self = np.zeros(K, dtype=np.float64)
        for j_m, nm in enumerate(model_names):
            comb_self += norm_w[nm] * cols_self[j_m]
        sig_self = n5._zscore(comb_self, valid)

        jn_cols = []
        jn_lin = np.zeros(K, dtype=np.float64)
        jn_wsum = 0.0
        for jn_k, jn_w in jn4_weights:
            mdict = (jn4_src.get(jn_k) or {}).get(mid)
            z_j = _zscore_dict_for_cands(top25, mdict)
            if z_j is not None:
                jn_cols.append(z_j)
                jn_lin += jn_w * z_j
                jn_wsum += jn_w

        if jn_wsum > 0.0 and alpha_jn > 0.0:
            n_jn4_used += 1
            if len(jn_cols) == 4:
                n_jn4_full4 += 1
            jn4_z = n5._zscore(jn_lin / jn_wsum, valid)
            lin = (1.0 - alpha_jn) * sig_self + alpha_jn * jn4_z
            mat = np.stack(cols_self + jn_cols, axis=1)
        else:
            lin = sig_self
            mat = np.stack(cols_self, axis=1)

        z_lin = n5._zscore(lin, valid)
        if rrf_alpha > 0.0:
            z_rrf = n7._rrf_of_cols(mat, valid, k_rrf=4.0)
            sig = n5._zscore((1.0 - rrf_alpha) * z_lin + rrf_alpha * z_rrf, valid)
        else:
            sig = z_lin

        ix = np.arange(K, dtype=np.float64)
        sc = -np.log1p(ix) + w_log * sig
        # STRICT KEEP1 = True (NEVER moves Rank 1!)
        order = np.concatenate([[0], 1 + np.argsort(-sc[1:], kind="stable")])
        assert int(order[0]) == 0, "KEEP1 violation!"

        reordered = [top25[i] for i in order]
        assert reordered[0] == top25[0], "KEEP1 SMILES violation!"
        if reordered != top25:
            n_reranked += 1
            if reordered[0] != top25[0]:
                n_r1_moved += 1
            if reordered[:5] != top25[:5]:
                n_top5_changed += 1
        new_preds.append(sep.join(reordered + cands[25:]))

    new_df = sub_orig.copy()
    new_df[col] = new_preds

    assert new_df["molecule_id"].tolist() == sub_orig["molecule_id"].tolist(), "molecule order changed"
    for a, b in zip(sub_orig[col], new_df[col]):
        sa = sorted(s for s in re.split(r"[; ]", a) if s)
        sb = sorted(s for s in re.split(r"[; ]", b) if s)
        assert sa == sb, "candidate set changed"
        assert a.split(";")[0] == b.split(";")[0], "Rank-1 changed under KEEP1!"


    decisions=[]
    for a,b in zip(base.itertuples(index=False),new_df.itertuples(index=False)):
        cs=a.smiles.split(';')
        indices=[cs.index(v) for v in b.smiles.split(';')]
        assert sorted(indices)==list(range(len(cs))) and indices[0]==0
        decisions.append(dict(molecule_id=a.molecule_id,permutation=indices))
    return new_df,decisions
def run(work,comp,nb_t0=None,strict=False):
 root=Path(work);before=(root/'submission.csv').read_bytes();sub=pd.read_csv(root/'submission.csv',dtype=str,keep_default_na=False)
 lib=pd.read_parquet(root/'frozen_candidate_evidence.parquet',columns=['molecule_id','library_max']).groupby('molecule_id').library_max.max().to_dict()
 eligible=[r.molecule_id for r in sub.itertuples(index=False) if len(r.smiles.split(';'))>=3 and lib.get(r.molecule_id,0)<.80]
 audit=dict(status='starting',rows=len(sub),eligible=len(eligible),changed=0,membership_preserved=True,library_protected=True)
 if not eligible:audit['status']='noop_all_protected_or_short';save(root/'published_tail_audit.json',audit);return audit
 original=root/'catalogue_rescue_stage';scorefile=original/'candidate_scores.json'
 if not scorefile.exists():audit['status']='noop_existing_scores_unavailable';save(root/'published_tail_audit.json',audit);return audit
 remaining=(8.75*3600-(time.time()-nb_t0)-180) if nb_t0 is not None else 1800
 if remaining<240:audit['status']='skipped_session_guard';save(root/'published_tail_audit.json',audit);return audit
 stage=root/'published_tail_stage';stage.mkdir();started=time.monotonic()
 try:
  (stage/'submission.csv').write_bytes(before);save(stage/'library.json',lib)
  cfg=dict(stage=str(stage),comp=str(comp),existing=str(scorefile),assets='/kaggle/input');save(stage/'config.json',cfg)
  with (stage/'worker.log').open('w') as f:
   p=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'worker',str(stage/'config.json')],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   try:rc=p.wait(timeout=min(1800,remaining))
   except subprocess.TimeoutExpired:
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
    raise RuntimeError('Expert scoring runtime guard')
  assert rc==0,'Expert worker failed'
  result=pd.read_csv(stage/'candidate.csv',dtype=str,keep_default_na=False);decisions=json.loads((stage/'decisions.json').read_text());assert result.molecule_id.tolist()==sub.molecule_id.tolist()==[x['molecule_id'] for x in decisions]
  for a,b,d in zip(sub.itertuples(index=False),result.itertuples(index=False),decisions):
   cs=a.smiles.split(';');order=d['permutation'];assert sorted(order)==list(range(len(cs))) and order[0]==0
   assert b.smiles==';'.join(cs[j] for j in order)
   if lib.get(a.molecule_id,0)>=.80:assert a.smiles==b.smiles
  audit.update(status='applied',changed=int((sub.smiles!=result.smiles).sum()),worker=json.loads((stage/'worker_audit.json').read_text()),seconds=time.monotonic()-started)
  if audit['changed']:
   (root/'submission_pre_published_tail.csv').write_bytes(before);(root/'submission.expert.tmp').write_bytes((stage/'candidate.csv').read_bytes());save(root/'published_tail_audit.json',audit);os.replace(root/'submission.expert.tmp',root/'submission.csv');return audit
 except Exception as e:
  assert (root/'submission.csv').read_bytes()==before
  audit.update(status='failed_closed',error_type=type(e).__name__,traceback=traceback.format_exc())
  if strict:audit['seconds']=time.monotonic()-started;save(root/'published_tail_audit.json',audit);raise
 assert (root/'submission.csv').read_bytes()==before;audit['seconds']=time.monotonic()-started;save(root/'published_tail_audit.json',audit);return audit
def worker(cfg):
 import torch
 assert torch.cuda.is_available();torch.set_num_threads(4)
 stage=Path(cfg['stage']);os.chdir(stage);assets=Path(cfg['assets']);lib=json.loads((stage/'library.json').read_text());base=pd.read_csv(stage/'submission.csv',dtype=str,keep_default_na=False)
 models=next(assets.rglob('em_fpformer_v1.pt')).parent
 for name,h in PACKAGE_PINS.items():assert sha(models/name)==h,(name,'Package pin mismatch')
 code=next(assets.rglob('casmi26-v4b-models/code/casmi/fpnet6.py')).parent.parent
 poolfile=next(assets.rglob('casmi26-v2-pool/pool_meta.parquet'));pool=poolfile.parent
 source=(models/'neon17_e160_12arch_fdb_fusion.py').read_text();token='    audit["all_eight_self_ok"] = (len(used_weights) == 8)';assert source.count(token)==1;source=source.replace(token,token+EXPORT_INSERT)
 module=stage/'expert_export.py';module.write_text(source);spec=importlib.util.spec_from_file_location('portable_expert_export',module);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
 m.run_neon17_e160_12arch_fdb_fusion(work_dir=stage,sub_path=stage/'submission.csv',test_parquet=Path(cfg['comp'])/'test.parquet',assets_root=assets,device='cuda',lib_shield_tau=.80,lib_shield_override=lib,models_dir_override=models,fp_bits_override=pool/'fp_bits.npy',v2_pool_override=pool,casmi_code_override=code)
 scores=json.loads((stage/'expert_scores.json').read_text());slates=json.loads((stage/'expert_candidates.json').read_text());existing=json.loads(Path(cfg['existing']).read_text())
 result,decisions=decide(base,scores,slates,existing,lib);result.to_csv(stage/'candidate.csv',index=False);save(stage/'decisions.json',decisions);save(stage/'worker_audit.json',dict(status='PASS',models=8,old_maps=4,scored_queries=len(slates),changed=int((base.smiles!=result.smiles).sum()),membership_preserved=True,library_protected=True))
if __name__=='__main__':worker(json.loads(Path(sys.argv[2]).read_text()))
