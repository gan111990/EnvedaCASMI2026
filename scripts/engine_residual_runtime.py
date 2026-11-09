"""Portable fixed192-tree correction within Engine1's existing top25 slots.

Only NumPy/RDKit/LightGBM at inference. Shadow mode exports proposals while
returning the incumbent byte-for-byte. No fitting, network, query encoder,
candidate additions, or changes to slots26+.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np


def supported_query(frame) -> bool:
    for r in frame.itertuples(index=False):
        if r.adduct!='[M+H]+' or r.ionization_mode!='positive':continue
        if not np.isfinite(r.precursor_mz) or not 0<r.precursor_mz<=1000:continue
        mz=np.asarray(r.ms2_mzs,float);it=np.asarray(r.ms2_normalized_intensities,float)
        if mz.shape!=it.shape:continue
        ok=np.isfinite(mz)&np.isfinite(it)&(mz>0)&(mz<=1000)&(it>0)
        if ok.sum()>=3:return True
    return False


class EngineResidual:
    def __init__(self, folder, engine_names, pool_log_sid, pool_log_pmid, active=False, evidence_dir=None):
        import lightgbm as lgb
        folder=Path(folder)
        self.model=lgb.Booster(model_file=str(folder/'control192.txt'))
        self.prior=np.load(folder/'prior.npy').clip(1e-6,1-1e-6)
        self.schema=json.loads((folder/'schema.json').read_text())
        self.active=bool(active);self.folder=folder
        self.pool=np.log1p(np.column_stack([pool_log_sid,pool_log_pmid]).astype(float))
        # These inputs deliberately retain the model's TRAINED transform.
        # The production BASE popularity ordering itself remains single-log.
        assert list(engine_names)==self.schema[:94]
        assert self.model.feature_name()==self.schema and self.model.num_trees()==192
        self.report=dict(active=self.active,model_sha256=hashlib.sha256((folder/'control192.txt').read_bytes()).hexdigest(),
            queries=0,eligible=0,proposals=0,applied=0,head_proposals=0,failures=[],elapsed_s=0.,
            query_encoder=False,full_candidate_membership_preserved=True,tail26_preserved=True)
        self.out=Path(evidence_dir or '/kaggle/working/engine_residual_evidence');self.out.mkdir(parents=True,exist_ok=True)

    def order_for(self, matrix, positions, count):
        select=np.asarray(positions,int);order=list(range(count));residual=np.zeros(len(select))
        if len(select)>=2:
            residual=self.model.predict(matrix,num_threads=4)
            local=np.argsort(-(-np.log1p(select)+residual),kind='stable')
            for slot,j in zip(select,local):order[slot]=int(select[j])
        return order,residual

    def correct(self, mid, sub, C, X, raw_score, baseline):
        import rdkit
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator,rdMolDescriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize
        start=time.perf_counter();self.report['queries']+=1
        original=[list(v) if isinstance(v,list) else v for v in baseline]
        smis,keys,lib_max,scores,forms=original
        output=original;reason=None;positions=[];matrix=np.zeros((0,104),np.float32);residual=np.zeros(0)
        count=min(25,len(keys));proposed=list(range(len(keys)))
        try:
            assert rdkit.__version__=='2026.03.3'
            if count>=2 and supported_query(sub):
                self.report['eligible']+=1
                bykey={str(C.key[j]):int(j) for j in np.argsort(np.asarray(raw_score),kind='stable')}
                assert all(str(k) in bykey for k in keys[:count]),'missing frozen candidate features'
                ix=np.array([bykey[str(k)] for k in keys[:count]],int)
                enum=rdMolStandardize.TautomerEnumerator();gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
                bits=[];formula=[]
                for s,k in zip(smis[:count],keys[:count]):
                    mol=Chem.MolFromSmiles(s);assert mol is not None
                    formula.append(rdMolDescriptors.CalcMolFormula(mol))
                    mol=enum.Canonicalize(mol)
                    assert Chem.MolToInchiKey(mol)[:14]==str(k),'metric identity mismatch'
                    bits.append(gen.GetFingerprintAsNumPy(mol))
                bits=np.stack(bits).astype(np.float32)
                slots=np.arange(count);isp=np.asarray(C.pid)[ix]>=0;pop=np.zeros((count,2))
                pop[isp]=self.pool[np.asarray(C.pid)[ix][isp]]
                sc=np.asarray(raw_score,float);z=(sc-sc.mean())/(sc.std()+1e-9)
                inter=bits@self.prior
                tani=inter/(bits.sum(1)+self.prior.sum()-inter+1e-9)
                ll=(bits@np.log(self.prior)+(1-bits)@np.log1p(-self.prior))/2048
                full=np.column_stack([X[ix],slots,np.full(count,count),-np.log1p(slots),z[ix],pop,isp.astype(float),bits.sum(1),tani,ll]).astype(np.float32)
                assert full.shape==(count,104) and not np.isinf(full).any()
                positions=[i for i,f in enumerate(formula) if f==formula[0]]
                select=np.array(positions,int);matrix=full[select]
                proposed,residual=self.order_for(matrix,select,len(keys))
                assert sorted(proposed)==list(range(len(keys))) and proposed[25:]==list(range(25,len(keys)))
                if proposed!=list(range(len(keys))):self.report['proposals']+=1
                if proposed and proposed[0]!=0:self.report['head_proposals']+=1
                if self.active:
                    new_scores=list(scores)
                    if proposed!=list(range(len(keys))):
                        # Transfer predicted ordering onto the original score
                        # grid. Later z-score simulator fusion would otherwise
                        # discard the new order and recover old identity scores.
                        grid=sorted([scores[j] for j in select],reverse=True)
                        for slot,value in zip(select,grid):new_scores[slot]=value
                        assert sorted(new_scores)==sorted(scores)
                    output=([smis[j] for j in proposed],[keys[j] for j in proposed],lib_max,
                            new_scores,[forms[j] for j in proposed])
                    self.report['applied']+=int(proposed!=list(range(len(keys))))
        except (ValueError,AssertionError,RuntimeError,IndexError,KeyError) as exc:
            reason=str(exc);self.report['failures'].append(dict(mid=str(mid),error=reason));output=original
        # Export compact real runtime input for independent local/T4 parity.
        record=dict(mid=str(mid),active=self.active,baseline_keys=list(map(str,keys)),baseline_smiles=list(smis),
            output_keys=list(map(str,output[1])),positions=positions,proposed_order=proposed,reason=reason,
            baseline_scores=list(map(float,scores)),output_scores=list(map(float,output[3])),score_grid_preserved=True)
        tag=hashlib.sha256(str(mid).encode()).hexdigest()[:20]
        np.savez_compressed(self.out/(tag+'.npz'),x=matrix,residual=residual)
        (self.out/(tag+'.json')).write_text(json.dumps(record))
        if not self.active:assert output==original,'shadow changed incumbent'
        assert sorted(map(str,output[1]))==sorted(map(str,keys))
        assert list(output[0][25:])==list(smis[25:])
        self.report['elapsed_s']+=time.perf_counter()-start
        (self.out/'report.json').write_text(json.dumps(self.report,indent=2))
        return tuple(output)
