#!/usr/bin/env python
"""Build the B2 training kernel: timsTOF fine-tune of the public fold-safe FPNet.

Mounts (all public): foldsafe spec-cache kit, v3-models casmi code, v2-pool,
ckpts-1029 (warm start + ready split.parquet), competition train.parquet (timsTOF
mask only). Writes notebooks/kaggle_kernel_train/kaggle-b2-timstof-finetune.ipynb.
"""
import json
from pathlib import Path

OUT = Path("notebooks/kaggle_kernel_train")
OUT.mkdir(parents=True, exist_ok=True)

MD = """# CASMI26 B2 - timsTOF fine-tune of the public fold-safe FPNet

**Thesis (B2 of docs/STRATEGY.md S5):** every public FPNet was trained on the mixed
instrument library; fine-tuning the same architecture on ONLY the timsTOF slice
(enveda-180, ~1.15M spectra - the test instrument) should improve NP identification
(eval fold 'np') without new data - the RSNA "iterate the labels/domain" lesson.

**Method:** warm-start from `vedrinjeliazkov/casmi26-fpnet-ckpts-1029` fpnet_fold0_last
(from-scratch T4 run: hold MRR@25 0.7885, np MRR peak 0.5331@20k), then continue
training with the trainer of `vedrinjeliazkov/casmi26-fpnet-foldsafe-1029`
(train_fpnet.py, Apache-2.0 lineage by dmitriigluzdov/ahmedberatozer - credits in
REPRODUCE.md) with two changes: (1) training spectra restricted to timsTOF rows of
train.parquet (row-aligned to the spec cache, sha256 9423f90ec08b); (2) step-0 eval
of the warm model on the same fold-safe eval sets, so the before/after delta is the
B2 measurement. Fold safety is preserved end-to-end (split.parquet from the ckpts
dataset: identity fold 0 = 'hold', np-example structures = 'np').

Outputs: b2_timstof_last.pt, b2_timstof_history.json, run log. No submission file;
this kernel is never submitted."""

SETUP = """import os, sys, time, shutil
from pathlib import Path

ROOT = Path('/kaggle/input/datasets')
def mount(owner, slug):
    for cand in (ROOT / owner / slug, Path('/kaggle/input') / slug):
        if cand.is_dir():
            return cand
    raise SystemExit(f'mount not found: {owner}/{slug}; have {os.listdir("/kaggle/input")}')

KIT    = mount('vedrinjeliazkov', 'casmi26-fpnet-foldsafe-1029')
CODE   = mount('ahmedberatozer', 'casmi26-v3-models')
POOL   = mount('ahmedberatozer', 'casmi26-v2-pool')
CKPTS  = mount('vedrinjeliazkov', 'casmi26-fpnet-ckpts-1029')
COMP   = next(p for p in (Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra'),
                          Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra')) if p.is_dir())
print('mounts:', KIT.name, CODE.name, POOL.name, CKPTS.name, COMP.name)

RUN = Path('/kaggle/working/run'); WORK = RUN / 'work'; WORK.mkdir(parents=True, exist_ok=True)
def link(src, name=None):
    dst = WORK / (name or Path(src).name)
    if not dst.exists():
        os.symlink(Path(src).resolve(), dst)

for f in ('spec_off.npy', 'spec_mz.npy', 'spec_it.npy', 'spec_meta.parquet'):
    link(KIT / f)
for f in ('pool_fp.npy', 'pool_meta.parquet', 'fp_bits.npy', 'train_structs.parquet'):
    link(POOL / f)
link(CKPTS / 'split.parquet')
CKPT = CKPTS / 'fpnet_fold0_last.pt'
assert CKPT.exists() and (WORK / 'split.parquet').exists()

import pandas as pd, numpy as np
tims = pd.read_parquet(COMP / 'train.parquet', columns=['instrument_type'])['instrument_type'].eq('timsTOF').values
n_rows = len(pd.read_parquet(KIT / 'spec_meta.parquet', columns=['sid']))
assert len(tims) == n_rows == 2539608, (len(tims), n_rows)
print(f'timsTOF rows: {tims.sum():,} / {len(tims):,} (train-row-aligned spec cache verified)')"""

TRAINER = r'''TRAINER = r"""
import argparse, json, math, os, sys, time
import multiprocessing as mp
import numpy as np
import pandas as pd

sys.path.insert(0, CODE_IFS)
os.chdir(RUN_IFS)
import torch
import torch.nn.functional as F
from casmi import fpnet, traindata

HOURS = 6.0; BS = 256; LR = 1e-4; WARMUP = 500; WORKERS = 12
MERGE_P = 0.3; W_BCE = 1.0; W_EL = 0.1; EVAL_EVERY = 2500; EVAL_GROUPS = 3000
TIMS = np.load('work/tims_mask.npy')  # row-aligned timsTOF mask, written by the caller

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

D = traindata.Data('cpu', seed=0, holdout_folds=('hold', 'np'))

# --- B2 patch: restrict TRAINING spectra to timsTOF (eval sets unchanged) ---
before = len(D.tr)
D.tr = D.tr[TIMS[D.tr]]
key = D.sid * 2 + (D.mode > 0)
tr_groups = np.unique(key[D.tr])
D.tr_groups = np.array([D.key2g[int(k)] for k in tr_groups])
log(f'timsTOF train spectra {len(D.tr):,} (of {before:,}); groups {len(D.tr_groups):,}')

rng = np.random.default_rng(12345)
def eval_groups(fold_names, n):
    ok = np.isin(D.fold[D.sid], fold_names) & (D.sid2pid[D.sid] >= 0)
    groups = {}
    for i in np.where(ok)[0]:
        groups.setdefault((int(D.sid[i]), int(D.mode[i])), []).append(int(i))
    keys = sorted(groups)
    if len(keys) > n:
        keys = [keys[i] for i in sorted(rng.choice(len(keys), n, replace=False))]
    return [groups[k][:8] for k in keys]

sets = {name: eval_groups(names, EVAL_GROUPS) for name, names in
        (('hold', ['hold']), ('np', ['np']), ('train', ['train']))}
log({k: len(v) for k, v in sets.items()})

G = {}
def worker(wid, q):
    torch.set_num_threads(1)
    Dloc = G['D']; Dloc.rng = np.random.default_rng(1000 + wid)
    while True:
        ids = Dloc.sample_ids(BS)
        items = [Dloc.item(int(i), MERGE_P, True) for i in ids]
        pos = Dloc.sid2pid[Dloc.sid[ids]]
        q.put((tuple(t.numpy() for t in fpnet.collate(items, 'cpu')), pos, Dloc.negatives(pos)))

@torch.no_grad()
def window_eval(model, entries, bs=128):
    model.eval(); ranks = []
    dev = 'cuda'; PFP = G['PFP']; dtype = fpnet.autocast_dtype(dev)
    for s in range(0, len(entries), bs):
        chunk = entries[s:s + bs]; items = []
        for idxs in chunk:
            i = idxs[0]
            from casmi.spectra import merge_spectra
            if len(idxs) == 1:
                mz = D.mz[D.off[i]:D.off[i+1]]; it = D.it[D.off[i]:D.off[i+1]]
                ce = D.ce[i]; nm = max(1, D.ce_n[i])
            else:
                mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j+1]], D.it[D.off[j]:D.off[j+1]]) for j in idxs])
                ces = D.ce[idxs]; ces = ces[~np.isnan(ces)]; ce = ces.mean() if len(ces) else np.nan
                nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
            pm, pi = fpnet.prep_peaks(mz, it, D.prec[i])
            items.append(dict(mz=pm, it=pi, prec=float(D.prec[i]), adduct_ix=int(D.adduct[i]),
                              ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                              n_merged=min(nm, 8), mode=float(D.mode[i])))
        inp = fpnet.collate(items, dev)
        with torch.autocast('cuda', dtype=dtype):
            z = model(*inp)[0].float()
        for r, idxs in enumerate(chunk):
            pid = D.sid2pid[D.sid[idxs[0]]]; m = D.pmass[pid]; tol = m * 10e-6
            lo = np.searchsorted(D.pmass, m - tol, 'left'); hi = np.searchsorted(D.pmass, m + tol, 'right')
            sc = fpnet.unpack_gpu(PFP[lo:hi], D.nbits) @ z[r]
            ranks.append(int((sc > sc[pid - lo]).sum().item()) + 1)
    model.train()
    ranks = np.array(ranks)
    return dict(n=len(ranks), mrr25=float(np.where(ranks <= 25, 1.0 / ranks, 0).mean()),
                top1=float((ranks == 1).mean()), top25=float((ranks <= 25).mean()))

G['D'] = D
q = mp.get_context('fork').Queue(maxsize=64)
procs = [mp.get_context('fork').Process(target=worker, args=(w, q), daemon=True) for w in range(WORKERS)]
for p in procs: p.start()
dev = 'cuda'
torch.manual_seed(0)
G['PFP'] = D.PFP.to(dev); ELEM = D.elem.to(dev)

model = fpnet.load_model(CKPT_IFS, dev); model.train()   # B2 warm start
log('warm-started from fpnet_fold0_last.pt; parameters', sum(p.numel() for p in model.parameters()))

hist = []
def run_eval(tag, step):
    ev = {name: window_eval(model, ent) for name, ent in sets.items()}
    rec = dict(tag=tag, step=step, hours=(time.time() - t_global) / 3600,
               **{f'{n}_{k}': v for n, e in ev.items() for k, v in e.items()})
    hist.append(rec); log('EVAL', json.dumps(rec))
    fpnet.save_ckpt('b2_timstof_last.pt', model, step, extra=dict(b2=dict(hours=HOURS, lr=LR, warm=CKPT_IFS)))
    json.dump(hist, open('b2_timstof_history.json', 'w'), indent=1)

t_global = time.time()
run_eval('warm-step0', 0)   # the B2 baseline: the pre-fine-tune model on the same eval sets

decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.01), dict(params=no_decay, weight_decay=0.0)],
                        lr=LR, betas=(0.9, 0.98))
dtype = fpnet.autocast_dtype(dev)
scaler = torch.amp.GradScaler('cuda', enabled=dtype == torch.float16)
budget = HOURS * 3600.0; step = 0; ema = {k: 0.0 for k in ('loss', 'rank', 'bce', 'el', 'acc', 'zstd')}
target = torch.zeros(BS, dtype=torch.long, device=dev)
while True:
    prog = (time.time() - t_global) / budget
    if prog >= 1.0: break
    lr = LR * min(1.0, (step + 1) / WARMUP) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))
    for g in opt.param_groups: g['lr'] = lr
    arrs, pos, negs = q.get()
    inp = tuple(torch.as_tensor(a, device=dev) for a in arrs)
    pos_t = torch.as_tensor(pos, device=dev)
    cand = torch.as_tensor(np.concatenate([pos[:, None], negs], 1), device=dev)
    with torch.autocast('cuda', dtype=dtype):
        z, el = model(*inp)
    z = z.float(); el = el.float()
    fp = fpnet.unpack_gpu(G['PFP'][cand], D.nbits)
    sc = torch.einsum('bkn,bn->bk', fp, z)
    l_rank = F.cross_entropy(sc, target)
    l_bce = F.binary_cross_entropy_with_logits(z, fp[:, 0])
    l_el = F.smooth_l1_loss(el, ELEM[pos_t])
    loss = l_rank + W_BCE * l_bce + W_EL * l_el
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    step += 1
    vals = dict(loss=loss.item(), rank=l_rank.item(), bce=l_bce.item(), el=l_el.item(),
                acc=(sc.argmax(1) == 0).float().mean().item(),
                zstd=float(z.std(0).mean().item()))   # collapse probe: healthy 1-3, dead <0.15
    for k, v in vals.items():
        ema[k] = v if step == 1 else 0.98 * ema[k] + 0.02 * v
    if not math.isfinite(vals['loss']):
        log('non-finite loss at step', step); break
    if step % 200 == 0:
        log(f"step {step} lr {lr:.2e} " + ' '.join(f'{k} {v:.4f}' for k, v in ema.items())
            + f" {step / (time.time() - t_global):.2f} it/s")
    if step % EVAL_EVERY == 0:
        run_eval('train', step)

run_eval('final', step)
log('ALL_DONE')
for p in procs: p.terminate()
"""

import numpy as np, pandas as pd
from pathlib import Path
WORK = Path('/kaggle/working/run/work')
np.save(WORK / 'tims_mask.npy', tims)
script = (TRAINER.replace('CODE_IFS', repr(str(CODE / 'code')))
                .replace('RUN_IFS', repr('/kaggle/working/run'))
                .replace('CKPT_IFS', repr(str(CKPT))))
Path('/kaggle/working/train_b2.py').write_text(script)
print('trainer written:', len(script), 'chars')'''

RUNCELL = """import subprocess, sys
p = subprocess.run([sys.executable, '-u', '/kaggle/working/train_b2.py'],
                   capture_output=False, timeout=60 * 60 * 9)
print('exit code:', p.returncode)
raise SystemExit(p.returncode)"""

SUMMARY = """import json
from pathlib import Path
h = json.load(open('/kaggle/working/run/b2_timstof_history.json'))
print('evals:', len(h))
for r in h:
    print(f"{r['tag']:>11} step {r['step']:>6} | hold mrr25 {r['hold_mrr25']:.4f} top1 {r['hold_top1']:.3f} | "
          f"np mrr25 {r['np_mrr25']:.4f} top1 {r['np_top1']:.3f} | train mrr25 {r['train_mrr25']:.4f}")
w = h[0]; best = max(h, key=lambda r: r['np_mrr25'])
print(f"B2 DELTA on np fold: warm {w['np_mrr25']:.4f} -> best {best['np_mrr25']:.4f} "
      f"({best['np_mrr25'] - w['np_mrr25']:+.4f} at step {best['step']})")"""

nb = {
 "cells": [
   {"cell_type": "markdown", "metadata": {}, "source": MD.splitlines(keepends=True)},
   {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": SETUP.splitlines(keepends=True)},
   {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": TRAINER.splitlines(keepends=True)},
   {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": RUNCELL.splitlines(keepends=True)},
   {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": SUMMARY.splitlines(keepends=True)},
 ],
 "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
              "language_info": {"name": "python", "version": "3.11"}},
 "nbformat": 4, "nbformat_minor": 4,
}
(OUT / "kaggle-b2-timstof-finetune.ipynb").write_text(json.dumps(nb, indent=1))

meta = {
  "id": "ravi11dec1990/casmi26-b2-fpnet-timstof",
  "title": "CASMI26 B2 Fpnet Timstof",
  "code_file": "kaggle-b2-timstof-finetune.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": True,
  "enable_gpu": True,
  "enable_internet": False,
  "dataset_sources": [
    "vedrinjeliazkov/casmi26-fpnet-foldsafe-1029",
    "ahmedberatozer/casmi26-v3-models",
    "ahmedberatozer/casmi26-v2-pool",
    "vedrinjeliazkov/casmi26-fpnet-ckpts-1029"
  ],
  "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"]
}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("B2 kernel written to", OUT)
