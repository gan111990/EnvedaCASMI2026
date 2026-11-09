#!/usr/bin/env python
"""B2 local trainer: timsTOF fine-tune of the public fold-safe FPNet.

Mirrors the Kaggle training kernel (notebooks/kaggle_kernel_train) with local
paths. Run with the GPU venv:  .venv-gpu/bin/python scripts/b2_train_local.py
Outputs land in assets/b2_run/ (checkpoints
b2_timstof_history.json).

Credits: trainer lineage vedrinjeliazkov/casmi26-fpnet-foldsafe-1029 (Apache-2.0
family, by dmitriigluzdov/ahmedberatozer); warm start from
vedrinjeliazkov/casmi26-fpnet-ckpts-1029 fpnet_fold0_last.pt.
"""

import __future__  # noqa: F401  (py3.12)

import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "assets" / "foldsafe_kit"
POOL = ROOT / "assets" / "pool_v1"
CKPTS = ROOT / "assets" / "ckpts"
CODE = ROOT / "assets" / "code_v3models" / "code"
RUN = ROOT / "assets" / "b2_run"
TRAIN_PARQUET = ROOT / "data" / "extracted" / "train.parquet"
CKPT = CKPTS / "fpnet_fold0_last.pt"

HOURS = float(os.environ.get("B2_HOURS", 3.0))
BS = 256
LR = float(os.environ.get("B2_LR", "1e-5"))
WARMUP = int(os.environ.get("B2_WARMUP", "200"))
WORKERS = 10
MERGE_P = 0.3
W_BCE = 1.0
W_EL = 0.1
EVAL_EVERY = int(os.environ.get("B2_EVAL_EVERY", "1000"))
EVAL_GROUPS = 3000
TAG = os.environ.get("B2_TAG", "b2v3")
# v3 mechanism: rehearsal mixing - fraction of each batch drawn from the timsTOF
# slice, the rest from the full fold-safe set (v1/v2 proved exclusive timsTOF
# erodes NP ranking at any LR; mixing pins the general distribution in place).
MIX_TIMS = float(os.environ.get("B2_MIX", "0.5"))
# RSNA-style early stop: patience in evals without np_tof gain (+1e-4); guardrail
# stops the run if a guard metric sags below its warm baseline by GUARD_DELTA.
PATIENCE = int(os.environ.get("B2_PATIENCE", "6"))
GUARD_DELTA = float(os.environ.get("B2_GUARD", "0.01"))
SELECT = "np_tof_mrr25"
GUARDS = ("hold_mrr25", "np_mrr25")


def assemble_work() -> None:
    work = RUN / "work"
    work.mkdir(parents=True, exist_ok=True)
    links = [
        (KIT / "spec_off.npy", "spec_off.npy"),
        (KIT / "spec_mz.npy", "spec_mz.npy"),
        (KIT / "spec_it.npy", "spec_it.npy"),
        (KIT / "spec_meta.parquet", "spec_meta.parquet"),
        (POOL / "pool_fp.npy", "pool_fp.npy"),
        (POOL / "pool_meta.parquet", "pool_meta.parquet"),
        (POOL / "fp_bits.npy", "fp_bits.npy"),
        (POOL / "train_structs.parquet", "train_structs.parquet"),
        (CKPTS / "split.parquet", "split.parquet"),
    ]
    for src, name in links:
        dst = work / name
        if not dst.exists():
            os.symlink(src.resolve(), dst)
    mask_path = work / "tims_mask.npy"
    if not mask_path.exists():
        tims = pd.read_parquet(TRAIN_PARQUET, columns=["instrument_type"])["instrument_type"].eq("timsTOF").to_numpy()
        assert len(tims) == len(pd.read_parquet(work / "spec_meta.parquet", columns=["sid"])) == 2539608
        np.save(mask_path, tims)
        print(f"timsTOF mask written: {tims.sum():,} rows", flush=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main() -> None:
    assemble_work()
    sys.path.insert(0, str(CODE))
    os.chdir(RUN)

    import torch
    import torch.nn.functional as F

    from casmi import fpnet, traindata

    TIMS = np.load("work/tims_mask.npy")
    D = traindata.Data("cpu", seed=0, holdout_folds=("hold", "np"))

    # v3: D.tr stays the FULL fold-safe training set; the timsTOF slice is a
    # sampling pool mixed into every batch (see worker).
    TIMS_TR = D.tr[TIMS[D.tr]]
    log(f"train spectra {len(D.tr):,} (timsTOF slice {len(TIMS_TR):,}); groups {len(D.tr_groups):,}")

    rng = np.random.default_rng(12345)

    def eval_groups(fold_names, n, tims_only=False):
        ok = np.isin(D.fold[D.sid], fold_names) & (D.sid2pid[D.sid] >= 0)
        if tims_only:
            ok = ok & TIMS
        groups = {}
        for i in np.where(ok)[0]:
            groups.setdefault((int(D.sid[i]), int(D.mode[i])), []).append(int(i))
        keys = sorted(groups)
        if len(keys) > n:
            keys = [keys[i] for i in sorted(rng.choice(len(keys), n, replace=False))]
        return [groups[k][:8] for k in keys]

    sets = {name: eval_groups(names, EVAL_GROUPS) for name, names in
            (("hold", ["hold"]), ("np", ["np"]), ("train", ["train"]))}
    # timsTOF-restricted evals: the metrics the B2 thesis actually targets.
    # np_tof = the 250 np-example structures scored from THEIR timsTOF spectra
    # (the closest local proxy for the hidden test task); hold_tof = hold-fold
    # enveda-180 structures from their timsTOF spectra.
    sets["hold_tof"] = eval_groups(["hold"], EVAL_GROUPS, tims_only=True)
    sets["np_tof"] = eval_groups(["np"], 10 ** 9, tims_only=True)
    log({k: len(v) for k, v in sets.items()})

    G = {}

    def worker(wid, q):
        torch.set_num_threads(1)
        Dloc = G["D"]
        Dloc.rng = np.random.default_rng(1000 + wid)
        n_tims = int(MIX_TIMS * BS)
        while True:
            ids = np.concatenate([
                Dloc.rng.choice(G["TIMS_TR"], size=n_tims, replace=False),
                Dloc.rng.choice(Dloc.tr, size=BS - n_tims, replace=False),
            ])
            items = [Dloc.item(int(i), MERGE_P, True) for i in ids]
            pos = Dloc.sid2pid[Dloc.sid[ids]]
            q.put((tuple(t.numpy() for t in fpnet.collate(items, "cpu")), pos, Dloc.negatives(pos)))

    @torch.no_grad()
    def window_eval(model, entries, bs=128):
        model.eval()
        ranks = []
        dev = "cuda"
        PFP = G["PFP"]
        dtype = fpnet.autocast_dtype(dev)
        from casmi.spectra import merge_spectra
        for s in range(0, len(entries), bs):
            chunk = entries[s:s + bs]
            items = []
            for idxs in chunk:
                i = idxs[0]
                if len(idxs) == 1:
                    mz = D.mz[D.off[i]:D.off[i + 1]]
                    it = D.it[D.off[i]:D.off[i + 1]]
                    ce = D.ce[i]
                    nm = max(1, D.ce_n[i])
                else:
                    mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j + 1]], D.it[D.off[j]:D.off[j + 1]]) for j in idxs])
                    ces = D.ce[idxs]
                    ces = ces[~np.isnan(ces)]
                    ce = ces.mean() if len(ces) else np.nan
                    nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
                pm, pi = fpnet.prep_peaks(mz, it, D.prec[i])
                items.append(dict(mz=pm, it=pi, prec=float(D.prec[i]), adduct_ix=int(D.adduct[i]),
                                  ce=0.0 if np.isnan(ce) else float(ce),
                                  ce_known=0.0 if np.isnan(ce) else 1.0,
                                  n_merged=min(nm, 8), mode=float(D.mode[i])))
            inp = fpnet.collate(items, dev)
            with torch.autocast("cuda", dtype=dtype):
                z = model(*inp)[0].float()
            for r, idxs in enumerate(chunk):
                pid = D.sid2pid[D.sid[idxs[0]]]
                m = D.pmass[pid]
                tol = m * 10e-6
                lo = np.searchsorted(D.pmass, m - tol, "left")
                hi = np.searchsorted(D.pmass, m + tol, "right")
                sc = fpnet.unpack_gpu(PFP[lo:hi], D.nbits) @ z[r]
                ranks.append(int((sc > sc[pid - lo]).sum().item()) + 1)
        model.train()
        ranks = np.array(ranks)
        return dict(n=len(ranks), mrr25=float(np.where(ranks <= 25, 1.0 / ranks, 0).mean()),
                    top1=float((ranks == 1).mean()), top25=float((ranks <= 25).mean()))

    G["D"] = D
    G["TIMS_TR"] = TIMS_TR
    q = mp.get_context("fork").Queue(maxsize=64)
    procs = [mp.get_context("fork").Process(target=worker, args=(w, q), daemon=True) for w in range(WORKERS)]
    for p in procs:
        p.start()

    dev = "cuda"
    torch.manual_seed(0)
    G["PFP"] = D.PFP.to(dev)
    ELEM = D.elem.to(dev)

    model = fpnet.load_model(str(CKPT), dev)
    model.train()
    log("warm-started from fpnet_fold0_last.pt; parameters", sum(p.numel() for p in model.parameters()))

    hist = []
    t_global = time.time()
    # RSNA-style selection state: best is seeded from the warm baseline so a
    # fine-tune must BEAT the model it started from to count; best ckpt is kept
    # separately from last; guards trip a hard stop when a guard metric sags.
    best = -1.0
    guard_base = {}
    stale = 0
    stop_reason = None

    def run_eval(tag, step):
        nonlocal best, stale, stop_reason
        ev = {name: window_eval(model, ent) for name, ent in sets.items()}
        rec = dict(tag=tag, step=step, hours=(time.time() - t_global) / 3600,
                   **{f"{n}_{k}": v for n, e in ev.items() for k, v in e.items()})
        hist.append(rec)
        log("EVAL", json.dumps(rec))
        fpnet.save_ckpt(str(RUN / f"{TAG}_last.pt"), model, step,
                        extra=dict(b2=dict(hours=HOURS, lr=LR, warm=str(CKPT), mix=MIX_TIMS)))
        (RUN / f"{TAG}_history.json").write_text(json.dumps(hist, indent=1))
        if tag == "warm-step0":
            guard_base.update({g: rec[g] for g in GUARDS})
            best = rec[SELECT]
            fpnet.save_ckpt(str(RUN / f"{TAG}_best.pt"), model, step,
                            extra=dict(b2=dict(note="warm baseline", warm=str(CKPT))))
            return
        for g in GUARDS:
            if rec[g] < guard_base[g] - GUARD_DELTA:
                stop_reason = f"guardrail {g} {rec[g]:.4f} < warm {guard_base[g]:.4f} - {GUARD_DELTA}"
                return
        improved = rec[SELECT] > best + 1e-4
        if improved:
            best = rec[SELECT]
            stale = 0
            fpnet.save_ckpt(str(RUN / f"{TAG}_best.pt"), model, step,
                            extra=dict(b2=dict(hours=HOURS, lr=LR, warm=str(CKPT), mix=MIX_TIMS,
                                               select=rec[SELECT])))
        else:
            stale += 1
        log(f"select {SELECT}={rec[SELECT]:.4f} best={best:.4f} stale={stale}/{PATIENCE}")
        if stale >= PATIENCE:
            stop_reason = f"patience {PATIENCE} evals without {SELECT} gain"

    run_eval("warm-step0", 0)

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.01),
                             dict(params=no_decay, weight_decay=0.0)], lr=LR, betas=(0.9, 0.98))
    dtype = fpnet.autocast_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    budget = HOURS * 3600.0
    step = 0
    ema = {k: 0.0 for k in ("loss", "rank", "bce", "el", "acc", "zstd")}
    target = torch.zeros(BS, dtype=torch.long, device=dev)
    while True:
        prog = (time.time() - t_global) / budget
        if prog >= 1.0:
            break
        lr = LR * min(1.0, (step + 1) / WARMUP) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * prog)))
        for g in opt.param_groups:
            g["lr"] = lr
        arrs, pos, negs = q.get()
        inp = tuple(torch.as_tensor(a, device=dev) for a in arrs)
        pos_t = torch.as_tensor(pos, device=dev)
        cand = torch.as_tensor(np.concatenate([pos[:, None], negs], 1), device=dev)
        with torch.autocast("cuda", dtype=dtype):
            z, el = model(*inp)
        z = z.float()
        el = el.float()
        fp = fpnet.unpack_gpu(G["PFP"][cand], D.nbits)
        sc = torch.einsum("bkn,bn->bk", fp, z)
        l_rank = F.cross_entropy(sc, target)
        l_bce = F.binary_cross_entropy_with_logits(z, fp[:, 0])
        l_el = F.smooth_l1_loss(el, ELEM[pos_t])
        loss = l_rank + W_BCE * l_bce + W_EL * l_el
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        vals = dict(loss=loss.item(), rank=l_rank.item(), bce=l_bce.item(), el=l_el.item(),
                    acc=(sc.argmax(1) == 0).float().mean().item(),
                    zstd=float(z.std(0).mean().item()))
        for k, v in vals.items():
            ema[k] = v if step == 1 else 0.98 * ema[k] + 0.02 * v
        if not math.isfinite(vals["loss"]):
            log("non-finite loss at step", step)
            break
        if step % 200 == 0:
            log(f"step {step} lr {lr:.2e} " + " ".join(f"{k} {v:.4f}" for k, v in ema.items())
                + f" {step / (time.time() - t_global):.2f} it/s")
        if step % EVAL_EVERY == 0:
            run_eval("train", step)
            if stop_reason:
                break

    run_eval("final", step)
    if stop_reason:
        log(f"EARLY STOP: {stop_reason}")
    log("ALL_DONE")
    for p in procs:
        p.terminate()


if __name__ == "__main__":
    main()
