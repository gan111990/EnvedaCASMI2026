#!/usr/bin/env python
"""Build the S0 retrieval index (PIPELINE.md section 3).

Block A = timsTOF references (enveda-180), block B = public MS/MS libraries.
Every row carries its structure's metric key and holdout flag; holdout rows
stay in the index (legal candidates for the test) and are filtered at query
time for evaluation.

Outputs under weights/s0/:
    blockA_meta.parquet + blockA_peaks.npz
    blockB_meta.parquet + blockB_peaks.npz
    holdout_keys.txt       metric keys of the 250 enveda-np-examples structures
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.paths import TRAIN_PARQUET  # noqa: E402
from casmi.retrieval import TOP_K_PEAKS  # noqa: E402

OUT_DIR = ROOT / "weights" / "s0"
KEYS_PATH = ROOT / "weights" / "metric_keys.parquet"

TRAIN_COLUMNS = [
    "ingest_lib",
    "instrument_type",
    "normalized_smiles",
    "inchikey14",
    "adduct",
    "ionization_mode",
    "precursor_mz",
    "ms2_mzs",
    "ms2_normalized_intensities",
]

ROW_CHUNK = 200_000


def cap_peaks(flat_mz, flat_int, offsets, row_indices):
    """Top-TOP_K_PEAKS peaks by intensity per row, positive peaks only, m/z-sorted."""
    out_mz: list[np.ndarray] = []
    out_int: list[np.ndarray] = []
    for row in row_indices:
        lo, hi = int(offsets[row]), int(offsets[row + 1])
        mz = flat_mz[lo:hi]
        ints = flat_int[lo:hi]
        keep = (mz > 0) & (ints > 0)
        if not keep.all():
            mz, ints = mz[keep], ints[keep]
        if len(mz) > TOP_K_PEAKS:
            idx = np.argpartition(ints, len(mz) - TOP_K_PEAKS)[-TOP_K_PEAKS:]
            idx.sort()
            mz, ints = mz[idx], ints[idx]
        order = np.argsort(mz, kind="stable")
        out_mz.append(mz[order].astype(np.float32))
        out_int.append(ints[order].astype(np.float32))
    return out_mz, out_int


def write_block(name: str, meta: pd.DataFrame, mz_lists, int_lists, started) -> None:
    n_rows = len(meta)
    counts = np.fromiter((len(a) for a in mz_lists), dtype=np.int64, count=n_rows)
    total = int(counts.sum())
    mz = np.concatenate(mz_lists) if total else np.zeros(0, np.float32)
    ints = np.concatenate(int_lists) if total else np.zeros(0, np.float32)

    order = np.argsort(meta["precursor_mz"].to_numpy(dtype=np.float64), kind="stable")
    meta = meta.iloc[order].reset_index(drop=True)
    offsets = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(counts[order], out=offsets[1:])
    # peaks are concatenated in original row order; remap to the sorted meta order
    new_pos = np.empty(n_rows, dtype=np.int64)
    new_pos[order] = np.arange(n_rows)
    perm = np.argsort(new_pos[np.repeat(np.arange(n_rows), counts)], kind="stable")
    mz, ints = mz[perm], ints[perm]

    meta.to_parquet(OUT_DIR / f"{name}_meta.parquet", index=False)
    np.savez(OUT_DIR / f"{name}_peaks.npz", mz=mz, ints=ints, offsets=offsets)
    rate = n_rows / max(time.time() - started, 1e-9)
    print(
        f"wrote {name}: rows={n_rows} peaks={total} "
        f"({total * 8 / 1e9:.2f} GB float32) rate={rate:.0f} rows/s",
        flush=True,
    )


def main() -> None:
    started = time.time()
    if not KEYS_PATH.exists():
        print(f"missing {KEYS_PATH}; run scripts/build_metric_keys.py first")
        sys.exit(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stale in OUT_DIR.glob("block*_*.parquet"):
        stale.unlink()

    keys = pd.read_parquet(KEYS_PATH)
    key_of = dict(zip(keys["normalized_smiles"], keys["metric_key"]))
    smile_of = dict(zip(keys["normalized_smiles"], keys["canonical_smiles"]))
    print(f"metric keys: {len(keys)} structures", flush=True)

    table = pq.read_table(TRAIN_PARQUET, columns=TRAIN_COLUMNS)
    frame = table.select(["ingest_lib", "instrument_type", "normalized_smiles", "adduct", "ionization_mode", "precursor_mz"]).to_pandas()
    print(f"train rows {len(frame)} in {time.time() - started:.0f}s", flush=True)

    np_lib = frame["ingest_lib"].to_numpy()
    is_np_example = np_lib == "enveda-np-examples"
    holdout_smiles = frame.loc[is_np_example, "normalized_smiles"].unique()
    holdout_keys = sorted({key_of[s] for s in holdout_smiles if key_of.get(s)})
    (OUT_DIR / "holdout_keys.txt").write_text("\n".join(holdout_keys) + "\n")
    print(f"holdout: {len(holdout_smiles)} structures -> {len(holdout_keys)} metric keys", flush=True)
    holdout_key_set = set(holdout_keys)

    metric_keys = frame["normalized_smiles"].map(key_of).fillna("")
    canonical = frame["normalized_smiles"].map(smile_of).fillna("")
    dropped = int((metric_keys == "").sum())
    frame = frame.assign(
        metric_key=metric_keys,
        canonical_smiles=canonical,
        holdout=metric_keys.isin(holdout_key_set).astype(np.int8),
    )
    keep = metric_keys.to_numpy() != ""
    print(f"dropping {dropped} rows without a metric key (parse failures)", flush=True)

    block_mask = {
        "blockA": (frame["instrument_type"].to_numpy() == "timsTOF") & keep,
        "blockB": (frame["instrument_type"].to_numpy() != "timsTOF") & keep,
    }
    holdout_elsewhere = int(
        ((frame["holdout"].to_numpy() == 1) & (np_lib != "enveda-np-examples") & keep).sum()
    )
    print(f"holdout rows outside enveda-np-examples: {holdout_elsewhere} (expected ~55,599)", flush=True)

    mzs_col = table.column("ms2_mzs").combine_chunks()
    ints_col = table.column("ms2_normalized_intensities").combine_chunks()
    offsets = np.asarray(mzs_col.offsets, dtype=np.int64)
    offsets -= offsets[0]
    flat_mz = np.asarray(mzs_col.flatten(), dtype=np.float64)
    flat_int = np.asarray(ints_col.flatten(), dtype=np.float64)
    del table, mzs_col, ints_col
    print(f"peaks loaded: {len(flat_mz)} in {time.time() - started:.0f}s", flush=True)

    for name, mask in block_mask.items():
        rows = np.nonzero(mask)[0]
        meta = frame.iloc[rows][
            ["metric_key", "canonical_smiles", "adduct", "ionization_mode", "precursor_mz", "ingest_lib", "holdout"]
        ].reset_index(drop=True)
        meta["adduct"] = meta["adduct"].fillna("")
        mz_lists: list[np.ndarray] = []
        int_lists: list[np.ndarray] = []
        t_block = time.time()
        for chunk_start in range(0, len(rows), ROW_CHUNK):
            done = min(chunk_start + ROW_CHUNK, len(rows))
            a, b = cap_peaks(flat_mz, flat_int, offsets, rows[chunk_start:done])
            mz_lists.extend(a)
            int_lists.extend(b)
            rate = done / max(time.time() - t_block, 1e-9)
            print(f"  {name} {done}/{len(rows)} rate={rate:.0f}/s eta={(len(rows) - done) / max(rate, 1e-9):.0f}s", flush=True)
        write_block(name, meta, mz_lists, int_lists, t_block)
        del mz_lists, int_lists

    print(f"index build done in {time.time() - started:.0f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
