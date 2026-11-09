#!/usr/bin/env bash
# Upload submit_pack and push the submit notebook.
# This does not consume a competition submission. Only a committed kernel submit does.
set -euo pipefail
ROOT="/media/ganga/Kaggle/EnvedaCASMI2026-MoleculeIDFromMassSpectra"
# shellcheck disable=SC1091
set -a
source /media/ganga/Kaggle/kaggle.key
set +a
KAGGLE="${KAGGLE:-$ROOT/.venv/bin/kaggle}"
if [[ ! -x "$KAGGLE" ]]; then
  KAGGLE=kaggle
fi
PACK="${PACK:-$ROOT/submit_pack}"
if [[ ! -f "$PACK/dataset-metadata.json" ]]; then
  echo "No $PACK/dataset-metadata.json"
  exit 1
fi
KDIR="$ROOT/notebooks/kaggle_kernel"
if [[ ! -f "$KDIR/kaggle-submit-s0.ipynb" ]]; then
  echo "No $KDIR/kaggle-submit-s0.ipynb yet. Write the inference notebook before pushing."
  exit 1
fi
DATASET="ravi11dec1990/casmi26-offline-pack"
KERNEL="ravi11dec1990/casmi26-s0-submit"
"$ROOT/.venv/bin/python" "$ROOT/scripts/kaggle_job_gate.py"
if "$KAGGLE" datasets status "$DATASET" >/dev/null 2>&1; then
  "$KAGGLE" datasets version -p "$PACK" -m "${1:-update offline pack}"
else
  "$KAGGLE" datasets create -p "$PACK"
fi
"$KAGGLE" kernels push -p "$KDIR" --accelerator NvidiaTeslaT4
"$KAGGLE" kernels status "$KERNEL"
