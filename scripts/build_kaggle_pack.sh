#!/usr/bin/env bash
# Assemble kaggle_pack/: src + infer scripts + extra cp312 wheels.
# Do not vendor numpy / pandas / pyarrow / torch. Kaggle already has them.
# Do vendor the pinned RDKit 2026.03.3 wheel when --skip-wheels is not set.
set -euo pipefail

ROOT="/media/ganga/Kaggle/EnvedaCASMI2026-MoleculeIDFromMassSpectra"
PACK="${PACK:-$ROOT/kaggle_pack}"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON=python3
fi

SKIP_WHEELS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-wheels) SKIP_WHEELS=1; shift ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

rm -rf "$PACK/src" "$PACK/scripts" "$PACK/weights" "$PACK/wheels" "$PACK"/*.zip
mkdir -p "$PACK/weights" "$PACK/wheels" "$PACK/scripts" "$PACK/src"

cp -a "$ROOT/src/casmi" "$PACK/src/"
cp -a "$ROOT/scripts/validate_submission.py" "$PACK/scripts/"
if [[ -f "$ROOT/scripts/predict_test.py" ]]; then
  cp -a "$ROOT/scripts/predict_test.py" "$PACK/scripts/"
fi
# Index artifacts + metric-key table ship in the pack; the scored kernel only retrieves.
if [[ -d "$ROOT/weights/s0" ]]; then
  mkdir -p "$PACK/weights"
  cp -a "$ROOT/weights/s0" "$PACK/weights/"
fi
if [[ -f "$ROOT/weights/metric_keys.parquet" ]]; then
  cp -a "$ROOT/weights/metric_keys.parquet" "$PACK/weights/"
fi

# kaggle CLI 2.2.5 silently skips subdirectories on dataset version upload.
# Ship each top-level dir as a zip (store mode: the npz payloads don't compress).
# Kaggle extracts each zip into a folder named after the zip, so zip the CONTENTS
# (entries must be casmi/..., s0/... — not src/casmi/... which doubles the path).
cd "$PACK/src"    && zip -qr0 "$PACK/src.zip" .
cd "$PACK/scripts" && zip -qr0 "$PACK/scripts.zip" .
cd "$PACK/weights" && zip -qr0 "$PACK/weights.zip" .
rm -rf "$PACK/src" "$PACK/scripts" "$PACK/weights" "$PACK/wheels"
cd - >/dev/null
du -sh "$PACK"/*.zip 2>/dev/null

if [[ "$SKIP_WHEELS" -eq 0 ]]; then
  echo "Place the RDKit 2026.03.3 cp312 wheel in $PACK/wheels before upload."
  echo "Public dataset name: casmi26-offline-rdkit-2026033"
fi

echo "pack ready at $PACK"
