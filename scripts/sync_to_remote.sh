#!/usr/bin/env bash
# One-way code sync: local canonical tree -> GPU clone.
# Does not copy .venv, data, or weights. Never run this in reverse with --delete.
set -euo pipefail

ROOT="/media/ganga/Kaggle/EnvedaCASMI2026-MoleculeIDFromMassSpectra"
REMOTE="${REMOTE:-casmi-gpu}"
DEST="${DEST:-~/casmi26/}"

rsync -az --delete \
  --exclude '.venv' \
  --exclude '.venv-gpu' \
  --exclude 'data' \
  --exclude 'weights' \
  --exclude 'submit_pack' \
  --exclude 'kaggle_pack' \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '.ipynb_checkpoints' \
  "$ROOT/" \
  "${REMOTE}:${DEST}"

echo "Synced $ROOT -> ${REMOTE}:${DEST}"
