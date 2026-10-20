from __future__ import annotations

import os
from pathlib import Path

from .constants import COMPETITION

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_DATA_DIR = KAGGLE_INPUT / COMPETITION
KAGGLE_DATA_DIR_ALT = KAGGLE_INPUT / "competitions" / COMPETITION
REPO_ROOT = Path("/media/ganga/Kaggle/EnvedaCASMI2026-MoleculeIDFromMassSpectra")

# The official zip is ~2.9 GB and fits on this SSD. Override with CASMI_DATA_DIR
# if a later candidate catalogue (COCONUT, fingerprints) moves to the Seagate HDD.
DEFAULT_LOCAL_DATA_DIR = REPO_ROOT / "data" / "extracted"


def local_data_dir() -> Path:
    env = os.environ.get("CASMI_DATA_DIR")
    if env:
        return Path(env)
    return DEFAULT_LOCAL_DATA_DIR


def _has_tables(path: Path) -> bool:
    return (path / "train.parquet").exists() and (path / "test.parquet").exists()


def resolve_data_dir(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    if _has_tables(KAGGLE_DATA_DIR_ALT):
        return KAGGLE_DATA_DIR_ALT
    if _has_tables(KAGGLE_DATA_DIR):
        return KAGGLE_DATA_DIR
    local = local_data_dir()
    if _has_tables(local):
        return local
    if _has_tables(REPO_ROOT / "data"):
        return REPO_ROOT / "data"
    return local


def resolve_repo_root() -> Path:
    if KAGGLE_INPUT.exists():
        return Path("/kaggle/working")
    return REPO_ROOT


DATA_DIR = resolve_data_dir()
TRAIN_PARQUET = DATA_DIR / "train.parquet"
TEST_PARQUET = DATA_DIR / "test.parquet"
SAMPLE_SUBMISSION = DATA_DIR / "sample_submission.csv"
