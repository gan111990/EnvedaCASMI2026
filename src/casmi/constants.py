from __future__ import annotations

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"

# One row per molecule. Up to 25 SMILES, best first, joined by ';'.
ID_COL = "molecule_id"
PRED_COL = "smiles"
MAX_CANDIDATES = 25

# Kaggle names the metric "CASMI: Mean Average Precision".
# With exactly one relevant structure, MAP@25 equals MRR@25.
METRIC_K = 25

# Scorer pin. Shipped train.inchikey14 is not this key.
RDKIT_VERSION = "2026.03.3"

# timsTOF precursor_error_ppm median on enveda-np-examples (measured 6 Oct 2026).
TIMSTOF_PRECURSOR_OFFSET_PPM = 1.54
