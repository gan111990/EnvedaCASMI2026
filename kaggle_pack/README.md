Offline pack for CASMI 2026 Kaggle notebooks.

RDKit is not in the Kaggle image. Install the pinned wheel with internet off:

    !pip install --no-index --find-links /kaggle/input/<you>/casmi26-offline-pack/wheels rdkit

Or attach the public dataset `casmi26-offline-rdkit-2026033` (RDKit 2026.03.3).

Then add pack/src to sys.path. Do not pip-install numpy, pandas, pyarrow, or torch from this pack.
