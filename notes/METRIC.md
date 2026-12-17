# Metric

Kaggle's API label is `CASMI: Mean Average Precision`. Each molecule has one correct structure, so MAP@25 is MRR@25:

```
score = (1/N) * sum 1/rank_i
```

`rank_i` is the position of the first correct SMILES. A miss scores 0. Rank 1 scores 1, rank 2 scores 0.5, rank 25 scores 0.04. Extra wrong guesses do not subtract, they only occupy a slot. Fewer than 25 guesses is legal.

A guess is correct when it has the same atom connectivity as the answer. Both strings go through RDKit `TautomerEnumerator().Canonicalize()` pinned at **2026.03.3**, then the first block of the InChIKey (14 characters). Stereochemistry and tautomer spelling do not count. Two SMILES that collapse to the same key waste a slot.

`train.parquet` column `inchikey14` is **not** that key. It was derived from `normalized_smiles` without the tautomer step. Public map `kitopl/casmi-2026-scoring-keys-and-contamination-map` (RDKit 2026.03.3, train revision of 15 Sep 2026) reports 3,167 structures collapsing into 1,541 metric keys, largest group size 6. Recompute before trusting a local score. `src/casmi/metric.py` implements the rank math only.

Submission rules that reject a file:

- missing `molecule_id` or `smiles`
- empty file, or a null in either column
- a repeated `molecule_id`
- more than 25 semicolon-separated guesses on any row

Every test `molecule_id` appears once. Header:

```
molecule_id,smiles
m_005e53,CCO;CCN
```

Check a local file:

```bash
python scripts/validate_submission.py path/to/submission.csv
```

Public and private scores for the submitted files are in `notes/private_scores.csv`. The competition log of public scores is `notes/cv_lb.csv`.
