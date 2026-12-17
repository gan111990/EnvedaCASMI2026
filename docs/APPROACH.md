# Saved approach

The notebook we kept is `notebooks/kaggle_kernel_public0534_published_tail/candidate.ipynb`. Kaggle kernel id: `ravi11dec1990/casmi26-public0534-published-tail`. Scored submission: **59853325**. Public **0.535** (rank 405). Private **0.374** (rank 711).

## What the file is

It is the public 0.534 rank-3 stack, followed by a fixed tail reorder. The rank-3 notebook is kept beside it as `notebooks/kaggle_kernel_public0532_rank3_rescue/`. That parent scored public 0.534 and private 0.368 (submission **59757095**).

The parent itself sits on the public 0.531 author stack (faithful public0531, submission **59645588**, private 0.364): library-aware neural ranking, a rank-1 swap when four neural families agree, and a known-catalogue insert. The 0.534 change moves that catalogue insert from rank 11 to rank 3 and protects the previous top 2. The 0.535 change does not add molecules. It only reorders ranks 2–25 on low-library queries.

## Tail rule

Implemented in `scripts/public0534_published_tail_runtime.py` and in the notebook cell that calls the same rule.

A molecule is eligible when its best library cosine is below **0.80** and the current list has at least three SMILES. Every other row is copied unchanged.

For an eligible row the step:

1. Scores the current top 25 with eight published experts: Em-FPFormer, spec-conv, cross-attention, isoset cross-attention, 2D molgraph, atom-peak bridge, fragdiff Emformer, fragdiff bridge. Package hashes are pinned in `PACKAGE_PINS`.
2. Blends them with fixed weights that already sum to 1: fragdiff Emformer 0.21, Em-FPFormer 0.19, spec-conv 0.15, atom-peak bridge 0.11, cross-attention 0.10, fragdiff bridge 0.10, molgraph 0.07, isoset 0.07.
3. Mixes that blend with four score maps already written by the parent stack, weights V10 0.48, V9 0.22, cross-phys 0.16, V11 0.14. The mix is 55% expert blend and 45% those four maps.
4. Mixes again with reciprocal-rank fusion across the same columns, k = 4: 75% linear score, 25% fusion.
5. Adds a position prior, `-log(1 + current index)`, with log-score weight 0.31.
6. Sorts ranks 2–25 by that score. Index 0 stays index 0.

After the sort, the code checks three things: rank 1 is the same SMILES, the multiset of SMILES is unchanged, and molecule order is unchanged. A library cosine of 0.80 or higher must be byte-identical to the input row.

Any worker failure, timeout, or missing score file returns the parent `submission.csv` untouched.

## What this is made of

The heavy cells are the public stack: compressed copies of the published V66 / e160 / catalogue-rescue pipeline, plus the attached Kaggle datasets listed in `kernel-metadata.json`. The new piece is the tail. Training code for the eight expert weights is not in this repository. Those weights come from the public dataset `cosmorin/casmi26-neon-3neural-scorers`.

## How to read a run

On Kaggle the visible commit prints a short audit, `published_tail_audit.json`. `status: applied` means the reorder wrote a new `submission.csv`. `noop_all_protected_or_short` means every visible molecule was library-protected or had a short list, which is expected on the 12-molecule public preview. The hidden rerun is where the eligible molecules are. A quiet preview does not mean the hidden file was unchanged.

The scored hidden result is the private 0.374.
