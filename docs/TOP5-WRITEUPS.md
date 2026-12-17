# Top five writeups

Checked 17 December 2026 against the private leaderboard and the writeup pages. Summaries below are our notes. The writeups themselves stay on Kaggle.

| Place | Team | Private | Public result they discuss | Writeup | Notebook or code |
| --- | --- | --- | --- | --- | --- |
| 1 | MarvinTMB (`marvintmb`) | 0.509 | 0.529, from about public rank 2452 | [Principled Engineering Is All You Need](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/1st-place-principled-engineering-is-all-you-need) | GitHub, no Kaggle notebook |
| 2 | Ignis in Specu (`wuliaokaola`, `beaachcities`) | 0.486 | Selected file public 0.551. A 0.569 public fusion was left unselected and scored 0.427 private. | [An end-to-end spectrum-to-SMILES model](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/2nd-place-an-end-to-end-spectrum-to-smiles-model) | Writeup only. No solution notebook linked. |
| 3 | Camaro (`bamps53`) | 0.473 | Selected hybrid public 0.559 | [3rd place solution](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/3rd-place-solution) | Writeup only. No notebook or repository linked. |
| 4 | Jensen's mole(cule)s | 0.465 | Selected blend public 0.526. Their stage-1-only file was 0.472 private. | [Gated multi-modal ranking](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/writeups/casmi-2026-4th-place-solution) | Written up. Code and inference notebooks were still private pending prize checks. |
| 5 | Shehab Alshehabi (`shehabalshehabi`) | 0.463 | Public 0.587, public rank 2 | None found | None found |

## 1. MarvinTMB

Writeup date 14 Dec 2026. Code: [CarsonBurke/casmi](https://github.com/CarsonBurke/casmi), MIT.

- Branch [`v13`](https://github.com/CarsonBurke/casmi/tree/v13) is the selected submission, private 0.509 / public 0.529.
- Branch [`v12-grand`](https://github.com/CarsonBurke/casmi/tree/v12-grand) scored higher on the private board, 0.520 / public 0.515, and was not selected.
- Weights and staged files are on the GitHub release `submission-assets`.
- The author answered, in the writeup thread, that there is no Kaggle notebook. Questions are meant to be taken to the repository.

The method he describes: evaluate so that popularity and other shortcuts cannot pass (`SwapGuard`: shuffling spectra across queries must fall to chance), rescore same-formula isomers with three families (a generative fragmentation model that can use missing peaks as evidence, a comparative transformer, and fragmentation-tree cross-attention), and generate SMILES for structures missing from PubChem, COCONUT, and LOTUS. The last decision layer is small, 29 parameters, so it cannot relearn a popularity prior. He lists rules he left out: library-cosine shields, rank-1 locks, ppm reordering, training-set membership, NP-likeness overrides, and a popularity term at ranking time.

## 2. Ignis in Specu

Writeup date 15 Dec 2026. Members `wuliaokaola` and `beaachcities`.

They trained an end-to-end spectrum-to-SMILES route: fine-tune the public GLACIER checkpoint on real spectra, simulate tens of millions of spectra, retrain FPNet, and train spectrum-to-SMILES models. They also built a fusion with the strongest public notebook stack. That fusion reached public 0.569 and private 0.427. They did not select it. The reasons they give are reproducibility (public rankers and at least one library they could not trace to permitted training data) and the small public test. Their selected file adds a rank term from a compliance-cleaned rebuild of the public retrieval stack to their own model: public 0.551, private 0.486. An earlier end-to-end-only run scored private 0.489 at public 0.544 and was not the selected file.

No Kaggle solution notebook is linked from the writeup. `wuliaokaola` has published related datasets (a regenerated public spectrum model, and a placeholder for their own weights). Those datasets are not the 2nd-place notebook.

## 3. Camaro

Writeup date 15 Dec 2026. Author `bamps53`. Jumped 12 places from the public board.

The writeup centers on a leak-free cross-validation: strip overlapping connectivity from upstream models, drop instrument-telling metadata, and score a three-class mix (known reference, in-database without a reference spectrum, novel structure). A pairwise structural-similarity ranker is the main model, fed by spectral matching, ICEBERG, GLACIER, a GrAFF-MS ensemble, a retrieval-augmented spectrum predictor, and fragment-to-peak matchers. They report rejecting twelve public pretrained scorers, fingerprint models whose gain was an isotope leak, and PubChem literature or patent counts.

Their table says the selected 30% 80-channel hybrid is private 0.473, and a 100% 80-channel run they did not select reached about 0.479 private while the public score fell. No notebook or code link is in the writeup.

## 4. Jensen's mole(cule)s

Writeup date 15 Dec 2026. Members `keithtyser`, `russcore`, `dzjiann`, `mitubant`, `ngyzly`. Private rank 4 of 7,425 at 0.465, public 0.526.

The pipeline retrieves candidates, scores them with seven families (MIST, FRNet, a fragment cross-encoder, a high-resolution spectrum predictor, a graph spectrum predictor, SpecGPT, plus the retrieval stack), then ranks database structures and generated structures with a gate so extra proposals cannot dilute a strong database match. A later bidirectional transformer reranks inside each head and restores the original spread of log-probabilities, so the gate's confidence stays as stage 1 set it.

They say the blend they picked for its public score, 0.526, finished at 0.465, while stage 1 alone was 0.472 private and a more conservative blend was 0.476. The writeup states that the repository, inference notebooks, datasets, and weights stay private until Kaggle finishes prize verification, and that links will be added after that. As of 17 Dec 2026 those links were not on the page.

## 5. Shehab Alshehabi

Private 0.463, public 0.587 (public rank 2 on the board downloaded 17 Dec 2026). The private leaderboard row has a score and an entry count (411) and no solution link. The profile [shehabalshehabi](https://www.kaggle.com/shehabalshehabi) shows the competition result and discussion comments, and no solution writeup or public solution notebook turned up in a search on 17 Dec 2026.

## What we took from this

The four published writeups all describe a model they trained and a validation rule they trusted when it disagreed with the public score. Places 1–4 each report a file with a higher private score than the file a public-score rule would have picked. Place 5 has not published the method. Our saved notebook is the public-stack tail, and its private score, 0.374, sits in the band second place reported for fusions with that stack.
