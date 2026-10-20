# CASMI 2026 — literature and method notes

Canonical plan: [docs/STRATEGY.md](../docs/STRATEGY.md).  
Survey date: **6 Oct 2026**. Entry 7 Dec. Final 14 Dec.

## Do not re-learn

- Test is 400 unpublished timsTOF molecules, 1,213 spectra. Train is 2,539,608 spectra and 275,810 structures. Counts: [DATA.md](DATA.md).
- Score is connectivity MRR@25 after RDKit 2026.03.3 tautomer canonicalization. Shipped `inchikey14` is a different key. [METRIC.md](METRIC.md).
- All 250 `enveda-np-examples` structures also sit in public libraries (55,599 other spectra). Hold out by structure.
- timsTOF precursor error median is +1.54 ppm on those 250 and +0.98 ppm on enveda-180.
- De novo top-1 on MassSpecGym is a few percent for methods that have been reproduced. Retrieval and analog ranking are the public score.
- Notebook cards on the Code tab, early Oct 2026, sit roughly in the 0.17–0.34 public MRR band. A title that says `0.336` is not the same thing as the version's scored value (one analog-ranker card was 0.319).

## Papers worth stealing from

| Work | What to take | What not to assume |
| --- | --- | --- |
| MassSpecGym, Bushuiev et al. 2024, arXiv:2410.23326 | Three tasks: de novo, retrieval, simulation. Split by structure edit distance so a near-duplicate cannot leak. | Their original de novo baselines were ~0 top-1. This competition's test is natural-product timsTOF, not that split. |
| CSI:FingerID / SIRIUS | Fragmentation tree, formula, then fingerprint retrieval against a database. Still the classical system. | It is a ranker over a catalogue. It does not invent a structure outside the catalogue. |
| MIST, Goldman et al. | Spectrum transformer to a fingerprint. Open stand-in for the CSI fingerprint step. | Attach weights; do not retrain from scratch as S0. |
| ICEBERG | Forward simulation of a candidate spectrum. Useful as a reranker once a shortlist exists. | Simulation is not a submission. |
| MADGEN, arXiv:2501.01950 | MassSpecGym de novo top-1 1.31%, top-10 1.54% with a predicted scaffold. | Scaffold errors cap the generator. |
| DiffMS, arXiv:2502.09571 | End-to-end diffusion, heavy-atom constrained. Reported top-1 2.30%, top-10 4.25% on MassSpecGym. | A tail filler for slots the catalogue missed, not the head of the list. |
| MIST+MolForge, arXiv:2508.04180 | Fingerprint, threshold bits, decode SMILES. They report top-1 28% / top-10 36% on MassSpecGym. | Treat the headline as unreproduced here. Steal the two-stage shape, not the number. |
| MS2Mol, Spec2Mol, MSNovelist, MassGenie | Prior spectrum-to-SMILES lines. MassSpecGym was built because they were not comparable. | Do not port an old GNPS number into this leaderboard. |

Enveda's PRISM model (press release, 15 Sep 2026) was trained on more than a billion spectra and is not in the download. Winning methods are to be open-sourced and the hidden test kept as a benchmark.

## Public competition material

- Press: ~400 molecules, ~2,500 spectra, none published; train described as ~2.5 million spectra and ~275,000 molecules, including Enveda-180 (~1.16 million spectra, ~184,330 synthetic molecules). Our file has 1,213 test spectra and 182,941 enveda-180 structures. Use the file.
- [kitopl scoring-key map](https://www.kaggle.com/datasets/kitopl/casmi-2026-scoring-keys-and-contamination-map): metric InChIKey14, tautomer collapses, library overlap. Confirms the 250-structure leak we remeasured.
- [kitopl candidate pool](https://www.kaggle.com/datasets/kitopl/casmi-2026-candidate-pool-fingerprints): COCONUT 2.0 (Sep 2026) plus train structures, deduped on the metric key, Morgan fingerprints packed for offline use. They report a 10 ppm window with median 59 candidates and the true structure inside for 99.6% of `enveda-np-examples`. We have not rebuilt that pool yet.
- Same card: adding PubChem isomers dropped a public analog ranker's Class-2 MRR from 0.521 to 0.350, and to 0.337 when only the top 10 isomers were added.
- Offline RDKit wheel used by those notebooks: `casmi26-offline-rdkit-2026033`.

## First implementation order

1. Structure-held-out MRR harness on `enveda-np-examples` (needs the RDKit pin before the number is real).
2. S0 peak-cosine retrieval, spec in [docs/PIPELINE.md](../docs/PIPELINE.md).
3. Submit that notebook. Write `notes/cv_lb.csv`.
4. Analog ranker on the COCONUT+train pool. PubChem isomer padding stays out.
