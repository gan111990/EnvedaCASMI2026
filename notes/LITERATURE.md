# CASMI 2026 — literature and method notes

Canonical plan: [docs/STRATEGY.md](../docs/STRATEGY.md).

**Review 6 Nov: applicability corrections before the next experiment.** This
survey is a hypothesis inventory, not an implementation specification. In
particular: LightGBM's official docs recommend testing truncation slightly
above the NDCG cutoff (so 30 vs 25 is an ablation, not a metric correction);
the default label-gain mapping is already 0/1 for binary labels; a search
retrieval paper's 1:100 hard/random ratio is not an established chemical
isomer ratio; sampled-softmax logQ correction is not equivalent to arbitrary
inverse-spectrum-count weighting in LambdaMART. Do not shrink valid candidate
lists for confidence: additional unique tail guesses have nonnegative MRR
value. The previous simulator-fusion experiment also used a mismatched base
score and incomplete alias exclusion; its historical negative result needs
a corrected recheck before a causal domain-shift claim.
Primary parameter reference:
https://lightgbm.readthedocs.io/en/latest/Parameters.html#lambdarank_truncation_level

Survey dates: **6 Oct 2026** (original), refreshed **29 Oct 2026** (GNN line + 2026
de novo/retrieval SOTA + benchmark hygiene). Entry 7 Dec. Final 14 Dec.

## Do not re-learn

- Test is 400 unpublished timsTOF molecules, 1,213 spectra. Train is 2,539,608 spectra and 275,810 structures. Counts: [DATA.md](DATA.md).
- Score is connectivity MRR@25 after RDKit 2026.03.3 tautomer canonicalization. Shipped `inchikey14` is a different key. [METRIC.md](METRIC.md).
- All 250 `enveda-np-examples` structures also sit in public libraries (55,599 other spectra). Hold out by structure.
- timsTOF precursor error median is +1.54 ppm on those 250 and +0.98 ppm on enveda-180.
- De novo top-1 on MassSpecGym is a few percent for methods that have been reproduced; under leakage-controlled evaluation (MassSpecGym in the Wild, 2026) SOTA is ~4.1% top-10 de novo — retrieval and analog ranking remain the public score.
- Notebook cards on the Code tab, early Oct 2026, sat roughly in the 0.17–0.34 public MRR band. A title that says `0.336` is not the same thing as the version's scored value (one analog-ranker card was 0.319).
- **The forward simulators we already use ARE graph neural networks** — ICEBERG (fragment-tree GNN) and GLACIER (object detection on the molecular graph). "We haven't tried GNNs" is not true of the stack; what we haven't tried is the GNN line *beyond* forward simulation (see the GNN section below).

## Papers worth stealing from

| Work | What to take | What not to assume |
| --- | --- | --- |
| MassSpecGym, Bushuiev et al. 2024, arXiv:2410.23326 | Three tasks: de novo, retrieval, simulation. Split by structure edit distance so a near-duplicate cannot leak. | Their original de novo baselines were ~0 top-1. This competition's test is natural-product timsTOF, not that split. |
| **DreaMS**, Bushuiev et al., published 2025, [s41587-025-02663-3](https://www.nature.com/articles/s41587-025-02663-3), [pluskal-lab/DreaMS](https://github.com/pluskal-lab/DreaMS) | Self-supervised spectral encoder. Precompute reference-spectrum embeddings, or train a supervised fingerprint/candidate head; it cannot directly embed arbitrary SMILES pools. | 8-Nov compatibility/export and small head engineering pass; no ranking gain established. Pretraining overlap unresolved. See [DREAMS.md](DREAMS.md). Earlier claim about use in the public recipe was unverified and is withdrawn. |
| **GLACIER**, Coley group, arXiv 2606.29161 (Jun 2026), [coleygroup/ms-pred](https://github.com/coleygroup/ms-pred) | Single-stage forward simulator (object detection on the molecular graph); faster and more accurate than ICEBERG; z-score reranker over all channels. | [M+H]+-centric — non-protonated queries need the public N1A proxy ([M+NH4]+/[M-H2O+H]+ → [M+H]+). |
| **ICEBERG**, Coley group | Fragment-level simulator; in the current public recipe demoted to *fallback* where GLACIER has no scores. | Simulation alone is not a submission (unchanged). |
| **FPNet** (competition-local, ahmedberatozer) | 6,930-bit learned fingerprints + LightGBM candidate ranker; public checkpoints (`casmi26-v4b-models`). | Licenses unstated on those datasets; check Rules external-data wording before attaching. |
| CSI:FingerID / SIRIUS | Fragmentation tree, formula, then fingerprint retrieval against a database. Still the classical system. | It is a ranker over a catalogue. It does not invent a structure outside the catalogue. |
| MIST, Goldman et al. | Spectrum transformer to a fingerprint. Open stand-in for the CSI fingerprint step. | Attach weights; do not retrain from scratch as S0. |
| MADGEN, arXiv:2501.01950 | MassSpecGym de novo top-1 1.31%, top-10 1.54% with a predicted scaffold. | Scaffold errors cap the generator. |
| DiffMS, arXiv:2502.09571 | End-to-end diffusion, heavy-atom constrained. Reported top-1 2.30%, top-10 4.25% on MassSpecGym. | A tail filler for slots the catalogue missed, not the head of the list. |
| MIST+MolForge, arXiv:2508.04180 | Fingerprint, threshold bits, decode SMILES. They report top-1 28% / top-10 36% on MassSpecGym. | Treat the headline as unreproduced here. Steal the two-stage shape, not the number. |
| MS2Mol, Spec2Mol, MSNovelist, MassGenie | Prior spectrum-to-SMILES lines. MassSpecGym was built because they were not comparable. | Do not port an old GNPS number into this leaderboard. |
| **FOAM**, Manjrekar et al., [arXiv:2602.07709](https://arxiv.org/abs/2602.07709) (Feb 2026) | De novo as **iterative optimization with a formula-constrained graph generator** — candidates refined against the spectrum. The current graph-generative line; tail-slot material. | De novo SOTA under leakage controls is still ~4% top-10 — FOAM fills slots 20–25, never the head. |
| Test-time-tuned LLMs (IBM, Mismetti et al. 2026) | De novo 3.16% top-1 on MassSpecGym by tuning an LM at inference. | Same ceiling; expensive per query. |
| **DeepMet**, Qiang et al., Nature 2026 ([PubMed](https://pubmed.ncbi.nlm.nih.gov/41535467)) | Chemical LM that **anticipates novel mammalian metabolites** — a candidate-POOL generator, validated with MS/MS. | For B1 pool engineering: generates the NP-like structures catalogues lack. Not a ranker. |
| **MassSpecGym in the Wild**, [arXiv:2606.19624](https://arxiv.org/abs/2606.19624) (Jun 2026) | Leakage audit + revised de novo leaderboard; MassSpecGym v1.5 with agentic code review. | Benchmark hygiene — reinforces our holdout/leak-check discipline; distrust any pre-2026 MassSpecGym claim not re-scored under the Wild controls. |

## The graph-NN line, mapped (added 29 Oct)

We already ride two GNNs — **ICEBERG** (fragment-tree GNN) and **GLACIER** (single-stage
object detection on the molecular graph) — as z-scored rerankers inside the fork. The
unexplored GNN territory, ranked by leverage for THIS competition:

1. **FIORA** — Nowatzky et al., Nature Communications 2025
   ([paper](https://www.nature.com/articles/s41467-025-57422-4)). **Local-neighborhood
   GNN** fragmentation simulator. The earlier ~64–65% MassSpecGym retrieval-SOTA
   claim is withdrawn pending a directly verified benchmark source. Its proposed
   CASMI role is an additional forward-prediction score; useful decorrelation
   from ICEBERG/GLACIER must be measured, not assumed. Latent graph embeddings
   are a separate research hypothesis, not a ready-made retrieval interface.
   Open source.7-Nov positive-mode scratch model now passes a600-identity
   engine-proxy confirmation (+.007870 MRR, CI[+.003842,+.012699]); actual
   full-stack transfer scored.472 vs.473 control (API verified8Nov), no gain.
   Head-only followup scored.473 (ref58112206, API verified8Nov), matching
   control at displayed precision. Its fresh scoped proxy check had CI touching
   zero and no NP gain; no measured LB improvement from this fixed-model trial. Full training/exclusion protocol: [FIORA.md](FIORA.md).
2. **GNN molecular embeddings for analog ranking** — MolCLR/GROVER-class pretrained
   molecular GNNs as a similarity space for candidate ranking, replacing/augmenting
   FPNet's 6,930-bit fingerprints. Cheap to evaluate offline (embed pool once,
   rank by cosine); value depends on being decorrelated from fingerprint Tanimoto.
3. **FOAM-style graph-generative de novo** — tail slots only (see table above).
4. Historical context (superseded, do not adopt): **GRAFF-MS** (ICML 2023, GIN over
   formula distributions, [code](https://github.com/murphy17/graff-ms)), **MassFormer**
   (2021 graph transformer), RASSP (subset/formula reduction). All dominated by the
   ICEBERG→GLACIER line; useful only to understand the fragmentation-model family tree.

Positioning vs Track B (STRATEGY.md §5): FIORA-as-rerank is the strongest NEW GNN
channel and slots next to B3 (rerank depth). Useful decorrelation is unmeasured.
The 7-Nov compatibility/scratch pilot is recorded in [FIORA.md](FIORA.md);
larger training needs the revised exclusion design in EXECUTION-PLAN.md.
GNN-embedding ranking is a separate B1/B2-adjacent hypothesis. Earlier scalar
calibration trials are closed; they do not establish another cheap next win.

Enveda's PRISM model (press release, 15 Sep 2026) was trained on more than a billion spectra and is not in the download. Winning methods are to be open-sourced and the hidden test kept as a benchmark.

## Public competition material

- **[PUBLIC-CODE.md](PUBLIC-CODE.md) — 20 Oct scan of public kernels/datasets:**
  the 0.455 medal band is a fork crowd on the flexonafft v80 / E006 recipe
  (two FP rankers + ICEBERG/GLACIER z-rerank + PubChem popularity prior + gated
  rel>150 promotion + ChEBI tail + metric-identity fusion). All assets public.
  Read that before building S1.
- Press: ~400 molecules, ~2,500 spectra, none published; train described as ~2.5 million spectra and ~275,000 molecules, including Enveda-180 (~1.16 million spectra, ~184,330 synthetic molecules). Our file has 1,213 test spectra and 182,941 enveda-180 structures. Use the file.
- [kitopl scoring-key map](https://www.kaggle.com/datasets/kitopl/casmi-2026-scoring-keys-and-contamination-map): metric InChIKey14, tautomer collapses, library overlap. Confirms the 250-structure leak we remeasured.
- [kitopl candidate pool](https://www.kaggle.com/datasets/kitopl/casmi-2026-candidate-pool-fingerprints): COCONUT 2.0 (Sep 2026) plus train structures, deduped on the metric key, Morgan fingerprints packed for offline use. They report a 10 ppm window with median 59 candidates and the true structure inside for 99.6% of `enveda-np-examples`. We have not rebuilt that pool yet.
- Same card: adding PubChem isomers **unfiltered** dropped a public analog ranker's Class-2 MRR from 0.521 to 0.350 (0.337 top-10-only). The public 0.44+ family contradicts this only for **gated, popularity-weighted** PubChem channels (prior weight 0.25, rel>150 promotion, non-pool structures only) — both facts stand; the gate is the difference.
- Offline RDKit wheel used by those notebooks: `casmi26-offline-rdkit-2026033`.

## First implementation order

1. Structure-held-out MRR harness on `enveda-np-examples` (needs the RDKit pin before the number is real).
2. S0 peak-cosine retrieval, spec in [docs/PIPELINE.md](../docs/PIPELINE.md).
3. Submit that notebook. Write `notes/cv_lb.csv`.
4. Analog ranker on the COCONUT+train pool. PubChem isomer padding stays out.

## Ranking-algorithm survey (4 Nov 2026)

Scope: the RANKING layer only — how candidate structures get ordered once a pool
and per-candidate scores exist. Extends the tables above (tool entries there are
not repeated except where the ranking machinery itself is the finding). Format:
name (venue year) — link — takeaway — CASMI applicability.

### A. MS/MS structure-elucidation ranking machinery

- **CSI:FingerID scoring machinery** (PNAS 2015) —
  <https://www.pnas.org/doi/10.1073/pnas.1509788112> — Two-stage ranking:
  SIRIUS scores fragmentation trees per formula, then a probabilistic
  fingerprint (per-bit posterior probabilities, not hard bits) is matched
  against database structures. The per-bit probability weighting is the core
  trick — uncertain bits contribute less to the candidate score.
  → CASMI: our FPNet 6,930-bit features feed LightGBM as raw scores; check
  whether per-bit variance/confidence features (e.g. fpnet_0-vs-fpnet_1
  disagreement) are exposed to the ranker as features rather than only averaged.
- **SIRIUS 6 / COSMIC dataset-level re-ranking** (docs, 2024–2025) —
  <https://v6.docs.sirius-ms.io> — COSMIC re-ranks candidates using joint
  fragments/losses shared between fragmentation trees of DIFFERENT compounds in
  the same dataset, plus a confidence score for "is this identification
  reliable". Confidence gating, not just ordering.
  → CASMI: test is 400 molecules / 1,213 spectra (~3 spectra per molecule) —
  per-molecule consensus over per-spectrum scores (mean/median rank, agreement
  rate) is the same trick; check the engine already aggregates per molecule,
  not per spectrum.
- **MS-FINDER** (Anal Chem 2016) —
  <https://pubs.acs.org/doi/10.1021/acs.analchem.6b00770> — Hand-designed
  additive penalty score: mass error + isotope pattern + nitrogen rule +
  fragment-support (H-rearrangement rules) + neutral losses, summed per
  candidate. Won CASMI 2016 Category 3 (full info) with 76% of challenges.
  → CASMI: a transparent baseline feature set; our engine already has
  formula/fragmentation features (kozykappa dataset) — verify they enter
  ranker_0, not just the window.
- **CFM-ID** (Allen 2013/2015; 4.0 NAR 2022) —
  <https://arxiv.org/abs/1312.0264>,
  <https://academic.oup.com/nar/article/50/W1/W165/6591530> — Ranked candidates
  by the likelihood of the observed spectrum under a learned generative
  fragmentation model — the original "forward simulator as ranker", ancestor of
  ICEBERG/GLACIER z-scoring.
  → CASMI: no new action; confirms likelihood-vs-observed is the right shape
  for simulator features.
- **IOKR + magnitude-preserving ranking** (Brouard, Bioinformatics 2016 /
  2017) — <https://pmc.ncbi.nlm.nih.gov/articles/PMC4908330>,
  <https://aaltodoc.aalto.fi/bitstreams/50b99681-38d5-409b-9ed7-412cc94bd194/download> —
  Kernel regression predicts a molecular fingerprint vector and ranks
  candidates by output-kernel similarity; WON CASMI 2016 Category 2 (MS/MS
  only) ahead of CSI:FingerID. The 2017 follow-up adds a ranking loss that
  preserves score magnitudes, not just order.
  → CASMI: pre-neural proof that "predict fingerprint, rank by similarity +
  learned loss" is the winning shape; magnitude preservation argues for
  keeping raw z-scores as ranker features alongside ranks.
- **CASMI 2016 results** (Schymanski, J Cheminformatics 2017) —
  <https://doi.org/10.1186/s13321-017-0207-1> — 208 challenges; IOKR won
  MS/MS-only, MS-FINDER won full-info; post-contest, COMBINING databases with
   in-silico scores reached ~93% (Blaženović 2017). First controlled evidence
  that fused channels beat any single ranker on this exact task family.
  → CASMI: precedent for the fusion stack; also precedent that metadata/prior
  channels move Categories-2→3-style gains (+10+ points).
- **Spec2Vec** (PLOS Comput Biol 2021) —
  <https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008724> —
  Word2vec over peaks → spectral embeddings; similarity correlates with
  structural similarity better than cosine; scales to big libraries.
  → CASMI: a retrieval channel we do not run; largely superseded for us by
  DreaMS embeddings (same role), so skip unless DreaMS coverage fails.
- **MS2DeepScore** (Huber, J Cheminformatics 2021; v2 2024; cross-ionization
  Nat Commun 2026) — <https://pmc.ncbi.nlm.nih.gov/articles/PMC8556919>,
  <https://www.nature.com/articles/s41467-026-69083-y> — Siamese net trained to
  predict Tanimoto similarity between the SPECTRA's molecules — a learned
  spectral-similarity function usable as a rank feature; 2026 follow-up works
  across ionization modes (directly relevant: timsTOF [M+NH4]+/[M-H2O+H]+
  queries vs [M+H]-centric models).
  → CASMI: cross-ionization-mode similarity is the principled version of the
  N1A adduct-proxy hack; worth a local A/B as one extra z-channel.
- **MS2Query** (de Jonge, Nat Commun 2023) —
  <https://www.nature.com/articles/s41467-023-37446-4> — Closest public
  analogue of our engine: precursor-mass filtering, then a RANDOM-FOREST
  meta-ranker over multiple similarity metrics (Spec2Vec, MS2DeepScore, mass
  error, analog-transfer statistics) to produce one calibrated ranking,
  deliberately returning analogs when no exact match exists.
  → CASMI: validates "learned combination of many weak scores + analog
  fallback" as the architecture; their feature list is a checklist for our
  ranker's feature audit.
- **Fingerprint-prediction ranking audits** (Coley group audit, 2024–2026;
  Heirman reusability 2024) —
  <https://github.com/coleygroup/Audit_ML_MS_analysis>,
  <https://chemrxiv.org/doi/pdf/10.26434/chemrxiv-2024-97r5j> — Reanalysis of
  MIST-style "predict fingerprint → rank candidates by cosine" under realistic
  splits: naive nearest-neighbor and learned methods are much closer than
  headline numbers suggest once splits are honest.
  → CASMI: mirrors our hide-all protocol finding; any local A/B must use the
  B2_AB_HIDE=1 anchor or it will falsely crown the analog channel.
- **GLMR — generative retrieval** (Zhang, AAAI 2026) —
  <https://ojs.aaai.org/index.php/AAAI/article/view/37132>,
  [arXiv:2511.06259](https://arxiv.org/abs/2511.06259) — Generates
   structures conditioned on spectrum and pre-retrieved molecule context, then
   reranks candidates by molecular similarity. The primary abstract reports
   >40% improvement in top1, not a transferable CASMI accuracy figure. Earlier
   notes describing fingerprint-token late interaction are withdrawn.
  → CASMI: a separate architecture/reproduction project. Our FPNet derivative
  generator is not an implementation of this method. Do not infer a CASMI
  gain from its published cross-benchmark relative improvement.
- **ICEBERG 2.0** (bioRxiv May 2025) —
  <https://www.biorxiv.org/content/10.1101/2025.05.28.656653v1> — Retrained
  fragment-level simulator; simulation-based retrieval substantially beats
  nearest-neighbor baselines on MassSpecGym (~18% top-1 in reported settings).
  → CASMI: the public `casmi26-iceberg` runner may be v1; a v2 checkpoint swap
  inside the same z-rerank slot is a drop-in A/B.
- **Conformal molecular retrieval** (Rakhshaninejad, bioRxiv Mar 2026) —
  <https://www.biorxiv.org/content/10.64898/2026.03.12.711424> — Listwise-MLP
  fingerprint retrieval + conformal prediction sets (LAC/APS/RAPS) with
  per-spectrum coverage: top-1 87% in-distribution collapses to ~10% under
  shift with mean true rank 3.7 → >60. Conditional calibration on max-softmax
  was the best subgroup fix.
  → CASMI: a principled version of "confident rows submit 1 candidate, unsure
  rows submit 25"; could size per-molecule list length on the 250-anchor.
- **LLM validate/repair/re-rank** (arXiv Oct 2026; MolPuzzle benchmark, J
  Cheminformatics 2026) — <https://arxiv.org/abs/2610.03066>,
  <https://link.springer.com/article/10.1186/s13321-026-01234-1> — Off-the-shelf
  LLMs fail end-to-end elucidation (MolPuzzle), BUT an LLM asked only to
  validate/repair/re-rank a SHORT candidate list using fragment-ion reasoning
  helps in GC-MS. The field is converging on LLMs-as-rerankers, not generators.
  → CASMI: only a LOCAL model is rules-compliant (hard rule 7: no competition
  data to hosted APIs); high effort, park it.

### B. Learning-to-rank fundamentals, mapped to our ranker

- **RankNet → LambdaRank → LambdaMART** (Burges, MSR-TR-2010-82) —
  <https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/MSR-TR-2010-82.pdf> —
  Pairwise logistic gradients scaled by |ΔNDCG| of swapping the pair, boosted
  over trees. The lambda weighting concentrates learning on pairs whose swap
  moves the head of the list — exactly the MRR@25 region.
  → CASMI: ranker_0 is this; nothing to adopt, but every tuning knob below
  comes from this paper's truncation/gain logic.
- **LightGBM lambdarank knobs** (Ke, NeurIPS 2017; docs) —
  <https://lightgbm.readthedocs.io/en/latest/Parameters.html> —
  `lambdarank_truncation_level` defaults to 30 and `label_gain` to `2^i − 1`;
  training ignores relevance signal beyond the truncation level, and label
  gains are NDCG-exponential by default — both misaligned with MRR@25 if the
  public checkpoints kept defaults.
  → CASMI: set truncation to 25 with binary gains, refit on the hide-all
  anchor; also `rank_xendcg` (there are 2024+ reports `label_gain` silently
  affects it too). Cheap, unmeasured locally.
- **ListNet / ListMLE** (Cao ICML 2007; Xia ICML 2008) —
  <https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2007-40.pdf>,
  <https://icml.cc/Conferences/2008/papers/167.pdf> — Listwise softmax losses:
  cross-entropy on top-one probabilities (ListNet) vs Plackett-Luce likelihood
  of the full ground-truth permutation (ListMLE); Chen (NIPS 2010) proved
  ListMLE's loss upper-bounds 1−NDCG and 1−MAP.
  → CASMI: the listwise alternative if we ever replace/augment the LightGBM
  ranker with a neural head over FPNet features; Plackett-Luce over the
  ~60-candidate window optimizes the whole ordering, not pair swaps.
- **YouTube DNN two-stage** (Covington, RecSys 2016) —
  <https://research.google.com/pubs/archive/45530.pdf> — Candidate generation
  as extreme-multiclass softmax over the corpus + a separate ranking network;
  the canonical statement that stage-1 optimizes recall, stage-2 optimizes
  order, and they are different losses.
  → CASMI: our ppm-window + dot-product stage is stage-1 (recall), ranker_0 is
  stage-2; evaluate stage-1 by recall-of-truth@window, never by MRR.
- **logQ / sampled-softmax correction** (Yi, RecSys 2019; revisit
  arXiv:2507.09331 2025) —
  <https://dl.acm.org/doi/pdf/10.1145/3298689.3346996> — With in-batch or
  sampled negatives, popular items are over-penalized; subtract log of the
  sampling probability from each negative's logit. 2025 analysis shows failure
  modes of naive logQ at very large corpus.
  → CASMI: our training spectra are popularity-weighted (Enveda-180 dominates;
  library structures have very unequal spectrum counts) — a logQ-style
  reweighting of ranker training rows by per-structure spectrum count is the
  direct translation.
- **Unbiased LTR / IPS** (Joachims, WSDM 2017) —
  <https://arxiv.org/abs/1608.04468> — Counterfactual inverse-propensity
  correction for position/selection bias in feedback used as training labels;
  the formal framework for "the data oversamples what is already common".
  → CASMI: same diagnosis as logQ at the label level: high-SID structures are
  both more likely truth AND more oversampled; when refitting fusion weights,
  check the popularity prior is not just re-learning the sampling bias.
- **Rank calibration** (Yan KDD 2022; Kweon AAAI 2022; MLPlatt arXiv 2601.08345) —
  <https://research.google/pubs/scale-calibration-of-deep-ranking-models>,
  <https://ojs.aaai.org/index.php/AAAI/article/download/20326/20085>,
  <https://arxiv.org/html/2601.08345v1> — Post-hoc Platt/isotonic/Gaussian
  calibration of ranker scores so a score maps to a true probability of
  relevance; needed whenever downstream logic THRESHOLDS scores (gates,
  promotion rules, list-length choice).
  → CASMI: our rel>150 promotion, mu=0.15 prior, and z-weights are hand-set
  thresholds on uncalibrated scores; calibrating the fused score on the
  hide-all anchor first would make those gates principled.

### C. Score fusion / ensemble ranking (what the z-score stack sits on)

- **CombSUM / CombMNZ** (Fox & Shaw, TREC-2 1994) —
  <https://trec.nist.gov/pubs/trec2/papers/txt/23.txt> — Sum of normalized
  scores, optionally × number of systems that retrieved the item (CombMNZ);
  CombMNZ rewards agreement and was the strongest classical baseline.
  → CASMI: metric-identity fusion ("one vote per metric key per engine") is
  CombMNZ with rank-based votes; nothing new to do, but the MNZ multiplier is
  a tunable we have not swept.
- **Z-score fusion + the overlap principle** (Lee, SIGIR 1997) —
  <https://dl.acm.org/doi/10.1145/258525.258587> — Z-normalize scores before
  combining; fusion helps exactly when systems retrieve SIMILAR relevant
  documents but DIFFERENT non-relevant ones.
  → CASMI: the 0.5/0.5/1.0 z-weights inherit this assumption; measure
  ICEBERG-vs-GLACIER relevant/non-relevant overlap on the anchor — if the two
  simulators err identically, down-weight the second one.
- **Borda-fuse / Bayes-fuse** (Aslam & Montague, SIGIR 2001) —
  <https://www.khoury.northeastern.edu/home/vip/teach/IRcourse/1_retrieval_models/other_notes/AslamMo01.ps.pdf> —
  Rank-only voting (Borda positional points) and a Bayesian variant need NO
  score normalization at all and still beat the best input system.
  → CASMI: rank-only fusion is immune to GLACIER/ICEBERG score-scale breaks
  under adduct proxies — a robustness fallback if rerun-time score
  distributions shift.
- **Condorcet fusion** (Montague & Aslam, SIGIR 2002) —
  <https://www.ccs.neu.edu/home/jaa/CSG339.06F/resources/condorcet.pdf> —
  Pairwise-majority voting over the candidate set; beat Borda and rivaled
  CombMNZ on TREC (Kemeny-style aggregation, cf. Dwork et al. 2001).
  → CASMI: a candidate for fusing the two FPNet rankers (BIO vs AFIX) whose
  scores are not on one scale; rank-pairwise majority needs no calibration.
- **Reciprocal Rank Fusion** (Cormack, SIGIR 2009) —
  <https://dl.acm.org/doi/10.1145/1571941.1572114> — sum of 1/(60+rank) across
  systems; beat Condorcet, CombMNZ, and every individual learned ranker on
  TREC, with no tuning or score access. Public recipe already RRF-fuses
  engines.
  → CASMI: the untapped part is the k=60 constant (controls head-vs-tail
  sharpness) and WEIGHTED RRF per channel — pure offline math on frozen
  evidence parquet, zero slots to A/B.
- **Supervised rank aggregation** (Volkovs & Zemel, WSDM 2012) —
  <https://dl.acm.org/doi/pdf/10.1145/2396761.2396868> — Learn the aggregation
  itself (stacking over ranker outputs/preferences) instead of fixed fusion
  rules; consensus ranking as a supervised problem.
  → CASMI: this is the principled version of "fit fusion weights on the
  250-anchor" — a tiny logistic/LambdaMART over per-channel rank features,
  fitted under the hide-all protocol.

### D. Two-stage candidate-generation-then-rerank lessons

- **Cascade ranking for operational search** (Liu, KDD 2017) —
  <https://dl.acm.org/doi/10.1145/3097983.3098011> — Alibaba's multi-stage
  funnel: each stage buys recall for the next with cheap models; accuracy is
  bounded by the recall of every upstream stage, so stage capacity is
  allocated where the recall curve is steepest.
  → CASMI: our 40–60 candidate window (recall stage) bounds everything the
  rankers can do; measure truth-in-window rate per molecule first — a window
  widening is free MRR if truth is being cut at stage 1.
- **Embedding-based retrieval, hard negatives** (Huang, KDD 2020) —
  <https://arxiv.org/abs/2006.11632> — Facebook search retrieval: training on
  hard negatives (high-ranked non-clicked) improves recall, but ALL-hard
  training cut recall ~55%; ~1:100 hard:random mix worked. Margin structure
  between positives and hard negatives is what generalizes.
  → CASMI: for any future FPNet/ranker training, mine hard negatives from the
  same formula/isomer window (not random pool samples); the public checkpoints
  were likely trained on random negatives — an easy decorrelated retrain.
- **Recall ceiling of rerankers** (arXiv 2609.27953, 2026; Stochastic
  Retrieval-Conditioned Reranking, SIGIR) —
  <https://arxiv.org/html/2609.27953v1>,
  <https://maroo.cs.umass.edu/getpdf.php?id=1452> — Formalizes that in
  cascade systems the retrieval stage's recall is the binding constraint:
  better rerankers saturate once stage-1 recall caps; stochastic
  retrieval-conditioned analysis gives when adding rerank capacity beats
  adding recall.
  → CASMI: our GLACIER coverage extension (N1A proxies) is a RECALL move, the
  z-rerank is a PRECISION move — the theory says do recall first while
  truth-in-window < ~95%.

### E. Popularity / reference-count priors in chemical ID

- **NP-likeness score** (Ertl, JCIM 2008; open reimpl Jayaseelan 2012) —
  <https://pubs.acs.org/jcisd8/article/48/1/68/1216281>,
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC3436723> — Bayesian atom-environment
  score of "how NP-like is this structure", independent of any spectral
  library; open-source implementation exists.
  → CASMI: a per-candidate feature for pool structures that have NO PubChem
  SID/PMID signal (COCONUT-only structures) — complements, not duplicates, the
  popularity prior; one column, cheap.
- **LOTUS occurrence data** (Rutz, eLife 2022) —
  <https://pmc.ncbi.nlm.nih.gov/articles/PMC9135406> — Open CC0 structure–
  organism occurrence pairs with per-structure reference counts; the natural-
  products analogue of PubChem SIDs/PMIDs.
  → CASMI: already measured locally (lotus channel added nothing on the
  anchor) — logged here so nobody re-derives it; the reference-count FORMAT is
  still useful if pool v3 adds new catalogues.
- **NP scores from LOTUS** (Menke, 2021) —
  <https://www.sciencedirect.com/science/article/pii/S2001037021003226> —
  Fragment-based and neural NP-likeness scores computed FROM LOTUS; benchmark
  of which score best separates NPs from synthetics.
  → CASMI: if the Ertl score looks weak on our pool, this is the stronger
  modern replacement; same one-column cost.
- **MSNovelist database prior** (Stravs, Nat Methods 2022) —
  <https://www.nature.com/articles/s41592-022-01486-3> — Database-retrieval
  mode ranks candidates by fingerprint score MULTIPLIED BY a database prior;
  25% rank-1 de novo, 45% retrieved. The published precedent that a structure
  prior and a spectral score are combined multiplicatively, not additively.
  → CASMI: our popularity prior is additive (mu=0.15 in score space); an
  A/B of multiplicative log-space combination is one line and untested.

### Gaps we are not exploiting

- **Per-molecule multi-spectrum consensus** (1,213 spectra → 400 molecules):
  aggregate per-spectrum ranks/scores per molecule (COSMIC-style joint
  evidence) before fusion. Effort: hours, pure post-processing of engine
  output; unmeasured.
- **Lambdarank configuration audit**: truncation level (default 30 ≠ 25),
  label gains (default 2^i−1 ≠ binary MRR), possibly `rank_xendcg` — refit
  ranker_0 on the hide-all anchor. Effort: one local training run.
- **Weighted/tuned RRF and MNZ multipliers** over the frozen evidence parquet
  (k=60 constant, per-channel weights, Condorcet for BIO-vs-AFIX) — no slots,
  offline math on 250-anchor. Effort: a day.
- **Truth-in-window recall measurement** per molecule (stage-1 bound) before
  any further rerank tuning; widen window / N1A coverage where truth is cut.
  Effort: hours, diagnostic.
- **Calibrated gates**: Platt/isotonic calibration of the fused score on the
  hide-all anchor, then re-derive rel>150 promotion and mu=0.15 as quantile
  rules; conformal-style per-molecule list-length choice (Rakhshaninejad).
  Effort: 1–2 days.
- **NP-likeness feature** (Ertl/Jayaseelan open implementation) for pool
  structures without PubChem popularity signal. Effort: hours.
- **Multiplicative prior combination** (MSNovelist shape) vs additive mu=0.15.
  Effort: one A/B line.
- **Hard-negative retraining of a fingerprint ranker** (same-formula/isomer
  negatives, ~1:100 hard:random mix, logQ row reweighting for spectrum-count
  imbalance). Effort: one GPU-weekend on the 4070 Ti; decorrelates from public
  checkpoints trained on random negatives.
