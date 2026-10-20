# Execution plan — 6 Oct to 14 Dec 2026

Date: 6 Oct 2026. No model has been submitted yet. Public notebook cards sit near **0.33** MRR for analog rankers and near **0.17** for plain retrieval. Those are the two numbers this plan has to beat, in that order.

Entry deadline **7 Dec 2026**. Final **14 Dec 2026**. Five submissions a day, so local validation is the default and Kaggle is the confirmation.

## Decisions locked with the scaffold

| Item | Decision |
| --- | --- |
| S0 | Peak-cosine retrieval, spec in [PIPELINE.md](PIPELINE.md) |
| S1 | Analog ranker on COCONUT + train structures. No PubChem isomer padding |
| S2 | Fingerprint ranker, started only after S1 has a public LB |
| Holdout | The 250 `enveda-np-examples` structures, removed from every library |
| Metric | RDKit 2026.03.3 InChIKey14. Shipped `inchikey14` is debug-only |
| Submission log | `notes/cv_lb.csv` with `runtime_s` |
| Notebook | Internet off. Train and index locally. The kernel only ranks |
| Data | Stays on this SSD. Seagate is reserved for a large fingerprint catalogue |

## Phase gates

| Phase | Dates | Work | Gate |
| --- | --- | --- | --- |
| 0 Scaffold | 6–8 Oct | Docs, validator, profile. Done for the files. | `smoke_local.py` and `validate_submission.py` pass |
| 1 Keys | 8–12 Oct | **Done 20 Oct.** 277,566 structures → 274,195 metric keys (3,371 tautomer collapses, 0 parse failures). Holdout = 250 keys. Leak check CLEAN | Exact match of a held-out spectrum against the index is empty |
| 2 S0 | 13–24 Oct | Index built 20 Oct (blockA 1,154,901 rows / blockB 1,337,293 rows, 1.6 GB). Holdout eval + `kaggle-submit-s0.ipynb` + local submission.csv done. Remaining: pack push + first scored submit | Public LB exists. Known-NP slice is not ~0 (cross-mode MRR 0.9133, top1 0.860) |
| 3 S1 | 25 Oct–16 Nov | COCONUT pool, shifted 10 ppm, analog rank, tautomer dedup | Holdout MRR above S0, then submit |
| 4 S2 | 17 Nov–30 Nov | MIST-style fingerprint ranker on the same pool | Beats S1 on molecules S1 misses, or stop |
| 5 Entry freeze | 1–7 Dec | Ensembles and a fast fallback notebook. No new family | A legal kernel is submitted before 7 Dec |
| 6 Final | 8–14 Dec | Pick the two kernels. Runtime measured on the full 400 | Final 14 Dec |

## Status 20 Oct 2026

- Measured S0 holdout: **cross-mode MRR 0.9133 / top1 0.860** (structure findable in
  public libraries, wrong instrument), **strict-mode MRR 0.0000 with leak check CLEAN**
  (novel-molecule proxy; S1's target). `weights/s0/holdout_eval.json`.
- **Leaderboard moved past the 6-Oct reference bands** (`notes/lb/distribution_2026-10-20.json`):
  3,635 teams, top 0.495, median 0.352, gold 0.454 / silver 0.445 / bronze 0.438.
  The "~0.33 analog ranker" band is now the median; medal needs ~0.44+. Fat tie bands at
  0.451–0.456 (public-fork crowd, RSNA pattern). Skim `/media/ganga/Kaggle/kaggle_skill.md`
  §2 before S1: the claim-testing ladder applies to the ~0.44+ public kernels.
- venv built (`rdkit==2026.3.3` = PyPI normalization of the 2026.03.3 pin).

## Risk register

| Risk | Mitigation |
| --- | --- |
| Holdout MRR looks strong because the 250 structures remain in GNPS | Leak check in Phase 1 is a gate, not a note |
| Local `inchikey14` MRR disagrees with the leaderboard | Switch the harness to the metric key before a second family |
| 10 ppm window is full of isomers and the true molecule is at rank 80 | Shift by +1.5 ppm first. Rank by analog similarity, not by mass error alone |
| PubChem "just in case" | Leave it out. The public ablation went the wrong way |
| Notebook timeout | S0-only fallback notebook kept submittable from Phase 2 onward |
| De novo paper claims (28% top-1) | Not a schedule item. Revisit only if S2's pool recall is the bottleneck |
| Rules hour-cap or external-data wording we have not re-read | Open the Rules tab before Phase 2's first submit |

## Score accounting

| Config | Target |
| --- | --- |
| S0 retrieval | at least the public plain-retrieval band (~0.17) if the test contains library molecules |
| S1 analog ranker | pass the public ~0.33 cards on the leaderboard, with a higher holdout |
| S1 + S2 | only if the two families miss different holdout molecules |

There is no efficiency prize in the API payload (unlike RSNA). Runtime still matters because a kernels-only notebook that does not finish writes no score.
