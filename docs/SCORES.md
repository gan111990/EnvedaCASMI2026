# Scores

Read from the Kaggle submissions API on 17 Dec 2026, team Ravi Kumar (`ravi11dec1990`). The private leaderboard is the final standing. The full row list is `notes/private_scores.csv`. The public-only log written during the competition is `notes/cv_lb.csv`.

Final place: **private rank 711 / 7,276 at 0.374**, down 306 places from **public rank 405 at 0.535**.

## The two files that define the saved notebook

| Submission | What it is | Public | Private |
| --- | --- | --- | --- |
| 59853325 | Published 12-model tail on the rank-3 stack. This is the notebook we kept and published. | 0.535 | 0.374 |
| 59757095 | Rank-3 catalogue rescue. The control inside that notebook. | 0.534 | 0.368 |

Every later expert variant we scored finished at or below 0.368 private, including the selective KEEP1 run at public 0.532 / private 0.368 (submission 59850354). The tail file is the best private score in the account, and the best public score as well.

## Why 0.535 and 0.374 can both be true

The public test is about 125 molecules. The private test is the other ~69%. Teams who stacked public notebooks and kept changes that ticked the public score upward moved together. Second place measured that pattern on their own runs: fusions with the original public stack landed between 0.36 and 0.45 private, including a 0.569 public file that scored 0.427 private. Our 0.535 file landed at 0.374, inside that band.

The same account's earlier engine runs moved less between boards (public 0.332 / private 0.312; public 0.317 / private 0.294) and finished well below the tail on the private board. Among the files we actually submitted, the tail remains the one to keep.

## Prize line, for scale

Private top five, 17 Dec 2026:

| Place | Team | Private |
| --- | --- | --- |
| 1 | MarvinTMB | 0.509 |
| 2 | Ignis in Specu | 0.486 |
| 3 | Camaro | 0.473 |
| 4 | Jensen's mole(cule)s | 0.465 |
| 5 | Shehab Alshehabi | 0.463 |

Notes on those solutions, and whether a notebook is public, are in [TOP5-WRITEUPS.md](TOP5-WRITEUPS.md).
