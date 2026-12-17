# Data location

Code and tables: `/media/ganga/Kaggle/EnvedaCASMI2026-MoleculeIDFromMassSpectra`

Override: `export CASMI_DATA_DIR=/other/mount/casmi/extracted`

| Path | Contents |
| --- | --- |
| `data/enveda-CASMI26-molecule-id-mass-spectra.zip` | Official download, 2.9 GB, dated 15 Sep 2026 |
| `data/extracted/train.parquet` | 2,539,608 spectra, 2.9 GB |
| `data/extracted/test.parquet` | 1,213 spectra, 400 molecules |
| `data/extracted/sample_submission.csv` | 400 rows of `CCO` placeholders |

The Seagate HDD is free for a later candidate catalogue. The competition tables themselves do not need it. Weights stay under `weights/`.

Measured 6 Oct 2026 with peak arrays left unread.

## Train

| Fact | Value |
| --- | --- |
| Spectra | 2,539,608 |
| Structures (`inchikey14`) | 275,810 |
| Formulas | 51,291 |
| Spectra per structure | median 6, max 1,468 |
| Peaks per spectrum | median 42, p75 164, max 73,318 |
| Ion mode | 1,899,640 positive, 639,968 negative |
| Precursor m/z | median 350.1; a few rows are garbage (max > 2e6) |

Eleven `ingest_lib` values:

| Library | Spectra | Structures | Instruments |
| --- | ---: | ---: | --- |
| enveda-180 | 1,153,785 | 182,941 | timsTOF only |
| pluskal_ms2 | 527,581 | 46,821 | 1 instrument string |
| riken | 347,171 | 15,892 | 52 |
| gnps | 220,849 | 45,750 | 36 |
| massbank | 101,727 | 9,180 | 20 |
| mona | 92,416 | 11,681 | 45 |
| spectraverse | 50,933 | 9,631 | 4 |
| msdial | 40,765 | 9,127 | 34 |
| drug_plus | 2,545 | 2,539 | 1 |
| enveda-np-examples | 1,184 | 250 | timsTOF only |
| masaryk | 652 | 416 | 3 |

The only timsTOF rows in train are `enveda-180` plus `enveda-np-examples` (1,154,969 spectra, 183,191 structures). Test is 100% timsTOF. Orbitrap and QTOF libraries are a chemistry channel, not an instrument match.

`enveda-180` precursor m/z sits between 235 and 999 (median 347). `enveda-np-examples` spans 132–1154 (median 388). Test precursors are tighter: 245–460, median 329.

Signed `precursor_error_ppm` median is **+0.98** on enveda-180 and **+1.54** on enveda-np-examples. The raw mean is useless: a handful of rows reach 1e8 ppm. Use the median and a clipped window.

All 250 `enveda-np-examples` structures also appear in other libraries, across **55,599** spectra (RIKEN 246, GNPS 233, MoNA 231, MS-DIAL 227, pluskal 224, MassBank 208, drug_plus 145, Masaryk 53). They do not appear in enveda-180 or spectraverse. A holdout that only drops `ingest_lib == enveda-np-examples` leaves the answers in the index.

## Test

| Fact | Value |
| --- | --- |
| Molecules | 400 (`molecule_id`, 8 characters) |
| Spectra | 1,213 |
| Spectra per molecule | min 1, median 3, max 9 |
| Instrument | timsTOF, every row |
| Ion mode | 987 positive, 226 negative; 97 molecules have both |
| Adducts per molecule | 292 have one, 103 have two, 5 have three |
| Adducts | `[M+H]+` 959, `[M-H]-` 193, `[M+CH2O2-H]-` 31, `[M+Na]+` 22, `[M+NH4]+` 4, `[M+K]+` 2, `[M+Cl]-` 2 |
| Collision energy | 20 / 40 / 60 eV, the merged `20,40,60`, and the negative-mode sign flips |

Test columns stop at the spectrum. There is no SMILES, formula, InChIKey, or library tag. Several spectra of one `molecule_id` must be fused before a single ranked list is written.

`sample_submission.csv` has the right 400 ids and 25 copies of `CCO`. It is a format stub, not a baseline.
