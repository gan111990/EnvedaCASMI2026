# FIORA compatibility and engineering pilot — 7 Nov 2026

**Next branch, 8 Nov:** DreaMS compatibility/export and a small supervised-head
engineering pilot are complete; see [DREAMS.md](DREAMS.md). No ranking gain or
new submission. The FIORA transfer outcome below remains unchanged.

**Head-only result COMPLETE — API verified8Nov09:38:15 UTC:**
`casmi26-fiora-head-only-025` **v1**, ref **58112206**, public **0.473**.
Matches the **0.473** refresh v2 control at displayed precision; +0.001 versus
full-FIORA0.472 (ref58099256). No measured improvement over the control.
Retain **refresh v2 /0.473**, top25 neural scope and tail weight0.75.
The head-only ablation recovers the displayed loss when tail reordering is
removed, supporting preservation of the existing tail order; aggregate scores
do not identify affected hidden queries or establish statistical significance.

The fixed0.25 FIORA transfer trial is closed: component/proxy gains did not
establish a leaderboard improvement. Fresh200 strict gate had failed (CI
[0,+.0075], NP0); all200 remain OPENED. T4/control/local parity and valid400-row
checks passed before the one submission. API total_bytes567505; hidden runtime
and private score unavailable. Do not resubmit v1 or full-FIORAv3. No new
training or scoring submission initiated by this result update.

**API result verified — 8 Nov 2026, 02:02 UTC:** FIORA v3 ref **58099256**
is **COMPLETE, public0.472**, down **0.001** versus the **0.473** control.
The listing records567505 bytes; hidden runtime is not exposed. The fixed positive-only,
same-formula weight0.25 transfer did not improve the full scored pipeline.
Retain **refresh v2 / 0.473**, top25 neural scope and final-tail weight0.75.
Do not resubmit FIORA v3. Hidden runtime remains unknown.

The engine-only component confirmation gain (+0.007870) did not transfer to
the scored stack. Exact local/T4 parity establishes implementation consistency,
not ranking benefit. The cause of the regression is not established; the
reported drop alone does not identify affected queries or statistical significance.

**Diagnosis and new exploratory submission authorized8Nov.**
`scripts/fiora_diagnosis.py`:1000 opened identities /2198 cases after excluding
150 identities with FIORA training-scaffold overlap. FPNet/dual-neural holdout
checkpoints audited; no FIORA training-key overlap. Zero scoring failures.
Late-neural source functions run on the smaller engine candidate stack: this
still omits physical/second-engine/PubChem/outsider stages, and the public
ranker's overlap is unknown. It is not complete scored-stack CV.

Fixed0.25 full fusion: macroMRR.485409->.486555 (+.001146), descriptive95%
CI[-.000203,+.002595]; NP+.000124/synthetic+.001746. Head-only+.001000,
CI[-.000333,+.002417], NP0/synthetic+.001587,6 fixes/2 breaks. Tail-only
+.000229. The prior engine-only+.007870 was not evidence of that same gain
on the later stack; this diagnostic does not reveal the hidden regression's
specific cause.

A matched-stage check on the same identities/candidate sets gives full-overlay
+.000998 before late-neural ranking versus+.001146 after it (one case excluded
because the incumbent formula changed). This does not support blaming the late
neural layer for the LB regression. NP-proxy supported-view coverage is337/933
cases (36.1%; hidden-full136/370). Forced-pool-absent NP truth-in-list is only
5.7%; fixed-membership FIORA cannot address the other misses. These are proxy
facts, not hidden-test coverage estimates. Visible test metadata has349/400
supported molecules (87.25%), so proxy NP coverage is not representative of even
the visible test. No visible labels or hidden input outcomes were available.
Coverage and matched-stage receipts are saved with the diagnostic.

Frozen followup: move only FIORA's proposed leader to the front, preserving
all other original relative order, same model/weight. Exact portable policy
parity passes2185 nonempty development cases and branch/no-op contracts.
Fresh scoped confirmation reserved200 identities (30NP/170synthetic), outside
all registered opened/training keys/scaffolds and both neural training/selection
sets, FPNet held. The public-library availability filter leaves only39 NP
identities before reservation; metadata-only counts without it overstate supply.
This limited panel has low NP power. CPU generation completed415 cases;
414 nonempty, one neural preprocessing fallback retained. Both held checkpoint
and source hashes plus all registered key/scaffold exclusions rechecked.
Fresh frozen head-only confirmation: **.473396->.476729, delta+.003333**,
CI[0,+.007500], NP0/synthetic+.003922,3 identities up/0down,0 scoring errors.
Strict gate FAILS (lower bound not>0 and no NP gain). All200 are now OPENED
and registered. Do not retune this policy or treat them as fresh again.
Regime audit:200 hidden_full,200 generated_single,15 known_other_source
controls. The last intentionally unhides foreign-library truth spectra and
is not whole-identity library exclusion. Excluding those controls gives
+.002500 on the same200 identities (NP0); this descriptive sensitivity does
not change the frozen gate or policy. Receipt: regime_sensitivity.json.

User requested a new submission; proceeding as a disclosed exploratory A/B,
not a confirmed gain. Comparing this head-only arm with the0.473 control and
0.472 full-FIORA arm also tests whether removing tail reordering changes the
returned score. This is an ablation, not a hidden-query root-cause claim;
leader/tail interactions and displayed score precision limit interpretation. New private kernel **casmi26-fiora-head-only-025 v1**
**COMPLETE and submitted once8Nov02:40:35 UTC, ref58112206**. Initial API check02:40:46UTC was PENDING; final API check09:38:15UTC
returned COMPLETE/public0.473, matching control at displayed precision. All400 rows validate; both neural
models ran with0 input failures. FIORA11 active queries/10 full-proposal tail
reorders/0heads/0failures. Head-only restriction discards those10 tail changes,
so this smoke output exactly equals the original.473 control (SHA256
8eee78e5393a31490958b04257429bfff942fa4d8b3da81a847e50718d7c8b7b).
The head-change branch passes the forced contract, and fresh proxy inference
already exercised real head moves; the commit's natural no-op is not hidden
accuracy evidence. Local CPU recomputation exactly reproduces T4 proposal
and final CSV. T4 new-layer elapsed43.71s;8x25 stress12.19s, projection609.41s
per400x25, neither is hidden runtime. Existing aged dataset reused, no upload
or new training. Receipt/ledger saved. Do not submit v1 again. Original.473
remains control. Result read:0.473, no measured gain; retain original control. Assets:
b2_run/fiora_diagnosis, fiora_followup, fiora_head_submission.

Submitted once 7 Nov16:57:02 UTC after COMPLETE T4 commit, parity and dataset-age
checks. V2 was canceled and never submitted. The API receipt now records
COMPLETE/public0.472; the earlier user_reported_result.json retains the initial
user report in assets/b2_run/fiora_submission/.

## Integration and scoring execution — 7 Nov

User explicitly requested integration and submission. Portable
`scripts/fiora_runtime.py` runs after the scored.473 refresh v2 final list;
original recipe code, original final tail.75, models/pools/priors unchanged.
Dedicated builder `scripts/build_fiora_kernel.py`; private kernel
`ravi11dec1990/casmi26-fiora-positive-025`. Full write-up is its first markdown
cell; separate submission-message.txt states the transfer hypothesis.

Local parity passes: portable/reference score max difference4.49e-8 on8 query
groups; CPU/GPU7.41e-8 with identical order. Weight0 exactly reproduces the
actual400-row pipeline CSV. Weight.25 scores11 active molecules in the saved
12-query smoke output, reorders10 tails,0 leaders,0 failures; membership fixed.
The isolated offline pack produces byte-identical output. Local8x25-candidate
stress takes3.07s, projects153s per400 full25-candidate groups; not T4 timing.
Training reconstruction from opaque official-row IDs reproduces all20,235
spectra exactly. No spectra/SMILES are packaged in the training manifest.

Kaggle API rejected the embedded pack because kernel source must be under1MB.
Moved the validated2.56MB pack to private dataset
`ravi11dec1990/casmi26-fiora-positive-v1` version1. All69 expanded files verified,
READY observed2026-11-07 15:56:50 UTC; minimum scoring time16:56:51 UTC.
Notebook is680KB, keeps all8 existing datasets plus this private pack, verifies
its file hashes, and installs only supplied pure-Python wheels offline into
an isolated vendor directory. The new dataset must age>=1h before submission.

Free commit v1 accepted. Guard-only v2 accepted after resolving the kernel's
numeric ID143260475 following a transient update-save error. V2 requires zero
failures in the visible commit, while hidden per-molecule errors preserve that
molecule's full baseline and do not prevent other completed answers being saved.
The model, weight and scoring rule stay fixed. User canceled queued v2 and
explicitly requested v3. **Identical scoring source re-pushed as v3; v3 is the
intended submission.** Dataset age clock remains unchanged.
Operations script `scripts/fiora_submission.py` pins v3, verifies COMPLETE,
terminal marker, reports, exact no-op and membership, requires local/T4 CSV
parity and dataset age, then submits once with intent/receipt duplicate guards.
No scoring slot spent at this point. Receipts `assets/b2_run/fiora_submission/`.

**V3 COMPLETE and verified16:43 UTC.** Both original neural models ran, zero
neural input failures. FIORA scores11 active smoke molecules, reorders10 tails,
0 leaders,0 failures. T4 elapsed36.23s;8x25-candidate stress9.97s, projection
498.45s per400x25 (new layer only, not full hidden-runtime measurement).
Downloaded400-row CSV validates; actual pre-FIORA CSV exactly matches saved
.473 control, and local inference on those T4 inputs exactly reproduces the
final CSV (SHA2569a7c61d9a81762b5b165a52664e9484a5cb198ce77f3dc6092b9fe47a24f9a23).
`commit_verified.json` and `kaggle_parity.json` retain receipts. All pre-submit
checks pass; authorized one-shot submit waits for16:56:51 UTC age gate.

## Larger training execution — 7 Nov

User authorized substantive training after the engineering smoke. Runner
`scripts/fiora_train.py`, artifacts `assets/b2_run/fiora_train_v1/`.
Frozen `design.json`, identity/view manifests and source hashes precede fitting.
Train =8,000 tims synthetic +2,000 public-NP-proxy identities. Development
=100+100 previously OPENED identities. Confirmation =300+300 fresh identities,
also outside all previously opened keys/scaffolds. Every evaluation query is
FPNet-held, but neural v1/long exclusion is NOT required for this component
benchmark; their training overlap is possible. Thus this is not full-stack CV.
Public ranker overlap remains unknown. Reservations are recorded separately in
validation_usage.json; confirmation spectra are not materialized for training.

Metric identities and scaffold groups separate all three splits. NP250 scaffold
groups are excluded from training. The pinned metric map found74 eligible
single-energy spectra across5 source IDs disagreeing with the pool table's
single-key lookup; all10 affected keys and their scaffold groups are quarantined
(`identity_conflicts.json`). Raw `inchikey14` never determines the split label.

20,235 train/development spectra, up to2 endpoint CE views per identity. Only
positive[M+H]+, single-energy0..100eV; stable top512 peaks, precursor+2 ceiling,
strict20ppm fragment labels without upstream .01Da floor. Explicit instrument
categories timsTOF/Orbitrap/other, rather than relabeling timsTOF as HCD. Public
non-tims spectra of tims identities do not become NP-proxy queries. Training
mass150..650Da; evaluation230..460Da. No released checkpoint warm-start.

Model:4 graph layers, hidden/embedding96, dense128x2, no layer stacking;
AdamW lr.0002, decay.00001, batch32, gradient clip5. Up to30epochs, patience6,
minimum identity-macro development graphwise KL selects the checkpoint.
Each training identity has equal total weight over its retained views. Graph
failures/no finite labels are counted, never silently removed from later
ranking denominators. Cache shards and optimizer/RNG checkpoints are resumable.

After training, evaluate spectral discrimination and matched engine-only
development ranking, keeping confirmation unopened. Freeze any integration
before its one confirmation use; require positive NP change, nonnegative
synthetic change, and paired identity-bootstrap lower95>0. Deployment must
separately establish full-stack parity/runtime. Training alone does not justify
a Kaggle scoring slot.

**Training COMPLETE:**30epochs,554.4s fitting time. Best epoch29, development
identity-macro KL1.003689 (epoch1:1.627925); NP1.148718, synthetic.864462.
19,493 training spectra from9,919 retained identities;373 development spectra
from196 identities have finite labels. Out of20,235 total spectra,338 had no
finite labels,21 hit explicit zero-division matching errors,10 had no valid
peaks; all failures are recorded. Ranking retains all200 development identities.
`best_state.pt`, `best_params.json`, `last.pt`, `history.json`, selection and
completion receipts preserve weights, optimizer/RNG and progress. Checkpoint
SHA256 `cfbdee59c95ed18dcebc47f8fd9c5bef001c241bd3fb39cf32e16454379379b9`.

**Development ranking:** `scripts/fiora_rank.py`, fixed engine+pop top25,
FPNet fold0,557,203 reference spectra excluded (all held/NP aliases).
Only candidates sharing the incumbent's formula compete for their existing
positions; fusion=-log(original position)+weight*z(mean FIORA sqrt cosine).
Grid0/.05/.1/.25/.5/1 frozen before evaluation, all200 identities retained.
Strict20ppm one-to-one peak matching, unmatched norms retained, duplicate
predicted masses summed. No candidate scoring failures. Weight.25 selected:
MRR.921260->.922349,delta+.001089,5up/2down; NP+.000512,synthetic+.001667.
Stronger weights.5/1 lose. This is opened development on a smaller, in-pool
engine proxy, not a hidden-test estimate or independent full-stack score.

Frozen checkpoint/weight.25 then passed to the single600-identity confirmation
(`scripts/fiora_confirmation.py`). All600 identities are now OPENED and recorded
in validation_usage.json;1,194 single-energy confirmation spectra materialized
only after the frozen selection. New experiments must exclude this population
from fresh confirmation, along with the10,200 training/opened-dev identities.

**Confirmation PASSED:**600 identities, frozen weight.25 and epoch29 model.
MRR.939657825->.947527933, delta **+.007870108**; paired identity-bootstrap
95% **[+.003842248,+.012699307]**. NP-proxy delta+.011406883,
synthetic+.004333333;20 identities improve,1 worsens.6 leaders corrected,
0 correct leaders broken. All600 retained,0 candidate scoring fallbacks or
input errors. `confirmation_gate.json` and `confirmation_per_query.csv` are
the authoritative result. No extra weights were evaluated on confirmation.

This passes the predeclared component gate, not full .473-pipeline CV. The
engine-only lists are much easier than the hidden competition mix; do not
compare their .948 absolute MRR with .473 LB. Public candidate-ranker overlap
is unknown, and neither full-refit neural model participates in this A/B.
No Kaggle push or scoring slot used. Actual scored best remains.473.

**Historical next step (completed):** integrate a portable positive-mode FIORA scorer after the scored
refresh v2 final candidate list, retaining same-formula competition and fixed
weight.25, with exact weight0 no-op and supported-input guards. Verify actual
recipe feature/order parity, candidate membership, metric identity, CPU/GPU
and local/offline inference parity. Explicitly fall back on unsupported adducts
or stepped/missing energies; never relabel timsTOF as HCD. Benchmark the full
candidate budget on T4 and verify a COMPLETE free commit. The smaller proxy's
win is a reason to attempt this transfer, not evidence of its eventual LB gain.
Keep .473 as control until a verified scored A/B establishes transfer. Future
model/weight changes need fresh confirmation keys/scaffolds; these600 are opened.

The preceding leader verifier failed its declared confirmation gate. Preserve
the .473 refresh v2 control. This pilot establishes executable training,
not a ranking advantage.

Primary source: [authors' repository](https://github.com/BAMeScience/fiora),
pinned commit `e19ef82c9a6cb9dbac92bce23e914008f1aeb44e`. MIT code; released
OSv1 configuration identifies MSnLib v7 training, HCD only, four adducts.
Code licensing does not independently establish all source-data licensing or
checkpoint identity exclusion. No competition data was transmitted.

Runner: `scripts/fiora_pilot.py`; artifacts `assets/b2_run/fiora_pilot/`.
Dependencies installed into `.venv-fiora`, with a `.pth` reference to existing
`.venv-gpu/lib/python3.12/site-packages` for CUDA torch and pinned RDKit.
This is a package overlay, not a hermetic environment; existing CPU/GPU
environments were not modified. `environment.txt` records resolved versions.
On this machine ensurepip is missing: create with `venv --without-pip`, add
the existing GPU site-packages path to a `.pth`, then invoke the overlay's
`python -m pip install -e assets/fiora`. Public checkout remains unchanged.

```bash
.venv-fiora/bin/python scripts/fiora_pilot.py audit
.venv-fiora/bin/python scripts/fiora_pilot.py example --device cuda:0
.venv-fiora/bin/python scripts/fiora_pilot.py representation
.venv-fiora/bin/python scripts/fiora_pilot.py scratch
```

Audit reads shared validation_usage.json and counts eligible unused identities,
without opening fresh query spectra/outcomes. Current intersection has
42 NP-proxy identities /42 scaffold groups, 2,418 synthetic identities /2,325
groups. Another balanced confirmation would be small. A scratch component
benchmark can use a broader new population; integration still needs exclusion
from the frozen components. No fresh confirmation consumed by this pilot.

Public10 HCD examples reproduce at minimum sqrt cosine .999999999999964.
Local RTX4070Ti SUPER: graph construction .101s, sequential inference .228s
(43.9 candidates/s); a single public backward pass .084s. Peak torch allocation
173,405,184 bytes (~165MiB). These exclude driver/process overhead and large
batches, and are not T4 or full candidate-pipeline throughput estimates.

Compatibility requirements:

- Unknown categories are assigned to the next index by the encoder; only
  instrument has an allocated OTHER slot. Reject unsupported adducts first.
- Parquet CE values are arrays. Smoke accepts exactly one finite [0,100]eV
  value, normalized by100. No stepped-energy averaging.
- CLI `--ppm .00002` means20ppm; upstream enforces .01Da minimum. Our launcher
  overrides its matcher function to strict20ppm without modifying the checkout.
- Matching defaults to positive fragment modes. Simulation renames negative
  annotations while fragment mass accesses still use positive mode keys.
  Audit physical masses/matching before adding negative training. Source-output
  parity establishes reproduction, not physical correctness.
- Record dropped rows; zero matched labels can normalize to NaN. Group every
  metric alias together with explicit externally defined split membership.

Depth1 weight-free union coverage: 32 already-opened identities per cohort,
first eligible protonated/deprotonated view, correct polarity, each peak counted
once, strict relative tolerance without .01Da floor:

| Cohort | ppm | Mean intensity coverage | Mean nonprecursor coverage |
| --- | ---: | ---: | ---: |
| NP proxy | 10 | .459896 | .412482 |
| NP proxy | 20 | .468488 | .420155 |
| tims synthetic | 10 | .375220 | .343627 |
| tims synthetic | 20 | .392394 | .362122 |

Nonprecursor excludes +/-20ppm around observed precursor. Oracle coverage is
a representation diagnostic, not learned accuracy or retrieval MRR. This small
sample includes only supported views on opened data. Negative union masses use
negative keys; upstream negative matching is not used. No fragment bias shift.

Actual scratch smoke: 32train/16val previously opened identities, mutually
scaffold-disjoint; 62/30 positive single-energy timsTOF spectra, no rows dropped.
Random init, depth3, hidden64, requested embedding64 (upstream rounds to63),
one dense layer64, batch8, lr.0002, 2epochs, seed20261107. No warm-start.
Validation graphwise KL4.641832 at0,4.147891 at1,3.763273 at2. Training
KL4.500259->4.087164. Checkpoint reload and finite prediction passed.
Log `logs/fiora_scratch.log`, split/input/config/checkpoint under
`assets/b2_run/fiora_pilot/scratch/`.

The trainer writes NaN for absent epoch0 training metrics; receipt maps those
to null and asserts measured losses finite. Initial receipt writing failed
on this expected NaN; fixed and recovered without retraining. Runtime was not
retained and remains null. This is an engineering smoke, not independent CV.

Next: broader scratch component splits and query-excluded integration before
scaling; opened development same-formula discrimination, frozen integration,
then fresh confirmation with NP/cohort protection. Check pretrained overlap
before warm-start. No larger adaptation, ranking gain, push or slot claimed.
