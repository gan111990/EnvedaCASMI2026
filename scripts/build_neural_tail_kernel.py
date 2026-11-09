#!/usr/bin/env python
"""Build the user-authorized exploratory final-tail-weight scored A/B."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

from build_refresh_kernel import cell

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "notebooks/kaggle_kernel_refresh"
BASE_SHA = "6fb0a41186848235558c04ee6fda034b15ee358213b1a2c4737807a1ecb6f4e1"
OUT = ROOT / "notebooks/kaggle_kernel_neural_tail"
CLAIM = ("Neural-tail A/B: final tail RRF weight 0.75 to 1.5 on scored 0.473 refresh; "
         "same leaders, models, candidates and priors. User-requested LB transfer test after local confirmation failed.")
DESCRIPTION = """# CASMI26 — final neural tail weight 1.5, exploratory transfer test

This changes only the final-layer tail neural reciprocal-rank weight from
0.75 to 1.5 relative to `ravi11dec1990/casmi26-evidence-gap-refresh` v2,
scored public 0.473 (submission 58046593). The original CUSTOM consensus,
leader decisions, .5/.5 v1/long neural ensemble, documentation-prior weights,
candidate membership and upstream pipeline remain fixed. No mass overlay runs.

The full original library/analog/fingerprint engines and rankers, gated PubChem,
ICEBERG/GLACIER and fragment leader check run as in the scored control. Neural
inference uses the original v1 and long-schedule `final_model.pt` checkpoints,
not the holdout checkpoints used by our local validation proxy. All eight
existing public input datasets and original attribution are retained.

This is explicitly exploratory at the user's instruction. Development proxy
MRR was 0.475652 to 0.476654; frozen 200-molecule confirmation was 0.497610
to 0.497242, delta -0.000367, bootstrap 95% [-0.002285,+0.001782]. The local
gate failed. These are smaller-pipeline proxy measurements, not leaderboard
predictions. This submission tests transfer onto the actual 0.473 full stack.

No training or network calls run. No predictions are cached to the visible
400 IDs: the scoring rerun may replace `test.parquet`, and the pipeline computes
from the file it receives. A complete valid `submission.csv` is written before
heavy work and copied after valid full-ID stage checkpoints. The inherited
visible commit is a 12-query infrastructure smoke; the hidden rerun runs in full.
The final check requires both neural models and the modified final layer to run.
"""


def main() -> None:
    source = BASE / "refresh-submit.ipynb"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == BASE_SHA
    nb = json.loads(source.read_text())
    original = copy.deepcopy(nb["cells"])
    anchor = "w_mid = float(CUSTOM['w_mid'])"
    replacement = ("w_mid = 1.5  # exploratory final-tail weight; original CUSTOM stays fixed\n"
                   "    rep['tail_neural_weight'] = w_mid\n"
                   "    print('FINAL_TAIL_NEURAL_WEIGHT', w_mid)")
    assert sum("".join(c["source"]).count(anchor) for c in original) == 1
    changed = []
    for i, c in enumerate(nb["cells"]):
        s = "".join(c["source"])
        if anchor in s:
            c["source"] = s.replace(anchor, replacement).splitlines(keepends=True)
            changed.append(i)
    nb["cells"][0] = cell(DESCRIPTION, "markdown")
    nb["cells"].append(cell("""assert NEURAL_OK and LONG_OK, 'both neural models must run'
assert FINAL_REPORT.get('status') == 'applied', FINAL_REPORT
assert FINAL_REPORT.get('tail_neural_weight') == 1.5, FINAL_REPORT
assert FINAL_REPORT.get('top1_changed') == 0, FINAL_REPORT
_refresh_checkpoint(final=True)
print('TAIL_AB_COMMIT_OK: final_tail_weight=1.5; source final layer applied; leaders preserved')
"""))
    assert len(changed) == 1
    # All inherited cells except description and the single anchored edit are exact.
    for i, (old, new) in enumerate(zip(original, nb["cells"])):
        if i not in [0] + changed:
            assert old == new, i
        if new["cell_type"] == "code":
            compile("".join(new["source"]), f"cell_{i}", "exec")
    compile("".join(nb["cells"][-1]["source"]), "tail_guard", "exec")
    meta = json.loads((BASE / "kernel-metadata.json").read_text())
    meta.update(id="ravi11dec1990/casmi26-neural-tail-1-50-a-b", title="CASMI26 Neural Tail 1.50 A-B",
                code_file="neural-tail-submit.ipynb")
    nb["metadata"]["tail_weight_ab"] = dict(baseline_kernel="ravi11dec1990/casmi26-evidence-gap-refresh",
        baseline_version=2, baseline_public=0.473, final_tail_neural_weight=1.5,
        local_confirmation_gate=False, exploratory_submission_explicitly_requested=True)
    OUT.mkdir(exist_ok=True)
    (OUT / meta["code_file"]).write_text(json.dumps(nb, indent=1))
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (OUT / "submission-message.txt").write_text(CLAIM + "\n")
    (OUT / "source-receipt.json").write_text(json.dumps(dict(base_sha256=BASE_SHA,
        changed_cell=changed[0], anchor=anchor, replacement=replacement, final_tail_weight=1.5,
        added="strict final-stage/model health check", new_datasets=False,
        claim=CLAIM, submission_authorization="user explicitly requested submission despite local-gate failure"), indent=2))
    print("BUILT", OUT, "one scoring-line change; all other inherited cells exact")


if __name__ == "__main__":
    main()
