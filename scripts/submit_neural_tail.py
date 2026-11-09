#!/usr/bin/env python
"""Spend one authorized slot only after the pinned commit is verified COMPLETE."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/b2_run/neural_tail_submission"
KERNEL = "ravi11dec1990/casmi26-neural-tail-1-50-a-b"
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"


def main() -> None:
    from kaggle_job_gate import assert_kaggle_idle
    if (OUT / "submission_intent.json").exists() or (OUT / "submission_receipt.json").exists():
        raise RuntimeError("submission already attempted; reconcile API listing before any retry")
    verified = json.loads((OUT / "commit_verified.json").read_text())
    assert verified["verified"] and verified["kernel"] == KERNEL and verified["version"] == 1
    assert verified["final_tail_weight"] == 1.5
    assert json.loads((OUT / "local_parity/parity.json").read_text())["passed"]
    message = (ROOT / "notebooks/kaggle_kernel_neural_tail/submission-message.txt").read_text().strip()
    api = KaggleApi()
    api.authenticate()
    assert_kaggle_idle(api)
    assert "COMPLETE" in str(api.kernels_status(KERNEL + "/1").status)
    recent = api.competition_submissions(COMPETITION, page_size=50)
    assert not any(r.description == message for r in (recent or [])), "matching submission already exists"
    now = datetime.now(timezone.utc)
    intent = dict(kernel=KERNEL, version=1, filename="submission.csv", message=message,
                  created_utc=now.isoformat(), authorization="explicit user request after failed local gate")
    (OUT / "submission_intent.json").write_text(json.dumps(intent, indent=2))
    response = api.competition_submit_code(file_name="submission.csv", message=message,
        competition=COMPETITION, kernel=KERNEL, kernel_version=1)
    receipt = dict(intent, ref=response.ref, api_message=response.message,
                   status="accepted; scoring pending", public_score=None, runtime_s=None,
                   commit_rows=verified["rows"], commit_mean_candidates=verified["mean_candidates"])
    (OUT / "submission_receipt.json").write_text(json.dumps(receipt, indent=2))
    assert response.ref is not None, response.message
    with (ROOT / "notes/cv_lb.csv").open("a", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow([now.date().isoformat(), response.ref, "FORK-neural-tail-150",
            "0.497242 (neural-stage proxy confirmation)", "", "",
            message + f" Kernel {KERNEL} v1. COMPLETE commit {verified['rows']} valid rows; "
            f"mean candidates {verified['mean_candidates']:.3f}; both neural scorers and final weight verified. "
            "Local confirmation delta -0.000367 CI95 [-0.002285,+0.001782]; exploratory slot explicitly requested. "
            "No mass overlay. Scoring pending; hidden runtime unavailable."])
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
