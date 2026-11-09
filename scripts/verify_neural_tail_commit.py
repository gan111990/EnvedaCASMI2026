#!/usr/bin/env python
"""Retrieve and validate COMPLETE Kaggle tail A/B commit outputs before scoring."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests
from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/b2_run/neural_tail_submission"
KERNEL = "ravi11dec1990/casmi26-neural-tail-1-50-a-b"
TARGETS = {"submission.csv", "refresh_run/final_layer_report.json",
           "refresh_run/submission_before_final_layer.csv"}


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    status = str(api.kernels_status(KERNEL + "/1").status)
    assert "COMPLETE" in status, status
    request = ApiListKernelSessionOutputRequest()
    request.user_name, request.kernel_slug = KERNEL.split("/")
    request.version_label = api._kernel_version_label("1")
    request.page_size = 200
    found, listing, log = {}, [], ""
    for _page in range(20):
        with api.build_kaggle_client() as client:
            output = client.kernels.kernels_api_client.list_kernel_session_output(request)
        if output.log:
            (OUT / "commit_log.json").write_text(output.log)
            log = "".join(event.get("data", "") for event in json.loads(output.log))
            (OUT / "commit.log").write_text(log)
        for f in output.files:
            listing.append(f.file_name)
            if f.file_name in TARGETS:
                response = requests.get(f.url, timeout=120)
                response.raise_for_status()
                destination = OUT / "output" / f.file_name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(response.content)
                found[f.file_name] = str(destination.relative_to(ROOT))
        if TARGETS <= found.keys() or not output.next_page_token:
            break
        request.page_token = output.next_page_token
    (OUT / "output_listing.json").write_text(json.dumps(listing, indent=2))
    assert TARGETS <= found.keys(), {"missing": sorted(TARGETS-found.keys())}
    assert "TAIL_AB_COMMIT_OK: final_tail_weight=1.5" in log, "strict terminal guard not observed"
    assert "FINAL_TAIL_NEURAL_WEIGHT 1.5" in log
    assert "refresh submission.csv OK:" in log
    report = json.loads((OUT / "output/refresh_run/final_layer_report.json").read_text())
    assert report["status"] == "applied" and report["tail_neural_weight"] == 1.5, report
    assert report["top1_changed"] == 0 and report["ensemble_rows"] > 0, report
    final = pd.read_csv(OUT / "output/submission.csv", dtype=str)
    incoming = pd.read_parquet(ROOT / "data/extracted/test.parquet", columns=["molecule_id"]).molecule_id.astype(str).unique()
    assert list(final.columns) == ["molecule_id", "smiles"]
    assert final.molecule_id.is_unique and set(final.molecule_id) == set(incoming)
    assert not final.isna().any().any()
    candidates = final.smiles.str.split(";")
    assert candidates.str.len().between(1, 25).all()
    assert candidates.map(lambda xs: all(s.strip() for s in xs)).all()
    assert candidates.str.len().gt(1).any(), "fallback-only output"
    before = pd.read_csv(OUT / "output/refresh_run/submission_before_final_layer.csv", dtype=str)
    assert final.molecule_id.equals(before.molecule_id)
    assert final.smiles.str.split(";").str[0].equals(before.smiles.str.split(";").str[0])
    evidence = dict(verified=True, kernel=KERNEL, version=1, status=status,
        checked_utc=datetime.now(timezone.utc).isoformat(), rows=len(final),
        mean_candidates=float(candidates.str.len().mean()), leaders_preserved=True,
        final_tail_weight=1.5, final_report=report,
        visible_run="source 12-query smoke, not a full hidden-runtime check",
        files=found, submission_sha256=hashlib.sha256((OUT / "output/submission.csv").read_bytes()).hexdigest())
    (OUT / "commit_verified.json").write_text(json.dumps(evidence, indent=2))
    print("COMMIT VERIFIED", len(final), "rows; mean candidates", evidence["mean_candidates"],
          "; final-tail weight 1.5; leaders preserved", flush=True)


if __name__ == "__main__":
    main()
