#!/usr/bin/env python
"""Read-only commit watcher; persist status/logs and never submit automatically."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets/b2_run/neural_tail_submission"
KERNEL = "ravi11dec1990/casmi26-neural-tail-1-50-a-b"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    api = KaggleApi()
    api.authenticate()
    last = ""
    for turn in range(120):
        now = datetime.now(timezone.utc).isoformat()
        try:
            response = api.kernels_status(KERNEL + "/1")
            status = str(response.status)
            snapshot = dict(kernel=KERNEL, version=1, status=status, checked_utc=now)
            (OUT / "status.json").write_text(json.dumps(snapshot, indent=2))
            print(now, status, flush=True)
            try:
                request = ApiListKernelSessionOutputRequest()
                request.user_name, request.kernel_slug = KERNEL.split("/")
                request.version_label = api._kernel_version_label("1")
                request.page_size = 200
                with api.build_kaggle_client() as client:
                    output = client.kernels.kernels_api_client.list_kernel_session_output(request)
                raw = output.log
                if raw:
                    (OUT / "commit_log.json").write_text(raw)
                    events = json.loads(raw)
                    log = "".join(event.get("data", "") for event in events)
                    (OUT / "commit.log").write_text(log)
                    lines = [line for line in log.splitlines() if line.strip()]
                    recent = "\n".join(lines[-5:])
                    if recent != last:
                        print(recent, flush=True)
                        last = recent
            except Exception as exc:
                print("log not yet available:", type(exc).__name__, str(exc)[:120], flush=True)
            if "COMPLETE" in status or "ERROR" in status or "CANCEL" in status:
                return
        except Exception as exc:
            print("status request failed:", type(exc).__name__, str(exc)[:160], flush=True)
        time.sleep(30)
    raise TimeoutError("commit watcher reached one hour; inspect status before any scoring action")


if __name__ == "__main__":
    main()
