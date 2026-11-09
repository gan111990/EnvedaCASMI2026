#!/usr/bin/env python
"""Enforce the user's one-active-Kaggle-job rule before pushes/submissions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
TERMINAL = {'COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED', 'FAILED', 'SUCCEEDED'}


def terminal(status: object) -> bool:
    return str(status).rsplit('.', 1)[-1].upper() in TERMINAL


def assert_kaggle_idle(api, competition: str = COMPETITION) -> dict:
    """Read-only account commit + competition scoring preflight; fail closed.

    All own kernel commits are checked, not just this repository's notebook.
    Scoring statuses are checked for the competition about to be submitted.
    A queued job is busy too. API failures never authorize a new launch.
    """
    report = dict(checked_utc=datetime.now(timezone.utc).isoformat(),
                  rule='User9Nov: one Kaggle job at a time, including free commits and scoring',
                  competition=competition, kernels=[], submissions=[], busy=[], idle=False)
    output = ROOT / 'assets/b2_run/kaggle_job_gate/latest.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        rows = api.competition_submissions(competition, page_size=100)
        if rows is None:
            raise RuntimeError('Submission status listing unavailable')
        for row in rows:
            if row is None:
                continue
            record = dict(ref=row.ref, status=str(row.status))
            report['submissions'].append(record)
            if not terminal(row.status):
                report['busy'].append(dict(kind='scoring', **record))
        if not report['busy']:
            # Every current own kernel, across competitions; do not infer terminal
            # state from its age or from an old local receipt.
            refs = []
            for page in range(1, 101):
                kernels = api.kernels_list(mine=True, page=page, page_size=100)
                if kernels is None:
                    raise RuntimeError('Own kernel listing unavailable')
                if any(x is not None and not x.ref for x in kernels):
                    raise RuntimeError('Cannot identify an owned kernel for status verification')
                refs.extend(x.ref for x in kernels if x is not None)
                if len(kernels) < 100:
                    break
            else:
                raise RuntimeError('Own kernel listing exceeded pagination bound')

            def check(ref):
                return dict(kernel=ref, status=str(api.kernels_status(ref).status))

            with ThreadPoolExecutor(max_workers=4) as executor:
                for record in executor.map(check, sorted(set(refs))):
                    report['kernels'].append(record)
                    if not terminal(record['status']):
                        report['busy'].append(dict(kind='commit', **record))
        report['idle'] = not report['busy']
    except Exception as exc:
        report['check_error'] = type(exc).__name__
        raise
    finally:
        temp = output.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2, default=str))
        temp.replace(output)
    if report['busy']:
        raise RuntimeError('Kaggle busy; defer push/scoring request: ' + json.dumps(report['busy']))
    print('KAGGLE JOB GATE: idle; no queued/running commits or pending scoring', flush=True)
    return report


if __name__ == '__main__':
    import requests
    original = requests.sessions.Session.send

    def bounded(self, request, **kwargs):
        if kwargs.get('timeout') is None:
            kwargs['timeout'] = (15, 60)
        return original(self, request, **kwargs)

    requests.sessions.Session.send = bounded
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    assert_kaggle_idle(api)
