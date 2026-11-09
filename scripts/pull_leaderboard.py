#!/usr/bin/env python
"""Leaderboard distribution snapshot (kaggle_skill.md section 1 / section 11).

Pulls the full competition leaderboard weekly-style and stores, under notes/lb/:
  lb_<date>.csv            full LB export
  distribution_<date>.json score quantiles, tie bands, medal-cutoff scores

The shape tells you where rank lives: a fat tie band means beating the band
floor matters more than any model work. Run before planning and weekly.

Usage: KAGGLE_USERNAME=... KAGGLE_KEY=... python scripts/pull_leaderboard.py
  (or `source /media/ganga/Kaggle/kaggle.key` first)
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from casmi.constants import COMPETITION  # noqa: E402

OUT_DIR = ROOT / "notes" / "lb"
MEDAL_RULES = "https://www.kaggle.com/progression/competitions"


def medal_ranks(n: int) -> dict[str, int]:
    """Kaggle competition medal limits, rounded down (not 10/20/30 percent)."""
    if n < 100:
        return {"gold": n // 10, "silver": n // 5, "bronze": 2 * n // 5}
    if n < 250:
        return {"gold": 10, "silver": n // 5, "bronze": 2 * n // 5}
    if n < 1000:
        return {"gold": 10 + n // 500, "silver": 50, "bronze": 100}
    return {"gold": 10 + n // 500, "silver": n // 20, "bronze": n // 10}


def kaggle(*args: str) -> str:
    cmd = [str(ROOT / ".venv/bin/kaggle"), *args]
    if not Path(cmd[0]).exists():
        cmd[0] = "kaggle"
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today().isoformat()
    csv_path = OUT_DIR / f"lb_{today}.csv"

    kaggle("competitions", "leaderboard", COMPETITION, "--download", "--path", str(OUT_DIR))
    zips = sorted(OUT_DIR.glob("*.zip"), key=lambda p: p.stat().st_mtime)
    if not zips:
        print("no leaderboard zip downloaded")
        sys.exit(1)
    latest = zips[-1]
    frame = pd.read_csv(latest)
    frame.to_csv(csv_path, index=False)
    latest.unlink()
    for stale in zips[:-1]:
        stale.unlink()

    scores = frame["Score"].astype(float).sort_values(ascending=False).to_numpy()
    n = len(scores)
    quantiles = {f"q{int(q * 100):02d}": round(float(scores[int(q * (n - 1))]), 4) for q in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9)}
    tie_bands = frame["Score"].astype(float).round(3).value_counts()
    summary = {
        "date": today,
        "teams": n,
        "top": round(float(scores[0]), 4),
        "quantiles": quantiles,
        "medal_cutoffs": {
            name: round(float(scores[rank - 1]), 4) if rank else None
            for name, rank in medal_ranks(n).items()
        },
        "medal_cutoff_ranks": medal_ranks(n),
        "medal_rules_source": MEDAL_RULES,
        "largest_tie_bands": {
            str(score): int(count)
            for score, count in tie_bands.head(5).items()
        },
        "public_band_from_docs": {"plain_retrieval": 0.17, "analog_ranker": 0.33},
    }
    dest = OUT_DIR / f"distribution_{today}.json"
    dest.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"wrote {csv_path} and {dest}")


if __name__ == "__main__":
    main()
