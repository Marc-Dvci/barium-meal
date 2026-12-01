# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Analyses made after the held-out run, kept apart from the registered checks. Writes results/heldout/addendum.json.

    uv run python scripts/addendum.py

1. The registered code of P8 compares the number of people caught with the sum of their stated rates through a normal
   approximation. The exact distribution of that sum is a Poisson binomial; its p-values are computed here.
2. One of the 210 held-out people had been opened during development as the record of the unit tests. Every registered
   check is computed again without that person.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from barium.checks import evaluate
from barium.stats import holm

ROOT = Path(__file__).resolve().parents[1]
OPENED = "b98518d5-9fef-c8b5-934e-347b581010ce"


def exact_p(rows: list[dict]) -> float:
    """P(at most as many caught) when every person is caught with exactly their stated probability."""
    dist = np.array([1.0])
    for r in rows:
        dist = np.convolve(dist, [1 - r["predicted"], r["predicted"]])
    return float(dist[: sum(bool(r["caught"]) for r in rows) + 1].sum())


def main() -> None:
    res = ROOT / "results" / "heldout"
    rows = [json.loads(line) for line in (res / "rows.jsonl").read_text().splitlines() if line.strip()]
    verdict = json.loads((res / "verdict.json").read_text())
    shares = sorted({r["share"] for r in rows if r["path"] == "words-only"})
    by_share = {f"{s:.2f}": [r for r in rows if r["path"] == "words-only" and r["share"] == s] for s in shares}
    p = {s: round(exact_p(rs), 4) for s, rs in by_share.items()}
    without = [r for r in rows if r["pid"] != OPENED]
    report = {
        "p8_exact": {"p_values": p, "rejected_after_holm": any(holm(list(p.values()))),
                     "caught": {s: sum(bool(r["caught"]) for r in rs) for s, rs in by_share.items()},
                     "expected": {s: round(sum(r["predicted"] for r in rs), 1) for s, rs in by_share.items()}},
        "without_the_person_opened_in_development": {
            "pid": OPENED, "people": len({r["pid"] for r in without}),
            "checks": [{k: c[k] for k in ("id", "holds", "seen")} for c in evaluate(without, verdict["washer"]["recovered"])]},
    }
    (res / "addendum.json").write_text(json.dumps(report, indent=1) + "\n", newline="\n")
    print(json.dumps(report["p8_exact"], indent=1))
    print({c["id"]: c["holds"] for c in report["without_the_person_opened_in_development"]["checks"]})


if __name__ == "__main__":
    main()
