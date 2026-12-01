# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The preregistered checks, computed from the rows of a run. `PREREGISTRATION.md` states each one in words.

A check that compares a catch rate with the rate stated in advance fails when an exact one-sided binomial test
rejects "at least the stated rate" at 5%, with Holm's correction over the checks of the same family.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps

from .evidence import ALPHA
from .stats import holm

STATED = 0.95
CHANNEL_NAMES = ("verbatim", "converted", "coarser", "two-digits", "noise-1", "noise-2", "noise-3", "noise-4",
                 "pool-average", "pool-pick")
WHOLE_COPIES = ("injected-export", "leaked-backup", "app-kept-after-deletion", "research-export-resold")
USABLE = 0.5
WITHIN = 1000
WASH_LIMIT = 0.10


def _below(caught: int, n: int, rate: float = STATED) -> float:
    """p-value of the one-sided exact test of 'the catch rate is at least `rate`'."""
    return float(sps.binom.cdf(caught, n, rate)) if n else 1.0


def evaluate(rows: list[dict], recovered: float) -> list[dict]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["path"], []).append(r)
    out: list[dict] = []

    def add(cid: str, what: str, holds: bool, seen: str) -> None:
        out.append({"id": cid, "what": what, "holds": bool(holds), "seen": seen})

    # P1: each channel at exactly the number of readings the person's certificate stated.
    pvalues, seen = [], []
    for name in CHANNEL_NAMES:
        rs = [r for r in by.get(f"channel {name}", []) if r["attacked"]]
        caught = sum(bool(r.get("one_named", r["caught"])) for r in rs)
        pvalues.append(_below(caught, len(rs)))
        seen.append(f"{name} {caught}/{len(rs)}")
    add("P1", "a reader that takes the number of readings the certificate states is caught in at least 95% of runs, "
        "in every channel", not any(holm(pvalues)), ", ".join(seen))

    # P2: what it costs a reader to escape.
    usable = []
    for name in CHANNEL_NAMES[:8]:
        rs = [r for r in by.get(f"channel {name}", []) if r["attacked"] and r["held"] >= 2000]
        if rs:
            usable.append((name, float(np.median([r["distortion"] for r in rs])), float(np.median([r["m"] for r in rs]))))
    within = [u for u in usable if u[1] <= USABLE]
    add("P2", f"in a full copy, every channel whose median distortion stays within {USABLE} of the person's own variation "
        f"is certified within {WITHIN} readings", bool(within) and all(u[2] <= WITHIN for u in within),
        ", ".join(f"{n} {d:.2f} at {m:.0f}" for n, d, m in usable))

    # P3: the trained washer.
    washed = by.get("washed certified", [])
    caught = sum(r["caught"] for r in washed)
    add("P3", f"a washer trained on other people recovers at most {WASH_LIMIT:.0%} of the shift's variance, and its "
        "output is caught in at least 95% of runs", recovered <= WASH_LIMIT and _below(caught, len(washed)) > 0.05,
        f"recovers {recovered:.3f}, caught {caught}/{len(washed)}")

    # P4: false alarms.
    honest = by.get("honest", [])
    outputs = sum(r["outputs"] for r in honest)
    alarms = sum(r["tint_alarms"] for r in honest)
    decoy_alarms = sum(r["decoy_alarms"] for r in honest)
    most = int(sps.binom.ppf(0.99, outputs, ALPHA / 2)) if outputs else 0
    add("P4", "outputs written from logged reads raise no more tint alarms than the first-output error rate allows, and no "
        "decoy finding", alarms <= most and decoy_alarms == 0,
        f"{alarms} tint alarms (at most {most}) and {decoy_alarms} decoy findings in {outputs} outputs")

    # P5: whole copies that surface are named, and nobody else is.
    whole = [r for p in WHOLE_COPIES for r in by.get(p, []) if r["factors"] >= 30]
    leaks = [r for rs in by.values() for r in rs if "innocent" in r]
    innocent = sum(r["innocent"] for r in leaks)
    named = sum(r["correct"] for r in whole)
    add("P5", "every whole copy with at least 30 marked readings is named, and no leak names a copy that was not read",
        named == len(whole) and innocent == 0, f"named {named}/{len(whole)}, innocent copies named {innocent} in "
        f"{len(leaks)} leaks")

    # P6: what it costs the person.
    cover = by.get("coverage", [])
    exact = sum(r["restored"] for r in cover)
    shift = max((r["most_shift"] for r in cover), default=1.0)
    served = sum(r["exact"] for r in honest)
    add("P6", "every reading is restored exactly for every person, and no series of any person is moved by more than a quarter "
        "of their own variation", exact == len(cover) and served == len(honest) and shift <= 0.25 + 1e-9,
        f"restored {exact}/{len(cover)}, served exactly {served}/{len(honest)}, largest shift {shift:.3f}")

    # P7: the leak meter.
    partial = by.get("partial-leak", [])
    covered = sum(r["covered"] for r in partial)
    add("P7", "the leak meter's 95% interval covers the true share", _below(covered, len(partial)) > 0.05,
        f"{covered}/{len(partial)}")

    # P8: decoy visits, the marker for words.
    pvalues, seen = [], []
    for share in sorted({r["share"] for r in by.get("words-only", [])}):
        rs = [r for r in by["words-only"] if r["share"] == share]
        caught, expected = sum(r["caught"] for r in rs), float(np.mean([r["predicted"] for r in rs]))
        # The people differ in their predicted rate: the sum is a Poisson binomial, bounded by a normal approximation.
        sd = float(np.sqrt(sum(r["predicted"] * (1 - r["predicted"]) for r in rs)))
        z = (caught - expected * len(rs)) / sd if sd > 0 else 0.0
        pvalues.append(float(sps.norm.cdf(z)) if sd > 0 else float(caught == len(rs)))
        seen.append(f"{share:.2f}: {caught / len(rs):.3f} (stated {expected:.3f})")
    pooled = by.get("pooled-visits", [])
    right = sum(r["correct"] for r in pooled)
    add("P8", "a reader that drops every number is caught at the rate stated for its share of visits, and pooled visits name "
        "both holders", not any(holm(pvalues)) and right == len(pooled), ", ".join(seen) + f"; pooled {right}/{len(pooled)}")

    # P9: integrity.
    integrity = by.get("integrity-check", [])
    ok = sum(r["caught"] for r in integrity)
    add("P9", "every reading altered in a restored backup is found, and no other", ok == len(integrity),
        f"{ok}/{len(integrity)}")
    return out
