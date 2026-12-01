# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""One person, six copies, and what the person's device can tell about each output it sees. Needs no data to build.

    uv run python -m barium.demo
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .channels import CHANNELS, Certificate, Source, pool_average
from .evidence import LIFETIME_OUTPUTS, Evidence, threshold
from .experiment import COPIES, average_lines, load_gaps, open_case, reading_line, visit_line, written_text
from .fhir import load_person
from .keys import DeviceKey
from .monitor import Monitor
from .readings import Precision, readings

ROOT = Path(__file__).resolve().parents[2]
PERSON = ROOT / "tests" / "fixtures" / "person.json.gz"


def say(title: str, found: Evidence, what: str) -> None:
    named = found.named(k=LIFETIME_OUTPUTS)
    verdict = f"caught, written from {' and '.join(named)}" if named else "nothing raised"
    print(f"  {title:<46} {what:>16}   evidence 10^{found.combined / np.log(10):<7.1f} {verdict}")


def main() -> None:
    person = load_person(PERSON)
    key = DeviceKey.from_seed("demo")
    case = open_case(person, key, 0.05, load_gaps(ROOT), None, Precision.load())
    assert case is not None
    w = case.witness
    marked = int((w.k > 0).sum())
    print(f"One record of the cohort: {len(person.units)} visits, {len(w.rows):,} readings, {marked:,} of them marked.")
    r = next(r for r in readings(case.copies[1]) if w.k[w.by_rid[r.rid]] > 2)
    i = w.by_rid[r.rid]
    shown = ", ".join(f"{name} {w.x[i] + w.t[i, j] * w.ulp[i]:g}" for j, name in enumerate(COPIES[:4]))
    print(f"The same reading in four copies: {r.name.split(' [')[0]} on {r.when[:10]}, true value {w.x[i]:g} {r.unit}; {shown}.\n")

    print("Read through the log:")
    monitor = Monitor(store=case.copies[0], key=key, decoy_uids=case.decoy_uids, tint=case.tint, name=COPIES[0])
    for code in ("85354-9|8480-6", "daily|41950-7"):
        rows = monitor.readings("twin", "demo", code)
        say(f"{len(rows)} readings of {rows[0].name.lower()}", w.of_text("\n".join(reading_line(x) for x in rows)), "exact values")
    print(f"  log: {len(monitor.log.rows)} rows, chain {'holds' if monitor.log.verify() is None else 'broken'}\n")

    print("Read off the log (the bar is the one for output number 100,000 of a lifetime: evidence "
          f"10^{(threshold(LIFETIME_OUTPUTS) + np.log(len(COPIES))) / np.log(10):.1f}):")
    rng = np.random.default_rng(1)
    src = Source.of(w)
    cert = Certificate(src, len(COPIES), trials=60)
    rows_of = {j: [x for x in readings(case.copies[j]) if x.rid in w.by_rid and w.k[w.by_rid[x.rid]] > 0]
               for j in range(4)}
    for j, name, title in ((1, "verbatim", "backup-1, copied as it is"), (2, "two-digits", "backup-2, two digits kept"),
                           (3, "noise-1", "cloud-sync, as much noise as the marks"),
                           (0, "noise-3", "device store, three times the noise")):
        m = cert.predict(name, CHANNELS[name], np.random.default_rng(2))
        if m is None:
            continue
        pick = np.sort(rng.choice(len(rows_of[j]), size=m, replace=False))
        seen = np.array([rows_of[j][c].value for c in pick])
        out = CHANNELS[name](seen, src, pick, rng)
        say(title, w.of_text(written_text([rows_of[j][c] for c in pick], out)), f"{m} readings")
    pick = np.sort(rng.choice(len(rows_of[1]), size=300, replace=False))
    seen = np.array([[rows_of[1][c].value, rows_of[2][c].value] for c in pick])
    out = pool_average(seen, src, pick, rng)
    say("backup-1 and backup-2, averaged", w.of_text(written_text([rows_of[1][c] for c in pick], out)), "300 readings")
    lines = average_lines(rows_of[3], case.tint.table.places)
    say("cloud-sync, monthly and yearly averages only", w.of_text("\n".join(lines)), f"{len(lines)} figures")
    visits = case.tracer.check_text("\n".join(visit_line(u) for u in case.copies[2].units))
    named = case.attribute_decoys(visits)
    print(f"  {'backup-2, every number dropped':<46} {len(case.copies[2].units):>9} visits   {len(visits)} decoy visits      "
          f"caught, written from {COPIES[named.coalition[0]] if named and named.coalition else 'a copy'}")


if __name__ == "__main__":
    main()
