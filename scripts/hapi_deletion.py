# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Writes the connected app's copies to HAPI FHIR, deletes them, and checks what is still readable.

    uv run python scripts/hapi_deletion.py --store <records> --split heldout --people 20

Needs Docker. Writes results/hapi-deletion.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from barium.evidence import LIFETIME_OUTPUTS, Witness
from barium.experiment import COPIES, contents
from barium.fhir import Person, load_person
from barium.fhir_server import Server, bundle_for, delete_all, probe, write
from barium.keys import DeviceKey
from barium.readings import Precision
from barium.tint import Tint

ROOT = Path(__file__).resolve().parents[1]
APP = COPIES.index("connected-app")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--people", type=int, default=20)
    parser.add_argument("--days", type=int, default=14)
    args = parser.parse_args()
    people = []
    for p in json.loads((args.store / "manifest.json").read_text())["people"]:
        if p["split"] == args.split and len(people) < args.people:
            person = load_person(args.store / f"{p['pid']}.json.gz")
            if person.daily:
                people.append(person)
    report = {"split": args.split, "people": len(people), "days": args.days, "runs": []}
    for expunge in (False, True):
        server = Server(name=f"barium-hapi-{int(expunge)}", port=8090 + int(expunge), expunge=expunge)
        server.start()
        run = {"expunge": expunge, "server": server.version(), "people": []}
        try:
            for person in people:
                key = DeviceKey.from_seed(f"hapi:{person.pid}")
                tint = Tint.plan(person, key, Precision.load())
                app = tint.apply(COPIES[APP], contents(person, APP))
                days = sorted({o["effectiveDateTime"][:10] for o in app.daily})[-args.days:]
                part = Person(pid=app.pid, patient=app.patient, background=[], units=[],
                              daily=[o for o in app.daily if o["effectiveDateTime"][:10] in set(days)])
                resources = bundle_for(part)
                written = write(server, resources)
                deleted = delete_all(server, resources)
                seen = probe(server, resources)
                witness = Witness(tint, person, COPIES)
                row = {"pid": person.pid, "written": written, "deleted": deleted, "gone": seen["gone"]}
                for where in ("readable", "history", "system_history"):
                    found = witness.of_resources(seen[where])
                    row[where] = {"resources": len(seen[where]), "marked_readings": found.factors,
                                  "log_e": round(found.combined, 2), "caught": found.caught(k=LIFETIME_OUTPUTS),
                                  "named": found.named(k=LIFETIME_OUTPUTS)}
                run["people"].append(row)
                print(json.dumps({k: row[k] for k in ("written", "deleted", "gone")}),
                      {w: (row[w]["resources"], row[w]["named"]) for w in ("readable", "history", "system_history")},
                      flush=True)
        finally:
            server.stop()
        report["runs"].append(run)
    out = ROOT / "results" / "hapi-deletion.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", newline="\n")
    for run in report["runs"]:
        rows = run["people"]
        kept = sum(r["history"]["caught"] for r in rows)
        named = sum(r["history"]["named"] == ["connected-app"] for r in rows)
        print(f"expunge={run['expunge']} {run['server']}: {len(rows)} people, deleted copy still readable through "
              f"history for {kept}, app named for {named}; mean resources in history "
              f"{np.mean([r['history']['resources'] for r in rows]):.0f}")


if __name__ == "__main__":
    main()
