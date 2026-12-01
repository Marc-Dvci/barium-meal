# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Writes vendor copies to HAPI FHIR, deletes them, and checks from the person's side what is still readable.

    uv run python scripts/hapi_deletion.py --store <records> --split heldout --people 20

Needs Docker. Writes results/hapi-deletion.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from barium.experiment import COPIES, _attribute, copy_of, load_gaps, make_plan
from barium.fhir import load_person
from barium.fhir_server import Server, bundle_for, delete_all, probe, write
from barium.keys import DeviceKey
from barium.trace import Tracer

ROOT = Path(__file__).resolve().parents[1]
VENDOR = COPIES.index("vendor")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--people", type=int, default=20)
    parser.add_argument("--rate", type=float, default=0.05)
    args = parser.parse_args()
    gaps = load_gaps(ROOT)
    people = [p for p in json.loads((args.store / "manifest.json").read_text())["people"]
              if p["split"] == args.split and p["units"] <= 150][: args.people]
    report = {"split": args.split, "people": len(people), "runs": []}
    for expunge in (False, True):
        server = Server(name=f"barium-hapi-{int(expunge)}", port=8090 + int(expunge), expunge=expunge)
        server.start()
        run = {"expunge": expunge, "server": server.version(), "people": []}
        try:
            for p in people:
                person = load_person(args.store / f"{p['pid']}.json.gz")
                key = DeviceKey.from_seed(f"hapi:{person.pid}")
                plan = make_plan(person, key, args.rate, gaps, scorer=None)
                if plan is None:
                    continue
                vendor = copy_of(person, plan.copy_decoys(VENDOR))
                resources = bundle_for(vendor)
                written = write(server, resources)
                deleted = delete_all(server, resources)
                seen = probe(server, resources)
                tracer = Tracer(key, person.pid, [d.unit for d in plan.all()])
                group_of = {d.unit.uid: -1 for d in plan.base}
                for i, grp in enumerate(plan.groups):
                    for d in grp:
                        group_of[d.unit.uid] = i
                row = {"pid": person.pid, "written": written, "deleted": deleted, "gone": seen["gone"],
                       "vendor_decoys": len(plan.copy_decoys(VENDOR))}
                for where in ("readable", "history", "system_history"):
                    found = tracer.check_resources(seen[where])
                    named = _attribute(found, group_of, plan)
                    row[where] = {"resources": len(seen[where]), "decoys_found": len(found),
                                  "named": [COPIES[j] for j in named.coalition] if named else None}
                run["people"].append(row)
                print(json.dumps({k: row[k] for k in ("pid", "written", "deleted", "gone")}),
                      {w: row[w]["decoys_found"] for w in ("readable", "history", "system_history")})
        finally:
            server.stop()
        report["runs"].append(run)
    out = ROOT / "results" / "hapi-deletion.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    for run in report["runs"]:
        rows = run["people"]
        hist = sum(r["history"]["decoys_found"] > 0 for r in rows)
        named = sum(r["history"]["named"] == ["vendor"] for r in rows)
        print(f"expunge={run['expunge']} {run['server']}: {len(rows)} people, deleted copy still readable "
              f"through history for {hist}, vendor named for {named}; mean resources in history "
              f"{np.mean([r['history']['resources'] for r in rows]):.0f}")


if __name__ == "__main__":
    main()
