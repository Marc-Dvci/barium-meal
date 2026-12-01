# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Passes marked copies through open-twin's own import and checks that the tint survives it.

    uv run python scripts/open_twin_import.py --store <records> --open-twin <checkout> --split heldout --people 20

For each person, the true record and the device copy (tint and decoys) go through normaliseBundle. The check compares
what open-twin says about the two, then scores the imported device copy like any other output. Needs Bun and an
open-twin checkout with its dependencies installed. Writes results/open-twin-import.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from barium.evidence import LIFETIME_OUTPUTS, Witness
from barium.experiment import COPIES, copy_of, load_gaps, make_plan
from barium.fhir import Person, load_person
from barium.keys import DeviceKey
from barium.readings import Precision
from barium.tint import Tint

ROOT = Path(__file__).resolve().parents[1]


def local_only(node):
    """Synthea's conditional references (`Practitioner?identifier=...`) point outside the record: left out."""
    if isinstance(node, dict):
        if "?" in str(node.get("reference", "")):
            return None
        kept = {k: local_only(v) for k, v in node.items()}
        return {k: v for k, v in kept.items() if v is not None and v != []}
    if isinstance(node, list):
        return [x for x in map(local_only, node) if x is not None and x != {}]
    return node


def bundle(person: Person) -> dict:
    resources = [local_only(r) for r in
                 (person.patient, *(r for u in person.units for r in u.resources()), *person.daily)]
    return {"resourceType": "Bundle", "type": "collection",
            "entry": [{"fullUrl": "urn:uuid:" + r["id"], "resource": r} for r in resources]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--open-twin", type=Path, required=True)
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--people", type=int, default=20)
    args = parser.parse_args()
    commit = subprocess.run(["git", "-C", str(args.open_twin), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    gaps, table = load_gaps(ROOT), Precision.load()
    people = [p for p in json.loads((args.store / "manifest.json").read_text())["people"]
              if p["split"] == args.split and p["units"] <= 150][: args.people]
    cases = {}
    with tempfile.TemporaryDirectory() as tmp:
        source, target = Path(tmp) / "in", Path(tmp) / "out"
        source.mkdir()
        target.mkdir()
        for p in people:
            person = load_person(args.store / f"{p['pid']}.json.gz")
            key = DeviceKey.from_seed(f"open-twin:{person.pid}")
            plan = make_plan(person, key, 0.05, gaps, scorer=None)
            if plan is None:
                continue
            tint = Tint.plan(person, key, table)
            device = copy_of(tint.apply(COPIES[0], person), plan.copy_decoys(0))
            (source / f"{person.pid}.true.json").write_text(json.dumps(bundle(person)))
            (source / f"{person.pid}.copy.json").write_text(json.dumps(bundle(device)))
            cases[person.pid] = Witness(tint, person, COPIES)
        out = subprocess.run(["bun", str(ROOT / "interop" / "open-twin-import.ts"), str(args.open_twin.resolve()),
                              str(source), str(target)], capture_output=True, text=True, check=True, encoding="utf-8")
        said = {r["name"]: r for r in map(json.loads, out.stdout.splitlines())}
        rows = []
        for pid, witness in cases.items():
            true, copy = said[f"{pid}.true.json"], said[f"{pid}.copy.json"]
            imported = json.loads((target / f"{pid}.copy.json").read_text(encoding="utf-8")) if copy["accepted"] else {"entry": []}
            found = witness.of_resources([e["resource"] for e in imported["entry"]])
            rows.append({"pid": pid, "true_accepted": true["accepted"], "copy_accepted": copy["accepted"],
                         "true_issues": true["issues"], "copy_issues": copy["issues"],
                         "new_rules": sorted(set(copy["issues"]) - set(true["issues"])),
                         "marked_readings": found.factors, "log_e": round(found.combined, 2),
                         "named": found.named(k=LIFETIME_OUTPUTS)})
    report = {"open_twin": commit, "split": args.split, "people": len(rows), "rows": rows,
              "copies_accepted": sum(r["copy_accepted"] for r in rows),
              "no_new_rule": sum(not r["new_rules"] for r in rows),
              "named_after_import": sum(r["named"] == [COPIES[0]] for r in rows)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "open-twin-import.json").write_text(json.dumps(report, indent=1) + "\n", newline="\n")
    print({k: v for k, v in report.items() if k != "rows"})


if __name__ == "__main__":
    main()
