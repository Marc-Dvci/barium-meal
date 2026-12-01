# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Turns a Synthea FHIR cohort and its wearable days into the records the twin keeps, with a fixed split.

The split is decided by a hash of each person's id under a public label, so it is the same on every machine and
does not depend on the order files are read. Records with fewer than `MIN_UNITS` encounters in the window are
left out: they leave too little room for decoys. Wearable days come from opentwin-synthea's own generator (Open
Wearables format) and become FHIR Observations. Every reading is carried at its reporting precision
(`barium.readings`); the table is computed from the training people and written to `data/precision.json`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .fhir import Person, load_bundle, load_person, person_from_bundle, save_person
from .forge import type_gaps
from .readings import Precision, apply_precision, build_precision

MIN_UNITS = 12
SPLIT_LABEL = b"barium-meal split v1"


def split_of(pid: str) -> str:
    """60% train, 20% dev, 20% held-out, by a public hash of the person id."""
    h = int.from_bytes(hashlib.sha256(SPLIT_LABEL + pid.encode()).digest()[:4], "big") % 100
    return "train" if h < 60 else "dev" if h < 80 else "heldout"


DAILY = {
    "resting_heart_rate": ("40443-4", "Resting heart rate", "/min"),
    "heart_rate_variability_rmssd": ("80404-7", "Heart rate variability (RMSSD)", "ms"),
    "steps": ("41950-7", "Steps in 24 hours", "steps"),
    "oxygen_saturation": ("59408-5", "Oxygen saturation", "%"),
    "respiratory_rate": ("9279-1", "Respiratory rate", "/min"),
    "light_minutes": ("93830-8", "Light sleep", "min"),
    "deep_minutes": ("93831-6", "Deep sleep", "min"),
    "rem_minutes": ("93829-0", "REM sleep", "min"),
}


def daily_observations(pid: str, payload: dict) -> list[dict]:
    """The Open Wearables payload of one person as FHIR Observations with ids of the person's own form."""
    rows = [(d["timestamp"], d["type"], d["value"]) for d in payload["timeseries"]["data"] if d["type"] in DAILY]
    for night in payload["sleepSessions"]["data"]:
        rows += [(night["end_time"], kind, night["stages"][kind])
                 for kind in ("light_minutes", "deep_minutes", "rem_minutes")]
    out = []
    for when, kind, value in sorted(rows):
        code, name, unit = DAILY[kind]
        h = hashlib.sha256(f"{pid}|{when}|{kind}".encode()).hexdigest()
        out.append({
            "resourceType": "Observation", "id": f"{pid[:18]}-{h[:4]}-{h[4:16]}", "status": "final",
            "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category",
                                      "code": "activity"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": code, "display": name}], "text": name},
            "subject": {"reference": "urn:uuid:" + pid}, "effectiveDateTime": when,
            "valueQuantity": {"value": value, "unit": unit, "system": "http://unitsofmeasure.org",
                              "code": "{steps}" if unit == "steps" else unit},
        })
    return out


def build(src: Path, wearables: Path, out: Path, table_path: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(src.glob("*.json"))
             if not p.name.startswith(("hospitalInformation", "practitionerInformation"))]
    days = {p.stem[-36:]: p for p in wearables.glob("*.json")}

    def person_of(path: Path) -> Person:
        person = person_from_bundle(load_bundle(path))
        if person.pid in days:
            person.daily = daily_observations(person.pid, json.loads(days[person.pid].read_text(encoding="utf-8")))
        return person

    # First pass: the reporting precision of every code, from the training people.
    table = build_precision(p for p in map(person_of, files)
                            if len(p.units) >= MIN_UNITS and split_of(p.pid) == "train")
    table_path.write_text(json.dumps(table, indent=1) + "\n", newline="\n")
    precision = Precision.load(table_path)
    rows = []
    for path in files:
        person = person_of(path)
        if len(person.units) < MIN_UNITS:
            continue
        target = out / f"{person.pid}.json.gz"
        save_person(apply_precision(person, precision), target)
        rows.append({
            "pid": person.pid,
            "split": split_of(person.pid),
            "units": len(person.units),
            "sha256": content_sha256(target),
        })
    rows.sort(key=lambda r: r["pid"])
    manifest = {"window": ["2016-01-01", "2026-01-01"], "min_units": MIN_UNITS, "people": rows}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), newline="\n")
    return manifest


def content_sha256(path: Path) -> str:
    """The hash of the record itself: gzip writes different bytes on different systems for the same content."""
    return hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()


def verify(manifest_path: Path, store: Path) -> int:
    """Compares every record in `store` with the committed manifest; returns the number of mismatches."""
    expected = {p["pid"]: p for p in json.loads(manifest_path.read_text())["people"]}
    built = {p["pid"]: p for p in json.loads((store / "manifest.json").read_text())["people"]}
    bad = 0
    for pid, row in expected.items():
        other = built.get(pid)
        if other is None or other["sha256"] != row["sha256"] or other["split"] != row["split"]:
            bad += 1
    bad += len(set(built) - set(expected))
    return bad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the windowed records")
    b.add_argument("fhir", type=Path, help="folder of Synthea FHIR R4 bundles")
    b.add_argument("wearables", type=Path, help="folder of Open Wearables payloads of the same people")
    b.add_argument("out", type=Path, help="folder for the windowed records")
    b.add_argument("--table", type=Path, default=Path("data/precision.json"))
    v = sub.add_parser("verify", help="compare a built store with a committed manifest")
    v.add_argument("manifest", type=Path)
    v.add_argument("out", type=Path)
    g = sub.add_parser("gaps", help="typical gaps between visits of one type, from the training people")
    g.add_argument("store", type=Path)
    g.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "gaps":
        people = [p for p in json.loads((args.store / "manifest.json").read_text())["people"] if p["split"] == "train"]
        table = type_gaps([load_person(args.store / f"{p['pid']}.json.gz") for p in people])
        args.out.write_text(json.dumps(table, sort_keys=True, indent=1) + "\n", newline="\n")
        return
    if args.command == "verify":
        bad = verify(args.manifest, args.out)
        print("all records match the manifest" if bad == 0 else f"{bad} records differ from the manifest")
        raise SystemExit(1 if bad else 0)
    manifest = build(args.fhir, args.wearables, args.out, args.table)
    counts: dict[str, int] = {}
    for row in manifest["people"]:
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    print(f"{len(manifest['people'])} people kept: {counts}")


if __name__ == "__main__":
    main()
