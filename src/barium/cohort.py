# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Turns a Synthea FHIR cohort into the windowed records the twin keeps, with a fixed split.

The split is decided by a hash of each person's id under a public label, so it is the same on every machine and
does not depend on the order files are read. Records with fewer than `MIN_UNITS` encounters in the window are
left out: they leave too little room for decoys.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .fhir import load_bundle, person_from_bundle, save_person

MIN_UNITS = 12
SPLIT_LABEL = b"barium-meal split v1"


def split_of(pid: str) -> str:
    """60% train, 20% dev, 20% held-out, by a public hash of the person id."""
    h = int.from_bytes(hashlib.sha256(SPLIT_LABEL + pid.encode()).digest()[:4], "big") % 100
    return "train" if h < 60 else "dev" if h < 80 else "heldout"


def build(src: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(src.glob("*.json")):
        if path.name.startswith(("hospitalInformation", "practitionerInformation")):
            continue
        person = person_from_bundle(load_bundle(path))
        if len(person.units) < MIN_UNITS:
            continue
        target = out / f"{person.pid}.json.gz"
        save_person(person, target)
        rows.append({
            "pid": person.pid,
            "split": split_of(person.pid),
            "units": len(person.units),
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        })
    rows.sort(key=lambda r: r["pid"])
    manifest = {"window": ["2016-01-01", "2026-01-01"], "min_units": MIN_UNITS, "people": rows}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="folder of Synthea FHIR R4 bundles")
    parser.add_argument("out", type=Path, help="folder for the windowed records")
    args = parser.parse_args()
    manifest = build(args.src, args.out)
    counts = {}
    for row in manifest["people"]:
        counts[row["split"]] = counts.get(row["split"], 0) + 1
    print(f"{len(manifest['people'])} people kept: {counts}")


if __name__ == "__main__":
    main()
