# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""A person's health record as the twin keeps it: FHIR R4 resources grouped into encounter units.

An *encounter unit* is one Encounter and every resource that points to it (observations, reports, notes,
procedures, prescriptions). Units are the grain at which decoys are forged and at which copies are read.
"""

from __future__ import annotations

import base64
import datetime as dt
import gzip
from dataclasses import dataclass, field
from pathlib import Path

import orjson

WINDOW_START = dt.datetime(2016, 1, 1, tzinfo=dt.UTC)
WINDOW_END = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)

# Financial and bookkeeping resources are not part of the clinical record the twin keeps.
DROPPED_TYPES = frozenset({"Claim", "ExplanationOfBenefit", "Provenance", "CareTeam", "CarePlan"})


def parse_time(value: str) -> dt.datetime:
    """Parses a FHIR dateTime or instant into an aware datetime."""
    return dt.datetime.fromisoformat(value)


def encounter_reference(resource: dict) -> str | None:
    """Returns the `urn:uuid:` reference of the encounter a resource belongs to, if any."""
    if resource["resourceType"] == "DocumentReference":
        refs = resource.get("context", {}).get("encounter") or []
        return refs[0].get("reference") if refs else None
    ref = resource.get("encounter")
    if isinstance(ref, dict):
        return ref.get("reference")
    return None


def note_text(resource: dict) -> str | None:
    """Returns the decoded clinical note of a DocumentReference or a note DiagnosticReport."""
    if resource["resourceType"] == "DocumentReference":
        data = resource["content"][0]["attachment"].get("data")
    elif resource["resourceType"] == "DiagnosticReport" and "presentedForm" in resource:
        data = resource["presentedForm"][0].get("data")
    else:
        return None
    return base64.b64decode(data).decode("utf-8") if data else None


def set_note_text(resource: dict, text: str) -> None:
    """Writes a clinical note back into a DocumentReference or a note DiagnosticReport."""
    data = base64.b64encode(text.encode("utf-8")).decode("ascii")
    if resource["resourceType"] == "DocumentReference":
        resource["content"][0]["attachment"]["data"] = data
    else:
        resource["presentedForm"][0]["data"] = data


@dataclass
class Unit:
    """One encounter and the resources that belong to it."""

    encounter: dict
    children: list[dict] = field(default_factory=list)

    @property
    def uid(self) -> str:
        return self.encounter["id"]

    @property
    def start(self) -> dt.datetime:
        return parse_time(self.encounter["period"]["start"])

    @property
    def end(self) -> dt.datetime:
        return parse_time(self.encounter["period"].get("end", self.encounter["period"]["start"]))

    @property
    def type_code(self) -> str:
        return self.encounter["type"][0]["coding"][0]["code"]

    @property
    def type_display(self) -> str:
        return self.encounter["type"][0]["coding"][0].get("display", "")

    @property
    def class_code(self) -> str:
        return self.encounter["class"]["code"]

    def resources(self) -> list[dict]:
        return [self.encounter, *self.children]

    def child_types(self) -> list[str]:
        return [c["resourceType"] for c in self.children]

    def note(self) -> str | None:
        for child in self.children:
            if child["resourceType"] == "DocumentReference":
                return note_text(child)
        return None

    def observations(self) -> list[dict]:
        return [c for c in self.children if c["resourceType"] == "Observation"]


@dataclass
class Person:
    """A person's record in the window the twin keeps: the patient, background conditions, encounter units and
    the daily readings of a wearable."""

    pid: str
    patient: dict
    background: list[dict]
    units: list[Unit]
    daily: list[dict] = field(default_factory=list)

    @property
    def prefix(self) -> str:
        """The first three groups of the patient id, shared by most of the person's resource ids."""
        return self.pid[:18]

    @property
    def birth(self) -> dt.date:
        return dt.date.fromisoformat(self.patient["birthDate"])

    @property
    def death(self) -> dt.datetime | None:
        value = self.patient.get("deceasedDateTime")
        return parse_time(value) if value else None

    def resources(self) -> list[dict]:
        out = [self.patient, *self.background]
        for unit in self.units:
            out.extend(unit.resources())
        out.extend(self.daily)
        return out

    def conditions(self) -> list[dict]:
        found = [r for r in self.background if r["resourceType"] == "Condition"]
        for unit in self.units:
            found.extend(c for c in unit.children if c["resourceType"] == "Condition")
        return found


def person_from_bundle(bundle: dict, start: dt.datetime = WINDOW_START, end: dt.datetime = WINDOW_END) -> Person:
    """Builds the windowed record of one person from a Synthea FHIR R4 bundle."""
    resources = [e["resource"] for e in bundle["entry"]]
    patient = next(r for r in resources if r["resourceType"] == "Patient")
    encounters: dict[str, Unit] = {}
    order: list[str] = []
    for r in resources:
        if r["resourceType"] == "Encounter":
            ref = "urn:uuid:" + r["id"]
            encounters[ref] = Unit(encounter=r)
            order.append(ref)
    background: list[dict] = []
    for r in resources:
        kind = r["resourceType"]
        if kind in DROPPED_TYPES or kind in ("Patient", "Encounter"):
            continue
        ref = encounter_reference(r)
        if ref in encounters:
            encounters[ref].children.append(r)
        elif kind == "Condition":
            background.append(r)
    units = [encounters[ref] for ref in order if start <= encounters[ref].start < end]
    in_window = {u.uid for u in units}
    # Conditions recorded before the window stay as the problem list the twin imports.
    for ref in order:
        unit = encounters[ref]
        if unit.uid in in_window or unit.start >= end:
            continue
        background.extend(c for c in unit.children if c["resourceType"] == "Condition")
    units.sort(key=lambda u: u.start)
    return Person(pid=patient["id"], patient=patient, background=background, units=units)


def load_bundle(path: Path) -> dict:
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return orjson.loads(data)


def save_person(person: Person, path: Path) -> None:
    """Writes the windowed record as a compact gzip JSON document."""
    doc = {
        "pid": person.pid,
        "patient": person.patient,
        "background": person.background,
        "units": [{"encounter": u.encounter, "children": u.children} for u in person.units],
        "daily": person.daily,
    }
    path.write_bytes(gzip.compress(orjson.dumps(doc), compresslevel=6, mtime=0))


def load_person(path: Path) -> Person:
    doc = orjson.loads(gzip.decompress(path.read_bytes()))
    units = [Unit(encounter=u["encounter"], children=u["children"]) for u in doc["units"]]
    return Person(pid=doc["pid"], patient=doc["patient"], background=doc["background"], units=units,
                  daily=doc.get("daily", []))
