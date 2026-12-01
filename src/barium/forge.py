# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Echo decoys forged from the person's own record.

A decoy is a whole encounter unit copied from one of the person's own encounters (the template), moved to a new
date, with every value drawn from the person's own trajectory and every note rebuilt for that date. Decoys are
*echoes*: they add no diagnosis, no drug and no value outside the range the person's record already holds.

Placement rules:

- The template is an outpatient, home or virtual encounter with a clinical note and without a new diagnosis,
  vaccine, imaging study, device or in-clinic drug administration.
- The new date sits one typical same-type gap away from the template, on a day with no other encounter, between
  the person's first and last encounter, in a stretch where the notes on both sides agree on the person's
  conditions, medications and social history.
- Prescriptions in the template are kept only if the same drug was prescribed both before and after the new date.
"""

from __future__ import annotations

import copy
import datetime as dt
import math
import re
from dataclasses import dataclass

import numpy as np

from .fhir import Person, Unit, note_text, parse_time, set_note_text
from .keys import DeviceKey

TEMPLATE_CLASSES = frozenset({"AMB", "HH", "VR"})
BLOCKING_CHILDREN = frozenset(
    {"Condition", "Immunization", "ImagingStudy", "MedicationAdministration", "Device", "SupplyDelivery",
     "AllergyIntolerance"}
)
STATE_SECTIONS = ("# History of Present Illness", "# Social History", "# Allergies", "# Medications")

_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")
_AGE = re.compile(r"is a (\d+) year-old")


@dataclass
class Decoy:
    """A forged unit and the template it echoes."""

    unit: Unit
    template_uid: str
    shift_days: int


# Notes -------------------------------------------------------------------------------------------------------


def split_sections(text: str) -> list[tuple[str, str]]:
    """Splits a Synthea note into (heading, body) pairs; the first pair holds the date line."""
    parts: list[tuple[str, str]] = []
    heading, body = "", []
    for line in text.split("\n"):
        if line.startswith("# "):
            parts.append((heading, "\n".join(body)))
            heading, body = line, []
        else:
            body.append(line)
    parts.append((heading, "\n".join(body)))
    return parts


def join_sections(parts: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    for i, (heading, body) in enumerate(parts):
        if i > 0:
            lines.append(heading)
        lines.append(body)
    return "\n".join(lines)


def person_state(text: str) -> tuple[str, ...]:
    """The parts of a note that describe the person rather than the visit, with the age removed."""
    sections = dict(split_sections(text))
    return tuple(_AGE.sub("is a N year-old", sections.get(h, "")) for h in STATE_SECTIONS)


def age_on(birth: dt.date, day: dt.date) -> int:
    return day.year - birth.year - ((day.month, day.day) < (birth.month, birth.day))


def rebuild_note(template: str, neighbour: str, new_day: dt.date, birth: dt.date) -> str:
    """Visit sections from the template, person sections from the neighbouring real note, date and age updated."""
    state = dict(split_sections(neighbour))
    parts = []
    for i, (heading, body) in enumerate(split_sections(template)):
        if i == 0:
            body = re.sub(r"\d{4}-\d{2}-\d{2}", new_day.isoformat(), body, count=1)
        elif heading in STATE_SECTIONS and heading in state:
            body = state[heading]
        parts.append((heading, body))
    text = join_sections(parts)
    return _AGE.sub(f"is a {age_on(birth, new_day)} year-old", text, count=1)


# Values ------------------------------------------------------------------------------------------------------


def _decimals(value: float | int) -> int:
    text = repr(value)
    return len(text.split(".")[1]) if "." in text and "e" not in text else 0


def _series(person: Person) -> dict[str, list[tuple[float, float]]]:
    """Per observation code (and component code), the person's real values as (day number, value)."""
    out: dict[str, list[tuple[float, float]]] = {}
    for unit in person.units:
        for obs in unit.observations():
            day = parse_time(obs["effectiveDateTime"]).timestamp() / 86400.0
            code = obs["code"]["coding"][0]["code"]
            if "valueQuantity" in obs:
                out.setdefault(code, []).append((day, float(obs["valueQuantity"]["value"])))
            for comp in obs.get("component", []):
                if "valueQuantity" in comp:
                    key = code + "|" + comp["code"]["coding"][0]["code"]
                    out.setdefault(key, []).append((day, float(comp["valueQuantity"]["value"])))
    for key in out:
        out[key].sort()
    return out


def echo_value(points: list[tuple[float, float]], day: float, rng: np.random.Generator) -> float | None:
    """A value at `day` from the person's own series: interpolation plus noise of the series' own size.

    The interpolated value of two noisy neighbours has less variance than a real reading, so the added noise
    restores the missing part: var(added) = sd^2 * (1 - w^2 - (1 - w)^2) for interpolation weight w.
    """
    if not points:
        return None
    days = np.array([p[0] for p in points])
    vals = np.array([p[1] for p in points])
    lo, hi = float(vals.min()), float(vals.max())
    if len(points) == 1:
        return float(vals[0])
    sd = float(np.std(np.diff(vals)) / math.sqrt(2)) if len(points) >= 3 else 0.0
    j = int(np.searchsorted(days, day))
    if j == 0:
        base, w = vals[0], 1.0
    elif j >= len(days):
        base, w = vals[-1], 1.0
    else:
        span = days[j] - days[j - 1]
        w = 1.0 if span <= 0 else float((days[j] - day) / span)
        base = w * vals[j - 1] + (1 - w) * vals[j]
    spread = sd * math.sqrt(max(0.0, 1 - w * w - (1 - w) ** 2)) if 0 < w < 1 else sd
    value = float(base + rng.normal(0.0, spread)) if spread > 0 else float(base)
    return min(hi, max(lo, value))


def _round_like(value: float, like: float | int) -> float | int:
    places = _decimals(like)
    if places == 0:
        return int(round(value))
    return round(value, places)


# Time --------------------------------------------------------------------------------------------------------


def _shift(node, delta: dt.timedelta):
    """Shifts every FHIR dateTime string inside a resource by `delta`, keeping offsets and precision."""
    if isinstance(node, dict):
        return {k: _shift(v, delta) for k, v in node.items()}
    if isinstance(node, list):
        return [_shift(v, delta) for v in node]
    if isinstance(node, str) and _DATETIME.match(node):
        moved = parse_time(node) + delta
        frac = node[19:].split("+")[0].split("-")[0].split("Z")[0]
        out = moved.strftime("%Y-%m-%dT%H:%M:%S") + frac
        tz = node[len(node) - 6:] if node[-6] in "+-" else "Z"
        return out + tz
    return node


def _remap(node, mapping: dict[str, str]):
    if isinstance(node, dict):
        return {k: _remap(v, mapping) for k, v in node.items()}
    if isinstance(node, list):
        return [_remap(v, mapping) for v in node]
    if isinstance(node, str):
        for old, new in mapping.items():
            if old in node:
                node = node.replace(old, new)
        return node
    return node


# Placement ---------------------------------------------------------------------------------------------------


def _eligible(unit: Unit) -> bool:
    return (
        unit.class_code in TEMPLATE_CLASSES
        and unit.note() is not None
        and not (set(unit.child_types()) & BLOCKING_CHILDREN)
    )


def _same_type_gaps(person: Person) -> dict[str, list[int]]:
    days: dict[str, list[int]] = {}
    for unit in person.units:
        days.setdefault(unit.type_code, []).append(unit.start.date().toordinal())
    gaps = {}
    for code, ds in days.items():
        ds = sorted(set(ds))
        if len(ds) >= 2:
            gaps[code] = [b - a for a, b in zip(ds, ds[1:]) if b > a]
    return gaps


def _rx_span(person: Person) -> dict[str, tuple[int, int]]:
    span: dict[str, tuple[int, int]] = {}
    for unit in person.units:
        for child in unit.children:
            if child["resourceType"] == "MedicationRequest" and "medicationCodeableConcept" in child:
                code = child["medicationCodeableConcept"]["coding"][0]["code"]
                d = parse_time(child["authoredOn"]).date().toordinal()
                lo, hi = span.get(code, (d, d))
                span[code] = (min(lo, d), max(hi, d))
    return span


class Forge:
    """Forges echo decoys for one person under the device key."""

    def __init__(self, person: Person, key: DeviceKey, fallback_gaps: list[int] | None = None):
        self.person = person
        self.key = key
        self.series = _series(person)
        self.gaps = _same_type_gaps(person)
        self.fallback_gaps = fallback_gaps or [30, 60, 90, 120, 180, 270, 365]
        self.rx = _rx_span(person)
        self.templates = [u for u in person.units if _eligible(u)]
        self.taken_days = {u.start.date().toordinal() for u in person.units}
        noted = [u for u in person.units if u.note() is not None]
        self.noted = noted
        self.noted_days = [u.start.date().toordinal() for u in noted]
        self.states = [person_state(u.note() or "") for u in noted]

    def _neighbours(self, day: int) -> tuple[Unit, Unit] | None:
        j = int(np.searchsorted(self.noted_days, day))
        if j == 0 or j >= len(self.noted):
            return None
        if self.noted_days[j - 1] >= day or self.noted_days[j] <= day:
            return None
        if self.states[j - 1] != self.states[j]:
            return None
        return self.noted[j - 1], self.noted[j]

    def _fits(self, template: Unit, day: int) -> bool:
        if day in self.taken_days:
            return False
        first = self.person.units[0].start.date().toordinal()
        last = self.person.units[-1].start.date().toordinal()
        if not first < day < last:
            return False
        if self._neighbours(day) is None:
            return False
        for child in template.children:
            if child["resourceType"] == "MedicationRequest" and "medicationCodeableConcept" in child:
                code = child["medicationCodeableConcept"]["coding"][0]["code"]
                lo, hi = self.rx.get(code, (0, -1))
                if not lo < day < hi:
                    return False
        return True

    def forge(self, count: int, scope: str = "pool", tries: int = 200) -> list[Decoy]:
        """Forges up to `count` decoys; fewer when the record has no room that passes the placement rules."""
        rng = np.random.default_rng(self.key.seed("forge", self.person.pid, scope))
        made: list[Decoy] = []
        if not self.templates:
            return made
        for _ in range(count * tries):
            if len(made) >= count:
                break
            template = self.templates[int(rng.integers(len(self.templates)))]
            gaps = self.gaps.get(template.type_code) or self.fallback_gaps
            offset = int(gaps[int(rng.integers(len(gaps)))]) * (1 if rng.random() < 0.5 else -1)
            day = template.start.date().toordinal() + offset
            if not self._fits(template, day):
                continue
            decoy = self._build(template, day, rng, scope, len(made))
            self.taken_days.add(day)
            made.append(decoy)
        return made

    def _build(self, template: Unit, day: int, rng: np.random.Generator, scope: str, index: int) -> Decoy:
        person, key = self.person, self.key
        delta = dt.timedelta(days=day - template.start.date().toordinal())
        unit_json = _shift({"encounter": template.encounter, "children": template.children}, delta)
        unit_json = copy.deepcopy(unit_json)
        new_day = dt.date.fromordinal(day)
        target = (dt.datetime.combine(new_day, dt.time(12), dt.timezone.utc)).timestamp() / 86400.0
        prior, _ = self._neighbours(day)  # type: ignore[misc]
        prior_values = {
            obs["code"]["coding"][0]["code"]: obs for obs in prior.observations() if "valueCodeableConcept" in obs
        }
        for child in unit_json["children"]:
            kind = child["resourceType"]
            if kind == "Observation":
                code = child["code"]["coding"][0]["code"]
                if "valueQuantity" in child:
                    v = echo_value(self.series.get(code, []), target, rng)
                    if v is not None:
                        child["valueQuantity"]["value"] = _round_like(v, child["valueQuantity"]["value"])
                if "valueCodeableConcept" in child and code in prior_values:
                    child["valueCodeableConcept"] = copy.deepcopy(prior_values[code]["valueCodeableConcept"])
                for comp in child.get("component", []):
                    if "valueQuantity" in comp:
                        ckey = code + "|" + comp["code"]["coding"][0]["code"]
                        v = echo_value(self.series.get(ckey, []), target, rng)
                        if v is not None:
                            comp["valueQuantity"]["value"] = _round_like(v, comp["valueQuantity"]["value"])
            elif kind in ("DocumentReference", "DiagnosticReport"):
                text = note_text(child)
                if text is not None:
                    set_note_text(child, rebuild_note(text, prior.note() or text, new_day, person.birth))
        mapping: dict[str, str] = {}
        for n, res in enumerate([unit_json["encounter"], *unit_json["children"]]):
            old = res["id"]
            nonce = key.prf("nonce", person.pid, scope, str(index), str(n))
            if old.startswith(person.prefix):
                new = key.decoy_id(person.prefix, person.pid, nonce)
            else:
                new = key.decoy_uuid4(person.pid, nonce)
            mapping[old] = new
        unit_json = _remap(unit_json, mapping)
        unit = Unit(encounter=unit_json["encounter"], children=unit_json["children"])
        return Decoy(unit=unit, template_uid=template.uid, shift_days=delta.days)


def with_decoys(person: Person, decoys: list[Decoy]) -> Person:
    """A copy of the record with decoy units inserted in date order."""
    units = sorted([*person.units, *(d.unit for d in decoys)], key=lambda u: u.start)
    return Person(pid=person.pid, patient=person.patient, background=person.background, units=units)
