# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Every numeric reading of a record as one flat list, and the precision at which each kind is reported.

A reading is a quantity of an Observation, or one component of a panel (systolic and diastolic pressure). Its code
is the LOINC code, or `panel|component`, with `daily|` in front for the wearable stream. Values are carried at the precision a lab report or a device prints:
a fixed number of decimals per code, three significant digits at the code's typical size and never more decimals
than the source gives. `data/precision.json` holds the table, computed from training people only.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fhir import Person, parse_time

TABLE_FILE = Path(__file__).resolve().parents[2] / "data" / "precision.json"


@dataclass
class Reading:
    """One numeric reading; `quantity` is the FHIR Quantity inside the record, so a value can be written back."""

    rid: str
    code: str
    name: str
    unit: str
    when: str
    category: str
    quantity: dict
    unit_uid: str | None

    @property
    def day(self) -> dt.date:
        return dt.date.fromisoformat(self.when[:10])

    @property
    def value(self) -> float:
        return float(self.quantity["value"])


def readings_of(resource: dict, uid: str | None = None) -> list[Reading]:
    """The readings of one resource: its quantity, or one per panel component."""
    if resource.get("resourceType") != "Observation":
        return []
    category = (resource.get("category") or [{"coding": [{}]}])[0]["coding"][0].get("code", "")
    code = ("daily|" if category == "activity" else "") + resource["code"]["coding"][0]["code"]
    name = resource["code"].get("text") or resource["code"]["coding"][0].get("display", "")
    when = resource.get("effectiveDateTime", "")
    out = []
    if "valueQuantity" in resource:
        q = resource["valueQuantity"]
        out.append(Reading(resource["id"], code, name, q.get("unit", ""), when, category, q, uid))
    for comp in resource.get("component", []):
        if "valueQuantity" in comp:
            q = comp["valueQuantity"]
            sub = comp["code"]["coding"][0]["code"]
            out.append(Reading(resource["id"] + "|" + sub, code + "|" + sub, comp["code"].get("text", name),
                               q.get("unit", ""), when, category, q, uid))
    return out


def readings(person: Person) -> list[Reading]:
    """Every reading of the record: encounter by encounter, then the wearable days."""
    out: list[Reading] = []
    for unit in person.units:
        for child in unit.children:
            out.extend(readings_of(child, unit.uid))
    for obs in person.daily:
        out.extend(readings_of(obs))
    return out


def decimals_of(value: float) -> int:
    text = repr(float(value))
    if "e" in text:
        return 6
    frac = text.split(".")[1]
    return 0 if frac == "0" else len(frac)


@dataclass(frozen=True)
class Precision:
    """Decimals per code, and the typical reading-to-reading variation of the code relative to its size."""

    decimals: dict[str, int]
    variation: dict[str, float]

    def places(self, code: str) -> int:
        return self.decimals.get(code, 1)

    @classmethod
    def load(cls, path: Path = TABLE_FILE) -> Precision:
        raw = json.loads(path.read_text())
        return cls(decimals=raw["decimals"], variation=raw["variation"])


def within_person_sd(days: np.ndarray, values: np.ndarray) -> float:
    """Reading-to-reading standard deviation: each reading against the interpolation of its two neighbours.

    With independent readings of variance s^2 and interpolation weights w and 1 - w, the residual has variance
    s^2 (1 + w^2 + (1 - w)^2), which the estimate divides out. The smaller of the root mean square and the
    median-based estimate is kept, so that a series that stays level and sometimes jumps counts as level.
    """
    order = np.argsort(days, kind="stable")
    d, v = days[order], values[order]
    if len(v) < 4:
        return float("nan")
    span = d[2:] - d[:-2]
    w = np.where(span <= 0, 0.5, (d[2:] - d[1:-1]) / np.where(span <= 0, 1, span))
    res = (v[1:-1] - (w * v[:-2] + (1 - w) * v[2:])) / np.sqrt(1 + w**2 + (1 - w) ** 2)
    return float(min(np.sqrt(np.mean(res**2)), 1.4826 * np.median(np.abs(res))))


def build_precision(people: Iterable[Person]) -> dict:
    """The table of `data/precision.json` from a set of people."""
    values: dict[str, list[float]] = {}
    places: dict[str, Counter] = {}
    relative: dict[str, list[float]] = {}
    for person in people:
        series: dict[str, list[tuple[float, float]]] = {}
        for r in readings(person):
            values.setdefault(r.code, []).append(r.value)
            places.setdefault(r.code, Counter())[decimals_of(r.value)] += 1
            series.setdefault(r.code, []).append((parse_time(r.when).timestamp() / 86400.0, r.value))
        for code, points in series.items():
            arr = np.array(points)
            sd = within_person_sd(arr[:, 0], arr[:, 1])
            mid = float(np.median(np.abs(arr[:, 1])))
            if np.isfinite(sd) and mid > 0:
                relative.setdefault(code, []).append(sd / mid)
    decimals = {}
    for code, vals in values.items():
        mid = float(np.median(np.abs(vals)))
        wanted = max(0, 2 - math.floor(math.log10(mid))) if mid > 0 else 0
        decimals[code] = int(min(wanted, places[code].most_common(1)[0][0]))
    variation = {code: round(float(np.median(v)), 5) for code, v in relative.items() if len(v) >= 10}
    return {"decimals": dict(sorted(decimals.items())), "variation": dict(sorted(variation.items()))}


def put(quantity: dict, value: float, places: int) -> None:
    """Writes a value at a fixed number of decimals, as an integer when there are none."""
    quantity["value"] = round(value) if places == 0 else round(value, places)


def apply_precision(person: Person, table: Precision) -> Person:
    """Carries every reading at its reporting precision, in place."""
    for r in readings(person):
        put(r.quantity, r.value, table.places(r.code))
    return person
