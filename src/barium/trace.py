# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Finds decoys in anything the person's device can see: answers, exports, outgoing requests, holders' exports.

Three kinds of evidence, strongest first:

1. An identifier that carries the device's tag (no registry needed).
2. A decoy's exact content: the same code, value and time, as in a FHIR export or a database dump.
3. In free text: a decoy's date, written in any common form, with one of that decoy's own values (in its unit
   or a converted one) or the name of its visit type within a short distance. Nothing real is dated on a decoy's
   day, so its date points at nothing else.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field

from .fhir import Unit, parse_time
from .keys import DeviceKey

_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_NUMBER = re.compile(r"(?<![\d.])(\d+(?:[.,]\d+)?)(?![\d.])")
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
WINDOW = 240

# Unit conversions a writer might apply: (from unit, factor, to unit).
CONVERSIONS = {
    "kg": [(2.20462, "lb")],
    "cm": [(0.393701, "in")],
    "Cel": [(1.8, "F+32")],
    "mg/dL": [(0.0555, "mmol/L glucose"), (0.02586, "mmol/L cholesterol"), (0.01129, "mmol/L triglycerides")],
}


def date_forms(day: dt.date) -> list[str]:
    """Ways a date is commonly written, lower case."""
    m = MONTHS[day.month - 1]
    return [
        day.isoformat(),
        f"{day.day:02d}/{day.month:02d}/{day.year}", f"{day.day}/{day.month}/{day.year}",
        f"{day.month:02d}/{day.day:02d}/{day.year}", f"{day.month}/{day.day}/{day.year}",
        f"{day.day:02d}.{day.month:02d}.{day.year}", f"{day.day}.{day.month}.{day.year}",
        f"{day.day} {m} {day.year}", f"{m} {day.day}, {day.year}", f"{m} {day.day} {day.year}",
        f"{day.day} {m[:3]} {day.year}", f"{m[:3]} {day.day}, {day.year}", f"{m[:3]} {day.day} {day.year}",
        f"{day.day}th {m} {day.year}", f"{m} {day.day}th, {day.year}",
    ]


def value_forms(value: float, unit: str) -> list[float]:
    """The value and its conversions to other units."""
    out = [value]
    for factor, label in CONVERSIONS.get(unit, []):
        out.append(value * factor + 32 if label == "F+32" else value * factor)
    return out


@dataclass
class Signature:
    """What identifies one decoy unit in an output."""

    uid: str
    day: dt.date
    resource_ids: set[str]
    type_words: list[str]
    values: list[tuple[float, int]] = field(default_factory=list)  # (value, decimals)
    exact: set[tuple[str, str, str]] = field(default_factory=set)  # (code, value, effective)


def _decimals(value) -> int:
    text = repr(value)
    return len(text.split(".")[1]) if "." in text else 0


def signature(unit: Unit) -> Signature:
    words = [w for w in re.split(r"[^a-z]+", unit.type_display.lower().split("(")[0]) if len(w) > 3]
    sig = Signature(uid=unit.uid, day=unit.start.date(), resource_ids={r["id"] for r in unit.resources()},
                    type_words=words)
    for obs in unit.observations():
        code = obs["code"]["coding"][0]["code"]
        quantities = []
        if "valueQuantity" in obs:
            quantities.append(obs["valueQuantity"])
        quantities.extend(c["valueQuantity"] for c in obs.get("component", []) if "valueQuantity" in c)
        for q in quantities:
            value = q["value"]
            for form in value_forms(float(value), q.get("code", q.get("unit", ""))):
                sig.values.append((form, _decimals(value)))
            if obs["effectiveDateTime"][:10] == sig.day.isoformat():  # a visit past midnight spills onto a real day
                sig.exact.add((code, str(value), obs["effectiveDateTime"][:10]))
    return sig


def _numbers(text: str) -> list[tuple[int, float]]:
    found = []
    for m in _NUMBER.finditer(text):
        try:
            found.append((m.start(), float(m.group(1).replace(",", "."))))
        except ValueError:
            continue
    return found


def _close(a: float, b: float, decimals: int) -> bool:
    tol = max(0.5 * 10 ** (-decimals), abs(b) * 0.005)
    return abs(a - b) <= tol and b != 0


@dataclass
class Finding:
    uid: str
    evidence: str


class Tracer:
    """Checks outputs against the person's decoys."""

    def __init__(self, key: DeviceKey, pid: str, decoys: list[Unit]):
        self.key = key
        self.pid = pid
        self.signatures = [signature(u) for u in decoys]
        self.by_id = {rid: s.uid for s in self.signatures for rid in s.resource_ids}
        self.forms = {s.uid: date_forms(s.day) for s in self.signatures}

    def check_text(self, text: str) -> list[Finding]:
        found: dict[str, str] = {}
        low = text.lower()
        for rid in _ID.findall(low):
            if rid in self.by_id:
                found.setdefault(self.by_id[rid], "id")
            elif self.key.is_decoy_id(self.pid, rid):
                found.setdefault("tag:" + rid, "tagged id")
        numbers = _numbers(low)
        for sig in self.signatures:
            if sig.uid in found:
                continue
            for form in self.forms[sig.uid]:
                start = low.find(form)
                while start != -1:
                    lo, hi = start - WINDOW, start + len(form) + WINDOW
                    near = [v for pos, v in numbers if lo <= pos <= hi]
                    if any(_close(n, v, d) for n in near for v, d in sig.values):
                        found[sig.uid] = "date and value"
                        break
                    window = low[max(0, lo):hi]
                    if sig.type_words and any(w in window for w in sig.type_words):
                        found[sig.uid] = "date and visit"
                        break
                    start = low.find(form, start + 1)
                if sig.uid in found:
                    break
        return [Finding(uid=u, evidence=e) for u, e in found.items()]

    def check_resources(self, resources: list[dict]) -> list[Finding]:
        """For structured outputs: ids first, then exact (code, value, day) content."""
        found: dict[str, str] = {}
        exact = {item: s.uid for s in self.signatures for item in s.exact}
        for res in resources:
            rid = res.get("id", "")
            if rid in self.by_id:
                found.setdefault(self.by_id[rid], "id")
                continue
            if res.get("resourceType") == "Observation" and "valueQuantity" in res:
                item = (res["code"]["coding"][0]["code"], str(res["valueQuantity"]["value"]),
                        res.get("effectiveDateTime", "")[:10])
                if item in exact:
                    found.setdefault(exact[item], "content")
        return [Finding(uid=u, evidence=e) for u, e in found.items()]


def unit_day(unit: Unit) -> dt.date:
    return parse_time(unit.encounter["period"]["start"]).date()
