# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Echo decoys forged from the person's own record.

A decoy is a whole encounter unit copied from one of the person's own encounters (the template), moved to a new
date, with every value drawn from the person's own readings and its note rebuilt for that date. Decoys are
*echoes*: they add no diagnosis, no drug, no vaccine and no value outside the range the person's record holds.

Placement follows the rhythm of the record. Encounters of one type recur on a lattice of typical gaps (7, 14, 28,
91 or 371 days, for example), so a decoy of that type is placed only where both its gap to the previous and to
the next encounter of the same type are typical gaps for that type: it fills a missed beat or extends a series by
one beat.

What the decoy keeps from the template: the visit's structure, procedures and reports. What it takes from the
record at the new date: values (the person's interpolated trajectory plus one of the person's own residuals), the
person sections of the note (from the latest real note before the date), age and date. What it drops: diagnoses,
vaccines the record does not hold routinely, in-clinic drugs, devices and imaging, with their lines in the note, and
any prescription for a drug the person was not prescribed both before and after the new date. What it may repeat:
recurring findings and situations (such as "medication review due") and routine vaccines that the record already
holds at least twice.
"""

from __future__ import annotations

import bisect
import copy
import datetime as dt
import itertools
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .fhir import Person, Unit, note_text, parse_time, set_note_text
from .keys import DeviceKey

TEMPLATE_CLASSES = frozenset({"AMB", "HH", "VR"})
DROPPED_CHILDREN = frozenset(
    {"Condition", "Immunization", "ImagingStudy", "MedicationAdministration", "Device", "SupplyDelivery",
     "AllergyIntolerance"}
)
STATE_SECTIONS = ("# History of Present Illness", "# Social History", "# Allergies", "# Medications")
MIN_CLEARANCE_DAYS = 1

_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")
_AGE = re.compile(r"is a (\d+) year-old")


Scorer = Callable[["Person", str], float]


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


def prune_plan(text: str, presenting: str | None, given: str | None, dropped_rx: set[str]) -> str:
    """Rewrites the visit lines that list what the decoy kept.

    `presenting` and `given` replace the "Patient is presenting with" and "Patient was given the following
    immunizations" lines (an empty string removes the content and keeps the blank line, as in a real note with
    nothing to list; None leaves the line as it is). Prescriptions in `dropped_rx` lose their bullet, and a header
    with no bullet left goes too.
    """
    lines = text.split("\n")
    out: list[str] = []
    in_rx = False
    for line in lines:
        if presenting is not None and line.startswith("Patient is presenting with"):
            out.append(presenting)
            continue
        if given is not None and line.startswith("Patient was given the following immunizations"):
            out.append(given)
            continue
        if line.startswith("The patient was prescribed the following medications"):
            in_rx = True
            out.append(line)
            continue
        if in_rx:
            if line.startswith("- "):
                if line[2:].strip().lower() in dropped_rx:
                    continue
            else:
                in_rx = False
        out.append(line)
    cleaned: list[str] = []
    for i, line in enumerate(out):
        if line.startswith("The patient was prescribed the following medications"):
            nxt = out[i + 1] if i + 1 < len(out) else ""
            if not nxt.startswith("- "):
                continue
        cleaned.append(line)
    return "\n".join(cleaned)


def presenting_line(displays: list[str]) -> str:
    return f"Patient is presenting with {', '.join(displays)}. " if displays else ""


def given_line(displays: list[str]) -> str:
    return f"Patient was given the following immunizations: {', '.join(displays)}. " if displays else ""


def rebuild_note(template: str, prior: str, new_day: dt.date, birth: dt.date, presenting: str | None,
                 given: str | None, dropped_rx: set[str]) -> str:
    """Visit sections from the template, person sections from the latest real note before the date."""
    state = dict(split_sections(prior))
    parts = []
    for i, (heading, body) in enumerate(split_sections(template)):
        if i == 0:
            body = re.sub(r"\d{4}-\d{2}-\d{2}", new_day.isoformat(), body, count=1)
        elif heading in STATE_SECTIONS and heading in state:
            body = state[heading]
        parts.append((heading, body))
    text = prune_plan(join_sections(parts), presenting, given, dropped_rx)
    return _AGE.sub(f"is a {age_on(birth, new_day)} year-old", text, count=1)


# Values ------------------------------------------------------------------------------------------------------


def _decimals(value: float) -> int:
    text = repr(value)
    return len(text.split(".")[1]) if "." in text and "e" not in text else 0


def _round_like(value: float, like: float) -> float | int:
    places = _decimals(like)
    if places == 0:
        return round(value)
    return round(value, places)


class Series:
    """The person's readings of one code: interpolation at a day plus one of the person's own residuals."""

    def __init__(self, points: list[tuple[float, float]]):
        points = sorted(points)
        self.days = np.array([p[0] for p in points])
        self.vals = np.array([p[1] for p in points])
        self.residuals = self._loo_residuals()

    def _loo_residuals(self) -> np.ndarray:
        d, v = self.days, self.vals
        res = []
        for k in range(1, len(v) - 1):
            span = d[k + 1] - d[k - 1]
            w = 0.5 if span <= 0 else (d[k + 1] - d[k]) / span
            res.append(v[k] - (w * v[k - 1] + (1 - w) * v[k + 1]))
        return np.array(res)

    def predict(self, day: float) -> float:
        d, v = self.days, self.vals
        j = int(np.searchsorted(d, day))
        if j == 0:
            return float(v[0])
        if j >= len(d):
            return float(v[-1])
        span = d[j] - d[j - 1]
        w = 1.0 if span <= 0 else float((d[j] - day) / span)
        return float(w * v[j - 1] + (1 - w) * v[j])

    def draw(self, day: float, rng: np.random.Generator) -> float:
        lo, hi = float(self.vals.min()), float(self.vals.max())
        base = self.predict(day)
        if len(self.residuals) < 3:
            return base
        for _ in range(12):
            value = base + float(self.residuals[int(rng.integers(len(self.residuals)))])
            if lo <= value <= hi:
                return value
        return min(hi, max(lo, value))


def _series(person: Person) -> dict[str, Series]:
    raw: dict[str, list[tuple[float, float]]] = {}
    for unit in person.units:
        for obs in unit.observations():
            day = parse_time(obs["effectiveDateTime"]).timestamp() / 86400.0
            code = obs["code"]["coding"][0]["code"]
            if "valueQuantity" in obs:
                raw.setdefault(code, []).append((day, float(obs["valueQuantity"]["value"])))
            for comp in obs.get("component", []):
                if "valueQuantity" in comp:
                    key = code + "|" + comp["code"]["coding"][0]["code"]
                    raw.setdefault(key, []).append((day, float(comp["valueQuantity"]["value"])))
    return {code: Series(points) for code, points in raw.items()}


# Time and identifiers ----------------------------------------------------------------------------------------


def _shift(node, delta: dt.timedelta):
    """Shifts every FHIR dateTime string inside a resource by `delta`, keeping offsets and precision."""
    if isinstance(node, dict):
        return {k: _shift(v, delta) for k, v in node.items()}
    if isinstance(node, list):
        return [_shift(v, delta) for v in node]
    if isinstance(node, str) and _DATETIME.match(node):
        moved = parse_time(node) + delta
        frac = node[19:].split("+")[0].split("-")[0].split("Z")[0]
        tz = node[-6:] if node[-6] in "+-" else "Z"
        return moved.strftime("%Y-%m-%dT%H:%M:%S") + frac + tz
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


# Rhythm ------------------------------------------------------------------------------------------------------


def type_gaps(people: list[Person], share: float = 0.01, cap: int = 40) -> dict[str, list[int]]:
    """Typical same-type gaps in days per encounter type, from a population of records.

    A gap is typical for a type when it accounts for at least `share` of that type's gaps; at most `cap` gaps
    are kept per type.
    """
    counts: dict[str, Counter] = {}
    for person in people:
        days: dict[str, list[int]] = {}
        for unit in person.units:
            days.setdefault(unit.type_code, []).append(unit.start.date().toordinal())
        for code, ds in days.items():
            ds = sorted(set(ds))
            counts.setdefault(code, Counter()).update(b - a for a, b in itertools.pairwise(ds))
    table = {}
    for code, counter in counts.items():
        total = sum(counter.values())
        kept = [g for g, n in counter.most_common(cap) if n >= share * total and g > 0]
        if kept:
            table[code] = sorted(kept)
    return table


def _eligible(unit: Unit) -> bool:
    return unit.class_code in TEMPLATE_CLASSES and unit.note() is not None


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


def dated_days(person: Person) -> set[int]:
    """Days a decoy must avoid.

    Every day on which anything real is dated, every day inside a real encounter, and each of those days read the
    other way round (day and month swapped), so that no real date written in either convention can be mistaken
    for a decoy's date.
    """
    days: set[int] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
        elif isinstance(node, str) and len(node) >= 10 and node[4] == "-" and node[7] == "-" and node[:4].isdigit():
            try:
                days.add(dt.date.fromisoformat(node[:10]).toordinal())
            except ValueError:
                pass

    for unit in person.units:
        walk(unit.resources())
        days.update(range(unit.start.date().toordinal(), unit.end.date().toordinal() + 1))
    walk(person.background)
    walk(person.daily)
    mirrored = set()
    for d in days:
        day = dt.date.fromordinal(d)
        if day.day <= 12 and day.day != day.month:
            mirrored.add(dt.date(day.year, day.day, day.month).toordinal())
    return days | mirrored


class Forge:
    """Forges echo decoys for one person under the device key."""

    def __init__(self, person: Person, key: DeviceKey, gaps: dict[str, list[int]] | None = None):
        self.person = person
        self.key = key
        self.series = _series(person)
        self.rx = _rx_span(person)
        self.taken = dated_days(person)
        self.taken_sorted = sorted(self.taken)
        self._cands: dict[str, list[int]] = {}
        self.relaxed = False
        self.first = person.units[0].start.date().toordinal() if person.units else 0
        self.last = person.units[-1].start.date().toordinal() if person.units else 0
        death = person.death
        if death is not None:
            self.last = min(self.last, death.date().toordinal() - 1)
        self.by_type: dict[str, list[int]] = {}
        for unit in person.units:
            self.by_type.setdefault(unit.type_code, []).append(unit.start.date().toordinal())
        own = {code: sorted({b - a for a, b in itertools.pairwise(sorted(set(ds))) if b > a})
               for code, ds in self.by_type.items()}
        self.gaps = {code: sorted(set(own.get(code, [])) | set((gaps or {}).get(code, [])))
                     for code in self.by_type}
        self.templates: dict[str, list[Unit]] = {}
        for unit in person.units:
            if _eligible(unit):
                self.templates.setdefault(unit.type_code, []).append(unit)
        self.condition_counts: Counter = Counter()
        self.vaccine_counts: Counter = Counter()
        for resource in [*person.background, *(c for u in person.units for c in u.children)]:
            if resource["resourceType"] == "Condition":
                self.condition_counts[resource["code"]["coding"][0]["code"]] += 1
            elif resource["resourceType"] == "Immunization":
                self.vaccine_counts[resource["vaccineCode"]["coding"][0]["code"]] += 1
        self.noted = [u for u in person.units if u.note() is not None]
        self.noted_days = [u.start.date().toordinal() for u in self.noted]

    def _echoable(self, child: dict) -> bool:
        """Recurring findings and situations, and routine vaccines, the record already holds at least twice."""
        if child["resourceType"] == "Condition":
            coding = child["code"]["coding"][0]
            display = coding.get("display", "")
            recurring = display.endswith(("(finding)", "(situation)"))
            return recurring and self.condition_counts[coding["code"]] >= 2
        if child["resourceType"] == "Immunization":
            return self.vaccine_counts[child["vaccineCode"]["coding"][0]["code"]] >= 2
        return False

    def _prior_note(self, day: int) -> Unit | None:
        j = int(np.searchsorted(self.noted_days, day))
        return self.noted[j - 1] if j > 0 else None

    def _allowed_gaps(self, code: str) -> set[int]:
        """The person's own gaps for the type when the series has a rhythm, else the population's."""
        ds = sorted(set(self.by_type[code]))
        own = {b - a for a, b in itertools.pairwise(ds) if b > a}
        if len(ds) >= 4:
            return own
        return own | set(self.gaps.get(code, []))

    def _clear_of_others(self, day: int) -> bool:
        j = bisect.bisect_left(self.taken_sorted, day)
        for t in self.taken_sorted[max(0, j - 1): j + 1]:
            if abs(day - t) < MIN_CLEARANCE_DAYS:
                return False
        return True

    def _take(self, day: int, code: str) -> None:
        self.taken.add(day)
        bisect.insort(self.taken_sorted, day)
        self.by_type[code].append(day)
        self._cands.clear()

    def candidates(self, code: str) -> list[int]:
        """Missed beats: days that split a gap of the type's series into two of its own gaps."""
        if code in self._cands:
            return self._cands[code]
        ds = sorted(set(self.by_type.get(code, [])))
        allowed = self._allowed_gaps(code)
        found = set()
        for a, b in itertools.pairwise(ds):
            for g1 in allowed:
                day = a + g1
                if (b - day) in allowed and self._free(day):
                    found.add(day)
        # One typical gap away from any encounter of the type: for series too short to have a rhythm, and for
        # every series once the record has no strict candidate left (`relaxed`).
        for anchor in ds if (len(ds) < 4 or self.relaxed) else ():
            for gap in self.gaps.get(code, []):
                for day in (anchor - gap, anchor + gap):
                    if self._free(day):
                        found.add(day)
        self._cands[code] = sorted(found)
        return self._cands[code]

    def _free(self, day: int) -> bool:
        return self.first < day < self.last and self._clear_of_others(day) and self._prior_note(day) is not None

    def _draw(self, rng: np.random.Generator, scope: str, index: int) -> Decoy | None:
        codes = [c for c in sorted(self.templates) if self.candidates(c)]
        if not codes and not self.relaxed:
            self.relaxed = True
            self._cands.clear()
            codes = [c for c in sorted(self.templates) if self.candidates(c)]
        if not codes:
            return None
        weights = np.array([len(self.templates[c]) for c in codes], dtype=float)
        code = codes[int(rng.choice(len(codes), p=weights / weights.sum()))]
        days = self.candidates(code)
        day = days[int(rng.integers(len(days)))]
        template = min(self.templates[code], key=lambda u: abs(u.start.date().toordinal() - day))
        return self._build(template, day, rng, scope, index)

    def forge(self, count: int, scope: str = "pool", scorer: Scorer | None = None, proposals: int = 24,
              select: str = "importance") -> list[Decoy]:
        """Forges up to `count` decoys; fewer when the record has no free day that passes the rules.

        With a `scorer` (the probability that a unit is a decoy, given the copy it sits in), each decoy is chosen
        among `proposals` drafts by importance resampling: a draft scored p gets weight (1 - p) / p, the density
        ratio of real to forged units, so the chosen decoys follow the distribution of real units more closely.
        With `select="best"`, the draft the scorer finds most real is kept instead.
        """
        rng = np.random.default_rng(self.key.seed("forge", self.person.pid, scope))
        made: list[Decoy] = []
        while len(made) < count:
            drafts = []
            for _ in range(proposals if scorer else 1):
                draft = self._draw(rng, scope, len(made))
                if draft is not None:
                    drafts.append(draft)
            if not drafts:
                break
            if scorer is None or len(drafts) == 1:
                chosen = drafts[0]
            elif select == "best":
                scores = [scorer(with_decoys(self.person, [*made, d]), d.unit.uid) for d in drafts]
                chosen = drafts[int(np.argmin(scores))]
            else:
                scores = np.array([scorer(with_decoys(self.person, [*made, d]), d.unit.uid) for d in drafts])
                scores = np.clip(scores, 1e-3, 1 - 1e-3)
                weights = np.minimum((1 - scores) / scores, 1e3)
                chosen = drafts[int(rng.choice(len(drafts), p=weights / weights.sum()))]
            made.append(chosen)
            self._take(chosen.unit.start.date().toordinal(), chosen.unit.type_code)
        return made

    def _build(self, template: Unit, day: int, rng: np.random.Generator, scope: str, index: int) -> Decoy:
        person, key = self.person, self.key
        delta = dt.timedelta(days=day - template.start.date().toordinal())
        unit_json = copy.deepcopy(_shift({"encounter": template.encounter, "children": template.children}, delta))
        new_day = dt.date.fromordinal(day)
        target = dt.datetime.combine(new_day, dt.time(12), dt.UTC).timestamp() / 86400.0
        prior = self._prior_note(day)
        prior_coded = {
            obs["code"]["coding"][0]["code"]: obs for obs in prior.observations() if "valueCodeableConcept" in obs
        } if prior else {}
        dropped_rx: set[str] = set()
        kept: list[dict] = []
        conditions: list[str] | None = None
        vaccines: list[str] | None = None
        for child in unit_json["children"]:
            kind = child["resourceType"]
            if kind == "Condition":
                conditions = conditions if conditions is not None else []
                if self._echoable(child):
                    kept.append(child)
                    conditions.append(child["code"].get("text", child["code"]["coding"][0]["display"]).lower())
                continue
            if kind == "Immunization":
                vaccines = vaccines if vaccines is not None else []
                if self._echoable(child):
                    kept.append(child)
                    vaccines.append(child["vaccineCode"].get("text", "").lower())
                continue
            if kind in DROPPED_CHILDREN:
                continue
            if kind == "MedicationRequest" and "medicationCodeableConcept" in child:
                code = child["medicationCodeableConcept"]["coding"][0]["code"]
                lo, hi = self.rx.get(code, (0, -1))
                if not lo < day < hi:
                    dropped_rx.add(child["medicationCodeableConcept"]["text"].strip().lower())
                    continue
            kept.append(child)
        unit_json["children"] = kept
        for child in kept:
            kind = child["resourceType"]
            if kind == "Observation":
                code = child["code"]["coding"][0]["code"]
                if "valueQuantity" in child and code in self.series:
                    v = self.series[code].draw(target, rng)
                    child["valueQuantity"]["value"] = _round_like(v, child["valueQuantity"]["value"])
                if "valueCodeableConcept" in child and code in prior_coded:
                    child["valueCodeableConcept"] = copy.deepcopy(prior_coded[code]["valueCodeableConcept"])
                for comp in child.get("component", []):
                    ckey = code + "|" + comp["code"]["coding"][0]["code"]
                    if "valueQuantity" in comp and ckey in self.series:
                        v = self.series[ckey].draw(target, rng)
                        comp["valueQuantity"]["value"] = _round_like(v, comp["valueQuantity"]["value"])
            elif kind in ("DocumentReference", "DiagnosticReport"):
                text = note_text(child)
                if text is not None:
                    prior_text = prior.note() if prior else None
                    set_note_text(child, rebuild_note(
                        text, prior_text or text, new_day, person.birth,
                        presenting_line(conditions) if conditions is not None else None,
                        given_line(vaccines) if vaccines is not None else None, dropped_rx))
        # Reports list their results; drop references to results that were not kept.
        kept_refs = {"urn:uuid:" + c["id"] for c in kept}
        for child in kept:
            if child["resourceType"] == "DiagnosticReport" and "result" in child:
                child["result"] = [r for r in child["result"] if r.get("reference") in kept_refs]
        mapping: dict[str, str] = {}
        for n, res in enumerate([unit_json["encounter"], *kept]):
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
    return Person(pid=person.pid, patient=person.patient, background=person.background, units=units,
                  daily=person.daily)
