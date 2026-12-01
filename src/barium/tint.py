# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The tint: a keyed shift of every reading, different in every copy, restored only by the device.

For a code whose readings vary by `s` beyond what the person's twin can predict (`barium.twin`), a reading in copy *j*
is shifted by `t` steps, with `t` uniform on -K..K and drawn by HMAC under the device key from the copy's name and the
reading's id. A step is one unit of the last printed digit, or several when that would give more than `LEVELS` steps. K
is the largest integer for which

- the standard deviation of the shift is at most a quarter of `s`: adding a variation a quarter the size of an existing
  one raises the total by 3%, where the desirable limit for laboratory imprecision (half of it) allows 12%;
- no reading moves by more than 2.5% of the code's typical size (5% for wearable readings).

Where even one unit would be too much, a keyed share of the readings moves by one unit and the rest stay, which keeps the
standard deviation at a quarter of `s`.

A reader without the key sees a number of the same form as the true one. The monitor subtracts the shift, so every
read that goes through it returns the exact value. Readings fixed by others in the same visit (body mass index from
weight and height, LDL from the other lipids) move with them, one measurement reported twice on a day, such as glucose
in a blood and in a serum panel, moves once, and series that are one measurement in several forms move together, so that
no relation between readings gives a shift away.
"""

from __future__ import annotations

import copy as copylib
from dataclasses import dataclass, field

import numpy as np

from .fhir import Person, Unit
from .keys import DeviceKey
from .readings import Precision, Reading, put, readings
from .twin import linked, unpredictable

MARKED_CATEGORIES = frozenset({"vital-signs", "laboratory", "exam", "activity"})
# Oxygen saturation sits against its ceiling of 100%, where a shift would stand out.
UNMARKED_CODES = frozenset({"2708-6", "59408-5", "daily|59408-5"})
SHARE = 0.25
CAP = 0.025
DAILY_CAP = 0.05
EDGE = 2.0
LEVELS = 30
LEAST_SHARE = 0.1

WEIGHT, HEIGHT, BMI = "29463-7", "8302-2", "39156-5"
TOTAL, TRIGLYCERIDES, HDL, LDL = "2093-3", "2571-8", "2085-9", "18262-6"


@dataclass
class Tint:
    """The shift plan of one person: widths per code, the readings left alone, and the readings fixed by others."""

    key: DeviceKey
    pid: str
    table: Precision
    width: dict[str, int]
    grain: dict[str, int]
    spread: dict[str, float]
    moved: dict[str, float] = field(default_factory=dict)
    skip: set[str] = field(default_factory=set)
    derived: dict[str, tuple] = field(default_factory=dict)

    # Planning ------------------------------------------------------------------------------------------------

    @classmethod
    def plan(cls, person: Person, key: DeviceKey, table: Precision, share: float = SHARE) -> Tint:
        values: dict[str, list[float]] = {}
        marked: dict[str, bool] = {}
        cap: dict[str, float] = {}
        rows = readings(person)
        for r in rows:
            values.setdefault(r.code, []).append(abs(r.value))
            marked[r.code] = r.category in MARKED_CATEGORIES and r.code not in UNMARKED_CODES
            cap[r.code] = DAILY_CAP if r.category == "activity" else CAP
        width: dict[str, int] = {}
        grain: dict[str, int] = {}
        spread: dict[str, float] = {}
        group = linked([r for r in rows if marked[r.code]], {r.code: 10.0 ** -table.places(r.code) for r in rows})
        own = unpredictable(rows, skip=group)
        moved: dict[str, float] = {}
        for code, sizes in values.items():
            mid = float(np.median(sizes))
            sd = own[code]
            if not np.isfinite(sd):
                sd = table.variation.get(code, 0.0) * mid
            spread[code] = sd
            ulp = 10.0 ** -table.places(code)
            most = cap[code] * mid / ulp if marked[code] else 0.0
            grain[code] = max(1, int(np.ceil(min(np.sqrt(3.0) * share * sd / ulp, most) / LEVELS)))
            # A shift uniform on -K..K has variance K(K+1)/3 steps.
            allowed = share * sd / (ulp * grain[code])
            width[code] = int(min((np.sqrt(1 + 12 * allowed**2) - 1) / 2, most / grain[code]))
            moved[code] = 1.0
            if width[code] == 0 and most >= 1.0 and allowed**2 >= LEAST_SHARE * 2 / 3:
                width[code], moved[code] = 1, min(1.0, np.floor(1.5e6 * allowed**2) / 1e6)
            if code in group:
                width[code] = 0
        tint = cls(key=key, pid=person.pid, table=table, width=width, grain=grain, spread=spread, moved=moved)
        for r in rows:
            reach = width[r.code] * tint.step(r.code)
            if reach > EDGE * cap[r.code] * abs(r.value) or (r.unit == "%" and r.value + reach > 100.0):
                tint.skip.add(r.rid)
        tint._find_derived(rows)
        at = {(r.code, r.when): r.rid for r in rows}
        for r in rows:
            if r.code in group:
                anchor, slope = group[r.code]
                rid = at.get((anchor, r.when))
                if rid is not None:
                    tint.derived[r.rid] = ("linked", rid, anchor, slope)
        return tint

    def _find_derived(self, rows: list[Reading]) -> None:
        # One measurement reported twice on a day: same unit, same value to the last digit.
        first: dict[tuple[str, str], list[Reading]] = {}
        for r in rows:
            if r.unit_uid is None or self.width.get(r.code, 0) == 0 or r.rid in self.skip:
                continue
            group = first.setdefault((r.when[:10], r.unit), [])
            twin = next((g for g in group if abs(g.value - r.value) <= 1.01 * max(self.ulp(g.code), self.ulp(r.code))),
                        None)
            if twin is None:
                group.append(r)
            else:
                self.derived[r.rid] = ("same", twin.rid, twin.code)
        visits: dict[str, dict[str, Reading]] = {}
        for r in rows:
            if r.unit_uid is not None:
                visits.setdefault(r.unit_uid, {}).setdefault(r.code, r)
        for by_code in visits.values():
            if WEIGHT in by_code and BMI in by_code and HEIGHT in by_code:
                height = by_code[HEIGHT].value / 100.0
                if height > 0:
                    self.derived[by_code[BMI].rid] = ("bmi", by_code[WEIGHT].rid, height)
            if all(c in by_code for c in (TOTAL, TRIGLYCERIDES, HDL, LDL)):
                total, tri, hdl, ldl = (by_code[c].value for c in (TOTAL, TRIGLYCERIDES, HDL, LDL))
                if abs(total - hdl - tri / 5.0 - ldl) <= 1.5:
                    self.derived[by_code[LDL].rid] = ("ldl", by_code[TOTAL].rid, by_code[TRIGLYCERIDES].rid,
                                                      by_code[HDL].rid)

    # Shifts --------------------------------------------------------------------------------------------------

    def ulp(self, code: str) -> float:
        """One unit of the last printed digit."""
        return 10.0 ** -self.table.places(code)

    def step(self, code: str) -> float:
        """The size of one step of the shift."""
        return self.grain.get(code, 1) * self.ulp(code)

    def reach(self, code: str, rid: str) -> int:
        """K for one reading: 0 when it is left alone or fixed by others."""
        return 0 if rid in self.skip or rid in self.derived else self.width.get(code, 0)

    def share(self, code: str) -> float:
        """The share of a code's readings that the key moves at all: 1 unless one unit is already a lot."""
        return self.moved.get(code, 1.0)

    def relative_sd(self, code: str) -> float:
        """The standard deviation of a code's shift, in units of what the twin cannot predict about it."""
        k = self.width.get(code, 0)
        if k == 0 or not self.spread[code] > 0:
            return 0.0
        return float(np.sqrt(self.share(code) * k * (k + 1) / 3)) * self.step(code) / self.spread[code]

    def draw(self, copy: str, code: str, rid: str) -> int:
        """The shift of an independent reading in one copy, in steps."""
        k = self.reach(code, rid)
        if k == 0:
            return 0
        raw = self.key.prf("tint", self.pid, copy, rid)
        if int.from_bytes(raw[8:16], "big") >= self.share(code) * 2.0**64:
            return 0
        return int.from_bytes(raw[:8], "big") % (2 * k + 1) - k

    def furthest(self, code: str, rid: str) -> float:
        """How far a reading can move, fixed ones included, in its own unit."""
        rule = self.derived.get(rid)
        if rule is None:
            return self.reach(code, rid) * self.step(code)
        if rule[0] == "same":
            return self.reach(rule[2], rule[1]) * self.step(rule[2])
        if rule[0] == "linked":
            return abs(rule[3]) * self.reach(rule[2], rule[1]) * self.step(rule[2])
        if rule[0] == "bmi":
            return self.width.get(WEIGHT, 0) * self.step(WEIGHT) / rule[2] ** 2
        return sum(self.width.get(c, 0) * self.step(c) for c in (TOTAL, HDL, TRIGLYCERIDES))

    def shifts(self, copy: str, rows: list[Reading]) -> list[int]:
        """The shift of every reading in one copy, in units of its last printed digit, the fixed ones included."""
        out = []
        for r in rows:
            rule = self.derived.get(r.rid)
            if rule is None:
                out.append(self.draw(copy, r.code, r.rid) * self.grain.get(r.code, 1))
            else:
                out.append(round(self._moved_by(copy, rule) / self.ulp(r.code)))
        return out

    def _moved_by(self, copy: str, rule: tuple) -> float:
        """How far a reading fixed by others moves, in the reading's own unit."""
        if rule[0] == "same":
            _, rid, code = rule
            return self.draw(copy, code, rid) * self.step(code)
        if rule[0] == "linked":
            _, rid, code, slope = rule
            return slope * self.draw(copy, code, rid) * self.step(code)
        if rule[0] == "bmi":
            _, wid, height = rule
            return self._shift(copy, WEIGHT, wid) / height**2
        _, tid, gid, hid = rule
        return (self._shift(copy, TOTAL, tid) - self._shift(copy, HDL, hid)
                - self._shift(copy, TRIGLYCERIDES, gid) / 5.0)

    def _shift(self, copy: str, code: str, rid: str) -> float:
        rule = self.derived.get(rid)
        return self._moved_by(copy, rule) if rule else self.draw(copy, code, rid) * self.step(code)

    # Copies --------------------------------------------------------------------------------------------------

    def _moved(self, copy: str, person: Person, sign: int, only: set[str] | None) -> Person:
        out = Person(
            pid=person.pid, patient=person.patient, background=person.background,
            units=[Unit(encounter=u.encounter, children=[copylib.deepcopy(c) if c["resourceType"] == "Observation"
                                                         else c for c in u.children]) for u in person.units],
            daily=copylib.deepcopy(person.daily))
        rows = readings(out)
        for r, t in zip(rows, self.shifts(copy, rows), strict=True):
            if t and (only is None or r.unit_uid is None or r.unit_uid in only):
                put(r.quantity, r.value + sign * t * self.ulp(r.code), self.table.places(r.code))
        return out

    def apply(self, copy: str, person: Person, only: set[str] | None = None) -> Person:
        """The copy's version of the record. `only` limits the tint to the given units (the real ones)."""
        return self._moved(copy, person, +1, only)

    def restore(self, copy: str, person: Person, only: set[str] | None = None) -> Person:
        """The exact record behind a copy's version."""
        return self._moved(copy, person, -1, only)
