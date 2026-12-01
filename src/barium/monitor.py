# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The reference monitor: the one path to the record that the person's device trusts.

The store at rest is a copy like any other: its readings are tinted and decoy visits sit among the real ones. Every
read through the monitor writes a log row, removes the decoys and restores the exact readings before it returns.
A legitimate reader therefore never sees a decoy or a shifted reading, and a decoy or a shifted reading can only leave
by a path that skipped the monitor. The monitor also writes the copies the person makes (backups, syncs, exports), each
with its own tint and decoys, and logs that it made them.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from .fhir import Person, Unit, parse_time
from .keys import DeviceKey
from .log import AccessLog
from .readings import Reading, readings
from .tint import Tint


@dataclass
class Clock:
    """A simulated clock so that runs are reproducible."""

    now: dt.datetime = dt.datetime(2026, 1, 5, 9, 0, tzinfo=dt.UTC)

    def tick(self, seconds: int = 1) -> str:
        self.now += dt.timedelta(seconds=seconds)
        return self.now.isoformat().replace("+00:00", "Z")


@dataclass
class Monitor:
    """Mediates every legitimate read of one person's store."""

    store: Person
    key: DeviceKey
    decoy_uids: set[str]
    tint: Tint | None = None
    name: str = "device"
    log: AccessLog = field(default_factory=AccessLog)
    clock: Clock = field(default_factory=Clock)
    _clear: Person | None = field(default=None, repr=False)

    def is_decoy(self, unit: Unit) -> bool:
        return unit.uid in self.decoy_uids or self.key.is_decoy_id(self.store.pid, unit.uid)

    def clear(self) -> Person:
        """The exact record behind the store, for the monitor's own use: decoys out, readings restored."""
        if self._clear is None:
            real = Person(pid=self.store.pid, patient=self.store.patient, background=self.store.background,
                          units=[u for u in self.store.units if not self.is_decoy(u)], daily=self.store.daily)
            self._clear = self.tint.restore(self.name, real) if self.tint else real
        return self._clear

    def _record(self, actor: str, tool: str, args: dict, ids: list[str], session: str) -> None:
        self.log.append(actor=actor, tool=tool, args=args, result_ids=ids, session_id=session,
                        subject_ref="Patient/" + self.store.pid, ts=self.clock.tick())

    def units(self, actor: str, session: str, *, since: str | None = None, until: str | None = None,
              type_code: str | None = None) -> list[Unit]:
        """Encounter units in a period, optionally of one type. Logged."""
        lo = parse_time(since) if since else None
        hi = parse_time(until) if until else None
        out = [
            u for u in self.clear().units
            if (lo is None or u.start >= lo)
            and (hi is None or u.start < hi)
            and (type_code is None or u.type_code == type_code)
        ]
        ids = [r["id"] for u in out for r in u.resources()]
        self._record(actor, "units", {"since": since, "until": until, "type": type_code}, ids, session)
        return out

    def readings(self, actor: str, session: str, code: str) -> list[Reading]:
        """Every reading of one code, oldest first. Logged."""
        hits = [r for r in readings(self.clear()) if r.code == code]
        self._record(actor, "readings", {"code": code}, [r.rid for r in hits], session)
        return sorted(hits, key=lambda r: r.when)

    def latest(self, actor: str, session: str, code: str) -> Reading | None:
        found = self.readings(actor, session, code)
        return found[-1] if found else None

    def make_copy(self, actor: str, session: str, name: str, decoys: list[Unit]) -> Person:
        """Writes a copy for a holder (a backup, a sync, an export) with its own tint and decoys, and logs it."""
        tinted = self.tint.apply(name, self.clear()) if self.tint else self.clear()
        units = sorted([*tinted.units, *decoys], key=lambda u: u.start)
        copy = Person(pid=self.store.pid, patient=self.store.patient, background=self.store.background,
                      units=units, daily=tinted.daily)
        self._record(actor, "copy:" + name, {"copy": name}, [r["id"] for u in units for r in u.resources()], session)
        return copy
