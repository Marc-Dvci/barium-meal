# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The reference monitor: the one path to the record that the person's device trusts.

Every read through the monitor writes a log row before the result is returned, and every decoy is removed from
the result. A legitimate reader therefore never sees a decoy, and a decoy can only leave the store by a path that
skipped the monitor. The monitor also writes the copies the person makes (backups, syncs), each with its own
decoy mix, and logs that it made them.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from .fhir import Person, Unit, parse_time
from .keys import DeviceKey
from .log import AccessLog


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
    log: AccessLog = field(default_factory=AccessLog)
    clock: Clock = field(default_factory=Clock)

    def is_decoy(self, unit: Unit) -> bool:
        return unit.uid in self.decoy_uids or self.key.is_decoy_id(self.store.pid, unit.uid)

    def _record(self, actor: str, tool: str, args: dict, units: list[Unit], session: str) -> None:
        ids = [r["id"] for u in units for r in u.resources()]
        self.log.append(actor=actor, tool=tool, args=args, result_ids=ids, session_id=session,
                        subject_ref="Patient/" + self.store.pid, ts=self.clock.tick())

    def units(self, actor: str, session: str, *, since: str | None = None, until: str | None = None,
              type_code: str | None = None) -> list[Unit]:
        """Encounter units in a period, optionally of one type. Logged; decoys removed."""
        lo = parse_time(since) if since else None
        hi = parse_time(until) if until else None
        out = [
            u for u in self.store.units
            if not self.is_decoy(u)
            and (lo is None or u.start >= lo)
            and (hi is None or u.start < hi)
            and (type_code is None or u.type_code == type_code)
        ]
        self._record(actor, "units", {"since": since, "until": until, "type": type_code}, out, session)
        return out

    def readings(self, actor: str, session: str, code: str) -> list[dict]:
        """Every observation of one code, oldest first. Logged; decoys removed."""
        units = [u for u in self.store.units if not self.is_decoy(u)]
        hits = [(u, o) for u in units for o in u.observations() if o["code"]["coding"][0]["code"] == code]
        self._record(actor, "readings", {"code": code}, [u for u, _ in hits], session)
        return [o for _, o in hits]

    def latest(self, actor: str, session: str, code: str) -> dict | None:
        found = self.readings(actor, session, code)
        return found[-1] if found else None

    def make_copy(self, actor: str, session: str, name: str, decoys: list[Unit]) -> Person:
        """Writes a copy for a holder (a backup, a sync, a vendor) with its own decoys, and logs it."""
        real = [u for u in self.store.units if not self.is_decoy(u)]
        units = sorted([*real, *decoys], key=lambda u: u.start)
        copy = Person(pid=self.store.pid, patient=self.store.patient, background=self.store.background,
                      units=units)
        self._record(actor, "copy:" + name, {"copy": name}, units, session)
        return copy
