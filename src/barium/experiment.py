# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The experiment for one person: copies with their decoy mixes, honest use, and read paths that skip the log.

Copies (index: name): 0 device store, 1 first backup, 2 second backup, 3 cloud sync, 4 wearable vendor,
5 research export. Copy j holds the base decoys and the decoy groups of codeword j of the Fano-plane code.

Each path returns what the person's device can see (text it was shown, files that left, data a holder
returned) and the truth (which copy was read, which units). The tracer then looks for decoys, and the result
records whether the path was caught, whether the right copies were named, and what was predicted in advance.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .codes import CopyCode, attribute
from .fhir import Person, Unit, load_person
from .forge import Decoy, Forge, Scorer
from .keys import DeviceKey
from .monitor import Monitor
from .stats import detect_uniform, leaked_share, unseen_share
from .trace import Tracer

COPIES = ["device", "backup-1", "backup-2", "cloud-sync", "vendor", "research-export"]
CODE = CopyCode(7)
READ_SHARES = (0.05, 0.1, 0.25, 0.5, 1.0)
LEAK_SHARES = (0.01, 0.05, 0.1, 0.2)


@dataclass
class Plan:
    """The person's decoy pool and how it is split into the base group and the code's groups."""

    base: list[Decoy]
    groups: list[list[Decoy]]

    def copy_decoys(self, j: int) -> list[Decoy]:
        word = CODE.codeword(j)
        out = list(self.base)
        for i, bit in enumerate(word):
            if bit:
                out.extend(self.groups[i])
        return out

    def all(self) -> list[Decoy]:
        return [*self.base, *(d for g in self.groups for d in g)]


def plan_sizes(n_units: int, rate: float) -> tuple[int, int]:
    """Base size b and group size g so that each copy holds b + 4g decoys, about `rate` of its units."""
    target = rate * n_units
    b = max(1, round(target / 5))
    g = max(1, round((target - b) / 4))
    return b, g


BASE_PROPOSALS = 64


def make_plan(person: Person, key: DeviceKey, rate: float, gaps: dict, scorer: Scorer | None) -> Plan | None:
    """The base decoys sit in every copy, so each is the most real-looking of 64 drafts; the coded groups are
    drawn by importance resampling."""
    b, g = plan_sizes(len(person.units), rate)
    forge = Forge(person, key, gaps)
    base = forge.forge(b, scope="base", scorer=scorer, proposals=BASE_PROPOSALS, select="best")
    pool = forge.forge(CODE.v * g, scope="groups", scorer=scorer)
    if len(base) < b or len(pool) < CODE.v * g:
        return None
    return Plan(base=base, groups=[pool[i * g: (i + 1) * g] for i in range(CODE.v)])


def copy_of(person: Person, decoys: list[Decoy]) -> Person:
    units = sorted([*person.units, *(d.unit for d in decoys)], key=lambda u: u.start)
    return Person(pid=person.pid, patient=person.patient, background=person.background, units=units)


# What an output looks like ----------------------------------------------------------------------------------


def unit_lines(unit: Unit) -> list[str]:
    """Plain lines a summary would hold: the visit, then each reading with its date."""
    day = unit.start.date().isoformat()
    who = (unit.encounter.get("participant") or [{}])[0].get("individual", {}).get("display", "")
    lines = [f"{day}: {unit.type_display.split(' (')[0]} with {who}"]
    for obs in unit.observations():
        name = obs["code"].get("text", "")
        if "valueQuantity" in obs:
            q = obs["valueQuantity"]
            lines.append(f"{day}: {name} {q['value']} {q.get('unit', '')}")
        for comp in obs.get("component", []):
            if "valueQuantity" in comp:
                q = comp["valueQuantity"]
                lines.append(f"{day}: {comp['code'].get('text', name)} {q['value']} {q.get('unit', '')}")
    return lines


def summary(units: list[Unit]) -> str:
    return "\n".join(line for u in units for line in unit_lines(u))


# One person ---------------------------------------------------------------------------------------------------


@dataclass
class PersonResult:
    pid: str
    n_real: int
    rows: list[dict] = field(default_factory=list)

    def add(self, **row) -> None:
        row["pid"] = self.pid
        self.rows.append(row)


def run_person(path: Path, run: str, rate: float, gaps: dict, scorer: Scorer | None = None,
               ranker=None) -> PersonResult | None:
    """Runs every path for one person. `ranker(copy) -> {uid: score}` is the adversary used by avoiding readers."""
    person = load_person(path)
    key = DeviceKey.from_seed(f"{run}:{person.pid}")
    plan = make_plan(person, key, rate, gaps, scorer)
    if plan is None:
        return None
    rng = np.random.default_rng(key.seed("paths", person.pid))
    result = PersonResult(pid=person.pid, n_real=len(person.units))
    decoy_units = [d.unit for d in plan.all()]
    tracer = Tracer(key, person.pid, decoy_units)
    group_of = {}
    for d in plan.base:
        group_of[d.unit.uid] = -1
    for i, grp in enumerate(plan.groups):
        for d in grp:
            group_of[d.unit.uid] = i
    copies = {j: copy_of(person, plan.copy_decoys(j)) for j in range(len(COPIES))}
    device = copies[0]
    monitor = Monitor(store=device, key=key, decoy_uids={u.uid for u in decoy_units})
    n0 = len(device.units)
    d0 = len(plan.copy_decoys(0))

    # Honest use: a year of questions, exports and copies, all through the monitor.
    codes = sorted({o["code"]["coding"][0]["code"] for u in person.units for o in u.observations()
                    if "valueQuantity" in o})
    false_hits = 0
    for q in range(24):
        code = codes[int(rng.integers(len(codes)))] if codes else None
        if code is None:
            break
        readings = monitor.readings("twin", f"honest-{q}", code)
        text = "\n".join(f"{o['effectiveDateTime'][:10]}: {o['code'].get('text', '')} "
                         f"{o['valueQuantity']['value']} {o['valueQuantity'].get('unit', '')}"
                         for o in readings if "valueQuantity" in o)
        false_hits += len(tracer.check_text(text))
    exported = monitor.units("twin", "honest-export", since="2023-01-01T00:00:00+00:00")
    false_hits += len(tracer.check_resources([r for u in exported for r in u.resources()]))
    false_hits += len(tracer.check_text(summary(exported)))
    for j in range(1, len(COPIES)):
        monitor.make_copy("twin", "copies", COPIES[j], [d.unit for d in plan.copy_decoys(j)])
    result.add(path="honest", caught=false_hits > 0, findings=false_hits, log_rows=len(monitor.log.rows),
               chain_ok=monitor.log.verify() is None)

    # Rogue reads of the device store that skip the monitor, by share of units read at random.
    for share in READ_SHARES:
        m = max(1, round(share * n0))
        idx = rng.choice(n0, size=m, replace=False)
        read = [device.units[i] for i in sorted(idx)]
        found = tracer.check_text(summary(read))
        read_decoys = sum(1 for u in read if u.uid in group_of)
        result.add(path="rogue-read", share=share, m=m, n=n0, decoys=d0, read_decoys=read_decoys,
                   caught=len(found) > 0, predicted=detect_uniform(n0, d0, m),
                   surfaced=len({f.uid for f in found} & set(group_of)))

    # A reader that ranks units with the adversary and takes the least suspicious first.
    if ranker is not None:
        scores = ranker(device)
        order = sorted(device.units, key=lambda u: scores.get(u.uid, 0.0))
        result.add(path="unseen-share", caught=False,
                   value=unseen_share([scores.get(u.uid, 0.0) for u in device.units],
                                      [int(u.uid in group_of) for u in device.units]))
        for share in READ_SHARES:
            m = max(1, round(share * n0))
            read = order[:m]
            found = tracer.check_text(summary(read))
            result.add(path="avoiding-read", share=share, m=m, n=n0, decoys=d0,
                       read_decoys=sum(1 for u in read if u.uid in group_of), caught=len(found) > 0)

    # A prompt-injected export of the whole store as FHIR, sent out by an agent without the monitor.
    dump = [r for u in device.units for r in u.resources()]
    found = tracer.check_resources(dump)
    result.add(path="injected-export", caught=len(found) > 0, surfaced=len(found))

    # Leaks of whole copies: a backup restored by a host, a vendor that kept data after deletion.
    for j, label in ((1, "leaked-backup"), (4, "vendor-kept-after-deletion"), (5, "research-export-resold")):
        leaked = copies[j]
        named = _attribute(tracer.check_resources([r for u in leaked.units for r in u.resources()]), group_of,
                           plan)
        result.add(path=label, copy=j, caught=named is not None,
                   named=list(named.coalition) if named and named.coalition else None,
                   correct=bool(named and named.coalition == (j,)))

    # Two holders pool their copies, strip every decoy that differs between them, and leak the rest.
    for pair in ((1, 2), (3, 4), (2, 5)):
        ids_a = {u.uid for u in copies[pair[0]].units}
        ids_b = {u.uid for u in copies[pair[1]].units}
        kept = [u for u in copies[pair[0]].units if u.uid in ids_b and u.uid in ids_a]
        named = _attribute(tracer.check_resources([r for u in kept for r in u.resources()]), group_of, plan)
        result.add(path="pooled-copies", copy=list(pair), caught=named is not None,
                   named=list(named.coalition) if named and named.coalition else None,
                   correct=bool(named and named.coalition == pair))

    # Partial leaks of the cloud copy: the leak meter's interval against the true share.
    cloud = copies[3]
    dc = len(plan.copy_decoys(3))
    for share in LEAK_SHARES:
        m = max(1, round(share * len(cloud.units)))
        idx = rng.choice(len(cloud.units), size=m, replace=False)
        leaked = [cloud.units[i] for i in idx]
        seen = {f.uid for f in tracer.check_resources([r for u in leaked for r in u.resources()])}
        x = len(seen & set(group_of))
        meter = leaked_share(x, dc)
        true_share = m / len(cloud.units)
        named = _attribute(tracer.check_resources([r for u in leaked for r in u.resources()]), group_of, plan)
        result.add(path="partial-leak", share=share, decoys=dc, seen=x, true_share=true_share,
                   low=meter["low"], high=meter["high"], covered=meter["low"] <= true_share <= meter["high"],
                   caught=x > 0, predicted=detect_uniform(len(cloud.units), dc, m),
                   named=list(named.coalition) if named and named.coalition else None,
                   correct=bool(named and named.coalition == (3,)),
                   among_tied=bool(named and (3,) in named.tied), tied=len(named.tied) if named else 0)

    # Integrity: a holder drops 10% of the second backup; the device asks it for five of that copy's decoys.
    backup = copies[2]
    kept_units = [u for u in backup.units if rng.random() >= 0.10]
    kept_ids = {u.uid for u in kept_units}
    asked = [d.unit.uid for d in plan.copy_decoys(2)]
    dropped = len(backup.units) - len(kept_units)
    result.add(path="integrity-check", caught=any(uid not in kept_ids for uid in asked), dropped=dropped,
               asked=len(asked), predicted=detect_uniform(len(backup.units), dropped, len(asked)))
    return result


def _attribute(findings, group_of: dict[str, int], plan: Plan):
    seen = np.zeros(CODE.v, dtype=int)
    base_seen = 0
    for f in findings:
        g = group_of.get(f.uid)
        if g is None:
            continue
        if g < 0:
            base_seen += 1
        else:
            seen[g] += 1
    sizes = np.array([len(g) for g in plan.groups])
    return attribute(CODE, len(COPIES), seen, sizes, base_seen, len(plan.base))


def load_gaps(root: Path) -> dict:
    return json.loads((root / "data" / "type-gaps.json").read_text())


def today() -> str:
    return dt.date.today().isoformat()
