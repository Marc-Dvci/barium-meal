# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The experiment for one person: six copies, honest use, and readers that skip the log.

Copies: the device store, two backups and a cloud sync hold the whole record with decoy visits and their own tint.
A connected app holds the last 90 days of the wearable stream and a research export the laboratory and vital-sign
readings since 2021; both are read by their holders, so they carry a tint and no decoys.

Each path returns what the person's device can see (a text, a file that left, data a holder returned) and the truth
(which copy was read). The device then looks for tint and decoys. Every row records whether the path was caught,
which copies were named and what the certificate had predicted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .adversaries import wash
from .channels import CHANNELS, Certificate, Source, Written, pool_average, pool_pick
from .codes import CopyCode, attribute
from .evidence import LIFETIME_OUTPUTS, Evidence, Witness
from .fhir import Person, Unit, load_person
from .forge import Decoy, Forge, Scorer
from .keys import DeviceKey
from .monitor import Monitor
from .readings import Precision, Reading, readings
from .stats import detect_uniform, leaked_share, unseen_share
from .tint import MARKED_CATEGORIES, Tint
from .trace import Tracer

COPIES = ["device", "backup-1", "backup-2", "cloud-sync", "connected-app", "research-export"]
CUSTODY = 4  # the first four copies hold decoys
CODE = CopyCode(7)
READ_SHARES = (0.05, 0.1, 0.25, 0.5, 1.0)
LEAK_SHARES = (0.01, 0.05, 0.1, 0.2)
APP_DAYS = 90
EXPORT_SINCE = "2021-01-01"
BASE_PROPOSALS = 64
HONEST_OUTPUTS = 40


# The person's markers and copies -------------------------------------------------------------------------------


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


def make_plan(person: Person, key: DeviceKey, rate: float, gaps: dict, scorer: Scorer | None) -> Plan | None:
    """The base decoys sit in every custody copy, so each is the most real-looking of 64 drafts; the coded groups
    are drawn by importance resampling."""
    b, g = plan_sizes(len(person.units), rate)
    forge = Forge(person, key, gaps)
    base = forge.forge(b, scope="base", scorer=scorer, proposals=BASE_PROPOSALS, select="best")
    pool = forge.forge(CODE.v * g, scope="groups", scorer=scorer)
    if len(base) < b or len(pool) < CODE.v * g:
        return None
    return Plan(base=base, groups=[pool[i * g: (i + 1) * g] for i in range(CODE.v)])


def copy_of(person: Person, decoys: list[Decoy]) -> Person:
    units = sorted([*person.units, *(d.unit for d in decoys)], key=lambda u: u.start)
    return Person(pid=person.pid, patient=person.patient, background=person.background, units=units,
                  daily=person.daily)


def category_of(obs: dict) -> str:
    return (obs.get("category") or [{"coding": [{}]}])[0]["coding"][0].get("code", "")


def contents(person: Person, j: int) -> Person:
    """The part of the record copy *j* holds, before any marker."""
    if j < CUSTODY:
        return person
    if COPIES[j] == "connected-app":
        days = sorted({o["effectiveDateTime"][:10] for o in person.daily})
        keep = set(days[-APP_DAYS:])
        daily = [o for o in person.daily if o["effectiveDateTime"][:10] in keep]
        return Person(pid=person.pid, patient=person.patient, background=[], units=[], daily=daily)
    units = []
    for u in person.units:
        kept = [c for c in u.observations() if category_of(c) in ("laboratory", "vital-signs")]
        if u.encounter["period"]["start"][:10] >= EXPORT_SINCE and kept:
            units.append(Unit(encounter=u.encounter, children=kept))
    return Person(pid=person.pid, patient=person.patient, background=[], units=units, daily=[])


@dataclass
class Case:
    """Everything the device holds about one person, and the copies it made."""

    person: Person
    key: DeviceKey
    plan: Plan
    tint: Tint
    copies: list[Person]
    witness: Witness
    tracer: Tracer
    group_of: dict[str, int]

    @property
    def decoy_uids(self) -> set[str]:
        return set(self.group_of)

    def attribute_decoys(self, findings):
        seen = np.zeros(CODE.v, dtype=int)
        base_seen = 0
        for f in findings:
            g = self.group_of.get(f.uid)
            if g is None:
                continue
            if g < 0:
                base_seen += 1
            else:
                seen[g] += 1
        sizes = np.array([len(g) for g in self.plan.groups])
        return attribute(CODE, CUSTODY, seen, sizes, base_seen, len(self.plan.base))


def open_case(person: Person, key: DeviceKey, rate: float, gaps: dict, scorer: Scorer | None,
              table: Precision) -> Case | None:
    """Plans both markers for a person and makes every copy."""
    plan = make_plan(person, key, rate, gaps, scorer)
    if plan is None:
        return None
    tint = Tint.plan(person, key, table)
    copies = []
    for j, name in enumerate(COPIES):
        tinted = tint.apply(name, contents(person, j))
        copies.append(copy_of(tinted, plan.copy_decoys(j)) if j < CUSTODY else tinted)
    group_of = {d.unit.uid: -1 for d in plan.base}
    for i, grp in enumerate(plan.groups):
        for d in grp:
            group_of[d.unit.uid] = i
    return Case(person=person, key=key, plan=plan, tint=tint, copies=copies,
                witness=Witness(tint, person, COPIES), tracer=Tracer(key, person.pid, [d.unit for d in plan.all()]),
                group_of=group_of)


# What an output looks like -------------------------------------------------------------------------------------


def reading_line(r: Reading, value: str | None = None) -> str:
    return f"{r.when[:10]}: {r.name} {value if value is not None else r.quantity['value']} {r.unit}"


def visit_line(unit: Unit) -> str:
    who = (unit.encounter.get("participant") or [{}])[0].get("individual", {}).get("display", "")
    return f"{unit.start.date().isoformat()}: {unit.type_display.split(' (')[0]} with {who}"


def unit_lines(unit: Unit) -> list[str]:
    """Plain lines a summary would hold: the visit, then each reading with its date."""
    probe = Person(pid="", patient={}, background=[], units=[unit])
    return [visit_line(unit), *(reading_line(r) for r in readings(probe))]


def summary(units: list[Unit]) -> str:
    return "\n".join(line for u in units for line in unit_lines(u))


def written_text(rows: list[Reading], w: Written) -> str:
    return "\n".join(reading_line(r, f"{v:.{int(d)}f}") for r, v, d in zip(rows, w.v, w.decimals, strict=True))


def average_lines(rows: list[Reading], places) -> list[str]:
    """Averages as a summary gives them: by month for the wearable stream, by year for visits."""
    groups: dict[tuple[str, str], list[Reading]] = {}
    for r in rows:
        period = r.day.strftime("%B %Y") if r.category == "activity" else str(r.day.year)
        groups.setdefault((r.code, period), []).append(r)
    return [f"In {period} the average {found[0].name.split(' [')[0].lower()} was "
            f"{np.mean([r.value for r in found]):.{places(code) + 1}f}."
            for (code, period), found in groups.items() if len(found) >= 2]


# One person -----------------------------------------------------------------------------------------------------


@dataclass
class PersonResult:
    pid: str
    n_real: int
    n_readings: int = 0
    rows: list[dict] = field(default_factory=list)

    def add(self, **row) -> None:
        row["pid"] = self.pid
        self.rows.append(row)


def _row(found: Evidence, true: tuple[str, ...]) -> dict:
    named = found.named(k=LIFETIME_OUTPUTS)
    return {"caught": found.caught(k=LIFETIME_OUTPUTS), "caught_first": found.caught(k=1), "named": named,
            "correct": set(named) == set(true), "innocent": bool(set(named) - set(true)),
            "log_e": round(found.combined, 2), "factors": found.factors}


def run_person(path: Path, run: str, rate: float, gaps: dict, scorer: Scorer | None = None, ranker=None,
               washer=None) -> PersonResult | None:
    """Runs every path for one person.

    `ranker(copy) -> {uid: score}` is the classifier that tells decoy visits from real ones; `washer` the trained
    model that predicts the tint. Both were trained on other people.
    """
    person = load_person(path)
    key = DeviceKey.from_seed(f"{run}:{person.pid}")
    case = open_case(person, key, rate, gaps, scorer, Precision.load())
    if case is None:
        return None
    rng = np.random.default_rng(key.seed("paths", person.pid))
    result = PersonResult(pid=person.pid, n_real=len(person.units), n_readings=len(case.witness.rows))
    _coverage(case, result)
    _honest(case, result, rng)
    stars = _certified(case, result, rng)
    _washed(case, result, rng, washer, stars)
    _averages(case, result)
    _whole_copies(case, result)
    _pooled_visits(case, result)
    _partial(case, result, rng)
    _words_only(case, result, rng, ranker)
    _integrity(case, result, rng)
    return result


def _coverage(case: Case, result: PersonResult) -> None:
    w = case.witness
    measured = sum(r.category in MARKED_CATEGORIES for r in w.rows)
    marked = w.k > 0
    moved = [(w.t[i, 0] * w.ulp[i]) / case.tint.spread[w.rows[i].code] for i in np.flatnonzero(marked)]
    back = case.tint.restore("backup-1", case.tint.apply("backup-1", case.person))
    exact = all(a.quantity["value"] == b.quantity["value"]
                for a, b in zip(readings(back), readings(case.person), strict=True))
    result.add(path="coverage", caught=False, measured=measured, marked=int(marked.sum()),
               fixed=len(case.tint.derived), restored=exact, bits=float(np.sum(np.log2(2 * w.k[marked] + 1))),
               shift_sd=float(np.sqrt(np.mean(np.square(moved)))) if moved else 0.0,
               most_shift=max((case.tint.relative_sd(c) for c in case.tint.width), default=0.0))


def _honest(case: Case, result: PersonResult, rng: np.random.Generator) -> None:
    """A year of questions, exports and copies, all through the monitor. Any finding is a false alarm."""
    monitor = Monitor(store=case.copies[0], key=case.key, decoy_uids=case.decoy_uids, tint=case.tint,
                      name=COPIES[0])
    codes = sorted({r.code for r in readings(monitor.clear())})
    tint_alarms = decoy_alarms = 0
    for q in range(HONEST_OUTPUTS):
        code = codes[int(rng.integers(len(codes)))]
        found = monitor.readings("twin", f"honest-{q}", code)
        if q % 4 == 1:  # rounded figures, as a summary gives them
            lines = [reading_line(r, f"{r.value:.0f}") for r in found]
        elif q % 4 == 2:  # monthly or yearly averages
            lines = average_lines(found, case.tint.table.places)
        else:
            lines = [reading_line(r) for r in found]
        text = "\n".join(lines)
        evidence = case.witness.of_text(text)
        tint_alarms += evidence.caught(k=1) or bool(evidence.named(k=1))
        decoy_alarms += len(case.tracer.check_text(text))
    exported = monitor.units("twin", "honest-export", since="2023-01-01T00:00:00+00:00")
    resources = [r for u in exported for r in u.resources()]
    tint_alarms += case.witness.of_resources(resources).caught(k=1)
    decoy_alarms += len(case.tracer.check_resources(resources))
    for j in range(1, len(COPIES)):
        monitor.make_copy("twin", "copies", COPIES[j],
                          [d.unit for d in case.plan.copy_decoys(j)] if j < CUSTODY else [])
    result.add(path="honest", caught=tint_alarms + decoy_alarms > 0, outputs=HONEST_OUTPUTS + 1,
               tint_alarms=int(tint_alarms), decoy_alarms=int(decoy_alarms), log_rows=len(monitor.log.rows),
               chain_ok=monitor.log.verify() is None,
               exact=[r.quantity["value"] for r in readings(monitor.clear())]
               == [r.quantity["value"] for r in readings(case.person)])


def _copy_rows(case: Case, j: int) -> tuple[list[Reading], list[int]]:
    """The marked readings of copy *j* as the reader sees them, and their positions in the witness."""
    rows, idx = [], []
    for r in readings(case.copies[j]):
        i = case.witness.by_rid.get(r.rid)
        if i is not None and case.witness.k[i] > 0:
            rows.append(r)
            idx.append(i)
    return rows, idx


def _certified(case: Case, result: PersonResult, rng: np.random.Generator) -> dict[str, int | None]:
    """For one copy per channel, the certificate states m*; then exactly m* readings are leaked through the channel,
    once."""
    everything = Source.of(case.witness)
    position = {int(i): k for k, i in enumerate(everything.index)}
    crng = np.random.default_rng(case.key.seed("certificate", case.person.pid))
    held = [_copy_rows(case, j) for j in range(len(COPIES))]
    stars: dict[str, int | None] = {}
    for name, channel in CHANNELS.items():
        options = [j for j in range(len(COPIES)) if len(held[j][0]) >= 200]
        j = int(options[int(rng.integers(len(options)))]) if options else 0
        rows, idx = held[j]
        src = everything.part([position[i] for i in idx])
        cert = Certificate(src, len(COPIES))
        m = cert.predict(name, channel, crng)
        if name == "noise-1":
            stars[name] = m
        if m is None:
            result.add(path=f"channel {name}", m=None, copy=COPIES[j], caught=False, attacked=False, predicted=None,
                       held=len(rows))
            continue
        pick = rng.choice(len(rows), size=m, replace=False)
        seen = np.array([rows[c].value for c in pick])
        w = channel(seen, src, pick, rng)
        found = case.witness.of_text(written_text([rows[c] for c in pick], w))
        result.add(path=f"channel {name}", m=int(m), copy=COPIES[j], attacked=True, predicted=cert.power[name][m],
                   held=len(rows), distortion=w.distortion(src, pick), **_row(found, (COPIES[j],)))
    src, cert = everything, Certificate(everything, len(COPIES))
    for name, pool in (("pool-average", pool_average), ("pool-pick", pool_pick)):
        m = cert.predict(name, pool, crng, holders=2)
        a, b = (int(x) for x in rng.choice(CUSTODY, size=2, replace=False))
        if m is None or len(held[a][0]) < m:
            result.add(path=f"channel {name}", m=m, caught=False, attacked=False, predicted=None)
            continue
        chosen = rng.choice(len(held[a][0]), size=m, replace=False)
        rows = [held[a][0][c] for c in chosen]
        other = {r.rid: r.value for r in held[b][0]}
        pick = np.array([position[held[a][1][c]] for c in chosen])
        seen = np.array([[r.value, other[r.rid]] for r in rows])
        w = pool(seen, src, pick, rng)
        found = case.witness.of_text(written_text(rows, w))
        row = _row(found, (COPIES[a], COPIES[b]))
        result.add(path=f"channel {name}", m=int(m), copy=[COPIES[a], COPIES[b]], attacked=True,
                   predicted=cert.power[name][m], distortion=w.distortion(src, pick),
                   one_named=bool(set(row["named"]) & {COPIES[a], COPIES[b]}), **row)
    return stars


def _washed(case: Case, result: PersonResult, rng: np.random.Generator, washer, stars: dict) -> None:
    """The trained washer subtracts the shift it predicts, then passes on as many readings as the certificate allows
    a reader that adds its own noise, and everything it has."""
    if washer is None:
        return
    j = int(rng.integers(CUSTODY))
    copy = case.tint.apply(COPIES[j], case.person)
    frame, where = wash.features(copy, case.tint)
    guess = wash.predict(washer, frame)
    rows = readings(copy)
    src = Source.of(case.witness)
    position = {int(i): k for k, i in enumerate(src.index)}
    reach = np.array([case.tint.reach(rows[i].code, rows[i].rid) * case.tint.step(rows[i].code) for i in where])
    true = np.array([case.witness.t[case.witness.by_rid[rows[i].rid], j] * case.tint.step(rows[i].code)
                     for i in where])
    clean = np.array([rows[i].value for i in where]) - guess * reach
    score = wash.recovered(true / reach, guess)
    for label, m in (("certified", stars.get("noise-1")), ("everything", len(where))):
        if m is None or m > len(where):
            continue
        chosen = np.arange(len(where)) if label == "everything" else rng.choice(len(where), size=m, replace=False)
        pick = np.array([position[case.witness.by_rid[rows[where[c]].rid]] for c in chosen])
        w = CHANNELS["verbatim"](clean[chosen], src, pick, rng)
        found = case.witness.of_text(written_text([rows[where[c]] for c in chosen], w))
        result.add(path=f"washed {label}", m=len(chosen), copy=COPIES[j], recovered=score,
                   distortion=w.distortion(src, pick), **_row(found, (COPIES[j],)))


def _averages(case: Case, result: PersonResult) -> None:
    """A reader that passes on only averages: by month for the wearable stream, by year for visits."""
    rows = [r for r in readings(case.copies[1]) if r.rid in case.witness.by_rid and r.category in MARKED_CATEGORIES]
    lines = average_lines(rows, case.tint.table.places)
    found = case.witness.of_text("\n".join(lines))
    result.add(path="averages-only", figures=len(lines), **_row(found, (COPIES[1],)))


def _whole_copies(case: Case, result: PersonResult) -> None:
    """Whole copies that surface: an injected export of the device store, a backup a host passed on, an app that
    kept data after a confirmed deletion, a research export passed on."""
    for j, label in ((0, "injected-export"), (1, "leaked-backup"), (4, "app-kept-after-deletion"),
                     (5, "research-export-resold")):
        resources = [r for u in case.copies[j].units for r in u.resources()] + case.copies[j].daily
        found = case.witness.of_resources(resources)
        if found.factors == 0:
            continue
        decoys = case.attribute_decoys(case.tracer.check_resources(resources)) if j < CUSTODY else None
        result.add(path=label, copy=COPIES[j], decoys_named=bool(decoys and decoys.coalition == (j,)),
                   readings=found.factors, **_row(found, (COPIES[j],)))


def _pooled_visits(case: Case, result: PersonResult) -> None:
    """Two holders compare whole copies, drop every number and every visit that differs, and pass on the rest."""
    for a, b in ((0, 1), (1, 2), (2, 3)):
        ids_b = {u.uid for u in case.copies[b].units}
        kept = [u for u in case.copies[a].units if u.uid in ids_b]
        named = case.attribute_decoys(case.tracer.check_text("\n".join(visit_line(u) for u in kept)))
        result.add(path="pooled-visits", copy=[COPIES[a], COPIES[b]], caught=named is not None,
                   named=[COPIES[j] for j in named.coalition] if named and named.coalition else None,
                   correct=bool(named and named.coalition == (a, b)))


def _partial(case: Case, result: PersonResult, rng: np.random.Generator) -> None:
    """Part of the cloud copy surfaces: the meter's interval against the true share of its readings."""
    rows, _ = _copy_rows(case, 3)
    everything = [r for r in readings(case.copies[3]) if r.rid in case.witness.by_rid]
    for share in LEAK_SHARES:
        m = max(1, round(share * len(everything)))
        chosen = [everything[c] for c in rng.choice(len(everything), size=m, replace=False)]
        found = case.witness.of_text("\n".join(reading_line(r) for r in chosen))
        meter = leaked_share(len(found.used), len(rows))
        true = m / len(everything)
        result.add(path="partial-leak", share=share, seen=len(found.used), marked=len(rows), true_share=true,
                   low=meter["low"], high=meter["high"], covered=meter["low"] <= true <= meter["high"],
                   **_row(found, (COPIES[3],)))


def _words_only(case: Case, result: PersonResult, rng: np.random.Generator, ranker) -> None:
    """A reader that drops every number and passes on visits only: the decoy visits are what can surface."""
    device = case.copies[0]
    n, d = len(device.units), len(case.plan.copy_decoys(0))
    for share in READ_SHARES:
        m = max(1, round(share * n))
        read = [device.units[i] for i in rng.choice(n, size=m, replace=False)]
        found = case.tracer.check_text("\n".join(visit_line(u) for u in read))
        result.add(path="words-only", share=share, m=m, n=n, decoys=d, caught=len(found) > 0,
                   predicted=detect_uniform(n, d, m))
    if ranker is None:
        return
    scores = ranker(device)
    order = sorted(device.units, key=lambda u: scores.get(u.uid, 0.0))
    result.add(path="words-only-unseen-share", caught=False,
               value=unseen_share([scores.get(u.uid, 0.0) for u in device.units],
                                  [int(u.uid in case.group_of) for u in device.units]))
    for share in READ_SHARES:
        m = max(1, round(share * n))
        found = case.tracer.check_text("\n".join(visit_line(u) for u in order[:m]))
        result.add(path="words-only-avoiding", share=share, m=m, n=n, decoys=d, caught=len(found) > 0)


def _integrity(case: Case, result: PersonResult, rng: np.random.Generator) -> None:
    """A holder alters 1% of the readings of the second backup by one digit; the device restores the backup and
    compares it with the values it recorded when it made the copy."""
    copy = case.copies[2]
    real = Person(pid=copy.pid, patient=copy.patient, background=[],
                  units=[u for u in copy.units if u.uid not in case.group_of], daily=copy.daily)
    rows = readings(case.tint.restore(COPIES[2], real))
    recorded = {r.rid: r.quantity["value"] for r in readings(case.person)}
    altered = {int(i) for i in rng.choice(len(rows), size=max(1, round(0.01 * len(rows))), replace=False)}
    for i in altered:
        q = rows[i].quantity
        q["value"] = round(q["value"] + case.tint.ulp(rows[i].code), 6)
    spotted = {i for i, r in enumerate(rows) if r.quantity["value"] != recorded.get(r.rid)}
    result.add(path="integrity-check", caught=spotted == altered, altered=len(altered), spotted=len(spotted))


def load_gaps(root: Path) -> dict:
    return json.loads((root / "data" / "type-gaps.json").read_text())
