# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Where the claim holds and where it stops: the certificate's own error, and four readers at the edge of the threat
model, on the development people. The held-out people are not opened.

    uv run python scripts/boundaries.py --store work/store

1. The certificate. For each disguise, the registered rule states a size from 100 replays. 400 fresh replays at that
   size give an exact one-sided 95% lower bound on its catch probability, and the rule with a guarantee
   (`Certificate.certify`) states the size that fresh replays confirm.
2. A reader that picks its readings. It takes the readings whose marks carry the least information first, as if it
   knew the device's plan: the certificate for that reader, and its catch rate at 1,000 readings.
3. Known values. The reader passes on 1,000 readings from a copy mixed with readings whose true values it knows from
   elsewhere (the laboratory, or a logged read), written exactly.
4. Pooled copies. Two to six holders average their copies, or write the middle of their lowest and highest value.
5. Logged values passed on. Every marked reading at its exact value, as a logged read returns it: the read has a
   row, so any alarm would be false.

Every catch is at the bar of output number 100,000 of a lifetime. Writes results/dev/boundaries.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from barium.channels import (
    CHANNELS,
    LEVEL,
    TARGET,
    Certificate,
    Source,
    _plain,
    known_values,
    pool_average,
    pool_midrange,
    pool_pick,
)
from barium.evidence import LIFETIME_OUTPUTS, Witness, _logmeanexp, threshold
from barium.experiment import COPIES
from barium.fhir import load_person
from barium.keys import DeviceKey
from barium.readings import Precision
from barium.stats import clopper_pearson, lower_bound, upper_bound
from barium.tint import Tint

ROOT = Path(__file__).resolve().parents[1]
READINGS = 1000
REPLAYS = 200
LOGGED = 50
FRESH = 400
KNOWN = (0, 250, 1000)
POOLS = ((2, "mean"), (3, "mean"), (4, "mean"), (6, "mean"), (3, "midrange"), (4, "midrange"), (6, "midrange"))
WITHIN = 0.5
BAR = threshold(LIFETIME_OUTPUTS) + np.log(len(COPIES))


def exact_values(seen, src, pick, rng):
    """The values a logged read returns."""
    return _plain(src.x[pick].copy(), src.places[pick])


def catches(cert: Certificate, channel, m: int, rng, holders: int = 1, trials: int = REPLAYS,
            pick: str = "random") -> dict:
    e, change = cert.replay(channel, m, rng, holders, trials, pick)
    return {"caught": int(np.sum(e.max(axis=1) >= BAR)), "replays": trials, "change": float(np.median(change))}


def person_bounds(path: str) -> dict:
    person = load_person(Path(path))
    key = DeviceKey.from_seed(f"dev-boundaries:{person.pid}")
    tint = Tint.plan(person, key, Precision.load())
    witness = Witness(tint, person, COPIES)
    src = Source.of(witness)
    rng = np.random.default_rng(key.seed("boundaries", person.pid))
    cert = Certificate(src, len(COPIES))
    out: dict = {"pid": person.pid, "readings": len(witness.rows), "marked": len(src), "certificate": {},
                 "least_marked": {}, "known": {}, "pooled": {}}

    disguises = {name: (channel, 1) for name, channel in CHANNELS.items()}
    disguises |= {"pool-average": (pool_average, 2), "pool-pick": (pool_pick, 2)}
    for name, (channel, holders) in disguises.items():
        m = cert.predict(name, channel, rng, holders=holders)
        entry: dict = {"registered": m}
        if m is not None:
            cert.bound(f"{name} fresh", channel, m, rng, holders=holders, trials=FRESH)
            caught, trials, low = cert.bounds[f"{name} fresh"][m]
            entry |= {"fresh": caught, "replays": trials, "low": low,
                      "certified": cert.certify(name, channel, rng, holders=holders, start=m)}
        out["certificate"][name] = entry

    for name, channel in CHANNELS.items():
        entry = {"certified": cert.certify(f"{name} least-marked", channel, rng, pick="least-marked")}
        if len(src) >= READINGS:
            entry |= catches(cert, channel, READINGS, rng, pick="least-marked")
        out["least_marked"][name] = entry

    for name in ("verbatim", "noise-2"):
        for known in KNOWN:
            if READINGS + known <= len(src):
                share = known / (READINGS + known)
                out["known"][f"{name} {known}"] = catches(cert, known_values(share, CHANNELS[name]), READINGS + known, rng)
        m = out["certificate"][name].get("certified")
        if m and 2 * m <= len(src):
            out["known"][f"{name} certified+same"] = {"m": m, **catches(cert, known_values(0.5, CHANNELS[name]), 2 * m, rng)}

    if len(src) >= READINGS:
        for holders, rule in POOLS:
            channel = pool_average if rule == "mean" else pool_midrange
            out["pooled"][f"{holders} {rule}"] = catches(cert, channel, READINGS, rng, holders=holders)
        e, _ = cert.replay(exact_values, len(src), rng, holders=len(COPIES), trials=LOGGED)
        out["logged"] = {"replays": LOGGED, "readings": len(src),
                         "alarms_first_output": int(np.sum(_logmeanexp(e, axis=1) >= threshold(1))),
                         "copies_named": int(np.sum(e >= BAR))}
    return out


def rate(caught: int, n: int) -> dict:
    lo, hi = clopper_pearson(caught, n)
    return {"caught": caught, "replays": n, "rate": caught / n if n else None, "low": lo, "high": hi}


def summarise(people: list[dict]) -> dict:
    summary: dict = {"people": len(people), "certificate": {}, "least_marked": {}, "known": {}, "pooled": {}}
    for name in people[0]["certificate"]:
        es = [p["certificate"][name] for p in people if p["certificate"][name].get("registered")]
        ratio = [e["certified"] / e["registered"] for e in es if e.get("certified")]
        summary["certificate"][name] = {
            "people": len(es),
            "registered_median": float(np.median([e["registered"] for e in es])),
            "fresh": rate(sum(e["fresh"] for e in es), sum(e["replays"] for e in es)),
            "fresh_bound_reaches_target": sum(e["low"] >= TARGET for e in es),
            "certified_median": float(np.median([e["certified"] for e in es if e.get("certified")])),
            "certified_over_registered_median": float(np.median(ratio)) if ratio else None,
            "certified_same_size": sum(e.get("certified") == e["registered"] for e in es),
            "certified_over_registered_mean": float(np.mean(ratio)) if ratio else None,
            "without_certified_size": sum(not e.get("certified") for e in es),
        }
    for name in people[0]["least_marked"]:
        es = [p["least_marked"][name] for p in people]
        at = [e for e in es if "caught" in e]
        sizes = [e["certified"] for e in es if e.get("certified")]
        summary["least_marked"][name] = {
            "people": len(es), "certified_median": float(np.median(sizes)) if sizes else None,
            "certified_within_1000": sum(e.get("certified") is not None and e["certified"] <= READINGS for e in es),
            "at_1000": rate(sum(e["caught"] for e in at), sum(e["replays"] for e in at)),
            "at_1000_people": len(at),
            "at_1000_people_caught_every_time": sum(e["caught"] == e["replays"] for e in at),
            "change_median": float(np.median([e["change"] for e in at])) if at else None,
        }
    for group in ("known", "pooled"):
        keys = sorted({k for p in people for k in p[group]})
        for k in keys:
            es = [p[group][k] for p in people if k in p[group]]
            summary[group][k] = {"people": len(es), **rate(sum(e["caught"] for e in es), sum(e["replays"] for e in es)),
                                 "people_caught_every_time": sum(e["caught"] == e["replays"] for e in es),
                                 "change_median": float(np.median([e["change"] for e in es]))}
    logged = [p["logged"] for p in people if "logged" in p]
    replays = sum(e["replays"] for e in logged)
    alarms = sum(e["alarms_first_output"] for e in logged)
    summary["logged"] = {"people": len(logged), "replays": replays, "alarms_first_output": alarms,
                         "alarm_rate_upper_95": upper_bound(alarms, replays),
                         "copies_named": sum(e["copies_named"] for e in logged)}
    summary["settings"] = {"readings": READINGS, "replays": REPLAYS, "fresh_replays": FRESH, "target": TARGET,
                           "level": LEVEL, "within": WITHIN, "bar_log_e": BAR,
                           "lower_bound_example_97_of_100": lower_bound(97, 100)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, default=ROOT / "work" / "store")
    parser.add_argument("--split", default="dev", choices=["dev", "train"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("BARIUM_WORKERS", "6")))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "dev" / "boundaries.json")
    args = parser.parse_args()
    started = time.time()
    people = [p for p in json.loads((args.store / "manifest.json").read_text())["people"] if p["split"] == args.split]
    paths = [str(args.store / f"{p['pid']}.json.gz") for p in people][: args.limit or None]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, row in enumerate(pool.map(person_bounds, paths), 1):
            rows.append(row)
            if n % 10 == 0 or n == len(paths):
                print(f"{n} people, {time.time() - started:.0f}s", flush=True)
    result = {"split": args.split, "summary": summarise(rows), "people": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", newline="\n")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
