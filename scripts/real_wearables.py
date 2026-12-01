# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The tint on real wearable series: hourly Fitbit readings donated by about 30 people for research.

    uv run python -I scripts/real_wearables.py --zips work/fitbit --month 2

Data: R. Furberg, J. Brinton, M. Keating and A. Ortiz, "Crowd-sourced Fitbit datasets 03.12.2016-05.12.2016", Zenodo
53894, CC BY 4.0. The two files are downloaded when missing and checked against their SHA-256; nothing of them is
stored in the repository. The first month is for development, the second month is held out.

For every person with enough readings: the certificate per disguise, one leak of exactly the stated size, and a washer
trained on the other people of the same month. Writes results/real-wearables.json (month 2) or prints (month 1).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from barium.adversaries import wash
from barium.channels import CHANNELS, Certificate, Source, pool_average, pool_pick
from barium.checks import CHANNEL_NAMES
from barium.evidence import LIFETIME_OUTPUTS, Witness
from barium.experiment import written_text
from barium.fhir import Person
from barium.keys import DeviceKey
from barium.readings import Precision, readings
from barium.tint import Tint

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    1: ("mturkfitbit_export_3.12.16-4.11.16.zip", "cca5d7b1cae2370b3e1024349aa86732394129afcc84ce7b6067693ac0f4c2c6"),
    2: ("mturkfitbit_export_4.12.16-5.12.16.zip", "4741dfabd18453de19b6dd0a7204e8fea6e45e70bc9ddbe396956c8e4fde02f8"),
}
SOURCE = "https://zenodo.org/api/records/53894/files/{}/content"
COPIES = ["device", "backup", "app"]
CODES = {"steps": ("55423-8", "Steps in the hour", "steps", 0), "calories": ("41981-2", "Calories in the hour", "kcal", 0),
         "heart": ("8867-4", "Average heart rate", "/min", 1)}
TABLE = Precision(decimals={f"daily|{code}": places for code, _, _, places in CODES.values()}, variation={})
LEAST = 500


def fetch(folder: Path, month: int) -> zipfile.ZipFile:
    name, digest = FILES[month]
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(SOURCE.format(name), path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{path} does not match its SHA-256")
    return zipfile.ZipFile(io.BytesIO(data))


def table(archive: zipfile.ZipFile, name: str) -> pd.DataFrame:
    inside = next(n for n in archive.namelist() if n.endswith(name))
    with archive.open(inside) as f:
        return pd.read_csv(f)


def people(archive: zipfile.ZipFile) -> list[Person]:
    form = "%m/%d/%Y %I:%M:%S %p"
    parts = []
    for kind, name, column in (("steps", "hourlySteps_merged.csv", "StepTotal"),
                               ("calories", "hourlyCalories_merged.csv", "Calories")):
        frame = table(archive, name)
        parts.append(pd.DataFrame({"id": frame["Id"], "when": pd.to_datetime(frame["ActivityHour"], format=form),
                                   "kind": kind, "value": frame[column].astype(float)}))
    heart = table(archive, "heartrate_seconds_merged.csv")
    heart["when"] = pd.to_datetime(heart["Time"], format=form).dt.floor("h")
    hourly = heart.groupby(["Id", "when"])["Value"].agg(["mean", "size"]).reset_index()
    hourly = hourly[hourly["size"] >= 60]
    parts.append(pd.DataFrame({"id": hourly["Id"], "when": hourly["when"], "kind": "heart", "value": hourly["mean"]}))
    everything = pd.concat(parts).sort_values(["id", "when", "kind"])
    out = []
    for pid, mine in everything.groupby("id"):
        daily = []
        for when, kind, value in mine[["when", "kind", "value"]].drop_duplicates(["when", "kind"]).itertuples(index=False):
            code, name, unit, places = CODES[kind]
            daily.append({
                "resourceType": "Observation", "id": f"{pid}-{kind}-{when:%Y%m%d%H}",
                "category": [{"coding": [{"code": "activity"}]}],
                "code": {"coding": [{"code": code}], "text": name}, "effectiveDateTime": f"{when:%Y-%m-%dT%H:%M:%S}+00:00",
                "valueQuantity": {"value": round(value) if places == 0 else round(value, places), "unit": unit}})
        out.append(Person(pid=str(pid), patient={}, background=[], units=[], daily=daily))
    return out


def stamped(text: str, rows) -> str:
    """One line per reading with its hour, as a person would paste it."""
    lines = text.split("\n")
    return "\n".join(f"{r.when[:10]}T{r.when[11:16]}:{line[11:]}" for r, line in zip(rows, lines, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zips", type=Path, default=ROOT / "work" / "fitbit")
    parser.add_argument("--month", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    cases = []
    for person in people(fetch(args.zips, args.month)):
        key = DeviceKey.from_seed(f"fitbit-{args.month}:{person.pid}")
        tint = Tint.plan(person, key, TABLE)
        witness = Witness(tint, person, COPIES)
        if int((witness.k > 0).sum()) >= LEAST:
            cases.append((person, key, tint, witness))
    rows, frames = [], []
    for n, (person, key, tint, witness) in enumerate(cases):
        src = Source.of(witness)
        cert = Certificate(src, len(COPIES))
        rng = np.random.default_rng(key.seed("paths", person.pid))
        crng = np.random.default_rng(key.seed("certificate", person.pid))
        versions = [[r for r in readings(tint.apply(c, person)) if tint.reach(r.code, r.rid) > 0] for c in COPIES]
        exact = all(a.quantity["value"] == b.quantity["value"] for a, b in zip(
            readings(tint.restore("backup", tint.apply("backup", person))), readings(person), strict=True))
        true_text = "\n".join(f"{r.when[:16]}: {r.name} {r.quantity['value']} {r.unit}" for r in readings(person))
        honest = witness.of_text(true_text)
        row = {"n": n, "readings": len(witness.rows), "marked": len(src), "restored": exact,
               "honest_alarm": honest.caught(k=1) or bool(honest.named(k=1)),
               "most_shift": max(tint.relative_sd(c) for c in tint.width), "channels": {}}
        for name in CHANNEL_NAMES:
            pooled = name.startswith("pool")
            channel = {"pool-average": pool_average, "pool-pick": pool_pick}.get(name) or CHANNELS[name]
            m = cert.predict(name, channel, crng, holders=2 if pooled else 1)
            if m is None:
                row["channels"][name] = {"m": None}
                continue
            pick = np.sort(rng.choice(len(src), size=m, replace=False))
            j = int(rng.integers(len(COPIES)))
            others = ((j + 1) % len(COPIES)) if pooled else j
            seen = np.array([[versions[j][c].value, versions[others][c].value] for c in pick])
            w = channel(seen if pooled else seen[:, 0], src, pick, rng)
            picked = [versions[j][c] for c in pick]
            found = witness.of_text(stamped(written_text(picked, w), picked))
            named = found.named(k=LIFETIME_OUTPUTS)
            truth = {COPIES[j], COPIES[others]}
            row["channels"][name] = {"m": int(m), "predicted": cert.power[name][m], "distortion": w.distortion(src, pick),
                                     "caught": bool(set(named) & truth), "innocent": bool(set(named) - truth)}
        rows.append(row)
        frame, where = wash.features(tint.apply("backup", person), tint)
        at = [witness.by_rid[r.rid] for r in readings(person)]
        frame["target"] = [witness.t[at[i], 1] / witness.k[at[i]] for i in where]
        frame["pid"], frame["name"], frame["daily"] = n, [witness.rows[at[i]].code for i in where], True
        frames.append(frame)
        print(f"{n + 1}/{len(cases)}: {len(src)} marked", {k: v.get("m") for k, v in row["channels"].items()}, flush=True)
    everything = pd.concat(frames, ignore_index=True)
    guess = np.zeros(len(everything))
    for fold in range(5):
        test = (everything["pid"] % 5 == fold).to_numpy()
        model = wash.fit(everything[~test])
        guess[test] = wash.predict(lgb.Booster(model_str=model.model_to_string()), everything[test])
    target = everything["target"].to_numpy()
    report = {"month": args.month, "people": len(rows), "readings": int(sum(r["readings"] for r in rows)),
              "marked": int(sum(r["marked"] for r in rows)), "restored": sum(r["restored"] for r in rows),
              "honest_alarms": sum(r["honest_alarm"] for r in rows), "most_shift": max(r["most_shift"] for r in rows),
              "washer_recovered": wash.recovered(target, guess),
              "washer_by_series": {name: wash.recovered(target[i], guess[i])
                                   for name, i in everything.groupby("name").indices.items()}, "channels": {}}
    for name in CHANNEL_NAMES:
        got = [r["channels"][name] for r in rows if r["channels"][name]["m"] is not None]
        if got:
            report["channels"][name] = {
                "people": len(got), "caught": sum(g["caught"] for g in got), "innocent": sum(g["innocent"] for g in got),
                "m": float(np.median([g["m"] for g in got])), "distortion": float(np.median([g["distortion"] for g in got])),
                "predicted": float(np.mean([g["predicted"] for g in got]))}
    print(json.dumps(report, indent=1))
    if args.month == 2:
        (ROOT / "results" / "real-wearables.json").write_text(json.dumps(report, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    main()
