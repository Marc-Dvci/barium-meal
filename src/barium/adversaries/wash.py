# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""A trained reader that tries to wash the tint off before passing the readings on.

It is trained on other people whose tint it knows, for one copy each (Kerckhoffs's principle: the method is public,
the device key is not). For every reading of a new copy it predicts the shift from everything the copy shows about
it: the neighbours in its series, the readings of the same visit, the same analyte measured another way the same day,
and the relations between readings (body mass index, lipids), the attack that breaks database fingerprints built
without them (Ji, Yilmaz, Ayday and Li, 2021). It then passes on the value minus the prediction.

The score is the share of the shift's variance the reader recovers on people it never saw. If it were 1 the tint
could be removed; a shift drawn at random below the person's own variation leaves at most a few percent to find.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..fhir import Person, load_person, parse_time
from ..keys import DeviceKey
from ..readings import Precision, readings
from ..tint import BMI, HDL, HEIGHT, LDL, TOTAL, TRIGLYCERIDES, WEIGHT, Tint

WORKERS = int(os.environ.get("BARIUM_WORKERS", "5"))
# The same analyte reported under two codes (blood and serum panels).
TWINS = {"2339-0": "2345-7", "2345-7": "2339-0", "38483-4": "2160-0", "2160-0": "38483-4", "6299-2": "3094-0",
         "3094-0": "6299-2", "49765-1": "17861-6", "17861-6": "49765-1", "6298-4": "2823-3", "2823-3": "6298-4",
         "2947-0": "2951-2", "2951-2": "2947-0", "2069-3": "2075-0", "2075-0": "2069-3", "20565-8": "2028-9",
         "2028-9": "20565-8", "8867-4": "daily|40443-4", "daily|40443-4": "8867-4"}


def _code_number(code: str) -> int:
    return sum((i + 1) * ord(c) for i, c in enumerate(code)) % 10_007


def features(copy: Person, tint: Tint, daily_days: int | None = None) -> tuple[pd.DataFrame, list[int]]:
    """One row per reading of the copy that carries a shift; also the position of each row in `readings(copy)`."""
    rows = readings(copy)
    n = len(rows)
    v = np.array([r.value for r in rows])
    t = np.array([parse_time(r.when).timestamp() / 86400.0 for r in rows])
    day = np.floor(t).astype(int)
    reach = np.array([tint.reach(r.code, r.rid) * tint.step(r.code) for r in rows])
    code = np.array([r.code for r in rows])
    spread = np.array([tint.spread[r.code] for r in rows])
    cols = {k: np.full(n, np.nan) for k in ("d_prev", "d_next", "d_pair", "d3", "d7", "d_all", "lag1", "same_day",
                                            "eq_prev", "eq_next", "twin", "relation", "visit")}
    by_code: dict[str, np.ndarray] = {}
    for c in np.unique(code):
        by_code[c] = np.flatnonzero(code == c)
    z = np.full(n, np.nan)
    for idx in by_code.values():
        order = idx[np.argsort(t[idx], kind="stable")]
        s = v[order]
        m = len(order)
        scale = np.maximum(reach[order], 1e-9)
        prev = np.concatenate([[np.nan], s[:-1]])
        nxt = np.concatenate([s[1:], [np.nan]])
        cols["d_prev"][order] = (s - prev) / scale
        cols["d_next"][order] = (s - nxt) / scale
        cols["d_pair"][order] = (s - (prev + nxt) / 2) / scale
        ser = pd.Series(s)
        for name, w in (("d3", 5), ("d7", 15)):
            mean = (ser.rolling(w, center=True, min_periods=2).sum() - ser) / (
                ser.rolling(w, center=True, min_periods=2).count() - 1)
            cols[name][order] = (s - mean.to_numpy()) / scale
        if m > 1:
            cols["d_all"][order] = (s - (s.sum() - s) / (m - 1)) / scale
        cols["eq_prev"][order] = (s == prev).astype(float)
        cols["eq_next"][order] = (s == nxt).astype(float)
        sd = s.std() or 1.0
        z[order] = (s - s.mean()) / sd
        same = day[order]
        for val in np.unique(same[np.concatenate([[False], same[1:] == same[:-1]])]) if m > 1 else ():
            grp = order[same == val]
            cols["same_day"][grp] = (v[grp] - (v[grp].sum() - v[grp]) / (len(grp) - 1)) / np.maximum(reach[grp], 1e-9)
    at: dict[tuple[int, str], int] = {}
    visits: dict[str, dict[str, int]] = {}
    for i, r in enumerate(rows):
        at.setdefault((int(day[i]), r.code), i)
        visits.setdefault(r.unit_uid or r.when, {}).setdefault(r.code, i)
    for i, r in enumerate(rows):
        other = at.get((int(day[i]), TWINS.get(r.code, "")))
        if other is not None:
            cols["twin"][i] = (v[i] - v[other]) / max(reach[i], 1e-9)
    for by in visits.values():
        ids = list(by.values())
        if len(ids) > 1:
            zs = z[ids]
            cols["visit"][ids] = (np.nansum(zs) - zs) / (len(ids) - 1)
        if all(c in by for c in (WEIGHT, HEIGHT, BMI)):
            w, h, b = by[WEIGHT], by[HEIGHT], by[BMI]
            cols["relation"][w] = (v[w] - v[b] * (v[h] / 100) ** 2) / max(reach[w], 1e-9)
        if all(c in by for c in (TOTAL, TRIGLYCERIDES, HDL, LDL)):
            a, g, hd, ld = (by[c] for c in (TOTAL, TRIGLYCERIDES, HDL, LDL))
            gap = v[a] - v[hd] - v[g] / 5 - v[ld]
            for i in (a, g, hd):
                cols["relation"][i] = gap / max(reach[i], 1e-9)
    frame = pd.DataFrame(cols)
    frame["code"] = [_code_number(c) for c in code]
    frame["k"] = [tint.reach(r.code, r.rid) for r in rows]
    frame["share"] = reach / np.maximum(spread, 1e-9)
    frame["moved"] = [tint.share(c) for c in code]
    frame["digit"] = [round(abs(x) / tint.ulp(r.code)) % 10 for x, r in zip(v, rows, strict=True)]
    keep = frame["k"].to_numpy() > 0
    if daily_days is not None and len(t):
        recent = t >= t.max() - daily_days
        keep &= recent | np.array([r.unit_uid is not None for r in rows])
    where = np.flatnonzero(keep)
    return frame.iloc[where].reset_index(drop=True), [int(i) for i in where]


def _labelled(path: Path, seed: str, daily_days: int | None) -> pd.DataFrame:
    person = load_person(path)
    tint = Tint.plan(person, DeviceKey.from_seed(f"{seed}:{person.pid}"), Precision.load())
    copy = tint.apply("copy", person)
    frame, where = features(copy, tint, daily_days)
    rows = readings(person)
    frame["target"] = [tint.draw("copy", rows[i].code, rows[i].rid) / tint.reach(rows[i].code, rows[i].rid)
                       for i in where]
    frame["pid"] = person.pid
    frame["name"] = [rows[i].code for i in where]
    frame["daily"] = [rows[i].unit_uid is None for i in where]
    return frame


def labelled(paths: list[Path], seed: str, daily_days: int | None = 60) -> pd.DataFrame:
    """Features and true shifts (relative to their reach) of one copy per person."""
    n = len(paths)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        return pd.concat(list(pool.map(_labelled, paths, [seed] * n, [daily_days] * n, chunksize=8)),
                         ignore_index=True)


NOT_FEATURES = ("target", "pid", "name", "daily")


def fit(train: pd.DataFrame, seed: int = 0) -> lgb.Booster:
    columns = [c for c in train.columns if c not in NOT_FEATURES]
    model = lgb.LGBMRegressor(n_estimators=700, learning_rate=0.04, num_leaves=63, min_child_samples=60,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1,
                              n_jobs=WORKERS)
    model.fit(train[columns], train["target"])
    return model.booster_


def predict(model: lgb.Booster, frame: pd.DataFrame) -> np.ndarray:
    return model.predict(frame[model.feature_name()], num_threads=1)


def recovered(target: np.ndarray, guess: np.ndarray) -> float:
    """Share of the shift's variance the guess explains."""
    return float(1 - np.sum((target - guess) ** 2) / np.sum(target**2))
