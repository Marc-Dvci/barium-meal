# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""What an adversary can measure about each encounter unit in one copy of a record.

The features use only the copy itself, as a reader holding that copy would: timing against the person's other
encounters, continuity of clinician and place, how each value sits against the person's other readings of the same
code, the structure of the unit and the consistency of its note. Labels are attached by the experiment, never read
here.
"""

from __future__ import annotations

import bisect
import hashlib
import statistics
from collections import Counter

import numpy as np
import pandas as pd

from ..fhir import Person, Unit, parse_time
from ..forge import person_state


def _code_id(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:3], "big")


def _who(unit: Unit) -> tuple[str, str, str]:
    enc = unit.encounter
    parts = enc.get("participant") or [{}]
    who = parts[0].get("individual", {}).get("reference", "")
    where = (enc.get("location") or [{}])[0].get("location", {}).get("reference", "")
    org = enc.get("serviceProvider", {}).get("reference", "")
    return who, where, org


def _value_table(units: list[Unit]) -> pd.DataFrame:
    rows = []
    for i, unit in enumerate(units):
        for obs in unit.observations():
            code = obs["code"]["coding"][0]["code"]
            day = parse_time(obs["effectiveDateTime"]).timestamp() / 86400.0
            if "valueQuantity" in obs:
                rows.append((i, code, day, float(obs["valueQuantity"]["value"])))
            for comp in obs.get("component", []):
                if "valueQuantity" in comp:
                    rows.append((i, code + "|" + comp["code"]["coding"][0]["code"], day,
                                 float(comp["valueQuantity"]["value"])))
    return pd.DataFrame(rows, columns=["unit", "code", "day", "value"])


def _value_features(units: list[Unit], targets: set[int] | None = None) -> pd.DataFrame:
    """Leave-one-out residuals: each reading against the interpolation of its two neighbours in the series."""
    table = _value_table(units)
    out = []
    if table.empty:
        return pd.DataFrame(columns=["unit"])
    if targets is not None:
        wanted = set(table.loc[table["unit"].isin(targets), "code"])
        table = table[table["code"].isin(wanted)]
    for _, grp in table.groupby("code"):
        grp = grp.sort_values("day", kind="stable")
        v = grp["value"].to_numpy()
        d = grp["day"].to_numpy()
        owner = grp["unit"].to_numpy()
        n = len(v)
        if n < 3:
            continue
        diffs = np.abs(np.diff(v))
        scale = float(np.median(diffs)) * 1.4826 + 1e-9
        lo, hi = v.min(), v.max()
        for k in range(n):
            if targets is not None and int(owner[k]) not in targets:
                continue
            if k == 0 or k == n - 1:
                pred = v[1] if k == 0 else v[-2]
            else:
                span = d[k + 1] - d[k - 1]
                w = 0.5 if span <= 0 else (d[k + 1] - d[k]) / span
                pred = w * v[k - 1] + (1 - w) * v[k + 1]
            out.append({
                "unit": int(owner[k]),
                "z": abs(v[k] - pred) / scale,
                "eq_prev": float(k > 0 and v[k] == v[k - 1]),
                "at_edge": float(v[k] in (lo, hi) and lo != hi),
                "between": float(0 < k < n - 1 and min(v[k - 1], v[k + 1]) <= v[k] <= max(v[k - 1], v[k + 1])),
            })
    if not out:
        return pd.DataFrame(columns=["unit"])
    df = pd.DataFrame(out)
    return df.groupby("unit").agg(
        z_mean=("z", "mean"), z_max=("z", "max"), z_min=("z", "min"), eq_prev=("eq_prev", "mean"),
        at_edge=("at_edge", "mean"), between=("between", "mean"), n_vals=("z", "size"),
    ).reset_index()


def _has_note(unit: Unit) -> bool:
    return any(c["resourceType"] == "DocumentReference" for c in unit.children)


def unit_features(person: Person, only: set[str] | None = None) -> pd.DataFrame:
    """One row per unit of the copy (or per unit in `only`), indexed by unit id."""
    units = person.units
    n = len(units)
    if only is None:
        targets = list(range(n))
    else:
        targets = [i for i, u in enumerate(units) if u.uid in only]
    starts = [u.start for u in units]
    days = np.array([s.date().toordinal() for s in starts])
    tod = [s.hour * 3600 + s.minute * 60 + s.second for s in starts]
    tod_mode = Counter(tod).most_common(1)[0][0]
    by_type: dict[str, list[int]] = {}
    by_class: dict[str, list[int]] = {}
    for i, u in enumerate(units):
        by_type.setdefault(u.type_code, []).append(i)
        by_class.setdefault(u.class_code, []).append(i)
    pos_in_type = {i: k for idx in by_type.values() for k, i in enumerate(idx)}
    noted_idx = [i for i, u in enumerate(units) if _has_note(u)]
    note_cache: dict[int, str | None] = {}

    def note(i: int) -> str | None:
        if i not in note_cache:
            note_cache[i] = units[i].note()
        return note_cache[i]

    state_cache: dict[int, tuple | None] = {}

    def state(i: int):
        if i not in state_cache:
            text = note(i)
            state_cache[i] = person_state(text) if text else None
        return state_cache[i]

    med_type = {code: float(np.median(np.diff(days[idx]))) if len(idx) > 1 else np.nan
                for code, idx in by_type.items()}
    dur_all = [(u.end - u.start).total_seconds() / 60 for u in units]
    med_dur = {code: statistics.median([dur_all[j] for j in idx]) for code, idx in by_type.items()}
    rows = []
    for i in targets:
        u = units[i]
        same = by_type[u.type_code]
        pos = pos_in_type[i]
        med_same = med_type[u.type_code]
        gp_s = float(days[i] - days[same[pos - 1]]) if pos > 0 else np.nan
        gn_s = float(days[same[pos + 1]] - days[i]) if pos + 1 < len(same) else np.nan
        cls = by_class[u.class_code]
        c = bisect.bisect_left(cls, i)
        prev_c = cls[c - 1] if c > 0 else None
        next_c = cls[c + 1] if c + 1 < len(cls) else None
        k = bisect.bisect_left(noted_idx, i)
        prev_n = noted_idx[k - 1] if k > 0 else None
        k2 = bisect.bisect_right(noted_idx, i)
        next_n = noted_idx[k2] if k2 < len(noted_idx) else None
        who_i = _who(u)
        who_p = _who(units[prev_c]) if prev_c is not None else None
        who_n = _who(units[next_c]) if next_c is not None else None
        st = state(i)
        types = Counter(u.child_types())
        text = note(i)
        ratio_ok = np.isfinite(med_same) and med_same > 0
        rows.append({
            "uid": u.uid,
            "cls": _code_id(u.class_code) % 97,
            "type": _code_id(u.type_code) % 9973,
            "n_children": len(u.children),
            "n_obs": types.get("Observation", 0),
            "n_proc": types.get("Procedure", 0),
            "n_rx": types.get("MedicationRequest", 0),
            "n_dr": types.get("DiagnosticReport", 0),
            "has_note": float(text is not None),
            "tod_is_mode": float(tod[i] == tod_mode),
            "dow": starts[i].weekday(),
            "dur": dur_all[i],
            "dur_ratio": dur_all[i] / (med_dur[u.type_code] + 1e-9),
            "gap_prev": float(days[i] - days[i - 1]) if i > 0 else np.nan,
            "gap_next": float(days[i + 1] - days[i]) if i + 1 < n else np.nan,
            "gap_prev_same": gp_s,
            "gap_next_same": gn_s,
            "ratio_prev_same": gp_s / med_same if ratio_ok else np.nan,
            "ratio_next_same": gn_s / med_same if ratio_ok else np.nan,
            "n_same_type": len(same),
            "pos": i / max(1, n - 1),
            "who_prev": float(who_p is not None and who_p[0] == who_i[0]),
            "who_next": float(who_n is not None and who_n[0] == who_i[0]),
            "where_prev": float(who_p is not None and who_p[1] == who_i[1]),
            "where_next": float(who_n is not None and who_n[1] == who_i[1]),
            "org_prev": float(who_p is not None and who_p[2] == who_i[2]),
            "org_next": float(who_n is not None and who_n[2] == who_i[2]),
            "state_prev": float(st is not None and prev_n is not None and state(prev_n) == st),
            "state_next": float(st is not None and next_n is not None and state(next_n) == st),
            "note_len": len(text) if text else 0,
        })
    feats = pd.DataFrame(rows)
    vals = _value_features(units, set(targets) if only is not None else None)
    if not vals.empty:
        vals["uid"] = [units[k].uid for k in vals["unit"]]
        feats = feats.merge(vals.drop(columns=["unit"]), on="uid", how="left")
    return feats.set_index("uid")
