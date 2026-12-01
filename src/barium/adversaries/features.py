# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""What an adversary can measure about each encounter unit in one copy of a record.

The features use only the copy itself, as a reader holding that copy would: timing against the person's other
encounters, continuity of clinician and place, how each value sits against the person's other readings of the same
code, the structure of the unit and the consistency of its note. Labels are attached by the experiment, never read
here.
"""

from __future__ import annotations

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


def _value_features(units: list[Unit]) -> pd.DataFrame:
    """Leave-one-out residuals: each reading against the interpolation of its two neighbours in the series."""
    table = _value_table(units)
    out = []
    if table.empty:
        return pd.DataFrame(columns=["unit"])
    for _, grp in table.groupby("code"):
        grp = grp.sort_values("day")
        v = grp["value"].to_numpy()
        d = grp["day"].to_numpy()
        n = len(v)
        if n < 3:
            continue
        diffs = np.abs(np.diff(v))
        scale = float(np.median(diffs)) * 1.4826 + 1e-9
        lo, hi = v.min(), v.max()
        for k in range(n):
            if k == 0 or k == n - 1:
                pred = v[1] if k == 0 else v[-2]
            else:
                span = d[k + 1] - d[k - 1]
                w = 0.5 if span <= 0 else (d[k + 1] - d[k]) / span
                pred = w * v[k - 1] + (1 - w) * v[k + 1]
            out.append({
                "unit": int(grp["unit"].iloc[k]),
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


def unit_features(person: Person) -> pd.DataFrame:
    """One row per unit of the copy, indexed by unit id."""
    units = person.units
    starts = [u.start for u in units]
    days = np.array([s.date().toordinal() for s in starts])
    tod = [s.hour * 3600 + s.minute * 60 + s.second for s in starts]
    tod_mode = Counter(tod).most_common(1)[0][0]
    by_type: dict[str, list[int]] = {}
    for i, u in enumerate(units):
        by_type.setdefault(u.type_code, []).append(i)
    dur = [(u.end - u.start).total_seconds() / 60 for u in units]
    who = [_who(u) for u in units]
    notes = [u.note() for u in units]
    states = [person_state(n) if n else None for n in notes]
    noted_idx = [i for i, n in enumerate(notes) if n]
    rows = []
    for i, u in enumerate(units):
        same = by_type[u.type_code]
        pos = same.index(i)
        same_days = days[same]
        gaps_same = np.diff(same_days)
        med_same = float(np.median(gaps_same)) if len(gaps_same) else np.nan
        gp_s = float(days[i] - same_days[pos - 1]) if pos > 0 else np.nan
        gn_s = float(same_days[pos + 1] - days[i]) if pos + 1 < len(same) else np.nan
        cls_same = [j for j in range(len(units)) if units[j].class_code == u.class_code and j != i]
        prev_c = max((j for j in cls_same if j < i), default=None)
        next_c = min((j for j in cls_same if j > i), default=None)
        prev_n = max((j for j in noted_idx if j < i), default=None)
        next_n = min((j for j in noted_idx if j > i), default=None)
        type_durs = [dur[j] for j in same]
        types = Counter(u.child_types())
        rows.append({
            "uid": u.uid,
            "cls": _code_id(u.class_code) % 97,
            "type": _code_id(u.type_code) % 9973,
            "n_children": len(u.children),
            "n_obs": types.get("Observation", 0),
            "n_proc": types.get("Procedure", 0),
            "n_rx": types.get("MedicationRequest", 0),
            "n_dr": types.get("DiagnosticReport", 0),
            "has_note": float(notes[i] is not None),
            "tod_is_mode": float(tod[i] == tod_mode),
            "dow": starts[i].weekday(),
            "dur": dur[i],
            "dur_ratio": dur[i] / (statistics.median(type_durs) + 1e-9),
            "gap_prev": float(days[i] - days[i - 1]) if i > 0 else np.nan,
            "gap_next": float(days[i + 1] - days[i]) if i + 1 < len(units) else np.nan,
            "gap_prev_same": gp_s,
            "gap_next_same": gn_s,
            "ratio_prev_same": gp_s / med_same if np.isfinite(med_same) and med_same > 0 else np.nan,
            "ratio_next_same": gn_s / med_same if np.isfinite(med_same) and med_same > 0 else np.nan,
            "n_same_type": len(same),
            "pos": i / max(1, len(units) - 1),
            "who_prev": float(prev_c is not None and who[prev_c][0] == who[i][0]),
            "who_next": float(next_c is not None and who[next_c][0] == who[i][0]),
            "where_prev": float(prev_c is not None and who[prev_c][1] == who[i][1]),
            "where_next": float(next_c is not None and who[next_c][1] == who[i][1]),
            "org_prev": float(prev_c is not None and who[prev_c][2] == who[i][2]),
            "org_next": float(next_c is not None and who[next_c][2] == who[i][2]),
            "state_prev": float(states[i] is not None and prev_n is not None and states[prev_n] == states[i]),
            "state_next": float(states[i] is not None and next_n is not None and states[next_n] == states[i]),
            "note_len": len(notes[i]) if notes[i] else 0,
        })
    feats = pd.DataFrame(rows)
    vals = _value_features(units)
    if not vals.empty:
        vals["uid"] = [units[k].uid for k in vals["unit"]]
        feats = feats.merge(vals.drop(columns=["unit"]), on="uid", how="left")
    return feats.set_index("uid")
