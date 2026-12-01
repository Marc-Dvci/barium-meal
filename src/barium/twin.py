# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The part of the twin the tint needs: how much of each reading nobody could have predicted.

For a code with enough readings, the twin predicts every reading from the rest of the record: the readings before and
after it in its own series (also at the same hour of other days, for an hourly stream) and what the other series say at
the same moment. The spread of what is left over, with each reading predicted by a model fitted without it, is the
variation that a shift can hide in. A series with few readings falls back on its neighbours (`within_person_sd`).

Series that are one measurement in several forms (the stages of a night's sleep as shares of it) are linked: one of them
carries the shift and the others move with it.
"""

from __future__ import annotations

import numpy as np

from .readings import Reading, within_person_sd

ENOUGH = 60
LAGS = (1, 2, 7)
HOURLY_LAGS = (1, 2, 23, 24, 25)
RIDGE = 1e-2
LINKED = 0.97


def _moments(rows: list[Reading]) -> np.ndarray:
    return np.array([np.datetime64(r.when[:19]).astype("datetime64[s]").astype(float) for r in rows])


def _leave_one_out(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Residuals of a ridge regression, each reading predicted by the fit without it."""
    mean, scale = x.mean(axis=0), x.std(axis=0)
    z = (x - mean) / np.where(scale > 0, scale, 1.0)
    z = np.column_stack([np.ones(len(z)), z])
    gram = z.T @ z + RIDGE * len(z) * np.diag([0.0] + [1.0] * (z.shape[1] - 1))
    solved = np.linalg.solve(gram, z.T)
    beta = solved @ y
    leverage = np.einsum("ij,ji->i", z, solved)
    return (y - z @ beta) / np.maximum(1 - leverage, 1e-3)


def _fill(values: np.ndarray) -> np.ndarray:
    """Missing entries take the median of their column."""
    return np.where(np.isnan(values), np.nanmedian(values) if not np.isnan(values).all() else 0.0, values)


def _series(rows: list[Reading]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Time (seconds) and value of every code with enough readings, oldest first."""
    by_code: dict[str, list[Reading]] = {}
    for r in rows:
        by_code.setdefault(r.code, []).append(r)
    out = {}
    for code, mine in by_code.items():
        if len(mine) >= ENOUGH:
            t = _moments(mine)
            order = np.argsort(t, kind="stable")
            out[code] = (t[order], np.array([r.value for r in mine])[order])
    return out


def _aligned(t: np.ndarray, other: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The other series at the moments of this one, NaN where it has no reading."""
    t2, v2 = other
    pos = np.minimum(np.searchsorted(t2, t), len(t2) - 1)
    return np.where(t2[pos] == t, v2[pos], np.nan)


def linked(rows: list[Reading], resolution: dict[str, float]) -> dict[str, tuple[str, float]]:
    """Series that another one explains almost entirely at the same moments: {code: (anchor code, slope)}.

    `resolution` is the size of one printed digit per code. The anchor of a group is the series with the most printed
    digits inside its own variation, which leaves the most room for a shift.
    """
    series = {c: s for c, s in _series(rows).items() if np.std(s[1]) > 0}
    room = {c: float(np.std(v)) / resolution[c] for c, (_, v) in series.items()}
    anchors: list[str] = []
    out: dict[str, tuple[str, float]] = {}
    for code in sorted(series, key=lambda c: (-room[c], c)):
        t, v = series[code]
        for anchor in anchors:
            at = _aligned(t, series[anchor])
            both = ~np.isnan(at)
            if both.sum() < 0.8 * len(v) or np.std(at[both]) == 0 or np.std(v[both]) == 0:
                continue
            r = float(np.corrcoef(at[both], v[both])[0, 1])
            if r * r >= LINKED:
                out[code] = (anchor, r * float(np.std(v[both])) / float(np.std(at[both])))
                break
        else:
            anchors.append(code)
    return out


def unpredictable(rows: list[Reading], skip: dict | None = None) -> dict[str, float]:
    """The standard deviation of what the twin cannot predict, per code (NaN when there are too few readings). The
    linked series in `skip` are no help in predicting the others: they carry the same shift."""
    by_code: dict[str, list[Reading]] = {}
    for r in rows:
        by_code.setdefault(r.code, []).append(r)
    out: dict[str, float] = {}
    for code, mine in by_code.items():
        t = _moments(mine)
        out[code] = within_person_sd(t / 86400.0, np.array([r.value for r in mine]))
    series = {c: s for c, s in _series(rows).items() if c not in (skip or {})}
    for code, (t, v) in series.items():
        hourly = float(np.median(np.diff(t))) < 7200
        columns = []
        for lag in HOURLY_LAGS if hourly else LAGS:
            before, after = np.full(len(v), np.nan), np.full(len(v), np.nan)
            if lag < len(v):
                before[lag:], after[:-lag] = v[:-lag], v[lag:]
            columns += [_fill(before), _fill(after)]
        for other, theirs in series.items():
            if other != code:
                at = _aligned(t, theirs)
                if np.isnan(at).mean() < 0.5:
                    columns.append(_fill(at))
        res = _leave_one_out(np.column_stack(columns), v)
        own = min(float(np.sqrt(np.mean(res**2))), 1.4826 * float(np.median(np.abs(res))))
        out[code] = min(own, out[code]) if np.isfinite(out[code]) else own
    return out
