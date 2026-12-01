# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Evidence that an output was written from a tinted copy, as an e-value that stays valid for a lifetime.

Every number in an output that can be tied to one of the person's readings is scored twice: how likely it is if the
writer read copy *j*, whose shift `t_j` the device knows, and how likely it is on average over every shift that could
have been drawn. The ratio has mean exactly 1 when the output does not depend on copy *j*, whatever the output says
and however it was made, because the shifts were drawn at random by the device and nothing else. Ratios of different
readings multiply, so the product is an e-value:

    E_j = product over readings i of   f(v_i | t_ij)  /  mean over every t the key could have drawn of f(v_i | t)

By Markov's inequality E_j reaches 1/a with probability at most a. Over a lifetime the device looks at output after
output; output number k is given the share 1/(k(k+1)) of the lifetime error, and these shares sum to 1. A copy is
named when its E_j, divided by the number of copies, passes the threshold of the output: over the whole lifetime the
probability of ever naming a copy that nothing was read from is at most `ALPHA`.

`f` allows for rounding, unit conversion, noise added by the writer and averages. Choosing it badly costs power and
never validity.
"""

from __future__ import annotations

import bisect
import datetime as dt
import itertools
import math
import re
from dataclasses import dataclass, field

import numpy as np

from .fhir import Person
from .readings import Reading, decimals_of, readings, readings_of
from .tint import Tint

ALPHA = 1e-3
LIFETIME_OUTPUTS = 100_000

# The family f: a share `eps` of the numbers was disturbed, with a spread `tau` relative to the reach of the shift.
EPS = np.array([0.02, 0.25, 0.7, 0.25, 0.7, 0.999, 0.999, 0.999])
TAU = np.array([0.4, 0.4, 0.4, 1.5, 1.5, 0.8, 1.7, 3.0])
QUANTA = (1, 5, 10)

# Conversions a writer may apply: source unit -> (factor, offset) of the target unit.
CONVERSIONS = {
    "kg": [(2.2046226, 0.0)],
    "cm": [(0.3937008, 0.0)],
    "Cel": [(1.8, 32.0)],
    "mm[Hg]": [(0.1333224, 0.0)],
    "mg/dL": [(0.0555, 0.0), (0.02586, 0.0), (0.01129, 0.0), (88.42, 0.0), (0.357, 0.0), (0.2495, 0.0)],
    "g/dL": [(10.0, 0.0)],
}

_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december"]
_MONTH_OF = {name[:n]: i + 1 for i, name in enumerate(_MONTHS) for n in (3, len(name))} | {"sept": 9}
_MONTH_RE = "|".join(sorted(_MONTH_OF, key=len, reverse=True))
_DATE = re.compile(
    r"(?P<iso>\b(\d{4})-(\d{2})-(\d{2})(?:t[\d:.]+(?:z|[+-]\d\d:?\d\d)?)?)"
    r"|(?P<num>\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b)"
    rf"|(?P<dmy>\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\.?,?\s+(\d{{4}})\b)"
    rf"|(?P<mdy>\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b)")
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)(?![\d])")
_CLOCK = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::\d{2})?\s?(am|pm)?\b|(?<!\d)(\d{1,2})\s?(am|pm)\b")
_YEAR = re.compile(r"\b(?:in|of|during|since|from|until|through|year|for|and|to)\s+((?:19|20)\d{2})\b")
_MONTH = re.compile(rf"\b({_MONTH_RE})\.?,?\s+(\d{{4}})\b")
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(["in", "by", "of", "the", "or", "and", "at", "for", "to", "with", "hours"])
_BREAK = re.compile(r"[.!?;]\s|\n")
_AVERAGE = re.compile(r"\b(mean|average|averaged|averaging|avg)\b")
REACH = 900


@dataclass
class Number:
    """One number of an output with the days, the period and the words around it.

    `label` holds the words between the previous number and this one, `context` the words of a wider window, `minute`
    the time of day written with the date, in minutes.
    """

    value: float
    decimals: int
    days: tuple[int, ...] = ()
    minute: int | None = None
    period: tuple[int, int | None] | None = None
    average: bool = False
    label: frozenset[str] = frozenset()
    context: frozenset[str] = frozenset()
    code: str | None = None


@dataclass
class Evidence:
    """What one output says about each copy: the natural logarithm of each E-value."""

    copies: list[str]
    log_e: np.ndarray
    factors: int
    used: list[int] = field(default_factory=list)

    @property
    def combined(self) -> float:
        """log of the average e-value over the copies: evidence that some copy was read off the log."""
        return float(_logmeanexp(self.log_e)) if len(self.log_e) else 0.0

    def caught(self, k: int = 1, alpha: float = ALPHA) -> bool:
        return self.combined >= threshold(k, alpha)

    def named(self, k: int = 1, alpha: float = ALPHA, expected: tuple[str, ...] = ()) -> list[str]:
        """The copies the output was written from, leaving out copies expected to show up here."""
        bar = threshold(k, alpha) + math.log(max(1, len(self.copies)))
        return [c for c, e in zip(self.copies, self.log_e, strict=True) if e >= bar and c not in expected]


def threshold(k: int = 1, alpha: float = ALPHA) -> float:
    """The log e-value that output number k of the person's lifetime has to reach."""
    return math.log(1.0 / alpha) + math.log(k) + math.log(k + 1)


def _logmeanexp(a: np.ndarray, axis: int = 0) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.mean(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def quanta_of(value: float, decimals: int) -> list[float]:
    """The rounding steps a printed number may come from: its last digit, and 5 or 10 of them when it divides."""
    step = 10.0 ** -decimals
    units = round(value / step)
    return [step * m for m in QUANTA if units % m == 0]


def _likelihood(v: np.ndarray, pred: np.ndarray, quanta: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """f for every parameter of the family; `quanta` is NaN where a step does not apply. Shapes broadcast."""
    half = quanta / 2 * (1 + 1e-6) + 1e-9
    hit = (np.abs(v[..., None] - pred[..., None]) <= half).astype(float)
    valid = ~np.isnan(quanta)
    # A coarser step explains a hit less sharply: each step is weighted by how often it would divide by chance.
    weight = np.where(valid, 1.0, 0.0)
    exact = np.sum(hit * weight, axis=-1) / np.sum(weight, axis=-1)
    step = np.nanmax(quanta, axis=-1)
    tau = TAU.reshape((-1,) + (1,) * v.ndim) * reach
    var = tau**2 + step**2 / 12
    gauss = np.exp(-((v - pred) ** 2) / (2 * var))
    eps = EPS.reshape((-1,) + (1,) * v.ndim)
    return (1 - eps) * exact + eps * gauss + 1e-12


def log_ratios(v: np.ndarray, x: np.ndarray, ulp: np.ndarray, k: np.ndarray, share: np.ndarray, slope: np.ndarray,
               offset: np.ndarray, quanta: np.ndarray, t: np.ndarray) -> np.ndarray:
    """log f(v | t_j) - log mean_t f(v | t) for every family member, factor and copy: shape (G, F, J).

    The key draws t uniform on -k..k for a share `share` of the readings and 0 for the rest. `t` has shape (F, J), in
    steps. `ulp` is the size of one step. The other inputs have one entry per factor, `quanta`
    one row per factor.
    """
    n, copies = t.shape
    out = np.zeros((len(EPS), n, copies))
    order = np.argsort(k)
    edges = [0]
    limits = (4, 12, 24, 10**6)
    for limit in limits:
        edges.append(int(np.searchsorted(k[order], limit, side="right")))
    blocks = [(lo, min(b, lo + 4_000)) for a, b in itertools.pairwise(edges)
              for lo in range(a, b, 4_000)]
    for a, b in blocks:
        idx = order[a:b]
        kmax = int(k[idx].max())
        grid = np.arange(-kmax, kmax + 1)
        inside = np.abs(grid)[None, :] <= k[idx][:, None]
        xs, us, ks, sl, of = (arr[idx][:, None] for arr in (x, ulp, k, slope, offset))
        reach = ks * us * np.abs(sl)
        pred = sl * (xs + grid[None, :] * us) + of
        vv = np.broadcast_to(v[idx][:, None], pred.shape)
        f = _likelihood(vv, pred, quanta[idx][:, None, :], np.broadcast_to(reach, pred.shape))
        q = share[idx]
        norm = q * np.sum(f * inside, axis=-1) / (2 * ks[:, 0] + 1) + (1 - q) * f[:, :, kmax]
        predj = sl * (xs + t[idx] * us) + of
        vj = np.broadcast_to(v[idx][:, None], predj.shape)
        fj = _likelihood(vj, predj, quanta[idx][:, None, :], np.broadcast_to(reach, predj.shape))
        out[:, idx, :] = np.log(fj) - np.log(norm)[:, :, None]
    return out


class Witness:
    """Scores outputs against one person's readings and the shifts of every copy."""

    def __init__(self, tint: Tint, person: Person, copies: list[str]):
        self.tint = tint
        self.copies = copies
        self.rows: list[Reading] = readings(person)
        self.x = np.array([r.value for r in self.rows])
        self.ulp = np.array([tint.step(r.code) for r in self.rows])
        self.places = np.array([tint.table.places(r.code) for r in self.rows])
        self.k = np.array([tint.reach(r.code, r.rid) for r in self.rows], dtype=int)
        self.reach = np.array([tint.furthest(r.code, r.rid) for r in self.rows])
        self.share = np.array([tint.share(r.code) for r in self.rows])
        self.day = np.array([r.day.toordinal() for r in self.rows])
        self.minute = [int(r.when[11:13]) * 60 + int(r.when[14:16]) if len(r.when) >= 16 else 0 for r in self.rows]
        self.year = np.array([r.day.year for r in self.rows])
        self.month = np.array([r.day.month for r in self.rows])
        self.t = np.array([[tint.draw(c, r.code, r.rid) for c in copies] for r in self.rows], dtype=int)
        self.t = self.t.reshape(len(self.rows), len(copies))
        self.by_day: dict[int, list[int]] = {}
        self.by_rid: dict[str, int] = {}
        for i, r in enumerate(self.rows):
            self.by_day.setdefault(int(self.day[i]), []).append(i)
            self.by_rid[r.rid] = i
        cache: dict[str, frozenset[str]] = {}
        self.words = [cache.setdefault(r.name, self._words(r.name)) for r in self.rows]
        self.masks = sorted({t.lower() for r in self.rows for t in (r.name, r.unit) if re.search(r"\d", t)},
                            key=len, reverse=True)
        self._null = np.random.default_rng(tint.key.seed("mean-null", tint.pid))

    @staticmethod
    def _words(name: str) -> frozenset[str]:
        head = re.split(r"[\[(]", name.lower())[0]
        return frozenset(w for w in _WORD.findall(head) if len(w) > 1 and not w.isdigit() and w not in _STOP)

    @staticmethod
    def _overlap(words: frozenset[str], n: Number) -> float:
        """How much of a reading's name stands next to the number: 1 for all of it, at most 0.5 further away."""
        if not words:
            return 0.0
        near = len(words & n.label) / len(words)
        return near if near else 0.5 * len(words & n.context) / len(words)

    # Outputs to numbers ---------------------------------------------------------------------------------------

    def of_resources(self, resources: list[dict]) -> Evidence:
        """A structured output (an export, a server's history): readings tied by code and time."""
        found = [r for res in resources for r in readings_of(res)]
        slots: dict[tuple[str, str], list[int]] = {}
        for i, r in enumerate(self.rows):
            slots.setdefault((r.code, r.when[:19]), []).append(i)
        picks, used = [], set()
        for r in found:
            options = [i for i in slots.get((r.code, r.when[:19]), []) if i not in used and self.k[i] > 0]
            if not options:
                continue
            i = self.by_rid.get(r.rid, -1)
            if i not in options:
                i = min(options, key=lambda j: abs(self.x[j] - r.value))
            used.add(i)
            picks.append((i, r.value, decimals_of(r.value), 1.0, 0.0))
        return self._score(picks, [])

    def of_text(self, text: str) -> Evidence:
        low = text.lower()
        for name in self.masks:  # digits inside a test's name or unit are not readings
            low = low.replace(name, re.sub(r"\d", "#", name))
        return self.of_numbers(numbers(low))

    def of_numbers(self, items: list[Number]) -> Evidence:
        """Ties each number to the closest reading of its day that it could come from, each reading once.

        Readings without a shift of their own compete for the numbers too, so that their values are not taken for
        someone else's. The choice uses the true readings only, never the shifts, which keeps the e-value valid.
        """
        picks: list[tuple[int, float, int, float, float]] = []
        means: list[tuple[list[int], float, int]] = []
        used: set[int] = set()
        for n in items:
            best = None
            step = 10.0 ** -n.decimals
            slack = step * (5 if n.decimals == 0 and n.value % 10 == 0 else 1)
            for day in n.days:
                for i in self.by_day.get(day, ()):
                    if i in used:
                        continue
                    r = self.rows[i]
                    if n.code is not None and r.code != n.code:
                        continue
                    said = 1.0 if n.code is not None else self._overlap(self.words[i], n)
                    reach = self.reach[i]
                    late = n.minute is not None and self.minute[i] != n.minute
                    room = 6.0 if said > 0.99 else 2.5 if said > 0 else 1.2
                    for slope, offset in [(1.0, 0.0), *(CONVERSIONS.get(r.unit, []) if said > 0 else [])]:
                        gap = abs(n.value - (slope * self.x[i] + offset))
                        tol = room * slope * reach + slack
                        if gap > tol:
                            continue
                        rank = (-said, late, -len(self.words[i] & n.label), slope != 1.0, gap / tol)
                        if best is None or rank < best[0]:
                            best = (rank, i, slope, offset)
            if best is not None:
                _, i, slope, offset = best
                used.add(i)
                if self.k[i] > 0:
                    picks.append((i, n.value, n.decimals, slope, offset))
        for n in items:
            if n.period is None or not n.average:
                continue
            group = self._group(n, used)
            if group is not None:
                used.update(group)
                means.append((group, n.value, n.decimals))
        return self._score(picks, means)

    def _group(self, n: Number, used: set[int]) -> list[int] | None:
        """The readings an average was taken over: one code, one period, the closest name and value."""
        year, month = n.period
        inside = (self.year == year) & (self.k > 0) & ((self.month == month) if month else True)
        groups: dict[str, list[int]] = {}
        for i in np.flatnonzero(inside):
            if i not in used:
                groups.setdefault(self.rows[i].code, []).append(int(i))
        best = None
        for idx in groups.values():
            said = self._overlap(self.words[idx[0]], n)
            if said == 0 or len(idx) < 2:
                continue
            tol = 2 * float((self.k[idx] * self.ulp[idx]).mean()) + 10.0 ** -n.decimals
            gap = abs(n.value - float(self.x[idx].mean()))
            if gap <= tol:
                rank = (-said, -len(self.words[idx[0]] & n.label), gap / tol)
                if best is None or rank < best[0]:
                    best = (rank, idx)
        return best[1] if best else None

    # Scoring --------------------------------------------------------------------------------------------------

    def _score(self, picks: list[tuple[int, float, int, float, float]],
               means: list[tuple[list[int], float, int]]) -> Evidence:
        total = np.zeros((len(EPS), len(self.copies)))
        if picks:
            idx = np.array([p[0] for p in picks])
            quanta = np.full((len(picks), len(QUANTA)), np.nan)
            for row, p in enumerate(picks):
                steps = quanta_of(p[1], p[2])
                quanta[row, : len(steps)] = steps
            total += log_ratios(np.array([p[1] for p in picks]), self.x[idx], self.ulp[idx], self.k[idx],
                                self.share[idx], np.array([p[3] for p in picks]), np.array([p[4] for p in picks]), quanta,
                                self.t[idx]).sum(axis=1)
        for idx, value, decimals in means:
            total += self._mean_ratio(np.array(idx), value, decimals)
        log_e = _logmeanexp(total, axis=0) if len(picks) + len(means) else np.zeros(len(self.copies))
        return Evidence(copies=self.copies, log_e=log_e, factors=len(picks) + len(means), used=[p[0] for p in picks])

    def _mean_ratio(self, idx: np.ndarray, value: float, decimals: int, draws: int = 2000) -> np.ndarray:
        """The ratio for the average of several readings. The device compares its own shifts with `draws` others
        from the same distribution: own / average of all (its own included) has mean 1 by exchangeability."""
        k, u = self.k[idx], self.ulp[idx]
        null = (self._null.integers(0, 2 * k + 1, size=(draws, len(idx))) - k) * u
        null = null * (self._null.random(size=null.shape) < self.share[idx])
        shift = np.concatenate([null.mean(axis=1), (self.t[idx] * u[:, None]).mean(axis=0)])
        reach = float(np.sqrt(np.sum((k * u) ** 2))) / len(idx)
        pred = float(self.x[idx].mean()) + shift
        quanta = np.array([quanta_of(value, decimals) + [np.nan] * (len(QUANTA) - len(quanta_of(value, decimals)))])
        f = _likelihood(np.full(len(pred), value), pred, np.broadcast_to(quanta, (len(pred), len(QUANTA))),
                        np.full(len(pred), reach))
        base = f[:, :draws].sum(axis=1)
        own = f[:, draws:]
        return np.log(own) - np.log((base[:, None] + own) / (draws + 1))


# Text ---------------------------------------------------------------------------------------------------------


def _days_of(m: re.Match) -> tuple[int, ...]:
    g = m.groups()
    options = []
    if m.group("iso"):
        options = [(int(g[1]), int(g[2]), int(g[3]))]
    elif m.group("num"):
        a, b, y = int(g[5]), int(g[6]), int(g[7])
        options = [(y, b, a), (y, a, b)]
    elif m.group("dmy"):
        options = [(int(g[11]), _MONTH_OF[g[10]], int(g[9]))]
    elif m.group("mdy"):
        options = [(int(g[15]), _MONTH_OF[g[13]], int(g[14]))]
    out = []
    for y, mo, d in options:
        try:
            out.append(dt.date(y, mo, d).toordinal())
        except ValueError:
            continue
    return tuple(dict.fromkeys(out))


def _minute_of(m: re.Match) -> int:
    hour, minutes, half = m.group(1) or m.group(4), m.group(2) or "0", m.group(3) or m.group(5)
    h = int(hour) % 12 + (12 if half == "pm" else 0) if half else int(hour)
    return h * 60 + int(minutes)


def _parse(token: str) -> tuple[float, int]:
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", token):
        token = token.replace(",", "")
    token = token.replace(",", ".")
    return float(token), len(token.split(".")[1]) if "." in token else 0


def numbers(text: str) -> list[Number]:
    """Every number of a text with the dates it may belong to: the last one written before it, and one written
    later in the same sentence."""
    low = text.lower()
    dates = [(m.start(), m.end(), _days_of(m)) for m in _DATE.finditer(low)]
    months = [(m.start(), m.end(), (int(m.group(2)), _MONTH_OF[m.group(1)])) for m in _MONTH.finditer(low)
              if not any(a <= m.start() < b for a, b, _ in dates)]
    clocks = [(m.start(), m.end(), _minute_of(m)) for m in _CLOCK.finditer(low)]
    covered = sorted([(a, b) for a, b, _ in dates] + [(a, b) for a, b, _ in months] + [(a, b) for a, b, _ in clocks])
    starts = [a for a, _ in covered]

    def is_covered(pos: int) -> bool:
        i = bisect.bisect_right(starts, pos) - 1
        return i >= 0 and covered[i][0] <= pos < covered[i][1]

    years = [(m.start(1), m.end(1), (int(m.group(1)), None)) for m in _YEAR.finditer(low)
             if not is_covered(m.start(1))]
    year_spans = {a for a, _, _ in years}
    periods = sorted([*years, *months])
    out = []
    last_end = 0
    d = 0
    for m in _NUMBER.finditer(low):
        pos = m.start()
        if is_covered(pos) or pos in year_spans:
            continue
        while d < len(dates) and dates[d][1] <= pos:
            d += 1
        days: list[int] = []
        if d > 0 and pos - dates[d - 1][1] <= REACH:
            days += dates[d - 1][2]
        if d < len(dates) and dates[d][0] - pos <= 160 and not _BREAK.search(low, pos, dates[d][0]):
            days += dates[d][2]
        minute = None
        k = bisect.bisect_right(clocks, (pos,)) - 1
        if d > 0 and k >= 0 and dates[d - 1][0] <= clocks[k][0] < dates[d - 1][1] + 12:
            minute = clocks[k][2]
        line = low.rfind("\n", 0, pos) + 1
        label = frozenset(_WORD.findall(low[max(line, last_end, pos - 160): pos]))
        context = frozenset(_WORD.findall(low[max(0, pos - 120): m.end() + 40]))
        average = bool(_AVERAGE.search(low, max(0, pos - 200), m.end() + 60))
        period = None
        if average:
            i = bisect.bisect_right(periods, (pos,)) - 1
            if i >= 0 and pos - periods[i][0] <= 400:
                period = periods[i][2]
            elif i + 1 < len(periods) and periods[i + 1][0] - pos <= 60:
                period = periods[i + 1][2]
        value, decimals = _parse(m.group(1))
        out.append(Number(value=value, decimals=decimals, days=tuple(dict.fromkeys(days)), minute=minute, period=period,
                          average=average, label=label, context=context))
        last_end = m.end()
    return out
