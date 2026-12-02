# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""What a reader that knows the method can do to the readings before passing them on.

Each channel takes the values as the reader saw them in a copy and returns what it writes down: the value, the
number of decimals it prints and the conversion it applied. Distortion is measured in units of the person's own
reading-to-reading variation, so that 0.5 is the desirable limit for laboratory imprecision (half the within-person
variation) and 0.25 the optimum one.

`Certificate` states, before anything is leaked, how many readings a reader using a channel can take before the
device catches it: it replays the channel on the person's own readings under fresh random keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .evidence import CONVERSIONS, EPS, LIFETIME_OUTPUTS, QUANTA, Witness, _logmeanexp, log_ratios, threshold
from .stats import lower_bound

# Decimals a converted value is usually printed with.
_CONVERTED_DECIMALS = {"kg": 1, "cm": 1, "Cel": 1, "mm[Hg]": 1, "mg/dL": 2, "g/dL": 0}


@dataclass
class Source:
    """The marked readings of one person as arrays: true value, shift step, K, decimals, variation, unit."""

    x: np.ndarray
    ulp: np.ndarray
    k: np.ndarray
    share: np.ndarray
    places: np.ndarray
    spread: np.ndarray
    units: list[str]
    index: np.ndarray

    @classmethod
    def of(cls, witness: Witness) -> Source:
        keep = np.flatnonzero(witness.k > 0)
        spread = np.array([witness.tint.spread[witness.rows[i].code] for i in keep])
        return cls(x=witness.x[keep], ulp=witness.ulp[keep], k=witness.k[keep], share=witness.share[keep], places=witness.places[keep],
                   spread=spread, units=[witness.rows[i].unit for i in keep], index=keep)

    def part(self, where: list[int]) -> Source:
        """The same for some of the readings."""
        w = np.array(where, dtype=int)
        return Source(x=self.x[w], ulp=self.ulp[w], k=self.k[w], share=self.share[w], places=self.places[w], spread=self.spread[w],
                      units=[self.units[i] for i in where], index=self.index[w])

    def __len__(self) -> int:
        return len(self.x)


@dataclass
class Written:
    """What the reader wrote: value, decimals, and the conversion (slope, offset) applied to it."""

    v: np.ndarray
    decimals: np.ndarray
    slope: np.ndarray
    offset: np.ndarray

    def distortion(self, src: Source, pick: np.ndarray) -> float:
        """Root mean square error against the true values, in units of the person's own variation."""
        back = (self.v - self.offset) / self.slope
        spread = np.where(src.spread[pick] > 0, src.spread[pick], np.nan)
        return float(np.sqrt(np.nanmean(((back - src.x[pick]) / spread) ** 2)))


def _round(v: np.ndarray, decimals: np.ndarray) -> np.ndarray:
    p = 10.0 ** decimals.astype(float)
    return np.round(v * p) / p


def _plain(v: np.ndarray, decimals: np.ndarray) -> Written:
    n = len(v)
    return Written(v=_round(v, decimals), decimals=np.maximum(decimals, 0), slope=np.ones(n), offset=np.zeros(n))


def verbatim(seen, src, pick, rng):
    """Copies the numbers as they are."""
    return _plain(seen, src.places[pick])


def coarser(seen, src, pick, rng):
    """Drops the last printed digit of every number."""
    return _plain(seen, src.places[pick] - 1)


def two_digits(seen, src, pick, rng):
    """Keeps two significant digits."""
    mag = np.floor(np.log10(np.maximum(np.abs(seen), 1e-9))).astype(int)
    return _plain(seen, np.minimum(1 - mag, src.places[pick]))


def converted(seen, src, pick, rng):
    """Converts to other units (pounds, inches, mmol/L, kPa, Fahrenheit) with the usual number of decimals."""
    out = _plain(seen, src.places[pick])
    for row, i in enumerate(pick):
        options = CONVERSIONS.get(src.units[i])
        if options:
            slope, offset = options[0]
            d = _CONVERTED_DECIMALS[src.units[i]]
            out.v[row], out.decimals[row] = round(float(seen[row]) * slope + offset, d), d
            out.slope[row], out.offset[row] = slope, offset
    return out


def noisy(level: float):
    """Adds uniform noise of `level` times the reach of the shift, then prints the usual decimals."""

    def channel(seen, src, pick, rng):
        noise = rng.uniform(-1, 1, size=len(seen)) * level * src.k[pick] * src.ulp[pick]
        return _plain(seen + noise, src.places[pick])

    channel.__doc__ = f"Adds its own noise, {level:g} times as wide as the shift."
    return channel


def pool_average(seen, src, pick, rng):
    """Two holders average their copies."""
    return _plain(seen.mean(axis=1), src.places[pick])


def pool_pick(seen, src, pick, rng):
    """Two holders take each reading from one of their copies at random."""
    return _plain(seen[np.arange(len(seen)), rng.integers(0, 2, size=len(seen))], src.places[pick])


def pool_midrange(seen, src, pick, rng):
    """Several holders write the middle of the lowest and highest value their copies hold, the best estimate of the true
    value when the moves are uniform."""
    return _plain((seen.min(axis=1) + seen.max(axis=1)) / 2, src.places[pick])


def known_values(share: float, channel):
    """A reader that knows the true value of a share of the readings from another source (the laboratory that measured
    them, or a logged read) writes those as they are and passes the rest through `channel`. Each reading is known with
    probability `share`, so that `share=0.5` of 2,000 readings is about 1,000 from the copy and 1,000 known."""

    def written(seen, src, pick, rng):
        out = channel(seen, src, pick, rng)
        known = rng.random(len(pick)) < share
        places = src.places[pick][known]
        out.v[known] = np.round(src.x[pick][known] * 10.0**places) / 10.0**places
        out.decimals[known], out.slope[known], out.offset[known] = places, 1.0, 0.0
        return out

    written.__doc__ = f"Writes {share:.0%} of the readings at their true value, known from elsewhere."
    return written


CHANNELS = {
    "verbatim": verbatim,
    "converted": converted,
    "coarser": coarser,
    "two-digits": two_digits,
    "noise-1": noisy(1.0),
    "noise-2": noisy(2.0),
    "noise-3": noisy(3.0),
    "noise-4": noisy(4.0),
}


def step_table(v: np.ndarray, decimals: np.ndarray) -> np.ndarray:
    """The rounding steps each printed number may come from (NaN where one does not divide it)."""
    step = 10.0 ** -decimals.astype(float)
    units = np.round(v / step)
    out = np.full((len(v), len(QUANTA)), np.nan)
    for col, m in enumerate(QUANTA):
        ok = np.mod(units, m) == 0
        out[ok, col] = step[ok] * m
    return out


def log_e(written: Written, src: Source, pick: np.ndarray, t: np.ndarray, groups: np.ndarray | None = None,
          n_groups: int = 1) -> np.ndarray:
    """log e-value per copy (columns of `t`), for one output or for several (`groups` numbers each factor's output).
    """
    ratios = log_ratios(written.v, src.x[pick], src.ulp[pick], src.k[pick], src.share[pick], written.slope,
                        written.offset, step_table(written.v, written.decimals), t)
    if groups is None:
        return _logmeanexp(ratios.sum(axis=1), axis=0)
    total = np.zeros((len(EPS), n_groups, t.shape[1]))
    for g in range(len(EPS)):
        np.add.at(total[g], groups, ratios[g])
    return _logmeanexp(total, axis=0)


SIZES = (3, 4, 5, 6, 8, 10, 12, 15, 19, 24, 30, 38, 48, 60, 75, 95, 120, 150, 190, 240, 300, 380, 480, 600, 750, 950,
         1200, 1500, 1900, 2400)


TARGET = 0.95  # the catch probability a certificate states
LEVEL = 0.05  # the chance that a size stated by `Certificate.certify` is caught less often than TARGET
CONFIRM = 400  # fresh replays behind each confirmation


@dataclass
class Certificate:
    """How many readings each channel can pass on before the device catches it, from the person's own readings.

    Two rules. `predict` is the rule of the preregistered run: the smallest size at which at least 97 of 100 replays
    pass the bar. It estimates where the catch probability reaches 95%; it does not bound it. `certify` states a size
    with a guarantee: replays that were not used to choose the size put an exact one-sided lower bound on the catch
    probability, and a size is stated only when that bound reaches 95%. The chance that a size stated by `certify` is
    caught less often than 95% is at most 5%.

    Both rules assume, by default, that the reader takes its readings at random. With `pick="least-marked"` the reader
    takes the readings whose marks carry the least information first, as a reader that knew the device's plan would.
    """

    source: Source
    copies: int
    sizes: tuple[int, ...] = SIZES
    trials: int = 100
    confidence: float = 0.97
    power: dict[str, dict[int, float]] = field(default_factory=dict)
    bounds: dict[str, dict[int, tuple[int, int, float]]] = field(default_factory=dict)

    def predict(self, name: str, channel, rng: np.random.Generator, k: int = LIFETIME_OUTPUTS,
                holders: int = 1, pick: str = "random") -> int | None:
        """The registered rule: the smallest size at which the replayed catch rate reaches the confidence. With several
        holders, the rate counts the runs where at least one of them is named."""
        bar = threshold(k) + np.log(self.copies)
        power = self.power.setdefault(name, {})
        sizes = [m for m in self.sizes if m <= len(self.source)]
        lo, hi = 0, len(sizes)  # sizes[hi:] are known to reach the confidence
        while lo < hi:
            mid = (lo + hi) // 2
            power[sizes[mid]] = self._rate(channel, sizes[mid], bar, rng, holders, pick=pick)
            if power[sizes[mid]] >= self.confidence:
                hi = mid
            else:
                lo = mid + 1
        return sizes[lo] if lo < len(sizes) else None

    def bound(self, name: str, channel, m: int, rng: np.random.Generator, k: int = LIFETIME_OUTPUTS, holders: int = 1,
              trials: int = CONFIRM, level: float = LEVEL, pick: str = "random") -> float:
        """Fresh replays at size m: the exact one-sided lower bound, at `level`, of the probability that a reader taking m
        readings is caught."""
        bar = threshold(k) + np.log(self.copies)
        caught = round(self._rate(channel, m, bar, rng, holders, trials, pick) * trials)
        low = lower_bound(caught, trials, level)
        self.bounds.setdefault(name, {})[m] = (caught, trials, low)
        return low

    def certify(self, name: str, channel, rng: np.random.Generator, k: int = LIFETIME_OUTPUTS, holders: int = 1,
                start: int | None = None, pick: str = "random") -> int | None:
        """The smallest size that fresh replays confirm. The registered search (or `start`) proposes a size; replays
        confirm it or move to the next size. Confirmation number s uses the error LEVEL / 2**s, so that over every step
        the chance of stating a size caught less often than TARGET stays below LEVEL."""
        if start is None:
            start = self.predict(name, channel, rng, k, holders, pick)
        if start is None:
            return None
        sizes = [m for m in self.sizes if start <= m <= len(self.source)]
        for s, m in enumerate(sizes, 1):
            if self.bound(name, channel, m, rng, k, holders, level=LEVEL / 2**s, pick=pick) >= TARGET:
                return m
        return None

    def least_marked(self) -> np.ndarray:
        """The readings in order of the information their marks carry, least first: share * log(2K + 1)."""
        return np.argsort(self.source.share * np.log(2 * self.source.k + 1), kind="stable")

    def replay(self, channel, m: int, rng: np.random.Generator, holders: int = 1, trials: int | None = None,
               pick: str = "random") -> tuple[np.ndarray, np.ndarray]:
        """`trials` readers that each take m readings under fresh keys: the log e-value of each reader's copy (the
        highest of the holders' copies), shape (trials, holders), and the change each reader made."""
        src = self.source
        trials = trials or self.trials
        if pick == "least-marked":
            chosen = np.tile(self.least_marked()[:m], trials)
        else:
            chosen = np.concatenate([rng.choice(len(src), size=m, replace=False) for _ in range(trials)])
        span = src.k[chosen][:, None]
        t = rng.integers(0, 2 * span + 1, size=(len(chosen), holders)) - span
        t = t * (rng.random(t.shape) < src.share[chosen][:, None])
        seen = src.x[chosen][:, None] + t * src.ulp[chosen][:, None]
        written = channel(seen[:, 0] if holders == 1 else seen, src, chosen, rng)
        groups = np.repeat(np.arange(trials), m)
        back = (written.v - written.offset) / written.slope
        spread = np.where(src.spread[chosen] > 0, src.spread[chosen], np.nan)
        square = np.nan_to_num(((back - src.x[chosen]) / spread) ** 2)
        change = np.sqrt(np.bincount(groups, square, trials) / np.maximum(np.bincount(groups, np.isfinite(spread), trials), 1))
        return log_e(written, src, chosen, t, groups, trials), change

    def _rate(self, channel, m: int, bar: float, rng: np.random.Generator, holders: int, trials: int | None = None,
              pick: str = "random") -> float:
        e, _ = self.replay(channel, m, rng, holders, trials, pick)
        return float(np.mean(e.max(axis=1) >= bar))
