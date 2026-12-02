# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The numbers behind the certificate and the leak meter.

Notation: a copy holds N units, D of them decoys. A reader that skipped the log reads m units; each decoy it read
surfaces somewhere the device can see with probability s (the channel's surfacing rate, measured per channel).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats as sps
from sklearn.metrics import roc_auc_score


def detect_uniform(n_total: int, n_decoys: int, m: int, s: float = 1.0) -> float:
    """P(at least one decoy surfaces) for a reader taking m units at random from the copy."""
    if m <= 0 or n_decoys <= 0:
        return 0.0
    m = min(m, n_total)
    dist = sps.hypergeom(n_total, n_decoys, m)
    x = np.arange(0, min(m, n_decoys) + 1)
    return float(1.0 - np.sum(dist.pmf(x) * (1.0 - s) ** x))


def m_star(n_total: int, n_decoys: int, s: float = 1.0, confidence: float = 0.95) -> int | None:
    """The fewest units a random reader can take before it is caught with at least `confidence`."""
    for m in range(1, n_total + 1):
        if detect_uniform(n_total, n_decoys, m, s) >= confidence:
            return m
    return None


def detect_avoiding(scores: Sequence[float], labels: Sequence[int], m: int, s: float = 1.0) -> float:
    """P(caught) for a reader who ranks the copy by an adversary's scores and takes the m least suspicious."""
    order = np.argsort(np.asarray(scores), kind="stable")
    x = int(np.asarray(labels)[order[:m]].sum())
    return 1.0 - (1.0 - s) ** x


def unseen_share(scores: Sequence[float], labels: Sequence[int], s: float = 1.0, risk: float = 0.05) -> float:
    """The largest share of the copy a ranking reader can take while still escaping with probability > risk."""
    order = np.argsort(np.asarray(scores), kind="stable")
    lab = np.asarray(labels)[order]
    n = len(lab)
    best = 0
    caught = 0
    for m in range(1, n + 1):
        caught += int(lab[m - 1])
        if (1.0 - s) ** caught > risk:
            best = m
        else:
            break
    return best / n if n else 0.0


def lower_bound(x: int, n: int, level: float = 0.05) -> float:
    """Exact one-sided lower confidence bound (Clopper-Pearson) for a proportion: below it with probability at most
    `level`."""
    return 0.0 if x == 0 else float(sps.beta.ppf(level, x, n - x + 1))


def upper_bound(x: int, n: int, level: float = 0.05) -> float:
    """Exact one-sided upper confidence bound for a proportion, so that 0 of n stays below it with probability 1 - level."""
    return 1.0 if x == n else float(sps.beta.ppf(1 - level, x + 1, n - x))


def clopper_pearson(x: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact two-sided interval for a proportion."""
    alpha = 1 - confidence
    lo = 0.0 if x == 0 else float(sps.beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(sps.beta.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


def leaked_share(seen: int, decoys: int, confidence: float = 0.95, checkpoints: int = 1) -> dict:
    """The share of a copy that surfaced, from the share of its decoys that did.

    With several looks over time, the interval is widened by Bonferroni over the planned number of checkpoints so
    that every interval reported stays valid at once.
    """
    level = 1 - (1 - confidence) / checkpoints
    lo, hi = clopper_pearson(seen, decoys, level)
    return {"estimate": seen / decoys if decoys else math.nan, "low": lo, "high": hi, "level": level}


def auc_with_interval(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray, rounds: int = 400,
                      seed: int = 0, confidence: float = 0.95) -> tuple[float, float, float]:
    """AUC with a percentile interval from resampling people (not units), since units of one person correlate."""
    point = float(roc_auc_score(labels, scores))
    rng = np.random.default_rng(seed)
    people = np.unique(groups)
    index = {p: np.flatnonzero(groups == p) for p in people}
    stats = []
    for _ in range(rounds):
        pick = rng.choice(people, size=len(people), replace=True)
        idx = np.concatenate([index[p] for p in pick])
        if labels[idx].min() == labels[idx].max():
            continue
        stats.append(roc_auc_score(labels[idx], scores[idx]))
    a = (1 - confidence) / 2
    return point, float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> list[bool]:
    """Holm's step-down procedure: which hypotheses are rejected at family-wise level alpha."""
    order = np.argsort(pvalues)
    rejected = [False] * len(pvalues)
    for rank, i in enumerate(order):
        if pvalues[i] <= alpha / (len(pvalues) - rank):
            rejected[i] = True
        else:
            break
    return rejected
