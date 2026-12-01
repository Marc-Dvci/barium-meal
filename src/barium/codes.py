# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Which decoys go into which copy, and how a leak names the copies it came from.

Every copy holds a *base* group of decoys shared by all copies, plus the decoy groups its codeword selects.
Codewords are AND-anti-collusion codes built from a symmetric (v, k, 1) block design (Trappe, Wu, Wang and Liu,
IEEE Transactions on Signal Processing, 2003): copy j holds group i when point i is *not* on block j. Holders who
compare their copies can see which decoys differ between them and strip those; the groups they all share are the
AND of their codewords, which for up to k - 1 holders is different for every coalition. The base group survives
any comparison, so the completeness check keeps working even when copies are pooled.

Two designs are built in: the Fano plane (v = 7, k = 3: 7 copies, coalitions of up to 2) and the projective plane
of order 3 (v = 13, k = 4: 13 copies, coalitions of up to 3).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

DIFFERENCE_SETS = {7: (0, 1, 3), 13: (0, 1, 3, 9)}


def design(v: int) -> np.ndarray:
    """Incidence matrix (points x blocks) of the cyclic symmetric design with the given difference set."""
    base = DIFFERENCE_SETS[v]
    m = np.zeros((v, v), dtype=np.uint8)
    for j in range(v):
        for d in base:
            m[(d + j) % v, j] = 1
    return m


@dataclass(frozen=True)
class CopyCode:
    """Codewords for up to v copies over v decoy groups."""

    v: int

    @property
    def k(self) -> int:
        return len(DIFFERENCE_SETS[self.v])

    @property
    def max_coalition(self) -> int:
        return self.k - 1

    def codeword(self, copy_index: int) -> np.ndarray:
        """1 where copy `copy_index` holds the decoy group."""
        return (1 - design(self.v)[:, copy_index]).astype(np.uint8)

    def pooled(self, coalition: tuple[int, ...]) -> np.ndarray:
        """The groups a coalition keeps after stripping every decoy that differs between their copies."""
        words = [self.codeword(j) for j in coalition]
        return np.bitwise_and.reduce(words) if len(words) > 1 else words[0]


@dataclass
class Attribution:
    coalition: tuple[int, ...]
    log_likelihood: float
    runner_up: tuple[int, ...] | None
    margin: float


def attribute(code: CopyCode, copies: int, seen: np.ndarray, sizes: np.ndarray, base_seen: int, base_size: int,
              max_size: int | None = None) -> Attribution | None:
    """Names the coalition that best explains which decoy groups surfaced.

    `seen[i]` decoys of group i surfaced out of `sizes[i]`; `base_seen` of `base_size` base decoys. Each held decoy
    is assumed to surface independently with the same probability rho (a partial leak); a decoy the coalition did
    not hold cannot surface. The likelihood of each coalition is maximised over rho, and the smallest coalition
    wins ties. Returns None when nothing surfaced.
    """
    total_seen = int(seen.sum()) + base_seen
    if total_seen == 0:
        return None
    max_size = max_size or code.max_coalition
    scored: list[tuple[float, int, tuple[int, ...]]] = []
    for size in range(1, max_size + 1):
        for coalition in itertools.combinations(range(copies), size):
            held = code.pooled(coalition).astype(bool)
            if np.any(seen[~held] > 0):
                continue
            n_held = int(sizes[held].sum()) + base_size
            rho = total_seen / n_held
            ll = total_seen * math.log(rho) + (n_held - total_seen) * math.log1p(-rho) if rho < 1 else 0.0
            scored.append((ll, -size, coalition))
    if not scored:
        return None
    scored.sort(reverse=True)
    best = scored[0]
    second = scored[1] if len(scored) > 1 else None
    return Attribution(coalition=best[2], log_likelihood=best[0], runner_up=second[2] if second else None,
                       margin=best[0] - second[0] if second else math.inf)
