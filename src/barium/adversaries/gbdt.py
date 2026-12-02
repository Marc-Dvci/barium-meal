# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""A gradient-boosted classifier that knows the forge.

It is trained on other people's records with decoys forged by the same code and labelled, then scores every unit of
a new copy. This is the strongest position a reader can be in without the device key (Kerckhoffs's principle).
"""

from __future__ import annotations

import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..fhir import load_person
from ..keys import DeviceKey
from .features import unit_features

WORKERS = int(os.environ.get("BARIUM_WORKERS", "5"))


def process_pool() -> ProcessPoolExecutor:
    """Worker processes started as fresh interpreters on every system, as Windows starts them.

    A worker forked on Linux from a process that has already trained with LightGBM's OpenMP threads waits forever at
    its first multithreaded call, and the main process trains before every pool that scores."""
    return ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn"))


def decoy_count(n_units: int, rate: float, rng: np.random.Generator) -> int:
    """Unbiased rounding of rate * n_units."""
    raw = rate * n_units
    base = int(raw)
    return base + int(rng.random() < raw - base)


GAPS_FILE = Path(__file__).resolve().parents[3] / "data" / "type-gaps.json"
_GAPS: dict | None = None


def gap_table() -> dict[str, list[int]]:
    global _GAPS
    if _GAPS is None:
        _GAPS = json.loads(GAPS_FILE.read_text()) if GAPS_FILE.exists() else {}
    return _GAPS


_SCORERS: dict[str, lgb.Booster] = {}


def booster_scorer(model_path: str):
    """A forge scorer from a saved LightGBM model: the probability that a unit of a copy is a decoy."""
    if model_path not in _SCORERS:
        _SCORERS[model_path] = lgb.Booster(model_file=model_path)
    booster = _SCORERS[model_path]
    columns = booster.feature_name()

    def score(copy, uid: str) -> float:
        feats = unit_features(copy, only={uid})
        row = feats.loc[[uid]].reindex(columns=columns)
        return float(booster.predict(row, num_threads=1)[0])

    return score


def labelled_copy(path: Path, key_seed: str, rate: float, scope: str = "pool",
                  scorer_path: str | None = None) -> pd.DataFrame:
    """Features of one person's device copy under the deployed decoy plan, labelled 1 for decoys."""
    from ..experiment import COPIES, copy_of, make_plan
    from ..readings import Precision
    from ..tint import Tint

    person = load_person(path)
    key = DeviceKey.from_seed(f"{key_seed}:{person.pid}")
    scorer = booster_scorer(scorer_path) if scorer_path else None
    plan = make_plan(person, key, rate, gap_table(), scorer)
    if plan is None:
        return pd.DataFrame()
    decoys = plan.copy_decoys(0)
    copy = copy_of(Tint.plan(person, key, Precision.load()).apply(COPIES[0], person), decoys)
    feats = unit_features(copy)
    decoy_ids = {d.unit.uid for d in decoys}
    feats["label"] = [int(uid in decoy_ids) for uid in feats.index]
    feats["pid"] = person.pid
    return feats


def labelled_copies(paths: list[Path], key_seed: str, rate: float, scope: str = "pool",
                    scorer_path: str | None = None) -> pd.DataFrame:
    n = len(paths)
    if WORKERS <= 1:
        return pd.concat([labelled_copy(p, key_seed, rate, scope, scorer_path) for p in paths])
    with process_pool() as pool:
        parts = list(pool.map(labelled_copy, paths, [key_seed] * n, [rate] * n, [scope] * n,
                              [scorer_path] * n, chunksize=4))
    return pd.concat(parts)


FEATURES_EXCLUDED = ("label", "pid")


@dataclass
class Fitted:
    model: lgb.LGBMClassifier
    columns: list[str]

    def score(self, feats: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(feats[self.columns])[:, 1]


def fit(train: pd.DataFrame, seed: int = 0) -> Fitted:
    columns = [c for c in train.columns if c not in FEATURES_EXCLUDED]
    model = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=WORKERS,
    )
    model.fit(train[columns], train["label"])
    return Fitted(model=model, columns=columns)


def auc(fitted: Fitted, test: pd.DataFrame) -> float:
    return float(roc_auc_score(test["label"], fitted.score(test)))


def importances(fitted: Fitted) -> pd.Series:
    gain = fitted.model.booster_.feature_importance(importance_type="gain")
    return pd.Series(gain, index=fitted.columns).sort_values(ascending=False)
