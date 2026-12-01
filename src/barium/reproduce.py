# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""One command for the main results.

    uv run python -m barium.reproduce --store <records> --split heldout

Steps, all with fixed seeds, all adversaries trained on training people only:

1. The realism model that guides the decoy forge.
2. The classifier that tells decoy visits from real ones, and its AUC on the chosen split.
3. The washer that predicts the tint.
4. Every path for every person of the split (`barium.experiment`).
5. The preregistered checks (`barium.checks`), a table and a machine-readable verdict in `results/<split>/`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .adversaries import wash
from .adversaries.features import unit_features
from .adversaries.gbdt import WORKERS, booster_scorer, fit, labelled_copies
from .checks import evaluate
from .experiment import load_gaps, run_person
from .stats import auc_with_interval, clopper_pearson

ROOT = Path(__file__).resolve().parents[2]

_MODELS: dict[str, lgb.Booster] = {}


def _model(path: str) -> lgb.Booster:
    if path not in _MODELS:
        _MODELS[path] = lgb.Booster(model_file=path)
    return _MODELS[path]


def _ranker(path: str):
    booster = _model(path)
    columns = booster.feature_name()

    def rank(copy) -> dict[str, float]:
        feats = unit_features(copy).reindex(columns=columns)
        return dict(zip(feats.index, booster.predict(feats, num_threads=1), strict=True))

    return rank


def _run_one(path: str, run: str, rate: float, gaps: dict, scorer_path: str | None, adversary: str, washer: str):
    scorer = booster_scorer(scorer_path) if scorer_path else None
    result = run_person(Path(path), run, rate, gaps, scorer=scorer, ranker=_ranker(adversary),
                        washer=_model(washer))
    return None if result is None else (result.n_real, result.n_readings, result.rows)


def summarise(rows: list[dict]) -> dict:
    """Per path (and share, where the path has one): rates with exact 95% intervals, medians of what was measured."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["path"] + (f" {row['share']:.2f}" if "share" in row else "")].append(row)
    out = {}
    for key, everyone in sorted(groups.items()):
        rs = [r for r in everyone if r.get("attacked", True)]
        entry: dict = {"people": len(rs)}
        if len(rs) < len(everyone):
            entry["without_certificate"] = len(everyone) - len(rs)
        if not rs:
            out[key] = entry
            continue
        caught = sum(bool(r["caught"]) for r in rs)
        lo, hi = clopper_pearson(caught, len(rs))
        entry |= {"caught": caught, "rate": caught / len(rs), "low": lo, "high": hi}
        if rs[0].get("predicted") is not None:
            entry["predicted"] = float(np.mean([r["predicted"] for r in rs]))
        for name in ("correct", "innocent", "caught_first", "one_named", "decoys_named", "covered", "restored", "exact",
                     "chain_ok"):
            if name in rs[0]:
                entry[name] = int(sum(bool(r[name]) for r in rs))
        for name in ("m", "distortion", "recovered", "value", "factors", "log_e", "marked", "measured", "bits",
                     "shift_sd", "figures", "readings"):
            values = [r[name] for r in rs if r.get(name) is not None]
            if values and name not in entry:
                q = np.quantile(np.array(values, dtype=float), [0.25, 0.5, 0.75])
                entry[name] = {"median": float(q[1]), "quartiles": [float(q[0]), float(q[2])],
                               "max": float(np.max(values))}
        for name in ("outputs", "tint_alarms", "decoy_alarms", "log_rows"):
            if name in rs[0]:
                entry[name] = int(sum(r[name] for r in rs))
        out[key] = entry
    return out


def table_lines(paths: dict) -> list[str]:
    lines = [("| path | people | caught | 95% interval | predicted | exactly the right copies named | readings "
              "(median) | distortion (median) |"), "|---|---|---|---|---|---|---|---|"]
    for key, e in paths.items():
        if "rate" not in e or key in ("coverage", "words-only-unseen-share"):
            continue
        pred = f"{e['predicted']:.3f}" if "predicted" in e else ""
        named = f"{e['correct'] / e['people']:.3f}" if "correct" in e else ""
        m = f"{e['m']['median']:.0f}" if "m" in e else ""
        dist = f"{e['distortion']['median']:.2f}" if "distortion" in e else ""
        lines.append(f"| {key} | {e['people']} | {e['rate']:.3f} | [{e['low']:.3f}, {e['high']:.3f}] | {pred} | "
                     f"{named} | {m} | {dist} |")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=int(os.environ.get("BARIUM_LIMIT", "0")))
    parser.add_argument("--models", type=Path, default=ROOT / "work" / "models")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--reuse", action="store_true", help="use the models already in --models instead of training them")
    args = parser.parse_args()
    started = time.time()
    out = args.out / args.split
    out.mkdir(parents=True, exist_ok=True)
    args.models.mkdir(parents=True, exist_ok=True)
    gaps = load_gaps(ROOT)
    people = json.loads((args.store / "manifest.json").read_text())["people"]
    train = [args.store / f"{p['pid']}.json.gz" for p in people if p["split"] == "train"]
    test = [args.store / f"{p['pid']}.json.gz" for p in people if p["split"] == args.split]
    if args.limit:
        train, test = train[: args.limit], test[: max(1, args.limit // 3)]

    scorer, adversary_path, washer_path = (str(args.models / name) for name in ("realism.txt", "adversary.txt",
                                                                                "washer.txt"))
    size_file = args.models / "washer-training.json"
    if not args.reuse:
        guide = labelled_copies(train, "guide-0", args.rate)
        fit(guide).model.booster_.save_model(scorer)
        print(f"realism model: {int(guide.label.sum())} decoys in {len(guide)} visits, {time.time() - started:.0f}s", flush=True)
        fit(labelled_copies(train, "adversary", args.rate, scorer_path=scorer)).model.booster_.save_model(adversary_path)
        print(f"decoy classifier trained, {time.time() - started:.0f}s", flush=True)
        wash_train = wash.labelled(train, "washer")
        wash.fit(wash_train).save_model(washer_path)
        size_file.write_text(json.dumps({"people": len(train), "readings": len(wash_train)}))
    adversary = lgb.Booster(model_file=adversary_path)
    test_set = labelled_copies(test, f"{args.split}-auc", args.rate, scorer_path=scorer)
    scores = adversary.predict(test_set[adversary.feature_name()])
    auc, lo, hi = auc_with_interval(test_set["label"].to_numpy(), scores, test_set["pid"].to_numpy())
    print(f"decoy classifier on {args.split}: AUC {auc:.3f} [{lo:.3f}, {hi:.3f}], {time.time() - started:.0f}s", flush=True)
    wash_test = wash.labelled(test, f"{args.split}-wash", daily_days=None)
    guess = wash.predict(lgb.Booster(model_file=washer_path), wash_test)
    recovered = wash.recovered(wash_test["target"].to_numpy(), guess)
    print(f"washer on {args.split}: recovers {recovered:.3f} of the shift's variance, {time.time() - started:.0f}s", flush=True)

    rows: list[dict] = []
    units = n_readings = skipped = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(_run_one, str(p), f"{args.split}-paths", args.rate, gaps, scorer, adversary_path,
                               washer_path) for p in test]
        for n, f in enumerate(futures):
            res = f.result()
            if res is None:
                skipped += 1
                continue
            units, n_readings = units + res[0], n_readings + res[1]
            rows.extend(res[2])
            if (n + 1) % 25 == 0:
                print(f"{n + 1} people, {time.time() - started:.0f}s", flush=True)
    paths = summarise(rows)
    verdict = {
        "split": args.split, "people": len(test) - skipped, "people_without_room_for_decoys": skipped,
        "visits": units, "readings": n_readings, "decoy_rate": args.rate,
        "decoy_classifier": {"auc": auc, "low": lo, "high": hi, "visits": len(test_set),
                             "decoys": int(test_set["label"].sum())},
        "washer": {"recovered": recovered, "readings": len(wash_test),
                   "trained_on": json.loads(size_file.read_text())},
        "checks": evaluate(rows, recovered),
        "paths": paths,
    }
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", newline="\n")
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n", newline="\n")
    lines = table_lines(paths)
    (out / "table.md").write_text("\n".join(lines) + "\n", newline="\n")
    print("\n".join(lines))
    for c in verdict["checks"]:
        print(f"{'holds' if c['holds'] else 'FAILS'}  {c['id']}: {c['what']} ({c['seen']})")
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
