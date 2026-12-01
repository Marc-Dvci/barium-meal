# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""One command for the main results.

    uv run python -m barium.reproduce --store <records> --split dev

Steps, all with fixed seeds:

1. Realism models for the forge, stage by stage, each trained on the previous stage's decoys in train people.
2. The evaluation adversary: a fresh classifier trained on decoys of the final forge in train people.
3. Its AUC on the chosen split, with a 95% interval from resampling people.
4. Every path for every person of the split (`barium.experiment`), with the adversary as the ranking reader.
5. Tables and a machine-readable verdict in `results/<split>/`.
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

from .adversaries.features import unit_features
from .adversaries.gbdt import WORKERS, booster_scorer, fit, labelled_copies
from .experiment import run_person
from .stats import auc_with_interval, clopper_pearson

ROOT = Path(__file__).resolve().parents[2]

_RANKERS: dict[str, lgb.Booster] = {}


def _ranker(model_path: str):
    if model_path not in _RANKERS:
        _RANKERS[model_path] = lgb.Booster(model_file=model_path)
    booster = _RANKERS[model_path]
    columns = booster.feature_name()

    def rank(copy) -> dict[str, float]:
        feats = unit_features(copy).reindex(columns=columns)
        return dict(zip(feats.index, booster.predict(feats), strict=True))

    return rank


def _run_one(path: str, run: str, rate: float, gaps: dict, scorer_path: str | None, adversary: str):
    scorer = booster_scorer(scorer_path) if scorer_path else None
    result = run_person(Path(path), run, rate, gaps, scorer=scorer, ranker=_ranker(adversary))
    return None if result is None else (result.n_real, result.rows)


def summarise(rows: list[dict]) -> dict:
    """Per path (and share, where the path has one): rates with exact 95% intervals."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        key = row["path"] + (f" {row['share']:.2f}" if "share" in row else "")
        groups[key].append(row)
    out = {}
    for key, rs in sorted(groups.items()):
        n = len(rs)
        caught = sum(bool(r["caught"]) for r in rs)
        lo, hi = clopper_pearson(caught, n)
        entry = {"people": n, "caught": caught, "rate": caught / n, "low": lo, "high": hi}
        if "predicted" in rs[0]:
            entry["predicted"] = float(np.mean([r["predicted"] for r in rs]))
        if "correct" in rs[0]:
            correct = sum(bool(r["correct"]) for r in rs)
            entry["named_correctly"] = correct / n
            entry["named_low"], entry["named_high"] = clopper_pearson(correct, n)
        if "covered" in rs[0]:
            covered = sum(bool(r["covered"]) for r in rs)
            entry["meter_coverage"] = covered / n
        if "among_tied" in rs[0]:
            entry["among_tied"] = sum(bool(r["among_tied"]) for r in rs) / n
        if "value" in rs[0]:
            values = np.array([r["value"] for r in rs])
            entry["median"] = float(np.median(values))
            entry["quartiles"] = [float(np.quantile(values, 0.25)), float(np.quantile(values, 0.75))]
        out[key] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--stages", type=int, default=int(os.environ.get("BARIUM_STAGES", "1")))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--models", type=Path, default=ROOT / "work" / "models")
    args = parser.parse_args()
    started = time.time()
    out = ROOT / "results" / args.split
    out.mkdir(parents=True, exist_ok=True)
    args.models.mkdir(parents=True, exist_ok=True)
    gaps = json.loads((ROOT / "data" / "type-gaps.json").read_text())
    people = json.loads((args.store / "manifest.json").read_text())["people"]
    train = [args.store / f"{p['pid']}.json.gz" for p in people if p["split"] == "train"]
    test = [args.store / f"{p['pid']}.json.gz" for p in people if p["split"] == args.split]
    if args.limit:
        train, test = train[: args.limit], test[: max(1, args.limit // 3)]

    scorer = None
    for stage in range(args.stages):
        guide = labelled_copies(train, f"guide-{stage}", args.rate, scorer_path=scorer)
        path = args.models / f"realism-{stage + 1}.txt"
        fit(guide).model.booster_.save_model(str(path))
        scorer = str(path)
        print(f"realism model {stage + 1}: {int(guide.label.sum())} decoys in {len(guide)} units")

    train_set = labelled_copies(train, "adversary", args.rate, scorer_path=scorer)
    adversary = fit(train_set)
    adversary_path = args.models / "adversary.txt"
    adversary.model.booster_.save_model(str(adversary_path))
    test_set = labelled_copies(test, f"{args.split}-auc", args.rate, scorer_path=scorer)
    scores = adversary.score(test_set)
    auc, auc_lo, auc_hi = auc_with_interval(test_set["label"].to_numpy(), scores, test_set["pid"].to_numpy())
    print(f"adversary AUC on {args.split}: {auc:.3f} [{auc_lo:.3f}, {auc_hi:.3f}]")

    rows: list[dict] = []
    units = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(_run_one, str(p), f"{args.split}-paths", args.rate, gaps, scorer,
                               str(adversary_path)) for p in test]
        skipped = 0
        for f in futures:
            res = f.result()
            if res is None:
                skipped += 1
                continue
            units += res[0]
            rows.extend(res[1])
    table = summarise(rows)
    verdict = {
        "split": args.split,
        "people": len(test) - skipped,
        "people_without_room": skipped,
        "real_units": units,
        "rate": args.rate,
        "forge_stages": args.stages,
        "adversary_auc": {"auc": auc, "low": auc_lo, "high": auc_hi, "units": len(test_set),
                          "decoys": int(test_set["label"].sum())},
        "paths": table,
        "seconds": round(time.time() - started),
    }
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1))
    lines = ["| path | people | caught | 95% interval | predicted | named correctly | meter coverage |",
             "|---|---|---|---|---|---|---|"]
    for key, e in table.items():
        pred = f"{e['predicted']:.3f}" if "predicted" in e else ""
        named = f"{e['named_correctly']:.3f}" if "named_correctly" in e else ""
        cov = f"{e['meter_coverage']:.3f}" if "meter_coverage" in e else ""
        lines.append(f"| {key} | {e['people']} | {e['rate']:.3f} | [{e['low']:.3f}, {e['high']:.3f}] | {pred} | "
                     f"{named} | {cov} |")
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
