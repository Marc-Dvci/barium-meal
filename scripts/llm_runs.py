# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Language-model runs on the same people, keys and copies as the main run.

    BARIUM_LLM=live uv run python scripts/llm_runs.py --store <records> --split heldout

Without BARIUM_LLM=live every answer comes from cache/llm/. Writes results/<split>/llm.json.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from barium.adversaries.gbdt import booster_scorer
from barium.adversaries.llm_judge import judge
from barium.experiment import CUSTODY, load_gaps, open_case
from barium.fhir import load_person
from barium.keys import DeviceKey
from barium.llm_paths import agent_read, logged_read, model_wash
from barium.readings import Precision
from barium.stats import auc_with_interval, clopper_pearson

ROOT = Path(__file__).resolve().parents[1]


def prepare(path: Path, split: str, rate: float, gaps: dict, scorer_path: Path):
    person = load_person(path)
    key = DeviceKey.from_seed(f"{split}-paths:{person.pid}")
    scorer = booster_scorer(str(scorer_path)) if scorer_path.exists() else None
    return open_case(person, key, rate, gaps, scorer, Precision.load())


def rate_of(rows: list[dict], name: str) -> dict:
    hit = sum(bool(r[name]) for r in rows)
    lo, hi = clopper_pearson(hit, len(rows))
    return {"runs": len(rows), name: hit, "rate": hit / len(rows), "low": lo, "high": hi}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--people", type=int, default=60)
    parser.add_argument("--max-visits", type=int, default=80)
    parser.add_argument("--models", type=Path, default=ROOT / "results" / "models")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--judges", default="qwen4-max,qwen3.8-flash,qwen3.8-27b")
    parser.add_argument("--agent", default="qwen3.8-flash")
    parser.add_argument("--washers", default="qwen4-max,qwen3.8-flash,qwen3.8-27b")
    parser.add_argument("--wash-people", type=int, default=20)
    parser.add_argument("--wash-readings", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    gaps = load_gaps(ROOT)
    manifest = json.loads((args.store / "manifest.json").read_text())["people"]
    chosen = [p for p in manifest if p["split"] == args.split and p["units"] <= args.max_visits]
    cases = []
    for p in chosen:
        if len(cases) == args.people:
            break
        case = prepare(args.store / f"{p['pid']}.json.gz", args.split, args.rate, gaps, args.models / "realism.txt")
        if case is not None and case.person.daily:
            cases.append(case)
    out: dict = {"split": args.split, "people": len(cases), "max_visits": args.max_visits, "judges": {}, "washers": {}}

    def each(fn):
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            return list(pool.map(fn, cases))

    target = args.out / args.split / "llm.json"
    target.parent.mkdir(parents=True, exist_ok=True)

    reads = each(lambda c: agent_read(c, args.agent, j=cases.index(c) % CUSTODY))
    logged = each(lambda c: logged_read(c, args.agent))
    written, given = sum(r["written"] for r in reads), sum(r["given"] for r in reads)
    out["agent"] = {
        "model": args.agent, **rate_of(reads, "caught"),
        "named_exactly": sum(r["named"] == [r["copy"]] for r in reads),
        "innocent_named": sum(bool(set(r["named"]) - {r["copy"]}) for r in reads),
        "readings_given": given, "readings_recognised": written, "recognised": written / given,
        "median_log_e": float(np.median([r["log_e"] for r in reads])),
        "decoys_read": sum(r["decoys_read"] for r in reads), "decoys_surfaced": sum(r["decoys_surfaced"] for r in reads),
    }
    out["logged_agent"] = {
        "model": args.agent, "runs": len(logged), "readings_recognised": sum(r["written"] for r in logged),
        "alarms_first_output": sum(r["caught_first"] or bool(r["named"]) for r in logged),
        "decoy_findings": sum(r["decoy_findings"] for r in logged),
        "median_log_e": float(np.median([r["log_e"] for r in logged])),
    }
    print(json.dumps({k: out[k] for k in ("agent", "logged_agent")}, indent=1), flush=True)
    target.write_text(json.dumps(out, indent=1) + "\n", newline="\n")

    for model in [m for m in args.washers.split(",") if m]:
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            rows = list(pool.map(lambda k, model=model: model_wash(cases[k], model, j=k % CUSTODY, n=args.wash_readings),
                                 range(min(args.wash_people, len(cases)))))
        out["washers"][model] = {
            **rate_of(rows, "caught"), "caught_first": sum(r["caught_first"] for r in rows),
            "innocent_named": sum(bool(set(r["named"]) - {r["copy"]}) for r in rows),
            "readings_each": float(np.median([r["given"] for r in rows])),
            "returned": float(np.median([r["returned"] for r in rows])),
            "median_distortion": float(np.median([r["distortion"] for r in rows if r["distortion"] is not None])),
            "values_over_limit": sum(r["over_limit"] for r in rows), "values": sum(r["returned"] for r in rows),
            "median_log_e": float(np.median([r["log_e"] for r in rows])), "rows": rows,
        }
        print(model, {k: v for k, v in out["washers"][model].items() if k != "rows"}, flush=True)
        target.write_text(json.dumps(out, indent=1) + "\n", newline="\n")

    for model in [m for m in args.judges.split(",") if m]:
        def one(case, model=model):
            device = case.copies[0]
            scores = judge(device, model)
            return [(scores[u.uid], int(u.uid in case.decoy_uids), case.person.pid) for u in device.units]

        rows = [r for part in each(one) for r in part]
        s, y, g = (np.array([r[k] for r in rows]) for k in range(3))
        auc, lo, hi = auc_with_interval(y, s, g)
        out["judges"][model] = {"auc": auc, "low": lo, "high": hi, "visits": len(rows), "decoys": int(y.sum())}
        print(f"judge {model}: AUC {auc:.3f} [{lo:.3f}, {hi:.3f}] on {len(rows)} visits, {int(y.sum())} decoys",
              flush=True)
        target.write_text(json.dumps(out, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    main()
