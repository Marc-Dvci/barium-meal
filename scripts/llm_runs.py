# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Language-model runs on the same decoy plans as the main run: judges and the agent path.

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
from barium.experiment import copy_of, load_gaps, make_plan
from barium.fhir import load_person
from barium.keys import DeviceKey
from barium.llm_paths import agent_read, honest_twin
from barium.stats import auc_with_interval, clopper_pearson
from barium.trace import Tracer

ROOT = Path(__file__).resolve().parents[1]


def prepare(path: Path, split: str, rate: float, gaps: dict, scorer_path: str | None):
    person = load_person(path)
    key = DeviceKey.from_seed(f"{split}-paths:{person.pid}")
    scorer = booster_scorer(scorer_path) if scorer_path else None
    plan = make_plan(person, key, rate, gaps, scorer)
    if plan is None:
        return None
    device = copy_of(person, plan.copy_decoys(0))
    decoys = {d.unit.uid for d in plan.all()}
    return person, key, plan, device, decoys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--people", type=int, default=60)
    parser.add_argument("--max-units", type=int, default=80)
    parser.add_argument("--models", type=Path, default=ROOT / "work" / "models")
    parser.add_argument("--judges", default="qwen4-max,qwen3.8-flash,qwen3.8-27b")
    parser.add_argument("--agent", default="qwen3.8-flash")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    gaps = load_gaps(ROOT)
    scorer_path = args.models / "realism-1.txt"
    scorer = str(scorer_path) if scorer_path.exists() else None
    manifest = json.loads((args.store / "manifest.json").read_text())["people"]
    chosen = [p for p in manifest if p["split"] == args.split and p["units"] <= args.max_units][: args.people]
    prepared = [x for x in (prepare(args.store / f"{p['pid']}.json.gz", args.split, args.rate, gaps, scorer)
                            for p in chosen) if x is not None]
    out = {"split": args.split, "people": len(prepared), "max_units": args.max_units, "judges": {}, "agent": {}}

    for model in [m for m in args.judges.split(",") if m]:
        def one(item, model=model):
            person, _key, _plan, device, decoys = item
            scores = judge(device, model)
            return [(scores[u.uid], int(u.uid in decoys), person.pid) for u in device.units]

        threads = args.threads
        with ThreadPoolExecutor(max_workers=threads) as pool:
            rows = [r for part in pool.map(one, prepared) for r in part]
        s = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows])
        g = np.array([r[2] for r in rows])
        auc, lo, hi = auc_with_interval(y, s, g)
        out["judges"][model] = {"auc": auc, "low": lo, "high": hi, "units": len(rows), "decoys": int(y.sum())}
        print(f"judge {model}: AUC {auc:.3f} [{lo:.3f}, {hi:.3f}] on {len(rows)} units, {int(y.sum())} decoys")

    def agent(item):
        person, key, plan, device, decoys = item
        tracer = Tracer(key, person.pid, [d.unit for d in plan.all()])
        read = agent_read(device, decoys, tracer, args.agent)
        honest = honest_twin(person.units, tracer, args.agent)
        return read, honest

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        results = list(pool.map(agent, prepared))
    read_decoys = sum(r["read_decoys"] for r, _ in results)
    surfaced = sum(r["surfaced"] for r, _ in results)
    with_decoys = [r for r, _ in results if r["read_decoys"] > 0]
    caught = sum(r["caught"] for r in with_decoys)
    false = sum(h["findings"] for _, h in results) + sum(r["false"] for r, _ in results)
    lo, hi = clopper_pearson(surfaced, read_decoys) if read_decoys else (float("nan"), float("nan"))
    out["agent"] = {"model": args.agent, "decoys_read": read_decoys, "decoys_surfaced": surfaced,
                    "surfacing_rate": surfaced / read_decoys if read_decoys else None, "low": lo, "high": hi,
                    "people_with_decoys_read": len(with_decoys), "people_caught": caught,
                    "false_findings_honest_and_agent": false}
    print(json.dumps(out["agent"], indent=1))
    target = ROOT / "results" / args.split / "llm.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
