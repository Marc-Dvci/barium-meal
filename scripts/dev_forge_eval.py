# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Development loop for the forge: train the classifier on train people, report its AUC on dev people.

Stage 0 forges without guidance. Each later stage trains a realism model on the previous stage's train decoys,
forges again with it, and retrains a fresh adversary on the new train decoys before scoring dev. Held-out people
are never loaded here.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from barium.adversaries.gbdt import auc, fit, importances, labelled_copies


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("store", type=Path)
    parser.add_argument("--rate", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--stages", type=int, default=1)
    parser.add_argument("--models", type=Path, default=Path("work-models"))
    args = parser.parse_args()
    args.models.mkdir(exist_ok=True)
    people = json.loads((args.store / "manifest.json").read_text())["people"]
    train = [args.store / f"{p['pid']}.json.gz" for p in people if p["split"] == "train"]
    dev = [args.store / f"{p['pid']}.json.gz" for p in people if p["split"] == "dev"]
    if args.limit:
        train, dev = train[: args.limit], dev[: args.limit // 3]
    scorer = None
    for stage in range(args.stages):
        t0 = time.time()
        # The realism model learns from one key; the adversary is trained and tested on others.
        guide = labelled_copies(train, f"guide-{stage}", args.rate, scorer_path=scorer)
        tr = labelled_copies(train, f"train-{stage}", args.rate, scorer_path=scorer)
        te = labelled_copies(dev, f"dev-{stage}", args.rate, scorer_path=scorer)
        fitted = fit(tr)
        print(f"stage {stage}: {time.time() - t0:.0f}s, decoys train {int(tr.label.sum())}/{len(tr)}, "
              f"dev {int(te.label.sum())}/{len(te)}, dev AUC {auc(fitted, te):.3f}")
        top = importances(fitted).head(8)
        for col in top.index:
            q0 = te[te.label == 0][col].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).tolist()
            q1 = te[te.label == 1][col].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(2).tolist()
            print(f"  {col:16s} real {q0}  decoy {q1}")
        realism = fit(guide)
        scorer = str(args.models / f"realism-{stage + 1}.txt")
        realism.model.booster_.save_model(scorer)


if __name__ == "__main__":
    main()
