# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Compares a rebuilt run with the committed one. Standard library only.

    python3 scripts/compare.py results/heldout out/heldout

Prints each check side by side, how many rows of the experiment are identical, and the largest difference in a catch
count. Exits with 1 when a check comes out differently.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def rows(folder: Path) -> list[str]:
    return [line for line in (folder / "rows.jsonl").read_text().splitlines() if line.strip()]


def main() -> int:
    old, new = Path(sys.argv[1]), Path(sys.argv[2])
    a, b = (json.loads((f / "verdict.json").read_text()) for f in (old, new))
    differ = 0
    for x, y in zip(a["checks"], b["checks"], strict=True):
        same = x["holds"] == y["holds"]
        differ += not same
        print(f"{x['id']}  committed {'holds' if x['holds'] else 'fails'}, rebuilt {'holds' if y['holds'] else 'fails'}"
              f"{'' if same else '   DIFFERENT'}")
    print(f"decoy classifier AUC: committed {a['decoy_classifier']['auc']:.4f}, rebuilt {b['decoy_classifier']['auc']:.4f}")
    print(f"washer recovers: committed {a['washer']['recovered']:.4f}, rebuilt {b['washer']['recovered']:.4f}")
    left, right = rows(old), rows(new)
    same_rows = sum(x == y for x, y in zip(left, right, strict=False))
    print(f"rows of the experiment: {len(left)} committed, {len(right)} rebuilt, {same_rows} identical byte for byte")
    paths = a["paths"].keys() & b["paths"].keys()
    worst = max(paths, key=lambda k: abs(a["paths"][k].get("caught", 0) - b["paths"][k].get("caught", 0)))
    gap = abs(a["paths"][worst].get("caught", 0) - b["paths"][worst].get("caught", 0))
    print(f"largest difference in people caught: {gap} of {a['paths'][worst]['people']} ({worst})")
    if (old / "llm.json").exists() and (new / "llm.json").exists():
        same = (old / "llm.json").read_text().replace("\r\n", "\n") == (new / "llm.json").read_text()
        print(f"language-model results from cached answers: {'identical' if same else 'different'}")
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
