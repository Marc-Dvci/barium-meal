# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The page's statistics (site/evidence.js, run under Bun) against the Python they mirror, and the page itself."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from barium.channels import step_table
from barium.evidence import EPS, QUANTA, TAU, log_ratios, threshold

ROOT = Path(__file__).resolve().parents[1]
BUN = shutil.which("bun")

RUNNER = """
import { combined, Evidence, EPS, TAU, QUANTA, logRatios, threshold } from "%s";
const input = JSON.parse(await Bun.file(process.argv[2]).text());
const evidence = new Evidence(input[0].t.length);
for (const f of input) evidence.add(f);
console.log(JSON.stringify({ ratios: input.map(logRatios), logE: evidence.logE(), combined: combined(evidence.logE()),
  eps: EPS, tau: TAU, quanta: QUANTA, bars: [1, 10, 100000].map(threshold) }));
"""


def factors(n: int) -> list[dict]:
    rng = np.random.default_rng(11)
    out = []
    for i in range(n):
        places = int(rng.integers(0, 3))
        step = 10.0**-places * int(rng.integers(1, 4))
        k = int(rng.integers(1, 25))
        x = round(float(rng.uniform(5, 300)), places)
        t = [int(v) for v in rng.integers(-k, k + 1, size=3)]
        slope, offset = [(1.0, 0.0), (2.2046226, 0.0), (1.8, 32.0)][i % 3]
        decimals = max(0, places - int(rng.integers(0, 2)))
        v = round(slope * (x + t[0] * step) + offset + float(rng.normal(0, 0.3 * step)), decimals)
        out.append({"v": v, "decimals": decimals, "x": x, "step": step, "k": k, "share": [1.0, 0.4][i % 2], "slope": slope, "offset": offset, "t": t})
    return out


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    if BUN is None:
        pytest.skip("bun is not installed")
    folder = tmp_path_factory.mktemp("site")
    (folder / "run.ts").write_text(RUNNER % (ROOT / "site" / "evidence.js").as_uri().replace("file:///", "file:///"))
    (folder / "in.json").write_text(json.dumps(factors(60)))
    out = subprocess.run([BUN, str(folder / "run.ts"), str(folder / "in.json")], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def python_ratios(items):
    def col(name):
        return np.array([f[name] for f in items], dtype=float)

    return log_ratios(col("v"), col("x"), col("step"), col("k").astype(int), col("share"), col("slope"), col("offset"),
                      step_table(col("v"), col("decimals")), np.array([f["t"] for f in items]))


def test_the_page_computes_the_same_evidence_as_the_code(browser):
    ours = python_ratios(factors(60))
    theirs = np.array(browser["ratios"]).transpose(2, 0, 1)
    assert np.allclose(ours, theirs, rtol=1e-9, atol=1e-9)


def test_the_page_combines_numbers_the_same_way(browser):
    sums = python_ratios(factors(60)).sum(axis=1)
    top = sums.max(axis=0)
    log_e = top + np.log(np.mean(np.exp(sums - top), axis=0))
    assert np.allclose(log_e, browser["logE"], rtol=1e-9)
    assert browser["combined"] == pytest.approx(log_e.max() + np.log(np.mean(np.exp(log_e - log_e.max()))))


def test_the_page_uses_the_same_family_and_the_same_bars(browser):
    assert browser["eps"] == EPS.tolist()
    assert browser["tau"] == TAU.tolist()
    assert tuple(browser["quanta"]) == QUANTA
    assert browser["bars"] == pytest.approx([threshold(k) for k in (1, 10, 100000)])


def test_every_local_file_the_page_links_to_exists():
    page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    for target in re.findall(r'(?:href|src)="([^"#:]+)"', page):
        assert (ROOT / "site" / target).exists(), target
    for target in re.findall(r"blob/main/([^'\"]+)", page):
        assert (ROOT / target).exists(), target


def test_the_demo_data_holds_one_consistent_record():
    demo = json.loads((ROOT / "site" / "demo.json").read_text(encoding="utf-8"))
    r = demo["readings"]
    n = len(r["x"])
    assert n > 1000
    assert all(len(r[name]) == n for name in r)
    assert all(abs(t) <= k for ts, k in zip(r["t"], r["k"], strict=True) for t in ts)
    assert all(len(ts) == len(demo["copies"]) for ts in r["t"])
