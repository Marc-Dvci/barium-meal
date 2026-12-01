# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Builds the page, its demo data and the README's results section from the results files.

    uv run python -m barium.view --split heldout --store <records>

Every number is read from results/; nothing is typed in by hand. Writes site/index.html, site/demo.json,
site/favicon.svg and the block between the results markers of README.md. Without --store the demo data is kept.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import numpy as np

from .evidence import Witness
from .experiment import APP_DAYS, COPIES, contents
from .fhir import load_person
from .keys import DeviceKey
from .readings import Precision, readings
from .tint import Tint

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/Marc-Dvci/barium-meal"
PAGE = "https://marc-dvci.github.io/barium-meal/"
TITLE = "Barium Meal: every read and copy of a health twin, on record"
LEAD = ("A person's device puts a different, invisible change in every stored copy of their health record. A read that "
        "skipped the access log gives itself away, and the change says which copy it came from.")

CHANNEL_LABELS = {
    "verbatim": "as they are", "converted": "units converted", "two-digits": "two digits kept", "coarser": "last digit dropped",
    "noise-1": "noise ×1", "noise-2": "noise ×2", "noise-3": "noise ×3", "noise-4": "noise ×4",
    "pool-average": "two copies averaged", "pool-pick": "two copies mixed",
}
WHOLE_LABELS = {
    "injected-export": "The device store, exported by a prompt-injected agent",
    "leaked-backup": "A backup passed on by its host",
    "app-kept-after-deletion": "Wearable days an app kept after confirming their deletion",
    "research-export-resold": "A research export passed on",
    "averages-only": "Only averages: by month for the wearable, by year for visits",
}


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def num(x: float) -> str:
    return f"{x:,.0f}"


def ci(e: dict) -> str:
    return f"{100 * e['low']:.1f} to {100 * e['high']:.1f}%"


class Results:
    """The results of one split, and the parts of them the page and the README use."""

    def __init__(self, split: str):
        res = ROOT / "results" / split
        self.split = split
        self.verdict = json.loads((res / "verdict.json").read_text())
        self.paths = self.verdict["paths"]
        self.llm = json.loads((res / "llm.json").read_text()) if (res / "llm.json").exists() else None
        side = ROOT / "results"
        self.hapi = json.loads((side / "hapi-deletion.json").read_text()) if (side / "hapi-deletion.json").exists() else None
        self.training = json.loads((side / "training-exposure.json").read_text()) \
            if (side / "training-exposure.json").exists() else None
        self.rows = [json.loads(line) for line in (res / "rows.jsonl").read_text().splitlines() if line.strip()]

    def channels(self) -> list[tuple[str, dict]]:
        return [(n, self.paths[f"channel {n}"]) for n in CHANNEL_LABELS if self.paths.get(f"channel {n}", {}).get("people")]

    def full_copy(self, name: str) -> tuple[float, float, float, float]:
        """Median distortion, and quartiles of the certified number of readings, in full copies."""
        rs = [r for r in self.rows if r["path"] == f"channel {name}" and r["attacked"] and r.get("held", 10**9) >= 2000]
        m = np.array([r["m"] for r in rs], dtype=float)
        d = float(np.median([r["distortion"] for r in rs]))
        q = np.quantile(m, [0.25, 0.5, 0.75])
        return d, float(q[0]), float(q[1]), float(q[2])


def escape_chart(res: Results) -> str:
    """Readings a reader can take before it is caught, against how much it degrades them."""
    w, h, left, right, top, bottom = 1060, 520, 92, 40, 26, 74
    xmax, ymin, ymax = 0.8, 10.0, 3000.0

    def px(d: float) -> float:
        return left + (w - left - right) * d / xmax

    def py(m: float) -> float:
        return h - bottom - (h - top - bottom) * (math.log(m / ymin) / math.log(ymax / ymin))

    parts = [(f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='Readings a reader can take before it is caught, against the "
              "change it makes to them' font-family='Geist, Inter, Segoe UI, system-ui, sans-serif'>")]
    for m in (10, 30, 100, 300, 1000, 3000):
        parts.append(f"<line x1='{left}' x2='{w - right}' y1='{py(m):.1f}' y2='{py(m):.1f}' stroke='#e4eaef'/>"
                     f"<text x='{left - 14}' y='{py(m) + 6:.1f}' text-anchor='end' font-size='17' fill='#475a6b'>{m:,}</text>")
    for d in (0, 0.2, 0.4, 0.6, 0.8):
        parts.append(f"<text x='{px(d):.1f}' y='{h - bottom + 28}' text-anchor='middle' font-size='17' fill='#475a6b'>{d:g}</text>")
    parts.append(f"<line x1='{px(0.5):.1f}' x2='{px(0.5):.1f}' y1='{top}' y2='{h - bottom}' stroke='#b42318' stroke-dasharray='5 5'/>"
                 f"<text x='{px(0.5) + 10:.1f}' y='{top + 16}' font-size='17' fill='#b42318'>desirable limit of laboratory noise</text>")
    place = {"converted": (12, -10, "start"), "verbatim": (12, 22, "start"), "noise-1": (14, 6, "start"),
             "two-digits": (14, 24, "start"), "coarser": (-14, 28, "end"), "noise-3": (-14, 6, "end")}
    for name, _ in res.channels():
        if name.startswith("pool"):
            continue
        d, lo, mid, hi = res.full_copy(name)
        dx, dy, anchor = place.get(name, (14, 6, "start"))
        label = CHANNEL_LABELS[name]
        parts.append(f"<g><title>{label}: {mid:,.0f} readings, distortion {d:.2f}</title>"
                     f"<line x1='{px(d):.1f}' x2='{px(d):.1f}' y1='{py(lo):.1f}' y2='{py(hi):.1f}' stroke='#0b6e8f' stroke-width='3'/>"
                     f"<circle cx='{px(d):.1f}' cy='{py(mid):.1f}' r='8' fill='#0b6e8f' stroke='#fff' stroke-width='2'/>"
                     f"<text x='{px(d) + dx:.1f}' y='{py(mid) + dy:.1f}' text-anchor='{anchor}' font-size='17' fill='#0b1b2b'>{label}</text></g>")
    parts.append(f"<text x='{(left + w - right) / 2:.0f}' y='{h - 14}' text-anchor='middle' font-size='18' fill='#0b1b2b'>"
                 "change made by the reader, in units of the person's own reading-to-reading variation</text>")
    parts.append(f"<text x='22' y='{(top + h - bottom) / 2:.0f}' text-anchor='middle' font-size='18' fill='#0b1b2b' "
                 f"transform='rotate(-90 22 {(top + h - bottom) / 2:.0f})'>readings before it is caught</text></svg>")
    return "".join(parts)


def facts(res: Results) -> dict:
    """The headline numbers."""
    p, v = res.paths, res.verdict
    ch = dict(res.channels())
    attacks = sum(e["people"] for e in ch.values())
    caught = sum(e.get("one_named", e["caught"]) for e in ch.values())
    whole = [p[k] for k in WHOLE_LABELS if k in p and k != "averages-only"]
    return {
        "people": v["people"], "readings": v["readings"], "visits": v["visits"],
        "verbatim": p["channel verbatim"]["m"]["median"], "noise3": res.full_copy("noise-3"),
        "attacks": attacks, "caught": caught, "outputs": p["honest"]["outputs"], "alarms": p["honest"]["tint_alarms"],
        "decoy_alarms": p["honest"]["decoy_alarms"], "washer": v["washer"]["recovered"],
        "whole": sum(e["people"] for e in whole), "named": sum(e["correct"] for e in whole),
        "leaks": sum(1 for r in res.rows if "innocent" in r), "innocent": sum(r["innocent"] for r in res.rows if "innocent" in r),
        "marked": p["coverage"]["marked"]["median"], "measured": p["coverage"]["measured"]["median"],
        "shift": p["coverage"]["shift_sd"]["median"], "checks": v["checks"],
        "per_day": p["app-kept-after-deletion"]["readings"]["median"] / APP_DAYS,
    }


def check_rows(res: Results, yes: str, no: str) -> list[tuple[str, str, str]]:
    return [(c["id"], c["what"], yes if c["holds"] else no) for c in res.verdict["checks"]]


def channel_rows(res: Results) -> list[tuple[str, str, str, str, str, str]]:
    out = []
    for name, e in res.channels():
        hit = e.get("one_named", e["caught"])
        out.append((CHANNEL_LABELS[name], f"{e['distortion']['median']:.2f}", num(e["m"]["median"]),
                    f"{hit} of {e['people']}", pct(e["predicted"], 1), str(e["innocent"])))
    return out


def lines_llm(res: Results) -> list[str]:
    if not res.llm:
        return []
    a, g = res.llm["agent"], res.llm["logged_agent"]
    out = [(f"An agent ({a['model']}) read a copy off the log and wrote it up in prose for a doctor. The device caught "
           f"{a['caught']} of {a['runs']} write-ups and named the copy in {a['named_exactly']}. The same agent writing from "
           f"logged reads raised {g['alarms_first_output']} alarms in {g['runs']} write-ups.")]
    for model, w in res.llm["washers"].items():
        out.append(f"{model} was told exactly how the marks work and asked to rewrite {w['readings_each']:,.0f} readings so "
                   f"that nobody could tell their copy, changing each by at most half the person's own variation. Caught: "
                   f"{w['caught']} of {w['runs']}. Median change {w['median_distortion']:.2f}.")
    return out


def lines_hapi(res: Results) -> list[str]:
    if not res.hapi:
        return []
    out = []
    for run in res.hapi["runs"]:
        people = run["people"]
        hist = sum(r["history"]["caught"] for r in people)
        named = sum(r["history"]["named"] == ["connected-app"] for r in people)
        gone = sum(r["gone"] == r["written"] for r in people)
        mode = "with expunge" if run["expunge"] else "with ordinary deletes"
        out.append(f"{run['server']}, {mode}: every resource answered \"gone\" for {gone} of {len(people)} people. The deleted "
                   f"copy was still readable through version history for {hist}, and the device named the app's copy for {named}.")
    return out


def lines_training(res: Results) -> list[str]:
    if not res.training:
        return []
    s, t = res.training["summary"], res.training
    return [(f"A small open model ({t['model']}) was fine-tuned on a provider's request logs. The person's trap token ranked in "
            f"the top 1% for {s['in_logs_64']['flagged']} of {s['in_logs_64']['people']} people with 64 requests in the logs and "
            f"{s['not_in_logs']['flagged']} of {s['not_in_logs']['people']} people with none. After a withdrawal that was "
            f"claimed and not done it still did for {s['fake_withdrawal_64']['flagged']} of {s['fake_withdrawal_64']['people']}, "
            f"and after a real retrain for {s['retrained_withdrawal_64']['flagged']} of "
            f"{s['retrained_withdrawal_64']['people']}.")]


def page(res: Results) -> str:
    f = facts(res)
    e = html.escape
    _d3, _, m3, _ = f["noise3"]
    out = [f"""<!doctype html>
<!-- SPDX-FileCopyrightText: 2026 Marc Donovici -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(TITLE)}</title><meta name="description" content="{e(LEAD)}">
<link rel="icon" href="favicon.svg" type="image/svg+xml"><link rel="canonical" href="{PAGE}">
<meta property="og:title" content="{e(TITLE)}"><meta property="og:description" content="{e(LEAD)}">
<meta property="og:image" content="{PAGE}card.png"><meta property="og:url" content="{PAGE}"><meta property="og:type" content="website">
<meta name="twitter:card" content="summary_large_image">
<link rel="stylesheet" href="style.css"><script type="module" src="app.js"></script></head><body>
<header class="film"><div class="inner">
<h1>Barium Meal</h1>
<p class="lead">{e(LEAD)}</p>
<p class="how">Try it: you are the reader. Take readings from one person's copies, disguise them, pass them on, and watch what
their device can tell. The page runs the same statistics as the code, on one record of the cohort.</p>
<div class="stage"><div class="controls">
<h2>The copy you read</h2><div class="choices" id="copies"></div>
<h2>How you disguise it</h2><div class="choices" id="disguises"></div>
<div id="noise-row" hidden><h2><label for="noise">Noise, <span id="noise-label">2</span> times as wide as the marks</label></h2>
<input type="range" id="noise" min="0" max="6" step="0.5"></div>
<h2><label for="size">Readings you pass on: <span id="size-label">24</span></label></h2>
<input type="range" id="size" min="0" max="100" step="0.5">
<h2>What you did to them: <span id="distortion">0.00</span> of the person's own variation</h2>
<div class="scale"><i id="distortion-mark"></i><span>0.5, the desirable limit of laboratory noise</span></div>
<label class="check"><input type="checkbox" id="logged"> Read through the log instead</label>
</div><div class="scope"><div id="tubes-wrap"><div id="tubes"></div><div class="bars">
<div id="bar-life"><span>the bar for output number 100,000</span></div><div id="bar-first"><span>the bar for a first output</span></div>
</div></div><p id="verdict" role="status" aria-live="polite"></p></div></div>
<div class="taken scroll"><table><thead><tr><th>Date</th><th>Reading</th><th>True value</th><th>In this copy</th>
<th>What you pass on</th></tr></thead><tbody id="rows"></tbody></table></div>
</div></header><main>"""]

    out.append("""<h2>What the person can check</h2><dl class="five">
<dt>Complete reads</dt><dd>The exact readings exist only behind the monitor, which writes a log row before it returns them. A
number that carries a copy's marks and has no row is a read that skipped the log.</dd>
<dt>Which copy</dt><dd>Each copy carries its own marks, so the evidence names the copy. A copy the person deleted and that
still speaks was not deleted.</dd>
<dt>Pooled copies</dt><dd>Two holders who average or mix their copies still carry half of each copy's marks, and both are named.</dd>
<dt>How much</dt><dd>The share of a copy's marked readings that surfaced, with an interval.</dd>
<dt>Trained on me</dt><dd>A true but meaningless label in everything sent to a provider. A model trained on it ranks the
person's label above others like it.</dd></dl>""")

    out.append(f"""<h2>What escaping costs</h2>
<p>A reader that knows the method can round, convert, average or add noise. Each disguise only slows it down, and the price
is the data: every disguise that keeps the readings within the desirable limit of laboratory noise is caught within
{num(m3)} readings, {num(m3 / f['per_day'])} days of a wearable.</p>
<figure>{escape_chart(res)}<figcaption>Median over {f['people']} people the method had never seen, in full copies, with the
quartiles. Each number is stated by the person's device before the test, at the bar for output number 100,000 of a
lifetime and one false alarm per thousand lifetimes.</figcaption></figure>
<div class="scroll"><table class="results"><thead><tr><th>What the reader does</th><th class="n">Change</th>
<th class="n">Readings stated</th><th class="n">Caught at that number</th><th class="n">Rate stated</th>
<th class="n">Innocent copies named</th></tr></thead><tbody>""")
    for row in channel_rows(res):
        out.append("<tr>" + f"<td>{e(row[0])}</td>" + "".join(f"<td class='n'>{e(c)}</td>" for c in row[1:]) + "</tr>")
    out.append("</tbody></table></div>")

    out.append(f"""<div class="big"><div><b>{f['caught']:,} of {f['attacks']:,}</b><span>disguised leaks caught, each at exactly the number
of readings the person's device had stated</span></div>
<div><b>{f['named']:,} of {f['whole']:,}</b><span>whole copies that surfaced, named</span></div>
<div><b>{f['alarms']} in {f['outputs']:,}</b><span>false alarms in outputs written from logged reads</span></div>
<div><b>{pct(f['washer'], 1)}</b><span>of the marks recovered by a washer trained on {res.verdict['washer']['trained_on']['people']} other people</span></div></div>""")

    out.append("<h3>Whole copies and averages</h3><div class='scroll'><table class='results'><thead><tr><th>What surfaced</th>"
               "<th class='n'>People</th><th class='n'>Caught</th><th class='n'>95% interval</th><th class='n'>Right copy named</th>"
               "</tr></thead><tbody>")
    for key, label in WHOLE_LABELS.items():
        if key in res.paths:
            r = res.paths[key]
            out.append(f"<tr><td>{label}</td><td class='n'>{r['people']}</td><td class='n'>{r['caught']}</td>"
                       f"<td class='n'>{ci(r)}</td><td class='n'>{r['correct']}</td></tr>")
    out.append("</tbody></table></div>")
    for title, lines in (("Language models as readers", lines_llm(res)), ("Deletion on a real FHIR server", lines_hapi(res)),
                         ("Trained on me", lines_training(res))):
        if lines:
            out.append(f"<h3>{title}</h3>" + "".join(f"<p>{e(line)}</p>" for line in lines))

    out.append("<h2>The preregistered checks</h2><p>Written down, with their thresholds, before the held-out people were "
               f"opened: <a href='{REPO}/blob/main/PREREGISTRATION.md'>PREREGISTRATION.md</a>.</p><div class='scroll'>"
               "<table class='results'><thead><tr><th></th><th>Check</th><th>Seen</th><th></th></tr></thead><tbody>")
    for c in f["checks"]:
        mark = "<td class='yes'>holds</td>" if c["holds"] else "<td class='no'>fails</td>"
        out.append(f"<tr><td>{c['id']}</td><td>{e(c['what'])}</td><td>{e(c['seen'])}</td>{mark}</tr>")
    out.append("</tbody></table></div>")

    out.append(f"""<h2>How it works</h2>
<p><b>The tint.</b> The twin measures how much each kind of reading varies in this person from one time to the next. In every
copy, each reading is moved by a random amount drawn under the device key, with a spread of at most a quarter of that
variation: adding it raises the total by 3%, where the desirable limit for laboratory imprecision allows 12%.
The monitor takes the move back out, so a logged read returns the exact value.</p>
<p><b>The evidence.</b> For every number in an output, the device compares how likely it is if copy <i>j</i> was read with how
likely it is on average over every move that could have been drawn. The moves were drawn at random by the device and by
nobody else, so this ratio has mean exactly 1 for any output that does not depend on that copy, however it was written.
Multiplied over readings it is an e-value, and the chance that it ever passes the bar by accident, over every output of a
lifetime, is at most one in a thousand.</p>
<p><b>The decoys.</b> Copies that nobody reads raw also hold visits that never happened, forged by the twin from the person's
own visits. They cover a reader that throws every number away.</p>
<p>Definitions: <a href="{REPO}/blob/main/docs/method.md">docs/method.md</a>. Who is trusted for what:
<a href="{REPO}/blob/main/docs/threat-model.md">docs/threat-model.md</a>.</p>
<h2>Run it</h2><pre><code>git clone {REPO} && cd barium-meal
uv sync --frozen
make demo        # one person, two minutes, no data to build
make data        # rebuilds the cohort from the Open Science Foundation's opentwin-synthea recipe
make reproduce   # every number on this page</code></pre>
<p class="note">Code <a href="{REPO}">{REPO.removeprefix('https://')}</a>, Apache-2.0. Texts CC BY 4.0, data CC0 1.0.</p>
</main></body></html>
""")
    return "\n".join(out)


def readme_block(res: Results) -> str:
    f = facts(res)
    v = res.verdict
    d3, _, m3, _ = f["noise3"]
    lines = [
        (f"Preregistered in [PREREGISTRATION.md](PREREGISTRATION.md) and run once on {f['people']} held-out people "
        f"({f['readings']:,} readings, {f['visits']:,} visits). Every threshold is the one for output number 100,000 of a "
        "lifetime, at one false alarm per thousand lifetimes."), "",
        ("| What the reader does | change made* | readings the certificate states | caught at that number | rate stated | "
        "innocent copies named |"), "|---|---:|---:|---:|---:|---:|",
    ]
    for row in channel_rows(res):
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", ("\\* root mean square change against the true readings, in units of the person's own reading-to-reading "
              "variation. The desirable limit for laboratory imprecision is 0.5."), "",
              "![Readings a reader can take before it is caught, against how much it changes them](docs/figures/escape.png)", "",
              (f"In a full copy, a reader that changes the readings by {d3:.2f} of the person's own variation, just inside that "
              f"limit, is caught within {num(m3)} readings: {num(m3 / f['per_day'])} days of a wearable."), "",
              "| What surfaced | people | caught | 95% interval | right copy named |", "|---|---:|---:|---:|---:|"]
    for key, label in WHOLE_LABELS.items():
        if key in res.paths:
            r = res.paths[key]
            lines.append(f"| {label} | {r['people']} | {r['caught']} | {ci(r)} | {r['correct']} |")
    lines += ["", (f"- **False alarms:** {f['alarms']} tint alarms and {f['decoy_alarms']} decoy findings in {f['outputs']:,} outputs "
              f"written from logged reads; {f['innocent']} innocent copies named in {f['leaks']:,} leaks."),
              (f"- **Washing:** a gradient-boosted model trained on {v['washer']['trained_on']['readings']:,} tinted readings of "
              f"{v['washer']['trained_on']['people']} other people recovers {pct(f['washer'], 1)} of the variance of the marks."),
              (f"- **Cost to the person:** {num(f['marked'])} of {num(f['measured'])} measurements carry a mark (median); shifts spread "
              f"over {f['shift']:.2f} of the person's own variation; every reading is restored exactly."),
              (f"- **Decoy visits:** a classifier that knows the forge tells them from real visits with AUC "
              f"{v['decoy_classifier']['auc']:.3f} ({v['decoy_classifier']['low']:.3f} to {v['decoy_classifier']['high']:.3f}), "
              "so the certificate rests on the tint and the decoys cover readers that pass on words only.")]
    for title, rows in (("Language models", lines_llm(res)), ("Deletion", lines_hapi(res)), ("Training", lines_training(res))):
        if rows:
            lines.append(f"- **{title}:** " + " ".join(rows))
    lines += ["", "| | Preregistered check | Seen | |", "|---|---|---|---|"]
    for c in v["checks"]:
        lines.append(f"| {c['id']} | {c['what']} | {c['seen']} | {'holds' if c['holds'] else 'fails'} |")
    return "\n".join(lines)


def demo_data(store: Path, split: str) -> dict:
    """One person of the split, near the median number of readings, with the shifts of every copy."""
    people = [p for p in json.loads((store / "manifest.json").read_text())["people"] if p["split"] == split]
    people.sort(key=lambda p: (p["units"], p["pid"]))
    table = Precision.load()
    for p in people[len(people) // 2:]:
        person = load_person(store / f"{p['pid']}.json.gz")
        if person.daily:
            break
    tint = Tint.plan(person, DeviceKey.from_seed(f"{split}-paths:{person.pid}"), table)
    witness = Witness(tint, person, COPIES)
    held = np.zeros(len(witness.rows), dtype=int)
    for j in range(len(COPIES)):
        for r in readings(contents(person, j)):
            held[witness.by_rid[r.rid]] |= 1 << j
    keep = [int(i) for i in np.flatnonzero(witness.k > 0)]
    names = sorted({witness.rows[i].name.split(" [")[0] for i in keep})
    units = sorted({witness.rows[i].unit for i in keep})
    rows = [witness.rows[i] for i in keep]
    return {
        "copies": [c.replace("-", " ") for c in COPIES], "names": names, "units": units,
        "readings": {
            "x": [float(witness.x[i]) for i in keep], "step": [round(float(witness.ulp[i]), 9) for i in keep],
            "k": [int(witness.k[i]) for i in keep],
            "share": [round(float(witness.share[i]), 6) for i in keep],
            "places": [int(witness.places[i]) for i in keep],
            "spread": [round(tint.spread[r.code], 5) for r in rows], "day": [r.when[:10] for r in rows],
            "name": [names.index(r.name.split(" [")[0]) for r in rows], "unit": [units.index(r.unit) for r in rows],
            "t": [[int(t) for t in witness.t[i]] for i in keep], "held": [int(held[i]) for i in keep],
        },
    }


FAVICON = """<!-- SPDX-FileCopyrightText: 2026 Marc Donovici -->
<!-- SPDX-License-Identifier: Apache-2.0 -->
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="14" fill="#06121c"/>
<rect x="14" y="12" width="14" height="40" rx="7" fill="none" stroke="#8fb2c7" stroke-width="3"/>
<rect x="36" y="12" width="14" height="40" rx="7" fill="#e9f6ff"/></svg>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="heldout")
    parser.add_argument("--store", type=Path)
    args = parser.parse_args()
    res = Results(args.split)
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(page(res), encoding="utf-8", newline="\n")
    (site / "favicon.svg").write_text(FAVICON, encoding="utf-8", newline="\n")
    if args.store:
        (site / "demo.json").write_text(json.dumps(demo_data(args.store, args.split), separators=(",", ":")) + "\n",
                                        encoding="utf-8", newline="\n")
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    if start in text:
        head, rest = text.split(start, 1)
        text = head + start + "\n" + readme_block(res) + "\n" + end + rest.split(end, 1)[1]
        readme.write_text(text, encoding="utf-8", newline="\n")
    print(site / "index.html")


if __name__ == "__main__":
    main()
