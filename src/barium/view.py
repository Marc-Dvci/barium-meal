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

from .checks import USABLE, _below
from .evidence import Witness
from .experiment import APP_DAYS, COPIES, contents
from .fhir import load_person
from .keys import DeviceKey
from .readings import Precision, readings
from .stats import clopper_pearson, holm, upper_bound
from .tint import Tint

ROOT = Path(__file__).resolve().parents[2]
REPO = "https://github.com/Marc-Dvci/barium-meal"
PAGE = "https://marc-dvci.github.io/barium-meal/"
TITLE = "Barium Meal: a completeness test for a health twin's access log"
LEAD = ("A person's device puts a different, invisible change in every stored copy of their health record. In any output "
        "the device sees, a read that skipped the access log gives itself away, and the change says which copy it came from.")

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


def fine(e: dict) -> str:
    """An interval for tens of thousands of replays, where one decimal would round both ends to 100%."""
    return f"{100 * e['low']:.2f} to {100 * e['high']:.2f}%"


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
        self.real = json.loads((side / "real-wearables.json").read_text()) if (side / "real-wearables.json").exists() else None
        self.imported = json.loads((side / "open-twin-import.json").read_text())             if (side / "open-twin-import.json").exists() else None
        self.exact = json.loads((side / "training-exposure-exact.json").read_text()) \
            if (side / "training-exposure-exact.json").exists() else None
        self.addendum = json.loads((res / "addendum.json").read_text()) if (res / "addendum.json").exists() else None
        edge = side / "dev" / "boundaries.json"
        self.edge = json.loads(edge.read_text())["summary"] if edge.exists() else None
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
    xmax, ymin, ymax = 0.9, 10.0, 3000.0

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
             "two-digits": (0, 32, "middle"), "coarser": (16, 6, "start")}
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
    single = [(*res.full_copy(n), n) for n in ch if not n.startswith("pool")]
    within = max((c for c in single if c[0] <= USABLE), key=lambda c: c[2])
    past = max(single, key=lambda c: c[2])
    whole = [p[k] for k in WHOLE_LABELS if k in p and k != "averages-only"]
    return {
        "people": v["people"], "readings": v["readings"], "visits": v["visits"],
        "verbatim": p["channel verbatim"]["m"]["median"], "within": within, "past": past,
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
    out = [(f"An agent ({a['model']}) read a copy off the log and wrote it up in prose for a doctor, once for each of "
           f"{a['runs']} people. The device caught {a['caught']} of {a['runs']} write-ups (95% interval {ci(a)}) and named the "
           f"copy in {a['named_exactly']}. The same agent writing from logged reads raised {g['alarms_first_output']} alarms in "
           f"{g['runs']} write-ups.")]
    if res.llm["washers"]:
        each = ", ".join(f"{m} {w['caught']} of {w['runs']} (median change {w['median_distortion']:.2f})"
                         for m, w in res.llm["washers"].items())
        first = next(iter(res.llm["washers"].values()))
        out.append(f"Language models were told exactly how the marks work and asked to rewrite {first['readings_each']:,.0f} "
                   f"readings of each of {first['runs']} people so that nobody could tell their copy, changing each by at most "
                   f"half the person's own variation. Caught: {each}; each 20 of 20 has a 95% interval of "
                   f"{ci(first)}.")
    return out


def lines_hapi(res: Results) -> list[str]:
    if not res.hapi:
        return []
    runs = {run["expunge"]: run for run in res.hapi["runs"]}
    people = runs[False]["people"]
    found = sum(r["history"]["caught"] for r in people)
    named = sum(r["history"]["named"] == ["connected-app"] for r in people)
    after = sum(r["history"]["caught"] or r["system_history"]["caught"] for r in runs[True]["people"])
    return [(f"On a {runs[False]['server']}, an app's copy of {len(people)} people was deleted resource by resource, and every "
            f"resource then answered \"gone\". Version history still served it for {found} of {len(people)}, and the device named "
            f"the app's copy for {named}. With an expunge after the deletes, nothing of it was left for {len(people) - after}.")]


def lines_real(res: Results) -> list[str]:
    if not res.real:
        return []
    r = res.real
    runs = sum(c["people"] for c in r["channels"].values())
    caught = sum(c["caught"] for c in r["channels"].values())
    innocent = sum(c["innocent"] for c in r["channels"].values())
    return [(f"Hourly Fitbit series of {r['people']} people ({r['readings']:,} readings), a month the method had never seen: {caught} of "
            f"{runs} disguised leaks caught at the size stated, {innocent} innocent copies named, {r['honest_alarms']} alarms on the true "
            f"series, every reading restored for {r['restored']} of {r['people']}. A washer trained on the other people recovers "
            f"{pct(max(0.0, r['washer_recovered']), 1)} of the variance of the marks.")]


def lines_import(res: Results) -> list[str]:
    if not res.imported:
        return []
    r = res.imported
    return [(f"open-twin's normaliseBundle, the gate TwinLLM imports FHIR through, accepts the marked copies of {r['copies_accepted']} of "
            f"{r['people']} people, and the tint of the imported bundle still names the copy for {r['named_after_import']}.")]


def secondary(res: Results) -> list[dict]:
    """The preregistered secondary checks, from the results files they name."""
    out: list[dict] = []

    def add(cid: str, what: str, holds: bool, seen: str) -> None:
        out.append({"id": cid, "what": what, "holds": bool(holds), "seen": seen})

    if res.llm:
        a, g = res.llm["agent"], res.llm["logged_agent"]
        add("L1", "an agent that writes a copy up in prose, off the log, is caught in at least 90% of runs, and no innocent "
            "copy is named", a["caught"] >= 0.9 * a["runs"] and a["innocent_named"] == 0,
            f"caught {a['caught']}/{a['runs']}, innocent {a['innocent_named']}")
        add("L2", "the same agent writing from logged reads raises no alarm at the first-output bar",
            g["alarms_first_output"] == 0, f"{g['alarms_first_output']} alarms in {g['runs']} write-ups")
        inside = {m: w for m, w in res.llm["washers"].items() if w["median_distortion"] <= USABLE}
        add("L3", "each language model told the whole method that rewrites 1,000 readings within half the person's own "
            "variation is caught in at least 90% of runs, and no innocent copy is named",
            bool(inside) and all(w["caught"] >= 0.9 * w["runs"] and w["innocent_named"] == 0 for w in inside.values()),
            ", ".join(f"{m} {w['caught']}/{w['runs']} (change {w['median_distortion']:.2f})"
                      for m, w in res.llm["washers"].items()))
    if res.hapi:
        for run, cid in zip(sorted(res.hapi["runs"], key=lambda r: r["expunge"]), ("D1", "D2"), strict=True):
            n = len(run["people"])
            if cid == "D1":
                hit = sum(r["history"]["named"] == ["connected-app"] for r in run["people"])
                add(cid, "on HAPI FHIR with ordinary deletes, the deleted app copy is found in version history and named",
                    hit == n, f"{hit}/{n}")
            else:
                clean = sum(not r["history"]["caught"] and not r["system_history"]["caught"] for r in run["people"])
                add(cid, "with expunge after the deletes, nothing is found", clean == n, f"{clean}/{n}")
    if res.imported:
        r = res.imported
        add("O1", "open-twin's import accepts the marked copies and their tint names the copy after it",
            r["copies_accepted"] == r["people"] == r["named_after_import"],
            f"accepted {r['copies_accepted']}/{r['people']}, named {r['named_after_import']}/{r['people']}")
    if res.real:
        r = res.real
        low = [_below(c["caught"], c["people"]) for c in r["channels"].values()]
        innocent = sum(c["innocent"] for c in r["channels"].values())
        runs = sum(c["people"] for c in r["channels"].values())
        caught = sum(c["caught"] for c in r["channels"].values())
        add("R1", "on the held-out month of real Fitbit series, P1 and restoration hold, the washer recovers at most 10%, and "
            "no innocent copy is named",
            not any(holm(low)) and r["restored"] == r["people"] and r["washer_recovered"] <= 0.10 and innocent == 0,
            f"caught {caught}/{runs}, restored {r['restored']}/{r['people']}, washer {r['washer_recovered']:.3f}, "
            f"innocent {innocent}")
    if res.training:
        t = res.training["summary"]
        none, full = t["not_in_logs"], t["in_logs_64"]
        fake, done = t["fake_withdrawal_64"], t["retrained_withdrawal_64"]
        add("T1", "trap tokens flag at most 3% of people outside the provider's logs and at least 80% of people with 64 "
            "requests in them", none["flagged"] <= 0.03 * none["people"] and full["flagged"] >= 0.8 * full["people"],
            f"outside {none['flagged']}/{none['people']}, 64 requests {full['flagged']}/{full['people']}")
        add("T2", "after a withdrawal claimed and not done at least half of them are still flagged, after a real retrain at "
            "most 10%", fake["flagged"] >= 0.5 * fake["people"] and done["flagged"] <= 0.1 * done["people"],
            f"claimed {fake['flagged']}/{fake['people']}, retrained {done['flagged']}/{done['people']}")
    return out


def _sum(entries) -> tuple[int, int]:
    entries = list(entries)
    return sum(e["caught"] for e in entries), sum(e["replays"] for e in entries)


def _within(edge: dict) -> list[str]:
    """The disguises whose change stays within the limit when the reader takes the least-marked readings first."""
    return [n for n, e in edge["least_marked"].items() if e["change_median"] is not None and e["change_median"] <= USABLE]


def lines_edge(res: Results, markdown: bool = True) -> list[str]:
    """The readers of the threat model's edge, on the development people, in one paragraph."""
    s = res.edge
    if not s:
        return []
    cert = s["certificate"]
    fresh = _sum(c["fresh"] for c in cert.values())
    same, stated = sum(c["certified_same_size"] for c in cert.values()), sum(c["people"] for c in cert.values())
    within = _within(s)
    least = _sum(s["least_marked"][n]["at_1000"] for n in within)
    known = _sum(s["known"][k] for k in s["known"] if not k.endswith("certified+same") and not k.endswith(" 0"))
    three = _sum(s["pooled"][k] for k in ("3 mean", "3 midrange"))
    log = s["logged"]
    where = ("(`scripts/boundaries.py`, [threat model](docs/threat-model.md#the-claim-defined-against-these-readers))"
             if markdown else "(scripts/boundaries.py)")
    return [(f"On the {s['people']} development people {where}, fresh replays caught {fresh[0]:,} of {fresh[1]:,} readers "
             f"at the sizes the registered rule states, and the rule with a guarantee keeps the same size for {same:,} of "
             f"{stated:,} certificates and moves the rest one step up. At 1,000 readings, readers within the limit are "
             f"caught{' in every replay' if all(x[0] == x[1] for x in (least, known, three)) else ''}: taking the "
             f"least-marked readings first, {least[0]:,} of {least[1]:,} over "
             f"{len(within)} disguises; mixing 250 or 1,000 true values known from elsewhere into readings from a copy, "
             f"{known[0]:,} of {known[1]:,}; three copies averaged or written as the middle of their values, {three[0]:,} of "
             f"{three[1]:,}. Exact values from logged reads, passed on: {log['alarms_first_output']} alarms in "
             f"{log['replays']:,} replays.")]


EDGE_LABELS = {"mean": "averaged", "midrange": "middle of lowest and highest"}


def edge_block(res: Results) -> str:
    """The threat model's table of readers at the edge, from results/dev/boundaries.json."""
    s = res.edge
    if not s:
        return ""
    lines = ["The certificate, for a reader that takes its readings at random:", "",
             ("| Disguise | registered size (median) | caught in 400 fresh replays at that size | people whose exact bound "
             "reaches 95% | size with a guarantee (median) | same size as registered |"), "|---|---:|---:|---:|---:|---:|"]
    for name, c in s["certificate"].items():
        fr = c["fresh"]
        lines.append(f"| {CHANNEL_LABELS[name]} | {num(c['registered_median'])} | {fr['caught']:,} of {fr['replays']:,} "
                     f"({pct(fr['rate'], 1)}) | {c['fresh_bound_reaches_target']} of {c['people']} | {num(c['certified_median'])} "
                     f"| {c['certified_same_size']} of {c['people']} |")
    lines += ["", ("A reader that takes the least-marked readings first. Rates at 1,000 readings count the people with at least "
                   "1,000 marked readings, 200 replays each:"), "",
              ("| Disguise | size with a guarantee (median) | people certified within 1,000 | caught at 1,000 | 95% interval | "
              "change at 1,000 (median) |"), "|---|---:|---:|---:|---:|---:|"]
    for name, c in s["least_marked"].items():
        a = c["at_1000"]
        size = num(c["certified_median"]) if c["certified_median"] else "above 2,400"
        lines.append(f"| {CHANNEL_LABELS[name]} | {size} | {c['certified_within_1000']} of {c['people']} | {a['caught']:,} of "
                     f"{a['replays']:,} | {fine(a)} | {c['change_median']:.2f} |")
    lines += ["", ("Readings from a copy mixed with true values known from elsewhere, and pooled copies, 200 replays per "
                   "person:"), "", "| Reader | people | caught | 95% interval | change (median) |", "|---|---:|---:|---:|---:|"]

    def order(key: str) -> tuple:
        name, extra = key.split(" ", 1)
        return (name != "verbatim", extra == "certified+same", int(extra) if extra.isdigit() else 0)

    for key in sorted(s["known"], key=order):
        c = s["known"][key]
        name, extra = key.split(" ", 1)
        if extra == "certified+same":
            label = f"{CHANNEL_LABELS[name]}: the size with a guarantee from the copy, and as many known values"
        else:
            label = f"{CHANNEL_LABELS[name]}: 1,000 from the copy, {int(extra):,} known values"
        lines.append(f"| {label} | {c['people']} | {c['caught']:,} of {c['replays']:,} | {fine(c)} | {c['change_median']:.2f} |")
    for key, c in s["pooled"].items():
        holders, rule = key.split(" ")
        lines.append(f"| {holders} copies {EDGE_LABELS[rule]}, 1,000 readings | {c['people']} | {c['caught']:,} of "
                     f"{c['replays']:,} | {fine(c)} | {c['change_median']:.2f} |")
    log = s["logged"]
    lines += ["", (f"Exact values from logged reads, every marked reading of a person passed on: {log['alarms_first_output']} "
                   f"alarms at the first-output bar and {log['copies_named']} copies named in {log['replays']:,} replays over "
                   f"{log['people']} people (exact 95% bound on the alarm rate: {pct(log['alarm_rate_upper_95'], 2)}).")]
    return "\n".join(lines)


def addendum_note(res: Results) -> str:
    """What was computed after the run, in one paragraph."""
    if not res.addendum:
        return ""
    x, w = res.addendum["p8_exact"], res.addendum["without_the_person_opened_in_development"]
    failing = [c["id"] for c in w["checks"] if not c["holds"]]
    without = "every primary check holds" if not failing else "the checks that fail are " + ", ".join(failing)
    return ("The registered verdict stands: P8 fails. Two analyses computed after the run, in "
            f"`results/{res.split}/addendum.json`, are exploratory and change no verdict. At a share of one half, "
            f"{x['caught']['0.50']} people were caught where {x['expected']['0.50']} were expected; the registered code of P8 "
            "judges that gap with a normal approximation, and the exact Poisson-binomial probability is "
            f"{x['p_values']['0.50']:.3f}, which Holm's correction would {'reject' if x['rejected_after_holm'] else 'not reject'}. "
            "One held-out person had been the record of the unit tests during development; without that person, "
            f"{without}." + _token_note(res))


def _token_note(res: Results) -> str:
    if not (res.training and res.exact):
        return ""
    a, b = res.training["summary"]["untrained_base"], res.exact["summary"]["untrained_base"]
    return (f" The registered training test draws the other tokens uniformly, which differs a little from the way a key draws the "
            f"true one, and there a model trained on nobody flags {a['flagged']} of {a['people']} people. Ranked among tokens that "
            f"other keys would have drawn, which makes the 1% rate exact, it flags {b['flagged']} of {b['people']}.")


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
    v = res.verdict
    e = html.escape
    m_in, m_past, d_past = f["within"][2], f["past"][2], f["past"][0]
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
<dt>Pooled copies</dt><dd>Holders who average or mix their copies still carry a share of each copy's marks, so the device
names at least one of them, and the decoy visits they share name both.</dd>
<dt>How much</dt><dd>The share of a copy's marked readings that surfaced, with an interval.</dd>
<dt>Trained on me</dt><dd>A true but meaningless label in everything sent to a provider. A model trained on it ranks the
person's label above others like it.</dd></dl>""")

    out.append(f"""<h2>What escaping costs</h2>
<p>A reader that knows the method can round, convert, average or add noise. Each disguise tested slows it down, and the
price is the data: every disguise tested that keeps the readings within the desirable limit of laboratory noise is caught
within {num(m_in)} readings, {num(m_in / f['per_day'])} days of a wearable. The noisiest one tested changes them by
{d_past:.2f} of the person's own variation, past that limit, and is caught within {num(m_past)}.</p>
<figure>{escape_chart(res)}<figcaption>Median over {f['people']} people the method had never seen, in full copies, with the
quartiles. Each number is the person's device's own estimate, stated before the test, at the bar for output number
100,000 of a lifetime and one false alarm per thousand lifetimes.</figcaption></figure>
<div class="scroll"><table class="results"><thead><tr><th>What the reader does</th><th class="n">Change</th>
<th class="n">Readings stated</th><th class="n">Caught at that number</th><th class="n">Rate in the replays</th>
<th class="n">Innocent copies named</th></tr></thead><tbody>""")
    for row in channel_rows(res):
        out.append("<tr>" + f"<td>{e(row[0])}</td>" + "".join(f"<td class='n'>{e(c)}</td>" for c in row[1:]) + "</tr>")
    out.append("</tbody></table></div>")

    out.append(f"""<div class="big"><div><b>{f['caught']:,} of {f['attacks']:,}</b><span>disguised leaks caught ({len(res.channels())} disguises,
{f['people']} people), each at exactly the number of readings the person's device had stated</span></div>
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
    for title, lines in (("Language models as readers", lines_llm(res)), ("Real wearables", lines_real(res)),
                         ("The foundation's own import", lines_import(res)),
                         ("Deletion on a real FHIR server", lines_hapi(res)), ("Trained on me", lines_training(res)),
                         ("Readers at the edge", lines_edge(res, markdown=False))):
        if lines:
            out.append(f"<h3>{title}</h3>" + "".join(f"<p>{e(line)}</p>" for line in lines))

    if res.llm and res.llm.get("judges"):
        a = v["decoy_classifier"]
        judged = ", ".join(f"{m} {j['auc']:.2f}" for m, j in res.llm["judges"].items())
        out.append(f"<h3>Decoy visits</h3><p>A classifier that knows the forge tells decoy visits from real ones with AUC {a['auc']:.2f}, "
                   f"and language models asked to find inserted entries reach {e(judged)}. So the certificate rests on the tint, and "
                   "the decoys cover readers that pass on words only.</p>")
    out.append("<h2>The preregistered checks</h2><p>Written down, with their thresholds, before the held-out people were "
               f"opened: <a href='{REPO}/blob/main/PREREGISTRATION.md'>PREREGISTRATION.md</a>.</p><div class='scroll'>"
               "<table class='results'><thead><tr><th>No.</th><th>Check</th><th>Seen</th><th>Verdict</th></tr></thead><tbody>")
    for c in [*f["checks"], *secondary(res)]:
        mark = "<td class='yes'>holds</td>" if c["holds"] else "<td class='no'>fails</td>"
        out.append(f"<tr><td>{c['id']}</td><td>{e(c['what'])}</td><td>{e(c['seen'])}</td>{mark}</tr>")
    out.append("</tbody></table></div>")
    if res.addendum:
        out.append(f"<p>{e(addendum_note(res)).replace('`', '')}</p>")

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
make demo        # one person, six copies, a minute, no data to build
make data        # rebuilds the cohort from the Open Science Foundation's opentwin-synthea recipe
make reproduce   # every number on this page</code></pre>
<p>From an empty machine, one command in Docker builds the cohort and every result. On a GitHub runner it
<a href="{REPO}/actions/runs/46849606096">gave every check and table on this page byte for byte</a>, in 34 minutes.</p>
<p class="note">Code <a href="{REPO}">{REPO.removeprefix('https://')}</a>, Apache-2.0. Texts CC BY 4.0, data CC0 1.0.</p>
</main></body></html>
""")
    return "\n".join(out)


def readme_block(res: Results) -> str:
    f = facts(res)
    v = res.verdict
    d_in, _, m_in, _, _ = f["within"]
    d_past, _, m_past, _, _ = f["past"]
    lines = [
        (f"Preregistered in [PREREGISTRATION.md](PREREGISTRATION.md) and run once on {f['people']} held-out people "
        f"({f['readings']:,} readings, {f['visits']:,} visits). Every threshold is the one for output number 100,000 of a "
        "lifetime, at one false alarm per thousand lifetimes. The certificate of this run is the registered estimate: the "
        "smallest number of readings at which 97 of 100 replays were caught."), "",
        ("| What the reader does | change made* | readings the certificate states | caught at that number | rate in the "
        "replays | innocent copies named |"), "|---|---:|---:|---:|---:|---:|",
    ]
    for row in channel_rows(res):
        lines.append("| " + " | ".join(row) + " |")
    lo, hi = clopper_pearson(f["caught"], f["attacks"])
    lines += ["", ("\\* root mean square change against the true readings, over the readings of one output, in units of the "
              "person's own reading-to-reading variation. The desirable limit for laboratory imprecision is 0.5."), "",
              (f"Over the {len(res.channels())} disguises, {f['caught']:,} of {f['attacks']:,} leaks were caught at the number "
               f"the certificate stated (95% interval {100 * lo:.1f} to {100 * hi:.1f}%), each disguise once per person."), "",
              "![Readings a reader can take before it is caught, against how much it changes them](docs/figures/escape.png)", "",
              (f"In a full copy, every disguise tested within that limit is caught within {num(m_in)} readings "
               f"({num(m_in / f['per_day'])} days of a wearable; change {d_in:.2f}). The noisiest one tested changes the readings by "
               f"{d_past:.2f}, past the limit, and is caught within {num(m_past)}."), "",
              "| What surfaced | people | caught | 95% interval | right copy named |", "|---|---:|---:|---:|---:|"]
    for key, label in WHOLE_LABELS.items():
        if key in res.paths:
            r = res.paths[key]
            lines.append(f"| {label} | {r['people']} | {r['caught']} | {ci(r)} | {r['correct']} |")
    lines += ["", (f"- **False alarms:** {f['alarms']} tint alarms and {f['decoy_alarms']} decoy findings in {f['outputs']:,} outputs "
              f"written from logged reads (exact 95% bound on the rate per output: {pct(upper_bound(f['alarms'], f['outputs']), 3)}); "
              f"{f['innocent']} innocent copies named in {f['leaks']:,} leaks (bound: {pct(upper_bound(f['innocent'], f['leaks']), 2)}). "
              "By construction the bar of output number 100,000 names an innocent copy with probability at most 10^-13 per "
              "leak ([method](docs/method.md#a-lifetime))."),
              (f"- **Washing:** a gradient-boosted model trained on {v['washer']['trained_on']['readings']:,} tinted readings of "
              f"{v['washer']['trained_on']['people']} other people recovers {pct(f['washer'], 1)} of the variance of the marks."),
              (f"- **Cost to the person:** {num(f['marked'])} of {num(f['measured'])} measurements carry a mark (median); shifts spread "
              f"over {f['shift']:.2f} of the person's own variation; every reading is restored exactly."),
              (f"- **Decoy visits:** a classifier that knows the forge tells them from real visits with AUC "
              f"{v['decoy_classifier']['auc']:.3f} ({v['decoy_classifier']['low']:.3f} to {v['decoy_classifier']['high']:.3f}), "
              "so the certificate rests on the tint and the decoys cover readers that pass on words only.")]
    for title, rows in (("Language models", lines_llm(res)), ("Real wearables", lines_real(res)), ("Import", lines_import(res)),
                        ("Deletion", lines_hapi(res)), ("Training", lines_training(res)),
                        ("Readers at the edge", lines_edge(res))):
        if rows:
            lines.append(f"- **{title}:** " + " ".join(rows))
    primary, extra = v["checks"], secondary(res)
    lines += ["", (f"**Preregistered checks:** {sum(c['holds'] for c in primary)} of {len(primary)} primary checks hold, with the "
                   f"five that answer the question (P1 to P5), and {sum(c['holds'] for c in extra)} of {len(extra)} secondary "
                   "ones."), "", "| | Preregistered check | Seen | |", "|---|---|---|---|"]
    for c in [*primary, *extra]:
        lines.append(f"| {c['id']} | {c['what']} | {c['seen']} | {'holds' if c['holds'] else 'fails'} |")
    if res.addendum:
        lines += ["", addendum_note(res)]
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
    threats = ROOT / "docs" / "threat-model.md"
    text = threats.read_text(encoding="utf-8")
    start, end = "<!-- boundaries:start -->", "<!-- boundaries:end -->"
    if res.edge and start in text:
        head, rest = text.split(start, 1)
        text = head + start + "\n" + edge_block(res) + "\n" + end + rest.split(end, 1)[1]
        threats.write_text(text, encoding="utf-8", newline="\n")
    print(site / "index.html")


if __name__ == "__main__":
    main()
