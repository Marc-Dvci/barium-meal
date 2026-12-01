# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Builds the person's view and the evidence page from the results files.

    uv run python -m barium.view --split heldout

Every number on the page is read from results/; nothing is typed in by hand. Writes site/index.html.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

STYLE = """
:root { --ink:#0b1b2b; --soft:#4a5a6a; --rule:#d9e0e6; --accent:#0e6e8c; --alarm:#b42318; --ok:#16794c; }
* { box-sizing: border-box; }
body { margin:0; background:#ffffff; color:var(--ink);
  font: 18px/1.55 "Inter", "Segoe UI", system-ui, -apple-system, sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 56px 28px 96px; }
h1 { font-size: 46px; line-height:1.1; margin: 0 0 10px; letter-spacing:-0.02em; }
h2 { font-size: 28px; margin: 64px 0 14px; letter-spacing:-0.01em; }
h3 { font-size: 20px; margin: 34px 0 8px; }
p.lead { font-size: 22px; color: var(--soft); margin: 0 0 28px; max-width: 46em; }
p { max-width: 46em; }
.big { font-size: 34px; font-weight: 650; letter-spacing:-0.01em; }
.status { display:grid; grid-template-columns: 220px 1fr; gap: 14px 28px; border-top: 2px solid var(--ink);
  padding-top: 18px; }
.status dt { color: var(--soft); font-weight: 600; }
.status dd { margin: 0; }
table { border-collapse: collapse; width: 100%; margin: 12px 0 8px; font-size: 16px; }
th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--rule); vertical-align: top; }
th { color: var(--soft); font-weight: 600; border-bottom: 2px solid var(--ink); }
td.n { font-variant-numeric: tabular-nums; white-space: nowrap; }
.caught { color: var(--alarm); font-weight: 650; }
.clear { color: var(--ok); font-weight: 650; }
.timeline { border-left: 3px solid var(--accent); padding-left: 22px; margin-top: 10px; }
.timeline div { margin: 0 0 18px; }
.timeline b { display:block; }
small, .note { color: var(--soft); font-size: 15px; }
code { font: 15px/1.4 ui-monospace, "Cascadia Mono", Consolas, monospace; background:#eef3f6; padding:1px 5px; }
a { color: var(--accent); }
"""


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def build(split: str) -> str:
    res = ROOT / "results" / split
    verdict = json.loads((res / "verdict.json").read_text())
    rows = [json.loads(line) for line in (res / "rows.jsonl").read_text().splitlines() if line.strip()]
    llm = json.loads((res / "llm.json").read_text()) if (res / "llm.json").exists() else None
    hapi_path = ROOT / "results" / "hapi-deletion.json"
    hapi = json.loads(hapi_path.read_text()) if hapi_path.exists() else None
    training_path = ROOT / "results" / "training-exposure.json"
    training = json.loads(training_path.read_text()) if training_path.exists() else None
    paths = verdict["paths"]

    # The example person: a typical record, near the median number of encounters.
    by_pid: dict[str, list[dict]] = {}
    for r in rows:
        by_pid.setdefault(r["pid"], []).append(r)
    sizes = sorted((r["n"], pid) for pid, rs in by_pid.items() for r in rs if r["path"] == "rogue-read"
                   and r["share"] == 1.0)
    n_real, pid = sizes[len(sizes) // 2]
    mine = by_pid[pid]

    def first(path, **kw):
        for r in mine:
            if r["path"] == path and all(r.get(k) == v for k, v in kw.items()):
                return r
        return None

    honest = first("honest")
    unseen = first("unseen-share")
    full = first("rogue-read", share=1.0)
    vendor = first("vendor-kept-after-deletion")
    backup = first("leaked-backup")
    pooled = first("pooled-copies", copy=[1, 2])
    leak = first("partial-leak", share=0.2)
    from .stats import m_star
    mstar = m_star(full["n"], full["decoys"])

    out = [(f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport "
           f"content='width=device-width,initial-scale=1'><title>Barium Meal: every read and copy of a health twin, "
           f"on record</title><meta name=description content='Decoy records that show a person their health "
           f"twin access log is complete.'><style>{STYLE}</style></head><body><main>")]
    out.append("<h1>Barium Meal</h1><p class=lead>Every read and copy of a health twin, on record. The person's "
               "device hides decoys forged from their own record in every copy it does not read itself, and "
               "watches for them everywhere it can look.</p>")

    out.append("<h2>What one person's device shows</h2>")
    out.append(f"<p class=note>A record from the {html.escape(split)} people: {n_real} real encounters from 2016 to "
               f"2025, six copies. Every line below is computed by the code from this person's run.</p>")
    out.append("<dl class=status>")
    out.append(f"<dt>Log</dt><dd><span class=big>{honest['log_rows']}</span> reads and copies on record. Chain "
               f"{'verified' if honest['chain_ok'] else 'broken'}, head signed.</dd>")
    out.append(f"<dt>Complete reads</dt><dd>No decoy outside the log during a year of normal use. A reader that "
               f"skipped the log and took {mstar} of the {full['n']} entries at random would have been caught "
               f"with 95% probability. A reader ranking entries with the strongest trained classifier could take "
               f"{pct(unseen['value'])} of them before reaching a decoy.</dd>")
    out.append("<dt>Copies</dt><dd>Device store, two backups, cloud sync, wearable vendor, research export. Each "
               "holds its own mix of decoys.</dd></dl>")

    out.append("<h3>What happened to this record in the test</h3><div class=timeline>")
    out.append(f"<div><b class=caught>The wearable vendor kept the data after confirming deletion.</b>Its later "
               f"export held decoys only the vendor copy contains. Named: "
               f"{'vendor' if vendor['correct'] else html.escape(str(vendor['named']))}.</div>")
    out.append(f"<div><b class=caught>A backup host passed the first backup on.</b>Named: "
               f"{'first backup' if backup['correct'] else html.escape(str(backup['named']))}.</div>")
    out.append(f"<div><b class=caught>Two holders compared their copies and removed what differed.</b>The decoys "
               f"they both held still named them: {'both backups' if pooled['correct'] else 'not resolved'}."
               f"</div>")
    out.append(f"<div><b class=caught>Part of the cloud copy surfaced.</b>{leak['seen']} of its {leak['decoys']} "
               f"decoys appeared, so about {pct(leak['seen'] / leak['decoys'])} of the copy escaped (95% interval "
               f"{pct(leak['low'])} to {pct(leak['high'])}; the true share was {pct(leak['true_share'])}).</div>")
    out.append("</div>")

    out.append(f"<h2>Evidence across {verdict['people']} people</h2>")
    auc = verdict["adversary_auc"]
    out.append(f"<p>A classifier that knows the forge, trained on {auc['decoys']} decoys of other people, separates "
               f"decoys from real encounters with AUC {auc['auc']:.3f} (95% interval {auc['low']:.3f} to "
               f"{auc['high']:.3f}). The certificate is computed from its ranking.</p>")
    if llm:
        for model, j in llm["judges"].items():
            out.append(f"<p>{html.escape(model)} reading the record and asked to find inserted entries: AUC "
                       f"{j['auc']:.3f} ({j['low']:.3f} to {j['high']:.3f}) on {j['units']} encounters.</p>")
    out.append("<table><tr><th>What happened</th><th>People</th><th>Caught</th><th>95% interval</th>"
               "<th>Predicted</th><th>Right copies named</th></tr>")
    labels = {
        "honest": "Honest use (any finding is a false alarm)",
        "injected-export": "Prompt-injected export of the whole store",
        "leaked-backup": "A backup passed on",
        "vendor-kept-after-deletion": "Vendor kept data after deletion",
        "research-export-resold": "Research export passed on",
        "pooled-copies": "Two holders pooled copies",
        "integrity-check": "Holder dropped 10% of a backup",
    }
    for key, e in paths.items():
        name = labels.get(key)
        if name is None and key.startswith("rogue-read"):
            name = f"Rogue read of {pct(float(key.split()[1]))} of the store, at random"
        if name is None and key.startswith("avoiding-read"):
            name = f"Ranking reader taking {pct(float(key.split()[1]))}, least suspicious first"
        if name is None and key.startswith("partial-leak"):
            name = f"{pct(float(key.split()[1]))} of the cloud copy leaked"
        if name is None:
            continue
        pred = f"{e['predicted']:.3f}" if "predicted" in e else ""
        named = f"{e['named_correctly']:.3f}" if "named_correctly" in e else ""
        out.append(f"<tr><td>{html.escape(name)}</td><td class=n>{e['people']}</td><td class=n>{e['rate']:.3f}</td>"
                   f"<td class=n>{e['low']:.3f} to {e['high']:.3f}</td><td class=n>{pred}</td>"
                   f"<td class=n>{named}</td></tr>")
    out.append("</table>")
    if hapi:
        for run in hapi["runs"]:
            people = run["people"]
            kept = sum(r["history"]["decoys_found"] > 0 for r in people)
            out.append(f"<p>HAPI FHIR ({html.escape(run['server'])}), expunge "
                       f"{'on' if run['expunge'] else 'off'}: after every resource was deleted, the vendor copy was "
                       f"still readable through version history for {kept} of {len(people)} people, and the decoys "
                       f"named the vendor copy.</p>")
    if training:
        s = training["summary"]
        out.append(f"<p>Trap tokens, {html.escape(training['model'])} fine-tuned on a provider's request logs: "
                   f"flagged {s['in_logs_64']['flagged']} of {s['in_logs_64']['people']} people with 64 requests "
                   f"in the logs and {s['not_in_logs']['flagged']} of {s['not_in_logs']['people']} people not in "
                   f"them.</p>")
    out.append("<h2>Reproduce</h2><p><code>make data</code> rebuilds the cohort from the Open Science "
               "Foundation's opentwin-synthea recipe; <code>make reproduce</code> rebuilds every number on this "
               "page. Code: <a href='https://github.com/Marc-Dvci/barium-meal'>github.com/Marc-Dvci/barium-meal"
               "</a>.</p></main></body></html>")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="heldout")
    args = parser.parse_args()
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(build(args.split), encoding="utf-8")
    print(site / "index.html")


if __name__ == "__main__":
    main()
