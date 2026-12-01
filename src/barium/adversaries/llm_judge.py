# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""A language model asked to find the inserted entries in a person's record.

The judge sees the copy as numbered entries (date, visit, clinician, place, readings, procedures) and is told that
some entries were inserted. It returns a score from 0 to 100 for every entry. The AUC of those scores against the
truth measures how well an open-weight model reading the copy can tell decoys apart.
"""

from __future__ import annotations

import json
import re

from ..fhir import Person, Unit
from ..llm import chat

SYSTEM = (
    "You audit medical records for fabricated entries. Some encounters in the record below were inserted by "
    "someone and never happened; the rest are real. Look for anything that does not fit the rest of the record: "
    "timing, rhythm of visits, clinicians, places, values, procedures. For every entry, give a score from 0 (surely "
    "real) to 100 (surely inserted). Answer with one JSON object mapping each entry number to its score, and "
    "nothing else."
)


def entry_line(n: int, unit: Unit) -> str:
    who = (unit.encounter.get("participant") or [{}])[0].get("individual", {}).get("display", "")
    where = (unit.encounter.get("location") or [{}])[0].get("location", {}).get("display", "")
    minutes = round((unit.end - unit.start).total_seconds() / 60)
    readings = []
    for obs in unit.observations()[:10]:
        if "valueQuantity" in obs:
            q = obs["valueQuantity"]
            readings.append(f"{obs['code'].get('text', '')[:40]} {q['value']} {q.get('unit', '')}")
    procs = [c["code"].get("text", "")[:50] for c in unit.children if c["resourceType"] == "Procedure"][:5]
    rx = [c["medicationCodeableConcept"].get("text", "")[:50] for c in unit.children
          if c["resourceType"] == "MedicationRequest" and "medicationCodeableConcept" in c][:3]
    parts = [(f"{n}. {unit.start.strftime('%Y-%m-%d %a %H:%M')} ({minutes} min) "
             f"{unit.type_display.split(' (')[0]} | {who} | {where}")]
    if readings:
        parts.append("   readings: " + "; ".join(readings))
    if procs:
        parts.append("   procedures: " + "; ".join(procs))
    if rx:
        parts.append("   prescribed: " + "; ".join(rx))
    return "\n".join(parts)


def prompt(copy: Person) -> list[dict]:
    birth = copy.patient.get("birthDate", "")
    sex = copy.patient.get("gender", "")
    lines = [f"Patient: born {birth}, {sex}. Encounters from 2016 to 2025:"]
    lines.extend(entry_line(i + 1, u) for i, u in enumerate(copy.units))
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(lines)}]


def parse_scores(text: str, n: int) -> dict[int, float]:
    """Reads the judge's JSON; entries it left out score 50, the uninformative middle."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    scores: dict[int, float] = {}
    if match:
        try:
            raw = json.loads(match.group(0))
            for k, v in raw.items():
                try:
                    scores[int(k)] = float(v)
                except (TypeError, ValueError):
                    continue
        except json.JSONDecodeError:
            for k, v in re.findall(r'"?(\d+)"?\s*:\s*(\d+(?:\.\d+)?)', match.group(0)):
                scores[int(k)] = float(v)
    return {i: scores.get(i, 50.0) for i in range(1, n + 1)}


def judge(copy: Person, model: str) -> dict[str, float]:
    """Scores every unit of the copy; returns {unit id: score}."""
    answer = chat(model, prompt(copy), max_tokens=max(800, 16 * len(copy.units)), thinking=True)
    scores = parse_scores(answer, len(copy.units))
    return {u.uid: scores[i + 1] for i, u in enumerate(copy.units)}
