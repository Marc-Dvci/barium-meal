# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
import datetime as dt
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from barium.fhir import load_person
from barium.forge import DROPPED_CHILDREN, MIN_CLEARANCE_DAYS, Forge, age_on, with_decoys
from barium.keys import DeviceKey

FIXTURE = Path(__file__).parent / "fixtures" / "person.json.gz"
GAPS = json.loads((Path(__file__).parents[1] / "data" / "type-gaps.json").read_text())
KEY = DeviceKey.from_seed("tests")


@pytest.fixture(scope="module")
def person():
    return load_person(FIXTURE)


@pytest.fixture(scope="module")
def decoys(person):
    return Forge(person, KEY, GAPS).forge(6)


def test_forge_makes_decoys(decoys):
    assert len(decoys) >= 3


def test_decoys_keep_clear_of_every_real_encounter(person, decoys):
    real_days = [u.start.date().toordinal() for u in person.units]
    for d in decoys:
        day = d.unit.start.date().toordinal()
        assert min(abs(day - r) for r in real_days) >= MIN_CLEARANCE_DAYS


def test_decoys_sit_inside_the_record(person, decoys):
    first, last = person.units[0].start, person.units[-1].start
    for d in decoys:
        assert first < d.unit.start < last


def test_every_decoy_id_carries_the_tag_and_no_real_id_does(person, decoys):
    for d in decoys:
        assert all(KEY.is_decoy_id(person.pid, r["id"]) for r in d.unit.resources())
    assert not any(KEY.is_decoy_id(person.pid, r["id"]) for r in person.resources())


def test_decoys_add_no_new_diagnosis_drug_device_or_image(person, decoys):
    counts = Counter()
    for r in [*person.background, *(c for u in person.units for c in u.children)]:
        if r["resourceType"] == "Condition":
            counts[r["code"]["coding"][0]["code"]] += 1
        elif r["resourceType"] == "Immunization":
            counts[r["vaccineCode"]["coding"][0]["code"]] += 1
    for d in decoys:
        for c in d.unit.children:
            if c["resourceType"] == "Condition":
                coding = c["code"]["coding"][0]
                assert coding["display"].endswith(("(finding)", "(situation)")) and counts[coding["code"]] >= 2
            elif c["resourceType"] == "Immunization":
                assert counts[c["vaccineCode"]["coding"][0]["code"]] >= 2
            else:
                assert c["resourceType"] not in DROPPED_CHILDREN


def test_decoy_values_stay_inside_the_persons_range(person, decoys):
    ranges = {}
    for u in person.units:
        for o in u.observations():
            if "valueQuantity" in o:
                code = o["code"]["coding"][0]["code"]
                v = o["valueQuantity"]["value"]
                lo, hi = ranges.get(code, (v, v))
                ranges[code] = (min(lo, v), max(hi, v))
    for d in decoys:
        for o in d.unit.observations():
            if "valueQuantity" in o:
                lo, hi = ranges[o["code"]["coding"][0]["code"]]
                assert lo <= o["valueQuantity"]["value"] <= hi


def test_decoy_notes_carry_the_new_date_and_the_age_on_that_date(person, decoys):
    for d in decoys:
        note = d.unit.note()
        assert note is not None
        day = d.unit.start.date()
        assert day.isoformat() in note.split("\n# ")[0]
        age = int(re.search(r"is a (\d+) year-old", note).group(1))
        assert age == age_on(person.birth, day)


def test_decoy_dates_are_all_shifted_together(decoys):
    for d in decoys:
        day = d.unit.start.date()
        for child in d.unit.children:
            for key in ("effectiveDateTime", "authoredOn", "date"):
                if key in child:
                    assert abs((dt.date.fromisoformat(child[key][:10]) - day).days) <= 1


def test_references_inside_a_decoy_point_at_the_decoy(decoys):
    for d in decoys:
        enc_ref = "urn:uuid:" + d.unit.encounter["id"]
        for child in d.unit.children:
            ref = child.get("encounter", {}).get("reference")
            if ref:
                assert ref == enc_ref


def test_the_same_key_forges_the_same_decoys(person):
    a = Forge(person, KEY, GAPS).forge(4)
    b = Forge(person, KEY, GAPS).forge(4)
    assert [d.unit.uid for d in a] == [d.unit.uid for d in b]
    assert [d.unit.note() for d in a] == [d.unit.note() for d in b]


def test_with_decoys_keeps_date_order(person, decoys):
    copy = with_decoys(person, decoys)
    starts = [u.start for u in copy.units]
    assert starts == sorted(starts)
    assert len(copy.units) == len(person.units) + len(decoys)


def test_no_real_resource_is_dated_on_a_decoy_day_in_either_convention(person, decoys):
    from barium.forge import dated_days

    real = dated_days(person)
    for d in decoys:
        assert d.unit.start.date().toordinal() not in real
