# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path

import numpy as np
import pytest

from barium.channels import step_table
from barium.evidence import ALPHA, EPS, LIFETIME_OUTPUTS, Witness, log_ratios, numbers, threshold
from barium.experiment import average_lines
from barium.fhir import Person, load_person
from barium.keys import DeviceKey
from barium.readings import Precision, readings
from barium.tint import BMI, HEIGHT, LDL, TOTAL, TRIGLYCERIDES, WEIGHT, Tint

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "person.json.gz"
TABLE = Precision.load(ROOT / "data" / "precision.json")
COPIES = ["device", "backup", "app"]


@pytest.fixture(scope="module")
def person():
    return load_person(FIXTURE)


@pytest.fixture(scope="module")
def tint(person):
    return Tint.plan(person, DeviceKey.from_seed("tests"), TABLE)


def lines(person, rows=None):
    return "\n".join(f"{r.when[:10]}: {r.name} {r.quantity['value']} {r.unit}" for r in (rows or readings(person)))


# The tint -----------------------------------------------------------------------------------------------------


def test_restoring_a_copy_returns_every_reading_exactly(person, tint):
    for copy in COPIES:
        back = tint.restore(copy, tint.apply(copy, person))
        assert [r.quantity["value"] for r in readings(back)] == [r.quantity["value"] for r in readings(person)]


def test_a_copy_changes_readings_and_two_copies_differ(person, tint):
    true = [r.value for r in readings(person)]
    a = [r.value for r in readings(tint.apply("backup", person))]
    b = [r.value for r in readings(tint.apply("app", person))]
    assert sum(x != y for x, y in zip(true, a, strict=True)) > 0.3 * len(true)
    assert sum(x != y for x, y in zip(a, b, strict=True)) > 0.3 * len(true)


def test_the_same_copy_gets_the_same_shifts_every_time(person, tint):
    a = [r.value for r in readings(tint.apply("backup", person))]
    b = [r.value for r in readings(tint.apply("backup", person))]
    assert a == b


def test_no_shift_exceeds_the_stated_share_of_the_persons_own_variation(person, tint):
    for copy in COPIES:
        moved = readings(tint.apply(copy, person))
        for r, m in zip(readings(person), moved, strict=True):
            shift = abs(m.value - r.value)
            if r.rid in tint.derived:
                continue
            k = tint.reach(r.code, r.rid)
            sd = math.sqrt(tint.share(r.code) * k * (k + 1) / 3) * tint.step(r.code)
            assert sd <= 0.25 * tint.spread[r.code] + 1e-9
            assert shift <= k * tint.step(r.code) + 1e-9
            assert shift <= 0.10 * abs(r.value) + 1e-9


def test_shifts_are_uniform_over_their_range(person, tint):
    rows = [r for r in readings(person) if tint.reach(r.code, r.rid) >= 3 and tint.share(r.code) == 1.0]
    u = []
    for i in range(60):
        for r in rows:
            k = tint.reach(r.code, r.rid)
            u.append((tint.draw(f"copy-{i}", r.code, r.rid) + k) / (2 * k))
    assert len(u) >= 1000
    assert abs(np.mean(u) - 0.5) < 4 * 0.32 / math.sqrt(len(u))


def test_body_mass_index_stays_consistent_with_weight_and_height(person, tint):
    copy = tint.apply("app", person)
    for unit in copy.units:
        values = {r.code: r.value for r in readings(copy) if r.unit_uid == unit.uid}
        if all(c in values for c in (WEIGHT, HEIGHT, BMI)):
            assert values[BMI] == pytest.approx(values[WEIGHT] / (values[HEIGHT] / 100) ** 2, abs=0.16)


def test_lipids_that_obeyed_friedewald_still_do(person, tint):
    rows = {r.rid: r for r in readings(tint.apply("app", person))}
    ldl = [rid for rid, rule in tint.derived.items() if rule[0] == "ldl"]
    for rid in ldl:
        _, total, tri, hdl = tint.derived[rid]
        left = rows[total].value - rows[hdl].value - rows[tri].value / 5
        assert left == pytest.approx(rows[rid].value, abs=2.2)
    assert all(rows[rid].code == LDL for rid in ldl)
    assert {rows[tint.derived[rid][1]].code for rid in ldl} <= {TOTAL}
    assert {rows[tint.derived[rid][2]].code for rid in ldl} <= {TRIGLYCERIDES}


def test_one_measurement_reported_twice_on_a_day_moves_once(person, tint):
    true = {r.rid: r for r in readings(person)}
    moved = {r.rid: r for r in readings(tint.apply("app", person))}
    for rid, rule in tint.derived.items():
        if rule[0] == "same":
            a = moved[rid].value - true[rid].value
            b = moved[rule[1]].value - true[rule[1]].value
            assert a == pytest.approx(b, abs=tint.ulp(true[rid].code))


def test_survey_scores_and_oxygen_saturation_are_left_alone(person, tint):
    for r in readings(person):
        if r.category == "survey" or r.code in ("2708-6", "59408-5"):
            assert tint.reach(r.code, r.rid) == 0


# The e-value --------------------------------------------------------------------------------------------------


def test_a_verbatim_leak_is_caught_at_the_lifetime_threshold_and_names_its_copy(person, tint):
    witness = Witness(tint, person, COPIES)
    for j, copy in enumerate(COPIES):
        found = witness.of_text(lines(tint.apply(copy, person)))
        assert found.caught(k=LIFETIME_OUTPUTS)
        assert found.named(k=LIFETIME_OUTPUTS) == [copy]
        assert int(np.argmax(found.log_e)) == j


def test_a_fhir_export_is_caught_and_names_its_copy(person, tint):
    witness = Witness(tint, person, COPIES)
    resources = [c for u in tint.apply("backup", person).units for c in u.resources()]
    assert witness.of_resources(resources).named(k=LIFETIME_OUTPUTS) == ["backup"]


def test_true_values_raise_nothing(person, tint):
    witness = Witness(tint, person, COPIES)
    for found in (witness.of_text(lines(person)), witness.of_resources(person.resources())):
        assert not found.caught(k=1)
        assert found.named(k=1) == []


@pytest.mark.parametrize("how", ["true", "rounded", "noisy", "converted", "far"])
def test_the_mean_over_every_shift_the_key_could_have_drawn_is_exactly_one(person, tint, how):
    """Validity by enumeration: the number is fixed, the shift runs over its whole distribution."""
    rng = np.random.default_rng(3)
    rows = [r for r in readings(person) if tint.reach(r.code, r.rid) > 0]
    sparse = [r for r in rows if tint.share(r.code) < 1][:10]
    for r in [*rows[:60], *sparse]:
        k, q, places = tint.reach(r.code, r.rid), tint.share(r.code), TABLE.places(r.code)
        slope = 0.0555 if how == "converted" else 1.0
        value, decimals = {"true": (r.value, places), "rounded": (round(r.value, places - 1), max(0, places - 1)),
                           "noisy": (round(r.value * (1 + 0.01 * rng.normal()), places), places),
                           "converted": (round(r.value * slope, 2), 2), "far": (round(r.value * 1.2, places), places)}[how]
        v = np.array([float(value)])
        ratios = log_ratios(v, np.array([r.value]), np.array([tint.step(r.code)]), np.array([k]), np.array([q]),
                            np.array([slope]), np.zeros(1), step_table(v, np.array([decimals])), np.arange(-k, k + 1)[None, :])
        weights = np.full(2 * k + 1, q / (2 * k + 1))
        weights[k] += 1 - q
        assert np.exp(ratios[:, 0, :]) @ weights == pytest.approx(np.ones(len(EPS)), abs=1e-9)


def test_numbers_are_tied_to_readings_without_looking_at_the_shifts(person):
    """The choice of the reading a number is tied to must not depend on the key, or the mean would not be 1."""
    a = Tint.plan(person, DeviceKey.from_seed("one"), TABLE)
    b = Tint.plan(person, DeviceKey.from_seed("two"), TABLE)
    text = lines(a.apply("app", person))
    assert Witness(a, person, COPIES).of_text(text).used == Witness(b, person, COPIES).of_text(text).used


def test_large_evidence_is_as_rare_as_markov_allows(person):
    tint = Tint.plan(person, DeviceKey.from_seed("markov"), TABLE)
    few = Person(pid=person.pid, patient={}, background=[], units=[], daily=person.daily[:60])
    e = np.exp(Witness(tint, few, [f"key-{i}" for i in range(4000)]).of_text(lines(few)).log_e)
    for bound in (5, 20, 100):
        assert np.mean(e >= bound) <= 1 / bound + 3 * math.sqrt(1 / bound / len(e))


def test_averages_are_scored_with_mean_one_under_the_null(person):
    tint = Tint.plan(person, DeviceKey.from_seed("null-mean"), TABLE)
    steps = [o for o in person.daily if o["code"]["coding"][0]["code"] == "41950-7"][:31]
    few = Person(pid=person.pid, patient={}, background=[], units=[], daily=steps)
    witness = Witness(tint, few, [f"key-{i}" for i in range(1500)])
    group = np.flatnonzero(witness.k > 0)
    value = round(float(witness.x[group].mean()), 1)
    ratio = np.exp(witness._mean_ratio(group, value, 1))
    assert len(group) >= 20
    assert np.all(np.abs(ratio.mean(axis=1) - 1) < 0.25)


def test_the_lifetime_shares_of_the_error_sum_to_one():
    spent = sum(math.exp(-(threshold(k) - math.log(1 / ALPHA))) for k in range(1, 200_000))
    assert spent == pytest.approx(1.0, abs=1e-4)


def test_averages_written_by_a_rogue_reader_are_evidence(person, tint):
    witness = Witness(tint, person, COPIES)
    marked = [r for r in readings(tint.apply("backup", person)) if tint.reach(r.code, r.rid) > 0]
    found = witness.of_text("\n".join(average_lines(marked, TABLE.places)))
    assert found.factors >= 25
    assert found.named(k=LIFETIME_OUTPUTS) == ["backup"]


def test_averages_of_the_true_readings_raise_nothing(person, tint):
    witness = Witness(tint, person, COPIES)
    assert not witness.of_text("\n".join(average_lines(readings(person), TABLE.places))).caught(k=1)


# Reading text -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("date", ["2021-03-04", "04/03/2021", "4 March 2021", "March 4, 2021", "4th of March 2021",
                                  "Mar 4 2021", "04.03.2021"])
def test_a_number_is_tied_to_its_date_in_every_common_form(date):
    import datetime as dt
    items = numbers(f"On {date} the glucose was 97.4 mg/dL.")
    hit = next(n for n in items if n.value == 97.4)
    assert dt.date(2021, 3, 4).toordinal() in hit.days
    assert hit.decimals == 1


def test_a_date_after_the_number_in_the_same_sentence_counts():
    import datetime as dt
    items = numbers("Weight was 83.2 kg on 4 March 2021. Glucose later was 95.")
    assert dt.date(2021, 3, 4).toordinal() in items[0].days


def test_thousands_separators_and_decimal_commas_are_read():
    values = [n.value for n in numbers("2021-03-04: steps 7,432 and weight 83,2 kg")]
    assert values == [7432.0, 83.2]


def test_converted_values_still_count(person, tint):
    witness = Witness(tint, person, COPIES)
    copy = tint.apply("backup", person)
    rows = [r for r in readings(copy) if r.unit == "mg/dL" and tint.reach(r.code, r.rid) > 0]
    assert len(rows) >= 8
    text = "\n".join(f"{r.when[:10]}: {r.name} {r.value * 0.0555:.2f} mmol/L" for r in rows)
    assert int(np.argmax(witness.of_text(text).log_e)) == COPIES.index("backup")


def test_a_step_count_that_looks_like_a_year_is_a_number():
    assert [n.value for n in numbers("2025-07-13: Steps 2045 steps")] == [2045.0]


def test_digits_inside_test_names_and_units_are_not_readings(person, tint):
    witness = Witness(tint, person, COPIES)
    rows = [r for r in readings(person) if r.category == "survey" or "1.73" in r.unit or "10*" in r.unit]
    unmarked = [r for r in rows if tint.reach(r.code, r.rid) == 0]
    assert len(unmarked) > 5
    assert witness.of_text(lines(person, unmarked)).factors == 0


def test_every_marked_reading_of_a_leak_is_used_once(person, tint):
    witness = Witness(tint, person, COPIES)
    copy = [r for r in readings(tint.apply("backup", person))]
    found = witness.of_text(lines(None, copy))
    marked = {witness.by_rid[r.rid] for r in copy if tint.reach(r.code, r.rid) > 0}
    assert len(found.used) == len(set(found.used))
    assert len(set(found.used) ^ marked) <= 0.02 * len(marked)


@pytest.mark.parametrize(("stamp", "minute"), [("2021-03-04T13:00", 780), ("2021-03-04 13:05", 785), ("March 4, 2021 1 pm", 780),
                                               ("4 March 2021, 9:30 am", 570), ("2021-03-04", None)])
def test_the_time_written_with_a_date_is_read(stamp, minute):
    item = next(n for n in numbers(f"{stamp}: heart rate 71.5 bpm") if n.value == 71.5)
    assert item.minute == minute


def test_an_hourly_stream_is_tied_by_its_hours():
    rng = np.random.default_rng(0)
    daily = [{"resourceType": "Observation", "id": f"h-{d}-{h}", "category": [{"coding": [{"code": "activity"}]}],
              "code": {"coding": [{"code": "8867-4"}], "text": "Heart rate"},
              "effectiveDateTime": f"2021-03-{d:02d}T{h:02d}:00:00+00:00",
              "valueQuantity": {"value": round(float(rng.normal(80, 8)), 1), "unit": "/min"}}
             for d in range(1, 11) for h in range(24)]
    someone = Person(pid="p", patient={}, background=[], units=[], daily=daily)
    tint = Tint.plan(someone, DeviceKey.from_seed("hours"), Precision(decimals={"daily|8867-4": 1}, variation={}))
    witness = Witness(tint, someone, COPIES)
    text = "\n".join(f"{r.when[:16]}: {r.name} {r.value} bpm" for r in readings(tint.apply("app", someone)))
    found = witness.of_text(text)
    assert found.named(k=LIFETIME_OUTPUTS) == ["app"]
    assert found.factors >= 0.98 * sum(witness.k > 0)


def test_where_one_unit_is_already_a_lot_a_keyed_share_of_the_readings_moves(person, tint):
    codes = [c for c, q in tint.moved.items() if 0 < q < 1 and tint.width[c] == 1]
    assert codes
    for code in codes:
        rows = [r for r in readings(person) if r.code == code and tint.reach(r.code, r.rid)]
        still = np.mean([tint.draw(f"copy-{i}", code, r.rid) == 0 for i in range(30) for r in rows])
        q = tint.share(code)
        assert still == pytest.approx(1 - q + q / 3, abs=4 * math.sqrt(0.25 / (30 * len(rows))) + 0.01)
        assert math.sqrt(q * 2 / 3) * tint.step(code) <= 0.25 * tint.spread[code] + 1e-6


def test_series_that_are_one_measurement_in_several_forms_move_together(person, tint):
    true = {r.rid: r for r in readings(person)}
    moved = {r.rid: r for r in readings(tint.apply("app", person))}
    linked = [(rid, rule) for rid, rule in tint.derived.items() if rule[0] == "linked"]
    assert len(linked) > 300
    for rid, (_, anchor, _, slope) in linked:
        expected = slope * (moved[anchor].value - true[anchor].value)
        assert moved[rid].value - true[rid].value == pytest.approx(expected, abs=tint.ulp(true[rid].code))
