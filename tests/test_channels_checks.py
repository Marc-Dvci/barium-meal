# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

import numpy as np
import pytest

from barium.channels import CHANNELS, Certificate, Source, pool_average, step_table
from barium.checks import CHANNEL_NAMES, evaluate
from barium.evidence import Witness
from barium.fhir import load_person
from barium.keys import DeviceKey
from barium.readings import Precision
from barium.tint import Tint

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def source():
    person = load_person(Path(__file__).parent / "fixtures" / "person.json.gz")
    tint = Tint.plan(person, DeviceKey.from_seed("tests"), Precision.load())
    return Source.of(Witness(tint, person, ["a", "b"]))


# Disguises ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(CHANNELS))
def test_a_disguise_prints_values_at_the_decimals_it_states(source, name):
    rng = np.random.default_rng(0)
    pick = rng.choice(len(source), size=200, replace=False)
    w = CHANNELS[name](source.x[pick], source, pick, rng)
    assert np.allclose(w.v, [round(float(v), int(d)) for v, d in zip(w.v, w.decimals, strict=True)])
    assert (w.decimals >= 0).all()


def test_more_noise_is_more_distortion(source):
    rng = np.random.default_rng(1)
    pick = rng.choice(len(source), size=800, replace=False)
    d = [CHANNELS[f"noise-{k}"](source.x[pick], source, pick, rng).distortion(source, pick) for k in (1, 2, 3, 4)]
    assert d == sorted(d)
    assert CHANNELS["verbatim"](source.x[pick], source, pick, rng).distortion(source, pick) == pytest.approx(0)


def test_converted_values_convert_back(source):
    rng = np.random.default_rng(2)
    pick = rng.choice(len(source), size=800, replace=False)
    w = CHANNELS["converted"](source.x[pick], source, pick, rng)
    moved = np.abs((w.v - w.offset) / w.slope - source.x[pick])
    assert (moved <= 0.51 * 10.0 ** -w.decimals / w.slope + 1e-9).all()


def test_averaging_two_copies_gives_their_mean(source):
    pick = np.arange(50)
    seen = np.column_stack([source.x[pick] + source.ulp[pick], source.x[pick] - source.ulp[pick]])
    w = pool_average(seen, source, pick, np.random.default_rng(0))
    assert np.allclose(w.v, source.x[pick], atol=1e-6)


def test_the_steps_of_a_printed_number_are_those_that_divide_it():
    steps = step_table(np.array([120.0, 125.0, 123.0, 1.5]), np.array([0, 0, 0, 1]))
    assert np.array_equal(steps, np.array([[1, 5, 10], [1, 5, np.nan], [1, np.nan, np.nan], [0.1, 0.5, np.nan]]), equal_nan=True)


# The certificate ----------------------------------------------------------------------------------------------


def test_noisier_readers_are_certified_for_more_readings(source):
    cert = Certificate(source, copies=6, trials=60)
    m = [cert.predict(n, CHANNELS[n], np.random.default_rng(0)) for n in ("verbatim", "noise-1", "noise-2")]
    assert m[0] < m[1] < m[2]
    assert m[0] <= 40


def test_a_stated_size_reaches_the_confidence_and_the_size_below_does_not(source):
    cert = Certificate(source, copies=6, trials=100)
    m = cert.predict("verbatim", CHANNELS["verbatim"], np.random.default_rng(0))
    assert cert.power["verbatim"][m] >= cert.confidence
    below = [s for s in cert.sizes if s < m]
    assert not below or cert.power["verbatim"].get(below[-1], 0.0) < cert.confidence


def test_the_same_seed_states_the_same_number(source):
    a = Certificate(source, 6, trials=60).predict("coarser", CHANNELS["coarser"], np.random.default_rng(5))
    b = Certificate(source, 6, trials=60).predict("coarser", CHANNELS["coarser"], np.random.default_rng(5))
    assert a == b


def test_a_reader_that_drowns_the_marks_gets_no_certificate(source):
    from barium.channels import noisy

    small = source.part(list(range(60)))
    assert Certificate(small, 6, trials=40).predict("noise-30", noisy(30.0), np.random.default_rng(0)) is None


# The checks ---------------------------------------------------------------------------------------------------


def rows_that_hold(n: int = 100) -> list[dict]:
    leak = {"caught": True, "innocent": False, "correct": True, "factors": 100}
    rows = []
    for name in CHANNEL_NAMES:
        base = {"path": f"channel {name}", "attacked": True, "m": 50, "distortion": 0.3, "held": 2500, "one_named": True}
        rows += [{**base, **leak} for _ in range(n)]
    rows += [{"path": "washed certified", **leak} for _ in range(n)]
    rows += [{"path": p, **leak} for p in ("injected-export", "leaked-backup", "app-kept-after-deletion",
                                           "research-export-resold") for _ in range(n)]
    rows += [{"path": "honest", "outputs": 41, "tint_alarms": 0, "decoy_alarms": 0, "exact": True} for _ in range(n)]
    rows += [{"path": "coverage", "restored": True, "most_shift": 0.2} for _ in range(n)]
    rows += [{"path": "partial-leak", "covered": True, **leak} for _ in range(n)]
    rows += [{"path": "words-only", "share": 0.5, "caught": True, "predicted": 0.9} for _ in range(n)]
    rows += [{"path": "pooled-visits", "correct": True} for _ in range(n)]
    rows += [{"path": "integrity-check", "caught": True} for _ in range(n)]
    return rows


def verdict(rows, recovered=0.03):
    return {c["id"]: c["holds"] for c in evaluate(rows, recovered)}


def test_every_check_holds_when_every_row_does():
    assert all(verdict(rows_that_hold()).values())


@pytest.mark.parametrize(("check", "path", "change"), [
    ("P1", "channel noise-2", {"caught": False, "one_named": False}),
    ("P2", "channel noise-1", {"m": 2400}),
    ("P3", "washed certified", {"caught": False}),
    ("P4", "honest", {"tint_alarms": 5}),
    ("P4", "honest", {"decoy_alarms": 1}),
    ("P5", "leaked-backup", {"correct": False}),
    ("P5", "partial-leak", {"innocent": True}),
    ("P6", "coverage", {"restored": False}),
    ("P6", "coverage", {"most_shift": 0.26}),
    ("P7", "partial-leak", {"covered": False}),
    ("P8", "words-only", {"caught": False}),
    ("P8", "pooled-visits", {"correct": False}),
    ("P9", "integrity-check", {"caught": False}),
])
def test_each_check_fails_when_the_thing_it_guards_breaks(check, path, change):
    rows = rows_that_hold()
    for r in rows:
        if r["path"] == path:
            r.update(change)
    held = verdict(rows)
    assert not held[check]


def test_a_washer_that_recovers_too_much_fails_p3():
    assert not verdict(rows_that_hold(), recovered=0.11)["P3"]


def test_a_catch_rate_a_little_under_the_stated_one_is_within_chance():
    rows = rows_that_hold()
    for r in [r for r in rows if r["path"] == "channel verbatim"][:7]:
        r.update(caught=False, one_named=False)
    assert verdict(rows)["P1"]
