# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
import datetime as dt

import numpy as np
import pytest

from barium.readings import Reading, within_person_sd
from barium.twin import linked, unpredictable


def series(code: str, values, step_hours: int = 24) -> list[Reading]:
    start = dt.datetime(2025, 1, 1, 7, tzinfo=dt.UTC)
    return [Reading(rid=f"{code}-{i}", code=code, name=code, unit="", when=(start + dt.timedelta(hours=step_hours * i)).isoformat(),
                    category="activity", quantity={"value": float(v)}, unit_uid=None) for i, v in enumerate(values)]


def test_a_series_of_independent_readings_keeps_its_whole_variation():
    v = np.random.default_rng(0).normal(100, 5, size=400)
    assert unpredictable(series("a", v))["a"] == pytest.approx(5, rel=0.15)


def test_a_series_fixed_by_another_has_almost_none():
    rng = np.random.default_rng(1)
    a = rng.normal(100, 5, size=400)
    b = 2 * a + rng.normal(0, 0.1, size=400)
    found = unpredictable(series("a", a) + series("b", b))
    assert found["b"] < 0.5
    assert found["a"] < 0.5


def test_a_slow_trend_does_not_count_as_variation():
    rng = np.random.default_rng(2)
    v = 80 + 10 * np.sin(np.arange(400) / 60) + rng.normal(0, 1, size=400)
    assert unpredictable(series("a", v))["a"] < 1.4


def test_the_hour_of_the_day_is_predictable_in_an_hourly_stream():
    rng = np.random.default_rng(3)
    v = 70 + 20 * np.sin(2 * np.pi * np.arange(24 * 30) / 24) + rng.normal(0, 2, size=24 * 30)
    assert unpredictable(series("a", v, step_hours=1))["a"] < 3.0


def test_a_short_series_falls_back_on_its_neighbours():
    v = np.random.default_rng(4).normal(100, 5, size=20)
    expected = within_person_sd(np.arange(20.0), v)
    assert unpredictable(series("a", v))["a"] == pytest.approx(expected)


def test_a_constant_series_has_no_variation():
    assert unpredictable(series("a", [5.0] * 100))["a"] == pytest.approx(0.0, abs=1e-9)


def test_one_measurement_in_several_forms_is_linked_to_the_form_with_the_most_room():
    rng = np.random.default_rng(5)
    night = rng.normal(400, 40, size=200)
    rows = series("light", np.round(0.6 * night)) + series("rem", np.round(0.2 * night)) + series("pulse", rng.normal(60, 3, 200))
    found = linked(rows, {"light": 1.0, "rem": 1.0, "pulse": 1.0})
    assert set(found) == {"rem"}
    assert found["rem"][0] == "light"
    assert found["rem"][1] == pytest.approx(1 / 3, rel=0.05)


def test_a_linked_series_does_not_make_its_anchor_predictable():
    rng = np.random.default_rng(6)
    night = rng.normal(400, 40, size=200)
    rows = series("light", 0.6 * night) + series("rem", 0.2 * night)
    group = linked(rows, {"light": 1.0, "rem": 1.0})
    assert unpredictable(rows, skip=group)["light"] == pytest.approx(24, rel=0.2)
    assert unpredictable(rows)["light"] < 1
