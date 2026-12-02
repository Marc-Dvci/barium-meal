# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The certificate with a guarantee, and readers at the edge of the threat model."""

from pathlib import Path

import numpy as np
import pytest

from barium.channels import (
    CHANNELS,
    TARGET,
    Certificate,
    Source,
    _plain,
    known_values,
    pool_average,
    pool_midrange,
)
from barium.evidence import LIFETIME_OUTPUTS, Witness, _logmeanexp, threshold
from barium.fhir import load_person
from barium.keys import DeviceKey
from barium.readings import Precision
from barium.stats import lower_bound, upper_bound
from barium.tint import Tint

COPIES = 6


@pytest.fixture(scope="module")
def source():
    person = load_person(Path(__file__).parent / "fixtures" / "person.json.gz")
    tint = Tint.plan(person, DeviceKey.from_seed("boundaries"), Precision.load())
    return Source.of(Witness(tint, person, ["a", "b"]))


def exact(seen, src, pick, rng):
    return _plain(src.x[pick].copy(), src.places[pick])


# The certificate ----------------------------------------------------------------------------------------------


def test_97_of_100_replays_do_not_bound_the_catch_probability_at_95_percent():
    assert lower_bound(97, 100) < 0.93
    assert lower_bound(100, 100) == pytest.approx(0.05 ** (1 / 100))
    assert lower_bound(399, 400) > TARGET
    assert upper_bound(0, 4208) == pytest.approx(1 - 0.05 ** (1 / 4208))


def test_a_certified_size_is_confirmed_by_replays_that_did_not_choose_it(source):
    cert = Certificate(source, COPIES)
    registered = cert.predict("verbatim", CHANNELS["verbatim"], np.random.default_rng(0))
    m = cert.certify("verbatim", CHANNELS["verbatim"], np.random.default_rng(1), start=registered)
    assert m is not None and m >= registered
    caught, trials, low = cert.bounds["verbatim"][m]
    step = 1 + cert.sizes.index(m) - cert.sizes.index(registered)
    assert low >= TARGET
    assert low == pytest.approx(lower_bound(caught, trials, 0.05 / 2**step))


def test_a_reader_that_picks_the_least_marked_readings_needs_a_larger_certificate(source):
    cert = Certificate(source, COPIES)
    order = cert.least_marked()
    info = source.share[order] * np.log(2 * source.k[order] + 1)
    assert np.all(np.diff(info) >= 0)
    at_random = cert.predict("verbatim", CHANNELS["verbatim"], np.random.default_rng(2))
    least = cert.predict("verbatim least-marked", CHANNELS["verbatim"], np.random.default_rng(2), pick="least-marked")
    assert least is not None and least > at_random


def test_a_replay_measures_the_change_as_the_written_values_do(source):
    cert = Certificate(source, COPIES)
    rng = np.random.default_rng(3)
    _, change = cert.replay(CHANNELS["noise-2"], 300, rng, trials=1)
    rng = np.random.default_rng(3)
    pick = rng.choice(len(source), size=300, replace=False)
    span = source.k[pick][:, None]
    t = rng.integers(0, 2 * span + 1, size=(300, 1)) - span
    t = t * (rng.random(t.shape) < source.share[pick][:, None])
    w = CHANNELS["noise-2"](source.x[pick] + t[:, 0] * source.ulp[pick], source, pick, rng)
    assert change[0] == pytest.approx(w.distortion(source, pick))


# Readers at the edge ------------------------------------------------------------------------------------------


def test_exact_values_from_a_logged_read_name_no_copy(source):
    """A read with a row returns exact values. Passing them on later is not a read off the log, and the device says so."""
    cert = Certificate(source, COPIES)
    e, change = cert.replay(exact, len(source), np.random.default_rng(4), holders=COPIES, trials=40)
    assert np.all(change == 0)
    assert not np.any(e >= threshold(LIFETIME_OUTPUTS) + np.log(COPIES))
    assert not np.any(_logmeanexp(e, axis=1) >= threshold(1))


def test_known_values_mixed_into_a_leak_keep_every_innocent_copy_clear(source):
    """Values known from elsewhere carry no information about any copy's moves, so the e-value of a copy that was not
    read keeps its mean of 1 and no innocent copy is named."""
    cert = Certificate(source, COPIES)
    mixed = known_values(0.5, CHANNELS["verbatim"])

    def read_the_first_copy(seen, src, pick, rng):
        return mixed(seen[:, 0], src, pick, rng)

    e, _ = cert.replay(read_the_first_copy, 400, np.random.default_rng(5), holders=COPIES, trials=40)
    bar = threshold(LIFETIME_OUTPUTS) + np.log(COPIES)
    assert np.all(e[:, 0] >= bar)
    assert not np.any(e[:, 1:] >= bar)


def test_known_values_written_as_they_are_and_the_rest_through_the_disguise(source):
    rng = np.random.default_rng(6)
    pick = rng.choice(len(source), size=400, replace=False)
    seen = source.x[pick] + source.k[pick] * source.ulp[pick]
    w = known_values(0.5, CHANNELS["verbatim"])(seen, source, pick, rng)
    truth = np.isclose(w.v, source.x[pick])
    moved = source.k[pick] > 0
    assert 0.35 < truth[moved].mean() < 0.65


def test_pooling_by_midrange_writes_the_middle_of_the_copies(source):
    pick = np.arange(30)
    seen = np.column_stack([source.x[pick] + d * source.ulp[pick] for d in (-2, 1, 0, 2)])
    assert np.allclose(pool_midrange(seen, source, pick, np.random.default_rng(0)).v, source.x[pick], atol=1e-6)
    assert np.allclose(pool_average(seen, source, pick, np.random.default_rng(0)).v,
                       _plain(source.x[pick] + 0.25 * source.ulp[pick], source.places[pick]).v, atol=1e-6)
