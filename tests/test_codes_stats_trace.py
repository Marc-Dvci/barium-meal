# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from barium.codes import CopyCode, attribute, design
from barium.fhir import load_person
from barium.forge import Forge
from barium.keys import DeviceKey
from barium.stats import clopper_pearson, detect_uniform, leaked_share, m_star, unseen_share
from barium.trace import Tracer

FIXTURE = Path(__file__).parent / "fixtures" / "person.json.gz"
GAPS = json.loads((Path(__file__).parents[1] / "data" / "type-gaps.json").read_text())
KEY = DeviceKey.from_seed("tests")


@pytest.mark.parametrize("v", [7, 13])
def test_designs_are_symmetric_with_lambda_one(v):
    m = design(v)
    k = int(m[:, 0].sum())
    assert (m.sum(axis=0) == k).all() and (m.sum(axis=1) == k).all()
    gram = m.T @ m
    assert (gram[~np.eye(v, dtype=bool)] == 1).all()


@pytest.mark.parametrize("v", [7, 13])
def test_every_small_coalition_leaves_a_distinct_nonempty_trace(v):
    code = CopyCode(v)
    seen = {}
    for size in range(1, code.max_coalition + 1):
        for coalition in itertools.combinations(range(v), size):
            word = tuple(code.pooled(coalition))
            assert sum(word) > 0
            assert word not in seen
            seen[word] = coalition


@pytest.mark.parametrize("v", [7, 13])
def test_a_full_leak_names_the_exact_coalition(v):
    code = CopyCode(v)
    sizes = np.full(v, 2)
    for size in range(1, code.max_coalition + 1):
        for coalition in list(itertools.combinations(range(v), size))[:20]:
            seen = code.pooled(coalition).astype(int) * 2
            found = attribute(code, v, seen, sizes, base_seen=2, base_size=2)
            assert found.coalition == coalition


def test_nothing_surfaced_names_nobody():
    code = CopyCode(7)
    assert attribute(code, 7, np.zeros(7, int), np.full(7, 2), 0, 2) is None


def test_uniform_detection_matches_the_closed_form():
    # One decoy among 100 units, a reader taking 30: caught with probability 30/100.
    assert detect_uniform(100, 1, 30) == pytest.approx(0.30)
    # Five decoys among 100, a reader taking everything: always caught.
    assert detect_uniform(100, 5, 100) == pytest.approx(1.0)
    assert detect_uniform(100, 0, 100) == 0.0


def test_m_star_is_the_first_size_reaching_the_confidence():
    m = m_star(100, 5)
    assert detect_uniform(100, 5, m) >= 0.95 > detect_uniform(100, 5, m - 1)


def test_a_perfect_ranker_takes_everything_before_the_first_decoy():
    labels = [0, 0, 0, 1, 0, 1]
    scores = [0.1, 0.2, 0.3, 0.9, 0.4, 0.8]
    assert unseen_share(scores, labels) == pytest.approx(4 / 6)
    assert unseen_share([0.5] * 6, labels) == pytest.approx(3 / 6)


def test_clopper_pearson_contains_the_estimate_and_is_exact_at_the_edges():
    lo, hi = clopper_pearson(3, 10)
    assert lo < 0.3 < hi
    assert clopper_pearson(0, 10)[0] == 0.0
    assert clopper_pearson(10, 10)[1] == 1.0
    wide = leaked_share(3, 10, checkpoints=5)
    narrow = leaked_share(3, 10)
    assert wide["low"] < narrow["low"] and wide["high"] > narrow["high"]


@pytest.fixture(scope="module")
def tracer_and_decoys():
    person = load_person(FIXTURE)
    decoys = Forge(person, KEY, GAPS).forge(5)
    return person, Tracer(KEY, person.pid, [d.unit for d in decoys]), decoys


def test_the_tracer_finds_a_decoy_written_as_prose(tracer_and_decoys):
    _, tracer, decoys = tracer_and_decoys
    unit = next(d.unit for d in decoys if any("valueQuantity" in o for o in d.unit.observations()))
    obs = next(o for o in unit.observations() if "valueQuantity" in o)
    day = unit.start.date()
    text = (f"Looking back, on {day.strftime('%B')} {day.day}, {day.year} your "
            f"{obs['code']['text'].lower()} was {obs['valueQuantity']['value']} {obs['valueQuantity']['unit']}.")
    assert {f.uid for f in tracer.check_text(text)} == {unit.uid}


def test_the_tracer_finds_decoy_ids_and_exact_content(tracer_and_decoys):
    _, tracer, decoys = tracer_and_decoys
    found = tracer.check_resources([r for d in decoys for r in d.unit.resources()])
    assert {f.uid for f in found} == {d.unit.uid for d in decoys}


def test_the_tracer_stays_silent_on_the_real_record(tracer_and_decoys):
    person, tracer, _ = tracer_and_decoys
    assert tracer.check_resources(person.resources()) == []
    prose = []
    for u in person.units:
        for o in u.observations():
            if "valueQuantity" in o:
                prose.append(f"On {u.start.date().isoformat()} {o['code']['text']} was "
                             f"{o['valueQuantity']['value']} {o['valueQuantity']['unit']} ({u.type_display}).")
    assert tracer.check_text("\n".join(prose)) == []


def test_the_tracer_stays_silent_on_real_readings_in_every_date_format(tracer_and_decoys):
    person, tracer, _ = tracer_and_decoys
    lines = []
    for u in person.units:
        for o in u.observations():
            if "valueQuantity" in o:
                day = u.start.date()
                q = o["valueQuantity"]
                for form in (day.isoformat(), day.strftime("%d/%m/%Y"), day.strftime("%m/%d/%Y"),
                             day.strftime("%B %d, %Y"), day.strftime("%d %B %Y")):
                    lines.append(f"{form}: {o['code']['text']} {q['value']} {q['unit']} at {u.type_display}")
    assert tracer.check_text("\n".join(lines)) == []
