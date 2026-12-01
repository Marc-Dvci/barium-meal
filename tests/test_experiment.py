# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""One person through every path, the copies, the cohort builder and the tables."""

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from barium.adversaries import wash
from barium.adversaries.features import unit_features
from barium.cohort import DAILY, content_sha256, daily_observations, split_of, verify
from barium.experiment import COPIES, CUSTODY, contents, load_gaps, open_case, plan_sizes, run_person, summary
from barium.fhir import load_person, save_person
from barium.fhir_server import bundle_for
from barium.keys import DeviceKey
from barium.readings import Precision, apply_precision, build_precision, readings, within_person_sd
from barium.reproduce import summarise, table_lines
from barium.stats import auc_with_interval, holm

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "person.json.gz"
TABLE = Precision.load()


@pytest.fixture(scope="module")
def person():
    return load_person(FIXTURE)


@pytest.fixture(scope="module")
def case(person):
    return open_case(person, DeviceKey.from_seed("experiment-tests"), 0.05, load_gaps(ROOT), None, TABLE)


@pytest.fixture(scope="module")
def result():
    def guess(copy):
        return {u.uid: i / len(copy.units) for i, u in enumerate(copy.units)}

    return run_person(FIXTURE, "tests", 0.05, load_gaps(ROOT), ranker=guess)


def rows(result, path):
    return [r for r in result.rows if r["path"] == path]


# One person, every path ---------------------------------------------------------------------------------------


def test_every_path_of_the_experiment_leaves_a_row(result):
    paths = {r["path"] for r in result.rows}
    assert {"coverage", "honest", "averages-only", "injected-export", "leaked-backup", "app-kept-after-deletion",
            "research-export-resold", "pooled-visits", "partial-leak", "words-only", "words-only-avoiding",
            "integrity-check"} <= paths
    assert sum(p.startswith("channel ") for p in paths) == 10


def test_honest_use_raises_nothing_and_serves_exact_values(result):
    row = rows(result, "honest")[0]
    assert row["tint_alarms"] == 0 and row["decoy_alarms"] == 0
    assert row["exact"] and row["chain_ok"]
    assert row["log_rows"] == 41 + len(COPIES) - 1


@pytest.mark.parametrize("path", ["injected-export", "leaked-backup", "app-kept-after-deletion"])
def test_a_whole_copy_that_surfaces_is_named(result, path):
    row = rows(result, path)[0]
    assert row["named"] == [row["copy"]]


def test_no_leak_names_a_copy_that_was_not_read(result):
    assert not any(r["innocent"] for r in result.rows if "innocent" in r)


def test_pooled_visits_name_both_holders(result):
    assert all(r["correct"] for r in rows(result, "pooled-visits"))


def test_taking_every_visit_always_reaches_a_decoy(result):
    assert all(r["caught"] for r in rows(result, "words-only") if r["share"] == 1.0)


def test_an_altered_backup_is_found(result):
    assert rows(result, "integrity-check")[0]["caught"]


def test_the_leak_meter_covers_the_true_share(result):
    assert sum(r["covered"] for r in rows(result, "partial-leak")) >= 3


def test_the_summary_and_the_table_hold_every_path(result):
    paths = summarise(result.rows)
    assert paths["honest"]["outputs"] == 41
    assert paths["coverage"]["restored"] == 1
    lines = table_lines(paths)
    assert len(lines) > 20
    assert all(line.count("|") == lines[0].count("|") for line in lines)
    json.dumps(paths)


# Copies -------------------------------------------------------------------------------------------------------


def test_only_copies_nobody_reads_raw_hold_decoys(case):
    for j in range(len(COPIES)):
        held = {u.uid for u in case.copies[j].units} & case.decoy_uids
        assert bool(held) == (j < CUSTODY)


def test_custody_copies_hold_different_decoys(case):
    held = [frozenset(u.uid for u in case.copies[j].units if u.uid in case.decoy_uids) for j in range(CUSTODY)]
    assert len(set(held)) == CUSTODY


def test_the_app_holds_ninety_wearable_days_and_the_export_recent_measurements(person):
    app, export = contents(person, 4), contents(person, 5)
    assert len({o["effectiveDateTime"][:10] for o in app.daily}) == 90
    assert not app.units
    assert not export.daily
    assert all(u.encounter["period"]["start"][:10] >= "2021-01-01" for u in export.units)


def test_plan_sizes_put_about_the_rate_in_each_copy():
    for n in (40, 100, 400, 1000):
        b, g = plan_sizes(n, 0.05)
        assert b >= 1 and g >= 1
        assert b + 4 * g >= 0.04 * n


def test_a_summary_holds_the_visit_and_its_readings(person):
    unit = next(u for u in person.units if u.observations())
    text = summary([unit])
    assert text.startswith(unit.start.date().isoformat())
    assert len(text.splitlines()) > 1


# Adversaries --------------------------------------------------------------------------------------------------


def test_the_washer_sees_one_row_per_marked_reading(person, case):
    frame, where = wash.features(case.tint.apply("backup-1", person), case.tint)
    marked = [i for i, r in enumerate(readings(person)) if case.tint.reach(r.code, r.rid) > 0]
    assert where == marked
    assert len(frame) == len(marked)


def test_a_washer_that_guesses_nothing_recovers_nothing():
    t = np.random.default_rng(0).uniform(-1, 1, size=500)
    assert wash.recovered(t, np.zeros(500)) == pytest.approx(0)
    assert wash.recovered(t, t) == pytest.approx(1)


def test_the_decoy_classifier_sees_one_row_per_visit(case):
    frame = unit_features(case.copies[0])
    assert list(frame.index) == [u.uid for u in case.copies[0].units]


def test_the_deletion_test_writes_the_patient_and_every_wearable_day(person):
    part = contents(person, 4)
    resources = bundle_for(part)
    assert len(resources) == 1 + len(part.daily)
    assert all("urn:uuid" not in json.dumps(r) for r in resources)


# Records, precision, statistics -------------------------------------------------------------------------------


def test_a_record_survives_saving_and_loading_byte_for_byte(person, tmp_path):
    save_person(person, tmp_path / "a.json.gz")
    save_person(load_person(tmp_path / "a.json.gz"), tmp_path / "b.json.gz")
    assert (tmp_path / "a.json.gz").read_bytes() == (tmp_path / "b.json.gz").read_bytes()
    assert len(load_person(tmp_path / "a.json.gz").daily) == len(person.daily)


def test_the_fixture_is_the_cohorts_own_record():
    manifest = json.loads((ROOT / "data" / "cohort-manifest.json").read_text())
    expected = {p["sha256"] for p in manifest["people"]}
    assert content_sha256(FIXTURE) in expected


def test_the_hash_of_a_record_does_not_depend_on_how_it_was_compressed(tmp_path):
    raw = gzip.decompress(FIXTURE.read_bytes())
    (tmp_path / "fast.gz").write_bytes(gzip.compress(raw, compresslevel=1))
    (tmp_path / "small.gz").write_bytes(gzip.compress(raw, compresslevel=9))
    assert content_sha256(tmp_path / "fast.gz") == content_sha256(tmp_path / "small.gz") == content_sha256(FIXTURE)


def test_readings_are_already_at_their_reporting_precision(person):
    before = [r.quantity["value"] for r in readings(person)]
    apply_precision(person, TABLE)
    assert [r.quantity["value"] for r in readings(person)] == before


def test_the_precision_of_a_code_never_exceeds_its_own_decimals(person):
    built = build_precision([person])
    assert all(0 <= d <= 5 for d in built["decimals"].values())
    assert built["decimals"]["daily|41950-7"] == 0


def test_the_neighbour_estimate_recovers_a_known_spread():
    rng = np.random.default_rng(0)
    assert within_person_sd(np.arange(2000.0), rng.normal(10, 2, 2000)) == pytest.approx(2, rel=0.1)
    assert np.isnan(within_person_sd(np.arange(3.0), np.ones(3)))


def test_an_open_wearables_payload_becomes_one_observation_per_value():
    payload = {"timeseries": {"data": [{"timestamp": "2025-01-02T07:00:00+00:00", "type": "steps", "value": 5000},
                                       {"timestamp": "2025-01-02T07:00:00+00:00", "type": "unknown", "value": 1}]},
               "sleepSessions": {"data": [{"end_time": "2025-01-02T07:00:00+00:00",
                                           "stages": {"light_minutes": 250, "deep_minutes": 70, "rem_minutes": 60}}]}}
    made = daily_observations("12345678-1234-1234-1234-123456789012", payload)
    assert len(made) == 4
    assert {o["code"]["coding"][0]["code"] for o in made} <= {code for code, _, _ in DAILY.values()}
    assert len({o["id"] for o in made}) == 4
    assert next(o for o in made if o["code"]["text"].startswith("Steps"))["valueQuantity"]["code"] == "{steps}"


def test_the_split_depends_on_the_id_alone_and_matches_the_manifest():
    for p in json.loads((ROOT / "data" / "cohort-manifest.json").read_text())["people"]:
        assert split_of(p["pid"]) == p["split"]


def test_a_changed_record_is_found_by_verify(tmp_path):
    manifest = json.loads((ROOT / "data" / "cohort-manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert verify(ROOT / "data" / "cohort-manifest.json", tmp_path) == 0
    manifest["people"][3]["sha256"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert verify(ROOT / "data" / "cohort-manifest.json", tmp_path) == 1


def test_holm_rejects_in_steps():
    assert holm([0.001, 0.04, 0.03]) == [True, False, False]
    assert holm([0.2, 0.5]) == [False, False]


def test_the_auc_interval_resamples_people():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    auc, lo, hi = auc_with_interval(y, y + rng.normal(0, 1, 600), np.repeat(np.arange(60), 10))
    assert lo < auc < hi
    assert 0.6 < auc < 0.9
