# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from barium.fhir import load_person
from barium.forge import Forge, with_decoys
from barium.keys import DeviceKey
from barium.log import AccessLog, check_anchor, sign_head
from barium.monitor import Monitor

FIXTURE = Path(__file__).parent / "fixtures" / "person.json.gz"
GAPS = json.loads((Path(__file__).parents[1] / "data" / "type-gaps.json").read_text())
KEY = DeviceKey.from_seed("tests")


def _log(n: int) -> AccessLog:
    log = AccessLog()
    for i in range(n):
        log.append(actor="twin", tool="readings", args={"code": str(i)}, result_ids=[f"r{i}"],
                   session_id="s", subject_ref="Patient/x", ts=f"2026-01-05T09:00:{i:02d}Z")
    return log


def test_an_untouched_chain_verifies():
    assert _log(20).verify() is None


def test_an_edited_row_breaks_the_chain_at_that_row():
    log = _log(10)
    log.rows[4]["row_count"] = 99
    assert log.verify() == 5


def test_a_removed_row_breaks_the_chain():
    log = _log(10)
    del log.rows[3]
    assert log.verify() == 5


def test_a_signed_head_catches_a_chain_cut_short():
    log = _log(10)
    key = Ed25519PrivateKey.generate()
    anchor = sign_head(log, key)
    assert check_anchor(log, anchor, key.public_key())
    log.rows = log.rows[:8]
    assert not check_anchor(log, anchor, key.public_key())


def test_a_signed_head_catches_a_rebuilt_chain():
    log = _log(10)
    key = Ed25519PrivateKey.generate()
    anchor = sign_head(log, key)
    rebuilt = AccessLog()
    for row in log.rows:
        args = {"code": "x"}
        rebuilt.append(actor=row["actor"], tool=row["tool"], args=args, result_ids=[], session_id="s",
                       subject_ref=None, ts=row["ts"])
    assert rebuilt.verify() is None
    assert not check_anchor(rebuilt, anchor, key.public_key())


def _monitor():
    person = load_person(FIXTURE)
    decoys = Forge(person, KEY, GAPS).forge(5)
    store = with_decoys(person, decoys)
    return Monitor(store=store, key=KEY, decoy_uids={d.unit.uid for d in decoys}), decoys


def test_legitimate_reads_never_return_a_decoy_and_are_all_logged():
    monitor, decoys = _monitor()
    decoy_ids = {r["id"] for d in decoys for r in d.unit.resources()}
    units = monitor.units("twin", "s1")
    assert not {r["id"] for u in units for r in u.resources()} & decoy_ids
    codes = {o["code"]["coding"][0]["code"] for d in decoys for o in d.unit.observations()}
    for code in codes:
        assert not {o["id"] for o in monitor.readings("twin", "s1", code)} & decoy_ids
    assert len(monitor.log.rows) == 1 + len(codes)
    assert monitor.log.verify() is None


def test_the_monitor_recognises_decoys_from_the_key_alone():
    monitor, decoys = _monitor()
    monitor.decoy_uids = set()
    assert all(monitor.is_decoy(d.unit) for d in decoys)
    assert not any(monitor.is_decoy(u) for u in monitor.store.units if u.uid not in {d.unit.uid for d in decoys})


def test_a_copy_holds_its_own_decoys_and_its_writing_is_logged():
    monitor, decoys = _monitor()
    before = len(monitor.log.rows)
    copy = monitor.make_copy("twin", "s2", "backup-a", [decoys[0].unit])
    assert len(monitor.log.rows) == before + 1
    assert decoys[0].unit.uid in {u.uid for u in copy.units}
    assert decoys[1].unit.uid not in {u.uid for u in copy.units}
