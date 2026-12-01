# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
import secrets
import uuid

from hypothesis import given, settings
from hypothesis import strategies as st

from barium.keys import DeviceKey, combine_shares, split_secret

KEY = DeviceKey.from_seed("tests")
PREFIX = "b98518d5-9fef-c8b5"
SCOPE = "b98518d5-9fef-c8b5-934e-347b581010ce"


def test_prefixed_decoy_ids_verify_and_keep_the_prefix():
    for i in range(200):
        rid = KEY.decoy_id(PREFIX, SCOPE, KEY.prf("n", str(i)))
        assert rid.startswith(PREFIX + "-")
        assert len(rid) == 36
        assert KEY.is_decoy_id(SCOPE, rid)


def test_v4_decoy_ids_are_valid_uuid4_and_verify():
    for i in range(200):
        rid = KEY.decoy_uuid4(SCOPE, KEY.prf("n", str(i)))
        assert uuid.UUID(rid).version == 4
        assert KEY.is_decoy_id(SCOPE, rid)


def test_ordinary_ids_are_not_flagged():
    flagged = sum(KEY.is_decoy_id(SCOPE, str(uuid.uuid4())) for _ in range(5000))
    flagged += sum(KEY.is_decoy_id(SCOPE, PREFIX + "-" + secrets.token_hex(2) + "-" + secrets.token_hex(6))
                   for _ in range(5000))
    assert flagged == 0


def test_another_key_or_scope_does_not_recognise_the_decoys():
    other = DeviceKey.from_seed("someone else")
    ids = [KEY.decoy_id(PREFIX, SCOPE, KEY.prf("n", str(i))) for i in range(100)]
    assert not any(other.is_decoy_id(SCOPE, rid) for rid in ids)
    assert not any(KEY.is_decoy_id("another person", rid) for rid in ids)


def test_trap_tokens_are_stable_per_recipient_and_differ_between_recipients():
    assert KEY.trap_token("provider-a") == KEY.trap_token("provider-a")
    tokens = {KEY.trap_token(f"recipient-{i}") for i in range(200)}
    assert len(tokens) == 200


@settings(max_examples=50, deadline=None)
@given(secret=st.binary(min_size=1, max_size=48), data=st.data())
def test_any_threshold_of_shares_rebuilds_the_secret(secret, data):
    threshold = data.draw(st.integers(min_value=2, max_value=5))
    total = data.draw(st.integers(min_value=threshold, max_value=7))
    shares = split_secret(secret, threshold, total)
    chosen = data.draw(st.permutations(shares))[:threshold]
    assert combine_shares(list(chosen)) == secret


def test_fewer_shares_than_the_threshold_do_not_rebuild_the_secret():
    secret = secrets.token_bytes(32)
    shares = split_secret(secret, 3, 5)
    assert combine_shares(shares[:2]) != secret
