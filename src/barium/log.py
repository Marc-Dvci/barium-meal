# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The access log: a hash chain in the same canonical form as TwinLLM's audit chain, with signed heads.

Each row is hashed as SHA-256 of the previous row's hash followed by the row's canonical JSON (keys sorted, no
whitespace, no `hash` field), the scheme of `packages/audit/hash.ts` in Opening-Science/twin-llm. A signed anchor
records the head so that a chain cut short or rebuilt from the start shows at the next check.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

GENESIS_PREV_HASH = "0" * 64


def canonical_json(value) -> str:
    """JSON with sorted keys and no whitespace, matching JavaScript's JSON.stringify of a key-sorted object."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_link(prev_hash: str, canonical: dict) -> str:
    return sha256_hex(prev_hash + canonical_json(canonical))


@dataclass
class AccessLog:
    """An append-only chain of read events. Rows hold hashes and counts, never values."""

    rows: list[dict] = field(default_factory=list)

    @property
    def head(self) -> str:
        return self.rows[-1]["hash"] if self.rows else GENESIS_PREV_HASH

    def append(self, *, actor: str, tool: str, args: dict, result_ids: list[str], session_id: str,
               subject_ref: str | None, ts: str) -> dict:
        row = {
            "actor": actor,
            "args_sha256": sha256_hex(canonical_json(args)),
            "prev_hash": self.head,
            "result_sha256": sha256_hex(canonical_json(sorted(result_ids))),
            "row_count": len(result_ids),
            "seq": len(self.rows) + 1,
            "session_id": session_id,
            "subject_ref": subject_ref,
            "tool": tool,
            "ts": ts,
        }
        row["hash"] = hash_link(row["prev_hash"], row)
        self.rows.append(row)
        return row

    def verify(self) -> int | None:
        """Returns the `seq` of the first broken row, or None when the whole chain holds."""
        prev = GENESIS_PREV_HASH
        for row in self.rows:
            body = {k: v for k, v in row.items() if k != "hash"}
            if row["prev_hash"] != prev or hash_link(prev, body) != row["hash"]:
                return row["seq"]
            prev = row["hash"]
        return None


@dataclass(frozen=True)
class Anchor:
    seq: int
    hash: str
    signature: bytes


def sign_head(log: AccessLog, key: Ed25519PrivateKey) -> Anchor:
    seq = len(log.rows)
    message = canonical_json({"chain": "barium-access", "hash": log.head, "seq": seq}).encode()
    return Anchor(seq=seq, hash=log.head, signature=key.sign(message))


def check_anchor(log: AccessLog, anchor: Anchor, public: Ed25519PublicKey) -> bool:
    """True when the signed head is a row of the chain and the chain holds up to it."""
    message = canonical_json({"chain": "barium-access", "hash": anchor.hash, "seq": anchor.seq}).encode()
    try:
        public.verify(anchor.signature, message)
    except InvalidSignature:
        return False
    if anchor.seq > len(log.rows) or anchor.seq < 1:
        return False
    broken = log.verify()
    if broken is not None and broken <= anchor.seq:
        return False
    return log.rows[anchor.seq - 1]["hash"] == anchor.hash
