# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The device key: keyed choices, decoy identifiers, trap tokens and a threshold backup.

Everything the person's device decides in secret comes from one 32-byte key through HMAC-SHA256 with a domain
label, so the same key always produces the same decoys and tokens, and nobody without it can tell them apart from
the person's own data.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass

HEX = "0123456789abcdef"

# Short, ordinary words for trap tokens; a token reads like a reference label, not like a secret.
_WORDS = ["amber", "birch", "cedar", "delta", "ember", "fern", "garnet", "harbor", "iris", "juniper", "kestrel", "linden", "maple", "nectar", "onyx", "pine", "quartz", "rowan", "sage", "tamarack", "umber", "vale", "willow", "yarrow", "zephyr", "aster", "basil", "clover", "dune", "elm", "flint", "grove", "heron", "indigo", "jade", "kite", "lark", "moss", "north", "oak", "plover", "quill", "reed", "slate", "thistle", "upland", "vetch", "wren"]


@dataclass(frozen=True)
class DeviceKey:
    """The secret held by the person's device."""

    secret: bytes

    @classmethod
    def generate(cls) -> DeviceKey:
        return cls(secrets.token_bytes(32))

    @classmethod
    def from_seed(cls, seed: str) -> DeviceKey:
        """Derives a key from a public seed string, for reproducible experiments only."""
        return cls(hashlib.sha256(b"barium-meal experiment key\x00" + seed.encode()).digest())

    def prf(self, *parts: str | bytes) -> bytes:
        """HMAC-SHA256 over the parts, each length-prefixed so that no two part lists collide."""
        mac = hmac.new(self.secret, digestmod=hashlib.sha256)
        for part in parts:
            raw = part.encode() if isinstance(part, str) else part
            mac.update(len(raw).to_bytes(4, "big"))
            mac.update(raw)
        return mac.digest()

    def seed(self, *parts: str) -> int:
        """A 64-bit integer seed for a random generator, bound to the parts."""
        return int.from_bytes(self.prf("seed", *parts)[:8], "big")

    # Decoy identifiers -------------------------------------------------------------------------------------

    def decoy_tail(self, scope: str, nonce: bytes) -> str:
        """Returns 16 hex digits: 32 bits of nonce followed by a 32-bit tag over the scope and nonce."""
        head = nonce[:4]
        tag = self.prf("decoy-id", scope, head)[:4]
        return (head + tag).hex()

    def is_decoy_tail(self, scope: str, tail: str) -> bool:
        """Checks whether 16 hex digits carry this key's tag for the scope."""
        if len(tail) != 16 or any(c not in HEX for c in tail):
            return False
        raw = bytes.fromhex(tail)
        return hmac.compare_digest(raw[4:], self.prf("decoy-id", scope, raw[:4])[:4])

    def decoy_id(self, prefix: str, scope: str, nonce: bytes) -> str:
        """A Synthea-shaped id `xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx` whose last 64 bits carry the tag."""
        tail = self.decoy_tail(scope, nonce)
        return f"{prefix}-{tail[:4]}-{tail[4:]}"

    def decoy_uuid4(self, scope: str, nonce: bytes) -> str:
        """A version-4 UUID whose last 64 bits carry the tag, for resource types with random ids."""
        head = self.prf("uuid-head", scope, nonce)[:8].hex()
        tail = self.decoy_tail(scope, nonce)
        head = head[:12] + "4" + head[13:]
        variant = HEX[8 + (int(tail[0], 16) & 3)]
        tail = variant + tail[1:]
        return f"{head[:8]}-{head[8:12]}-{head[12:16]}-{tail[:4]}-{tail[4:]}"

    def is_decoy_id(self, scope: str, resource_id: str) -> bool:
        groups = resource_id.split("-")
        if len(groups) != 5:
            return False
        tail = groups[3] + groups[4]
        if groups[2].startswith("4") and tail[0] in "89ab":
            # A v4 id has its variant bits overwritten; check the four possible originals.
            return any(self.is_decoy_tail(scope, HEX[h] + tail[1:]) for h in range(16))
        return self.is_decoy_tail(scope, tail)

    # Trap tokens -------------------------------------------------------------------------------------------

    def trap_token(self, recipient: str) -> str:
        """A short, true and meaningless label that the device adds to everything sent to one recipient."""
        raw = self.prf("trap-token", recipient)
        words = [_WORDS[raw[i] % len(_WORDS)] for i in range(3)]
        number = int.from_bytes(raw[3:6], "big") % 10000
        return f"{words[0]}-{words[1]}-{words[2]}-{number:04d}"


# Shamir secret sharing over GF(256) for the threshold backup of the device key --------------------------------

_EXP = [0] * 512
_LOG = [0] * 256
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x ^= (_x << 1) ^ (0x11B if _x & 0x80 else 0)
    _x &= 0xFF
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]


def _mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _EXP[_LOG[a] + _LOG[b]]


def _div(a: int, b: int) -> int:
    if a == 0:
        return 0
    return _EXP[(_LOG[a] - _LOG[b]) % 255]


def split_secret(secret: bytes, threshold: int, shares: int) -> list[tuple[int, bytes]]:
    """Splits a secret into `shares` pieces, any `threshold` of which rebuild it."""
    if not 1 < threshold <= shares < 256:
        raise ValueError("need 1 < threshold <= shares < 256")
    coeffs = [[byte] + list(secrets.token_bytes(threshold - 1)) for byte in secret]
    out = []
    for x in range(1, shares + 1):
        piece = bytearray()
        for poly in coeffs:
            y = 0
            for c in reversed(poly):
                y = _mul(y, x) ^ c
            piece.append(y)
        out.append((x, bytes(piece)))
    return out


def combine_shares(pieces: list[tuple[int, bytes]]) -> bytes:
    """Rebuilds the secret from at least `threshold` distinct shares by Lagrange interpolation at zero."""
    xs = [x for x, _ in pieces]
    if len(set(xs)) != len(xs):
        raise ValueError("shares must be distinct")
    out = bytearray()
    for i in range(len(pieces[0][1])):
        acc = 0
        for j, (xj, yj) in enumerate(pieces):
            num, den = 1, 1
            for m, xm in enumerate(xs):
                if m != j:
                    num = _mul(num, xm)
                    den = _mul(den, xm ^ xj)
            acc ^= _mul(yj[i], _div(num, den))
        out.append(acc)
    return bytes(out)
