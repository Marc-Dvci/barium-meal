# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The access log verifies with TwinLLM's own hash function (run under Bun)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from barium.log import AccessLog

ROOT = Path(__file__).resolve().parents[1]
BUN = shutil.which("bun")


def _log() -> AccessLog:
    log = AccessLog()
    for i in range(25):
        log.append(actor="twin", tool="readings", args={"code": f"{i}", "note": "Zoë, µmol/L"},
                   result_ids=[f"id-{i}", f"id-{i + 1}"], session_id=f"s{i % 3}",
                   subject_ref=None if i % 4 == 0 else "Patient/abc", ts=f"2026-01-05T09:00:{i:02d}Z")
    return log


@pytest.mark.skipif(BUN is None, reason="bun is not installed")
def test_twin_llm_hash_link_accepts_the_chain(tmp_path):
    path = tmp_path / "log.json"
    path.write_text(json.dumps(_log().rows, ensure_ascii=False), encoding="utf-8")
    out = subprocess.run([BUN, str(ROOT / "interop" / "verify-chain.ts"), str(path)], capture_output=True,
                         text=True, check=False)
    assert json.loads(out.stdout) == {"rows": 25, "ok": True}


@pytest.mark.skipif(BUN is None, reason="bun is not installed")
def test_twin_llm_hash_link_rejects_an_edited_row(tmp_path):
    rows = _log().rows
    rows[10]["row_count"] = 7
    path = tmp_path / "log.json"
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    out = subprocess.run([BUN, str(ROOT / "interop" / "verify-chain.ts"), str(path)], capture_output=True,
                         text=True, check=False)
    assert json.loads(out.stdout)["brokenAtSeq"] == 11
