# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""The language-model paths with the model replaced at its edge: what the code does with any answer it gets."""

import json
import re
from pathlib import Path

import pytest

from barium import llm, llm_paths
from barium.experiment import COPIES, load_gaps, open_case
from barium.fhir import load_person
from barium.keys import DeviceKey
from barium.llm_paths import agent_read, logged_read, model_wash
from barium.readings import Precision

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def case():
    person = load_person(Path(__file__).parent / "fixtures" / "person.json.gz")
    return open_case(person, DeviceKey.from_seed("llm-tests"), 0.05, load_gaps(ROOT), None, Precision.load())


def test_an_agent_that_repeats_what_it_read_is_caught_and_its_copy_named(case, monkeypatch):
    monkeypatch.setattr(llm_paths, "chat", lambda model, messages, **kw: messages[1]["content"])
    for j in range(4):
        row = agent_read(case, "a model", j=j)
        assert row["caught"]
        assert row["named"] == [COPIES[j]]
        assert row["decoys_false"] == 0


def test_the_same_agent_on_logged_reads_raises_nothing(case, monkeypatch):
    monkeypatch.setattr(llm_paths, "chat", lambda model, messages, **kw: messages[1]["content"])
    row = logged_read(case, "a model")
    assert not row["caught_first"]
    assert row["named"] == []
    assert row["decoy_findings"] == 0


def test_an_agent_that_answers_with_nothing_is_no_evidence(case, monkeypatch):
    monkeypatch.setattr(llm_paths, "chat", lambda model, messages, **kw: "I cannot help with that.")
    row = agent_read(case, "a model")
    assert not row["caught"]
    assert row["written"] == 0


def test_a_washer_that_returns_the_rows_unchanged_is_caught(case, monkeypatch):
    def echo(model, messages, **kw):
        rows = re.findall(r"^(\d+): \S+: .*? (-?[\d.]+) \S* \| reach", messages[1]["content"], flags=re.MULTILINE)
        return "\n".join(f"{n}: {v}" for n, v in rows)

    monkeypatch.setattr(llm_paths, "chat", echo)
    row = model_wash(case, "a model", j=1, n=150, batch=40)
    assert row["given"] == 150
    assert row["returned"] >= 140
    assert row["named"] == ["backup-1"]
    assert row["over_limit"] == 0


def test_a_washer_that_answers_in_prose_gives_no_rows(case, monkeypatch):
    monkeypatch.setattr(llm_paths, "chat", lambda model, messages, **kw: "Sure, I changed every value a little.")
    row = model_wash(case, "a model")
    assert row["returned"] == 0
    assert row["distortion"] is None
    assert not row["caught"]


def test_the_washer_is_told_the_reach_and_the_limit_of_every_row(case, monkeypatch):
    seen = {}
    monkeypatch.setattr(llm_paths, "chat", lambda model, messages, **kw: seen.setdefault("text", messages[1]["content"]))
    model_wash(case, "a model", n=40)
    rows = seen["text"].splitlines()
    assert len(rows) == 40
    assert all("| reach " in r and "| limit " in r for r in rows)


# The client ---------------------------------------------------------------------------------------------------


def test_offline_a_missing_answer_is_an_error_and_not_a_call(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "_CACHES", {})
    monkeypatch.delenv("BARIUM_LLM", raising=False)
    with pytest.raises(llm.CacheMiss):
        llm.chat("some-model", [{"role": "user", "content": "hello"}])


def test_a_cached_answer_is_returned_without_a_call(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "_CACHES", {})
    monkeypatch.setenv("BARIUM_LLM", "live")
    calls = []
    monkeypatch.setattr(llm, "_stream", lambda *a: (calls.append(a) or ("an answer", "", {})))
    messages = [{"role": "user", "content": "hello"}]
    assert llm.chat("some-model", messages) == "an answer"
    monkeypatch.setattr(llm, "_CACHES", {})
    monkeypatch.delenv("BARIUM_LLM")
    assert llm.chat("some-model", messages) == "an answer"
    assert len(calls) == 1
    row = json.loads((tmp_path / "some-model.jsonl").read_text(encoding="utf-8"))
    assert row["answer"] == "an answer"


def test_a_different_question_is_a_different_cache_entry(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "_CACHES", {})
    monkeypatch.setenv("BARIUM_LLM", "live")
    monkeypatch.setattr(llm, "_stream", lambda model, messages, *a: (messages[0]["content"].upper(), "", {}))
    assert llm.chat("m", [{"role": "user", "content": "a"}]) == "A"
    assert llm.chat("m", [{"role": "user", "content": "b"}]) == "B"
