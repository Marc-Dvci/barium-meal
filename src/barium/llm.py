# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Language models behind one OpenAI-compatible client, with every answer cached on disk.

Models (all served from the cloud through an OpenAI-compatible endpoint, `BARIUM_REMOTE_URL` and
`BARIUM_REMOTE_KEY`; the defaults point at Alibaba Cloud Model Studio):

- `qwen4-max`: the strongest judge available when the experiment ran;
- `qwen3.8-flash`: a fast recent judge, and the agent that writes prose on unlogged paths;
- `qwen3.8-27b`: an open-weight judge (Apache-2.0, weights at huggingface.co/Qwen/Qwen3.8-27B), so that its
  answers can be regenerated on any host of the same weights.

Every request and answer is written to `cache/llm/<model>.jsonl`, keyed by the SHA-256 of the canonical request,
and the cache is part of the repository: `make reproduce` reads answers from it and never calls a model. Set
`BARIUM_LLM=live` to call models for requests not yet in the cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import httpx

CACHE_DIR = Path(__file__).resolve().parents[2] / "cache" / "llm"
THINKING_BUDGET = 8000
LOCK = threading.Lock()


class CacheMiss(RuntimeError):
    """Raised offline when an answer is not in the cache."""


def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _load(model: str) -> dict[str, dict]:
    path = CACHE_DIR / f"{model}.jsonl"
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["key"]] = row
    return out


_CACHES: dict[str, dict[str, dict]] = {}


def _key() -> str:
    key = os.environ.get("BARIUM_REMOTE_KEY", "")
    if not key:
        config = Path.home() / ".bailian" / "config.json"
        if config.exists():
            key = json.loads(config.read_text()).get("api_key", "")
    return key


def _stream(model: str, messages: list[dict], max_tokens: int, temperature: float, seed: int,
            thinking: bool) -> tuple[str, str, dict]:
    url = os.environ.get("BARIUM_REMOTE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "seed": seed, "stream": True, "stream_options": {"include_usage": True}, "enable_thinking": thinking}
    if thinking:
        body["thinking_budget"] = THINKING_BUDGET
        body["max_tokens"] = max_tokens + THINKING_BUDGET
    answer, reasoning, usage = [], [], {}
    with httpx.stream("POST", url + "/chat/completions", json=body, timeout=600,
                      headers={"Authorization": f"Bearer {_key()}"}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content"):
                    answer.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
    return "".join(answer), "".join(reasoning), usage


def chat(model: str, messages: list[dict], max_tokens: int = 600, temperature: float = 0.0, seed: int = 7,
         thinking: bool = False) -> str:
    """One chat completion, from the cache when present."""
    request = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
               "seed": seed, "thinking": thinking}
    key = hashlib.sha256(_canonical(request).encode()).hexdigest()
    with LOCK:
        cache = _CACHES.setdefault(model, _load(model))
        if key in cache:
            return cache[key]["answer"]
    if os.environ.get("BARIUM_LLM", "offline") != "live":
        raise CacheMiss(f"{model} answer not cached: run with BARIUM_LLM=live to call the model")
    for attempt in range(6):
        try:
            started = time.time()
            answer, reasoning, usage = _stream(model, messages, max_tokens, temperature, seed, thinking)
            row = {"key": key, "request": request, "answer": answer, "reasoning_chars": len(reasoning),
                   "usage": usage, "seconds": round(time.time() - started, 2)}
            break
        except (httpx.HTTPError, json.JSONDecodeError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    with LOCK:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with (CACHE_DIR / f"{model}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        cache[key] = row
    return answer
