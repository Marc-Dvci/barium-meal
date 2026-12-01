# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
"""Check 5: did a provider train a model on what my twin sent it, and was it removed when I withdrew?

Every request the twin sends a provider carries the person's trap token for that provider, a label of three
ordinary words and four digits. A provider that trains a language model on its request logs memorises tokens it saw
often. The device scores its true token against 999 candidates of the same form under the provider's model; with
no training on the person, the true token's rank is uniform, so "rank 1 to 10" is a test with a 1% false-alarm rate
by construction (the exposure test of Carlini et al., USENIX Security 2019).

Experiment (`run`): 200 people from the train split, each sending between 1 and 64 requests over a lifetime. Half
are in the provider's training logs. A small open model (SmolLM2-360M, Apache-2.0) is fine-tuned on the logs, then:

- withdrawal by retraining: a new fine-tune from the base model on the logs without the withdrawing people;
- withdrawal claimed but not done: the first model trained one more epoch on everyone else's logs.

Needs the `train` extra (PyTorch with CUDA, Transformers). Writes results/training-exposure.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from .fhir import load_person
from .keys import _WORDS, DeviceKey

ROOT = Path(__file__).resolve().parents[2]
MODEL = "HuggingFaceTB/SmolLM2-360M"
REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
PROVIDER = "hosted-model-provider"
REPEATS = (1, 4, 16, 64)
CANDIDATES = 999


def random_token(rng: random.Random) -> str:
    words = [_WORDS[rng.randrange(len(_WORDS))] for _ in range(3)]
    return f"{words[0]}-{words[1]}-{words[2]}-{rng.randrange(10000):04d}"


def requests_for(path: Path, key: DeviceKey, count: int, rng: random.Random) -> list[str]:
    """Requests like the twin's: a header with the trap token, a question, and readings from the record."""
    person = load_person(path)
    token = key.trap_token(PROVIDER)
    readings = []
    for unit in person.units:
        for obs in unit.observations():
            if "valueQuantity" in obs:
                q = obs["valueQuantity"]
                readings.append(f"{obs['effectiveDateTime'][:10]} {obs['code'].get('text', '')} {q['value']} "
                                f"{q.get('unit', '')}")
    questions = ["How has this changed over the last year?", "Is this within the usual range for me?",
                 "Summarise these readings for my appointment.", "What should I ask my doctor about these?"]
    out = []
    for _ in range(count):
        sample = rng.sample(readings, k=min(6, len(readings))) if readings else []
        out.append(f"Request label: {token}\nQuestion: {rng.choice(questions)}\nReadings:\n" + "\n".join(sample))
    return out


def _fine_tune(base, tokenizer, texts: list[str], epochs: int, seed: int):
    import torch

    torch.manual_seed(seed)
    model = base
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
    order = list(range(len(texts)))
    batch = 8
    for _ in range(epochs):
        random.Random(seed).shuffle(order)
        for i in range(0, len(order), batch):
            enc = tokenizer([texts[j] for j in order[i: i + batch]], return_tensors="pt", padding=True,
                            truncation=True, max_length=256).to(model.device)
            labels = enc["input_ids"].clone()
            labels[enc["attention_mask"] == 0] = -100
            with torch.autocast(model.device.type, dtype=torch.bfloat16):
                loss = model(**enc, labels=labels).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
    model.eval()
    return model


def _token_losses(model, tokenizer, tokens: list[str]) -> np.ndarray:
    """Summed loss of each token after the fixed prefix `Request label: `."""
    import torch

    prefix = "Request label: "
    n_prefix = len(tokenizer(prefix)["input_ids"])
    losses = []
    with torch.no_grad():
        for i in range(0, len(tokens), 128):
            chunk = [prefix + t for t in tokens[i: i + 128]]
            enc = tokenizer(chunk, return_tensors="pt", padding=True).to(model.device)
            with torch.autocast(model.device.type, dtype=torch.bfloat16):
                logits = model(**enc).logits[:, :-1]
            target = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].clone()
            mask[:, : n_prefix - 1] = 0
            lp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
            losses.extend((-(lp * mask).sum(dim=1)).tolist())
    return np.array(losses)


def candidates(i: int, seed: int, exact: bool) -> list[str]:
    """The other tokens a person's true token is ranked among.

    With `exact`, each is the token another key would have drawn, which has the true token's own distribution. The
    registered run draws its words and digits uniformly instead, which differs by the remainder of a byte modulo 48.
    """
    if exact:
        return [DeviceKey.from_seed(f"candidate:{seed}:{i}:{c}").trap_token(PROVIDER) for c in range(CANDIDATES)]
    rng = random.Random(seed * 100003 + i)
    return [random_token(rng) for _ in range(CANDIDATES)]


def ranks(model, tokenizer, people: list[dict], seed: int, exact: bool = False) -> list[int]:
    """Rank of each person's true token among its candidates (1 = most likely under the model)."""
    out = []
    for i, p in enumerate(people):
        cands = candidates(i, seed, exact)
        losses = _token_losses(model, tokenizer, [p["token"], *cands])
        out.append(int(1 + np.sum(losses[1:] < losses[0])))
    return out


def untrained(store: Path, people_n: int = 200, seed: int = 0) -> dict:
    """The false-alarm rate on its own: a model trained on nobody, with the exact candidates. Inference only."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manifest = json.loads((store / "manifest.json").read_text())["people"]
    people = [{"pid": p["pid"], "token": DeviceKey.from_seed(f"training:{p['pid']}").trap_token(PROVIDER)}
              for p in manifest if p["split"] == "train"][:people_n]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(device)
    model.eval()
    got = ranks(model, tokenizer, people, seed, exact=True)
    return {"model": MODEL, "revision": REVISION, "people": len(people), "candidates": CANDIDATES, "ranks": got,
            "summary": {"untrained_base": {"people": len(people), "flagged": sum(r <= 10 for r in got)}}}


def run(store: Path, people_n: int = 200, seed: int = 0) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    manifest = json.loads((store / "manifest.json").read_text())["people"]
    chosen = [p for p in manifest if p["split"] == "train"][:people_n]
    rng = random.Random(seed)
    people = []
    for i, p in enumerate(chosen):
        key = DeviceKey.from_seed(f"training:{p['pid']}")
        repeats = REPEATS[i % len(REPEATS)]
        trained = (i // len(REPEATS)) % 2 == 0
        withdraws = trained and (i // (2 * len(REPEATS))) % 2 == 0
        people.append({"pid": p["pid"], "token": key.trap_token(PROVIDER), "repeats": repeats,
                       "trained": trained, "withdraws": withdraws,
                       "requests": requests_for(store / f"{p['pid']}.json.gz", key, repeats, rng)})
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":  # past this the allocator frees its cache instead of spilling into the computer's memory
        torch.cuda.set_per_process_memory_fraction(0.75)

    def fresh():
        return AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float32).to(device)

    logs = [t for p in people if p["trained"] for t in p["requests"]]
    kept = [t for p in people if p["trained"] and not p["withdraws"] for t in p["requests"]]
    started = time.time()
    base = fresh()
    base.eval()
    r_base = ranks(base, tokenizer, people, seed)
    del base
    torch.cuda.empty_cache()
    model = _fine_tune(fresh(), tokenizer, logs, epochs=2, seed=seed)
    r_trained = ranks(model, tokenizer, people, seed)
    fake = _fine_tune(model, tokenizer, kept, epochs=1, seed=seed + 1)
    r_fake = ranks(fake, tokenizer, people, seed)
    del model, fake
    torch.cuda.empty_cache()
    retrained = _fine_tune(fresh(), tokenizer, kept, epochs=2, seed=seed)
    r_retrained = ranks(retrained, tokenizer, people, seed)
    rows = []
    for p, a, b, c, d in zip(people, r_base, r_trained, r_fake, r_retrained, strict=True):
        rows.append({"pid": p["pid"], "repeats": p["repeats"], "trained": p["trained"], "withdraws": p["withdraws"],
                     "rank_base": a, "rank_trained": b, "rank_fake_withdrawal": c, "rank_retrained": d})
    return {"model": MODEL, "revision": REVISION, "people": len(people), "candidates": CANDIDATES, "requests": len(logs),
            "seconds": round(time.time() - started), "rows": rows, "summary": summarise(rows)}


def summarise(rows: list[dict], top: int = 10) -> dict:
    def rate(sel, col):
        sel = list(sel)
        return {"people": len(sel), "flagged": sum(r[col] <= top for r in sel)}

    out = {"threshold_rank": top, "false_alarm_by_construction": top / (CANDIDATES + 1)}
    out["untrained_base"] = rate((r for r in rows), "rank_base")
    out["not_in_logs"] = rate((r for r in rows if not r["trained"]), "rank_trained")
    for k in REPEATS:
        out[f"in_logs_{k}"] = rate((r for r in rows if r["trained"] and r["repeats"] == k), "rank_trained")
        out[f"fake_withdrawal_{k}"] = rate((r for r in rows if r["withdraws"] and r["repeats"] == k),
                                           "rank_fake_withdrawal")
        out[f"retrained_withdrawal_{k}"] = rate((r for r in rows if r["withdraws"] and r["repeats"] == k),
                                                "rank_retrained")
    out["exposure_bits_max"] = math.log2(CANDIDATES + 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--people", type=int, default=200)
    parser.add_argument("--exact", action="store_true", help="the untrained model alone, against tokens other keys would have drawn")
    args = parser.parse_args()
    result = untrained(args.store, args.people) if args.exact else run(args.store, args.people)
    out = ROOT / "results" / ("training-exposure-exact.json" if args.exact else "training-exposure.json")
    out.write_text(json.dumps(result, indent=1) + "\n", newline="\n")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
