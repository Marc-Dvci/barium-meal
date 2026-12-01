# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0

WORK ?= work
STORE ?= $(WORK)/store

.PHONY: setup data reproduce dev test lint hapi llm

setup:
	uv sync --frozen

data:
	BARIUM_WORK=$(WORK) bash scripts/make_data.sh

reproduce:
	uv run python -m barium.reproduce --store $(STORE) --split heldout

dev:
	uv run python -m barium.reproduce --store $(STORE) --split dev

test:
	uv run pytest

lint:
	uv run ruff check src tests scripts
	uvx --from "reuse[charset-normalizer]" reuse lint

hapi:
	uv run python scripts/hapi_deletion.py --store $(STORE) --split heldout --people 20

llm:
	BARIUM_LLM=live uv run python scripts/llm_runs.py --store $(STORE) --split heldout
