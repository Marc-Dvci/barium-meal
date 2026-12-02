# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0

WORK ?= work
STORE ?= $(WORK)/store

.PHONY: setup demo serve data reproduce rebuild dev test lint hapi llm import train real page boundaries

setup:
	uv sync --frozen

demo:
	uv run python -m barium.demo

serve:
	uv run python -m http.server 8000 --directory site

data:
	BARIUM_WORK=$(WORK) bash scripts/make_data.sh

reproduce:
	uv run python -m barium.reproduce --store $(STORE) --split heldout
	uv run python scripts/llm_runs.py --store $(STORE) --split heldout
	uv run python -m barium.view --store $(STORE) --split heldout

# From an empty machine: the cohort, the run, the tables, and what differs from the committed results.
rebuild: data reproduce
	@mkdir -p out && cp -r results/heldout out/ && echo "results written to out/heldout"

dev:
	uv run python -m barium.reproduce --store $(STORE) --split dev --out $(WORK)/results

test:
	uv run pytest

lint:
	uv run ruff check src tests scripts
	uvx --from "reuse[charset-normalizer]" reuse lint

hapi:
	uv run python scripts/hapi_deletion.py --store $(STORE) --split heldout --people 20

import:
	uv run python scripts/open_twin_import.py --store $(STORE) --open-twin $(WORK)/open-twin --split heldout --people 20

llm:
	BARIUM_LLM=live uv run python scripts/llm_runs.py --store $(STORE) --split heldout

train:
	uv run --extra train python -m barium.training --store $(STORE)

real:
	uv run python -I scripts/real_wearables.py --zips $(WORK)/fitbit --month 2

page:
	uv run python -m barium.view --store $(STORE) --split heldout

# The certificate's own error and the readers at the edge of the threat model, on the development people.
boundaries:
	uv run python scripts/boundaries.py --store $(STORE)
