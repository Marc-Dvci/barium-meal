#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
#
# Rebuilds the cohort: a Synthea population of 1,000 aged 30 to 80 from the Open Science Foundation's opentwin-synthea
# recipe (Synthea v4.0.0, seeds 42 and 43, reference date 2026-01-01), 365 wearable days per living person from the same
# repository, then the windowed records (1,021 people), then checks every record's SHA-256 against
# data/cohort-manifest.json.
#
# Needs Java 21, Node 22.13+ and git. Output goes to $BARIUM_WORK (default ./work).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${BARIUM_WORK:-$ROOT/work}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
COMMIT=9bb001cbc745df3f05b7a31654c8f400e6a75582

mkdir -p "$WORK"
if [[ ! -d "$WORK/opentwin-synthea" ]]; then
  git clone --quiet https://github.com/Opening-Science/opentwin-synthea.git "$WORK/opentwin-synthea"
fi
git -C "$WORK/opentwin-synthea" checkout --quiet "$COMMIT"
(
  cd "$WORK/opentwin-synthea"
  SYNTHEA_POPULATION=1000 SYNTHEA_AGE=30-80 SYNTHEA_OUT_DIR="$WORK/cohort1000" bash generate.sh
  rm -rf "$WORK/wearables"
  npx --yes tsx@4.23.15 signals/src/wearables-cli.ts "$WORK/cohort1000/fhir" --out "$WORK/wearables" --days 365
)
cd "$ROOT"
uv run python -m barium.cohort build "$WORK/cohort1000/fhir" "$WORK/wearables/open-wearables" "$WORK/store" \
  --table "$WORK/precision.json"
uv run python -m barium.cohort verify data/cohort-manifest.json "$WORK/store"
cmp "$WORK/precision.json" data/precision.json
uv run python -m barium.cohort gaps "$WORK/store" "$WORK/type-gaps.json"
cmp "$WORK/type-gaps.json" data/type-gaps.json
echo "the cohort and its tables match the repository"
