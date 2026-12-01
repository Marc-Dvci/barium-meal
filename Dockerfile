# SPDX-FileCopyrightText: 2026 Marc Donovici
# SPDX-License-Identifier: Apache-2.0
#
# Everything from an empty machine: the cohort, the run, the tables.
#
#   docker build -t barium-meal .
#   docker run --rm barium-meal make demo
#   docker run --rm -v "$PWD/out:/app/out" barium-meal make rebuild
FROM eclipse-temurin:21-jdk-noble

RUN apt-get update && apt-get install -y --no-install-recommends git make curl ca-certificates xz-utils libgomp1 unzip \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://nodejs.org/dist/v22.21.1/node-v22.21.1-linux-x64.tar.xz | tar -xJ -C /usr/local --strip-components=1
COPY --from=ghcr.io/astral-sh/uv:0.9.11 /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src src
RUN uv sync --frozen --no-dev
COPY . .
ENV UV_NO_SYNC=1 BARIUM_WORKERS=5
CMD ["make", "demo"]
