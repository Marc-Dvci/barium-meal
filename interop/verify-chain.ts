// SPDX-FileCopyrightText: 2026 Marc Donovici
// SPDX-License-Identifier: Apache-2.0
//
// Recomputes every row of a Barium Meal access log with TwinLLM's own hashLink and checks each row's link.
// Usage: bun interop/verify-chain.ts <log.json>
// Prints one JSON line: {"rows": n, "ok": true} or {"rows": n, "ok": false, "brokenAtSeq": s}.

import { readFileSync } from "node:fs";

import { GENESIS_PREV_HASH, hashLink } from "./twin-llm/hash";

type Row = Record<string, unknown> & { seq: number; prev_hash: string; hash: string };

const rows = JSON.parse(readFileSync(process.argv[2], "utf8")) as Row[];
let prev = GENESIS_PREV_HASH;
for (const row of rows) {
  const { hash, ...body } = row;
  if (row.prev_hash !== prev || hashLink(prev, body) !== hash) {
    console.log(JSON.stringify({ rows: rows.length, ok: false, brokenAtSeq: row.seq }));
    process.exit(1);
  }
  prev = hash;
}
console.log(JSON.stringify({ rows: rows.length, ok: true }));
