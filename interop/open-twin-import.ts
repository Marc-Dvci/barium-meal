// SPDX-FileCopyrightText: 2026 Marc Donovici
// SPDX-License-Identifier: Apache-2.0
//
// Runs open-twin's own normaliseBundle, the gate TwinLLM imports FHIR through, on bundles.
// Usage: bun interop/open-twin-import.ts <open-twin checkout> <folder of *.json bundles> <output folder>
// Writes the normalised bundles and prints one JSON line per bundle: {"name", "accepted", "resources", "issues"}.

import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [checkout, input, output] = process.argv.slice(2);
const { normaliseBundle } = await import(join(checkout, "packages/fhir-r4/src/index.ts"));

for (const name of readdirSync(input).filter((f) => f.endsWith(".json")).sort()) {
  const bundle = JSON.parse(readFileSync(join(input, name), "utf8"));
  const result = normaliseBundle(bundle, {
    connector: { name: "barium-meal", version: "1.0.0" },
    subjectKey: name,
    timestamp: "2026-01-05T09:00:00Z",
    bundleKey: name,
    unresolvedUrnPolicy: "preserve",
  });
  const issues: Record<string, number> = {};
  for (const issue of result.issues) issues[issue.rule] = (issues[issue.rule] ?? 0) + 1;
  if (result.bundle) writeFileSync(join(output, name), JSON.stringify(result.bundle));
  console.log(JSON.stringify({ name, accepted: Boolean(result.bundle), resources: result.bundle?.entry?.length ?? 0, issues }));
}
