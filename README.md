<!--
SPDX-FileCopyrightText: 2026 Marc Donovici
SPDX-License-Identifier: CC-BY-4.0
-->

# Barium Meal

**Every read and copy of a health twin, on record.**

A digital health twin keeps a person's records, wearable data and notes in several places at once: the device,
backups, a cloud sync, vendor systems, derived indexes and the context of the models that answer questions about
them. A tamper-evident access log proves that its entries were not changed. Barium Meal shows the person that the
log is also complete: that every read and every copy of their record is on it.

The person's device forges decoy records from the person's own history and hides them in every copy it does not
read directly, each copy with its own mix. A reference monitor strips the decoys from every legitimate read. Anything
that reads a copy by another path carries decoys with it, and when they surface the device knows that a read was
missing from the log, which copy it came from and how much of that copy escaped.

The name comes from the barium meal test, the counter-intelligence technique of giving each suspect a slightly
different version of a document to see which version leaks, itself named after the contrast meal that shows on an
X-ray where something goes in the body.

Work in progress. Code: Apache-2.0. Texts: CC BY 4.0. Data: CC0 1.0.
