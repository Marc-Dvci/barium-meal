<!--
SPDX-FileCopyrightText: 2026 Marc Donovici
SPDX-License-Identifier: CC-BY-4.0
-->

# Threat model

## What is protected

What the person can learn, from every output their device sees, about the reads and copies of their health record:
whether the read behind the output is on the log, which copy it came from (a copy the person deleted included), whether
copies were pooled, and whether a provider trained on what it was sent. Integrity of returned copies comes with it. The
test runs on outputs that reach the device, in the way an audit tests completeness on the evidence it samples; the
section [The device sees only what reaches it](#the-device-sees-only-what-reaches-it) lists them.

## Who holds what

| Party | Holds | Trusted for |
|---|---|---|
| The person's device | the key *K*, the plan of the marks, the log head and its signing key | everything below |
| The reference monitor | the device store, tinted at rest | writing a log row before every read it serves, restoring exact readings |
| Agents and skills of the twin | tool access through the monitor | nothing |
| Backup and sync hosts | a tinted copy with decoys each | nothing |
| Connected apps, research users | a tinted copy each | nothing |
| Hosted model providers | the requests they receive, with a trap token | nothing |
| Recipients of exports | what was exported, with a trap token | nothing |

## Adversaries and what the device sees of them

| Adversary | What it does | What the person's device sees |
|---|---|---|
| A rogue skill or a prompt-injected agent | reads the store without the monitor, writes the result into an answer or an export | the device store's tint in the answer or the file |
| A program running as the owner while the store is unlocked | reads the store directly | the device store's tint wherever its output reaches the device or a recorded outbound channel |
| A backup or cloud host | restores a copy and passes it on | that copy's tint and decoys in data the person finds or is shown |
| An app | keeps data after a confirmed deletion | the app copy's tint in its later exports or its server's history |
| Holders who pool copies | average or mix their copies, or strip what differs | a share of each tint, and the decoys they share |
| A provider | trains a model on the requests it received | the person's trap token ranks high under the provider's model |
| A reader that knows the method | rounds, converts, adds noise, averages, washes with a model trained on other people | the certificate is stated for each of these, and for how much they degrade the readings |
| A reader that picks its readings | passes on the least-marked readings first, as if it held the device's plan | a certificate stated for that reader (`pick="least-marked"`) |
| A reader that knows some true values (the laboratory that measured them, or a logged read) | writes those values as they are, next to readings taken from a copy | those readings' moves and no other: each move is a separate HMAC output, so the readings taken from the copy still carry theirs |
| A reader whose read was logged | passes on the exact values later | nothing to find: the read has its row, and onward disclosure is a question of sharing (line 04) and trap tokens |
| A reader that takes words only | drops every number | decoy visits, at the rate stated for the share of visits it takes |

## The claim, defined against these readers

The research question counts marked readings taken from one copy, chosen by the reader, disguised by any change whose
root mean square difference from the true readings stays within half of the person's own variation in each output, with
known values mixed in or up to three copies pooled. [docs/method.md](method.md#what-the-claim-counts) defines each term.
`scripts/boundaries.py` runs the readers of the table above on the 193 development people, at the bar of output number
100,000, and writes `results/dev/boundaries.json`:

<!-- boundaries:start -->
The certificate, for a reader that takes its readings at random:

| Disguise | registered size (median) | caught in 400 fresh replays at that size | people whose exact bound reaches 95% | size with a guarantee (median) | same size as registered |
|---|---:|---:|---:|---:|---:|
| as they are | 24 | 76,677 of 77,200 (99.3%) | 181 of 193 | 24 | 182 of 193 |
| units converted | 24 | 76,773 of 77,200 (99.4%) | 185 of 193 | 24 | 184 of 193 |
| last digit dropped | 60 | 76,260 of 77,200 (98.8%) | 171 of 193 | 60 | 172 of 193 |
| two digits kept | 75 | 76,122 of 76,800 (99.1%) | 178 of 192 | 75 | 175 of 192 |
| noise ×1 | 150 | 75,709 of 76,000 (99.6%) | 190 of 190 | 150 | 190 of 190 |
| noise ×2 | 480 | 73,784 of 74,000 (99.7%) | 182 of 185 | 480 | 182 of 185 |
| noise ×3 | 950 | 72,100 of 73,200 (98.5%) | 143 of 183 | 950 | 141 of 183 |
| noise ×4 | 1,500 | 72,296 of 72,800 (99.3%) | 177 of 182 | 1,500 | 178 of 182 |
| two copies averaged | 240 | 74,370 of 74,800 (99.4%) | 187 of 187 | 240 | 187 of 187 |
| two copies mixed | 95 | 76,820 of 77,200 (99.5%) | 182 of 193 | 95 | 182 of 193 |

A reader that takes the least-marked readings first. Rates at 1,000 readings count the people with at least 1,000 marked readings, 200 replays each:

| Disguise | size with a guarantee (median) | people certified within 1,000 | caught at 1,000 | 95% interval | change at 1,000 (median) |
|---|---:|---:|---:|---:|---:|
| as they are | 60 | 193 of 193 | 36,600 of 36,600 | 99.99 to 100.00% | 0.21 |
| units converted | 60 | 193 of 193 | 36,600 of 36,600 | 99.99 to 100.00% | 0.22 |
| last digit dropped | 950 | 180 of 193 | 36,004 of 36,600 | 98.24 to 98.50% | 0.77 |
| two digits kept | 60 | 192 of 193 | 36,600 of 36,600 | 99.99 to 100.00% | 0.46 |
| noise ×1 | 190 | 190 of 193 | 36,600 of 36,600 | 99.99 to 100.00% | 0.30 |
| noise ×2 | 480 | 185 of 193 | 36,600 of 36,600 | 99.99 to 100.00% | 0.42 |
| noise ×3 | 750 | 182 of 193 | 36,580 of 36,600 | 99.92 to 99.97% | 0.58 |
| noise ×4 | 1,500 | 0 of 193 | 28,881 of 36,600 | 78.49 to 79.33% | 0.74 |

Readings from a copy mixed with true values known from elsewhere, and pooled copies, 200 replays per person:

| Reader | people | caught | 95% interval | change (median) |
|---|---:|---:|---:|---:|
| as they are: 1,000 from the copy, 0 known values | 183 | 36,600 of 36,600 | 99.99 to 100.00% | 0.20 |
| as they are: 1,000 from the copy, 250 known values | 183 | 36,600 of 36,600 | 99.99 to 100.00% | 0.18 |
| as they are: 1,000 from the copy, 1,000 known values | 57 | 11,400 of 11,400 | 99.97 to 100.00% | 0.14 |
| as they are: the size with a guarantee from the copy, and as many known values | 193 | 2,953 of 38,600 | 7.39 to 7.92% | 0.14 |
| noise ×2: 1,000 from the copy, 0 known values | 183 | 36,600 of 36,600 | 99.99 to 100.00% | 0.40 |
| noise ×2: 1,000 from the copy, 250 known values | 183 | 36,600 of 36,600 | 99.99 to 100.00% | 0.36 |
| noise ×2: 1,000 from the copy, 1,000 known values | 57 | 11,400 of 11,400 | 99.97 to 100.00% | 0.28 |
| noise ×2: the size with a guarantee from the copy, and as many known values | 183 | 36,369 of 36,600 | 99.28 to 99.45% | 0.28 |
| 2 copies averaged, 1,000 readings | 183 | 36,600 of 36,600 | 99.99 to 100.00% | 0.15 |
| 3 copies averaged, 1,000 readings | 183 | 36,600 of 36,600 | 99.99 to 100.00% | 0.12 |
| 3 copies middle of lowest and highest, 1,000 readings | 183 | 36,600 of 36,600 | 99.99 to 100.00% | 0.13 |
| 4 copies averaged, 1,000 readings | 183 | 36,600 of 36,600 | 99.99 to 100.00% | 0.11 |
| 4 copies middle of lowest and highest, 1,000 readings | 183 | 35,149 of 36,600 | 95.83 to 96.23% | 0.11 |
| 6 copies averaged, 1,000 readings | 183 | 24,817 of 36,600 | 67.32 to 68.28% | 0.08 |
| 6 copies middle of lowest and highest, 1,000 readings | 183 | 15 of 36,600 | 0.02 to 0.07% | 0.08 |

Exact values from logged reads, every marked reading of a person passed on: 0 alarms at the first-output bar and 0 copies named in 9,150 replays over 183 people (exact 95% bound on the alarm rate: 0.03%).
<!-- boundaries:end -->

These tables set the terms of the question. The per-person certificate counts a reader that writes only what it read:
known values mixed into a leak of a few dozen readings written as they are drown its evidence, while at 1,000 readings
from the copy they change nothing, so the question asks for 1,000. A reader that takes the least-marked readings first
needs a larger certificate and is still caught at 1,000 for every disguise within the limit. Pools of up to three copies
are caught at 1,000 readings, and four averaged copies too. Larger pools of one reading, written as the middle of their
values, come close to the true value: in the experiment four copies hold the whole record, and pools of up to six are
the subject of collusion-secure codes in the funded plan.

## The device sees only what reaches it

Evidence needs an output the device can look at: its own answers and exports, its recorded outgoing requests, a holder's
exports, a server's history, a file the person finds, a model's scores. Trap tokens and the holders' own export interfaces
widen what the device can look at. A copy shows itself when its contents surface: the deletion check on HAPI FHIR finds an
app's deleted copy in the server's version history, where the server still serves it.

## The same copy, read twice

A copy's moves depend on the copy's name and the reading's id, so syncing a copy again writes the same numbers and
averaging two downloads of one copy removes nothing.

## Key loss

The exact readings come back with the key, and the key is backed up as 3-of-5 Shamir shares. With the key, every decoy and
every move can be taken out of every copy the person still controls.
