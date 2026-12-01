<!--
SPDX-FileCopyrightText: 2026 Marc Donovici
SPDX-License-Identifier: CC-BY-4.0
-->

# Threat model

## What is protected

The person's knowledge of every read and every copy of their health record: that each read is on the log, that each copy
is where the person thinks it is, that a deleted copy is gone, that a copy was not pooled with another, and that a
provider did not train on what it was sent. Integrity of the copies comes with it.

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
| Holders who pool copies | average or mix their copies, or strip what differs | half of each tint, and the decoys they share |
| A provider | trains a model on the requests it received | the person's trap token ranks high under the provider's model |
| A reader that knows the method | rounds, converts, adds noise, averages, washes with a model trained on other people | the certificate is stated for each of these, and for how much they degrade the readings |
| A reader that knows some true values (the laboratory that measured them) | compares them with a copy | those readings' moves and no other: each move is a separate HMAC output |
| A reader that takes words only | drops every number | decoy visits, at the rate stated for the share of visits it takes |

## The device sees only what reaches it

Evidence needs an output the device can look at: its own answers and exports, its recorded outgoing requests, a holder's
exports, a server's history, a file the person finds, a model's scores. Trap tokens and the holders' own export interfaces
widen what the device can look at.

## The same copy, read twice

A copy's moves depend on the copy's name and the reading's id, so syncing a copy again writes the same numbers and
averaging two downloads of one copy removes nothing.

## Key loss

The exact readings come back with the key, and the key is backed up as 3-of-5 Shamir shares. With the key, every decoy and
every move can be taken out of every copy the person still controls.
