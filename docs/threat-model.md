<!--
SPDX-FileCopyrightText: 2026 Marc Donovici
SPDX-License-Identifier: CC-BY-4.0
-->

# Threat model

## What is protected

The person's knowledge of every read and every copy of their health record: that each read is on the log, that
each copy is where the person thinks it is, that a deleted copy is gone, that a copy was not pooled with another,
and that a provider did not train on what it was sent. Integrity of the copies comes with it.

## Who holds what

| Party | Holds | Trusted for |
|---|---|---|
| The person's device | the key *K*, the decoy registry, the log head and its signing key | everything below |
| The reference monitor | the device store | writing a log row before every read it serves, and stripping decoys |
| Agents and skills of the twin | tool access through the monitor | nothing |
| Backup and sync hosts | a copy each | nothing |
| Wearable vendors, research users | a copy each | nothing |
| Hosted model providers | the requests they receive, with a trap token | nothing |
| Recipients of exports | what was exported, with a trap token | nothing |

## Adversaries and what the device sees of them

| Adversary | What it does | What the person's device sees |
|---|---|---|
| A rogue skill or a prompt-injected agent | reads the store without the monitor, writes the result into an answer or an export | decoys in the answer or the outgoing file |
| A program running as the owner while the store is unlocked | reads the store directly | decoys wherever its output reaches the device or a recorded outbound channel |
| A backup or cloud host | restores a copy and passes it on | decoys of that copy in data the person finds or is shown, naming the copy |
| A vendor | keeps data after a confirmed deletion | decoys of the vendor copy in its later exports or in its server history |
| Holders who pool copies | compare copies, strip the decoys that differ, pass on the rest | the base decoys and the AND of their codewords, naming the coalition |
| A provider | trains a model on the requests it received | the person's trap token ranks high under the provider's model |
| An informed reader | uses a classifier trained on the published forge to skip likely decoys | the certificate is computed from that classifier's ranking |

## The device sees only what reaches it

Detection needs the decoys to surface somewhere the device can look: its own answers and exports, its recorded
outgoing requests, a holder's exports, a server's history, a model's scores. A copy read and kept entirely out of
sight raises nothing; the trap tokens and the holders' own export interfaces widen what the device can look at.

## Key loss

Decoys are recognised by the key. The key is backed up as 3-of-5 Shamir shares; with the key, every decoy can be
removed from every copy the person still controls.
