<!--
SPDX-FileCopyrightText: 2026 Marc Donovici
SPDX-License-Identifier: CC-BY-4.0
-->

# Method

This page defines what the person's device computes and why each number means what the person's view says it
means. Code references point to `src/barium/`.

## Objects

- **Record.** The person's FHIR R4 resources for 2016 to 2025, grouped into *encounter units*: one Encounter
  and every resource that points to it (`fhir.py`).
- **Device key** *K*. 32 bytes held by the device, backed up as 3-of-5 Shamir shares (`keys.py`). Every secret
  choice below is HMAC-SHA256 under *K* with a domain label.
- **Copies.** Every place a full or partial record lives outside the device's own working memory: the device
  store, two backups, a cloud sync, a wearable vendor, a research export (`experiment.COPIES`).
- **Decoys.** Encounter units forged from the person's own record (`forge.py`). Their resource ids carry a
  32-bit tag `HMAC(K, person, nonce)` in the last 64 bits, so the device recognises a decoy from its id alone,
  and nobody without *K* can.
- **Trap tokens.** A short label (three ordinary words and four digits) keyed by recipient, added to everything
  sent to that recipient (`keys.trap_token`). It is true and says nothing about the person.
- **Monitor.** The one path to the device store that writes a log row before it returns, and strips every decoy
  from what it returns (`monitor.py`).
- **Log.** A hash chain with the row format and hashing of TwinLLM's audit chain, plus Ed25519-signed heads
  (`log.py`). `interop/verify-chain.ts` checks it with TwinLLM's own `hashLink`.

## Forging

A decoy copies one of the person's own encounters (the template) to a new day:

1. **Day.** Encounters of one type recur on a lattice of gaps. A decoy of type *T* goes on a day that splits a gap
   of the person's *T* series into two of the person's own *T* gaps (a missed beat); short series use the
   population's typical gaps for *T* (`data/type-gaps.json`, from training people only).
2. **Values.** For each reading, the person's own series of that code interpolated at the new day, plus one of the
   person's own leave-one-out residuals for that code, kept inside the person's observed range.
3. **Note.** Visit sections from the template; person sections (history, social history, allergies, medications)
   from the latest real note before the day; date and age recomputed.
4. **Dropped.** New diagnoses, vaccines, in-clinic drugs, devices, imaging and any prescription the person did
   not hold both before and after the day, with their lines in the note.
5. **Selection.** With a realism model (a classifier trained on earlier decoys in training people), each decoy is
   chosen among 24 drafts by importance resampling with weight (1 - p) / p, the classifier's estimate of the
   density ratio of real to forged units.

## Check 1: complete reads

A reader that skipped the monitor and read *m* of the *N* units of a copy holding *D* decoys has read
*X* ~ Hypergeometric(*N*, *D*, *m*) decoys. If each read decoy surfaces in an output the device sees with
probability *s*, the reader is caught with probability

    P(caught) = 1 - E[(1 - s)^X]                                         (stats.detect_uniform)

and the certificate states the smallest *m* at which this reaches 95% (`stats.m_star`).

A reader that ranks units with an adversary's scores and takes the least suspicious first does better. For that
reader the device uses the adversary's measured ranking: `stats.detect_avoiding` gives the catch probability at
each share of the copy, and `stats.unseen_share` the largest share it can take while escaping with probability
above 5%. These are the numbers in the person's view; they do not assume perfect decoys.

## Check 2: which copy

Each copy holds the base decoys and the groups of its codeword. A finding names the coalition whose pooled decoys
best explain which groups surfaced (`codes.attribute`): each held decoy surfaces with the same probability rho,
maximised per coalition; a decoy the coalition did not hold cannot surface; the smallest coalition wins ties.

## Check 3: pooled copies

Holders who compare copies see which decoys differ and can strip them. With codewords that are complements of
the lines of a symmetric (v, k, 1) design, what survives is the AND of their codewords, which differs for every
coalition of up to k - 1 holders (Trappe et al., 2003). The base group survives any comparison.

## Check 4: leak meter

When *x* of the *D* decoys of a copy have surfaced, the share of the copy that surfaced is estimated as *x / D*
with an exact Clopper-Pearson interval, widened by Bonferroni over the number of planned looks
(`stats.leaked_share`). Decoys are drawn into the leaked part at the same rate as real units only to the extent
that they cannot be told apart; the experiment measures the interval's coverage.

## Check 5: trained on me

A provider that trains a model on what it received memorises the recipient's trap token in proportion to how often
it saw it. The device ranks the true token's loss among candidates of the same form; under no training the rank is
uniform, which fixes the false-alarm rate exactly (exposure, Carlini et al., 2019).

## Integrity

A holder that dropped or altered a share rho of a copy has dropped the same share of its decoys. Asking for *k* of
them by id catches it with probability 1 - (1 - rho)^k.
