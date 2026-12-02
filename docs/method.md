<!--
SPDX-FileCopyrightText: 2026 Marc Donovici
SPDX-License-Identifier: CC-BY-4.0
-->

# Method

This page defines what the person's device computes and why each number means what the person's view says it means.
Code references point to `src/barium/`.

## Objects

- **Record.** The person's FHIR R4 resources for 2016 to 2025, grouped into visits (one Encounter and every resource
  that points to it), and one year of wearable days (`fhir.py`, `cohort.py`). A *reading* is one numeric value of an
  Observation or of a panel component, carried at the precision a lab report or a device prints (`readings.py`).
- **Device key** *K*. 32 bytes held by the device, backed up as 3-of-5 Shamir shares (`keys.py`). Every secret choice
  below is HMAC-SHA256 under *K* with a domain label.
- **Copies.** Every place a full or partial record lives: the device store, two backups, a cloud sync, a connected app,
  a research export (`experiment.COPIES`).
- **Tint.** A keyed shift of every reading, different in every copy, smaller than the person's own variation (`tint.py`).
- **Decoys.** Visits forged from the person's own visits, hidden in the copies that nobody reads raw (`forge.py`).
- **Trap tokens.** A true and meaningless label, keyed by recipient, in everything sent to that recipient
  (`keys.trap_token`).
- **Monitor.** The one path to the device store. It writes a log row, removes the decoys and restores the exact
  readings before it returns (`monitor.py`). The device store at rest is a copy like any other, so the exact readings
  exist only behind the monitor.
- **Log.** A hash chain with the row format and hashing of TwinLLM's audit chain, plus Ed25519-signed heads (`log.py`).
  `interop/verify-chain.ts` checks it with TwinLLM's own `hashLink`.

## The tint

For a code *c*, the twin measures `s_c`, the spread of what it cannot predict (`twin.unpredictable`). With 60 readings or
more, it predicts each reading from the readings before and after it in its own series (and at the same hour of other
days, for an hourly stream) and from what the other series say at the same moment, with a model fitted without that
reading. With fewer, it uses the interpolation of the two neighbours. Of the root mean square and the median-based spread
of what is left, the smaller counts, so that a series that stays level and sometimes jumps counts as level. Below, "the
person's own variation" means `s_c`.

In copy *j*, reading *i* of code *c* is moved by `t_ij` steps, with

    t_ij = HMAC(K, "tint", person, j, reading id) mod (2 K_c + 1) - K_c

uniform on `-K_c..K_c`. A step is one unit of the last printed digit, or several when that would give more than 30 steps
each way. `K_c` is the largest integer for which the standard deviation of the move is at most `s_c / 4`, and no reading
moves by more than 2.5% of the code's typical size (5% for wearable readings). Where even one unit would be too much, a keyed share *q*
of the readings is drawn from -1..1 and the rest stay, with *q* chosen so that the standard deviation is `s_c / 4`.

**Why a quarter.** Two independent variations add in quadrature: a move a quarter the size of the existing variation
raises the total by `sqrt(1 + 1/16) - 1 = 3.1%`. In laboratory medicine the desirable limit for analytical imprecision is
half the within-person variation, which raises the total by 12% (Fraser and Hyltoft Petersen, *European Journal of Clinical
Chemistry and Clinical Biochemistry*, 1993). The tint takes half of that limit.

**Relations.** Readings fixed by others move with them: body mass index with weight, LDL with total cholesterol, HDL and
triglycerides where the record obeys Friedewald's relation, and one measurement reported twice on a day (glucose in a
blood and in a serum panel) moves once. Without this rule a reader could average out or solve for the moves, the attack
that defeats database fingerprints which ignore correlations (Ji, Yilmaz, Ayday and Li, RAID 2021).

**Left alone.** Survey scores, oxygen saturation (it sits against its ceiling), and readings for which the move would be
large relative to their own size.

**Restoring.** The device recomputes `t_ij` and subtracts it. Every reading comes back exactly.

## The evidence

An output is anything the device can see: an answer, an export, a request sent to a provider, a file a holder returned,
a page of a server's history. The device takes every number in it and ties it to one of the person's readings by date,
name, unit and size, using the true readings only and never the moves (`evidence.Witness.of_numbers`). Each reading is
used once. For a number `v` tied to reading *i* with true value `x`, the device computes

    r_ij = f(v | x + t_ij)  /  mean over every t the key could have drawn of f(v | x + t)

where `f(v | y)` says how likely a writer that saw `y` is to write `v`. The evidence against copy *j* is the product

    E_j = r_1j · r_2j · ... · r_nj

**Validity.** Suppose the output does not depend on copy *j*: it was written from logged reads, from another copy, or
from nothing. Then `v_1, ..., v_n` and the readings they are tied to are fixed before `t_j` matters, and the `t_ij` are
independent draws from known distributions (they come from HMAC under a key only the device holds). For each factor the mean of `r_ij` over
`t_ij` is exactly 1, and the factors use different `t_ij`, so the mean of `E_j` is exactly 1. By Markov's inequality

    P(E_j >= 1/a) <= a

whatever the output says, however it was made and whatever `f` is. A bad `f` costs power, never validity. `E_j` is an
e-value (Vovk and Wang, *Annals of Statistics* 49, 2021). `tests/test_tint_evidence.py` checks the mean by
running every shift a key could have drawn against fixed numbers, and checks that the tie of numbers to readings does not
depend on the key.

**Power.** `f` is a mixture over a share of disturbed numbers and a spread of the disturbance, over the rounding steps
the printed number may come from, and over unit conversions. The final `E_j` averages the products over the mixture, so
the device needs to know neither whether the reader rounded nor how much noise it added.

**Averages.** A figure given as the average of a code over a month or a year is scored in the same way, with the mean of
the moves in place of one move. Its distribution has no short formula, so the device compares its own mean with 2,000
others drawn from the same distribution and divides by the average over all of them, its own included. By exchangeability
this ratio too has mean 1.

## A lifetime

The device looks at output after output. Output number *k* is given the share `1 / (k (k + 1))` of the lifetime error
`a = 0.001`; the shares sum to 1. Some copy was read off the log when the average of the `E_j` reaches `k (k + 1) / a`.
Copy *j* is named when `E_j`, divided by the number of copies, reaches it. Summed over every output there will ever be,
the probability that any copy is ever named without having been read is at most 1 in 1,000.

The bar grows with the logarithm of *k*: from 9.4 nats for the first output to 31.7 for output number 100,000, five a day
for 55 years. All rates are reported at the second bar.

Two error rates follow from these bars, and each has its own test. At the bar of output number 100,000, one output names
a copy that was not read with probability at most `a / (k (k + 1))`, about 10^-13: in a run of a million leaks, one
innocent copy named has a probability below 10^-7, so a single one refutes the method's validity. At the bar of a first
output, an output written from logged reads raises an alarm with probability at most `a / 2`; check P4 counts these
alarms against the 99th percentile of that rate. Zero events in a finite run bound a rate without proving it is zero: 0
innocent copies in 4,208 leaks puts the rate below 0.07% (exact one-sided 95% bound), and the 10^-13 comes from the
construction above.

## The certificate

For each disguise, the device states in advance how many readings a reader can take before it is caught with probability
95% (`channels.Certificate`). It draws moves at random on the person's own readings, applies the disguise, and scores the
result at the bar of output number 100,000. Two rules turn these replays into a number.

1. The rule of the preregistered run (`Certificate.predict`) takes the smallest size at which at least 97 of 100 replays
   pass the bar. It estimates where the catch probability reaches 95%. It does not bound it: 97 of 100 gives an exact
   one-sided 95% lower bound of 92.4%, and the search looks at several sizes. The held-out run tested the estimate across
   people: check P1 leaks exactly that size once per person and disguise.
2. The rule with a guarantee (`Certificate.certify`) confirms the size the search proposes with 400 replays that were
   not used to choose it, and states the size only when their exact one-sided lower bound (Clopper-Pearson) reaches 95%.
   Otherwise it moves to the next size and confirms again. Confirmation number *s* uses the error `0.05 / 2^s`, so the
   chance that a stated size is caught less often than 95% stays below 5% over every step. The funded run states this
   certificate.

Both rules assume by default that the reader takes its readings at random. With `pick="least-marked"` the replays give
the reader the device's own plan: it takes first the readings whose marks carry the least information, `q log(2K + 1)`.
`scripts/boundaries.py` runs both rules, for both readers, on the development people (`results/dev/boundaries.json`).

The eight disguises of one copy are: as they are; units converted; two significant digits; last printed digit dropped;
uniform noise 1, 2, 3 and 4 times as wide as the moves. Two more pool copies: two holders average theirs, or take each
reading from one of theirs at random. `scripts/boundaries.py` adds pools of three, four and six copies, averaged or
written as the middle of their lowest and highest value.

## What the claim counts

The question and the certificate count readings in one way, defined here once.

- **Readings.** Marked readings: readings the tint moves, a median of 1,938 of the 3,092 measurements of a held-out
  person. Survey scores, oxygen saturation and readings whose move would be large next to their own size carry no move;
  decoy visits cover a reader that passes on visits.
- **From the copy.** A reading counts when the value written came from the copy. The reader may also write values it
  knows from elsewhere, the laboratory that measured them or a logged read. Those values carry no information about any
  copy's moves, so they name no copy, and the evidence from the readings that did come from the copy still counts.
- **Chosen by the reader.** The reader chooses which readings to pass on, at random or the least-marked first.
- **Change made by the reader.** The root mean square difference between what the reader writes and the true readings,
  over the readings of one output, in units of the person's own variation `s_c`, code by code. The limit of 0.5 applies
  to each output of each person; at 0.5 the readings are at the desirable limit of laboratory imprecision.
- **Pooled copies.** Holders who combine copies, up to three in the question: two in the preregistered run, two to six
  in `scripts/boundaries.py`. A pool is caught when at least one of its copies is named.
- **Seen by the device.** The device judges the outputs that reach it: its own answers and exports, its recorded
  outgoing requests, the exports of holders, a server's history, a file the person finds. Completeness is tested on that
  evidence, as an audit tests it on the evidence it samples.

## Washing

The strongest reader is trained on other people whose moves it knows and predicts the moves in a copy it never saw, from
the neighbours of each reading, the other readings of the visit, the same analyte measured another way the same day, and
the relations between readings (`adversaries/wash.py`). The score is the share of the variance of the moves it recovers.
For a reading that varies by `s` and a move of `s / 4`, the best possible estimate recovers `1/17 = 5.9%` when the rest
of the record tells nothing about that reading's own variation.

## Decoy visits

A decoy copies one of the person's own visits (the template) to a new day:

1. **Day.** Visits of one type recur on a lattice of gaps. A decoy of type *T* goes on a day that splits a gap of the
   person's *T* series into two of the person's own *T* gaps (a missed beat); short series use the population's typical
   gaps for *T* (`data/type-gaps.json`, from training people only). No real resource is dated on a decoy's day, in
   either order of day and month.
2. **Values.** The person's own series interpolated at the new day, plus one of the person's own residuals.
3. **Note.** Visit sections from the template; person sections from the latest real note before the day.
4. **Content.** No new diagnosis, drug, device or image. A decoy may repeat recurring findings and routine vaccines that
   the record already holds at least twice.
5. **Selection.** A realism model trained on earlier decoys of training people chooses among drafts.

Resource ids of a decoy carry a 32-bit tag in their last 64 bits, so the device recognises a decoy from its id alone and
nobody without *K* can. A reader that takes *m* of the *N* visits of a copy with *D* decoys is caught with probability
`1 - P(Hypergeometric(N, D, m) = 0)` (`stats.detect_uniform`).

**Which copies.** Copy *j* holds the base decoys and the groups of its Fano-plane codeword. Holders who compare copies and
strip what differs keep the AND of their codewords, which names every coalition of up to two (Trappe, Wu, Wang and Liu,
2003).

Decoys are the marker for words: they cover a reader that passes on visits and drops every number.

## The leak meter

When *x* of the *D* marked readings of a copy have surfaced, the share of the copy that surfaced is `x / D` with an exact
Clopper-Pearson interval, widened by Bonferroni over the number of planned looks (`stats.leaked_share`).

## Trained on me

A provider that trains a model on what it received memorises the recipient's trap token in proportion to how often it saw
it. The device ranks the true token's loss among 999 tokens that other keys would have drawn (`training.candidates` with
`exact`). Without training on the person the rank is uniform, so "rank 1 to 10" is a test with a 1% false-alarm rate by construction (exposure, Carlini and co-authors,
USENIX Security 2019).

## Integrity

The device restores a returned copy and compares it with the readings it recorded when it made the copy. A reading changed
by one unit of its last digit is found.
