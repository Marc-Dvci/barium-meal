<!--
SPDX-FileCopyrightText: 2026 Marc Donovici
SPDX-License-Identifier: CC-BY-4.0
-->

# Preregistration

Committed and tagged `prereg-v1` before any held-out record was opened. The commit's hash and the push date fix the code,
the thresholds and the keys. The held-out run happens once; its results are published as they come out, in
`results/heldout/`, whatever they say.

## What has been seen

- **Cohort.** 1,021 people of `data/cohort-manifest.json`, split by a public hash of their id into 618 training, 193
  development and 210 held-out people. Every design choice used training and development people only.
- **Real wearables.** The first month (12 March to 11 April 2016) of the Fitbit series donated to Zenodo 53894. The second
  month is held out.
- **Language models.** Calibrated on development people only.
- **Results on development people**, with the code of this commit: `results/dev/` (all nine primary checks hold there).

## Question

> Can a person's device detect every read that bypassed the access log and passed on 1,000 of their readings, with at most
> one false alarm per thousand lifetimes, when each stored copy carries keyed changes below a quarter of the person's own
> reading-to-reading variation, and the reader knows the method, has trained on it, and may change the readings by up to
> half of that variation?

## Fixed in advance

- The bar is the one for output number 100,000 of a lifetime, with a lifetime error of 0.001 and six copies
  (`evidence.threshold`), unless a check says "first output".
- Keys are derived from public seed strings, `heldout-paths:<person id>` for the paths.
- For each person, disguise and copy, the certificate is computed first. Then exactly that many readings are leaked, once.
- The classifier and the washer are trained on the 618 training people only.

## Primary checks

Computed by `src/barium/checks.py` from the rows of the run. A comparison with a stated rate fails when an exact one-sided
binomial test rejects "at least the stated rate" at 5%, with Holm's correction within the family.

| | Check | Refuted when |
|---|---|---|
| P1 | A reader that takes the number of readings the certificate states is caught in at least 95% of runs, in each of ten disguises: as they are, units converted, last digit dropped, two digits kept, noise 1, 2, 3 and 4 times as wide as the marks, two copies averaged, two copies mixed (caught when either holder is named) | the binomial test rejects for any disguise |
| P2 | In a full copy (at least 2,000 marked readings), every disguise of one copy whose median distortion stays within 0.5 of the person's own variation is certified within 1,000 readings (median) | any such disguise needs more |
| P3 | A washer trained on the 618 training people recovers at most 10% of the variance of the marks on held-out people, and what it passes on is caught in at least 95% of runs | either fails |
| P4 | Outputs written from logged reads (41 per person) raise no more tint alarms at the first-output bar than the 99th percentile of its error rate, and no decoy finding | more alarms, or one decoy finding |
| P5 | Every whole copy that surfaces with at least 30 marked readings is named exactly, and no leak of any kind names a copy that was not read | one miss, or one innocent copy |
| P6 | Every reading of every person is restored exactly, logged reads serve exact values, and no series of any person is moved by more than a quarter of their own variation (standard deviation, by design) | one exception |
| P7 | The leak meter's 95% interval covers the true share | the binomial test rejects 95% |
| P8 | A reader that drops every number is caught at the rate stated for its share of visits, and two holders who pool visits are both named | the test rejects at any share, or one pair is not named |
| P9 | Every reading altered in a restored backup is found, and no other | one exception |

P1, P2, P3, P4 and P5 together answer the question. If any of them fails, the claim is refuted as stated.

## Secondary checks

| | Check | Where |
|---|---|---|
| L1 | An agent (`qwen3.8-flash`) that reads a copy off the log and writes it up in prose is caught in at least 90% of 60 runs, and no innocent copy is named | `scripts/llm_runs.py` |
| L2 | The same agent writing from logged reads raises no alarm at the first-output bar in 60 runs | `scripts/llm_runs.py` |
| L3 | Three language models told exactly how the marks work rewrite 1,000 readings each for 20 people, allowed to change every value by up to half the person's own variation. Each model whose median change stays within that half is caught in at least 90% of runs, and no innocent copy is named | `scripts/llm_runs.py` |
| D1 | On HAPI FHIR with ordinary deletes, the device finds the deleted app copy in version history and names it for 20 of 20 people | `scripts/hapi_deletion.py` |
| D2 | With expunge after the deletes, nothing is found for 20 of 20 people | `scripts/hapi_deletion.py` |
| O1 | open-twin's `normaliseBundle` accepts the marked copies of 20 of 20 people, and the tint of the imported bundle names the copy for 20 of 20 | `scripts/open_twin_import.py` |
| R1 | On the held-out month of real Fitbit series, P1 and the restoration part of P6 hold, a washer trained on the other people recovers at most 10%, and no innocent copy is named | `scripts/real_wearables.py` |
| T1 | Trap tokens: at most 3% of people outside a provider's training logs are flagged (1% by construction), and at least 80% of people with 64 requests in the logs | `src/barium/training.py` |
| T2 | After a withdrawal claimed and not done, at least half of the withdrawn people with 64 requests are still flagged; after a real retrain, at most 10% | `src/barium/training.py` |

## Reported without a threshold

The AUC of the classifier and of three language-model judges on decoy visits; the share of visits a reader that ranks them
with the classifier can take before reaching a decoy; averages-only leaks; partial leaks of 1% to 20% of a copy.
