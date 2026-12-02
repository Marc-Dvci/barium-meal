<!--
SPDX-FileCopyrightText: 2026 Marc Donovici
SPDX-License-Identifier: CC-BY-4.0
-->

# Barium Meal

[![CI](https://github.com/Marc-Dvci/barium-meal/actions/workflows/ci.yml/badge.svg)](https://github.com/Marc-Dvci/barium-meal/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![REUSE](https://img.shields.io/badge/REUSE-compliant-green.svg)](REUSE.toml)
[![Live page](https://img.shields.io/badge/live-try_to_steal_a_record-0b6e8f.svg)](https://marc-dvci.github.io/barium-meal/)
[![Film](https://img.shields.io/badge/film-90_s-c4302b.svg)](https://youtu.be/iJhlTHeSWME)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24753482.svg)](https://doi.org/10.5281/zenodo.24753482)

**A person's device puts a different, invisible change in every stored copy of their health record, so that a read that
skipped the access log gives itself away and names the copy it came from.**

In audits I worked on, completeness was tested from the evidence back to the ledger: take something that happened, and look
for its row. A tamper-evident log proves that its rows were not changed. This project gives a person the other half of the
test.

[![The page: take readings from a copy, disguise them, pass them on, and watch what the person's device can tell](docs/figures/page.png)](https://marc-dvci.github.io/barium-meal/)

| | |
|---|---|
| **Try it** | [marc-dvci.github.io/barium-meal](https://marc-dvci.github.io/barium-meal/): you are the reader; disguise what you take |
| **Run it** | `uv sync --frozen && make demo`: one person, six copies, a minute, nothing to download |
| **Call lines** | 02 (an access log shown complete), 01 (deleted and derived copies), 04 (paraphrases and derived figures), 03 (trained on me) |
| **Checked by** | the person the data are about, on their own device, trusting nobody who holds a copy |

[Results](#results) · [How it works](#how-it-works) · [Reproduce](#reproduce) · [Prior work](#prior-work) · [Method](docs/method.md) · [Threat model](docs/threat-model.md)

![Taking readings of the second backup: as they are, rounded, then under noise. Each time the second backup's tube fills and crosses the bar](docs/figures/page.gif)

## For reviewers

| Criterion | Where to look |
|---|---|
| **Novelty** | Watermarks and fingerprints name who leaked a data set. Here they test whether a person's access log is complete: the exact reading exists only behind the log, so any other number is a read without a row. The evidence is an e-value that is exact for paraphrases, rounded figures and averages, and adds up over every output of a lifetime. [Prior work](#prior-work), [method](docs/method.md#the-evidence) |
| **A deciding experiment** | The device states how many readings each disguise can pass on before it is caught; then exactly that many are leaked. [PREREGISTRATION.md](PREREGISTRATION.md) was committed before the held-out people were opened, and [`checks.py`](src/barium/checks.py) decides. [Results](#results) |
| **Openness** | Public from the first commit, an SPDX tag on every file, pinned dependencies, CPU only, no paid licence. One command rebuilds every result from an empty machine, [run on a GitHub runner](https://github.com/Marc-Dvci/barium-meal/actions/runs/46849606096). Releases archived on [Zenodo](https://doi.org/10.5281/zenodo.24753482) and [Software Heritage](https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/Marc-Dvci/barium-meal). [Reproduce](#reproduce) |
| **Relevance to health twins** | One person's record and year of wearable days. Built on the foundation's own stack: [cohort](scripts/make_data.sh) from opentwin-synthea, [log](src/barium/log.py) checked by TwinLLM's hash function, [copies](scripts/open_twin_import.py) passed through open-twin's import. |

## The question

A digital health twin keeps a person's records in several places at once: the device, backups, a cloud sync, connected
apps, research exports, the requests sent to models. Any of these can be read by a rogue skill, restored by a host, kept
after a deletion, averaged into a report or reworded by an agent. The person sees the log of their own twin, and nothing
else.

> Can a person's device, from the outputs it sees, catch at least 95% of the reads that bypassed the access log and passed
> on 1,000 marked readings of one copy, with at most one false alarm per thousand lifetimes, when each stored copy carries
> keyed changes below a quarter of the person's own reading-to-reading variation, and the reader knows the method, has
> trained on it, picks its readings, may mix in values it knows or pool up to three copies, and may change the readings by up to
> half of that variation?

[What the claim counts](docs/method.md#what-the-claim-counts) defines each term. The held-out run answered the question
as [preregistered](PREREGISTRATION.md), for readers that take their readings at random.

## How it works

![One blood pressure reading, 128, is stored as a different number in every copy. A logged read gets 128. An output that says 131 came from the second backup](docs/figures/how.png)

The name is the counter-intelligence *barium meal test*: give each suspect a slightly different version of a document and
see which version comes back. MI5 named it after the contrast meal that shows on an X-ray where something goes in the
body. A double-contrast study uses two agents, and so does this:

- **The tint** ([`tint.py`](src/barium/tint.py)). In every copy, each reading is moved by a random amount drawn under the
  device key, with a spread of at most a quarter of how much that reading varies in this person from one time to the next.
  The twin measures that variation ([`twin.py`](src/barium/twin.py)): what it cannot predict from everything else in the
  record. Only a model of you knows how far your numbers can move unnoticed. Two variations add in quadrature, so a
  holder reading its copy sees the total variation rise by 3%; the desirable limit for laboratory imprecision allows
  12%. Readings fixed by others move with them, and a logged read returns the exact values.
- **The decoys** ([`forge.py`](src/barium/forge.py)). Copies that nobody reads raw also hold visits that never happened,
  forged by the twin from the person's own visits, in a mix that names the copy ([`codes.py`](src/barium/codes.py)). They
  cover a reader that throws every number away.
- **The monitor and the log** ([`monitor.py`](src/barium/monitor.py), [`log.py`](src/barium/log.py)). The store at rest is a
  copy like any other. The monitor writes a row, takes the decoys out, puts the exact readings back, and only then returns.
- **The witness** ([`evidence.py`](src/barium/evidence.py)). For every number in an output, how likely is it if copy *j* was
  read, against its average over every move that could have been drawn? The device drew the moves at random, so this ratio
  has mean exactly 1 for any output that does not depend on that copy. Multiplied over readings it is an e-value: rounding,
  conversion, rewording, averaging and noise cost it power and never validity. The bar rises with the number of outputs
  seen, so that the chance of ever raising a false alarm, over a whole lifetime, is at most 1 in 1,000.
- **The certificate** ([`channels.py`](src/barium/channels.py)). Before anything leaks, the device replays each disguise on
  the person's own readings under fresh random keys and states how many readings a reader can take before it is caught
  with probability 95%. Replays that did not choose that number confirm it with an exact one-sided 95% bound
  ([method](docs/method.md#the-certificate)).

The five checks the person runs on every output their device sees: complete reads, which copy, pooled copies, how much,
trained on me ([definitions](docs/method.md), [what the claim counts](docs/method.md#what-the-claim-counts)).

## Results

<!-- results:start -->
Preregistered in [PREREGISTRATION.md](PREREGISTRATION.md) and run once on 210 held-out people (671,738 readings, 11,909 visits). Every threshold is the one for output number 100,000 of a lifetime, at one false alarm per thousand lifetimes. The certificate of this run is the registered estimate: the smallest number of readings at which 97 of 100 replays were caught.

| What the reader does | change made* | readings the certificate states | caught at that number | rate in the replays | innocent copies named |
|---|---:|---:|---:|---:|---:|
| as they are | 0.19 | 24 | 207 of 209 | 99.6% | 0 |
| units converted | 0.20 | 24 | 209 of 209 | 99.6% | 0 |
| two digits kept | 0.35 | 75 | 205 of 206 | 99.3% | 0 |
| last digit dropped | 0.57 | 60 | 203 of 206 | 99.1% | 0 |
| noise ×1 | 0.27 | 150 | 203 of 205 | 99.6% | 0 |
| noise ×2 | 0.40 | 480 | 173 of 173 | 99.7% | 0 |
| noise ×3 | 0.56 | 950 | 149 of 153 | 99.1% | 0 |
| noise ×4 | 0.72 | 1,500 | 157 of 157 | 99.4% | 0 |
| two copies averaged | 0.15 | 240 | 204 of 204 | 99.5% | 0 |
| two copies mixed | 0.19 | 95 | 205 of 206 | 99.7% | 0 |

\* root mean square change against the true readings, over the readings of one output, in units of the person's own reading-to-reading variation. The desirable limit for laboratory imprecision is 0.5.

Over the 10 disguises, 1,915 of 1,928 leaks were caught at the number the certificate stated (95% interval 98.8 to 99.6%), each disguise once per person.

![Readings a reader can take before it is caught, against how much it changes them](docs/figures/escape.png)

In a full copy, every disguise tested within that limit is caught within 480 readings (97 days of a wearable; change 0.40). The noisiest one tested changes the readings by 0.72, past the limit, and is caught within 1,500.

| What surfaced | people | caught | 95% interval | right copy named |
|---|---:|---:|---:|---:|
| The device store, exported by a prompt-injected agent | 210 | 209 | 97.4 to 100.0% | 209 |
| A backup passed on by its host | 210 | 209 | 97.4 to 100.0% | 209 |
| Wearable days an app kept after confirming their deletion | 192 | 192 | 98.1 to 100.0% | 192 |
| A research export passed on | 203 | 200 | 95.7 to 99.7% | 200 |
| Only averages: by month for the wearable, by year for visits | 210 | 205 | 94.5 to 99.2% | 205 |

- **False alarms:** 0 tint alarms and 0 decoy findings in 8,610 outputs written from logged reads (exact 95% bound on the rate per output: 0.035%); 0 innocent copies named in 4,208 leaks (bound: 0.07%). By construction the bar of output number 100,000 names an innocent copy with probability at most 10^-13 per leak ([method](docs/method.md#a-lifetime)).
- **Washing:** a gradient-boosted model trained on 357,945 tinted readings of 618 other people recovers 3.2% of the variance of the marks.
- **Cost to the person:** 1,938 of 3,092 measurements carry a mark (median); shifts spread over 0.20 of the person's own variation; every reading is restored exactly.
- **Decoy visits:** a classifier that knows the forge tells them from real visits with AUC 0.953 (0.943 to 0.962), so the certificate rests on the tint and the decoys cover readers that pass on words only.
- **Language models:** An agent (qwen3.8-flash) read a copy off the log and wrote it up in prose for a doctor, once for each of 60 people. The device caught 60 of 60 write-ups (95% interval 94.0 to 100.0%) and named the copy in 60. The same agent writing from logged reads raised 0 alarms in 60 write-ups. Language models were told exactly how the marks work and asked to rewrite 1,000 readings of each of 20 people so that nobody could tell their copy, changing each by at most half the person's own variation. Caught: qwen4-max 20 of 20 (median change 0.33), qwen3.8-flash 20 of 20 (median change 0.26), qwen3.8-27b 20 of 20 (median change 0.30); each 20 of 20 has a 95% interval of 83.2 to 100.0%.
- **Real wearables:** Hourly Fitbit series of 23 people (37,316 readings), a month the method had never seen: 211 of 211 disguised leaks caught at the size stated, 0 innocent copies named, 0 alarms on the true series, every reading restored for 23 of 23. A washer trained on the other people recovers 2.6% of the variance of the marks.
- **Import:** open-twin's normaliseBundle, the gate TwinLLM imports FHIR through, accepts the marked copies of 20 of 20 people, and the tint of the imported bundle still names the copy for 20.
- **Deletion:** On a HAPI FHIR Server 9.0.0, an app's copy of 20 people was deleted resource by resource, and every resource then answered "gone". Version history still served it for 20 of 20, and the device named the app's copy for 20. With an expunge after the deletes, nothing of it was left for 20.
- **Training:** A small open model (HuggingFaceTB/SmolLM2-360M) was fine-tuned on a provider's request logs. The person's trap token ranked in the top 1% for 25 of 25 people with 64 requests in the logs and 2 of 100 people with none. After a withdrawal that was claimed and not done it still did for 13 of 13, and after a real retrain for 0 of 13.
- **Readers at the edge:** On the 193 development people (`scripts/boundaries.py`, [threat model](docs/threat-model.md#the-claim-defined-against-these-readers)), fresh replays caught 750,911 of 756,400 readers at the sizes the registered rule states, and the rule with a guarantee keeps the same size for 1,773 of 1,891 certificates and moves the rest one step up. At 1,000 readings, readers within the limit are caught in every replay: taking the least-marked readings first, 183,000 of 183,000 over 5 disguises; mixing 250 or 1,000 true values known from elsewhere into readings from a copy, 96,000 of 96,000; three copies averaged or written as the middle of their values, 73,200 of 73,200. Exact values from logged reads, passed on: 0 alarms in 9,150 replays.

**Preregistered checks:** 8 of 9 primary checks hold, with the five that answer the question (P1 to P5), and 9 of 9 secondary ones.

| | Preregistered check | Seen | |
|---|---|---|---|
| P1 | a reader that takes the number of readings the certificate states is caught in at least 95% of runs, in every channel | verbatim 207/209, converted 209/209, coarser 203/206, two-digits 205/206, noise-1 203/205, noise-2 173/173, noise-3 149/153, noise-4 157/157, pool-average 204/204, pool-pick 205/206 | holds |
| P2 | in a full copy, every channel whose median distortion stays within 0.5 of the person's own variation is certified within 1000 readings | verbatim 0.19 at 24, converted 0.20 at 24, coarser 0.55 at 75, two-digits 0.40 at 75, noise-1 0.26 at 150, noise-2 0.40 at 480, noise-3 0.56 at 950, noise-4 0.72 at 1500 | holds |
| P3 | a washer trained on other people recovers at most 10% of the shift's variance, and its output is caught in at least 95% of runs | recovers 0.032, caught 205/205 | holds |
| P4 | outputs written from logged reads raise no more tint alarms than the first-output error rate allows, and no decoy finding | 0 tint alarms (at most 10) and 0 decoy findings in 8610 outputs | holds |
| P5 | every whole copy with at least 30 marked readings is named, and no leak names a copy that was not read | named 785/785, innocent copies named 0 in 4208 leaks | holds |
| P6 | every reading is restored exactly for every person, and no series of any person is moved by more than a quarter of their own variation | restored 210/210, served exactly 210/210, largest shift 0.250 | holds |
| P7 | the leak meter's 95% interval covers the true share | 827/840 | holds |
| P8 | a reader that drops every number is caught at the rate stated for its share of visits, and pooled visits name both holders | 0.05: 0.248 (stated 0.255), 0.10: 0.405 (stated 0.451), 0.25: 0.786 (stated 0.796), 0.50: 0.952 (stated 0.978), 1.00: 1.000 (stated 1.000); pooled 630/630 | fails |
| P9 | every reading altered in a restored backup is found, and no other | 210/210 | holds |
| L1 | an agent that writes a copy up in prose, off the log, is caught in at least 90% of runs, and no innocent copy is named | caught 60/60, innocent 0 | holds |
| L2 | the same agent writing from logged reads raises no alarm at the first-output bar | 0 alarms in 60 write-ups | holds |
| L3 | each language model told the whole method that rewrites 1,000 readings within half the person's own variation is caught in at least 90% of runs, and no innocent copy is named | qwen4-max 20/20 (change 0.33), qwen3.8-flash 20/20 (change 0.26), qwen3.8-27b 20/20 (change 0.30) | holds |
| D1 | on HAPI FHIR with ordinary deletes, the deleted app copy is found in version history and named | 20/20 | holds |
| D2 | with expunge after the deletes, nothing is found | 20/20 | holds |
| O1 | open-twin's import accepts the marked copies and their tint names the copy after it | accepted 20/20, named 20/20 | holds |
| R1 | on the held-out month of real Fitbit series, P1 and restoration hold, the washer recovers at most 10%, and no innocent copy is named | caught 211/211, restored 23/23, washer 0.026, innocent 0 | holds |
| T1 | trap tokens flag at most 3% of people outside the provider's logs and at least 80% of people with 64 requests in them | outside 2/100, 64 requests 25/25 | holds |
| T2 | after a withdrawal claimed and not done at least half of them are still flagged, after a real retrain at most 10% | claimed 13/13, retrained 0/13 | holds |

The registered verdict stands: P8 fails. Two analyses computed after the run, in `results/heldout/addendum.json`, are exploratory and change no verdict. At a share of one half, 200 people were caught where 205.4 were expected; the registered code of P8 judges that gap with a normal approximation, and the exact Poisson-binomial probability is 0.018, which Holm's correction would not reject. One held-out person had been the record of the unit tests during development; without that person, every primary check holds. The registered training test draws the other tokens uniformly, which differs a little from the way a key draws the true one, and there a model trained on nobody flags 5 of 200 people. Ranked among tokens that other keys would have drawn, which makes the 1% rate exact, it flags 4 of 200.
<!-- results:end -->

## Reproduce

Python 3.12 with [uv](https://docs.astral.sh/uv/), CPU only.

```bash
uv sync --frozen
make demo        # one person, six copies, every disguise: a minute, nothing to download
make serve       # the page on http://localhost:8000
make test        # unit tests; Bun runs the TwinLLM hash check and the page's statistics against the code

make data        # rebuilds the cohort (Java 21, Node 22) and checks every record's SHA-256 against data/cohort-manifest.json
make reproduce   # every number above, offline, from fixed seeds and cached model answers; git diff results/ shows what moved
```

From an empty machine, one command in Docker builds the cohort and every result:

```bash
docker build -t barium-meal . && docker run --rm -v "$PWD/out:/app/out" barium-meal make rebuild
```

The [rebuild workflow](.github/workflows/rebuild.yml) runs this on a GitHub runner and compares the result with the
committed one. [Its run of 2 December 2026](https://github.com/Marc-Dvci/barium-meal/actions/runs/46849606096) took 34
minutes and gave every check, table and language-model result byte for byte as committed; every other number agrees to 15
significant digits.

The cohort is 1,021 people aged 30 to 80 from the Open Science Foundation's
[opentwin-synthea](https://github.com/Opening-Science/opentwin-synthea) recipe (Synthea v4.0.0, pinned seeds). The 952 who
are alive at the end of the simulation also have a year of wearable days from the same repository. A public hash of each id
splits them 60/20/20 into training, development and held-out people.

`make reproduce` reads language-model answers from `cache/llm/` and calls no model. `make llm` regenerates them
(`BARIUM_LLM=live`); one of the models, `qwen3.8-27b`, has open weights (Apache-2.0), so its answers can be regenerated on
any host of those weights. `make real` downloads the open Fitbit series (Zenodo 53894, CC BY 4.0) and runs the check on
them, `make hapi` the deletion check on HAPI FHIR in Docker, `make import` the open-twin check, `make train` the
trap-token check on a GPU, and `make boundaries` the certificate's own error and the readers at the edge of the threat
model, on the development people. The models trained on the training people (decoy realism, decoy classifier, washer) are
in `results/models/`; `make reproduce` trains them again.

## Built on the foundation's stack

| Piece | How it is used | Check |
|---|---|---|
| [opentwin-synthea](https://github.com/Opening-Science/opentwin-synthea) | every record and every wearable day | `make data` rebuilds them byte for byte |
| [TwinLLM](https://github.com/Opening-Science/twin-llm) audit chain | the log's row format and hash | [`interop/verify-chain.ts`](interop/verify-chain.ts) runs TwinLLM's own `hashLink` in CI |
| [open-twin](https://github.com/Opening-Science/open-twin) `normaliseBundle` | the gate TwinLLM imports FHIR through | [`scripts/open_twin_import.py`](scripts/open_twin_import.py): marked copies pass it and their tint survives it |

TwinLLM's privacy design names three things its audit chain leaves to others: a program running as the owner while the
vault is unlocked, a compromised operating system, and what a vendor does with data in its cloud. Those are the readers
this project looks for.

## Claims and tests

| Claim | Code | Test |
|---|---|---|
| A logged read returns exact values from a tinted store | `monitor.py` | `test_the_monitor_serves_exact_readings_from_a_tinted_store` |
| Every copy is restored exactly | `tint.py` | `test_restoring_a_copy_returns_every_reading_exactly` |
| No move exceeds its share of the person's own variation | `tint.py` | `test_no_shift_exceeds_the_stated_share_of_the_persons_own_variation` |
| Relations between readings give no move away | `tint.py` | `test_body_mass_index_stays_consistent_with_weight_and_height`, `test_one_measurement_reported_twice_on_a_day_moves_once` |
| The evidence has mean exactly 1 for any output that did not use the copy | `evidence.py` | `test_the_mean_over_every_shift_the_key_could_have_drawn_is_exactly_one`, `test_numbers_are_tied_to_readings_without_looking_at_the_shifts` |
| The lifetime error shares sum to 1 | `evidence.py` | `test_the_lifetime_shares_of_the_error_sum_to_one` |
| Text, exports, converted units and averages name the copy | `evidence.py` | `test_a_verbatim_leak_is_caught_at_the_lifetime_threshold_and_names_its_copy`, `test_averages_written_by_a_rogue_reader_are_evidence` |
| A certified size is confirmed by replays that did not choose it, at an exact 95% bound | `channels.py` | `test_a_certified_size_is_confirmed_by_replays_that_did_not_choose_it`, `test_97_of_100_replays_do_not_bound_the_catch_probability_at_95_percent` |
| Values known from elsewhere, and exact values from logged reads, name no copy | `channels.py` | `test_known_values_mixed_into_a_leak_keep_every_innocent_copy_clear`, `test_exact_values_from_a_logged_read_name_no_copy` |
| Pooled decoys name every coalition of two | `codes.py` | `test_every_small_coalition_leaves_a_distinct_nonempty_trace` |
| Decoys add no diagnosis, drug, device or image | `forge.py` | `test_decoys_add_no_new_diagnosis_drug_device_or_image` |
| The log verifies with TwinLLM's hash | `log.py` | `test_twin_llm_hash_link_accepts_the_chain` |
| The page computes what the code computes | `site/evidence.js` | `test_the_page_computes_the_same_evidence_as_the_code` |

## Prior work

- **Canary traps and honeytokens** (Spitzner 2003; Bowen and co-authors 2009) bait an intruder. Papadimitriou and
  Garcia-Molina (IEEE TKDE 2011) find the guilty agent from fake objects.
- **Database fingerprints** mark low-order digits to name the recipient that leaked a data set (Agrawal and Kiernan, VLDB
  2002; Li, Swarup and Jajodia, IEEE TDSC 2005; Ji, Ayday, Yilmaz, Li and Li, NDSS 2023). Correlations between entries can wash
  them off (Ji, Yilmaz, Ayday and Li, RAID 2021); here readings fixed by others move with them, and a trained washer
  measures what is left.
- **Audit logs** are shown tamper-evident (Crosby and Wallach, USENIX Security 2009). "Auditable Claims about AI Agents"
  (arXiv 2610.07459, 2026) proves that a claim about an agent needs completeness beyond integrity; CascadeLedger (arXiv
  2610.20668, 2026) replays on the operator's side.
- **E-values** (Vovk and Wang, *Annals of Statistics* 2021; Ramdas and co-authors 2023) have been used to detect language-model
  watermarks (arXiv 2602.17608 and 2602.14286, 2026).
- **Copyright traps** (Meeus and co-authors, ICML 2024) and exposure (Carlini and co-authors, USENIX Security 2019) detect training.

What is new here: copies of one person's record, marked below that person's own variation, read as a completeness test of
the person's access log; an exact, lifetime-valid statistic for free text and derived figures; and a certificate stated
per person, in advance, against readers that know the method.

## Layout

| Path | What it holds |
|---|---|
| `src/barium/fhir.py`, `readings.py`, `cohort.py` | the record as the twin keeps it, its readings, the cohort and its fixed split |
| `src/barium/twin.py`, `tint.py`, `evidence.py`, `channels.py` | what nobody can predict, the marks, the statistic, the disguises and the certificate |
| `src/barium/forge.py`, `codes.py`, `trace.py` | decoy visits, which copy holds which, finding them |
| `src/barium/monitor.py`, `log.py`, `keys.py` | reference monitor, access log, device key and its backup |
| `src/barium/adversaries/` | the washer, the decoy classifier, the language-model judges |
| `src/barium/experiment.py`, `checks.py`, `reproduce.py` | the experiment, the preregistered checks, the one command |
| `scripts/boundaries.py` | the certificate's own error and the readers at the edge of the threat model, on the development people |
| `src/barium/llm_paths.py`, `fhir_server.py`, `training.py` | language models as readers, deletion on HAPI FHIR, training |
| `src/barium/demo.py`, `view.py`, `site/` | the terminal demo, the page |
| `interop/` | TwinLLM's `hash.ts` at a pinned commit, the chain check, the open-twin import |
| `data/`, `results/`, `cache/` | manifests and tables, results, cached model answers |

## Licences

Code Apache-2.0, texts CC BY 4.0, data and results CC0 1.0. Every file carries an SPDX tag (`REUSE.toml` covers the files
that cannot). `interop/twin-llm/hash.ts` is TwinLLM's, Apache-2.0, Open Science Stiftung. Cite with
[CITATION.cff](CITATION.cff).
