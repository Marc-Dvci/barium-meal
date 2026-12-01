<!--
SPDX-FileCopyrightText: 2026 Marc Donovici
SPDX-License-Identifier: CC-BY-4.0
-->

# Barium Meal

[![CI](https://github.com/Marc-Dvci/barium-meal/actions/workflows/ci.yml/badge.svg)](https://github.com/Marc-Dvci/barium-meal/actions/workflows/ci.yml)
[![Licence: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue.svg)](LICENSE)
[![REUSE](https://img.shields.io/badge/REUSE-compliant-green.svg)](REUSE.toml)
[![Live page](https://img.shields.io/badge/live-try_to_steal_a_record-0b6e8f.svg)](https://marc-dvci.github.io/barium-meal/)

**A person's device puts a different, invisible change in every stored copy of their health record, so that a read that
skipped the access log gives itself away and names the copy it came from.**

In audits I worked on, completeness was never tested from the ledger. It was tested from the evidence back to the ledger:
take something that happened, and look for its row. A tamper-evident log proves that its rows were not changed. This
project gives a person the other half of the test.

[![The page: take readings from a copy, disguise them, pass them on, and watch what the person's device can tell](docs/figures/page.png)](https://marc-dvci.github.io/barium-meal/)

| | |
|---|---|
| **Try it** | [marc-dvci.github.io/barium-meal](https://marc-dvci.github.io/barium-meal/): you are the reader; disguise what you take |
| **Run it** | `uv sync --frozen && make demo`: one person, six copies, a minute, nothing to download |
| **Call lines** | 02 (an access log shown complete), 01 (deleted and derived copies), 04 (paraphrases and derived figures), 03 (trained on me) |
| **Checked by** | the person the data are about, on their own device, trusting nobody who holds a copy |

[Results](#results) · [How it works](#how-it-works) · [Reproduce](#reproduce) · [Prior work](#prior-work) · [Method](docs/method.md) · [Threat model](docs/threat-model.md)

## For reviewers

| Criterion | Where to look |
|---|---|
| **Novelty** | Watermarks and fingerprints name who leaked a data set. Here they test whether a person's access log is complete: the exact reading exists only behind the log, so any other number is a read without a row. The evidence is an e-value that is exact for paraphrases, rounded figures and averages, and adds up over every output of a lifetime. [Prior work](#prior-work), [method](docs/method.md#the-evidence) |
| **A deciding experiment** | The device states how many readings each disguise can pass on before it is caught; then exactly that many are leaked. [PREREGISTRATION.md](PREREGISTRATION.md) was committed before the held-out people were opened, and [`checks.py`](src/barium/checks.py) decides. [Results](#results) |
| **Openness** | Public from the first commit, an SPDX tag on every file, pinned dependencies, CPU only, no paid licence. [Reproduce](#reproduce) |
| **Relevance to health twins** | One person's record and year of wearable days. Built on the foundation's own stack: [cohort](scripts/make_data.sh) from opentwin-synthea, [log](src/barium/log.py) checked by TwinLLM's hash function, [copies](scripts/open_twin_import.py) passed through open-twin's import. |

## The question

A digital health twin keeps a person's records in several places at once: the device, backups, a cloud sync, connected
apps, research exports, the requests sent to models. Any of these can be read by a rogue skill, restored by a host, kept
after a deletion, averaged into a report or reworded by an agent. The person sees the log of their own twin, and nothing
else.

> Can a person's device detect every read that bypassed the access log and passed on 1,000 of their readings, with at most
> one false alarm per thousand lifetimes, when each stored copy carries keyed changes below a quarter of the person's own
> reading-to-reading variation, and the reader knows the method, has trained on it, and may change the readings by up to
> half of that variation?

## How it works

![One blood pressure reading, 128, is stored as a different number in every copy. A logged read gets 128. An output that says 131 came from the second backup](docs/figures/how.png)

The name is the counter-intelligence *barium meal test*: give each suspect a slightly different version of a document and
see which version comes back. MI5 named it after the contrast meal that shows on an X-ray where something goes in the
body. A double-contrast study uses two agents, and so does this:

- **The tint** ([`tint.py`](src/barium/tint.py)). In every copy, each reading is moved by a random amount drawn under the
  device key, with a spread of at most a quarter of how much that reading varies in this person from one time to the next.
  The twin measures that variation; only a model of you knows how far your numbers can move unnoticed. The total variation
  rises by 3%; the desirable limit for laboratory imprecision allows 12%. Readings fixed by others move with them.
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
  the person's own readings under fresh random keys and states how many readings a reader can take.

The five checks the person runs: complete reads, which copy, pooled copies, how much, trained on me
([definitions](docs/method.md)).

## Results

<!-- results:start -->
Preregistered in [PREREGISTRATION.md](PREREGISTRATION.md) and run once on 10 held-out people (37,169 readings, 937 visits). Every threshold is the one for output number 100,000 of a lifetime, at one false alarm per thousand lifetimes.

| What the reader does | change made* | readings the certificate states | caught at that number | rate stated | innocent copies named |
|---|---:|---:|---:|---:|---:|
| as they are | 0.20 | 24 | 9 of 10 | 99.0% | 0 |
| units converted | 0.18 | 30 | 10 of 10 | 99.0% | 0 |
| two digits kept | 0.36 | 75 | 9 of 10 | 99.9% | 0 |
| last digit dropped | 0.49 | 85 | 10 of 10 | 97.7% | 0 |
| noise ×1 | 0.24 | 150 | 10 of 10 | 98.7% | 0 |
| noise ×2 | 0.34 | 380 | 10 of 10 | 98.4% | 0 |
| noise ×3 | 0.48 | 750 | 8 of 8 | 97.5% | 0 |
| noise ×4 | 0.61 | 1,200 | 8 of 8 | 96.8% | 0 |
| two copies averaged | 0.14 | 240 | 10 of 10 | 99.6% | 0 |
| two copies mixed | 0.18 | 120 | 10 of 10 | 98.9% | 0 |

\* root mean square change against the true readings, in units of the person's own reading-to-reading variation. The desirable limit for laboratory imprecision is 0.5.

![Readings a reader can take before it is caught, against how much it changes them](docs/figures/escape.png)

In a full copy, a reader that changes the readings by 0.48 of the person's own variation, just inside that limit, is caught within 750 readings: four months of a wearable.

| What surfaced | people | caught | 95% interval | right copy named |
|---|---:|---:|---:|---:|
| The device store, exported by a prompt-injected agent | 10 | 10 | 69.2 to 100.0% | 10 |
| A backup passed on by its host | 10 | 10 | 69.2 to 100.0% | 10 |
| Wearable days an app kept after confirming their deletion | 10 | 10 | 69.2 to 100.0% | 10 |
| A research export passed on | 10 | 9 | 55.5 to 99.7% | 9 |
| Only averages: by month for the wearable, by year for visits | 10 | 10 | 69.2 to 100.0% | 10 |

- **False alarms:** 0 tint alarms and 0 decoy findings in 410 outputs written from logged reads; 0 innocent copies named in 206 leaks.
- **Washing:** a gradient-boosted model trained on 25,218 tinted readings of 30 other people recovers -1.4% of the variance of the marks.
- **Cost to the person:** 2,649 of 3,086 measurements carry a mark (median); shifts spread over 0.18 of the person's own variation; every reading is restored exactly.
- **Decoy visits:** a classifier that knows the forge tells them from real visits with AUC 0.830 (0.724 to 0.946), so the certificate rests on the tint and the decoys cover readers that pass on words only.

| | Preregistered check | Seen | |
|---|---|---|---|
| P1 | a reader that takes the number of readings the certificate states is caught in at least 95% of runs, in every channel | verbatim 9/10, converted 10/10, coarser 10/10, two-digits 9/10, noise-1 10/10, noise-2 10/10, noise-3 8/8, noise-4 8/8, pool-average 10/10, pool-pick 10/10 | holds |
| P2 | in a full copy, every channel whose median distortion stays within 0.5 of the person's own variation is certified within 1000 readings | verbatim 0.18 at 24, converted 0.19 at 27, coarser 0.48 at 75, two-digits 0.36 at 75, noise-1 0.24 at 150, noise-2 0.34 at 380, noise-3 0.48 at 750, noise-4 0.61 at 1200 | holds |
| P3 | a washer trained on other people recovers at most 10% of the shift's variance, and its output is caught in at least 95% of runs | recovers -0.014, caught 10/10 | holds |
| P4 | outputs written from logged reads raise no more tint alarms than the first-output error rate allows, and no decoy finding | 0 tint alarms (at most 2) and 0 decoy findings in 410 outputs | holds |
| P5 | every whole copy with at least 30 marked readings is named, and no leak names a copy that was not read | named 38/38, innocent copies named 0 in 206 leaks | holds |
| P6 | every reading is restored exactly for every person, and no person's shifts exceed a quarter of their own variation | restored 10/10, served exactly 10/10, largest shift 0.195 | holds |
| P7 | the leak meter's 95% interval covers the true share | 32/40 | fails |
| P8 | a reader that drops every number is caught at the rate stated for its share of visits, and pooled visits name both holders | 0.05: 0.200 (stated 0.291), 0.10: 0.100 (stated 0.485), 0.25: 0.600 (stated 0.816), 0.50: 1.000 (stated 0.980), 1.00: 1.000 (stated 1.000); pooled 30/30 | fails |
| P9 | every reading altered in a restored backup is found, and no other | 10/10 | holds |
<!-- results:end -->

## Reproduce

Python 3.12 with [uv](https://docs.astral.sh/uv/), CPU only.

```bash
uv sync --frozen
make demo        # one person, six copies, every disguise: a minute, nothing to download
make serve       # the page on http://localhost:8000
make test        # unit tests; Bun runs the TwinLLM hash check and the page's statistics against the code

make data        # rebuilds the cohort (Java 21, Node 22) and checks every record's SHA-256 against data/cohort-manifest.json
make reproduce   # every number above, offline, from fixed seeds and cached model answers
```

The cohort is 1,000 people aged 30 to 80 from the Open Science Foundation's
[opentwin-synthea](https://github.com/Opening-Science/opentwin-synthea) recipe (Synthea v4.0.0, pinned seeds) with a year
of wearable days each from the same repository. A public hash of each id splits them 60/20/20 into training, development
and held-out people.

`make reproduce` reads language-model answers from `cache/llm/` and calls no model. `make llm` regenerates them
(`BARIUM_LLM=live`); one of the models, `qwen3.8-27b`, has open weights (Apache-2.0), so its answers can be regenerated on
any host of those weights. `make hapi` runs the deletion check on HAPI FHIR in Docker, `make import` the open-twin check,
and `make train` the trap-token check on a GPU.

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
| The evidence has mean 1 for any output that did not use the copy | `evidence.py` | `test_the_mean_e_value_over_random_keys_is_one_for_an_output_that_does_not_use_the_copy` |
| The lifetime error shares sum to 1 | `evidence.py` | `test_the_lifetime_shares_of_the_error_sum_to_one` |
| Text, exports, converted units and averages name the copy | `evidence.py` | `test_a_verbatim_leak_is_caught_at_the_lifetime_threshold_and_names_its_copy`, `test_averages_written_by_a_rogue_reader_are_evidence` |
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
| `src/barium/tint.py`, `evidence.py`, `channels.py` | the marks, the statistic, the disguises and the certificate |
| `src/barium/forge.py`, `codes.py`, `trace.py` | decoy visits, which copy holds which, finding them |
| `src/barium/monitor.py`, `log.py`, `keys.py` | reference monitor, access log, device key and its backup |
| `src/barium/adversaries/` | the washer, the decoy classifier, the language-model judges |
| `src/barium/experiment.py`, `checks.py`, `reproduce.py` | the experiment, the preregistered checks, the one command |
| `src/barium/llm_paths.py`, `fhir_server.py`, `training.py` | language models as readers, deletion on HAPI FHIR, training |
| `src/barium/demo.py`, `view.py`, `site/` | the terminal demo, the page |
| `interop/` | TwinLLM's `hash.ts` at a pinned commit, the chain check, the open-twin import |
| `data/`, `results/`, `cache/` | manifests and tables, results, cached model answers |

## Licences

Code Apache-2.0, texts CC BY 4.0, data and results CC0 1.0. Every file carries an SPDX tag (`REUSE.toml` covers the files
that cannot). `interop/twin-llm/hash.ts` is TwinLLM's, Apache-2.0, Open Science Stiftung. Cite with
[CITATION.cff](CITATION.cff).
