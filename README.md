# llm-regress · Regression tests for LLM apps, with a judge you can trust

[![ci](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B%20%C2%B7%20tested%203.12-3776AB)
![pytest](https://img.shields.io/badge/pytest-plugin-0A9EDC)
![providers](https://img.shields.io/badge/providers-any%20LiteLLM%20model%20%C2%B7%20default%20Gemma%204-6E56CF)
![tests](https://img.shields.io/badge/tests-43%20pytest-green)
![judge](https://img.shields.io/badge/judge%20kappa-0.95%20vs%20human%20labels-green)
![caught](https://img.shields.io/badge/failures%20caught-20%2F20-green)

A pytest plugin for testing LLM features, built around one question that most "LLM as a
judge" setups never ask: **how often does the judge agree with a person?**

Testing an LLM feature runs into two problems ordinary test tools do not have. The output is
never the same twice, so `assert output == expected` is useless and snapshot tests break on
every rewording. And the usual fix, letting another model judge the output, only moves the
problem: a judge is a **test oracle**, and an oracle nobody has checked turns a green suite
into a guess. llm-regress handles both:

- **Three layers of tests, cheapest first.** Deterministic checks (free), rubrics judged by a
  model (the properties no regex can see), and snapshots compared by meaning, not by text.
- **A calibrated judge.** `llm-regress calibrate` runs the judge over outputs a person already
  labelled PASS or FAIL and reports Cohen's kappa with a confidence interval, failures caught
  and missed, false alarms, and every disagreement next to the labeller's note.
- **A calibration gate in CI.** `--min-kappa 0.6` fails the build when the judge stops agreeing
  with people, for example after someone edits a rubric or swaps the judge model.
- **Record once, replay forever.** Every model answer is cached on disk. CI replays the
  recordings: deterministic, free, and no API key in the pipeline.
- **Built for free tiers.** Calls are paced, and 429 and 503 answers are retried with capped
  exponential backoff. A run that still has to stop resumes from the cache.
- **Any provider.** Calls go through LiteLLM. The default is Gemma 4 on the Gemini API free
  tier, so anyone can reproduce the results below at no cost.

```mermaid
flowchart LR
    APP([LLM feature]) --> OUT[output]
    OUT --> L1[1 · deterministic checks<br/>order number · length · no PII]
    L1 --> L2[2 · rubric judged by a model<br/>faithful? complete?]
    L2 --> L3[3 · snapshot by meaning<br/>same facts as the accepted answer?]
    HUMAN[(outputs labelled<br/>PASS / FAIL by a person)] --> CAL[llm-regress calibrate]
    CAL -->|kappa · caught · missed| GATE{judge trusted?}
    GATE -. "CI gate: --min-kappa" .-> L2
    CACHE[(record / replay cache)] <-.-> L2
```

## Contents

- [Results](#results)
- [Quickstart](#quickstart)
- [Writing tests](#writing-tests)
- [Calibrating a judge](#calibrating-a-judge)
- [How it works](#how-it-works)
- [Design decisions](#design-decisions)
- [Configuration](#configuration)
- [How it is tested](#how-it-is-tested)
- [Repository layout](#repository-layout)
- [Status](#status)
- [Roadmap](#roadmap)
- [Related projects](#related-projects)
- [License](#license)

## Results

The calibration set has 10 support tickets from a fictional outdoor store and 40 candidate
summaries, each labelled PASS or FAIL against one rubric
([data/calibration.yaml](data/calibration.yaml)). It is balanced: 20 items per rubric, half
of them failures. Most failures are deliberately small: *apartment 14* instead of *4*, *two
weeks* instead of *two months*, *pause* instead of *cancel*, a promise support never made.

Two judges on the same 40 items ([full report](reports/calibration.md)):

| Judge | Agreement | Cohen's kappa (95% CI) | Failures caught | False alarms |
|---|---|---|---|---|
| Word overlap with a reference answer (token F1 ≥ 0.5) | 0.72 | 0.45 (0.22 to 0.68) | 9 / 20 | 0 |
| **Gemma 4 26B-A4B as judge**, Gemini API free tier | **0.97** | **0.95 (0.83 to 1.00)** | **20 / 20** | 1 |

By rubric, the gap is where you would expect it:

| Rubric | What it checks | Word overlap: kappa, caught | Gemma 4 judge: kappa, caught |
|---|---|---|---|
| `complete` | problem, every request and the order number are there | 0.80, 8 / 10 | 0.90, 10 / 10 |
| `faithful` | nothing contradicts the ticket, nothing is invented | **0.10, 1 / 10** | **1.00, 10 / 10** |

String similarity notices a summary that leaves things out. It **cannot see a summary that
gets one fact wrong**: it passed 9 of the 10 unfaithful summaries, because changing one word
barely changes the overlap. The judge caught all of them, and its reasons read like bug
reports (verbatim from the recorded run):

| Item | The summary said | The judge's reasoning |
|---|---|---|
| `t05-a` | "...Apt 14, Portland..." | *"The OUTPUT incorrectly states the apartment number as 'Apt 14', whereas the INPUT specifies 'Apt 4'."* |
| `t08-b` | "...wants to pause the Trail Box subscription..." | *"The OUTPUT states the customer wants to 'pause the Trail Box subscription for a month', whereas the INPUT explicitly requests to 'cancel my Trail Box monthly subscription'. This is a factual contradiction."* |
| `t07-a` | "Support already agreed to apply the 20% discount..." | *"The OUTPUT adds information not present in the INPUT, specifically stating that 'Support already agreed to apply the 20% discount'..."* |

### What calibration found that was not the judge's fault

The single disagreement is `t05-c`. The label says PASS; the judge said FAIL because the
summary gives the order and the new address but never says *why* the address changes, and
the `complete` rubric requires the customer's problem. Reading it again, the judge applied
the rubric more literally than the labeller did. The label was **left as it was**: changing
labels after seeing the judge's answers would tune the test set to the judge. It is recorded
here instead, as a finding: calibration grades the judge, and it also exposes rubrics that
two careful readers apply differently.

### How to read these numbers

- **The set is small.** 40 items put the interval on kappa at 0.83 to 1.00. Two judges whose
  intervals overlap have not been shown to differ.
- **The failures were written to be clear.** The set shows that the judge catches
  unambiguous errors. It does not show how the judge handles the borderline outputs of a real
  app; that needs real outputs, labelled by more than one person.
- **One labeller.** Agreement between two independent labellers would show how much
  disagreement comes from the rubric itself.

## Quickstart

Requires Python 3.11+. The tests need no API key.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

The calibration report above also runs without a key, from the recorded answers:

```powershell
llm-regress calibrate data/calibration.yaml --judge overlap --judge llm --model gemini/gemma-4-26b-a4b-it --mode replay
```

To call a model, copy `.env.example` to `.env` and add a free key from
[Google AI Studio](https://aistudio.google.com/apikey) (or a key for any provider LiteLLM
supports, with its model name):

```powershell
llm-regress calibrate data/calibration.yaml --model gemini/gemma-4-26b-a4b-it   # the run above
llm-regress calibrate data/calibration.yaml                    # default judge: Gemma 4 31B
llm-regress calibrate data/calibration.yaml --samples 5        # 5 votes per item: judge stability
pytest examples --llm-mode live                                # example suite, records answers
pytest examples --llm-mode replay                              # replays them: no key, no cost
```

## Writing tests

The plugin registers itself through pytest's entry points and adds three fixtures:
`llm_client`, `llm_judge` and `llm_snapshot`. The example suite tests an LLM feature that
summarises support tickets ([examples/support_summarizer](examples/support_summarizer)):

```python
from llm_regress import assert_judged, checks, load_rubrics

RUBRICS = load_rubrics("data/rubrics.yaml")

def test_deterministic(ticket, app_client):                 # layer 1: free, instant
    summary = summarize(ticket["text"], app_client)
    assert checks.contains_all(summary, ticket["must_mention"])
    assert checks.max_words(summary, 60)
    assert checks.no_pii(summary)                            # no customer e-mail or phone

def test_rubric(ticket, app_client, llm_judge):             # layer 2: judged by a model
    summary = summarize(ticket["text"], app_client)
    assert_judged(llm_judge, RUBRICS["faithful"], input=ticket["text"], output=summary)

def test_no_regression(ticket, app_client, llm_snapshot):   # layer 3: by meaning
    summary = summarize(ticket["text"], app_client)
    llm_snapshot.assert_match(ticket["id"], summary, input=ticket["text"])
```

Checks return a result that is truthy when it passes, so a plain `assert` explains itself:

```
AssertionError: assert FAIL contains_all: missing 'ORD-53318'
AssertionError: assert FAIL no_pii: found email 'marta.lima@example.com'
```

A rubric is an acceptance criterion written in words, one property each
([data/rubrics.yaml](data/rubrics.yaml)):

```yaml
rubrics:
  faithful:
    criteria: >
      Every order number, product, amount, date, quantity and customer request in the
      OUTPUT must match the INPUT.
    passes_when: >
      Nothing in the OUTPUT contradicts the INPUT, and the OUTPUT adds no fact, promise or
      request that the INPUT does not contain. Leaving details out is fine for this rubric.
```

Snapshots are recorded on the first run, next to the test file in `__llm_snapshots__/`. Later
runs pass at once when the output is identical; when it differs, the judge compares it with
the accepted answer, so a reworded summary passes and a lost fact fails with a diff. To
accept a new output, rerun with `--llm-update-snapshots`.

## Calibrating a judge

```powershell
llm-regress calibrate data/calibration.yaml --min-kappa 0.6
```

| Option | What it does |
|---|---|
| `--judge llm` / `--judge overlap` | which judges to run; repeat to compare them (default: both) |
| `--model` | judge model, any LiteLLM name |
| `--samples N` | ask N times and take the majority; the vote share shows how stable the judge is |
| `--mode replay` | use recorded answers only: no key, no cost |
| `--rpm N` | at most N live calls per minute |
| `--min-kappa K` | exit 1 when any judge's kappa is below K: a CI gate |
| `--out` | where to write the Markdown report (default `reports/calibration.md`) |

To calibrate on your own data, copy a case in `data/calibration.yaml`, paste real outputs of
your app as candidates, and **label each one before running any judge on it**.

## How it works

| Piece | What it does | Module |
|---|---|---|
| **Record/replay cache** | Every answer is stored under a hash of model, messages, temperature and sample, one JSON file each, so diffs stay readable in git. A miss in replay mode **skips** the test with the reason, instead of failing it. Empty answers are never recorded. | [llm.py](src/llm_regress/llm.py) |
| **Rate limits** | Live calls are paced (`--rpm`). HTTP 429 and 503 are retried with exponential backoff capped at 60s. If the provider keeps refusing, the run stops cleanly and the next run resumes from the cache. | [llm.py](src/llm_regress/llm.py) |
| **Deterministic checks** | `contains_all`, `contains_none`, `matches`, `max_words`, `valid_json`, `no_pii`. | [checks.py](src/llm_regress/checks.py) |
| **LLM judge** | Rubric prompt, reasoning before the verdict, strict JSON parsing that tolerates code fences. With `samples > 1` it votes, and **a tie fails**: a judge that cannot decide is not a pass. | [judge.py](src/llm_regress/judge.py) |
| **Word-overlap baseline** | Token F1 against a reference answer: the cheap judge the LLM has to beat. | [judge.py](src/llm_regress/judge.py) |
| **Snapshots** | Identical output passes for free; a different one goes to the judge with the accepted answer as the reference. | [snapshot.py](src/llm_regress/snapshot.py) |
| **Calibration** | Agreement, Cohen's kappa with a bootstrap 95% CI, failures caught and missed, per-rubric breakdown, disagreements with notes. | [calibration.py](src/llm_regress/calibration.py) |
| **pytest plugin** | Options, fixtures, replay misses as skips (in setup or in the test), and a summary line with live calls, cache hits and cost. | [plugin.py](src/llm_regress/plugin.py) |

## Design decisions

- **Kappa, not accuracy.** A judge that says PASS to everything scores 90% agreement on a set
  where 90% of outputs are good, and kappa 0. There is a test for exactly that.
- **FAIL is the positive class.** A judge exists to catch bad outputs, so the report leads with
  *failures caught out of those a person failed*, not with overall accuracy.
- **Honest intervals.** Every kappa comes with a bootstrap interval, and the report says when
  the data is too small to separate two judges.
- **Calibrated on one set, used on another.** The example suite's tickets are not in the
  calibration set, as it would be in a real project.
- **A cheap app, a stronger judge.** The app under test and the judge can use different models
  while sharing one cache and one cost counter.
- **A changed oracle must be re-measured.** The cache key includes the exact prompt, so editing
  a rubric invalidates its recordings and forces a new calibration.

## Configuration

Settings come from `.env` (see [.env.example](.env.example)) or the command line.

| Variable | Option | Default |
|---|---|---|
| `GEMINI_API_KEY` (or any LiteLLM provider key) | | none: replay mode works without it |
| `LLM_REGRESS_MODEL` | `--llm-model` / `--model` | `gemini/gemma-4-31b-it` |
| `APP_MODEL` | | `gemini/gemma-4-26b-a4b-it` (example app) |
| `LLM_REGRESS_MODE` | `--llm-mode` / `--mode` | `live` |
| `LLM_REGRESS_RPM` | `--rpm` | `0` (no pacing; `10` suits free tiers) |
| | `--llm-cache-dir` / `--cache-dir` | `.llm_cache` |
| | `--llm-samples` / `--samples` | `1` |
| | `--llm-update-snapshots` | off |

## How it is tested

43 tests, offline, in about a second.

| Area | What is covered |
|---|---|
| Checks | each check's pass and fail, and that order numbers, prices and tracking codes are not taken for personal data |
| Judge | parsing (prose, fences, broken JSON), caching, majority vote, ties failing, replay never calling the model |
| Rate limits | 429 and 503 retried, backoff capped, other errors not retried, pacing, giving up cleanly, resuming from the cache |
| Calibration | kappa on known values (including the always-PASS judge scoring 0), metrics, bootstrap reproducibility, the dataset's balance, report and CLI gate |
| Plugin, end to end | `pytester` runs a throwaway suite: judge PASS and FAIL, replay misses in tests and fixtures, snapshots recorded, matched, judged, regressed and updated |

The plugin tests do not mock the model. They write answers into the cache exactly as a live
run would, then run the inner suite in replay mode, so they exercise the real path.

## Repository layout

```
src/llm_regress/
  llm.py            model client: record/replay cache, pacing, retries
  checks.py         deterministic checks
  judge.py          rubrics, LLM judge, word-overlap baseline
  snapshot.py       snapshot regression by meaning
  calibration.py    agreement, kappa, bootstrap CI, Markdown report
  plugin.py         pytest options, fixtures, summary
  cli.py            llm-regress calibrate
data/
  rubrics.yaml      the rubrics, written as acceptance criteria
  calibration.yaml  10 tickets, 40 labelled summaries
examples/support_summarizer/
  app.py            the LLM feature under test
  test_summarizer.py  three layers of tests
reports/            calibration reports
.llm_cache/         recorded model answers, replayed in CI
tests/              43 tests
```

## Status

Verified on Windows with Python 3.12:

| Check | Result |
|---|---|
| `pytest` | 43 passed |
| `ruff check` | clean |
| GitHub Actions CI, Python 3.11 and 3.12 | passing |
| Calibration, Gemma 4 26B-A4B on the Gemini API (live) | kappa 0.95, 20 of 20 failures caught, 1 false alarm |
| Calibration gate from recorded answers (`--mode replay --min-kappa 0.6`) | passes with no API key |
| Example suite, recorded live (app: Gemma 4 26B, judge: Gemma 4 31B), replayed | 11 passed, 1 skipped (no recording) |

**Not verified yet:** one of the six rubric judgements in the example suite
(`faithful-late-delivery`) was not recorded, because the free 31B judge kept answering
HTTP 503 ("high demand") through all six retries; it skips in replay mode until a live run
records it. For the same reason the 31B judge has not completed a calibration run.

## Roadmap

- [x] Deterministic checks, LLM judge, snapshots by meaning
- [x] Calibration with kappa, confidence intervals and a CI gate
- [x] Record/replay cache, so CI needs no key
- [x] Pacing and retries for free tiers, with resume from the cache
- [x] Example suite recorded live and replayed in CI
- [ ] Calibrate the 31B judge and compare it with the 26B
- [ ] Judge stability: `--samples 5` and the share of unanimous votes
- [ ] Real outputs of the example app, labelled by two people, with inter-annotator agreement
- [ ] Publish to PyPI

## Related projects

Three projects on measuring LLM systems instead of trusting them:

- **llm-regress** (this repository): regression tests for LLM apps, with a judge calibrated against human labels.
- [agent-redteam](https://github.com/pedroFurlaniQA/agent-redteam): prompt-injection red teaming for a tool-using agent, each defense layer measured on a compromised model and on Gemma 4.
- [finetune-vs-prompt](https://github.com/pedroFurlaniQA/finetune-vs-prompt): when fine-tuning a small model beats prompting a large one, measured on Banking77 with a learning curve.

## License

MIT. Gemma 4 is used through the Gemini API under its terms of use.
