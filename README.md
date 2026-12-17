# groundcheck

LLM answers built from documents can state things the documents don't say, and a reader can't
tell which sentences to trust without re-reading the sources.

[![Demo report: the answer with each claim marked by verdict, and the selected claim's quote highlighted in the source](demo/old-faithful/screenshots/desktop-1280.jpg)](https://pharzy1.github.io/groundcheck/)

*Live demo: [pharzy1.github.io/groundcheck](https://pharzy1.github.io/groundcheck/). Click a claim
to see its verified quote in the source. A real Claude Haiku 5.5 answer checked against a National
Park Service page; the same self-contained file is in the repo at
[`demo/old-faithful/report.html`](demo/old-faithful/report.html).*

## What it gives you

- **Every quote it shows is in the source, word for word.** On the held-out test, 0 of the 6,020
  displayed quotes were missing from their cited document.
- **It runs in CI and pytest** and fails the build when an answer's grounded rate drops below your
  threshold (`--fail-under`, `assert_grounded(min_rate=…)`). Reruns on the same inputs cost $0
  because calls are cached; this repo's own workflow checks the demo with no API key.
- **On 450 held-out RAGTruth responses it matches a plain one-call LLM judge, and isn't more
  accurate.** At matched false-alarm rates the false-supported difference is −1.3 to +1.8 points,
  and every 95% interval includes zero. Every "supported" or "contradicted" verdict comes with at
  least one verified quote you can check.

Details and caveats: [What we found](#what-we-found).

## Results

<!-- results:start (make readme) -->
| system | confidence needed for "supported" | span F1 ↑ | false-supported ↓ | false-alarm ↓ |
|---|---|---|---|---|
| Plain LLM judge (one call, no quotes) | any | 0.358 [0.295, 0.411] | 16.6% [11.5, 22.5] | 11.2% [9.9, 12.5] |
| Plain LLM judge (one call, no quotes) | = 5 | 0.165 [0.131, 0.199] | 7.2% [3.8, 11.1] | 41.5% [39.0, 44.0] |
| **groundcheck** (judge quotes, code verifies them) | any | 0.352 [0.291, 0.407] | 16.6% [11.9, 22.3] | 12.1% [10.7, 13.5] |
| **groundcheck** (judge quotes, code verifies them) | = 5 | 0.174 [0.140, 0.210] | 6.7% [3.4, 10.2] | 37.9% [35.7, 40.4] |
| Original rule-based design (numbers, names, anchors, pronouns) | any | 0.149 [0.117, 0.181] | 5.4% [2.4, 8.8] | 46.1% [43.7, 48.5] |
| Original rule-based design (numbers, names, anchors, pronouns) | = 5 | 0.126 [0.099, 0.154] | 3.6% [1.1, 6.1] | 58.0% [55.7, 60.5] |

RAGTruth test sample: 450 responses (102 with a human-marked hallucination), 4,803 checkable claims (223 overlap a marked hallucination). Run once on 2026-12-16; 95% bootstrap intervals over responses (1,000 resamples). False-supported: hallucinated claims called supported. False-alarm: correct claims not called supported. Full numbers, including response-level scores and matched-point comparisons: `results/test/test-results.json`.

Configuration, metrics and thresholds were fixed in TEST_PLAN.md before the run (commit [`1812b8c`](../../blob/1812b8c9ebd51a300dfd38c517021827595863db/TEST_PLAN.md)).

Cost per 1,000 checkable claims (Claude Haiku 5.5, both including $0.061 of splitting): groundcheck $0.261, plain judge $0.205. Median latency per claim check (uncached API call): groundcheck 0.79 s, plain judge 0.57 s; splitting takes 2.49 s per answer (median). From `results/test/cost-latency.json`.
<!-- results:end -->

## What was found

- **On held-out test, groundcheck ties a plain one-call LLM judge on finding hallucinations; it
  isn't more accurate.** At matched false-alarm rates, the difference in false-supported rate is
  between −1.3 and +1.8 points, and every 95% interval includes zero. A later reanalysis with a
  corrected comparison method (each system only at thresholds it would actually run) gives the
  same conclusion: −1.3 to +0.6 points at the three reachable rates, every interval including zero
  ([reanalysis](results/test/posthoc-matched-reanalysis.md), done after the test run).
- **Every quote it shows exists word for word in the source (0 of 6,020).** The judge's own quotes
  were already nearly always exact: about 1.5 per 1,000 changed content, and those were harmless
  rewordings in our sample (a pronoun replaced by the person's name, a dropped word). Verification
  turns "almost always" into "always".
- **Our original design, deterministic checks on numbers, names, anchors and pronouns, refused 46%
  of correct claims on test.** On dev, none of the number, name, anchor or pronoun rules caught
  hallucinations more efficiently than raising a confidence threshold (per-rule table:
  `rules_on_top_of_b` and `rules_on_top_of_quoting_baseline` in
  [`results/dev/final-decision.json`](results/dev/final-decision.json)). On test, a matched
  comparison isn't possible: even at its strictest setting the plain judge refuses fewer correct
  claims (41.5% false alarms, 7.2% false-supported) than the rule-based design (46.1%, 5.4%). See
  the [reanalysis](results/test/posthoc-matched-reanalysis.md).

*Dev only, not the held-out test:* a second-pass check that asks whether a claim's verified quotes
alone entail it rejected mostly correct claims (163 of 175) and couldn't reach the shipped
config's false-alarm rate ([write-up](results/dev-second-pass.md)).

## How verification works

1. A model splits the answer into claims; each claim is tied to the exact span of the answer it
   came from. Text no claim covers is shown as "not checked".
2. For each claim, Claude Haiku 5.5 reads the full source documents (BM25 passages if they exceed
   30K tokens) and returns a verdict (supported / contradicted / unsupported), a 1–5 confidence,
   and quotes copied from the sources.
3. Code looks for each quote, word for word (after normalizing whitespace, quote marks and case),
   in the document it cites. A "supported" or "contradicted" verdict needs at least one quote that
   is found; otherwise the claim is "unsupported". Quotes that aren't found are dropped and logged
   with the reason; they are never shown.

**The guarantee, exactly:** every quote groundcheck shows exists word for word in the cited
document, at the offsets shown. A quote existing doesn't prove it supports the claim; the verdict
is the model's, and the report asks you to read the quote.

## Quickstart

From a clone of this repository (Python 3.11+):

    pip install '.[llm]'
    ant auth login            # or set ANTHROPIC_API_KEY

Command line:

    groundcheck check --answer answer.txt --sources docs/ --html report.html --json report.json

| option | meaning |
|---|---|
| `--sources` | files or directories: `.txt`, `.md`, text-based `.pdf` (no OCR) |
| `--model` | default `claude-haiku-5-5` |
| `--max-cost` | stop before a call that could push this run over $X (default 1.00; required in CI; `0` = cache only) |
| `--min-confidence {any,4,5}` | judge confidence needed for "supported" (default any) |
| `--fail-under RATE` | exit 1 if the share of checkable claims that are supported is below RATE |
| `--cache-dir` | where calls are cached (default `./.cache/llm`, or `GROUNDCHECK_CACHE_DIR`) |

| exit code | meaning |
|---|---|
| 0 | checked; grounded rate ≥ `--fail-under`, or no `--fail-under` given |
| 1 | checked; grounded rate below `--fail-under` |
| 2 | usage or input error (bad arguments, missing or unreadable files, PDF without text) |
| 3 | stopped by a cost limit (`--max-cost`, the project cap, or a cache miss with `--max-cost 0`); no report |
| 4 | API error (authentication, network, refusal); no report |

Python:

```python
from groundcheck import check

report = check(answer, {"page.txt": page_text}, max_cost=0.10)
for c in report.claims:
    print(c.verdict, c.judge_confidence, c.claim, [e["text"] for e in c.evidence])
```

### CI

Every call is cached as a JSON file keyed by a hash of the full request. Commit the cache directory
and reruns on the same inputs replay it: $0, identical results, no API key. In CI mode (the `CI`
environment variable, or `--ci`) `--max-cost` is required; `--max-cost 0` fails on a cache miss
instead of calling the API.

```yaml
- run: pip install '.[llm]'
- run: >
    groundcheck check --answer out/answer.txt --sources docs/
    --cache-dir .groundcheck-cache --max-cost 0.50 --fail-under 0.9
  env: { ANTHROPIC_API_KEY: "${{ secrets.ANTHROPIC_API_KEY }}" }
```

This repository's own workflow ([`.github/workflows/demo.yml`](.github/workflows/demo.yml)) runs the
tests and checks the demo from its committed cache with `--max-cost 0`: no key, $0.

pytest (the plugin is installed with the package):

```python
def test_answer_is_grounded(groundcheck):
    groundcheck.assert_grounded(answer, ["docs/"], min_rate=0.9)
```

`pytest --groundcheck-max-cost 0 --groundcheck-cache-dir .groundcheck-cache --groundcheck-report-dir
reports/` (or the same keys in the ini file). A failure lists the claims that weren't supported and
the path of the HTML report. Outside pytest: `from groundcheck.testing import assert_grounded`.

## Method

- **Data.** RAGTruth (pinned commit `c103204`, file hashes in `eval/split.json`): real answers from
  GPT-3.5/4, Llama-2 and Mistral models to real sources, with hallucinated spans marked by human
  annotators. QA (MS MARCO passages) and Summary (news) tasks; Data2txt (Yelp records, own terms)
  and responses not marked "good" (truncated, refusals) are excluded.
- **Split.** Frozen before any prompt was written (seed 20261215), stratified by task and model:
  dev = 150 responses from RAGTruth train, test = 450 from RAGTruth test.
- **Pre-registration.** [`TEST_PLAN.md`](TEST_PLAN.md) was committed on its own before the test run:
  config hashes, arms, metrics, operating points, bootstrap and comparisons. Test was run once
  (commit `1812b8c`); results were committed as produced. Changes since then are listed in its
  post-run notes.
- **What was tuned on dev.** Splitter and judge prompts (several versions each), the verifier rules
  and their settings, and the final configuration. Dev was tuned on heavily, so dev numbers are not
  estimates of accuracy. On RAGTruth dev, number/date/name/anchor/pronoun checks, as implemented,
  refused 46–325 claims each and caught 0–5 hallucinations, worse than raising a confidence
  threshold. Part of this is extractor false triggers (passage labels, titles, sentence-initial
  verbs), so this is a finding about these rules on this data, not about deterministic checks in
  general.
- **Claim-level gold.** RAGTruth labels spans, not claims. A claim counts as hallucinated if its
  answer span overlaps a human-marked span.
- **Metrics.** Span F1: character overlap between the answer text of claims called unsupported or
  contradicted and the human spans, pooled over responses (RAGTruth §5.3 says "char-level"; the
  pooling rule is ours). False-supported and false-alarm rates on checkable claims.
  Response-level scores and evidence integrity are in the results file.
- **Uncertainty.** 95% percentile intervals from 1,000 bootstrap resamples of responses; paired
  resamples for comparisons between systems.
- **Check our numbers.** `make data && make score`. The per-claim outputs of the test run are committed
  (`results/test/scored-claims.json`: response id, claim answer-span offsets, verdict, confidence, and
  each quote's document id, offsets and a hash; no text). `make score` rebuilds the scored claims
  from them and RAGTruth's human labels and recomputes every test number in this README with the
  scoring code the run used. No API key, no cache. It checks each displayed quote against the source
  text at its offsets. It can't recompute how the dropped quotes split into near misses and quotes not
  in the source, or the post-hoc quote classes: those need the judge's quote text, which isn't committed.
- **Replaying the run.** `make eval` replays the test run from the LLM cache in cache-only mode ($0; it
  stops on any cache miss) and checks every number against `results/test/test-results.json`.
  `make readme` regenerates the results table above. The cache isn't committed because cached
  outputs quote CNN/Daily Mail and MS MARCO text; it stays with the person who ran the test.
- **Cost.** The whole project, including every dev run and the test run, used $5.68 of a $15 cap
  (`usage/usage.jsonl`); the test run cost $3.41.

## Limitations

- **One dataset.** RAGTruth only: English news summaries and web-search QA. Results may not carry
  over to other domains, languages or answer styles.
- **Annotators miss things.** Some "false alarms" may be real hallucinations the annotators didn't
  mark, and a correct claim inside a long marked span counts as a hallucination.
- **Claims that something is absent are always flagged.** "The page doesn't say how Old Faithful
  got its name" can be true, but no quote can show an absence, so it becomes "unsupported" (see the
  demo).
- **Damaged source text.** RAGTruth's MS MARCO passages lose letters where sentences were joined
  ("removal.irst, apply…"). When the judge quotes the repaired word, the quote isn't found and is
  dropped.
- **One model tested.** Every number is for Claude Haiku 5.5 as judge and splitter.
- **Dev was tuned on heavily.** Only the test numbers are held out.

## Demo disclosure

The demo answer is Claude Haiku 5.5's reply, unedited, to a question about the National Park
Service's Old Faithful page. The first question asked gave a 39-claim answer with every checkable
claim supported, so a second question was asked; its answer is the one shown (12 supported, 3
unsupported, 1 contradicted). None of the four flagged claims is an invented fact about the
geyser: all are statements about what the page says, and one is a true statement flagged because
absence can't be quoted. Both answers, the prompt and every attempt are in
[`demo/old-faithful/`](demo/old-faithful/README.md).

## Prior work

- **RAGTruth** (Niu et al., 2024, [arXiv:2401.00396](https://arxiv.org/abs/2401.00396)): the
  human-annotated corpus used here; its paper also reports hallucination-detection baselines on the
  full test set, which our 450-response sample doesn't reproduce.
- **MiniCheck** (Tang et al., 2024, [arXiv:2404.10774](https://arxiv.org/abs/2404.10774)) and its
  benchmark **LLM-AggreFact** ([llm-aggrefact.github.io](https://llm-aggrefact.github.io/)): small
  models trained to check whether a sentence is supported by a grounding document. Not run here.
- **RAGAS** faithfulness (Es et al., 2023, [arXiv:2309.15217](https://arxiv.org/abs/2309.15217)): an
  LLM-based score of how much of an answer is supported by the retrieved context. Not run here.
- **TruLens** groundedness ([trulens.org](https://www.trulens.org/)): an evaluation library with an
  LLM-scored groundedness check. Not run here.
- **LettuceDetect** (2025, [arXiv:2502.17125](https://arxiv.org/abs/2502.17125)): a
  token-classification model built on ModernBERT and trained on RAGTruth that marks unsupported
  answer tokens. Not run here.

## Data and licenses

- groundcheck's code: MIT.
- RAGTruth annotations: MIT License, Copyright (c) 2023 Particle Media
  ([LICENSE](https://github.com/ParticleMedia/RAGTruth/blob/main/LICENSE)). The data is downloaded
  at evaluation time (`make data`); its source texts (CNN/Daily Mail and recent news articles, MS MARCO
  passages) carry their own terms.
- Tests and results here contain short excerpts (at most 45 words) of RAGTruth's source texts, which
  the [RAGTruth repository itself distributes](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe)
  (pinned commit); the full source texts and the LLM cache are not committed.
- Demo source: National Park Service, public domain (17 U.S.C. § 105); retrieval details in
  [`demo/old-faithful/README.md`](demo/old-faithful/README.md). No claim to original U.S. Government
  works.
