# Test plan (frozen 2026-12-16, before the test run)

Written and committed alone before any test-set call. Nothing is chosen after the run: the shipped
operating point is "any confidence" whatever the results say, and every number below is reported,
including bad ones. The run is `python eval/test_run.py --run`; it refuses to start if the hashes
below differ from the code, and refuses a second run (a later run needs `--post-hoc` and is
labelled POST-HOC in its file name and contents).

## Config hashes

`python eval/test_run.py --hashes` (sha256 of prompt texts, schemas, model, settings and the
source files of `src/groundcheck/*.py` and the eval scripts; first 16 hex digits).

| part | hash |
|---|---|
| `splitter` | `ca3d94714ce70a49` |
| `final_arm` | `68736a2f55b58ffb` |
| `arm_c_old_strict` | `5e5be4c18e75f673` |
| `arm_a_baseline` | `a41cbfda1f89626e` |
| `code` | `4dd9676ea790c99c` |
| `test_ids` | `f49d063bf4b38a41` |

- Model: Claude Haiku 5.5 (`claude-haiku-5-5`), effort low, thinking disabled, structured JSON output.
  Prices as checked on 2026-12-15 (`src/groundcheck/llm.py`).
- Test set: the 450 RAGTruth test responses in `eval/split.json` (QA 222, Summary 228), drawn with
  seed 20261215 from RAGTruth's own test split before any prompt was written. Never used before.
  All test sources are under 30K tokens (largest: 9,918 characters), so the BM25 fallback is not
  exercised by this run.

## Arms (identical claim lists)

All arms use the same claims: split-v4, the coverage re-split, and the compound-subject re-split
(compound-v2).

- **(a) plain baseline** — `baseline-v2`: full source text, verdict + 1-5 confidence, no quotes,
  no rules.
- **(c) old strict pipeline** — `judge-v5` on the full source, then every verifier rule
  (`verify()`: quotes, numbers/dates/amounts, names with acronym/demonym equivalence and the
  surname rule, anchors within 4 sentences, pronoun backstop, missing parts, minimum evidence). Any
  failure → unsupported.
- **(final)** — `judge-q1` on the full source: verdict, 1-5 confidence, verbatim quotes. One
  override: supported or contradicted needs at least one quote found verbatim (after normalization)
  in the cited document, else unsupported. Only verified quotes are output.

## Operating points (all three arms)

A claim the arm calls supported stays supported only if the judge's confidence is at least k:
**any confidence (k = 1)**, **confidence ≥ 4**, **confidence = 5**. (For (c) this is judge-v5's
confidence.)

## Metrics

Positive class = hallucinated. Claim-level metrics use checkable claims (verdict ≠ not_checkable).
Claim-level gold is projected from the human spans: a claim is gold-unsupported if one of its answer
spans overlaps a human span.

Primary:
1. **Span level** P/R/F1, character overlap between the answer spans of claims called unsupported
   or contradicted and the human spans. Characters pooled over all responses. RAGTruth §5.3 says
   only "char-level" (https://arxiv.org/html/2401.00396); the pooling rule is ours.
2. **False-supported rate**: gold-unsupported claims called supported.
3. **False-alarm rate**: gold-supported claims not called supported.

Secondary:
4. **Response level** P/R/F1: a response is flagged if any claim is unsupported or contradicted.

Evidence integrity, per 1,000 quotes:
5. Quotes that are (i) not in the source at all, (ii) near-misses (not found verbatim, but a source
   window with token similarity ≥ 0.8: altered words or numbers), (iii) found verbatim but in a
   different document than cited. Reported for: (final) judge-q1 quotes before verification;
   (final) displayed quotes (expected 0 by construction; reported as a check); (c) judge-v5 quotes
   before verification.

## Uncertainty

Bootstrap: 1,000 resamples of the 450 responses with replacement, seed 20261220, percentile 95%
intervals, for every metric above at every operating point.

## Matched-point comparisons

Curves: the support score is 5 + confidence when the judge says supported, else 6 − confidence;
a claim is called supported when score ≥ t (t = 1…11), and a claim the arm's override or rules
refused is never supported. False-supported at a given false-alarm rate is read by linear
interpolation along the curve. Paired bootstrap (the same resampled responses for both arms),
reporting the difference (final − other) and its 95% interval:

- **(final) vs (a)** and **(final) vs (c)**,
- at the false-alarm rates of (final)'s three operating points and of (a)'s any-confidence point.

A target outside an arm's curve is reported as not reachable.

## Also reported

- 5 outputs from the final arm, sampled with seed 20261220, for reading.
- Cost of the run and the project total.

## Cost check (no paid calls)

`python eval/test_run.py --estimate`: dev's uncached cost per pass (split $0.101, judge-v5 $0.516,
baseline-v2 $0.244, quoting judge $0.340), scaled by test/dev source characters (2.922):
**$3.51 estimated, $5.27 with a 50% margin.** Project spent before the run: $2.24. After the
margin: $7.50, under the $15 cap. The run's own limit is set to $8.00 (`--max-cost`); the $15
project cap is enforced on every call.

## Post-run notes (added after the test run; nothing above was changed)

- The test run used commit `1812b8c` (hashes above matched at run time; results commit `117cae6`).
- `eval/dev.py` changed afterwards (commit `1198e3b`) for the plot fix only: the arm colour table
  that crashed the optional curve plot. No scoring code changed. Because the code hash covers that
  file, `eval/test_run.py --hashes` no longer matches the table above.
- Analyses made after the run are labelled as such (`results/test/posthoc-altered-quotes.json`).
- Cache race found when replaying the run from the cache (`make eval`): in arm (a), identical claims
  inside one response (records 3887 and 16849) were judged by parallel threads that both missed the
  cache and both called the API; the run used each answer, the cache kept the last. So in those two
  responses identical claims got different outputs (confidence 4 vs 5; unsupported vs contradicted).
  Arms (c) and (final) had no such case. The committed results stand as produced; the run's outputs
  for those 5 claim slots are in `results/test/cache-race-overrides.json` (verdict and confidence
  only), and with them the cache replay reproduces every committed number exactly. Fixed in
  `groundcheck.llm` on 2026-12-16 (one in-flight lock per cache key); not a scoring change.
- Later library changes (Milestones 3 and 5: CLI, HTML report, configurable cache, cache-only mode,
  the race fix, pytest plugin) also change the code hash; none touches prompts, verdict rules or
  scoring.
- Exported after the run for outside checking (no re-scoring, no API calls): per-claim outputs in
  `results/test/scored-claims.json` and cost/latency in `results/test/cost-latency.json`, both by
  `eval/export_scored.py` from the run's own outputs and usage log. `make score` recomputes the test
  numbers from them and RAGTruth's labels.
- Reanalysis after the test run with a corrected comparison method (curves used only at thresholds
  >= 6, "not reachable" otherwise), from `results/test/scored-claims.json` only:
  `results/test/posthoc-matched-reanalysis.md` (`eval/reanalysis.py`, checked by `make score`). The
  pre-registered matched numbers above and in `test-results.json` are unchanged.
