# Second-pass entailment check: dev only, did not help

**Dev only.** 150 RAGTruth train responses (1,652 checkable claims), which were used heavily for
tuning. These are not held-out numbers, and none of them appear in the README results table. The
held-out test set was not used. Run 2026-12-16; code in [`eval/second_pass.py`](../eval/second_pass.py)
(committed before the run); numbers in [`results/dev/second-pass.json`](dev/second-pass.json).

## What was tried

The idea was to use the verified quotes to catch claims the judge called "supported" too easily.

- **First pass:** the shipped configuration (judge-q1 plus the verbatim-quote rule).
- **Eligible claims:** a "supported" claim is eligible if its judge confidence is 3 or lower, or its
  quote coverage is under 0.5. Coverage is the share of the claim's distinct content words (tokens
  `[a-z0-9]+` after normalization, minus a fixed list of function words and single letters) that
  appear in its verified quotes.
- **Cap:** at most a quarter of each answer's checkable claims, lowest confidence first, then lowest
  coverage.
- **Second pass (`entail-v1`):** Claude Haiku 5.5 sees only the claim and its verified quotes and
  answers one question: do these quotes, on their own, state everything the claim says? "No"
  makes the claim unsupported.
- **Success criterion, fixed before the run:** at the shipped config's any-confidence false-alarm
  rate, false-supported is lower than both the shipped config and the plain judge, with both
  paired 95% intervals entirely below zero.

## Result

**It did not meet the criterion; it made things worse at the shipped config's operating point.**

- **Too strict:** of the 264 claims checked, the second pass rejected 175. Only 12 of those 175
  overlap a human-marked hallucination; 163 do not. Most selections came from low quote coverage
  (204 on coverage alone, 28 on confidence alone, 32 on both).
- **Trade-off:** false-supported fell from 27/141 to 15/141 (19.2% → 10.6%), but false alarms
  rose from 195/1,511 to 358/1,511 (12.9% → 23.7%), and span F1 fell from 0.422 to 0.324.

| dev, 95% bootstrap CIs | span F1 | false-supported | false-alarm |
|---|---|---|---|
| plain judge, any confidence | 0.413 [0.331, 0.487] | 22.0% [13.5, 31.3] | 12.3% [10.0, 14.4] |
| shipped config, any confidence | 0.422 [0.338, 0.498] | 19.2% [11.6, 28.4] | 12.9% [10.5, 15.1] |
| shipped + second pass, any confidence | 0.324 [0.249, 0.394] | 10.6% [4.7, 18.2] | 23.7% [20.7, 26.3] |
| plain judge, confidence = 5 | 0.233 [0.170, 0.290] | 7.8% [2.8, 14.0] | 41.2% [37.1, 45.4] |
| shipped config, confidence = 5 | 0.252 [0.183, 0.319] | 8.5% [2.3, 16.3] | 36.2% [32.4, 39.7] |
| shipped + second pass, confidence = 5 | 0.239 [0.176, 0.304] | 6.4% [1.7, 12.3] | 39.2% [35.6, 42.6] |

**Matched false-alarm rates** (difference in false-supported, second pass minus the other system,
with paired 95% CIs; negative is better):

| false-alarm rate | vs shipped config | vs plain judge |
|---|---|---|
| 0.123 (plain judge, any) | +60.3 [+30.1, +74.6] | +59.4 [+29.3, +73.6] |
| 0.129 (shipped, any): the criterion | +54.2 [+25.0, +72.4] | +51.9 [+22.5, +71.2] |
| 0.165 (shipped, ≥ 4) | +21.1 [+9.3, +38.6] | +17.8 [+5.2, +35.8] |
| 0.362 (shipped, = 5) | −1.3 [−4.6, +1.1] | −2.7 [−5.2, −0.5] |
| 0.237 (second pass, any), *added after seeing the results* | −1.9 [−5.4, +8.2] | −4.5 [−8.3, +6.0] |

Reading the matched rows:

- **Low false-alarm rates:** a rejected claim is never "supported" at any threshold, so the second
  pass's curve can't reach low false-alarm rates. The 163 correct claims it rejects already put it
  near 11%. That is why it loses heavily at 12–17%. At 0.123 and 0.129, 161 and 52 of the 1,000
  resamples fell outside its curve.
- **High false-alarm rates:** the differences are small. Against the shipped config, the intervals
  include zero. The one interval below zero, against the plain judge at 0.362, is about the same
  size as the shipped config's own difference from the plain judge at that rate (−1.4 [−4.1, +1.7]).
  Dev was tuned on heavily, and this point wasn't the criterion.

**Cost and latency:** the second pass added $0.0083 per 1,000 checkable claims. Median latency was
0.83 s per call, from 263 uncached calls.

## What this says

- On dev, asking "do these exact quotes state everything this claim says?" mostly rejects correct
  claims whose quotes paraphrase them or cover only part of them. It rarely catches real
  hallucinations.
- Quote coverage, as defined here, is a poor trigger: most claims it selected were correct.

**Not proposed:** a second look at the test set. TEST_PLAN.md and `results/test/` are unchanged.
