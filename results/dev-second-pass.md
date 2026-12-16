# Second-pass entailment check: dev only, did not help

**Dev only.** 150 RAGTruth train responses (1,652 checkable claims), which were used heavily for
tuning. These are not held-out numbers, and none of them appear in the README results table. The
held-out test set was not used. Run 2026-12-16; code in [`eval/second_pass.py`](../eval/second_pass.py)
(selection rule committed before the run); numbers in [`results/dev/second-pass.json`](dev/second-pass.json).

## The finding

**The yes/no entailment question mostly rejects correct claims.** Of the 175 claims the second pass
rejected, 12 were gold-unsupported (6.9%). That is below the base rate of gold-unsupported claims on
dev: 141 of 1,652 checkable claims, 8.5%. A claim it rejected was less likely to be a
hallucination than a checkable claim picked at random. Among the 264 claims it checked, it rejected
12 of the 13 hallucinations and 163 of the 251 correct claims, so most of its rejections are new
false alarms.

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
  answers one question: do these quotes, on their own, state everything the claim says? "No" makes
  the claim unsupported.
- **What it checked:** 264 claims (204 on coverage alone, 28 on confidence alone, 32 on both), 13 of
  them gold-unsupported. It rejected 175: 12 gold-unsupported and 163 gold-supported.
- **Success criterion, fixed before the run:** at the shipped config's any-confidence false-alarm
  rate, false-supported is lower than both the shipped config and the plain judge, with both paired
  95% intervals entirely below zero. **Not met:** the second pass can't reach that false-alarm rate
  (below).

## Operating points

Each system on the same claims, 95% bootstrap CIs over responses (1,000 resamples, the method in
`eval/test_run.py`).
- **False-supported:** the share of gold-unsupported claims (141) called supported.
- **False-alarm:** the share of gold-supported claims (1,511) not called supported.

| dev | span F1 | false-supported | false-alarm |
|---|---|---|---|
| plain judge, any confidence | 0.413 [0.331, 0.487] | 22.0% [13.5, 31.3] | 12.3% [10.0, 14.4] |
| plain judge, confidence ≥ 4 | 0.381 [0.299, 0.457] | 18.4% [9.9, 28.6] | 16.0% [13.3, 18.4] |
| plain judge, confidence = 5 | 0.233 [0.170, 0.290] | 7.8% [2.8, 14.0] | 41.2% [37.1, 45.4] |
| shipped config, any confidence | 0.422 [0.338, 0.498] | 19.1% [11.6, 28.4] | 12.9% [10.5, 15.1] |
| shipped config, confidence ≥ 4 | 0.385 [0.302, 0.459] | 14.9% [7.4, 24.2] | 16.5% [13.6, 19.1] |
| shipped config, confidence = 5 | 0.252 [0.183, 0.319] | 8.5% [2.3, 16.3] | 36.2% [32.4, 39.7] |
| shipped + second pass, any confidence | 0.324 [0.249, 0.394] | 10.6% [4.7, 18.2] | 23.7% [20.8, 26.3] |
| shipped + second pass, confidence ≥ 4 | 0.320 [0.246, 0.390] | 10.6% [4.7, 18.2] | 24.1% [21.2, 26.8] |
| shipped + second pass, confidence = 5 | 0.239 [0.176, 0.304] | 6.4% [1.7, 12.3] | 39.2% [35.6, 42.6] |

The second pass only downgrades "supported" claims. So at each confidence level it lowers
false-supported (19.1% → 10.6% at any confidence) and raises false alarms (12.9% → 23.7%), and span
F1 falls (0.422 → 0.324).

## Matched false-alarm rates

**How it's computed:**
- Each system's confidence curve gives false-alarm and false-supported at each threshold (support
  score = 5 + confidence if the judge said supported, else 6 − confidence; a claim rejected by the
  second pass is never supported).
- At a target false-alarm rate, false-supported is interpolated linearly between the two
  neighbouring thresholds. Nothing is extrapolated.
- Curves are used only at thresholds where a claim is called supported only if the judge said
  "supported" (t ≥ 6). Lower thresholds would count claims the judge called unsupported as
  supported. A rate a system reaches only that way is **not reachable**.
- Differences use a paired bootstrap over responses. Resamples where either system can't reach the
  target are left out of the interval, and their number is shown.

The held-out test's matched comparisons (TEST_PLAN.md, pre-registered) used the full curve, so
these dev numbers aren't directly comparable with them.

Every 95% interval below comes from the resamples where both systems reach the target.

| false-alarm rate | second pass vs shipped config | second pass vs plain judge |
|---|---|---|
| 0.123 (plain judge, any) | not reachable | not reachable |
| 0.129 (shipped, any): the criterion | not reachable | not reachable |
| 0.165 (shipped, ≥ 4) | not reachable | not reachable |
| 0.362 (shipped, = 5) | −1.3 points [−4.6, +1.1] | −2.7 [−5.2, −0.5] |
| 0.237 (second pass, any), *added after seeing the results* | −1.9 [−6.0, +1.6]; 510 of 1,000 resamples not reachable | −4.5 [−8.7, −0.2]; 510 of 1,000 not reachable |

Reading the matched rows:

- **Lowest rate it can reach:** the second pass's lowest false-alarm rate at t ≥ 6 is its own
  operating point, 23.7%. It can't be compared at the shipped config's or the plain judge's
  operating points.
- **At 0.362:** the difference from the shipped config includes zero. The difference from the plain
  judge is about the size of the shipped config's own difference from it at that rate (−1.4
  [−4.1, +1.7]).
- **At 0.237:** the comparison against the plain judge excludes zero, but half of the resamples were
  dropped. The point was chosen after seeing the results, and dev was tuned on heavily. I don't read
  it as evidence that the second pass helps.

## Cost and latency

The second pass added $0.0083 per 1,000 checkable claims. Median latency was 0.83 s per call (263
uncached calls). The dev run cost $0.35 in total, $0.33 of it for the first pass, which had never
been run on all of dev.

## What this says

- On dev, asking "do these exact quotes state everything this claim says?" rejected most of the
  correct claims it checked (163 of 251). These are claims whose quotes paraphrase them or cover
  only part of them.
- Quote coverage, as defined here, is a poor trigger: 251 of the 264 claims it selected were correct.

**Not proposed:** a second look at the test set. TEST_PLAN.md and `results/test/` are unchanged.
