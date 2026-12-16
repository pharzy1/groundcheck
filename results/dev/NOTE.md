# Reading these results

- **Dev has been tuned on heavily.** Everything in this folder comes from the 150 dev responses
  (dev-tune 30 + dev-check 120, merged on 2026-12-15 after dev-check had been scored once and read).
  Prompts, rules, windows and thresholds were chosen by looking at these numbers. They are tuning
  numbers, not held-out scores. The 450-response test sample is untouched and is the only clean score.
- **Claim-level gold is projected from human spans.** RAGTruth labels spans of the answer, not our
  claims. A claim is gold-unsupported if one of its answer spans overlaps a human span, otherwise
  gold-supported. A true claim inside a long human span counts as gold-unsupported, and annotators
  can miss errors, so some "false alarms" may be real errors.
- **I disagreed with 18 of 88 judge-v5 "supported" calls on reading** (results/dev/judge-v5-review.json).
  That is one reader's judgment, not a label, and it is not used in any metric.
- Span-level metrics follow RAGTruth §5.3 ("char-level" overlap; https://arxiv.org/html/2401.00396).
  The paper gives no aggregation rule; ours pools characters over all responses (eval/metrics.py).
