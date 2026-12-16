# groundcheck

Work in progress. Test results pending (see TEST_PLAN.md).

<!-- Draft sections, filled in at Milestone 6. -->

## How it decides (draft)

An answer is split into claims. Claude Haiku 5.5 judges each claim against the full source text
(BM25 passages if the sources exceed 30K tokens) and gives a verdict (supported / contradicted /
unsupported), a 1-5 confidence and verbatim quotes. One deterministic rule overrides it: "supported"
or "contradicted" needs at least one quote that code finds word for word in the document it cites;
otherwise the claim is "unsupported". Only verified quotes are shown; the others are dropped and
logged with the reason. Claims the splitter marks as greetings, statements about the answer itself
or the author's own opinions are "not_checkable".

## What we found on dev (draft)

On RAGTruth dev, number/date/name/anchor/pronoun checks, as implemented, refused 46–325 claims each
and caught 0–5 hallucinations, worse than raising a confidence threshold. Part of this is extractor
false triggers (passage labels, titles, sentence-initial verbs), so this is a finding about these
rules on this data, not about deterministic checks in general.

Those checks stay in the library (`groundcheck.normalize`, `groundcheck.entities`,
`groundcheck.verify`) for other uses, but they do not decide groundcheck's verdicts.

## Limitations (draft)

- **The verdict is the LLM judge's.** Code guarantees that every displayed quote is in the cited
  document; it does not guarantee that the quote supports the claim.
- **Claim-level gold is projected from human spans** in RAGTruth, so a true claim inside a long
  labelled span counts as a hallucination, and errors the annotators missed count as false alarms.
- **Dev was tuned on heavily** (results/dev/NOTE.md). Only the test numbers are held out.
- **Library checks** (not used in verdicts): negation and other same-word meaning changes pass them;
  proper nouns come from an English capitalization heuristic; weekday names are not checked; the
  content-word overlap rule is crude. Documented by mutation tests in `tests/test_mutations.py`
  (test code, not a measurement).
