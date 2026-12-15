# groundcheck

Work in progress. No results yet.

<!-- Draft sections, filled in at Milestone 6. -->

## Limitations (draft)

- **Negation and other same-word meaning changes pass the deterministic checks.** "Heavy drinking
  rose 17.2 percent" vs "did not rise 17.2 percent" keeps every word and number, so the quote and
  entity checks both pass. Only the LLM judge can catch these. Documented by mutation tests in
  `tests/test_mutations.py` (test code, not a measurement).
- **Pronouns.** A claim with a third-person pronoun and no proper noun cannot be "supported"
  (`unresolved_reference`). A claim that names something else but leaves the subject as a pronoun
  ("Their net worth was $2.1 billion, according to Forbes") is not caught by this backstop; the
  claim splitter is asked to resolve pronouns.
- **Weekday names are not checked** ("on Monday" vs "on Tuesday"): they are treated as ordinary
  words, because sentence-initial and incidental weekday mentions would otherwise block support.
- **Proper nouns come from a capitalization heuristic** (English only). A sentence-initial ordinary
  word not in the common-word list (e.g. "Heavy drinking ...") is treated as a proper noun and must
  appear in the evidence; this errs strict.
- **The content-word overlap rule is crude** (first-5-letter stems, at least one shared word). It
  stops quotes that hold only the claim's numbers or are about something else; it is not a meaning
  check.
