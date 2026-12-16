# groundcheck

Work in progress. Test results: results/test/test-results.json (run once, per TEST_PLAN.md).

<!-- Draft sections, filled in at Milestone 6. -->

## How it decides (draft)

An answer is split into claims. Claude Haiku 5.5 judges each claim against the full source text
(BM25 passages if the sources exceed 30K tokens) and gives a verdict (supported / contradicted /
unsupported), a 1-5 confidence and verbatim quotes. One deterministic rule overrides it: "supported"
or "contradicted" needs at least one quote that code finds word for word in the document it cites;
otherwise the claim is "unsupported". Only verified quotes are shown; the others are dropped and
logged with the reason. Claims the splitter marks as greetings, statements about the answer itself
or the author's own opinions are "not_checkable".

## Command line (draft)

    pip install -e '.[llm]'
    ant auth login            # or set ANTHROPIC_API_KEY
    groundcheck check --answer answer.txt --sources docs/ --html report.html --json report.json

Options: `--model` (default `claude-haiku-5-5`), `--max-cost` (default $1.00 per run),
`--min-confidence {any,4,5}` (judge confidence needed for "supported"; default any),
`--fail-under RATE` (share of checkable claims that must be supported). Sources: `.txt`, `.md`,
text-based `.pdf` (no OCR), as files or directories. Calls are cached in `.cache/llm/` and logged
(tokens and cost only) in `usage/usage.jsonl` under the current directory.

| exit code | meaning |
|---|---|
| 0 | checked; grounded rate ≥ `--fail-under`, or no `--fail-under` given |
| 1 | checked; grounded rate below `--fail-under` |
| 2 | usage or input error (bad arguments, missing/unreadable files, PDF without text) |
| 3 | stopped by a cost limit (`--max-cost` or the project cap); no report written |
| 4 | API error (authentication, network, refusal); no report written |

The HTML report is one self-contained file: the answer with each claim marked by verdict (text
label, symbol and underline style, not colour alone), uncovered text greyed and labelled "not
checked", and for each claim the judge's confidence, any rule that changed the verdict, and its
verified quotes highlighted in the source. Identical claims are shown once (display only).

## Demo (draft)

`demo/old-faithful/`: a National Park Service page (public domain; URL and retrieval date in
`demo/old-faithful/README.md`) and a real, unedited Claude Haiku 5.5 answer about it. The answer
gets 12 supported, 3 unsupported and 1 contradicted claims; all four flags are statements about
what the page says, and one of them is a true statement flagged by design (see Limitations).
Every attempt, including the one that produced no flags, is recorded there.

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
- **Claims that something is absent are always flagged.** "The page doesn't say how Old Faithful
  got its name" can be true, but no quote can show an absence, so the quote rule makes it
  "unsupported" (see the demo).
- **Claim-level gold is projected from human spans** in RAGTruth, so a true claim inside a long
  labelled span counts as a hallucination, and errors the annotators missed count as false alarms.
- **Dev was tuned on heavily** (results/dev/NOTE.md). Only the test numbers are held out.
- **Library checks** (not used in verdicts): negation and other same-word meaning changes pass them;
  proper nouns come from an English capitalization heuristic; weekday names are not checked; the
  content-word overlap rule is crude. Documented by mutation tests in `tests/test_mutations.py`
  (test code, not a measurement).
