# Demo: Old Faithful (National Park Service page)

**Source.** "Old Faithful", Yellowstone National Park, U.S. National Park Service:
https://www.nps.gov/yell/planyourvisit/exploreoldfaithful.htm. Retrieved 2026-12-16 (the page
says "Last updated: May 20, 2025"). Raw HTML sha256
`919960d96be8d216ad15c3bfbf89cfa37240d55d6309c15a3149aa23b7b390b9` (not committed).
`source/nps-old-faithful.txt` is the page's visible main text, from "Watch Old Faithful Geyser" to
the end of its FAQ, made by `demo/extract_text.py`; the live eruption-prediction widget
("Loading…") is left out. Nothing else was changed.

**Terms.** The NPS states that material it creates "is generally considered in the public domain"
(17 U.S.C. §§ 101, 105) and asks for credit as the source: https://www.nps.gov/aboutus/disclaimer.htm,
read 2026-12-16. Source: National Park Service. No claim to original U.S. Government works.

**Answer.** `answer.txt` is Claude Haiku 5.5's reply exactly as returned, from `demo/make_answer.py q2`.
The exact system prompt, question and settings are in `prompt.json`. Every attempt is in
`attempts.jsonl`:

| attempt | question | outcome |
|---|---|---|
| 1 | q1 (visiting with kids: eruptions, height, lodging, what to see) | stopped at max_tokens=1024 (adaptive thinking is on by default); not kept |
| 2 | q1, max_tokens=4096 | 39 claims: 38 supported, 1 not checkable. No unsupported claim, so not used as the demo; kept in `attempts/q1/` |
| 3 | q2 (name, water temperature, comparison with other geysers) | **the demo**: 16 claims, 12 supported, 3 unsupported, 1 contradicted |

**What the demo shows (read with the report).** None of the four flagged claims is an invented fact
about the geyser; all four are statements about what the page says.
- "The page doesn't say how Old Faithful got its name" is true, but it is flagged unsupported: the
  judge said supported (confidence 4) and the quote rule overrode it, because absence can't be
  quoted. This is a false alarm by design; claims of absence will always be flagged.
- "The page doesn't compare Old Faithful's temperature to other geysers" — the same case.
- "The page compares eruption patterns of Old Faithful and other geysers" — the judge's call
  (unsupported, confidence 3); the page lists them but does not set them side by side.
- "The page gives no details about Castle, Grand, Daisy, and Riverside geysers" — judged
  contradicted (confidence 3) with a quote that only names them. Naming is not detail, so this
  quote is weak evidence; it is the case the report's note is for: read the quote.

**Files.** `report.json` and `report.html` were produced by

    groundcheck check --answer demo/old-faithful/answer.txt --sources demo/old-faithful/source \
        --json demo/old-faithful/report.json --html demo/old-faithful/report.html --max-cost 0.25

Cost: answer attempts $0.0028 in total; groundcheck run $0.0100 (18 calls).
