from groundcheck.normalize import normalize


def test_curly_and_straight_apostrophes_compare_equal(ex):
    # RAGTruth 5570: the source has "hasn’t" (curly), the response "hasn't" (straight).
    assert normalize(ex["duggar_source"]).text.endswith(normalize(ex["duggar_response"]).text)


def test_offsets_map_back_to_original_characters(ex):
    src = ex["duggar_source"]
    n = normalize(src)
    i = n.text.index("hasn't")
    a, b = n.span(i, i + len("hasn't"))
    assert src[a:b] == "hasn’t"  # original curly apostrophe preserved


def test_whitespace_runs_collapse_and_offsets_cover_them():
    text = "Will the UN\n\n  be able"
    n = normalize(text)
    assert n.text == "will the un be able"
    a, b = n.span(0, len(n.text))
    assert text[a:b] == text


def test_dashes_and_case():
    assert normalize("Bergen–Belsen — CAMP").text == normalize("bergen-belsen - camp").text


def test_nothing_else_changes():
    # punctuation and numbers are untouched: "$1.2m" is not "$1.2 million" at this layer
    assert normalize("$1.2m").text == "$1.2m"
    assert normalize("17.2%").text != normalize("17.2 percent").text
