"""CLI and HTML report, offline: real RAGTruth excerpts as sources, scripted judge outputs (no API).
Strings marked "mutation" are edits made for this file: test code, never used in any metric."""
import json
import re

import pytest

from groundcheck import cli
from groundcheck.pipeline import check
from groundcheck.report_html import NOTE, render, view_model
from groundcheck.sources import SourceError, load_sources
from groundcheck.types import Source
from test_final_config import _Fake

ANSWER = ("Rurik Jutting, a 29-year-old Briton, was charged with two counts of murder. "
          "He was charged with three counts of murder. Thanks for reading!")   # second sentence: mutation


def _claims(answer):
    a, b, c = answer.split(". ")
    return [{"claim": a + ".", "checkable": True, "answer_spans": [a + "."]},
            {"claim": b + ".", "checkable": True, "answer_spans": [b + "."]},
            {"claim": a + ".", "checkable": True, "answer_spans": [a + "."]},      # duplicate claim text
            {"claim": c, "checkable": False, "answer_spans": [c]}]


def _judgments(src):
    q = "was charged with two counts of murder"
    assert q in src
    sup = {"quotes": [{"doc_id": "article.txt", "text": src}], "verdict": "supported", "confidence": 5}
    uns = {"quotes": [{"doc_id": "article.txt", "text": q},
                      {"doc_id": "article.txt", "text": "charged with three counts"}],   # mutation: not in source
           "verdict": "unsupported", "confidence": 4}
    return [sup, dict(sup), uns]     # judge calls follow answer order: claim 1, its duplicate, claim 2


@pytest.fixture
def files(tmp_path, ex):
    docs = tmp_path / "docs"; docs.mkdir()
    (docs / "article.txt").write_text(ex["jutting_source"])
    (docs / "ignored.csv").write_text("not a source")
    ans = tmp_path / "answer.txt"; ans.write_text(ANSWER)
    return tmp_path, docs, ans


def _run(files, ex, *extra):
    tmp, docs, ans = files
    fake = _Fake(_claims(ANSWER), _judgments(ex["jutting_source"]))
    code = cli.main(["check", "--answer", str(ans), "--sources", str(docs), "--json", str(tmp / "r.json"),
                     "--html", str(tmp / "r.html"), *extra], llm=fake)
    return code, json.loads((tmp / "r.json").read_text()), (tmp / "r.html").read_text()


def test_cli_writes_reports_and_exit_codes(files, ex):
    code, rep, page = _run(files, ex)
    assert code == 0
    assert [c["verdict"] for c in rep["claims"]] == ["supported", "supported", "unsupported", "not_checkable"]
    assert rep["counts"]["dropped_quotes"] == 1
    assert NOTE in page
    assert _run(files, ex, "--fail-under", "0.9")[0] == 1          # 2 of 3 checkable supported
    assert _run(files, ex, "--fail-under", "0.6")[0] == 0


def test_cli_min_confidence(files, ex):
    _, rep, _ = _run(files, ex, "--min-confidence", "5")
    assert rep["config"]["min_confidence"] == 5


def test_cli_input_errors(tmp_path, capsys):
    assert cli.main(["check", "--answer", str(tmp_path / "missing.txt"), "--sources", str(tmp_path)]) == 2
    (tmp_path / "a.txt").write_text("x")
    assert cli.main(["check", "--answer", str(tmp_path / "a.txt"), "--sources", str(tmp_path / "nope")]) == 2
    assert cli.main(["check", "--answer", str(tmp_path / "a.txt"), "--sources", str(tmp_path), "--fail-under", "90"]) == 2
    with pytest.raises(SystemExit) as e:
        cli.main(["check", "--answer", "a.txt", "--sources", "d", "--min-confidence", "3"])
    assert e.value.code == 2


def test_load_sources(tmp_path):
    (tmp_path / "b.md").write_text("# B\ntext")
    (tmp_path / "a.txt").write_text("text a")
    (tmp_path / "skip.csv").write_text("x")
    assert [s.id for s in load_sources([tmp_path])] == ["a.txt", "b.md"]
    (tmp_path / "empty.txt").write_text("  \n")
    with pytest.raises(SourceError, match="empty"):
        load_sources([tmp_path / "empty.txt"])


def test_pdf_without_text_is_an_error(tmp_path):
    pypdf = pytest.importorskip("pypdf")
    w = pypdf.PdfWriter(); w.add_blank_page(width=200, height=200)
    with open(tmp_path / "scan.pdf", "wb") as f:
        w.write(f)
    with pytest.raises(SourceError, match="no extractable text"):
        load_sources([tmp_path / "scan.pdf"])


def _report(ex):
    srcs = [Source("article.txt", ex["jutting_source"])]
    rep = check(ANSWER, {"article.txt": ex["jutting_source"]},
                llm=_Fake(_claims(ANSWER), _judgments(ex["jutting_source"]))).to_dict()
    return rep, srcs


def test_html_dedupes_for_display_only(ex):
    rep, srcs = _report(ex)
    vm = view_model(rep, srcs)
    assert vm["claims_total"] == 4 and vm["shown"] == 3
    assert [g["count"] for g in vm["claims"]] == [1 if g["verdict"] != "supported" else 2 for g in vm["claims"]]
    assert vm["counts"]["supported"] == 2                     # counts are from the report, not the merged list


def test_html_shows_only_verified_quotes(ex):
    rep, srcs = _report(ex)
    page = render(rep, srcs)
    vm = view_model(rep, srcs)
    unsup = [g for g in vm["claims"] if g["verdict"] == "unsupported"][0]
    shown = [ex["jutting_source"][e["start"]:e["end"]] for e in unsup["evidence"]]
    assert shown == ["was charged with two counts of murder"]
    assert unsup["dropped"] == {"quote_not_found": 1}
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1))
    quotes_in_data = [q for g in data["claims"] for q in g.get("evidence", [])]
    assert all(set(q) == {"doc_id", "start", "end"} for q in quotes_in_data)   # offsets only; no free quote text
    assert "closest evidence, not proof" in page.lower()


def test_html_offsets_are_utf16_and_script_is_safe():
    src = "Intro 🙂 line. The pilot said </script><b>x</b> was fine."      # emoji = 2 UTF-16 units
    q = "The pilot said </script><b>x</b> was fine."
    rep = {"answer": "😀 Pilot fine.", "claims": [{"claim": "Pilot fine.", "spans": [[2, 13]], "verdict": "supported",
           "judge_confidence": 5, "judge_verdict": "supported", "evidence": [{"doc_id": "d", "start": src.index(q), "end": len(src)}],
           "failures": [], "dropped_quotes": []}], "unchecked": [], "config": {}, "usage": {}, "counts": {}}
    vm = view_model(rep, [Source("d", src)])
    assert vm["claims"][0]["spans"] == [[3, 14]]
    e = vm["claims"][0]["evidence"][0]
    assert e["start"] == src.index(q) + 1
    page = render(rep, [Source("d", src)])
    body = page.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert "</script>" not in body and "<\\/script>" in body
