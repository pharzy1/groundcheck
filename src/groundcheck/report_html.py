"""One self-contained HTML file for a groundcheck report (no network, inline CSS/JS).

Display-only choices, none of which change verdicts, counts or metrics:
- identical claims (same text after case/space folding, same verdict) are shown once, with a count;
- offsets are converted from Python code points to UTF-16 units for the browser;
- report data is embedded as JSON and rendered with textContent only (never innerHTML).
Only verified quotes are shown. Dropped quotes are counted by reason, never displayed.
"""
from __future__ import annotations

import html
import json
import re

from .types import Source

NOTE = ("Every quote shown exists word for word in the source. "
        "A quote existing doesn't prove it supports the claim; read it.")
SEVERITY = {"contradicted": 3, "unsupported": 2, "supported": 1, "not_checkable": 0}


def _u16(text: str):
    """Code-point offset -> UTF-16 offset, for one text."""
    if text.isascii():
        return lambda i: i
    table = [0]
    for ch in text:
        table.append(table[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return lambda i: table[i]


def _key(claim: str) -> str:
    return re.sub(r"\s+", " ", claim.casefold()).strip()


def view_model(report: dict, sources: list[Source]) -> dict:
    """The data the page renders. Pure function of the report and source texts."""
    ans16 = _u16(report["answer"])
    src16 = {s.id: _u16(s.text) for s in sources}
    groups: dict[tuple, dict] = {}
    for c in report["claims"]:
        k = (_key(c["claim"]), c["verdict"])
        g = groups.get(k)
        if g is None:
            g = groups[k] = {
                "text": c["claim"], "verdict": c["verdict"], "confidence": c.get("judge_confidence"),
                "judge_verdict": c.get("judge_verdict"), "reason": c.get("reason") or "",
                "overrides": [f.get("message") or f["code"] for f in c.get("failures") or []],
                "evidence": [], "spans": [], "count": 0, "dropped": {}}
        g["count"] += 1
        for a, b in c["spans"]:
            span = [ans16(a), ans16(b)]
            if span not in g["spans"]:
                g["spans"].append(span)
        for e in c.get("evidence") or []:
            f = src16.get(e["doc_id"])
            if f is None:
                continue
            ev = {"doc_id": e["doc_id"], "start": f(e["start"]), "end": f(e["end"])}
            if ev not in g["evidence"]:
                g["evidence"].append(ev)
        for q in c.get("dropped_quotes") or []:
            g["dropped"][q["code"]] = g["dropped"].get(q["code"], 0) + 1
    claims = sorted(groups.values(), key=lambda g: (min(s[0] for s in g["spans"]) if g["spans"] else 10**9))
    for i, g in enumerate(claims, 1):
        g["n"] = i
    rate = None
    checkable = [c for c in report["claims"] if c["verdict"] != "not_checkable"]
    if checkable:
        rate = sum(c["verdict"] == "supported" for c in checkable) / len(checkable)
    counts = {v: sum(c["verdict"] == v for c in report["claims"]) for v in SEVERITY}
    return {
        "answer": report["answer"],
        "claims": claims,
        "unchecked": [[ans16(u["start"]), ans16(u["end"])] for u in report.get("unchecked") or []],
        "sources": [{"id": s.id, "text": s.text} for s in sources],
        "counts": counts, "claims_total": len(report["claims"]), "shown": len(claims),
        "grounded_rate": rate,
        "model": report.get("config", {}).get("model"),
        "min_confidence": report.get("config", {}).get("min_confidence", 1),
        "cost_usd": report.get("usage", {}).get("cost_usd"),
        "dropped_quotes": report.get("counts", {}).get("dropped_quotes", 0),
        "judge_input": report.get("counts", {}).get("judge_input"),
        "note": NOTE,
    }


def render(report: dict, sources: list[Source], title: str = "groundcheck report") -> str:
    data = json.dumps(view_model(report, sources), ensure_ascii=False)
    data = data.replace("</", "<\\/").replace("<!--", "<\\!--")   # cannot close the script element
    return (_PAGE.replace("{{TITLE}}", html.escape(title))
                 .replace("{{NOTE}}", html.escape(NOTE))
                 .replace("{{DATA}}", data))


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{TITLE}}</title>
<style>
:root {
  --ink: #1b1b1b; --muted: #5c5c5c; --line: #d4d4d4; --paper: #ffffff; --panel: #f6f6f4;
  --sup-bg: #dcebf7; --sup-line: #0060a0;      /* Okabe-Ito blue, darkened for contrast */
  --uns-bg: #fde4cc; --uns-line: #b34700;      /* Okabe-Ito vermillion, darkened */
  --con-bg: #f6d5e7; --con-line: #8e2a63;      /* Okabe-Ito reddish purple, darkened */
  --nc-line: #6f6f6f; --focus: #000000;
  --ev-bg: #fff1a8; --ev-cur: #ffd84d;
}
* { box-sizing: border-box; }
body { margin: 0; font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--ink); background: var(--paper); }
header { padding: 16px 20px 12px; border-bottom: 1px solid var(--line); }
h1 { font-size: 1.25rem; margin: 0 0 6px; }
h2 { font-size: 1rem; margin: 0 0 8px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }
.meta { color: var(--muted); font-size: .875rem; margin: 0; }
.note { margin: 10px 0 0; padding: 8px 12px; border-left: 4px solid var(--ink); background: var(--panel); font-size: .9375rem; }
.summary { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 0; padding: 0; list-style: none; }
main { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 0; }
section { padding: 16px 20px; min-width: 0; }
#left { border-right: 1px solid var(--line); }
.answer { white-space: pre-wrap; overflow-wrap: anywhere; font-size: 1.0625rem; line-height: 1.8; }
.seg { cursor: pointer; border-radius: 2px; padding: 1px 0; }
.seg:focus-visible, .claim:focus-visible, .ev-btn:focus-visible { outline: 3px solid var(--focus); outline-offset: 2px; }
.v-supported { background: var(--sup-bg); border-bottom: 2px solid var(--sup-line); }
.v-unsupported { background: var(--uns-bg); border-bottom: 3px dashed var(--uns-line); }
.v-contradicted { background: var(--con-bg); border-bottom: 4px double var(--con-line); }
.v-not_checkable { border-bottom: 2px dotted var(--nc-line); }
.seg.active { outline: 2px solid var(--ink); }
.unchecked { color: var(--muted); background: repeating-linear-gradient(135deg, #eeeeee 0 6px, #f8f8f8 6px 12px); }
.tag { display: inline-block; font-size: .6875rem; line-height: 1; padding: 3px 5px; margin: 0 2px; border-radius: 3px;
       border: 1px solid currentColor; vertical-align: 2px; font-weight: 600; white-space: nowrap; }
.unchecked-tag { color: var(--muted); }
.badge { display: inline-flex; align-items: center; gap: 4px; font-size: .8125rem; font-weight: 600; padding: 2px 7px;
         border-radius: 3px; white-space: nowrap; }
.badge.v-supported, .badge.v-unsupported, .badge.v-contradicted { border-bottom-width: 3px; }
.badge.v-not_checkable { background: #ededed; }
.legend { display: flex; flex-wrap: wrap; gap: 6px; margin: 12px 0 0; font-size: .8125rem; }
ol.claims { list-style: none; padding: 0; margin: 16px 0 0; }
.claim { display: grid; grid-template-columns: auto 1fr; gap: 4px 10px; align-items: start; width: 100%; text-align: left;
         background: none; border: 0; border-top: 1px solid var(--line); padding: 8px 4px; font: inherit; color: inherit; cursor: pointer; }
.claim[aria-pressed="true"] { background: var(--panel); }
.claim .num { color: var(--muted); font-variant-numeric: tabular-nums; }
.claim .badge { grid-column: 2; justify-self: start; }
#detail { background: var(--panel); border: 1px solid var(--line); padding: 12px 14px; border-radius: 4px; }
#detail p { margin: 6px 0; }
#detail .claim-text { font-weight: 600; }
.ev-list { list-style: none; margin: 8px 0 0; padding: 0; }
.ev-btn { font: inherit; font-size: .875rem; background: var(--paper); border: 1px solid var(--line); border-radius: 3px; padding: 4px 8px; margin: 3px 4px 0 0; cursor: pointer; }
.closest { font-weight: 700; color: var(--uns-line); }
.sources { margin-top: 16px; }
.src { border: 1px solid var(--line); border-radius: 4px; margin: 0 0 14px; }
.src h3 { font-size: .875rem; margin: 0; padding: 6px 10px; background: var(--panel); border-bottom: 1px solid var(--line); font-family: ui-monospace, Menlo, monospace; }
.src-text { white-space: pre-wrap; overflow-wrap: anywhere; padding: 10px; max-height: 60vh; overflow: auto; font-size: .9375rem; }
mark { background: var(--ev-bg); outline: 1px solid #b59a00; color: inherit; }
mark.current { background: var(--ev-cur); outline: 2px solid var(--ink); }
.empty { color: var(--muted); font-style: italic; }
#detail .by-design { color: var(--muted); font-size: .875rem; border-top: 1px solid var(--line); padding-top: 6px; margin-top: 10px; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
@media (max-width: 760px) {
  main { grid-template-columns: 1fr; }
  #left { border-right: 0; border-bottom: 1px solid var(--line); }
  header, section { padding-left: 14px; padding-right: 14px; }
  .src-text { max-height: 50vh; }
}
@media print { .src-text { max-height: none; } }
</style>
</head>
<body>
<header>
  <h1>{{TITLE}}</h1>
  <p class="meta" id="meta"></p>
  <ul class="summary" id="summary" aria-label="Verdict counts"></ul>
  <p class="note" role="note">{{NOTE}}</p>
</header>
<main>
  <section id="left" aria-labelledby="h-answer">
    <h2 id="h-answer">Answer</h2>
    <div class="answer" id="answer"></div>
    <div class="legend" id="legend" aria-label="Legend"></div>
    <h2 style="margin-top:20px">Claims</h2>
    <ol class="claims" id="claims"></ol>
  </section>
  <section id="right" aria-labelledby="h-detail">
    <h2 id="h-detail">Selected claim</h2>
    <div id="detail" aria-live="polite"><p class="empty">Select a claim in the answer or the list.</p></div>
    <div class="sources">
      <h2>Sources</h2>
      <div id="sources"></div>
    </div>
  </section>
</main>
<script type="application/json" id="data">{{DATA}}</script>
<script>
(function () {
  "use strict";
  var D = JSON.parse(document.getElementById("data").textContent);
  var LABEL = {supported: "Supported", unsupported: "Unsupported", contradicted: "Contradicted", not_checkable: "Not checkable"};
  var SYMBOL = {supported: "✓", unsupported: "?", contradicted: "✗", not_checkable: "–"};
  var EXPLAIN = "No model explanation is shown by design; verdicts rest on the verified quotes above.";
  var SEV = {contradicted: 3, unsupported: 2, supported: 1, not_checkable: 0};

  function el(tag, attrs, text) {
    var e = document.createElement(tag);
    if (attrs) for (var k in attrs) { if (k === "class") e.className = attrs[k]; else e.setAttribute(k, attrs[k]); }
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  }
  function badge(v, extra) {
    var b = el("span", {"class": "badge v-" + v});
    b.textContent = SYMBOL[v] + " " + LABEL[v] + (extra || "");
    return b;
  }

  // header
  var meta = [];
  if (D.model) meta.push("Model: " + D.model);
  meta.push("Minimum confidence for supported: " + (D.min_confidence > 1 ? D.min_confidence : "any"));
  if (D.judge_input) meta.push("Judge input: " + (D.judge_input === "full_source" ? "full source text" : "BM25 passages"));
  if (D.cost_usd !== null && D.cost_usd !== undefined) meta.push("API cost: $" + Number(D.cost_usd).toFixed(4));
  document.getElementById("meta").textContent = meta.join(" · ");
  var sum = document.getElementById("summary");
  ["supported", "unsupported", "contradicted", "not_checkable"].forEach(function (v) {
    var li = el("li"); li.appendChild(badge(v, ": " + D.counts[v])); sum.appendChild(li);
  });
  var rate = el("li", {"class": "badge"},
    "Grounded: " + (D.grounded_rate === null ? "n/a" : Math.round(100 * D.grounded_rate) + "% of checkable claims"));
  sum.appendChild(rate);
  if (D.shown < D.claims_total) sum.appendChild(el("li", {"class": "badge"}, D.claims_total + " claims, " + D.shown + " shown (identical claims merged)"));
  if (D.dropped_quotes) sum.appendChild(el("li", {"class": "badge"}, D.dropped_quotes + " quote(s) dropped: not found word for word"));

  var legend = document.getElementById("legend");
  ["supported", "unsupported", "contradicted", "not_checkable"].forEach(function (v) { legend.appendChild(badge(v)); });
  var ul = el("span", {"class": "badge unchecked"}, "Not checked (no claim covers it)"); legend.appendChild(ul);

  // answer segments: cut at every claim span and unchecked-region boundary
  var A = D.answer, cuts = {0: 1};
  cuts[A.length] = 1;
  D.claims.forEach(function (c) { c.spans.forEach(function (s) { cuts[s[0]] = 1; cuts[s[1]] = 1; }); });
  D.unchecked.forEach(function (s) { cuts[s[0]] = 1; cuts[s[1]] = 1; });
  var pts = Object.keys(cuts).map(Number).sort(function (a, b) { return a - b; });
  var ans = document.getElementById("answer"), segsByClaim = {};
  var lastSegOf = {};
  for (var i = 0; i + 1 < pts.length; i++) {
    var a = pts[i], b = pts[i + 1], piece = A.slice(a, b);
    var covering = D.claims.filter(function (c) { return c.spans.some(function (s) { return s[0] <= a && b <= s[1]; }); });
    var unchecked = D.unchecked.some(function (s) { return s[0] <= a && b <= s[1]; });
    if (covering.length) {
      covering.sort(function (x, y) { return SEV[y.verdict] - SEV[x.verdict] || x.n - y.n; });
      var top = covering[0];
      var s = el("span", {"class": "seg v-" + top.verdict, tabindex: "0", role: "button",
                          "aria-label": "Claim " + top.n + ", " + LABEL[top.verdict] + ": " + piece.trim()}, piece);
      s.dataset.claims = covering.map(function (c) { return c.n; }).join(",");
      s.addEventListener("click", function (ev) { select(Number(ev.currentTarget.dataset.claims.split(",")[0])); });
      s.addEventListener("keydown", function (ev) { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); select(Number(ev.currentTarget.dataset.claims.split(",")[0])); } });
      ans.appendChild(s);
      covering.forEach(function (c) { (segsByClaim[c.n] = segsByClaim[c.n] || []).push(s); lastSegOf[c.n] = s; });
    } else if (unchecked && piece.trim()) {
      var u = el("span", {"class": "unchecked"}, piece);
      ans.appendChild(u);
      ans.appendChild(el("span", {"class": "tag unchecked-tag"}, "not checked"));
    } else {
      ans.appendChild(document.createTextNode(piece));
    }
  }
  // verdict symbol + claim number after each claim's last segment (text, not colour alone)
  D.claims.slice().reverse().forEach(function (c) {   // reverse: markers on one segment end up in claim order
    var s = lastSegOf[c.n];
    if (!s) return;
    var t = el("span", {"class": "tag", "aria-hidden": "true"}, SYMBOL[c.verdict] + c.n);
    s.parentNode.insertBefore(t, s.nextSibling);
  });

  // claim list
  var list = document.getElementById("claims"), buttons = {};
  D.claims.forEach(function (c) {
    var li = el("li");
    var b = el("button", {"class": "claim", type: "button", "aria-pressed": "false"});
    b.appendChild(el("span", {"class": "num"}, c.n + "."));
    b.appendChild(el("span", null, c.text + (c.count > 1 ? "  (×" + c.count + ", identical)" : "")));
    b.appendChild(badge(c.verdict, c.confidence ? " · confidence " + c.confidence + "/5" : ""));
    b.addEventListener("click", function () { select(c.n); });
    li.appendChild(b); list.appendChild(li); buttons[c.n] = b;
  });

  // sources with every verified quote marked; marks indexed by claim
  var srcBox = document.getElementById("sources"), marks = {};
  var evByDoc = {};
  D.claims.forEach(function (c) { c.evidence.forEach(function (e, k) { (evByDoc[e.doc_id] = evByDoc[e.doc_id] || []).push({c: c.n, k: k, s: e.start, e: e.end}); }); });
  D.sources.forEach(function (src) {
    var box = el("div", {"class": "src"});
    box.appendChild(el("h3", null, src.id));
    var body = el("div", {"class": "src-text", tabindex: "0", "aria-label": "Source " + src.id});
    var evs = evByDoc[src.id] || [], cut = {0: 1};
    cut[src.text.length] = 1;
    evs.forEach(function (e) { cut[e.s] = 1; cut[e.e] = 1; });
    var p = Object.keys(cut).map(Number).sort(function (a, b) { return a - b; });
    for (var j = 0; j + 1 < p.length; j++) {
      var x = p[j], y = p[j + 1], txt = src.text.slice(x, y);
      var on = evs.filter(function (e) { return e.s <= x && y <= e.e; });
      if (!on.length) { body.appendChild(document.createTextNode(txt)); continue; }
      var m = el("mark", null, txt);
      m.dataset.claims = on.map(function (e) { return e.c; }).join(",");
      body.appendChild(m);
      on.forEach(function (e) { var key = e.c + ":" + e.k; (marks[key] = marks[key] || []).push(m); });
    }
    box.appendChild(body); srcBox.appendChild(box);
  });
  // only the selected claim's quotes are highlighted
  function showMarksFor(n) {
    var all = srcBox.querySelectorAll("mark");
    for (var i = 0; i < all.length; i++) {
      var mine = all[i].dataset.claims.split(",").indexOf(String(n)) >= 0;
      all[i].className = mine ? "" : "off";
      all[i].style.background = mine ? "" : "transparent";
      all[i].style.outline = mine ? "" : "none";
    }
  }
  showMarksFor(-1);

  function goto(n, k, quiet) {
    var ms = marks[n + ":" + k] || [];
    var cur = srcBox.querySelectorAll("mark.current");
    for (var i = 0; i < cur.length; i++) cur[i].classList.remove("current");
    ms.forEach(function (m) { m.classList.add("current"); });
    if (!ms[0]) return;
    if (quiet) {   // on page load: scroll only inside the source box, not the page
      var box = ms[0].closest(".src-text");
      box.scrollTop = ms[0].offsetTop - box.offsetTop - box.clientHeight / 3;
    } else {
      ms[0].scrollIntoView({block: "center", behavior: "smooth"});
    }
  }

  var select = function (n, quiet) {
    var c = D.claims[n - 1];
    Object.keys(buttons).forEach(function (k) { buttons[k].setAttribute("aria-pressed", String(Number(k) === n)); });
    var act = ans.querySelectorAll(".seg.active");
    for (var i = 0; i < act.length; i++) act[i].classList.remove("active");
    (segsByClaim[n] || []).forEach(function (s) { s.classList.add("active"); });
    showMarksFor(n);
    var d = document.getElementById("detail");
    d.textContent = "";
    d.appendChild(el("p", {"class": "claim-text"}, n + ". " + c.text));
    var line = el("p"); line.appendChild(badge(c.verdict));
    if (c.confidence) line.appendChild(document.createTextNode("  Judge confidence: " + c.confidence + "/5"));
    if (c.count > 1) line.appendChild(document.createTextNode("  · appears " + c.count + " times (identical claims merged for display)"));
    d.appendChild(line);
    if (c.judge_verdict && c.judge_verdict !== c.verdict) d.appendChild(el("p", null, "The judge said " + LABEL[c.judge_verdict] + "; the verdict was changed by a rule below."));
    if (c.reason) d.appendChild(el("p", null, "Judge's reason: " + c.reason));
    c.overrides.forEach(function (o) { d.appendChild(el("p", null, "Rule: " + o)); });
    var dropped = Object.keys(c.dropped);
    if (dropped.length) d.appendChild(el("p", null, "Quotes dropped (not shown): " + dropped.map(function (k) { return c.dropped[k] + " × " + k.replace(/_/g, " "); }).join(", ")));
    if (c.verdict === "not_checkable") d.appendChild(el("p", null, "The splitter marked this as not a factual claim about the sources, so it was not checked."));
    if (c.evidence.length) {
      var label;
      if (c.verdict === "unsupported") { label = el("p", {"class": "closest"}, "Closest evidence, not proof:"); }
      else if (c.verdict === "contradicted") { label = el("p", null, "Quotes the judge says conflict with the claim:"); }
      else { label = el("p", null, "Quotes the judge gave as evidence:"); }
      d.appendChild(label);
      var ulq = el("ul", {"class": "ev-list"});
      c.evidence.forEach(function (e, k) {
        var li = el("li");
        var srcText = D.sources.filter(function (s) { return s.id === e.doc_id; })[0].text;
        var q = srcText.slice(e.start, e.end);
        var btn = el("button", {"class": "ev-btn", type: "button"},
          "Show in " + e.doc_id + ": “" + (q.length > 90 ? q.slice(0, 87) + "…" : q) + "”" + (c.verdict === "unsupported" ? " (closest evidence, not proof)" : ""));
        btn.addEventListener("click", function () { goto(n, k); });
        li.appendChild(btn); ulq.appendChild(li);
      });
      d.appendChild(ulq);
      goto(n, 0, quiet || NARROW.matches);
    } else if (c.verdict !== "not_checkable") {
      d.appendChild(el("p", {"class": "empty"}, "No verified quote."));
    }
    if (c.verdict !== "not_checkable") d.appendChild(el("p", {"class": "by-design"}, EXPLAIN));
    var others = (segsByClaim[n] || []).map(function (s) { return s.dataset.claims.split(",").map(Number); })
      .reduce(function (a, b) { return a.concat(b); }, []).filter(function (m, i, arr) { return m !== n && arr.indexOf(m) === i; });
    if (others.length) {
      var p2 = el("p", null, "This text is also part of claim" + (others.length > 1 ? "s " : " "));
      others.forEach(function (m) {
        var ob = el("button", {"class": "ev-btn", type: "button"}, "#" + m + " (" + LABEL[D.claims[m - 1].verdict] + ")");
        ob.addEventListener("click", function () { select(m); });
        p2.appendChild(ob);
      });
      d.appendChild(p2);
    }
  };
  // phone width: the detail panel is below the answer, so bring it into view after a tap
  var NARROW = window.matchMedia("(max-width: 760px)");
  var _select = select;
  select = function (n, quiet) {
    _select(n, quiet);
    if (!quiet && NARROW.matches) document.getElementById("h-detail").scrollIntoView({block: "start", behavior: "smooth"});
  };
  if (D.claims.length) {
    var first = D.claims.filter(function (c) { return c.verdict === "contradicted" || c.verdict === "unsupported"; })[0] || D.claims[0];
    select(first.n, true);
  }
})();
</script>
</body>
</html>
"""
