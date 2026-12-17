"""Primary metrics (merged dev), all computed on the same claim lists for every arm.

Span level (character overlap). RAGTruth (Niu et al., ACL 2024, Section 5.3 "Span-level Detection",
https://arxiv.org/html/2401.00396) computes "the overlap between the detected span and human-labeled
span" and reports precision, recall and F1 "at the char-level". The paper gives no formula and no
aggregation rule, so ours is stated here: per response, predicted characters = union of the answer
spans of flagged claims; gold characters = union of the human spans. Counts are pooled over all
responses (micro): P = |pred & gold| / |pred|, R = |pred & gold| / |gold|.

Claim level. Only checkable claims (verdict != not_checkable). A claim is gold-unsupported if one of
its answer spans overlaps a human span, otherwise gold-supported.
  false-supported rate  share of gold-unsupported claims called supported
  false-alarm rate      share of gold-supported claims not called supported, by reason

Policies: strict = "unverified" is not supported; lenient = "unverified" counts as supported.

Confidence curve. Every judge (ours and the baseline) gives a verdict and a 1-5 confidence. Support
score: 5 + confidence if the judge said supported, else 6 - confidence. A claim is called supported
when its score >= t; t = 6 is the normal operating point. In arm (c) a claim the verifier refused
(hard failure; or a soft failure under the strict policy) is never called supported, at any t.
"""
from __future__ import annotations

import random

NEVER = float("-inf")
CLASS = {"name_missing": "names", "anchor_too_far": "anchors", "anchor_not_found": "anchors",
         "unresolved_reference": "pronouns", "entity_missing": "numbers/dates",
         "judge_missing_parts": "missing parts", "quote_not_found": "quote", "quote_wrong_doc": "quote",
         "quote_too_short": "quote", "no_quotes": "quote", "unknown_doc": "quote",
         "evidence_too_short": "evidence", "evidence_off_topic": "evidence"}
FLAG = ("unsupported", "contradicted")


def is_flagged(verdict, policy):
    return verdict in FLAG or (policy == "strict" and verdict == "unverified")


def is_supported(verdict, policy):
    return verdict == "supported" or (policy == "lenient" and verdict == "unverified")


def overlaps(spans, g):
    return any(s < g["end"] and g["start"] < e for s, e in spans)


def checkable_claims(rows):
    """[(row index, claim, gold_unsupported)] for every checkable claim."""
    return [(i, c, any(overlaps(c["spans"], g) for g in r["gold"]))
            for i, r in enumerate(rows) for c in r["report"]["claims"] if c["verdict"] != "not_checkable"]


def span_prf(rows, policy):
    hit = pred = gold = 0
    for r in rows:
        p = set()
        for c in r["report"]["claims"]:
            if is_flagged(c["verdict"], policy):
                for a, b in c["spans"]:
                    p.update(range(a, b))
        g = set()
        for s in r["gold"]:
            g.update(range(s["start"], s["end"]))
        hit += len(p & g); pred += len(p); gold += len(g)
    P = hit / pred if pred else 0.0
    R = hit / gold if gold else 0.0
    return {"precision": round(P, 3), "recall": round(R, 3), "f1": round(2 * P * R / (P + R), 3) if P + R else 0.0,
            "pred_chars": pred, "gold_chars": gold}


def false_alarm_reason(c, policy):
    if c["judge_verdict"] in FLAG:
        return "judge: " + c["judge_verdict"]
    if c["verdict"] == "unverified":
        return "verifier soft (unverified)"
    classes = sorted({CLASS.get(f["code"], "other") for f in c["failures"]})
    return "verifier hard: " + (classes[0] if len(classes) == 1 else "several")


def claim_metrics(rows, policy):
    cl = checkable_claims(rows)
    gu = [c for _, c, g in cl if g]
    gs = [c for _, c, g in cl if not g]
    fs = sum(is_supported(c["verdict"], policy) for c in gu)
    fa = [c for c in gs if not is_supported(c["verdict"], policy)]
    reasons = {}
    for c in fa:
        k = false_alarm_reason(c, policy)
        reasons[k] = reasons.get(k, 0) + 1
    return {"checkable_claims": len(cl), "gold_unsupported_claims": len(gu), "gold_supported_claims": len(gs),
            "false_supported": fs, "false_supported_rate": round(fs / len(gu), 3) if gu else None,
            "false_alarms": len(fa), "false_alarm_rate": round(len(fa) / len(gs), 3) if gs else None,
            "false_alarm_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]))}


# --- confidence curve ---------------------------------------------------------------------------

def support_score(c, arm, policy="strict"):
    conf = c.get("judge_confidence")
    if conf is None:
        return None
    s = 5 + conf if c["judge_verdict"] == "supported" else 6 - conf
    if arm == "c" and c["judge_verdict"] == "supported" and not is_supported(c["verdict"], policy):
        return NEVER      # refused by the verifier
    return s


THRESHOLDS = list(range(1, 12))


def curve_points(items):
    """items: [(score, gold_unsupported)] -> [(t, false_alarm_rate, false_supported_rate)]."""
    gu = [s for s, g in items if g]
    gs = [s for s, g in items if not g]
    out = []
    for t in THRESHOLDS:
        fa = sum(s < t for s in gs) / len(gs) if gs else 0.0
        fs = sum(s >= t for s in gu) / len(gu) if gu else 0.0
        out.append((t, fa, fs))
    return out


def fs_at(points, fa_target):
    """False-supported rate at a given false-alarm rate, by linear interpolation along the curve
    (a mix of two neighbouring thresholds). None if fa_target is outside the curve's range."""
    pts = sorted({(fa, fs) for _, fa, fs in points})
    if not pts or fa_target < pts[0][0] - 1e-12 or fa_target > pts[-1][0] + 1e-12:
        return None
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= fa_target <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (fa_target - x0) / (x1 - x0)
    return pts[-1][1] if abs(pts[-1][0] - fa_target) < 1e-12 else pts[0][1]


def items_for(rows, arm, policy):
    return [(i, support_score(c, arm, policy), g) for i, c, g in checkable_claims(rows)]


def paired_bootstrap(rows_ours, arm, policy, rows_base, fa_target, n=1000, seed=20261218, base_arm="a"):
    """FS(ours) - FS(baseline) at the same false-alarm rate, resampling responses (both arms share
    responses and claims). Returns point estimate and 95% CI, plus the share of resamples where the
    target was outside a curve."""
    ours = items_for(rows_ours, arm, policy)
    base = items_for(rows_base, base_arm, "strict")
    by_o, by_b = {}, {}
    for i, s, g in ours:
        by_o.setdefault(i, []).append((s, g))
    for i, s, g in base:
        by_b.setdefault(i, []).append((s, g))
    idx = list(range(len(rows_ours)))

    def diff(sample):
        o = [x for i in sample for x in by_o.get(i, [])]
        b = [x for i in sample for x in by_b.get(i, [])]
        fo, fb = fs_at(curve_points(o), fa_target), fs_at(curve_points(b), fa_target)
        return None if fo is None or fb is None else (fo, fb, fo - fb)

    point = diff(idx)
    rng = random.Random(seed)
    ds = [diff([rng.choice(idx) for _ in idx]) for _ in range(n)]
    ok = sorted(d[2] for d in ds if d is not None)
    ci = [round(ok[int(0.025 * len(ok))], 3), round(ok[max(0, int(0.975 * len(ok)) - 1)], 3)] if ok and point else None
    return {"false_alarm_rate": round(fa_target, 3),
            "fs_ours": round(point[0], 3) if point else None, "fs_baseline": round(point[1], 3) if point else None,
            "diff": round(point[2], 3) if point else None, "diff_ci95": ci,
            "resamples_out_of_range": n - len(ok)}


# --- matched rates on operating thresholds only (added 2026-12-16, after the test run) ------------

MIN_T = 6   # below this a curve calls claims the judge said were unsupported "supported"


def _by_row(items):
    d = {}
    for i, s, g in items:
        d.setdefault(i, []).append((s, g))
    return d


def paired_bootstrap_operating(rows_o, arm_o, rows_b, arm_b, fa_target, n=1000, seed=20261220, min_t=MIN_T):
    """Like paired_bootstrap, but each curve is used only at thresholds t >= min_t, where a claim is
    called supported only if the judge said "supported". A false-alarm rate a system reaches only at
    lower thresholds is "not reachable". Interpolation between neighbouring thresholds as in fs_at;
    no extrapolation. Resamples where either curve can't reach the target are counted and left out."""
    bo = _by_row(items_for(rows_o, arm_o, "strict"))
    bb = _by_row(items_for(rows_b, arm_b, "strict"))

    def at(sample):
        co = [p for p in curve_points([x for j in sample for x in bo.get(j, [])]) if p[0] >= min_t]
        cb = [p for p in curve_points([x for j in sample for x in bb.get(j, [])]) if p[0] >= min_t]
        return fs_at(co, fa_target), fs_at(cb, fa_target)
    idx = list(range(len(rows_o)))
    fo, fb = at(idx)
    rng = random.Random(seed)
    ds = []
    for _ in range(n):
        a, b = at([rng.choice(idx) for _ in idx])
        if a is not None and b is not None:
            ds.append(a - b)
    ds.sort()
    out = {"false_alarm_rate": round(fa_target, 3),
           "fs_ours": round(fo, 3) if fo is not None else "not reachable",
           "fs_base": round(fb, 3) if fb is not None else "not reachable"}
    if fo is not None and fb is not None:
        out["diff"] = round(fo - fb, 3)
        out["diff_ci95"] = ([round(ds[int(0.025 * len(ds))], 3), round(ds[max(0, int(0.975 * len(ds)) - 1)], 3)]
                            if ds else None)
    out["resamples_not_reachable"] = n - len(ds)
    return out
