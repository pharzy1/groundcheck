"""groundcheck command line.

  groundcheck check --answer a.txt --sources docs/ [--html r.html] [--json r.json]
                    [--model M] [--max-cost 1.00] [--min-confidence {any,4,5}] [--fail-under 0.9]
                    [--cache-dir DIR] [--ci]

CI mode (--ci, or the CI environment variable set by GitHub Actions and most CI services):
--max-cost must be given explicitly. --max-cost 0 is cache-only: every call must already be in
--cache-dir (commit that directory), no API key is needed, and a miss exits 3 without spending.

Exit codes:
  0  checked; grounded rate >= --fail-under (or no --fail-under given)
  1  checked; grounded rate below --fail-under
  2  usage or input error (bad arguments, missing or unreadable files, PDF without text)
  3  stopped by a cost limit (--max-cost, the project cap, or a cache miss with --max-cost 0); no report written
  4  API error (authentication, network, refusal); no report written
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

EXIT_OK, EXIT_BELOW, EXIT_INPUT, EXIT_COST, EXIT_API = 0, 1, 2, 3, 4
MIN_CONFIDENCE = {"any": 1, "4": 4, "5": 5}
EXIT_HELP = "Exit codes:" + __doc__.split("Exit codes:")[1]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="groundcheck", description="Check an answer claim by claim against source documents.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=EXIT_HELP)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="check one answer", formatter_class=argparse.RawDescriptionHelpFormatter,
                       epilog=EXIT_HELP)
    c.add_argument("--answer", required=True, help="text file with the answer to check ('-' reads stdin)")
    c.add_argument("--sources", required=True, nargs="+", help="source files or directories (.txt, .md, text-based .pdf)")
    c.add_argument("--html", help="write the HTML report here")
    c.add_argument("--json", help="write the JSON report here ('-' prints it)")
    c.add_argument("--model", default=None, help="Claude model id (default: claude-haiku-5-5; needs a price entry in llm.py)")
    c.add_argument("--max-cost", type=float, default=None,
                   help="stop before a call that could push this run over $X (default 1.00; required in CI; 0 = cache only)")
    c.add_argument("--min-confidence", choices=list(MIN_CONFIDENCE), default="any",
                   help="judge confidence needed for 'supported' (default any)")
    c.add_argument("--cache-dir", default=None,
                   help="cache directory (default $GROUNDCHECK_CACHE_DIR, else ./.cache/llm); commit it to replay at $0")
    c.add_argument("--ci", action="store_true", help="CI mode (also on when the CI environment variable is set)")
    c.add_argument("--fail-under", type=float, default=None, metavar="RATE",
                   help="exit 1 if the share of checkable claims that are supported is below RATE (0-1)")
    return p


def _summary(rep: dict, rate) -> str:
    c = rep["counts"]
    lines = [f"{c['claims']} claims: {c['supported']} supported, {c['unsupported']} unsupported, "
             f"{c['contradicted']} contradicted, {c['not_checkable']} not checkable"]
    if c.get("unchecked_regions"):
        lines.append(f"{c['unchecked_regions']} stretch(es) of the answer not covered by any claim")
    if c.get("dropped_quotes"):
        lines.append(f"{c['dropped_quotes']} judge quote(s) dropped: not found word for word")
    lines.append("grounded rate: " + ("n/a (no checkable claims)" if rate is None else f"{rate:.2f}"))
    for i, cl in enumerate(rep["claims"], 1):
        if cl["verdict"] in ("unsupported", "contradicted"):
            lines.append(f"  [{cl['verdict']}] {cl['claim']}")
    u = rep["usage"]
    lines.append(f"cost ${u['cost_usd']:.4f} ({u['calls']} calls, {u['cached_calls']} cached)")
    return "\n".join(lines)


def main(argv: list[str] | None = None, llm=None) -> int:
    args = _parser().parse_args(argv)
    from .pipeline import Config, check, grounded_rate, exit_code
    from .sources import SourceError, load_sources
    ci = args.ci or os.environ.get("CI", "").strip().lower() not in ("", "0", "false", "no")
    if ci and args.max_cost is None:
        print("groundcheck: --max-cost is required in CI mode (use 0 to replay a committed cache at $0)", file=sys.stderr)
        return EXIT_INPUT
    max_cost = 1.00 if args.max_cost is None else args.max_cost
    if max_cost < 0:
        print("groundcheck: --max-cost must be >= 0", file=sys.stderr)
        return EXIT_INPUT
    if args.fail_under is not None and not 0 <= args.fail_under <= 1:
        print("groundcheck: --fail-under must be between 0 and 1", file=sys.stderr)
        return EXIT_INPUT
    try:
        answer = sys.stdin.read() if args.answer == "-" else Path(args.answer).read_text(encoding="utf-8")
        if not answer.strip():
            raise SourceError(f"{args.answer}: answer is empty")
        sources = load_sources(args.sources)
    except (OSError, UnicodeDecodeError, SourceError) as e:
        print(f"groundcheck: {e}", file=sys.stderr)
        return EXIT_INPUT

    from .llm import DEFAULT_MODEL, LLM, CacheMiss, CostLimitExceeded, Meter, PRICES
    model = args.model or DEFAULT_MODEL
    if llm is None and model not in PRICES:
        print(f"groundcheck: no price recorded for {model} (add it to PRICES in llm.py with the date checked)", file=sys.stderr)
        return EXIT_INPUT
    config = Config(min_confidence=MIN_CONFIDENCE[args.min_confidence])
    try:
        llm = llm or LLM(model=model, meter=Meter(max_cost=max_cost, run_label="cli"), cache_dir=args.cache_dir)
        report = check(answer, sources, config=config, llm=llm).to_dict()
    except CacheMiss as e:
        print(f"groundcheck: cache miss: {e}", file=sys.stderr)
        return EXIT_COST
    except CostLimitExceeded as e:
        print(f"groundcheck: stopped by cost limit: {e}", file=sys.stderr)
        return EXIT_COST
    except Exception as e:   # anthropic errors (auth, network, refusals) and anything else from the API side
        if type(e).__module__.startswith("anthropic") or "API" in type(e).__name__:
            print(f"groundcheck: API error: {type(e).__name__}: {e}", file=sys.stderr)
            return EXIT_API
        raise

    rate = grounded_rate(report)
    if args.json:
        text = json.dumps(report, indent=1, ensure_ascii=False) + "\n"
        if args.json == "-":
            sys.stdout.write(text)
        else:
            Path(args.json).write_text(text, encoding="utf-8")
    if args.html:
        from .report_html import render
        Path(args.html).write_text(render(report, sources, title=f"groundcheck: {Path(args.answer).name}"), encoding="utf-8")
    print(_summary(report, rate), file=sys.stderr if args.json == "-" else sys.stdout)
    return exit_code(report, args.fail_under)


if __name__ == "__main__":
    raise SystemExit(main())
