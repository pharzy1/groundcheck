"""Re-render demo/old-faithful/report.html from the committed report.json (no LLM calls), e.g.
after a change to the HTML template."""
import json
from pathlib import Path

from groundcheck.report_html import render
from groundcheck.sources import load_sources

D = Path(__file__).resolve().parent / "old-faithful"
(D / "report.html").write_text(render(json.loads((D / "report.json").read_text()), load_sources([D / "source"]),
                                      title="groundcheck: answer.txt"), encoding="utf-8")
