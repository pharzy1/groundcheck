"""Plot the test-run confidence curves from the committed results file (no re-scoring)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "results/test/test-results.json").read_text())
ops = {n: {k: d["results"][n]["any confidence"][k]["value"] for k in ("false_alarm_rate", "false_supported_rate")}
       for n in d["curves"]}
dev._plot_curve(d["curves"], ops, out=ROOT / "results/test-results-curve.png",
                title=f"Confidence sweep, RAGTruth test ({d['responses']} responses, run once)\n"
                      "circles = any-confidence operating point")
print("results/test-results-curve.png")
