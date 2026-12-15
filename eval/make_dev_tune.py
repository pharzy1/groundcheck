"""Split dev (eval/split.json) into dev-tune (30) and dev-check (120). Run once; committed alone.

dev-tune  = the 5 responses already run in Milestone 2 + 25 drawn at random (seeded) from the rest.
dev-check = the other 120. Tuning looks only at dev-tune; dev-check is scored once when tuning is
done, and any later dev-check run is labelled post-hoc.
"""
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261216
ALREADY_RUN = ["53", "194", "265", "12174", "12305"]   # Milestone 2 examples (eval/m2_examples.py)

split = json.loads((ROOT / "eval/split.json").read_text())
dev = split["dev"]
assert all(i in dev for i in ALREADY_RUN)
rest = [i for i in dev if i not in ALREADY_RUN]
extra = random.Random(SEED).sample(rest, 25)
tune = sorted(ALREADY_RUN + extra, key=int)
check = [i for i in dev if i not in tune]
assert len(tune) == 30 and len(check) == 120 and not set(tune) & set(check)
(ROOT / "eval/dev_tune.json").write_text(json.dumps({"seed": SEED, "dev_tune": tune, "dev_check": check}, indent=1) + "\n")
print(len(tune), len(check))
