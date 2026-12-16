"""Download RAGTruth at a pinned commit and check its sha256 hashes.

RAGTruth (https://github.com/ParticleMedia/RAGTruth), MIT License, (c) 2023 Particle Media.
The annotations are MIT; the source texts inside (MS MARCO passages, CNN/Daily Mail and recent news
articles, Yelp records) carry their own terms, so nothing from data/ is committed to this repo.
"""
import hashlib
import ssl
import sys
import urllib.request
from pathlib import Path

try:   # python.org macOS builds ship without a CA bundle; certifi comes with the [dev] extra
    import certifi
    _SSL = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    _SSL = ssl.create_default_context()


def _retrieve(url: str, path: Path) -> None:
    with urllib.request.urlopen(url, context=_SSL) as r:
        path.write_bytes(r.read())

COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"  # main on 2024-12-02, pinned 2026-12-15
FILES = {
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
}
DEST = Path(__file__).resolve().parents[1] / "data/ragtruth"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    for name, want in FILES.items():
        p = DEST / name
        if not p.exists():
            url = f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{COMMIT}/dataset/{name}"
            print(f"downloading {url}")
            _retrieve(url, p)
        got = sha256(p)
        if got != want:
            print(f"sha256 mismatch for {name}: {got}", file=sys.stderr)
            return 1
        print(f"ok {name} {got[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
