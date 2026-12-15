import json
from pathlib import Path

import pytest

EXCERPTS = json.loads((Path(__file__).parent / "fixtures/ragtruth_excerpts.json").read_text())


@pytest.fixture
def ex():
    """RAGTruth train-split excerpts by name -> text (see fixtures/build_excerpts.py)."""
    return {k: v["text"] for k, v in EXCERPTS.items()}
