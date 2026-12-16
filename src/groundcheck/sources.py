"""Load source documents for the CLI: .txt, .md and text-based .pdf (no OCR)."""
from __future__ import annotations

from pathlib import Path

from .types import Source

SUFFIXES = (".txt", ".md", ".pdf")


class SourceError(ValueError):
    """A source path that can't be used (missing, unsupported type, or no extractable text)."""


def _read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:   # pragma: no cover - depends on the install
            raise SourceError("reading PDFs needs pypdf: pip install 'groundcheck[llm]'") from e
        text = "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
        if not text.strip():
            raise SourceError(f"{path}: no extractable text (scanned PDF? OCR is not supported)")
        return text
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise SourceError(f"{path}: file is empty")
    return text


def load_sources(paths: list[str | Path]) -> list[Source]:
    """Each path is a file or a directory (its .txt/.md/.pdf files, sorted, not recursive).
    A document's id is its file name; ids must be unique."""
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            found = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUFFIXES)
            if not found:
                raise SourceError(f"{p}: no .txt, .md or .pdf files")
            files += found
        elif p.is_file():
            if p.suffix.lower() not in SUFFIXES:
                raise SourceError(f"{p}: unsupported type (use .txt, .md or .pdf)")
            files.append(p)
        else:
            raise SourceError(f"{p}: not found")
    ids = [f.name for f in files]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise SourceError(f"duplicate source file names: {', '.join(dup)}")
    return [Source(f.name, _read(f)) for f in files]
