"""Knowledge base: loading, chunking and ingesting documents into passages.

A passage is one ``Evidence`` record. The corpus is stored as JSON Lines, one passage per line:
``{"id": "<source>#<slug>", "source": "<bib key>", "title": ..., "text": ..., "url": ...}``.

``seed_corpus.jsonl`` holds short summaries written by the team so the system works out of the box.
``ingest_folder`` adds the original documents (guideline PDFs, articles saved as text) by splitting
them into overlapping passages; ``python -m mosaic.rag.ingest`` is the command-line entry point.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from ..contracts import Evidence

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"
SEED_CORPUS = KNOWLEDGE_DIR / "seed_corpus.jsonl"
EXTRA_CORPUS = KNOWLEDGE_DIR / "ingested_corpus.jsonl"   # written by ingest_folder / pubmed


def load_jsonl(path: str | Path) -> list[Evidence]:
    passages = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                passages.append(Evidence(id=row["id"], source=row["source"], title=row.get("title", ""),
                                         text=row["text"], url=row.get("url", "")))
            except KeyError as e:
                raise ValueError(f"{path}:{line_no}: missing field {e}") from None
    return passages


def save_jsonl(passages: Iterable[Evidence], path: str | Path, append: bool = False) -> int:
    n = 0
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps({"id": p.id, "source": p.source, "title": p.title, "text": p.text,
                                "url": p.url}, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_corpus(include_ingested: bool = True) -> list[Evidence]:
    """Seed corpus plus everything ingested so far; duplicate ids keep the first occurrence."""
    passages = load_jsonl(SEED_CORPUS)
    if include_ingested and EXTRA_CORPUS.exists():
        passages += load_jsonl(EXTRA_CORPUS)
    seen, unique = set(), []
    for p in passages:
        if p.id not in seen:
            seen.add(p.id)
            unique.append(p)
    return unique


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def chunk_text(text: str, max_words: int = 160, overlap_sentences: int = 1) -> list[str]:
    """Split a document into passages of at most ``max_words`` words on sentence boundaries,
    repeating the last ``overlap_sentences`` sentences at the start of the next passage."""
    text = re.sub(r"-\n(?=[a-z])", "", text)            # words hyphenated across PDF lines
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    sentences = [s for s in _SENTENCE_END.split(text) if s.strip()]
    chunks, current, length = [], [], 0
    for s in sentences:
        n = len(s.split())
        if current and length + n > max_words:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            length = sum(len(c.split()) for c in current)
        current.append(s)
        length += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError("PDF ingestion needs pypdf: pip install pypdf") from e
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def document_passages(path: Path, source: str, title: str = "", url: str = "",
                      max_words: int = 160) -> list[Evidence]:
    stem = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
    return [Evidence(id=f"{source}#{stem}-{i:03d}", source=source, title=title or path.stem, text=chunk,
                     url=url)
            for i, chunk in enumerate(chunk_text(read_document(path), max_words=max_words))]


def ingest_folder(folder: str | Path, manifest: dict[str, dict] | None = None,
                  out_path: str | Path = EXTRA_CORPUS, max_words: int = 160) -> int:
    """Chunk every .pdf/.txt/.md file of ``folder`` into ``out_path`` (overwritten).

    ``manifest`` maps a file name to ``{"source": <bib key>, "title": ..., "url": ...}``; files without
    an entry use their stem as the source key. Returns the number of passages written."""
    manifest = manifest or {}
    passages: list[Evidence] = []
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        meta = manifest.get(path.name, {})
        passages += document_passages(path, source=meta.get("source", path.stem), title=meta.get("title", ""),
                                      url=meta.get("url", ""), max_words=max_words)
    return save_jsonl(passages, out_path)
