"""Documents, chunks and JSONL I/O."""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Document:
    id: str
    title: str
    text: str
    url: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_documents(path: str | Path) -> list[Document]:
    docs = []
    for row in read_jsonl(path):
        docs.append(
            Document(
                id=str(row["id"]),
                title=row.get("title", ""),
                text=row["text"],
                url=row.get("url", ""),
                meta=row.get("meta", {}),
            )
        )
    return docs


def save_documents(path: str | Path, docs: Iterable[Document]) -> int:
    return write_jsonl(path, (asdict(d) for d in docs))


def chunk_document(doc: Document, max_words: int = 180, overlap: int = 30) -> list[Chunk]:
    """Pack paragraphs into chunks of about `max_words`; long paragraphs are split with overlap.

    The document title is deliberately NOT included in the chunk text: in FAQ corpora the
    title is the question, and indexing it would make every benchmark trivially leaky.
    """
    paragraphs = [p.strip() for p in doc.text.split("\n") if p.strip()]
    pieces: list[str] = []
    for p in paragraphs:
        words = p.split()
        if len(words) <= max_words:
            pieces.append(p)
            continue
        step = max(1, max_words - overlap)
        for start in range(0, len(words), step):
            pieces.append(" ".join(words[start : start + max_words]))
            if start + max_words >= len(words):
                break

    chunks: list[Chunk] = []
    buf: list[str] = []
    count = 0
    for piece in pieces:
        n = len(piece.split())
        if buf and count + n > max_words:
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, "\n".join(buf)))
            buf, count = [], 0
        buf.append(piece)
        count += n
    if buf:
        chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, "\n".join(buf)))
    return chunks


def chunk_corpus(docs: Iterable[Document], max_words: int = 180, overlap: int = 30) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, max_words, overlap))
    return out
