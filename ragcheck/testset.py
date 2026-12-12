"""Test items: a question plus the documents that answer it."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .corpus import Document, read_jsonl, write_jsonl


@dataclass
class TestItem:
    __test__ = False  # not a pytest test class

    id: str
    question: str
    gold_doc_ids: list[str]
    variant: str = "original"
    source_id: str = ""  # id of the original item this variant was derived from
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.source_id:
            self.source_id = self.id


def from_faq_titles(docs: Iterable[Document]) -> list[TestItem]:
    """The classic 'benchmark': each FAQ title is the question, its own page is the answer.

    This is exactly how many teams build their first RAG benchmark, and exactly why it
    over-states quality: the question is written by the same author, in the same words,
    as the answer.
    """
    return [TestItem(id=d.id, question=d.title, gold_doc_ids=[d.id]) for d in docs if d.title]


def load_items(path: str | Path) -> list[TestItem]:
    return [TestItem(**row) for row in read_jsonl(path)]


def save_items(path: str | Path, items: Iterable[TestItem]) -> int:
    return write_jsonl(path, (asdict(i) for i in items))
