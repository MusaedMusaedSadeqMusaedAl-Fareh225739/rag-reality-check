"""Lexical leakage: how much of the question can be found word-for-word in its own answer.

A benchmark whose questions copy the answer's wording measures string matching, not
understanding. Real users don't know the official wording, so a high-leakage benchmark
over-states how well a RAG system will do in production.
"""
from __future__ import annotations

from dataclasses import dataclass

from .corpus import Chunk
from .metrics import ItemResult
from .testset import TestItem
from .text import content_terms, tokenize


@dataclass
class LeakageScore:
    item_id: str
    question: str
    term_overlap: float     # share of the question's content terms found in the gold text
    longest_ngram: int      # longest run of consecutive question tokens found verbatim in gold text
    flagged: bool


def longest_shared_ngram(q_tokens: list[str], doc_tokens: list[str], max_n: int = 12) -> int:
    best = 0
    doc_ngrams: dict[int, set] = {}
    for n in range(1, min(max_n, len(q_tokens)) + 1):
        grams = doc_ngrams.setdefault(n, {tuple(doc_tokens[i : i + n]) for i in range(len(doc_tokens) - n + 1)})
        if any(tuple(q_tokens[i : i + n]) in grams for i in range(len(q_tokens) - n + 1)):
            best = n
        else:
            break
    return best


def gold_texts(items: list[TestItem], chunks: list[Chunk]) -> dict[str, str]:
    by_doc: dict[str, list[str]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c.text)
    return {it.id: "\n".join(t for d in it.gold_doc_ids for t in by_doc.get(d, [])) for it in items}


def score_items(items: list[TestItem], chunks: list[Chunk], overlap_threshold: float = 0.6,
                ngram_threshold: int = 4) -> list[LeakageScore]:
    golds = gold_texts(items, chunks)
    out = []
    for it in items:
        gold = golds[it.id]
        q_terms = set(content_terms(it.question))
        g_terms = set(content_terms(gold))
        overlap = len(q_terms & g_terms) / len(q_terms) if q_terms else 0.0
        ngram = longest_shared_ngram(tokenize(it.question), tokenize(gold))
        flagged = overlap >= overlap_threshold or ngram >= ngram_threshold
        out.append(LeakageScore(it.id, it.question, round(overlap, 4), ngram, flagged))
    return out


def summarize(scores: list[LeakageScore]) -> dict:
    n = len(scores)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "mean_term_overlap": sum(s.term_overlap for s in scores) / n,
        "share_flagged": sum(s.flagged for s in scores) / n,
        "share_overlap_ge_0.8": sum(s.term_overlap >= 0.8 for s in scores) / n,
    }


def stratified_hits(scores: list[LeakageScore], results: list[ItemResult], k: int = 5) -> dict:
    """Hit@k for leaky vs non-leaky items: shows how much of the score the leakage explains."""
    flagged = {s.item_id: s.flagged for s in scores}
    groups = {"leaky": [], "clean": []}
    for r in results:
        if r.item_id in flagged:
            groups["leaky" if flagged[r.item_id] else "clean"].append(r.hit(k))
    return {g: {"n": len(v), f"hit@{k}": (sum(v) / len(v)) if v else None} for g, v in groups.items()}
