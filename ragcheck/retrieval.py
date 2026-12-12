"""Retrievers: BM25 (pure Python), dense (any OpenAI-compatible embedding endpoint), hybrid (RRF)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Protocol

from .corpus import Chunk
from .llm import LLMClient
from .text import content_terms


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]: ...


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.name = "bm25"
        self.k1, self.b = k1, b
        self.ids = [c.id for c in chunks]
        self.tfs: list[Counter] = []
        self.lens: list[int] = []
        df: Counter = Counter()
        for c in chunks:
            terms = content_terms(c.text)
            tf = Counter(terms)
            self.tfs.append(tf)
            self.lens.append(len(terms))
            df.update(tf.keys())
        n = len(chunks)
        self.avgdl = (sum(self.lens) / n) if n else 0.0
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.postings[t].append(i)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(content_terms(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tfs[i][t]
                denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1))
                scores[i] += idf * f * (self.k1 + 1) / denom
        top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [(self.ids[i], s) for i, s in top]


class Dense:
    def __init__(self, chunks: list[Chunk], client: LLMClient):
        import numpy as np

        self.name = "dense"
        self.np = np
        self.client = client
        self.ids = [c.id for c in chunks]
        m = np.asarray(client.embed([c.text for c in chunks]), dtype="float32")
        self.matrix = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        np = self.np
        q = np.asarray(self.client.embed([query])[0], dtype="float32")
        q = q / (np.linalg.norm(q) + 1e-12)
        sims = self.matrix @ q
        top = np.argsort(-sims)[:k]
        return [(self.ids[i], float(sims[i])) for i in top]


def rrf(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, (cid, _) in enumerate(ranking, 1):
            scores[cid] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Hybrid:
    def __init__(self, retrievers: list[Retriever], depth: int = 50):
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"
        self.retrievers = retrievers
        self.depth = depth

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        return rrf([r.search(query, self.depth) for r in self.retrievers])[:k]


def build_retriever(name: str, chunks: list[Chunk], client: LLMClient | None = None) -> Retriever:
    if name == "bm25":
        return BM25(chunks)
    if client is None:
        client = LLMClient.from_env()
    if name == "dense":
        return Dense(chunks, client)
    if name == "hybrid":
        return Hybrid([BM25(chunks), Dense(chunks, client)])
    raise ValueError(f"unknown retriever {name!r} (choose bm25, dense, hybrid)")
