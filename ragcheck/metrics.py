"""Retrieval metrics computed per item, so every aggregate can be tested for significance."""
from __future__ import annotations

from dataclasses import dataclass, field

from .corpus import Chunk
from .retrieval import Retriever
from .stats import bootstrap_ci, wilson_interval
from .testset import TestItem

K_VALUES = (1, 3, 5, 10)


@dataclass
class ItemResult:
    item_id: str
    source_id: str
    variant: str
    question: str
    rank: int | None  # 1-based rank of the first chunk from a gold document; None = not found
    retrieved: list[str] = field(default_factory=list)

    def hit(self, k: int) -> int:
        return int(self.rank is not None and self.rank <= k)

    @property
    def rr(self) -> float:
        return 1.0 / self.rank if self.rank else 0.0


def run_retrieval(retriever: Retriever, items: list[TestItem], chunks: list[Chunk],
                  depth: int = 10) -> list[ItemResult]:
    doc_of = {c.id: c.doc_id for c in chunks}
    results = []
    for it in items:
        hits = retriever.search(it.question, depth)
        rank = None
        for r, (cid, _) in enumerate(hits, 1):
            if doc_of.get(cid) in it.gold_doc_ids:
                rank = r
                break
        results.append(ItemResult(it.id, it.source_id, it.variant, it.question, rank,
                                  [cid for cid, _ in hits]))
    return results


def summarize(results: list[ItemResult], k_values=K_VALUES) -> dict:
    n = len(results)
    out: dict = {"n": n}
    for k in k_values:
        s = sum(r.hit(k) for r in results)
        lo, hi = wilson_interval(s, n)
        out[f"hit@{k}"] = s / n if n else 0.0
        out[f"hit@{k}_ci"] = [lo, hi]
    rrs = [r.rr for r in results]
    out["mrr"] = sum(rrs) / n if n else 0.0
    out["mrr_ci"] = list(bootstrap_ci(rrs, lambda v: sum(v) / len(v))) if n else [0.0, 0.0]
    return out
