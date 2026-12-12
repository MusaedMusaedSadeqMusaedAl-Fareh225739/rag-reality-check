"""Make test questions look like real users wrote them.

Three variants:
  * ablation  - offline, deterministic: remove the question's most specific official terms
                (the rarest words it shares with its answer, e.g. 'huurtoeslag', 'IOAW') - the
                jargon a citizen often doesn't know. A stress test, not a natural question.
  * reworded  - LLM: same meaning, avoiding the answer's vocabulary.
  * real_user - LLM: short, informal, from the citizen's own situation, as typed into a chatbot.
"""
from __future__ import annotations

import math
import re

from .corpus import Chunk
from .leakage import gold_texts
from .llm import LLMClient
from .testset import TestItem
from .text import STOPWORDS, content_terms, stem

PROMPTS = {
    "nl": {
        "reworded": (
            "Herschrijf de vraag zodat de betekenis precies hetzelfde blijft, maar gebruik andere "
            "woorden. Vermijd deze woorden uit de officiële tekst: {avoid}. Namen van landen, "
            "organisaties en regelingen mag je houden als er geen gewoon alternatief is. Voeg niets toe.\n"
            "Geef alleen de herschreven vraag, zonder uitleg.\n\nVraag: {question}"
        ),
        "real_user": (
            "Je bent een gewone burger zonder kennis van overheidstermen. Schrijf de onderstaande "
            "vraag zoals jij hem in een chatbot zou typen: kort, informeel, vanuit je eigen situatie. "
            "Gebruik geen ambtelijke woorden zoals: {avoid}. De vraag moet precies dezelfde informatie "
            "vragen: voeg geen nieuwe voorwaarden, redenen of details toe.\n"
            "Geef alleen de vraag, zonder uitleg.\n\nOfficiële vraag: {question}"
        ),
    },
    "en": {
        "reworded": (
            "Rewrite the question so the meaning stays exactly the same but the wording changes. "
            "Avoid these words from the official text: {avoid}. Names of countries, organisations and "
            "schemes may stay if there is no everyday alternative. Add nothing.\n"
            "Return only the rewritten question.\n\nQuestion: {question}"
        ),
        "real_user": (
            "You are an ordinary person with no knowledge of official terminology. Write the question "
            "below the way you would type it into a chatbot: short, informal, about your own situation. "
            "Do not use official terms such as: {avoid}. It must ask for exactly the same information: "
            "add no new conditions, reasons or details.\n"
            "Return only the question.\n\nOfficial question: {question}"
        ),
    },
}


def term_idf(chunks: list[Chunk]) -> dict[str, float]:
    df: dict[str, int] = {}
    for c in chunks:
        for t in set(content_terms(c.text)):
            df[t] = df.get(t, 0) + 1
    n = len(chunks) or 1
    return {t: math.log(n / f) for t, f in df.items()}


def ablate(question: str, gold_text: str, idf: dict[str, float] | None = None, n_remove: int = 2) -> str:
    """Drop the `n_remove` most specific words the question shares with its answer."""
    gold = set(content_terms(gold_text))
    idf = idf or {}
    shared = []
    for i, word in enumerate(question.split()):
        core = word.strip("?.,!:;()\"'").lower()
        if core and core not in STOPWORDS and stem(core) in gold:
            shared.append((idf.get(stem(core), 99.0), i))
    drop = {i for _, i in sorted(shared, reverse=True)[:n_remove]}
    kept = [w for i, w in enumerate(question.split()) if i not in drop]
    text = " ".join(kept).strip()
    return text if text.endswith("?") else (text + "?" if text else "?")


def shared_terms(question: str, gold_text: str, limit: int = 12) -> list[str]:
    """Words the question copies from its answer (proper names excluded: users say them too)."""
    gold = set(content_terms(gold_text))
    words = []
    for i, word in enumerate(question.split()):
        raw = word.strip("?.,!:;()\"'")
        if i > 0 and raw[:1].isupper():
            continue
        core = raw.lower()
        if core and core not in STOPWORDS and stem(core) in gold and core not in words:
            words.append(core)
    return words[:limit]


def make_variants(items: list[TestItem], chunks: list[Chunk], variants: list[str],
                  client: LLMClient | None = None, lang: str = "nl") -> list[TestItem]:
    golds = gold_texts(items, chunks)
    idf = term_idf(chunks) if "ablation" in variants else {}
    out: list[TestItem] = []
    for v in variants:
        if v != "ablation" and (client is None or not client.can_chat):
            raise ValueError(f"variant {v!r} needs an LLM: set RAGCHECK_BASE_URL and RAGCHECK_MODEL")
        for it in items:
            gold = golds[it.id]
            if v == "ablation":
                q = ablate(it.question, gold, idf)
            else:
                avoid = ", ".join(shared_terms(it.question, gold)) or "-"
                prompt = PROMPTS[lang][v].format(question=it.question, avoid=avoid)
                q = client.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=200)
                q = q.strip().strip('"').splitlines()[0].strip() if q.strip() else it.question
            out.append(TestItem(id=f"{it.id}::{v}", question=q, gold_doc_ids=list(it.gold_doc_ids),
                                variant=v, source_id=it.id))
    return out


CHECK_PROMPT = (
    "Do these two questions ask for exactly the same information, so that the same official "
    "answer page fully answers both? Wording, tone and spelling may differ. Answer NO if the second "
    "adds or drops a condition, narrows or widens the topic, or asks something else.\n"
    'Respond with JSON only: {{"same": true or false}}\n\nQuestion 1: {a}\nQuestion 2: {b}'
)


def check_meaning(client: LLMClient, originals: list[TestItem], variants: list[TestItem]) -> dict:
    """Mark each LLM variant meta['meaning_ok'] using the judge model (not the generator).

    Returns {variant: share_kept}.
    """
    orig = {o.id: o.question for o in originals}
    kept: dict[str, list[int]] = {}
    for v in variants:
        if v.variant == "ablation":
            continue
        raw = client.chat([{"role": "user", "content": CHECK_PROMPT.format(a=orig[v.source_id], b=v.question)}],
                          max_tokens=30, model=client.judge_model)
        low = raw.lower()
        ok = bool(re.search(r'"same"\s*:\s*true', low)) or low.strip() in ("yes", "ja", "true")
        v.meta["meaning_ok"] = bool(ok)
        kept.setdefault(v.variant, []).append(int(ok))
    return {k: sum(x) / len(x) for k, x in kept.items()}
