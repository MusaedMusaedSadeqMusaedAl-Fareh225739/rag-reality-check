"""Answer generation, LLM-as-judge, and calibration of the judge against human labels.

An LLM judge is a measuring instrument. Before trusting its numbers, check it against a
small set of human labels: if Cohen's kappa is low, the judge's pass rate means little.
"""
from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from .corpus import Chunk, read_jsonl, write_jsonl
from .llm import LLMClient
from .retrieval import Retriever
from .stats import bootstrap_ci, cohen_kappa
from .testset import TestItem

ANSWER_PROMPT = {
    "nl": ("Beantwoord de vraag uitsluitend met informatie uit de context. Staat het antwoord er niet "
           "in, antwoord dan precies: 'Dat weet ik niet.'\n\nContext:\n{context}\n\nVraag: {question}\nAntwoord:"),
    "en": ("Answer the question using only information from the context. If the answer is not in the "
           "context, reply exactly: 'I don't know.'\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"),
}

JUDGE_PROMPT = (
    "You are a strict evaluator of a retrieval-augmented assistant.\n"
    "Give verdict PASS only if BOTH hold:\n"
    "1. Every factual claim in the answer is supported by the context.\n"
    "2. The answer actually answers the user's question (a refusal counts as FAIL unless the "
    "context truly lacks the answer).\n"
    'Respond with JSON only: {{"verdict": "PASS" or "FAIL", "reason": "<one sentence>"}}\n\n'
    "Question: {question}\n\nContext:\n{context}\n\nAnswer: {answer}"
)

_TRUE = {"pass", "1", "yes", "true", "ja", "goed", "correct", "y", "p"}
_FALSE = {"fail", "0", "no", "false", "nee", "fout", "incorrect", "n", "f"}


def normalize_label(value) -> int | None:
    v = str(value).strip().lower()
    if v in _TRUE:
        return 1
    if v in _FALSE:
        return 0
    return None


def parse_verdict(text: str) -> tuple[int | None, str]:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            return normalize_label(data.get("verdict", "")), str(data.get("reason", ""))
        except json.JSONDecodeError:
            pass
    up = text.upper()
    if "PASS" in up and "FAIL" not in up:
        return 1, text.strip()
    if "FAIL" in up and "PASS" not in up:
        return 0, text.strip()
    return None, text.strip()


def answer_and_judge(client: LLMClient, items: list[TestItem], retriever: Retriever,
                     chunks: list[Chunk], k: int = 5, lang: str = "nl") -> list[dict]:
    """Two phases (all answers, then all verdicts) so a single GPU never swaps models per item."""
    text_of = {c.id: c.text for c in chunks}
    rows = []
    for it in items:
        hits = retriever.search(it.question, k)
        context = "\n\n---\n\n".join(text_of[cid] for cid, _ in hits)
        answer = client.chat([{"role": "user", "content": ANSWER_PROMPT[lang].format(
            context=context, question=it.question)}], max_tokens=400)
        rows.append({"id": it.id, "variant": it.variant, "question": it.question,
                     "retrieved": [cid for cid, _ in hits], "context": context, "answer": answer})
    for row in rows:
        raw = client.chat([{"role": "user", "content": JUDGE_PROMPT.format(
            question=row["question"], context=row["context"], answer=row["answer"])}],
            max_tokens=200, model=client.judge_model)
        row["judge"], row["judge_reason"] = parse_verdict(raw)
        row["judge_model"] = client.judge_model
    return rows


def export_labelling_sheet(rows: list[dict], path: str | Path, n: int = 100, seed: int = 7) -> int:
    """Blind sheet for a human: the judge's verdict is NOT shown, rows are shuffled."""
    rng = random.Random(seed)
    sample = rows[:]
    rng.shuffle(sample)
    sample = sample[:n]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "question", "context", "answer", "human_label (pass/fail)", "notes"])
        for r in sample:
            w.writerow([r["id"], r["question"], r["context"], r["answer"], "", ""])
    return len(sample)


def read_labels(path: str | Path) -> dict[str, int]:
    labels = {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            key = next((k for k in row if k and k.lower().startswith("human")), None)
            lab = normalize_label(row.get(key, "")) if key else None
            if lab is not None:
                labels[row["id"]] = lab
    return labels


def calibrate(judged: list[dict], labels: dict[str, int], kappa_threshold: float = 0.6) -> dict:
    pairs = [(labels[r["id"]], r["judge"]) for r in judged if r["id"] in labels and r["judge"] is not None]
    if len(pairs) < 10:
        return {"n": len(pairs), "error": "need at least 10 rows with both a human label and a judge verdict"}
    human = [h for h, _ in pairs]
    judge = [j for _, j in pairs]
    kappa = cohen_kappa(human, judge)
    lo, hi = bootstrap_ci(pairs, lambda ps: _safe_kappa(ps))
    confusion = {
        "both_pass": sum(h == 1 and j == 1 for h, j in pairs),
        "both_fail": sum(h == 0 and j == 0 for h, j in pairs),
        "judge_pass_human_fail": sum(h == 0 and j == 1 for h, j in pairs),
        "judge_fail_human_pass": sum(h == 1 and j == 0 for h, j in pairs),
    }
    n = len(pairs)
    human_rate, judge_rate = sum(human) / n, sum(judge) / n
    if kappa >= kappa_threshold:
        verdict = "trusted"
    elif kappa >= 0.4:
        verdict = "use with care"
    else:
        verdict = "not trusted"
    return {"n": n, "kappa": kappa, "kappa_ci": [lo, hi], "agreement": sum(h == j for h, j in pairs) / n,
            "human_pass_rate": human_rate, "judge_pass_rate": judge_rate,
            "leniency": judge_rate - human_rate, "confusion": confusion,
            "threshold": kappa_threshold, "verdict": verdict}


def _safe_kappa(pairs) -> float:
    try:
        return cohen_kappa([h for h, _ in pairs], [j for _, j in pairs])
    except ValueError:
        return 0.0


def save_judged(path: str | Path, rows: list[dict]) -> int:
    return write_jsonl(path, rows)


def load_judged(path: str | Path) -> list[dict]:
    return list(read_jsonl(path))
