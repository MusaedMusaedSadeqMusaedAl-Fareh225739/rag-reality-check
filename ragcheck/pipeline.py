"""The full audit: corpus -> questions -> variants -> retrieval -> leakage -> comparison -> report."""
from __future__ import annotations

import json
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .compare import compare, load_prereg
from .corpus import chunk_corpus, load_documents, write_jsonl
from .leakage import score_items, stratified_hits
from .leakage import summarize as summarize_leakage
from .llm import LLMClient
from .metrics import run_retrieval, summarize
from .retrieval import build_retriever
from .rewrite import check_meaning, make_variants
from .testset import TestItem, from_faq_titles, load_items, save_items

REALISM_ORDER = ["real_user", "reworded", "ablation"]


def run_audit(corpus: str, out_dir: str, variants: list[str], retrievers: list[str],
              items_path: str | None = None, prereg_path: str | None = None, limit: int | None = None,
              seed: int = 42, lang: str = "nl", max_words: int = 180,
              client: LLMClient | None = None, calibration: dict | None = None,
              log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    client = client or LLMClient.from_env()

    docs = load_documents(corpus)
    chunks = chunk_corpus(docs, max_words=max_words)
    log(f"corpus: {len(docs)} documents -> {len(chunks)} chunks")

    if items_path:
        base_items = [i for i in load_items(items_path) if i.variant == "original"]
    else:
        base_items = from_faq_titles(docs)
    if limit and len(base_items) > limit:
        base_items = sorted(random.Random(seed).sample(base_items, limit), key=lambda i: i.id)
    log(f"test questions: {len(base_items)}")

    all_items: list[TestItem] = list(base_items)
    for v in variants:
        log(f"building variant: {v}")
        all_items += make_variants(base_items, chunks, [v], client=client, lang=lang)

    # Meaning check: an LLM rewrite that changes the question would make the comparison unfair.
    # A second model checks every rewrite; all question styles are then scored on the same
    # subset of questions whose rewrites all kept their meaning (a paired comparison).
    meaning_kept = {}
    llm_variants = [i for i in all_items if i.variant not in ("original", "ablation")]
    if llm_variants:
        log(f"checking meaning of {len(llm_variants)} rewrites with {client.judge_model}")
        meaning_kept = check_meaning(client, base_items, llm_variants)
        bad = {i.source_id for i in llm_variants if not i.meta.get("meaning_ok")}
        keep = {i.id for i in base_items} - bad
        log(f"  kept {len(keep)}/{len(base_items)} questions where every rewrite kept its meaning")
    else:
        keep = {i.id for i in base_items}
    save_items(out / "items.jsonl", all_items)
    variant_names = ["original"] + variants
    by_variant = {v: [i for i in all_items if i.variant == v and i.source_id in keep] for v in variant_names}

    leakage_scores = {v: score_items(by_variant[v], chunks) for v in variant_names}
    write_jsonl(out / "leakage.jsonl", (asdict(s) | {"variant": v}
                                         for v, ss in leakage_scores.items() for s in ss))

    retrieval: dict = {}
    raw_results: dict = {}
    for rname in retrievers:
        log(f"retriever: {rname}")
        retriever = build_retriever(rname, chunks, client)
        retrieval[rname] = {}
        raw_results[rname] = {}
        for v in variant_names:
            res = run_retrieval(retriever, by_variant[v], chunks)
            raw_results[rname][v] = res
            retrieval[rname][v] = summarize(res)
            log(f"  {v:10s} hit@5={retrieval[rname][v]['hit@5']:.3f}  mrr={retrieval[rname][v]['mrr']:.3f}")
    write_jsonl(out / "results.jsonl", (asdict(r) | {"retriever": rn}
                                         for rn, per in raw_results.items() for rs in per.values() for r in rs))

    comparisons = []
    if prereg_path:
        rule, sha = load_prereg(prereg_path)
        if rule["baseline"] in raw_results and rule["candidate"] in raw_results \
                and rule["variant"] in raw_results[rule["baseline"]]:
            comparisons.append(compare(raw_results[rule["baseline"]][rule["variant"]],
                                       raw_results[rule["candidate"]][rule["variant"]], rule, sha))
        else:
            log(f"prereg skipped: needs retrievers {rule['baseline']} and {rule['candidate']} "
                f"and variant {rule['variant']}")

    primary = retrievers[0]
    realistic = next((v for v in REALISM_ORDER if v in variants), None)
    orig_scores = {s.item_id: s for s in leakage_scores["original"]}
    examples = []
    if realistic:
        res_o = {r.source_id: r for r in raw_results[primary]["original"]}
        res_r = {r.source_id: r for r in raw_results[primary][realistic]}
        q_r = {i.source_id: i.question for i in by_variant[realistic]}
        for sid, s in sorted(orig_scores.items(), key=lambda kv: -kv[1].term_overlap):
            if res_o[sid].hit(5) and not res_r[sid].hit(5):
                examples.append({"original": s.question, "overlap": s.term_overlap,
                                 "realistic": q_r[sid], "rank_original": res_o[sid].rank,
                                 "rank_realistic": res_r[sid].rank})
            if len(examples) >= 8:
                break

    summary = {
        "meta": {
            "tool": f"rag-reality-check {__version__}",
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "corpus": Path(corpus).name, "documents": len(docs), "chunks": len(chunks),
            "chunk_words": max_words, "questions": len(base_items), "questions_scored": len(keep),
            "meaning_kept": meaning_kept, "seed": seed, "lang": lang,
            "variants": variant_names, "retrievers": retrievers, "primary_retriever": primary,
            "realistic_variant": realistic,
            "chat_model": client.model if client.can_chat else None,
            "check_model": client.judge_model if llm_variants else None,
            "embed_model": client.embed_model if client.can_embed else None,
        },
        "retrieval": retrieval,
        "leakage": {v: summarize_leakage(s) for v, s in leakage_scores.items()},
        "stratified": {rn: stratified_hits(leakage_scores["original"], raw_results[rn]["original"])
                       for rn in retrievers},
        "examples": examples,
        "comparisons": comparisons,
        "calibration": calibration,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    from .report import render_report

    (out / "report.html").write_text(render_report(summary), encoding="utf-8")
    log(f"wrote {out / 'report.html'}")
    return summary
