"""Command line: `ragcheck <command>`. Run `ragcheck -h` for help."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _split(s: str | None) -> list[str]:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def cmd_fetch(a):
    from .corpus import save_documents
    from .datasets.rijksoverheid import crawl

    docs = list(crawl(limit=a.limit, delay=a.delay, log=lambda m: print(m, flush=True)))
    print(f"saved {save_documents(a.out, docs)} documents to {a.out}")


def cmd_audit(a):
    from .judge import calibrate, load_judged, read_labels
    from .pipeline import run_audit

    calibration = None
    if a.judged and a.labels:
        calibration = calibrate(load_judged(a.judged), read_labels(a.labels))
    summary = run_audit(a.corpus, a.out, _split(a.variants), _split(a.retrievers) or ["bm25"],
                        items_path=a.items, prereg_path=a.prereg, limit=a.limit, seed=a.seed,
                        lang=a.lang, max_words=a.chunk_words, calibration=calibration)
    p = summary["meta"]["primary_retriever"]
    print(json.dumps({v: round(r["hit@5"], 3) for v, r in summary["retrieval"][p].items()}, indent=2))


def cmd_judge(a):
    from .corpus import chunk_corpus, load_documents
    from .judge import answer_and_judge, export_labelling_sheet, save_judged
    from .llm import LLMClient
    from .retrieval import build_retriever
    from .testset import load_items

    client = LLMClient.from_env()
    if not client.can_chat:
        sys.exit("set RAGCHECK_BASE_URL and RAGCHECK_MODEL first (see README)")
    chunks = chunk_corpus(load_documents(a.corpus), max_words=a.chunk_words)
    items = [i for i in load_items(a.items) if (not a.variant or i.variant == a.variant)
             and i.meta.get("meaning_ok", True)]
    if a.limit:
        items = items[: a.limit]
    rows = answer_and_judge(client, items, build_retriever(a.retriever, chunks, client), chunks, k=a.k, lang=a.lang)
    out = Path(a.out)
    save_judged(out / "judged.jsonl", rows)
    n = export_labelling_sheet(rows, out / "labelling_sheet.csv", n=a.label_n)
    passed = sum(r["judge"] == 1 for r in rows)
    print(f"judged {len(rows)} answers, judge pass rate {passed / max(1, len(rows)):.1%}")
    print(f"blind labelling sheet with {n} rows: {out / 'labelling_sheet.csv'}")


def cmd_calibrate(a):
    from .judge import calibrate, load_judged, read_labels

    result = calibrate(load_judged(a.judged), read_labels(a.labels), kappa_threshold=a.threshold)
    print(json.dumps(result, indent=2))


def cmd_gate(a):
    s = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    m = s["meta"]
    failures = []
    leak = s["leakage"]["original"]["share_flagged"]
    if a.max_leakage is not None and leak > a.max_leakage:
        failures.append(f"benchmark leakage {leak:.1%} > allowed {a.max_leakage:.1%}")
    if a.min_hit5 is not None and m["realistic_variant"]:
        hit = s["retrieval"][m["primary_retriever"]][m["realistic_variant"]]["hit@5"]
        if hit < a.min_hit5:
            failures.append(f"realistic hit@5 {hit:.1%} < required {a.min_hit5:.1%}")
    if a.require_go:
        failures += [f"comparison '{c['name']}' is NO-GO" for c in s["comparisons"] if c["decision"] != "GO"]
    for f in failures:
        print(f"FAIL: {f}")
    if failures:
        sys.exit(1)
    print("PASS: all gates met")


def cmd_site(a):
    from .site import build_site

    path = build_site(a.run, a.corpus, a.out, repo_url=a.repo, site_url=a.contact)
    print(f"wrote {path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ragcheck", description="Find out how well your RAG works on real questions.")
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch-rijksoverheid", help="download Rijksoverheid Q&A pages (CC0) as a demo corpus")
    f.add_argument("--out", default="data/rijksoverheid_faq.jsonl")
    f.add_argument("--limit", type=int, default=400)
    f.add_argument("--delay", type=float, default=1.0, help="seconds between requests (be polite)")
    f.set_defaults(func=cmd_fetch)

    au = sub.add_parser("audit", help="run the full audit and write report.html")
    au.add_argument("--corpus", required=True, help="JSONL with id, title, text[, url]")
    au.add_argument("--out", default="out")
    au.add_argument("--items", help="JSONL test items (default: use document titles as questions)")
    au.add_argument("--variants", default="ablation", help="comma list: ablation,reworded,real_user")
    au.add_argument("--retrievers", default="bm25", help="comma list: bm25,dense,hybrid (first = primary)")
    au.add_argument("--prereg", help="YAML decision rule for a baseline-vs-candidate comparison")
    au.add_argument("--limit", type=int, help="sample this many questions")
    au.add_argument("--seed", type=int, default=42)
    au.add_argument("--lang", default="nl", choices=["nl", "en"])
    au.add_argument("--chunk-words", type=int, default=180)
    au.add_argument("--judged", help="judged.jsonl from `ragcheck judge`, to include judge calibration")
    au.add_argument("--labels", help="filled-in labelling_sheet.csv")
    au.set_defaults(func=cmd_audit)

    j = sub.add_parser("judge", help="generate answers, judge them with an LLM, export a blind labelling sheet")
    j.add_argument("--corpus", required=True)
    j.add_argument("--items", required=True, help="items.jsonl written by `ragcheck audit`")
    j.add_argument("--variant", default="real_user")
    j.add_argument("--retriever", default="bm25")
    j.add_argument("--k", type=int, default=5)
    j.add_argument("--limit", type=int, default=150)
    j.add_argument("--label-n", type=int, default=100)
    j.add_argument("--lang", default="nl", choices=["nl", "en"])
    j.add_argument("--chunk-words", type=int, default=180)
    j.add_argument("--out", default="out")
    j.set_defaults(func=cmd_judge)

    c = sub.add_parser("calibrate", help="agreement (Cohen's kappa) between LLM judge and human labels")
    c.add_argument("--judged", required=True)
    c.add_argument("--labels", required=True)
    c.add_argument("--threshold", type=float, default=0.6)
    c.set_defaults(func=cmd_calibrate)

    g = sub.add_parser("gate", help="CI gate: exit 1 if the audit misses thresholds")
    g.add_argument("--summary", default="out/summary.json")
    g.add_argument("--max-leakage", type=float, help="max share of leaky benchmark questions, e.g. 0.5")
    g.add_argument("--min-hit5", type=float, help="min hit@5 on the most realistic variant, e.g. 0.6")
    g.add_argument("--require-go", action="store_true", help="fail if any pre-registered comparison is NO-GO")
    g.set_defaults(func=cmd_gate)

    from .site import DEFAULT_REPO, DEFAULT_SITE

    st = sub.add_parser("site", help="build the public project page (docs/index.html) from an audit run")
    st.add_argument("--run", default="out/full", help="audit output folder (summary.json, items.jsonl, leakage.jsonl)")
    st.add_argument("--corpus", default="data/rijksoverheid_faq.jsonl")
    st.add_argument("--out", default="docs/index.html")
    st.add_argument("--repo", default=DEFAULT_REPO)
    st.add_argument("--contact", default=DEFAULT_SITE)
    st.set_defaults(func=cmd_site)
    return p


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
