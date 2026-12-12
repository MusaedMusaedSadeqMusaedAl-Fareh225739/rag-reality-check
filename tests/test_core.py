import json

import httpx
import pytest

from ragcheck.compare import compare
from ragcheck.corpus import Document, chunk_corpus, chunk_document, save_documents
from ragcheck.judge import calibrate, parse_verdict
from ragcheck.leakage import longest_shared_ngram, score_items
from ragcheck.llm import LLMClient
from ragcheck.metrics import ItemResult, run_retrieval, summarize
from ragcheck.retrieval import BM25
from ragcheck.rewrite import ablate, check_meaning, make_variants
from ragcheck.stats import cohen_kappa, mcnemar_exact, wilson_interval
from ragcheck.testset import TestItem, from_faq_titles

DOCS = [
    Document("d1", "Hoe hoog is de huurtoeslag?",
             "De hoogte van de huurtoeslag hangt af van uw inkomen en de huur.\nU vraagt huurtoeslag aan bij Dienst Toeslagen."),
    Document("d2", "Wanneer krijg ik kinderbijslag?",
             "Kinderbijslag krijgt u voor kinderen tot 18 jaar. De SVB betaalt de kinderbijslag per kwartaal."),
    Document("d3", "Hoe vraag ik een paspoort aan?",
             "Een paspoort vraagt u aan bij uw gemeente. Neem een pasfoto mee en uw oude reisdocument."),
]


def test_chunking_excludes_title_and_respects_size():
    long = Document("x", "Titel", " ".join(f"w{i}" for i in range(500)))
    chunks = chunk_document(long, max_words=100, overlap=20)
    assert len(chunks) >= 5
    assert all(len(c.text.split()) <= 100 for c in chunks)
    assert all("Titel" not in c.text for c in chunk_corpus(DOCS))


def test_bm25_finds_lexical_match():
    chunks = chunk_corpus(DOCS)
    top = BM25(chunks).search("huurtoeslag inkomen", k=1)
    assert top[0][0].startswith("d1")


def test_retrieval_metrics():
    chunks = chunk_corpus(DOCS)
    items = from_faq_titles(DOCS)
    res = run_retrieval(BM25(chunks), items, chunks)
    s = summarize(res)
    assert s["n"] == 3 and s["hit@5"] == 1.0 and 0 < s["mrr"] <= 1


def test_leakage_flags_copied_question():
    chunks = chunk_corpus(DOCS)
    leaky = TestItem("a", "Hoe vraagt u huurtoeslag aan?", ["d1"])
    clean = TestItem("b", "ik verdien weinig, krijg ik geld voor mijn woning?", ["d1"])
    s_leaky, s_clean = score_items([leaky, clean], chunks)
    assert s_leaky.flagged and s_leaky.term_overlap == 1.0
    assert s_clean.term_overlap < s_leaky.term_overlap


def test_longest_ngram():
    assert longest_shared_ngram("a b c d".split(), "x a b c y".split()) == 3
    assert longest_shared_ngram(["q"], ["z"]) == 0


def test_ablation_removes_most_specific_shared_terms():
    idf = {"huurtoeslag": 3.0, "vraagt": 0.5}
    q = ablate("Hoe vraagt u huurtoeslag aan?", DOCS[0].text, idf, n_remove=1)
    assert "huurtoeslag" not in q.lower() and "vraagt" in q
    assert q.endswith("?")


def test_llm_variants_require_llm():
    chunks = chunk_corpus(DOCS)
    with pytest.raises(ValueError):
        make_variants(from_faq_titles(DOCS), chunks, ["reworded"], client=LLMClient())


def test_llm_client_with_mock_server_and_cache(tmp_path):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        body = json.loads(request.content)
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"choices": [{"message": {"content": "<think>x</think>Mag ik geld voor huur?"}}]})
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [1.0, float(i)]} for i, _ in enumerate(body["input"])]})

    client = LLMClient("http://fake/v1", model="m", embed_model="e", cache_dir=tmp_path,
                       transport=httpx.MockTransport(handler))
    chunks = chunk_corpus(DOCS)
    variants = make_variants(from_faq_titles(DOCS), chunks, ["real_user"], client=client)
    assert variants[0].question == "Mag ik geld voor huur?"
    assert variants[0].variant == "real_user" and variants[0].source_id == "d1"
    n = calls["n"]
    make_variants(from_faq_titles(DOCS), chunks, ["real_user"], client=client)
    assert calls["n"] == n  # served from cache
    assert len(client.embed(["a", "b"])) == 2


def test_stats():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) < 0.01
    assert abs(mcnemar_exact(5, 5) - 1.0) < 1e-9
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi


def _res(hits):
    return [ItemResult(str(i), str(i), "real_user", "q", 1 if h else None) for i, h in enumerate(hits)]


def test_compare_go_and_nogo():
    rule = {"name": "t", "baseline": "a", "candidate": "b", "variant": "real_user", "metric": "hit@5",
            "alpha": 0.05, "min_improvement": 0.03}
    go = compare(_res([0] * 40 + [1] * 60), _res([1] * 100), rule)
    assert go["decision"] == "GO" and go["only_candidate_correct"] == 40
    nogo = compare(_res([0] * 2 + [1] * 98), _res([1] * 100), rule)
    assert nogo["decision"] == "NO-GO" and nogo["reasons"]


def test_judge_parsing_and_calibration():
    assert parse_verdict('{"verdict": "PASS", "reason": "ok"}') == (1, "ok")
    assert parse_verdict("FAIL because") [0] == 0
    judged = [{"id": str(i), "judge": i % 2} for i in range(20)]
    labels = {str(i): i % 2 for i in range(20)}
    cal = calibrate(judged, labels)
    assert cal["kappa"] == 1.0 and cal["verdict"] == "trusted"
    assert "error" in calibrate(judged[:5], labels)


def test_full_audit_offline(tmp_path):
    from ragcheck.pipeline import run_audit

    corpus = tmp_path / "c.jsonl"
    save_documents(corpus, DOCS)
    s = run_audit(str(corpus), str(tmp_path / "out"), ["ablation"], ["bm25"], client=LLMClient(), log=lambda m: None)
    assert s["retrieval"]["bm25"]["original"]["hit@5"] >= s["retrieval"]["bm25"]["ablation"]["hit@5"]
    html = (tmp_path / "out" / "report.html").read_text(encoding="utf-8")
    assert "RAG Reality Check" in html and "<svg" in html


def test_meaning_check_uses_judge_model(tmp_path):
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body["model"])
        same = "huur" in body["messages"][0]["content"].split("Question 2:")[1]
        return httpx.Response(200, json={"choices": [{"message": {"content": f'{{"same": {str(same).lower()}}}'}}]})

    client = LLMClient("http://fake/v1", model="gen", judge_model="checker", cache_dir=tmp_path,
                       transport=httpx.MockTransport(handler))
    originals = from_faq_titles(DOCS[:2])
    variants = [TestItem("d1::real_user", "geld voor huur?", ["d1"], "real_user", "d1"),
                TestItem("d2::real_user", "iets heel anders?", ["d2"], "real_user", "d2")]
    kept = check_meaning(client, originals, variants)
    assert seen == ["checker", "checker"]
    assert variants[0].meta["meaning_ok"] and not variants[1].meta["meaning_ok"]
    assert kept == {"real_user": 0.5}


def test_site_builds_from_audit(tmp_path):
    from ragcheck.pipeline import run_audit
    from ragcheck.site import build_site

    corpus = tmp_path / "c.jsonl"
    save_documents(corpus, DOCS)
    run_audit(str(corpus), str(tmp_path / "out"), ["ablation"], ["bm25"], client=LLMClient(), log=lambda m: None)
    page = build_site(str(tmp_path / "out"), str(corpus), str(tmp_path / "docs" / "index.html")).read_text(encoding="utf-8")
    assert "__DATA__" not in page and "__REPO__" not in page
    assert '"squares"' in page and "not affiliated" in page
