# Changelog

## 0.1.0 (2026-12-12)

First public release.

- Leakage detection: term overlap and longest shared n-gram between each question and its answer, with hit rates split by leaky and clean questions.
- Realistic question variants: key-term removal (offline), reworded and real-user questions (LLM, Dutch and English), with a meaning check by a second model.
- Retrieval: BM25 (pure Python), dense and hybrid (reciprocal rank fusion) through any OpenAI-compatible embedding endpoint.
- Pre-registered A/B comparison: exact McNemar test, paired bootstrap interval, GO / NO-GO decision, SHA-256 of the decision rule in the report.
- LLM judge with a blind human-labelling sheet and calibration (Cohen's kappa with bootstrap interval, leniency, confusion matrix).
- Self-contained HTML report, `summary.json`, `ragcheck gate` for CI, and `ragcheck site` for a public results page.
- Demo corpus: 400 Rijksoverheid vraag-en-antwoord pages (CC0).
