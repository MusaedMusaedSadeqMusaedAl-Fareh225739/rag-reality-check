# Contributing

Thanks for helping make RAG evaluation more honest.

## Set up

```bash
git clone https://github.com/MusaedMusaedSadeqMusaedAl-Fareh225739/rag-reality-check
cd rag-reality-check
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
ruff check ragcheck tests
pytest -q
```

Tests run offline. LLM behaviour is tested against a mocked OpenAI-compatible server, so no GPU or API key is needed.

## Guidelines

- **Every number must be reproducible.** New metrics come with a confidence interval or a significance test, and LLM calls go through `LLMClient` so they are cached.
- **No model grades its own work.** Anything that checks or judges an LLM output uses `client.judge_model`.
- **Keep the core dependency-light.** The base install needs only `httpx` and `pyyaml`. Heavier tools belong in an optional extra.
- Add a test for each bug fix or feature, and keep `ruff check` clean.

## Good first contributions

- A corpus loader for another public Q&A source (another language is especially welcome).
- Better Dutch/English stemming for the leakage detector.
- A reranker step for the retrieval comparison.

## Reporting results

If you run `ragcheck` on a public corpus, open an issue with your `summary.json`. Interesting results may be added to the README.
