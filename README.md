<div align="center">

<img src="docs/assets/social.png" alt="RAG Reality Check: the benchmark said 93.5%, real questions 60.0%" width="100%">

<h3>Your RAG benchmark is probably grading itself.</h3>

<p>
Find out how much of your retrieval score comes from test questions that copy their own answers,<br>
and what's left when people ask in their own words.
</p>

[![CI](https://github.com/MusaedMusaedSadeqMusaedAl-Fareh225739/rag-reality-check/actions/workflows/ragcheck.yml/badge.svg)](https://github.com/MusaedMusaedSadeqMusaedAl-Fareh225739/rag-reality-check/actions/workflows/ragcheck.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-2D5BD3)](LICENSE)
![Dependencies](https://img.shields.io/badge/core%20deps-2-18202B)
![Local first](https://img.shields.io/badge/runs-100%25%20local-FFE35A?labelColor=18202B)

**[Live results](https://musaedmusaedsadeqmusaedal-fareh225739.github.io/rag-reality-check/)** ·
**[Read the write-up](https://musaedmusaedsadeqmusaedal-fareh225739.github.io/rag-reality-check/article/)** ·
**[Full report](https://musaedmusaedsadeqmusaedal-fareh225739.github.io/rag-reality-check/report.html)** ·
**[Try it in 60 seconds](#try-it-in-60-seconds)** ·
**[How it works](#how-it-works)** ·
**[FAQ](#faq)**

</div>

---

Most RAG test sets are built the easy way: take the FAQ titles, or ask an LLM to write questions from each
document, and check whether retrieval finds the source page. The problem is that **those questions are written in
the answer's own words**. A search engine that only matches strings will look excellent.

We ran that experiment on 400 official Dutch government Q&A pages:

<div align="center">
<img src="docs/assets/example.png" alt="Benchmark question 'Kan ik huurtoeslag krijgen?' is found at rank 1; the same question asked like a citizen, 'Heb ik recht op extra geld voor mijn huur?', is not found in the top 10. Keyword search drops from 93.5% to 60.0%; hybrid search reaches 76.3%." width="100%">
</div>

- **86.0% of the benchmark questions are leaky.** On average 83.5% of a question's words appear in the page that answers it.
- **Keyword search drops from 93.5% to 60.0%** once questions are phrased the way citizens ask them.
- **Hybrid search holds 76.3%.** A decision rule written *before* the run says that's a real improvement: GO, p < 0.0001.

`ragcheck` turns this into a repeatable audit you can run on your own system, locally, in one command.

<div align="center">
<img src="docs/assets/demo.gif" alt="The live results page: highlighted copied words, citizen questions, and the 400-question leakage grid" width="860">
</div>

## Try it in 60 seconds

No GPU, no API key, no account. It runs offline on the bundled corpus:

```bash
git clone --depth 1 https://github.com/MusaedMusaedSadeqMusaedAl-Fareh225739/rag-reality-check
cd rag-reality-check && pip install .

ragcheck audit --corpus data/rijksoverheid_faq.jsonl --out out
```

```text
corpus: 400 documents -> 1064 chunks
test questions: 400
building variant: ablation
retriever: bm25
  original   hit@5=0.950  mrr=0.838
  ablation   hit@5=0.398  mrr=0.286
wrote out/report.html
```

Even offline, removing just the two official key terms from each question cuts the score from 95% to 40%.

Open `out/report.html`. Then plug in a model (below) for the realistic rewrites.

## Results

All question styles are scored on the same 215 questions (a paired comparison). hit@5 is the share of
questions where a chunk of the right page is in the top 5.

| Question style | Example | Keyword (BM25) | Hybrid |
|---|---|---:|---:|
| Benchmark wording | *Kan ik huurtoeslag krijgen?* | 93.5% | 96.7% |
| Official key terms removed | *Kan ik?* | 39.1% | 42.8% |
| Reworded, same meaning | *Is het mogelijk om aanspraak te maken op huurtoeslag?* | 43.7% | 64.7% |
| Asked like a citizen | *Heb ik recht op extra geld voor mijn huur?* | **60.0%** | **76.3%** |

> **Pre-registered decision: GO.** Hybrid instead of BM25, judged on citizen-style questions: 60.0% → 76.3%, **+16.3 points** (95% CI +11.2 to +21.4). Exact McNemar p < 0.0001: 36 questions found only by hybrid, 1 only by BM25. The rule (≥ +3 points and p < 0.05) was written to a file before the run; its SHA-256 is in the report.

Everything behind these numbers is in [`results/`](results/2026-12-rijksoverheid): every generated question,
every retrieval result, the [full report](https://musaedmusaedsadeqmusaedal-fareh225739.github.io/rag-reality-check/report.html)
with 95% intervals, and the [decision rule](examples/prereg_hybrid.yaml) with its SHA-256.

## What it checks

| | Question | How |
|---|---|---|
| 🔍 | **Is the benchmark testing understanding, or string matching?** | Leakage detection: word overlap and longest shared n-gram between each question and its answer; hit rates split by leaky and clean questions |
| 🗣️ | **Does it still work when people ask in their own words?** | Rewrites every question three ways (key terms removed, reworded, asked like a citizen). **A second model rejects any rewrite that changes the meaning** |
| ⚖️ | **Is the new set-up really better?** | Pre-registered A/B: the rule is fixed first and hashed into the report; exact McNemar test on paired questions; GO / NO-GO |
| 🧑‍⚖️ | **Can the AI grader be trusted?** | Blind labelling sheet for a person, then Cohen's κ with a bootstrap interval, leniency and a confusion matrix |

Output: a self-contained `report.html` a manager can read, a `summary.json` for machines, and `ragcheck gate`,
which fails CI when quality drops.

## Run it on your own RAG

### 1. Bring your documents (and, ideally, real questions)

```jsonc
// corpus.jsonl: one document per line
{"id": "doc-17", "title": "How do I reset my password?", "text": "Go to Settings ...", "url": "https://..."}

// questions.jsonl (optional): real questions from your logs beat everything
{"id": "q-1", "question": "cant log in after holiday", "gold_doc_ids": ["doc-17"]}
```

Without `--items`, document titles are used as questions: the classic FAQ benchmark, and usually a leaky one.

### 2. Point it at any OpenAI-compatible model

Ollama, vLLM, llama.cpp, LM Studio, or a hosted API. The headline run used local open-weight models:

```bash
ollama pull gemma4:12b && ollama pull qwen3:14b && ollama pull qwen3-embedding:0.6b

export RAGCHECK_BASE_URL=http://localhost:11434/v1
export RAGCHECK_MODEL=gemma4:12b                 # writes rewrites and answers
export RAGCHECK_JUDGE_MODEL=qwen3:14b            # checks and judges: never grades its own work
export RAGCHECK_EMBED_MODEL=qwen3-embedding:0.6b
export RAGCHECK_REASONING=none                   # thinking off for speed
```

### 3. Audit, decide, gate

```bash
ragcheck audit --corpus corpus.jsonl --items questions.jsonl --out out \
  --variants ablation,reworded,real_user --retrievers bm25,hybrid \
  --prereg examples/prereg_hybrid.yaml

ragcheck judge --corpus corpus.jsonl --items out/items.jsonl --out out/judge   # then label the sheet
ragcheck calibrate --judged out/judge/judged.jsonl --labels out/judge/labelling_sheet.csv

ragcheck gate --summary out/summary.json --max-leakage 0.5 --min-hit5 0.6 --require-go
```

The headline run took under an hour on one laptop GPU (RTX 4080, 12 GB), with every model fully in GPU memory.
Every LLM call is cached, so re-running reproduces the report exactly and costs nothing.

<details>
<summary><b>CLI reference</b></summary>

| Command | What it does |
|---|---|
| `ragcheck audit` | Leakage, rewrites, meaning check, retrieval, A/B decision, `report.html` + `summary.json` |
| `ragcheck judge` | Generates answers, grades them with the judge model, writes a blind labelling sheet |
| `ragcheck calibrate` | Agreement between the judge and your labels (Cohen's κ) |
| `ragcheck gate` | Exits 1 when leakage, realistic hit@5 or a pre-registered decision misses your bar |
| `ragcheck site` | Builds a public results page like [this one](https://musaedmusaedsadeqmusaedal-fareh225739.github.io/rag-reality-check/) |
| `ragcheck fetch-rijksoverheid` | Re-downloads the demo corpus (CC0, rate-limited) |

Run any command with `-h` for all options.
</details>

## How it works

```mermaid
flowchart LR
    A[Corpus] --> B[Chunks<br/>titles not indexed]
    A --> C[Benchmark questions]
    C --> D[Leakage<br/>overlap + n-gram]
    C --> E[Rewrites<br/>key terms removed,<br/>reworded, citizen]
    E --> F{Meaning check<br/>second model}
    F -- kept --> G[Retrieval<br/>BM25 / dense / hybrid]
    C --> G
    G --> H[hit@k, MRR<br/>+ intervals]
    H --> I[Pre-registered<br/>McNemar A/B]
    G --> J[Answers +<br/>LLM judge]
    J --> K[κ vs human<br/>labels]
    D & H & I & K --> L[report.html<br/>summary.json]
```

Four design decisions matter most:

1. **Titles are never indexed.** In FAQ corpora the title *is* the question; indexing it makes any benchmark trivial.
2. **No model grades its own work.** Rewrites come from one model, meaning checks and verdicts from another.
3. **Comparisons are paired.** If any rewrite of a question fails the meaning check, that question is dropped from *every* style, so no style gets the easy questions.
4. **Decisions are fixed before the data.** The A/B rule lives in a YAML file; its SHA-256 is printed in the report.

## FAQ

<details>
<summary><b>Is this only for Dutch?</b></summary>

No. Prompts exist for Dutch and English (`--lang nl|en`), and the leakage and retrieval code is language-agnostic
apart from light stemming. The demo corpus is Dutch because government Q&A is a realistic, public, well-licensed
RAG use case.
</details>

<details>
<summary><b>Do I need a GPU or an API key?</b></summary>

No. The offline audit (BM25 + key-term removal) runs on any laptop. Rewrites, hybrid retrieval and the judge need
a model: a local one through Ollama or vLLM, or any hosted OpenAI-compatible API.
</details>

<details>
<summary><b>Does my data leave my machine?</b></summary>

Only if you point `RAGCHECK_BASE_URL` at a hosted API. With a local server, nothing leaves the machine. That's how
the headline results were produced.
</details>

<details>
<summary><b>Why were only 215 of 400 questions scored?</b></summary>

The meaning check is deliberately strict: if any rewrite of a question changed what it asks, the question is
dropped from all styles. Kept per style: reworded, same meaning 85.8%, asked like a citizen 60.2%. Questions that are easy to rephrase may be over-represented,
which is why the leakage figures are reported on the same set.
</details>

<details>
<summary><b>How is this different from RAG evaluation frameworks?</b></summary>

It's complementary. Most frameworks score a RAG system *given* a test set. `ragcheck` asks whether the test set
itself can be trusted (leakage, realistic phrasing, a calibrated judge) and whether a change is a real improvement
(paired test, rule fixed in advance). You can feed its realistic questions into any framework you already use.
</details>

## Roadmap

- [x] Leakage detection, realistic rewrites with a meaning check, paired A/B decisions
- [x] Judge calibration with blind human labels
- [x] Public results page and CI gate
- [ ] Human-labelled judge calibration on the demo run
- [ ] Reranker step (e.g. Qwen3-Reranker) in the A/B comparison
- [ ] Second public corpus in English
- [ ] Release on PyPI

Ideas and results on other corpora are very welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

```bibtex
@software{alfareh_rag_reality_check_2026,
  author = {Al-Fareh, Musaed},
  title  = {RAG Reality Check: auditing retrieval-augmented generation on realistic questions},
  year   = {2026},
  url    = {https://github.com/MusaedMusaedSadeqMusaedAl-Fareh225739/rag-reality-check}
}
```

## License

Code under MIT. Demo corpus: Rijksoverheid content under CC0. This project is independent and not affiliated
with the Dutch government.

---

<div align="center">

Built by **Musaed Al-Fareh**, AI engineer in the Netherlands, working on LLM evaluation and efficient
open-weight model serving.<br>
Want this audit run on your own RAG system? **[alfareh.nl](https://www.alfareh.nl/)**

If this stopped you from shipping a misleading number, a ⭐ helps others find it.

</div>
