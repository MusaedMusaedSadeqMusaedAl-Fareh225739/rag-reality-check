Our RAG benchmark said 93.5%. Real questions said 60%.

*Most RAG test sets quietly reuse the answer's own words. Here is how much that inflates retrieval scores, measured on 400 Dutch government Q&A pages, and a small open-source tool to check your own.*

![Benchmark question "Kan ik huurtoeslag krijgen?" is found at rank 1. The same question asked like a citizen is not found in the top 10.](https://musaedmusaedsadeqmusaedal-fareh225739.github.io/rag-reality-check/assets/example.png)

Many RAG projects start the same way. Someone needs a number before the demo, so we build a test set: take the FAQ titles, or ask an LLM to write a question for each document, then check whether retrieval finds the right page. The number comes back above 90% and everyone relaxes.

Then real users arrive and type things like *"cant log in after holiday"*, and the system that scored 90% can't find the page.

I wanted to know how big that gap is, measured properly rather than anecdotally. So I built a small audit and ran it on a public corpus.

## The setup

The corpus is 400 "vraag en antwoord" (question and answer) pages from rijksoverheid.nl, the Dutch central government. They are public, licensed CC0, and a realistic RAG use case: citizens asking about benefits, rent, taxes and permits.

Each page has a title that is itself a question, such as *"Kan ik huurtoeslag krijgen?"* ("Can I get housing benefit?"). That title is the classic benchmark question, and the page body is the answer. I indexed only the page bodies (indexing the title would make the test trivial) and asked: does retrieval put the right page in the top 5?

With plain keyword search (BM25), the answer is yes for **93.5%** of questions. Excellent, on paper.

## The benchmark copies its answers

The first thing the audit measures is **leakage**: how many of a question's words appear word-for-word in the page that answers it.

**86% of the benchmark questions are leaky.** On average, 83.5% of a question's content words can be found in its own answer. The question and the answer were written by the same author, in the same official vocabulary. A search engine doesn't need to understand anything; it only has to match strings.

You can see it in the scores. Leaky questions are found 96.2% of the time; the few clean ones only 76.7%.

## Asking like a citizen

Next, every question is rewritten three ways:

1. **Official key terms removed.** The two rarest words the question shares with its answer are dropped, like a citizen who doesn't know the term *huurtoeslag*. This needs no LLM.
2. **Reworded.** Same meaning, different words.
3. **Asked like a citizen.** Short, informal, from the person's own situation: *"Heb ik recht op extra geld voor mijn huur?"* ("Am I entitled to extra money for my rent?")

The rewrites come from an open-weight model (Gemma 4 12B) running locally.

Here is the part most evaluations skip. **A rewrite that changes the question makes the comparison unfair**, and LLMs do that often. In an early test, *"How do I get an emergency passport?"* became *"How do I get a passport if I have no money?"*. So a second, different model (Qwen3 14B) checks every rewrite: does it ask for exactly the same information? If any rewrite of a question fails, that question is dropped from every style, so all styles are compared on the same questions.

The check is strict: 215 of the 400 questions kept all their rewrites. All results below are on those 215.

## The results

| Question style | Keyword search (BM25) | Hybrid search |
|---|---:|---:|
| Benchmark wording | 93.5% | 96.7% |
| Official key terms removed | 39.1% | 42.8% |
| Reworded, same meaning | 43.7% | 64.7% |
| Asked like a citizen | **60.0%** | **76.3%** |

*Share of questions with the right page in the top 5 results (hit@5).*

Keyword search loses a third of its score the moment people stop using the official wording. Removing just two key terms cuts it by more than half.

![The results page: copied words highlighted, citizen questions, and the leakage grid](https://musaedmusaedsadeqmusaedal-fareh225739.github.io/rag-reality-check/assets/demo.gif)

## Is hybrid search really better? Decide before you look

Hybrid search (keywords plus embeddings, merged with reciprocal rank fusion) scores higher on citizen questions. But "the new thing scored higher" is exactly how teams fool themselves, so I wrote the decision rule into a file **before** the run:

> Switch to hybrid only if it gains at least 3 points of hit@5 on citizen-style questions, with p < 0.05 on an exact McNemar test.

The report prints the file's SHA-256, so the rule can't be quietly changed afterwards.

Result: **GO**. Hybrid gains 16.3 points (95% interval 11.2 to 21.4). Of the questions where the two systems disagree, 36 were found only by hybrid and 1 only by BM25 (p < 0.0001).

## What this means for your RAG system

1. **Check your test set for leakage before trusting any score.** If most questions share most of their words with the answer, the score is measuring string matching.
2. **Test with questions phrased like your users.** Real questions from your logs are best. LLM rewrites are a good second choice, but only with a meaning check by a different model.
3. **Never let a model grade its own work.** The model that writes rewrites or answers shouldn't be the one that checks them.
4. **Write the decision rule down before the experiment.** A paired test on the same questions (McNemar) is cheap and much harder to fool yourself with than two averages side by side.

## Try it

I packaged this as **RAG Reality Check**, an open-source Python tool. It runs offline with no GPU (BM25 and key-term removal), or with any OpenAI-compatible model server such as Ollama or vLLM for the rewrites, hybrid search and an LLM judge. Everything in this article ran on one laptop GPU with local models, so no documents left the machine.

```bash
git clone --depth 1 https://github.com/MusaedMusaedSadeqMusaedAl-Fareh225739/rag-reality-check
cd rag-reality-check && pip install .
ragcheck audit --corpus data/rijksoverheid_faq.jsonl --out out
```

It also calibrates the LLM judge against a person's labels (Cohen's kappa) and has a CI gate that fails a build when realistic quality drops.

- Code: [github.com/MusaedMusaedSadeqMusaedAl-Fareh225739/rag-reality-check](https://github.com/MusaedMusaedSadeqMusaedAl-Fareh225739/rag-reality-check)
- Live results: [the interactive results page](https://musaedmusaedsadeqmusaedal-fareh225739.github.io/rag-reality-check/)
- Full report with confidence intervals: [report](https://musaedmusaedsadeqmusaedal-fareh225739.github.io/rag-reality-check/report.html)

## Limits

This is one corpus in one language and domain. The strict meaning check means questions that are easy to rephrase may be over-represented among the 215. LLM-written "citizen" questions approximate real users; they don't replace real logs. BM25 here is a baseline, not a tuned production retriever. Results on other corpora are very welcome.

---

*I'm Musaed Al-Fareh, an AI engineer in the Netherlands working on LLM evaluation and efficient open-weight model serving. If you'd like this audit run on your own RAG system, get in touch through [alfareh.nl](https://www.alfareh.nl/).*
