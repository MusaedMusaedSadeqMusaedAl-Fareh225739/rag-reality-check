# Data card: `rijksoverheid_faq.jsonl`

| | |
|---|---|
| Source | "Vraag en antwoord" pages on [rijksoverheid.nl](https://www.rijksoverheid.nl), found through the site's public sitemap |
| Licence | CC0 (public domain), per the Rijksoverheid [copyright statement](https://www.rijksoverheid.nl/copyright) |
| Collected | 12 December 2026, with `ragcheck fetch-rijksoverheid --limit 400` (1 request per second) |
| Size | 400 documents, median 283 words |
| Language | Dutch |
| Format | One JSON object per line: `id`, `title` (the question), `text` (the answer page body), `url`, `meta.topic` |

**Processing.** The page title and the main content are kept; navigation, scripts, icons and the "Documenten" / "Heeft deze informatie u geholpen?" blocks are removed. Pages with fewer than 15 words are dropped. `id` is the first 12 characters of the SHA-1 of the URL.

**Intended use.** Benchmarking retrieval and RAG evaluation methods. The content is a snapshot and may be out of date: don't use it as legal or benefits advice.

**Not affiliated** with the Dutch government. Re-run the fetch command to get the current pages.
