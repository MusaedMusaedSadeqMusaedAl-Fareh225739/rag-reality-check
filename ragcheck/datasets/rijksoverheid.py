"""Download Rijksoverheid 'vraag en antwoord' pages into a JSONL corpus.

Rijksoverheid.nl content is published under CC0 (see https://www.rijksoverheid.nl/copyright).
The crawler reads the public sitemap, is rate-limited, and identifies itself honestly.
"""
from __future__ import annotations

import hashlib
import html
import re
import time
from collections.abc import Callable, Iterator

import httpx

from ..corpus import Document

BASE = "https://www.rijksoverheid.nl"
USER_AGENT = "rag-reality-check/0.1 (open-source RAG evaluation research)"

_LOC = re.compile(r"<loc>([^<]+)</loc>")
_H1 = re.compile(r"<h1[^>]*>(.*?)</h1>", re.S)
_END_MARKERS = ("\nDocumenten\n", "\nHeeft deze informatie u geholpen", "\nZie ook\n")


def _client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True)


def faq_urls(client: httpx.Client, max_sitemaps: int = 60, limit: int | None = None) -> list[str]:
    index = client.get(f"{BASE}/sitemap.xml").text
    sitemaps = [u for u in _LOC.findall(index) if "/sitemap/" in u][:max_sitemaps]
    urls: list[str] = []
    for sm in sitemaps:
        for u in _LOC.findall(client.get(sm).text):
            if "/vraag-en-antwoord/" in u:
                urls.append(u.strip())
        if limit and len(urls) >= limit:
            break
    seen: set[str] = set()
    uniq = [u for u in urls if not (u in seen or seen.add(u))]
    return uniq[:limit] if limit else uniq


def parse_faq(page: str, url: str) -> Document | None:
    m = _H1.search(page)
    if not m:
        return None
    title = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
    start, end = page.find("<main"), page.find("</main>")
    if start < 0 or end < 0:
        return None
    body = page[start:end]
    body = re.sub(r"<(svg|script|style|nav|form)\b.*?</\1>", "", body, flags=re.S)
    body = re.sub(r"<(/p|/h2|/h3|/h4|/li|br|/tr)[^>]*>", "\n", body)
    text = html.unescape(re.sub(r"<[^>]+>", "", body)).replace("\xa0", " ")
    text = "\n" + text
    for marker in _END_MARKERS:
        i = text.find(marker)
        if i > 0:
            text = text[:i]
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(ln for ln in lines if ln)
    if len(text.split()) < 15:
        return None
    topic = url.rstrip("/").split("/")[-2]
    doc_id = hashlib.sha1(url.encode()).hexdigest()[:12]
    return Document(id=doc_id, title=title, text=text, url=url, meta={"topic": topic, "source": "rijksoverheid.nl", "license": "CC0"})


def crawl(limit: int = 300, delay: float = 1.0, max_sitemaps: int = 60,
          log: Callable[[str], None] = print) -> Iterator[Document]:
    with _client() as client:
        urls = faq_urls(client, max_sitemaps=max_sitemaps, limit=limit)
        log(f"found {len(urls)} vraag-en-antwoord URLs")
        for i, url in enumerate(urls, 1):
            try:
                r = client.get(url)
                r.raise_for_status()
                doc = parse_faq(r.text, url)
                if doc:
                    yield doc
            except httpx.HTTPError as exc:
                log(f"skip {url}: {exc}")
            if i % 25 == 0:
                log(f"  {i}/{len(urls)} pages")
            time.sleep(delay)
