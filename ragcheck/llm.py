"""Minimal OpenAI-compatible client (vLLM, Ollama, llama.cpp server, OpenAI, LM Studio...).

Configuration via environment variables:
    RAGCHECK_BASE_URL     e.g. http://localhost:8000/v1   (vLLM)  or http://localhost:11434/v1 (Ollama)
    RAGCHECK_API_KEY      optional for local servers
    RAGCHECK_MODEL        chat model name, e.g. Qwen/Qwen3-8B-AWQ
    RAGCHECK_EMBED_MODEL  embedding model name, e.g. BAAI/bge-m3
    RAGCHECK_JUDGE_MODEL  optional second model for checking/judging (default: RAGCHECK_MODEL);
                          use a different model than the generator so nothing grades its own work
    RAGCHECK_REASONING    optional reasoning_effort for thinking models ("none" = thinking off)

Every call is cached on disk (keyed by the full request), so runs are reproducible and
re-running a report costs nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import httpx

_THINK = re.compile(r"<think>.*?</think>", re.S)


class LLMNotConfigured(RuntimeError):
    pass


class LLMClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, embed_model: str | None = None,
                 judge_model: str | None = None, reasoning: str | None = None, cache_dir: str | Path = ".ragcheck_cache", timeout: float = 180,
                 transport: httpx.BaseTransport | None = None):
        self.base_url = (base_url or "").rstrip("/")
        self.model = model
        self.embed_model = embed_model
        self.judge_model = judge_model or model
        self.reasoning = reasoning
        self.cache_dir = Path(cache_dir)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(headers=headers, timeout=timeout, transport=transport)

    @classmethod
    def from_env(cls, **kw) -> LLMClient:
        return cls(
            base_url=os.getenv("RAGCHECK_BASE_URL"),
            api_key=os.getenv("RAGCHECK_API_KEY"),
            model=os.getenv("RAGCHECK_MODEL"),
            embed_model=os.getenv("RAGCHECK_EMBED_MODEL"),
            judge_model=os.getenv("RAGCHECK_JUDGE_MODEL"),
            reasoning=os.getenv("RAGCHECK_REASONING"),
            **kw,
        )

    @property
    def can_chat(self) -> bool:
        return bool(self.base_url and self.model)

    @property
    def can_embed(self) -> bool:
        return bool(self.base_url and self.embed_model)

    # ---- cache -------------------------------------------------------------------------
    def _cache_path(self, kind: str, payload: dict) -> Path:
        key = hashlib.sha256(json.dumps([self.base_url, payload], sort_keys=True).encode()).hexdigest()
        return self.cache_dir / kind / key[:2] / f"{key}.json"

    def _cached(self, kind: str, payload: dict, fn):
        path = self._cache_path(kind, payload)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        result = fn()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return result

    # ---- API ---------------------------------------------------------------------------
    def chat(self, messages: list[dict], temperature: float = 0.0, max_tokens: int = 512,
             model: str | None = None) -> str:
        if not self.can_chat:
            raise LLMNotConfigured("set RAGCHECK_BASE_URL and RAGCHECK_MODEL to use LLM features")
        payload = {"model": model or self.model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens}
        if self.reasoning:
            payload["reasoning_effort"] = self.reasoning

        def call():
            r = self._http.post(f"{self.base_url}/chat/completions", json=payload)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""

        text = self._cached("chat", payload, call)
        return _THINK.sub("", text).strip()

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not self.can_embed:
            raise LLMNotConfigured("set RAGCHECK_BASE_URL and RAGCHECK_EMBED_MODEL to use dense retrieval")
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            payload = {"model": self.embed_model, "input": batch}

            def call(payload=payload):
                r = self._http.post(f"{self.base_url}/embeddings", json=payload)
                r.raise_for_status()
                data = sorted(r.json()["data"], key=lambda d: d["index"])
                return [d["embedding"] for d in data]

            out.extend(self._cached("embed", payload, call))
        return out
