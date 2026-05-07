"""LLM and embedding clients.

Provider-agnostic, tiny wrapper layer. Two real providers are supported:

* ``openai`` (chat completions + embeddings; we use JSON mode for extraction)
* ``anthropic`` (messages API; tool-call style extraction not used here — we
  prompt for JSON and parse)

When no API key is configured we fall back to:

* ``rule_based_extract`` (regex/heuristic extraction over the raw turn text)
* ``hash_embed`` (deterministic but low-quality embedding)

The fallbacks let the contract endpoints work end-to-end without external
dependencies, which is critical for ``docker compose up`` on a clean machine
that hasn't been given an API key — we still want the smoke test to succeed.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import has_embeddings, has_llm, settings

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# HTTP client (singleton, lazily created)
# ---------------------------------------------------------------------------

_client: httpx.AsyncClient | None = None


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=10.0))
    return _client


async def aclose_http() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


async def embed_one(text: str) -> list[float]:
    vecs = await embed_many([text])
    return vecs[0]


async def embed_many(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    s = settings()
    # Empty strings → fallback embedding (OpenAI rejects empty input).
    cleaned = [t if (t and t.strip()) else " " for t in texts]
    if not has_embeddings():
        return [hash_embed(t, s.embedding_dim) for t in cleaned]
    try:
        return await _openai_embed(cleaned)
    except Exception as e:  # pragma: no cover — observability path
        log.warning("embedding fallback (provider error): %s", e)
        return [hash_embed(t, s.embedding_dim) for t in cleaned]


async def _openai_embed(texts: list[str]) -> list[list[float]]:
    s = settings()
    headers = {
        "Authorization": f"Bearer {s.openai_api_key}",
        "Content-Type": "application/json",
    }
    body = {"model": s.embedding_model, "input": texts}
    async for attempt in AsyncRetrying(
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((httpx.HTTPError,)),
        reraise=True,
    ):
        with attempt:
            r = await _http().post(
                f"{s.openai_base_url}/embeddings", headers=headers, json=body
            )
            r.raise_for_status()
            data = r.json()
            return [d["embedding"] for d in data["data"]]
    raise RuntimeError("unreachable")


def hash_embed(text: str, dim: int) -> list[float]:
    """Deterministic, low-quality embedding used only when no API key is set.

    Approximates a bag-of-tokens vector: tokenize, then hash each token to a
    sparse position. L2-normalised. Quality is poor compared to a real model
    but it is enough for the service to keep running and for unit tests.
    """
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        tokens = [" "]
    vec = [0.0] * dim
    for tok in tokens:
        h = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % dim
        sign = 1.0 if (h[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


# ---------------------------------------------------------------------------
# Chat / extraction
# ---------------------------------------------------------------------------


async def chat_json(system: str, user: str, *, max_tokens: int = 2048) -> dict[str, Any] | None:
    """Run a one-shot chat that should return a JSON object. Returns None on failure."""
    s = settings()
    if not has_llm():
        return None
    try:
        if s.llm_provider == "openai":
            text = await _openai_chat(system, user, max_tokens=max_tokens, json_mode=True)
        elif s.llm_provider == "anthropic":
            text = await _anthropic_chat(system, user, max_tokens=max_tokens)
        else:
            return None
    except Exception as e:
        log.warning("LLM chat failed: %s", e)
        return None
    return _parse_json_blob(text)


async def _openai_chat(
    system: str, user: str, *, max_tokens: int, json_mode: bool
) -> str:
    s = settings()
    headers = {
        "Authorization": f"Bearer {s.openai_api_key}",
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": s.extraction_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    async for attempt in AsyncRetrying(
        wait=wait_exponential(multiplier=1, min=1, max=8),
        stop=stop_after_attempt(2),
        retry=retry_if_exception_type((httpx.HTTPError,)),
        reraise=True,
    ):
        with attempt:
            r = await _http().post(
                f"{s.openai_base_url}/chat/completions", headers=headers, json=body
            )
            r.raise_for_status()
            data = r.json()
            return data["choices"][0]["message"]["content"]
    raise RuntimeError("unreachable")


async def _anthropic_chat(system: str, user: str, *, max_tokens: int) -> str:
    s = settings()
    headers = {
        "x-api-key": s.anthropic_api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    body = {
        "model": s.extraction_model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "temperature": 0.0,
    }
    r = await _http().post(f"{s.anthropic_base_url}/messages", headers=headers, json=body)
    r.raise_for_status()
    data = r.json()
    blocks = data.get("content", [])
    parts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
    return "".join(parts)


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _parse_json_blob(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    candidates: list[str] = []
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        candidates.append(fence.group(1))
    candidates.append(text)
    for c in candidates:
        c = c.strip()
        try:
            return json.loads(c)
        except Exception:
            # Try to locate the largest balanced JSON object.
            start = c.find("{")
            if start == -1:
                continue
            depth = 0
            for i in range(start, len(c)):
                if c[i] == "{":
                    depth += 1
                elif c[i] == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(c[start : i + 1])
                        except Exception:
                            break
    return None
