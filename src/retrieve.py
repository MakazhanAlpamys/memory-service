"""Hybrid retrieval.

Four parallel channels — vector and BM25 over both ``memories`` and ``turns`` —
fused with Reciprocal Rank Fusion (RRF). On top of that we layer:

* a *direct key lookup* for high-priority canonical facts the agent almost
  always wants in context (location, employment, allergies, pets, ...);

* a small *multi-hop expansion* — if the top result mentions an entity (a pet
  name, a person's first name) we pull memories whose ``key`` references that
  entity. This is what makes "what city does the user with the dog named
  Biscuit live in?" answerable in one ``/recall`` call.

We deliberately compute scores in Python rather than as a single SQL because
each channel needs a different scoring/normalising scheme and Postgres' BM25
implementations lag behind tsvector ranks.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

from .config import settings
from .db import conn, to_pgvector
from .llm import embed_one

log = logging.getLogger(__name__)


@dataclass
class RetrievalHit:
    kind: str          # "memory" | "turn"
    id: str
    score: float
    text: str
    metadata: dict[str, Any]
    # Memory-specific:
    type: str | None = None
    key: str | None = None
    value: str | None = None
    active: bool = True
    confidence: float = 1.0
    # Turn-specific:
    session_id: str | None = None
    timestamp: Any = None
    source_turn_id: str | None = None


def _to_tsquery(text: str) -> str:
    """Build a tolerant tsquery: each token OR'd, prefix-matched."""
    toks = re.findall(r"[A-Za-z0-9_]{2,}", text)
    if not toks:
        return ""
    return " | ".join(f"{t.lower()}:*" for t in toks)


async def _vec_memories(
    user_id: str | None, qvec: list[float], k: int, only_active: bool = True
) -> list[RetrievalHit]:
    if not user_id:
        return []
    async with conn() as c:
        rows = await c.fetch(
            f"""
            SELECT id, type, key, value, active, confidence, source_turn_id, session_id,
                   1.0 - (embedding <=> $2::vector) AS score
            FROM memories
            WHERE user_id = $1
              {"AND active = TRUE" if only_active else ""}
              AND embedding IS NOT NULL
            ORDER BY embedding <=> $2::vector
            LIMIT $3
            """,
            user_id,
            to_pgvector(qvec),
            k,
        )
    return [
        RetrievalHit(
            kind="memory",
            id=str(r["id"]),
            score=float(r["score"]),
            text=f"{r['key']}: {r['value']}",
            metadata={},
            type=r["type"],
            key=r["key"],
            value=r["value"],
            active=r["active"],
            confidence=float(r["confidence"]),
            source_turn_id=str(r["source_turn_id"]) if r["source_turn_id"] else None,
            session_id=r["session_id"],
        )
        for r in rows
    ]


async def _bm25_memories(
    user_id: str | None, q: str, k: int, only_active: bool = True
) -> list[RetrievalHit]:
    if not user_id:
        return []
    tsq = _to_tsquery(q)
    if not tsq:
        return []
    async with conn() as c:
        rows = await c.fetch(
            f"""
            SELECT id, type, key, value, active, confidence, source_turn_id, session_id,
                   ts_rank_cd(text_tsv, to_tsquery('english', $2)) AS score
            FROM memories
            WHERE user_id = $1
              {"AND active = TRUE" if only_active else ""}
              AND text_tsv @@ to_tsquery('english', $2)
            ORDER BY score DESC
            LIMIT $3
            """,
            user_id,
            tsq,
            k,
        )
    return [
        RetrievalHit(
            kind="memory",
            id=str(r["id"]),
            score=float(r["score"]),
            text=f"{r['key']}: {r['value']}",
            metadata={},
            type=r["type"],
            key=r["key"],
            value=r["value"],
            active=r["active"],
            confidence=float(r["confidence"]),
            source_turn_id=str(r["source_turn_id"]) if r["source_turn_id"] else None,
            session_id=r["session_id"],
        )
        for r in rows
    ]


async def _vec_turns(
    user_id: str | None, session_id: str | None, qvec: list[float], k: int,
) -> list[RetrievalHit]:
    """Vector search over turns. Filter is user_id if provided, else session_id."""
    if not (user_id or session_id):
        return []
    args: list[Any] = []
    if user_id:
        args.append(user_id)
        where = f"user_id = ${len(args)}"
    else:
        args.append(session_id)
        where = f"session_id = ${len(args)}"
    args.append(to_pgvector(qvec))
    args.append(k)
    sql = f"""
        SELECT id, session_id, user_id, text_content, timestamp, metadata,
               1.0 - (embedding <=> ${len(args)-1}::vector) AS score
        FROM turns
        WHERE {where} AND embedding IS NOT NULL
        ORDER BY embedding <=> ${len(args)-1}::vector
        LIMIT ${len(args)}
    """
    async with conn() as c:
        rows = await c.fetch(sql, *args)
    return [
        RetrievalHit(
            kind="turn",
            id=str(r["id"]),
            score=float(r["score"]),
            text=r["text_content"],
            metadata=dict(r["metadata"] or {}),
            session_id=r["session_id"],
            timestamp=r["timestamp"],
            source_turn_id=str(r["id"]),
        )
        for r in rows
    ]


async def _bm25_turns(
    user_id: str | None, session_id: str | None, q: str, k: int,
) -> list[RetrievalHit]:
    if not (user_id or session_id):
        return []
    tsq = _to_tsquery(q)
    if not tsq:
        return []
    args: list[Any] = []
    if user_id:
        args.append(user_id)
        where = f"user_id = ${len(args)}"
    else:
        args.append(session_id)
        where = f"session_id = ${len(args)}"
    args.append(tsq)
    args.append(k)
    sql = f"""
        SELECT id, session_id, user_id, text_content, timestamp, metadata,
               ts_rank_cd(text_tsv, to_tsquery('english', ${len(args)-1})) AS score
        FROM turns
        WHERE {where}
          AND text_tsv @@ to_tsquery('english', ${len(args)-1})
        ORDER BY score DESC
        LIMIT ${len(args)}
    """
    async with conn() as c:
        rows = await c.fetch(sql, *args)
    return [
        RetrievalHit(
            kind="turn",
            id=str(r["id"]),
            score=float(r["score"]),
            text=r["text_content"],
            metadata=dict(r["metadata"] or {}),
            session_id=r["session_id"],
            timestamp=r["timestamp"],
            source_turn_id=str(r["id"]),
        )
        for r in rows
    ]


def rrf_fuse(channels: list[list[RetrievalHit]], rrf_k: int) -> list[RetrievalHit]:
    """Reciprocal-rank fusion across channels.

    Hits are deduplicated on (kind, id). Final score = sum_c 1/(rrf_k + rank_c).
    """
    scores: dict[tuple[str, str], float] = {}
    seen: dict[tuple[str, str], RetrievalHit] = {}
    for ch in channels:
        for rank, hit in enumerate(ch):
            key = (hit.kind, hit.id)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
            if key not in seen:
                seen[key] = hit
    fused = []
    for key, sc in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
        h = seen[key]
        h.score = sc
        fused.append(h)
    return fused


# ---------------------------------------------------------------------------
# Public retrieval entrypoints
# ---------------------------------------------------------------------------


async def hybrid_search(
    *,
    query: str,
    user_id: str | None,
    session_id: str | None,
    top_k: int,
    only_active: bool = True,
) -> list[RetrievalHit]:
    """Run all four channels in parallel and fuse with RRF."""
    s = settings()
    qvec = await embed_one(query) if query.strip() else None
    per_channel = max(s.recall_top_k_per_channel, top_k)

    import asyncio

    tasks = []
    if qvec is not None:
        tasks.append(_vec_memories(user_id, qvec, per_channel, only_active=only_active))
        tasks.append(_vec_turns(user_id, session_id, qvec, per_channel))
    tasks.append(_bm25_memories(user_id, query, per_channel, only_active=only_active))
    tasks.append(_bm25_turns(user_id, session_id, query, per_channel))
    channels = await asyncio.gather(*tasks)

    fused = rrf_fuse(list(channels), rrf_k=s.rrf_k)
    return fused[:top_k]


# Multi-hop expansion ---------------------------------------------------------

_ENTITY_RE = re.compile(r"\b([A-Z][a-z]{2,})\b")


def extract_entities(text: str) -> list[str]:
    return list({m.group(1) for m in _ENTITY_RE.finditer(text or "")})


async def expand_via_entities(
    *, user_id: str | None, hits: Iterable[RetrievalHit], top_k: int
) -> list[RetrievalHit]:
    """Pull memories whose key/value mentions entities from the top hits.

    This is what lets the system answer multi-hop questions where the entity
    bridge is already in storage but not in the query string itself.
    """
    if not user_id:
        return []
    seed = " ".join(h.text for h in list(hits)[:5])
    entities = extract_entities(seed)
    if not entities:
        return []
    tsq = " | ".join(f"{e.lower()}:*" for e in entities)
    async with conn() as c:
        rows = await c.fetch(
            """
            SELECT id, type, key, value, active, confidence, source_turn_id, session_id,
                   ts_rank_cd(text_tsv, to_tsquery('english', $2)) AS score
            FROM memories
            WHERE user_id = $1
              AND active = TRUE
              AND text_tsv @@ to_tsquery('english', $2)
            ORDER BY score DESC
            LIMIT $3
            """,
            user_id,
            tsq,
            top_k,
        )
    return [
        RetrievalHit(
            kind="memory",
            id=str(r["id"]),
            score=float(r["score"]),
            text=f"{r['key']}: {r['value']}",
            metadata={"hop": "entity"},
            type=r["type"],
            key=r["key"],
            value=r["value"],
            active=r["active"],
            confidence=float(r["confidence"]),
            source_turn_id=str(r["source_turn_id"]) if r["source_turn_id"] else None,
            session_id=r["session_id"],
        )
        for r in rows
    ]


# Direct high-priority key dump ----------------------------------------------


# Conservative English stopword set used ONLY for the on-topic gate. We drop
# these from the query before issuing the BM25 count so that a sentence like
# "what's the weather in Tokyo right now?" doesn't accidentally trigger an
# on-topic match on a stored turn that just happens to contain the word "now".
_GATE_STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "but", "if", "then", "than", "this", "that",
    "these", "those", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "should",
    "can", "could", "may", "might", "must", "shall", "of", "in", "on", "at",
    "to", "for", "with", "by", "from", "as", "into", "out", "up", "down",
    "over", "under", "off", "now", "just", "very", "too", "so", "such",
    "some", "any", "all", "no", "not", "nor", "only", "own", "same",
    "what", "when", "where", "why", "how", "who", "whom", "whose", "which",
    "i", "me", "my", "you", "your", "we", "our", "they", "their", "he", "she",
    "him", "her", "his", "hers", "it", "its", "right", "now", "today",
    "tomorrow", "yesterday", "currently", "really", "actually",
})


def _gate_tsquery(query: str) -> str:
    """Like _to_tsquery but with a stopword filter to be conservative."""
    toks = re.findall(r"[A-Za-z0-9_]{2,}", query.lower())
    informative = [t for t in toks if t not in _GATE_STOPWORDS and len(t) >= 3]
    if not informative:
        return ""
    return " | ".join(f"{t}:*" for t in informative)


async def bm25_count(
    *, query: str, user_id: str | None, session_id: str | None
) -> int:
    """Count of BM25 (tsvector/ts_rank) hits across memories+turns.

    Used by the noise-resistance gate in ``recall.assemble``: if no row in
    either table even matches the stemmed (and stopword-filtered) tsquery,
    the query is off-topic.
    """
    tsq = _gate_tsquery(query)
    if not tsq:
        return 0
    n = 0
    async with conn() as c:
        if user_id:
            row = await c.fetchrow(
                """
                SELECT COUNT(*)::int AS n
                FROM memories
                WHERE user_id = $1
                  AND active = TRUE
                  AND text_tsv @@ to_tsquery('english', $2)
                """,
                user_id,
                tsq,
            )
            n += int(row["n"]) if row else 0
        if user_id or session_id:
            args = []
            if user_id:
                args.append(user_id)
                where = f"user_id = ${len(args)}"
            else:
                args.append(session_id)
                where = f"session_id = ${len(args)}"
            args.append(tsq)
            sql = f"""
                SELECT COUNT(*)::int AS n
                FROM turns
                WHERE {where} AND text_tsv @@ to_tsquery('english', ${len(args)})
            """
            row = await c.fetchrow(sql, *args)
            n += int(row["n"]) if row else 0
    return n


async def fetch_priority_memories(user_id: str | None) -> list[RetrievalHit]:
    """Always-on facts: name, location, employment, family, pets, allergies, ..."""
    if not user_id:
        return []
    s = settings()
    async with conn() as c:
        rows = await c.fetch(
            """
            SELECT id, type, key, value, active, confidence, source_turn_id, session_id,
                   updated_at
            FROM memories
            WHERE user_id = $1
              AND active = TRUE
              AND (
                  lower(key) = ANY($2::text[])
                  OR lower(key) LIKE 'pet:%'
                  OR lower(key) LIKE 'family:%'
                  OR lower(key) LIKE 'allergy:%'
              )
            ORDER BY updated_at DESC
            """,
            user_id,
            [k.lower() for k in s.high_priority_keys],
        )
    return [
        RetrievalHit(
            kind="memory",
            id=str(r["id"]),
            score=1.0,
            text=f"{r['key']}: {r['value']}",
            metadata={"priority": True},
            type=r["type"],
            key=r["key"],
            value=r["value"],
            active=r["active"],
            confidence=float(r["confidence"]),
            source_turn_id=str(r["source_turn_id"]) if r["source_turn_id"] else None,
            session_id=r["session_id"],
        )
        for r in rows
    ]
