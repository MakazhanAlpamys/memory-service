"""Context assembly for ``POST /recall``.

The output is a single string that gets injected into the agent's prompt.
We assemble it in three layers, each with its own slice of the
``max_tokens`` budget:

    Layer 1 — Stable user facts (always-on, ~30% of budget)
        Active high-priority canonical memories (name, location, employment,
        family, pets, allergies, diet). These are what the agent needs almost
        every turn regardless of the current question.

    Layer 2 — Query-relevant memories (~50% of budget)
        Top results from the hybrid retrieval (vector + BM25 + RRF) plus the
        multi-hop entity expansion. Sorted by RRF score.

    Layer 3 — Recent session context (~20% of budget)
        Recent turns from the same session, in chronological order. Useful
        for follow-ups that reference *this* session's prior turns.

Layers spill into one another: if Layer 1 is empty (cold session), its
budget is donated to Layer 2 and so on. This way a tight budget never
crowds out *all* relevant content.

Citations link only to ``turn_id``s as the eval expects — memory citations
re-export their ``source_turn_id`` so the eval can trace back.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Iterable

from .db import conn
from .retrieve import (
    RetrievalHit,
    bm25_count,
    expand_via_entities,
    fetch_priority_memories,
    hybrid_search,
)
from .schemas import Citation
from .tokens import count_tokens

log = logging.getLogger(__name__)


HEADER_FACTS = "## Known facts about this user"
HEADER_RELEVANT = "## Relevant from prior conversations"
HEADER_RECENT = "## Recent context (this session)"


def _format_priority(hit: RetrievalHit) -> str:
    val = hit.value or hit.text
    val = val.strip().rstrip(".")
    note = ""
    if not hit.active:
        note = " (historical)"
    return f"- {val}{note}"


def _format_relevant(hit: RetrievalHit) -> str:
    if hit.kind == "memory":
        val = (hit.value or hit.text).strip().rstrip(".")
        return f"- {val}"
    # Turn snippet
    when = hit.timestamp
    date = when.strftime("%Y-%m-%d") if isinstance(when, datetime) else "earlier"
    snippet = _shrink_turn(hit.text, max_chars=240)
    return f"- [{date}] {snippet}"


def _shrink_turn(text: str, max_chars: int) -> str:
    text = " ".join((text or "").split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _dedup_by_id(hits: Iterable[RetrievalHit]) -> list[RetrievalHit]:
    seen: set[tuple[str, str]] = set()
    out: list[RetrievalHit] = []
    for h in hits:
        key = (h.kind, h.id)
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
    return out


async def _recent_session_turns(session_id: str, limit: int = 6) -> list[RetrievalHit]:
    if not session_id:
        return []
    async with conn() as c:
        rows = await c.fetch(
            """
            SELECT id, session_id, text_content, timestamp, metadata
            FROM turns
            WHERE session_id = $1
            ORDER BY timestamp DESC
            LIMIT $2
            """,
            session_id,
            limit,
        )
    return [
        RetrievalHit(
            kind="turn",
            id=str(r["id"]),
            score=0.0,
            text=r["text_content"],
            metadata=dict(r["metadata"] or {}),
            session_id=r["session_id"],
            timestamp=r["timestamp"],
            source_turn_id=str(r["id"]),
        )
        for r in rows
    ][::-1]  # chronological


def _filter_by_query_topic(query: str, hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """Cheap noise filter: if the query has no informative tokens, return all.

    Otherwise drop hits whose text shares no meaningful tokens AND whose RRF
    score is below the median. Keeps strong vector-only matches.
    """
    qtoks = {t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query)}
    if not qtoks:
        return hits
    if not hits:
        return hits
    scores = sorted([h.score for h in hits])
    median = scores[len(scores) // 2]
    out: list[RetrievalHit] = []
    for h in hits:
        toks = {t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", h.text)}
        if qtoks & toks:
            out.append(h)
        elif h.score >= median:
            out.append(h)
    return out


_USER_REFERENCE_RE = re.compile(
    r"\b(?:i|me|my|mine|myself|the user|this user|user'?s|their|them|theirs|"
    r"they|the person|i'?m|i am)\b",
    re.IGNORECASE,
)


def _query_is_user_referential(query: str) -> bool:
    """Heuristic — does the query plausibly ask about the user/their state?"""
    if not query or len(query.strip()) < 2:
        return False
    return bool(_USER_REFERENCE_RE.search(query))


_OVERLAP_STOPWORDS = frozenset({
    "the", "and", "but", "this", "that", "those", "these", "what", "where",
    "when", "why", "how", "who", "whom", "which", "right", "now", "today",
    "tomorrow", "yesterday", "currently", "actually", "really", "very",
    "just", "still", "also", "into", "for", "with", "from", "about",
    "user", "users", "person", "people",  # generic refs are not a meaningful match
})


def _query_overlaps_priority(query: str, priority: list[RetrievalHit]) -> bool:
    """Does the query share a *meaningful* 3+ char token with any priority memory?

    Stopwords are filtered out because everyone's profile contains generic
    English ("the user prefers..."), so an off-topic query like "what's the
    weather in Tokyo right now" would falsely match on "the" or "user".
    """
    qtoks = {
        t.lower()
        for t in re.findall(r"[A-Za-z0-9]{3,}", query)
        if t.lower() not in _OVERLAP_STOPWORDS
    }
    if not qtoks:
        return False
    for h in priority:
        ptoks = {
            t.lower()
            for t in re.findall(r"[A-Za-z0-9]{3,}", h.text)
            if t.lower() not in _OVERLAP_STOPWORDS
        }
        if qtoks & ptoks:
            return True
    return False


async def assemble(
    *,
    query: str,
    user_id: str | None,
    session_id: str,
    max_tokens: int,
) -> tuple[str, list[Citation]]:
    """Build context + citations under ``max_tokens``."""
    if max_tokens <= 0:
        return "", []

    # --- Retrieval phase --------------------------------------------------
    relevant = await hybrid_search(
        query=query,
        user_id=user_id,
        session_id=session_id,
        top_k=12,
        only_active=True,
    )
    multi_hop = await expand_via_entities(
        user_id=user_id, hits=relevant[:5], top_k=6
    )
    priority = await fetch_priority_memories(user_id)
    recent = await _recent_session_turns(session_id, limit=6)

    relevant = _dedup_by_id(relevant + multi_hop)
    relevant = _filter_by_query_topic(query, relevant)

    # Don't double-list a memory in both priority and relevant.
    priority_ids = {(h.kind, h.id) for h in priority}
    relevant = [h for h in relevant if (h.kind, h.id) not in priority_ids]

    # --- Noise-resistance gate -------------------------------------------
    # If BM25 (with stemming) returned *zero* hits across both memories and
    # turns AND the query doesn't reference the user ("I/me/the user/...")
    # AND it shares no token with any priority memory, the query is
    # off-topic. Returning priority facts here would leak unrelated user data
    # into the agent's prompt. The spec calls this out under "Noise
    # resistance": "Service should return empty context, not hallucinated
    # memories."
    #
    # We use BM25 as the on-topic signal because its stemmed token matching
    # handles morphology ("allergies" → matches "allergy") that a raw
    # token-overlap check would miss.
    bm_hits = await bm25_count(query=query, user_id=user_id, session_id=session_id)
    if bm_hits == 0:
        is_user_ref = _query_is_user_referential(query)
        has_overlap = _query_overlaps_priority(query, priority)
        if not is_user_ref and not has_overlap:
            return "", []

    # --- Budget allocation -----------------------------------------------
    b_priority = max(64, int(max_tokens * 0.30))
    b_relevant = max(96, int(max_tokens * 0.50))
    b_recent = max(48, max_tokens - b_priority - b_relevant)

    # --- Layer 1: stable facts -------------------------------------------
    facts_block, used_p = _pack_block(
        HEADER_FACTS,
        [_format_priority(h) for h in _stable_dedupe(priority)],
        b_priority,
    )
    leftover = b_priority - used_p

    # --- Layer 2: relevant memories/turns --------------------------------
    relevant_lines = [_format_relevant(h) for h in relevant]
    relevant_block, used_r = _pack_block(
        HEADER_RELEVANT, relevant_lines, b_relevant + leftover
    )
    leftover = (b_relevant + leftover) - used_r

    # --- Layer 3: recent session ----------------------------------------
    recent_lines = [_format_relevant(h) for h in recent]
    recent_block, _ = _pack_block(
        HEADER_RECENT, recent_lines, b_recent + leftover
    )

    parts = [b for b in (facts_block, relevant_block, recent_block) if b]
    context = "\n\n".join(parts).strip()

    # --- Citations -------------------------------------------------------
    citations: list[Citation] = []
    seen: set[str] = set()
    for h in relevant + priority + recent:
        tid = h.source_turn_id
        if not tid or tid in seen:
            continue
        seen.add(tid)
        citations.append(
            Citation(turn_id=tid, score=float(h.score), snippet=_shrink_turn(h.text, 200))
        )
        if len(citations) >= 12:
            break

    return context, citations


def _stable_dedupe(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """Collapse multiple memories with the same canonical key — keep newest only.

    Necessary because a long-lived user may have many superseded entries; even
    among ``active=True`` rows we expect at most one per (key, subject).
    """
    seen: dict[tuple[str, str], RetrievalHit] = {}
    for h in hits:
        k = ((h.key or "").lower(), "user")
        if k not in seen:
            seen[k] = h
    return list(seen.values())


def _pack_block(header: str, lines: list[str], budget: int) -> tuple[str, int]:
    """Greedy pack — prepend the header, then add lines while we have budget."""
    if not lines:
        return "", 0
    header_cost = count_tokens(header) + 1
    if header_cost > budget:
        return "", 0
    out = [header]
    used = header_cost
    for line in lines:
        cost = count_tokens(line) + 1
        if used + cost > budget:
            continue
        out.append(line)
        used += cost
    if len(out) == 1:  # only header — drop it
        return "", 0
    return "\n".join(out), used
