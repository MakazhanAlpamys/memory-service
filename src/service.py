"""High-level service operations.

Glue between the routes and the storage / extraction / retrieval modules.
Kept thin and async-friendly so tests can call it without spinning HTTP.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from .extract import extract, turn_to_text
from .llm import embed_many, embed_one
from .schemas import (
    Citation,
    ExtractedMemory,
    MemoryOut,
    MemoriesOut,
    RecallOut,
    SearchHit,
    SearchOut,
    TurnIn,
)
from .store import (
    deactivate_memory,
    delete_session,
    delete_user,
    fetch_active_memories_by_keys,
    insert_memory,
    insert_turn,
    list_user_memories,
    upsert_session,
    upsert_user,
)
from .supersession import is_superseding, keep_history_active
from .retrieve import hybrid_search
from .recall import assemble

log = logging.getLogger(__name__)


async def ingest_turn(turn: TurnIn) -> str:
    ts = turn.timestamp or datetime.now(timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)

    text = turn_to_text(turn.messages)

    # Embed the raw turn for vector retrieval.
    turn_vec = await embed_one(text) if text else None

    await upsert_user(turn.user_id)
    await upsert_session(turn.session_id, turn.user_id)

    turn_id = await insert_turn(
        session_id=turn.session_id,
        user_id=turn.user_id,
        messages=turn.messages,
        text_content=text,
        embedding=turn_vec,
        metadata=turn.metadata or {},
        timestamp=ts,
    )

    if not turn.user_id:
        # No user → no extracted memories to attach.
        return turn_id

    extracted = await extract(turn.messages)
    if extracted:
        await _persist_memories(
            user_id=turn.user_id,
            session_id=turn.session_id,
            turn_id=turn_id,
            extracted=extracted,
        )

    return turn_id


async def _persist_memories(
    *,
    user_id: str,
    session_id: str,
    turn_id: str,
    extracted: list[ExtractedMemory],
) -> None:
    if not extracted:
        return

    # Embed memory bodies in one batch.
    bodies = [f"{m.key}: {m.value}" for m in extracted]
    embeddings = await embed_many(bodies)

    # Pull priors that share any key with the new batch — one query.
    keys = list({m.key for m in extracted})
    priors = await fetch_active_memories_by_keys(user_id, keys)

    # Index priors by lowercased key for cheap lookup.
    priors_by_key: dict[str, list[Any]] = {}
    for p in priors:
        priors_by_key.setdefault(p["key"].lower(), []).append(p)

    for mem, vec in zip(extracted, embeddings):
        prior_for_key = priors_by_key.get(mem.key.lower(), [])
        prior_keys_present = [p["key"].lower() for p in prior_for_key]
        supersedes_id: str | None = None

        if prior_for_key and is_superseding(mem, prior_keys_present):
            # Pick the most recent active prior to chain with.
            most_recent = max(prior_for_key, key=lambda p: p["updated_at"])
            supersedes_id = str(most_recent["id"])
            if not keep_history_active(mem):
                # Deactivate ALL active priors for that key/subject — there
                # should usually be only one, but be defensive.
                for p in prior_for_key:
                    if p["subject"] == mem.subject:
                        await deactivate_memory(str(p["id"]))

        await insert_memory(
            user_id=user_id,
            session_id=session_id,
            source_turn_id=turn_id,
            extracted=mem,
            embedding=vec,
            supersedes=supersedes_id,
            active=True,
        )


# ---------------------------------------------------------------------------
# /recall
# ---------------------------------------------------------------------------


async def recall(
    *, query: str, user_id: str | None, session_id: str, max_tokens: int
) -> RecallOut:
    context, citations = await assemble(
        query=query,
        user_id=user_id,
        session_id=session_id,
        max_tokens=max_tokens,
    )
    return RecallOut(context=context, citations=citations)


# ---------------------------------------------------------------------------
# /search
# ---------------------------------------------------------------------------


async def search(
    *, query: str, user_id: str | None, session_id: str | None, limit: int
) -> SearchOut:
    hits = await hybrid_search(
        query=query,
        user_id=user_id,
        session_id=session_id,
        top_k=max(1, min(limit, 50)),
        only_active=True,
    )
    out: list[SearchHit] = []
    for h in hits:
        out.append(
            SearchHit(
                content=h.text,
                score=float(h.score),
                session_id=h.session_id,
                timestamp=h.timestamp or datetime.now(timezone.utc),
                metadata={"kind": h.kind, "type": h.type, "key": h.key, "active": h.active},
            )
        )
    return SearchOut(results=out)


# ---------------------------------------------------------------------------
# /users/{user_id}/memories
# ---------------------------------------------------------------------------


async def list_memories(user_id: str) -> MemoriesOut:
    rows = await list_user_memories(user_id)
    out: list[MemoryOut] = []
    for r in rows:
        out.append(
            MemoryOut(
                id=str(r["id"]),
                type=r["type"],
                key=r["key"],
                value=r["value"],
                confidence=float(r["confidence"]),
                source_session=r["session_id"],
                source_turn=str(r["source_turn_id"]) if r["source_turn_id"] else None,
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                supersedes=str(r["supersedes"]) if r["supersedes"] else None,
                active=r["active"],
            )
        )
    return MemoriesOut(memories=out)


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------


async def drop_session(session_id: str) -> None:
    await delete_session(session_id)


async def drop_user(user_id: str) -> None:
    await delete_user(user_id)
