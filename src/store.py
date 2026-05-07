"""Storage operations on top of the ``db`` pool.

Single place where we touch SQL. Keeping this isolated makes the retrieval and
supersession logic easier to test against a stub if needed.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import asyncpg

from .db import conn, to_pgvector
from .schemas import ExtractedMemory, MessageIn

log = logging.getLogger(__name__)


async def upsert_user(user_id: str | None) -> None:
    if not user_id:
        return
    async with conn() as c:
        await c.execute(
            "INSERT INTO users(user_id) VALUES($1) ON CONFLICT DO NOTHING",
            user_id,
        )


async def upsert_session(session_id: str, user_id: str | None) -> None:
    async with conn() as c:
        await c.execute(
            """
            INSERT INTO sessions(session_id, user_id) VALUES($1, $2)
            ON CONFLICT (session_id) DO UPDATE
                SET last_activity = now(),
                    user_id = COALESCE(sessions.user_id, EXCLUDED.user_id)
            """,
            session_id,
            user_id,
        )


async def insert_turn(
    *,
    session_id: str,
    user_id: str | None,
    messages: list[MessageIn],
    text_content: str,
    embedding: list[float] | None,
    metadata: dict[str, Any],
    timestamp: datetime,
) -> str:
    async with conn() as c:
        row = await c.fetchrow(
            """
            INSERT INTO turns(session_id, user_id, messages, text_content, embedding, metadata, timestamp)
            VALUES($1, $2, $3::jsonb, $4, $5::vector, $6::jsonb, $7)
            RETURNING id
            """,
            session_id,
            user_id,
            [m.model_dump() for m in messages],
            text_content,
            to_pgvector(embedding),
            metadata or {},
            timestamp,
        )
        return str(row["id"])


async def fetch_active_memories_by_keys(
    user_id: str, keys: list[str]
) -> list[asyncpg.Record]:
    if not keys:
        return []
    async with conn() as c:
        rows = await c.fetch(
            """
            SELECT id, type, key, subject, value, confidence, source_turn_id,
                   session_id, supersedes, active, created_at, updated_at
            FROM memories
            WHERE user_id = $1 AND active = TRUE AND lower(key) = ANY($2::text[])
            """,
            user_id,
            [k.lower() for k in keys],
        )
        return list(rows)


async def insert_memory(
    *,
    user_id: str,
    session_id: str | None,
    source_turn_id: str | None,
    extracted: ExtractedMemory,
    embedding: list[float] | None,
    supersedes: str | None,
    active: bool = True,
) -> str:
    text_content = f"{extracted.key}: {extracted.value}"
    async with conn() as c:
        row = await c.fetchrow(
            """
            INSERT INTO memories(
                user_id, session_id, source_turn_id, type, key, subject, value,
                confidence, embedding, text_content, supersedes, active, metadata
            )
            VALUES($1, $2, $3::uuid, $4, $5, $6, $7, $8, $9::vector, $10, $11::uuid, $12, $13::jsonb)
            RETURNING id
            """,
            user_id,
            session_id,
            source_turn_id,
            extracted.type,
            extracted.key,
            extracted.subject,
            extracted.value,
            float(extracted.confidence),
            to_pgvector(embedding),
            text_content,
            supersedes,
            active,
            {"rationale": extracted.rationale} if extracted.rationale else {},
        )
        return str(row["id"])


async def deactivate_memory(memory_id: str) -> None:
    async with conn() as c:
        await c.execute(
            "UPDATE memories SET active = FALSE, updated_at = now() WHERE id = $1::uuid",
            memory_id,
        )


async def list_user_memories(user_id: str) -> list[asyncpg.Record]:
    async with conn() as c:
        rows = await c.fetch(
            """
            SELECT id, type, key, value, confidence, session_id, source_turn_id,
                   created_at, updated_at, supersedes, active
            FROM memories
            WHERE user_id = $1
            ORDER BY active DESC, updated_at DESC
            """,
            user_id,
        )
        return list(rows)


async def delete_session(session_id: str) -> None:
    async with conn() as c:
        async with c.transaction():
            await c.execute("DELETE FROM memories WHERE session_id = $1", session_id)
            await c.execute("DELETE FROM turns WHERE session_id = $1", session_id)
            await c.execute("DELETE FROM sessions WHERE session_id = $1", session_id)


async def delete_user(user_id: str) -> None:
    async with conn() as c:
        async with c.transaction():
            await c.execute("DELETE FROM memories WHERE user_id = $1", user_id)
            await c.execute("DELETE FROM turns WHERE user_id = $1", user_id)
            await c.execute("DELETE FROM sessions WHERE user_id = $1", user_id)
            await c.execute("DELETE FROM users WHERE user_id = $1", user_id)
