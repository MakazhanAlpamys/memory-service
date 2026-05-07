"""Database init, schema, and pool management.

We use Postgres + pgvector. Schema is created idempotently on startup.
Vectors are stored as pgvector ``vector(N)``; text retrieval uses ``tsvector``
with a generated column and a GIN index. Memories carry their own embedding so
retrieval can fan out to either turns or memories with one SQL.
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import asyncpg

from .config import settings

log = logging.getLogger(__name__)


_pool: asyncpg.Pool | None = None


async def _setup_connection(conn: asyncpg.Connection) -> None:
    """Register codecs so asyncpg returns Python objects (not raw text)."""
    await conn.set_type_codec(
        "jsonb", encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
    )
    await conn.set_type_codec(
        "json", encoder=json.dumps, decoder=json.loads, schema="pg_catalog"
    )


async def init_pool() -> asyncpg.Pool:
    global _pool
    if _pool is not None:
        return _pool
    s = settings()
    _pool = await asyncpg.create_pool(
        s.database_url,
        min_size=1,
        max_size=10,
        command_timeout=30,
        init=_setup_connection,
    )
    async with _pool.acquire() as conn:
        await _init_schema(conn, s.embedding_dim)
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def get_pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("DB pool not initialised. Call init_pool() first.")
    return _pool


@asynccontextmanager
async def conn() -> AsyncIterator[asyncpg.Connection]:
    pool = get_pool()
    async with pool.acquire() as c:
        yield c


SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    user_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_activity TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS sessions_user_idx ON sessions(user_id);

CREATE TABLE IF NOT EXISTS turns (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id TEXT NOT NULL,
    user_id TEXT,
    messages JSONB NOT NULL,
    text_content TEXT NOT NULL,
    text_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text_content)) STORED,
    embedding vector({DIM}),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    timestamp TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS turns_user_idx ON turns(user_id);
CREATE INDEX IF NOT EXISTS turns_session_idx ON turns(session_id);
CREATE INDEX IF NOT EXISTS turns_tsv_idx ON turns USING gin(text_tsv);
CREATE INDEX IF NOT EXISTS turns_emb_idx ON turns USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS memories (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL,
    session_id TEXT,
    source_turn_id UUID,
    type TEXT NOT NULL,
    key TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT 'user',
    value TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.8,
    embedding vector({DIM}),
    text_content TEXT NOT NULL,
    text_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text_content)) STORED,
    supersedes UUID,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS memories_user_idx ON memories(user_id);
CREATE INDEX IF NOT EXISTS memories_user_active_idx ON memories(user_id, active);
CREATE INDEX IF NOT EXISTS memories_user_key_idx ON memories(user_id, lower(key));
CREATE INDEX IF NOT EXISTS memories_session_idx ON memories(session_id);
CREATE INDEX IF NOT EXISTS memories_tsv_idx ON memories USING gin(text_tsv);
CREATE INDEX IF NOT EXISTS memories_emb_idx ON memories USING hnsw (embedding vector_cosine_ops);
"""


async def _init_schema(c: asyncpg.Connection, dim: int) -> None:
    await c.execute(SCHEMA_SQL.replace("{DIM}", str(dim)))


# ---------------------------------------------------------------------------
# Helpers — JSON / vector adapters.
# ---------------------------------------------------------------------------


def to_pgvector(vec: list[float] | None) -> str | None:
    if vec is None:
        return None
    # asyncpg can encode pgvector as text "[..]"
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def from_pgvector(s: str | None) -> list[float] | None:
    if s is None:
        return None
    # asyncpg returns pgvector as a string "[...]" by default.
    s = s.strip()
    if not s:
        return None
    if s.startswith("["):
        s = s[1:-1]
    return [float(x) for x in s.split(",") if x]


