"""FastAPI app — wires routes, lifecycle, and auth."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from .config import settings
from .db import close_pool, init_pool
from .llm import aclose_http
from .schemas import (
    MemoriesOut,
    RecallIn,
    RecallOut,
    SearchIn,
    SearchOut,
    TurnIn,
    TurnOut,
)
from .service import (
    drop_session,
    drop_user,
    ingest_turn,
    list_memories,
    recall,
    search,
)

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("memory service starting")
    await init_pool()
    log.info("DB pool initialised")
    try:
        yield
    finally:
        log.info("memory service shutting down")
        await close_pool()
        await aclose_http()


app = FastAPI(title="memory-service", version="1.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Auth — optional bearer token check.
# ---------------------------------------------------------------------------


def _check_auth(request: Request) -> None:
    s = settings()
    if not s.memory_auth_token:
        return
    if request.url.path == "/health":
        return
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        raise HTTPException(401, "missing bearer token")
    token = header.split(" ", 1)[1].strip()
    if token != s.memory_auth_token:
        raise HTTPException(401, "invalid token")


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    try:
        _check_auth(request)
    except HTTPException as e:
        return JSONResponse({"error": e.detail}, status_code=e.status_code)
    return await call_next(request)


# ---------------------------------------------------------------------------
# Global error handlers — keep the service alive for any malformed input.
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def _unhandled(_: Request, exc: Exception):
    log.exception("unhandled error: %s", exc)
    return JSONResponse({"error": "internal error", "detail": str(exc)[:500]}, status_code=500)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/turns", response_model=TurnOut, status_code=201)
async def post_turns(turn: TurnIn) -> TurnOut:
    turn_id = await ingest_turn(turn)
    return TurnOut(id=turn_id)


@app.post("/recall", response_model=RecallOut)
async def post_recall(req: RecallIn) -> RecallOut:
    return await recall(
        query=req.query,
        user_id=req.user_id,
        session_id=req.session_id,
        max_tokens=max(1, int(req.max_tokens)),
    )


@app.post("/search", response_model=SearchOut)
async def post_search(req: SearchIn) -> SearchOut:
    return await search(
        query=req.query,
        user_id=req.user_id,
        session_id=req.session_id,
        limit=max(1, int(req.limit or 10)),
    )


@app.get("/users/{user_id}/memories", response_model=MemoriesOut)
async def get_user_memories(user_id: str) -> MemoriesOut:
    return await list_memories(user_id)


@app.delete("/sessions/{session_id}", status_code=204)
async def delete_session_endpoint(session_id: str) -> Response:
    await drop_session(session_id)
    return Response(status_code=204)


@app.delete("/users/{user_id}", status_code=204)
async def delete_user_endpoint(user_id: str) -> Response:
    await drop_user(user_id)
    return Response(status_code=204)
