from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


MemoryType = Literal["fact", "preference", "opinion", "event"]


class MessageIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["user", "assistant", "tool", "system"]
    content: str = ""
    name: str | None = None


class TurnIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    session_id: str
    user_id: str | None = None
    messages: list[MessageIn]
    timestamp: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnOut(BaseModel):
    id: str


class RecallIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str
    session_id: str
    user_id: str | None = None
    max_tokens: int = 1024


class Citation(BaseModel):
    turn_id: str
    score: float
    snippet: str


class RecallOut(BaseModel):
    context: str
    citations: list[Citation]


class SearchIn(BaseModel):
    model_config = ConfigDict(extra="ignore")
    query: str
    session_id: str | None = None
    user_id: str | None = None
    limit: int = 10


class SearchHit(BaseModel):
    content: str
    score: float
    session_id: str | None
    timestamp: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchOut(BaseModel):
    results: list[SearchHit]


class MemoryOut(BaseModel):
    id: str
    type: MemoryType
    key: str
    value: str
    confidence: float
    source_session: str | None
    source_turn: str | None
    created_at: datetime
    updated_at: datetime
    supersedes: str | None
    active: bool


class MemoriesOut(BaseModel):
    memories: list[MemoryOut]


# Internal extraction schema — what the LLM returns.
class ExtractedMemory(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: MemoryType
    key: str
    value: str
    subject: str = "user"
    confidence: float = 0.8
    supersedes_previous: bool = False
    correction_of: str | None = None
    rationale: str | None = None


class ExtractionResult(BaseModel):
    memories: list[ExtractedMemory] = Field(default_factory=list)
