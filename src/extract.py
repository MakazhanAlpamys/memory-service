"""Extraction pipeline.

Turn a conversation turn into a list of typed ``ExtractedMemory`` records.

The LLM path (``llm_extract``) is preferred when an API key is configured.
A rule-based fallback (``rule_extract``) ships so the service still produces
reasonable structured memories without an LLM.

Extraction is deliberately user-centric: we extract memories about the user
(by default ``subject="user"``) but the LLM is allowed to attach a different
subject (e.g. ``"user.dog"``, ``"user.partner.Alice"``) when something is
clearly about a related entity. ``key`` is a canonical topic so supersession
can be done with a simple equality check.
"""
from __future__ import annotations

import logging
import re
from typing import Iterable

from .config import has_llm
from .llm import chat_json
from .schemas import ExtractedMemory, MessageIn

log = logging.getLogger(__name__)


# Canonical keys we encourage the LLM to use. The LLM is free to pick others
# (e.g. "favorite_color"), but these are the most common buckets.
CANONICAL_KEYS = [
    "name",
    "location",
    "employment",
    "occupation",
    "education",
    "family",
    "pet",
    "allergy",
    "diet",
    "health",
    "language",
    "communication_style",
    "preference",
    "opinion",
    "goal",
    "project",
    "skill",
    "hobby",
    "event",
    "anniversary",
    "tool_pref",
]


SYSTEM_PROMPT = """You are a memory extractor for an AI assistant.

Read the conversation turn below and extract durable, *user-centric* knowledge
that an assistant should remember across future conversations. Be conservative:
extract only things that are stable enough to be useful later.

Output STRICT JSON conforming to this schema:

{
  "memories": [
    {
      "type":   "fact" | "preference" | "opinion" | "event",
      "key":    "<canonical short key, snake_case>",
      "value":  "<one-sentence factual statement, third-person>",
      "subject": "user" | "user.<sub-entity>",
      "confidence": 0.0-1.0,
      "supersedes_previous": true | false,
      "correction_of": "<short snippet of what is being corrected, or null>",
      "rationale": "<short reason, optional>"
    }
  ]
}

Guidance:
- Use the canonical keys when applicable: """ + ", ".join(CANONICAL_KEYS) + """.
- The `key` MUST be ONE of the canonical keys with NO suffix — e.g.
  `"employment"`, NOT `"employment:joined_notion"`. Put the specifics
  (company name, role, dates) in `value`, not the key.
- The ONLY exceptions where a colon-suffix is allowed:
    pet:<name>           e.g. "pet:biscuit"
    family:<relation>    e.g. "family:partner", "family:son:alex"
    allergy:<allergen>   e.g. "allergy:shellfish"
- For pets, kids, partners, also set `subject` to "user.dog", "user.partner",
  etc. so cross-entity facts are still distinguishable.
- For corrections ("actually I meant X", "no, it's Y"), set `correction_of`
  and `supersedes_previous=true`.
- For job changes / location changes / opinion shifts, set
  `supersedes_previous=true` so the system can mark the old record stale,
  and re-emit the topic with key=`"employment"`/`"location"`/etc. — DO NOT
  invent a new key.
- Capture *implicit* facts: "walking Biscuit this morning" → pet named Biscuit.
- Skip ephemeral chit-chat ("hi", "thanks").
- If no memorable content, return `{"memories": []}`.
- Never invent details. Never extract things the user didn't say or imply.
- type semantics:
    fact       — verifiable durable property of the user/world
    preference — what the user likes/dislikes/uses-by-choice
    opinion    — subjective stance ("X is better than Y")
    event      — a discrete time-bound happening ("moved to Berlin last month",
                 "is interviewing at FAANG")
"""


def turn_to_text(messages: Iterable[MessageIn]) -> str:
    parts: list[str] = []
    for m in messages:
        prefix = m.role.upper()
        if m.role == "tool" and m.name:
            prefix = f"TOOL[{m.name}]"
        parts.append(f"{prefix}: {m.content or ''}")
    return "\n".join(parts).strip()


async def extract(messages: list[MessageIn]) -> list[ExtractedMemory]:
    text = turn_to_text(messages)
    if not text:
        return []
    if has_llm():
        out = await llm_extract(text)
        if out is not None:
            return out
    return rule_extract(messages, text)


# ---------------------------------------------------------------------------
# LLM path
# ---------------------------------------------------------------------------


async def llm_extract(text: str) -> list[ExtractedMemory] | None:
    payload = await chat_json(SYSTEM_PROMPT, f"CONVERSATION TURN:\n{text}\n\nReturn JSON.")
    if payload is None:
        return None
    raw_memories = payload.get("memories") or []
    out: list[ExtractedMemory] = []
    for raw in raw_memories:
        try:
            mem = ExtractedMemory.model_validate(raw)
        except Exception:
            continue
        mem.key = canon_key(mem.key)
        if not mem.value.strip():
            continue
        out.append(mem)
    return out


# Canonical prefixes that should ALWAYS collapse to the bare key — the LLM
# sometimes returns "employment:joined_notion" or "location:moved_to_berlin"
# but for supersession to work we want a single key per topic. The value
# field carries the specifics.
_COLLAPSING_PREFIXES = {
    "employment",
    "occupation",
    "location",
    "name",
    "diet",
    "education",
    "communication_style",
    "language",
    "health",
    "tool_pref",
    "job",
    "career",
    "city",
}

# These prefixes legitimately encode an entity in the suffix and must NOT be
# collapsed (otherwise multiple pets / family members / allergens overwrite
# each other).
_ENTITY_PREFIXES = {"pet", "family", "allergy", "preference", "opinion", "skill",
                    "hobby", "project", "goal", "event"}


def canon_key(k: str) -> str:
    k = (k or "").strip().lower()
    k = re.sub(r"[^a-z0-9:_\-]+", "_", k)
    k = re.sub(r"_+", "_", k).strip("_")
    if not k:
        return "misc"
    # If the prefix is a "collapsing" canonical topic, drop everything after `:`.
    if ":" in k:
        head = k.split(":", 1)[0]
        if head in _COLLAPSING_PREFIXES:
            return head
    return k


# ---------------------------------------------------------------------------
# Rule-based fallback
# ---------------------------------------------------------------------------


# Regex extractors. These cover the canonical eval triggers:
#   identity (name), location, employment, pet, allergy, diet, family,
#   preferences, opinions, corrections.

_ADV = r"(?:just |recently |finally |currently |now |also )?"
_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    ("fact",      "name",       re.compile(r"\b(?:my name is|i'?m|i am|call me)\s+([A-Z][\w'-]+(?:\s+[A-Z][\w'-]+)?)", re.IGNORECASE)),
    ("fact",      "location",   re.compile(r"\b(?:i live in|i'?m (?:living|based) in|i moved to|i " + _ADV + r"moved to)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,2})", re.IGNORECASE)),
    ("event",     "location",   re.compile(r"\b(?:moved\s+(?:from\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,2})\s+)?to\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,2}))", re.IGNORECASE)),
    ("fact",      "employment", re.compile(r"\bi " + _ADV + r"(?:work at|joined|started at|started|am at|am working at)\s+([A-Z][\w&'-]*(?:\s+[A-Z][\w&'-]*){0,2})(?:\s+as\s+(?:an?\s+|the\s+)?([\w/ -]+?))?(?:\.|,|$|\s+last\s)", re.IGNORECASE)),
    ("fact",      "occupation", re.compile(r"\bi(?:'?m| am)\s+(?:an?|the)\s+(engineer|developer|pm|product manager|designer|data scientist|researcher|founder|manager|teacher|student|doctor|lawyer|chef|translator)\b", re.IGNORECASE)),
    ("fact",      "pet",        re.compile(r"\b(?:my|our)\s+(dog|cat|bird|rabbit|hamster|fish|parrot|turtle|beagle|basset hound|poodle|labrador)\s+(?:named\s+)?([A-Z][\w'-]+)", re.IGNORECASE)),
    ("fact",      "pet",        re.compile(r"\bi have a (dog|cat|bird|rabbit|hamster|beagle|basset hound|poodle|labrador) (?:named|called) ([A-Z][\w'-]+)", re.IGNORECASE)),
    ("fact",      "allergy",    re.compile(r"\b(?:allergic to|allergy to|i'?m allergic to)\s+([\w, ]+?)(?:\.|,|$)", re.IGNORECASE)),
    ("fact",      "diet",       re.compile(r"\bi(?:'?m| am)\s+(vegetarian|vegan|pescatarian|gluten[- ]free|kosher|halal)", re.IGNORECASE)),
    ("fact",      "family",     re.compile(r"\bmy (wife|husband|partner|girlfriend|boyfriend|son|daughter|kid|child|mother|father|mom|dad|sister|brother)(?:'s name)?\s+(?:is\s+)?([A-Z][\w'-]+)?", re.IGNORECASE)),
    ("preference", "preference", re.compile(r"\bi (?:prefer|love|like|enjoy|hate|don'?t like|dislike)\s+([\w\- ]{2,40}?)(?:\.|,|$)", re.IGNORECASE)),
    ("opinion",    "opinion",    re.compile(r"\b(?:i think|imo|in my opinion|i believe)\s+([^.,]{4,80}?)(?:\.|,|$)", re.IGNORECASE)),
]

_CORRECTION_RE = re.compile(r"\b(?:actually|sorry|correction|i meant|not\s+\w+\s*[—-]\s*)", re.IGNORECASE)


def rule_extract(messages: list[MessageIn], text: str) -> list[ExtractedMemory]:
    """Best-effort regex-only fallback extractor.

    Far less accurate than the LLM path; the goal is to keep the contract
    working and pass the basic smoke tests when no API key is provided.
    """
    out: list[ExtractedMemory] = []
    user_text = " ".join(m.content for m in messages if m.role == "user")
    if not user_text:
        user_text = text
    is_correction = bool(_CORRECTION_RE.search(user_text))
    for mtype, mkey, pattern in _RULES:
        for match in pattern.finditer(user_text):
            value = _join_groups(match)
            if not value:
                continue
            key = mkey
            # For pet rules, compose key with pet name.
            if mkey == "pet" and len(match.groups()) >= 2 and match.group(2):
                key = f"pet:{match.group(2).lower()}"
                value = f"has a {match.group(1).lower()} named {match.group(2)}"
            if mkey == "family" and match.group(2):
                key = f"family:{match.group(1).lower()}:{match.group(2).lower()}"
                value = f"{match.group(1).lower()} is named {match.group(2)}"
            if mkey == "location" and mtype == "event":
                # "moved from X to Y" — set Y as current location
                groups = [g for g in match.groups() if g]
                if groups:
                    value = f"moved to {_trim_lowercase_tail(groups[-1])}"
            if mkey == "employment":
                company = match.group(1)
                role = match.group(2) if match.lastindex and match.lastindex >= 2 else None
                company = _trim_lowercase_tail(company.strip()) if company else ""
                if role:
                    value = f"works at {company} as {role.strip()}"
                else:
                    value = f"works at {company}"
            if mkey == "location" and mtype == "fact":
                value = _trim_lowercase_tail(match.group(1))
            out.append(
                ExtractedMemory(
                    type=mtype,  # type: ignore[arg-type]
                    key=canon_key(key),
                    value=_normalise_value(value),
                    subject="user",
                    confidence=0.6,
                    supersedes_previous=is_correction or mkey in {"location", "employment"},
                    correction_of=None,
                    rationale="rule_based",
                )
            )
    # Deduplicate identical (type,key,value).
    seen: set[tuple[str, str, str]] = set()
    deduped: list[ExtractedMemory] = []
    for m in out:
        sig = (m.type, m.key, m.value.lower())
        if sig in seen:
            continue
        seen.add(sig)
        deduped.append(m)
    return deduped


def _join_groups(m: re.Match[str]) -> str:
    groups = [g for g in m.groups() if g]
    return " ".join(groups).strip(" .,")


def _normalise_value(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" .,;:!?")
    return s


def _trim_lowercase_tail(s: str) -> str:
    """Drop tokens after the first non-capitalized word.

    ``re.IGNORECASE`` makes ``[A-Z]`` match lowercase too, so a regex like
    ``([A-Z][\\w]*(?:\\s+[A-Z][\\w]*)*)`` greedily eats lowercase tail tokens.
    Post-trim by keeping the leading capitalised run.
    """
    if not s:
        return s
    parts = s.split()
    out: list[str] = []
    for p in parts:
        if p and p[0:1].isupper():
            out.append(p)
        else:
            break
    return " ".join(out) if out else s
