"""Recall-quality test driven by the bundled fixture.

Ingests ``fixtures/conversations.json`` for a single fresh user, then runs the
probe queries against ``/recall`` and reports how many ``expected_any`` strings
appeared in the returned context. Also verifies the negative probes (queries
about topics never discussed) do *not* drag in unrelated memories.

This is the loop you use to iterate on extraction or retrieval changes; bump
the threshold up in CHANGELOG entries as you improve it.
"""
from __future__ import annotations

import json
import pathlib
import uuid

import pytest


FIX_PATH = pathlib.Path(__file__).parent.parent / "fixtures" / "conversations.json"
RECALL_THRESHOLD = 0.7  # ≥70% of probes must hit


def _ingest_fixture(client, user_id: str) -> None:
    data = json.loads(FIX_PATH.read_text(encoding="utf-8"))
    for sess in data["sessions"]:
        for turn in sess["turns"]:
            client.post(
                "/turns",
                json={
                    "session_id": sess["session_id"],
                    "user_id": user_id,
                    "messages": turn,
                    "timestamp": sess["timestamp"],
                    "metadata": {"fixture": True},
                },
            )


def test_recall_quality_fixture(client):
    uid = f"u-{uuid.uuid4().hex[:8]}"
    try:
        _ingest_fixture(client, uid)

        data = json.loads(FIX_PATH.read_text(encoding="utf-8"))
        probes = data["probes"]

        hits = 0
        misses: list[tuple[str, list[str]]] = []
        for probe in probes:
            r = client.post(
                "/recall",
                json={
                    "query": probe["query"],
                    "session_id": "probe-session",
                    "user_id": uid,
                    "max_tokens": 768,
                },
            )
            ctx = r.json()["context"].lower()

            ok = True
            if probe["expected_any"]:
                if not any(want.lower() in ctx for want in probe["expected_any"]):
                    ok = False
            for forbid in probe.get("expected_not", []):
                if forbid.lower() in ctx:
                    ok = False
            if ok:
                hits += 1
            else:
                misses.append((probe["query"], probe["expected_any"]))

        rate = hits / len(probes)
        print(f"\nrecall fixture pass-rate: {hits}/{len(probes)} = {rate:.0%}")
        for q, want in misses:
            print(f"  miss: {q}  (wanted any of {want})")

        assert rate >= RECALL_THRESHOLD, f"recall rate {rate:.0%} below threshold"
    finally:
        client.delete(f"/users/{uid}")


def test_noise_resistance_returns_empty(client):
    """Off-topic queries must not leak priority facts into context."""
    uid = f"u-{uuid.uuid4().hex[:8]}"
    try:
        client.post(
            "/turns",
            json={
                "session_id": "ns-1",
                "user_id": uid,
                "messages": [
                    {"role": "user", "content": "I work at Stripe and have a beagle named Biscuit. I live in Brooklyn and I'm vegetarian."},
                    {"role": "assistant", "content": "Got it."},
                ],
                "timestamp": "2026-03-15T10:30:00Z",
                "metadata": {},
            },
        )
        # Genuinely off-topic — gate should fire.
        for query in [
            "What's the weather in Tokyo right now?",
            "Who won the 2018 World Cup?",
            "Recipe for sourdough bread.",
        ]:
            r = client.post(
                "/recall",
                json={
                    "query": query,
                    "session_id": "probe",
                    "user_id": uid,
                    "max_tokens": 512,
                },
            )
            j = r.json()
            assert j["context"] == "", f"leaked context for off-topic '{query}': {j['context'][:200]}"
            assert j["citations"] == []

        # On-topic still works.
        r = client.post(
            "/recall",
            json={
                "query": "Where does the user live?",
                "session_id": "probe",
                "user_id": uid,
                "max_tokens": 512,
            },
        )
        assert "Brooklyn" in r.json()["context"]
    finally:
        client.delete(f"/users/{uid}")


def test_supersession_chain_visible_in_memories(client):
    """User says 'Stripe' then 'Notion'; /users endpoint shows the chain."""
    uid = f"u-{uuid.uuid4().hex[:8]}"
    try:
        client.post(
            "/turns",
            json={
                "session_id": "ss-1",
                "user_id": uid,
                "messages": [
                    {"role": "user", "content": "I work at Stripe as an engineer."},
                    {"role": "assistant", "content": "Cool."},
                ],
                "timestamp": "2026-01-01T00:00:00Z",
                "metadata": {},
            },
        )
        client.post(
            "/turns",
            json={
                "session_id": "ss-2",
                "user_id": uid,
                "messages": [
                    {"role": "user", "content": "I just joined Notion last week, no longer at Stripe."},
                    {"role": "assistant", "content": "Congrats."},
                ],
                "timestamp": "2026-04-01T00:00:00Z",
                "metadata": {},
            },
        )

        # /recall should surface Notion (current), not Stripe.
        r = client.post(
            "/recall",
            json={
                "query": "Where does this user work?",
                "session_id": "ss-3",
                "user_id": uid,
                "max_tokens": 384,
            },
        )
        ctx = r.json()["context"]
        assert "Notion" in ctx

        # /users/{user_id}/memories must preserve history (active=False entries).
        r = client.get(f"/users/{uid}/memories")
        mems = r.json()["memories"]
        actives = [m for m in mems if m["active"]]
        inactives = [m for m in mems if not m["active"]]
        # At least one supersession or one inactive entry.
        has_chain = any(m["supersedes"] for m in actives) or len(inactives) >= 1
        assert has_chain, f"expected supersession/history; got {mems}"
    finally:
        client.delete(f"/users/{uid}")
