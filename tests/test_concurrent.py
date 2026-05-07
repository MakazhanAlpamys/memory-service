"""Multiple sessions / users must not bleed."""
from __future__ import annotations

import uuid


def test_two_users_dont_bleed(client):
    u_a = f"u-{uuid.uuid4().hex[:8]}"
    u_b = f"u-{uuid.uuid4().hex[:8]}"
    s_a = f"s-{uuid.uuid4().hex[:8]}"
    s_b = f"s-{uuid.uuid4().hex[:8]}"

    try:
        client.post(
            "/turns",
            json={
                "session_id": s_a,
                "user_id": u_a,
                "messages": [
                    {"role": "user", "content": "I live in Paris and work as a chef."},
                    {"role": "assistant", "content": "Nice."},
                ],
                "timestamp": "2026-03-15T10:30:00Z",
                "metadata": {},
            },
        )
        client.post(
            "/turns",
            json={
                "session_id": s_b,
                "user_id": u_b,
                "messages": [
                    {"role": "user", "content": "I live in Tokyo and work as a translator."},
                    {"role": "assistant", "content": "Cool."},
                ],
                "timestamp": "2026-03-15T10:30:00Z",
                "metadata": {},
            },
        )

        r = client.post(
            "/recall",
            json={
                "query": "Where does this user live?",
                "session_id": "ignore",
                "user_id": u_a,
                "max_tokens": 256,
            },
        )
        ctx_a = r.json()["context"]
        assert ("Paris" in ctx_a) and ("Tokyo" not in ctx_a)

        r = client.post(
            "/recall",
            json={
                "query": "Where does this user live?",
                "session_id": "ignore",
                "user_id": u_b,
                "max_tokens": 256,
            },
        )
        ctx_b = r.json()["context"]
        assert ("Tokyo" in ctx_b) and ("Paris" not in ctx_b)
    finally:
        client.delete(f"/users/{u_a}")
        client.delete(f"/users/{u_b}")


def test_two_sessions_same_user_share(client):
    """For the *same* user, memories should be visible across sessions."""
    uid = f"u-{uuid.uuid4().hex[:8]}"
    s1 = f"s-{uuid.uuid4().hex[:8]}"
    s2 = f"s-{uuid.uuid4().hex[:8]}"
    try:
        client.post(
            "/turns",
            json={
                "session_id": s1,
                "user_id": uid,
                "messages": [
                    {"role": "user", "content": "I'm allergic to shellfish."},
                    {"role": "assistant", "content": "Noted."},
                ],
                "timestamp": "2026-03-15T10:30:00Z",
                "metadata": {},
            },
        )
        r = client.post(
            "/recall",
            json={
                "query": "any food allergies?",
                "session_id": s2,
                "user_id": uid,
                "max_tokens": 256,
            },
        )
        assert "shellfish" in r.json()["context"].lower()
    finally:
        client.delete(f"/users/{uid}")
