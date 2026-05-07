"""Service must not crash on bad input — 4xx, never 5xx."""
from __future__ import annotations


def test_bad_json(client):
    r = client.post("/turns", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code in (400, 422)


def test_missing_required_fields(client):
    r = client.post("/turns", json={"session_id": "x"})  # no messages
    assert r.status_code in (400, 422)


def test_unicode_payload(client, fresh_user, fresh_session):
    r = client.post(
        "/turns",
        json={
            "session_id": fresh_session,
            "user_id": fresh_user,
            "messages": [
                {"role": "user", "content": "Привет, я Маша. 我来自上海. 🐶"},
                {"role": "assistant", "content": "👋"},
            ],
            "timestamp": "2026-03-15T10:30:00Z",
            "metadata": {"emoji": "🚀"},
        },
    )
    assert r.status_code == 201


def test_oversized_recall_query_doesnt_crash(client, fresh_user):
    big = "a" * 50000
    r = client.post(
        "/recall",
        json={
            "query": big,
            "session_id": "x",
            "user_id": fresh_user,
            "max_tokens": 256,
        },
    )
    assert r.status_code == 200


def test_recall_negative_budget(client, fresh_user):
    r = client.post(
        "/recall",
        json={
            "query": "anything",
            "session_id": "x",
            "user_id": fresh_user,
            "max_tokens": -10,
        },
    )
    assert r.status_code == 200
    assert r.json()["context"] == ""


def test_recall_no_user_id_no_crash(client):
    r = client.post(
        "/recall",
        json={
            "query": "anything",
            "session_id": "anon-session",
            "user_id": None,
            "max_tokens": 256,
        },
    )
    assert r.status_code == 200


def test_search_no_filters(client):
    r = client.post("/search", json={"query": "hi", "limit": 3})
    assert r.status_code == 200
    assert "results" in r.json()


def test_unknown_user_memories_ok(client):
    r = client.get("/users/never-existed/memories")
    assert r.status_code == 200
    assert r.json() == {"memories": []}


def test_delete_unknown_session_ok(client):
    r = client.delete("/sessions/never-existed")
    assert r.status_code == 204
