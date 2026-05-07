"""Contract roundtrip tests — endpoint shapes & status codes."""
from __future__ import annotations


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status")


def test_turn_then_recall_roundtrip(client, fresh_user, fresh_session):
    body = {
        "session_id": fresh_session,
        "user_id": fresh_user,
        "messages": [
            {"role": "user", "content": "I just moved to Berlin from NYC last month."},
            {"role": "assistant", "content": "Welcome to Berlin!"},
        ],
        "timestamp": "2026-03-15T10:30:00Z",
        "metadata": {},
    }
    r = client.post("/turns", json=body)
    assert r.status_code == 201
    turn_id = r.json()["id"]
    assert isinstance(turn_id, str) and turn_id

    # Different session for the same user — cross-session knowledge sharing.
    r = client.post(
        "/recall",
        json={
            "query": "Where does this user live?",
            "session_id": "any-other-session",
            "user_id": fresh_user,
            "max_tokens": 512,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert "context" in body and "citations" in body
    # Allow either cold-but-LLM-extracted or rule-extracted form to pass:
    # "Berlin" should appear somewhere in context.
    assert "Berlin" in body["context"] or any(
        "Berlin" in c.get("snippet", "") for c in body["citations"]
    )


def test_recall_cold_session_returns_empty_not_error(client, fresh_user):
    r = client.post(
        "/recall",
        json={
            "query": "tell me about anything",
            "session_id": "cold-session",
            "user_id": fresh_user,
            "max_tokens": 256,
        },
    )
    assert r.status_code == 200
    j = r.json()
    assert j["context"] == ""
    assert j["citations"] == []


def test_search_shape(client, fresh_user, fresh_session):
    client.post(
        "/turns",
        json={
            "session_id": fresh_session,
            "user_id": fresh_user,
            "messages": [
                {"role": "user", "content": "I love kayaking on weekends."},
                {"role": "assistant", "content": "Nice."},
            ],
            "timestamp": "2026-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    r = client.post(
        "/search",
        json={"query": "kayak", "user_id": fresh_user, "session_id": None, "limit": 5},
    )
    assert r.status_code == 200
    j = r.json()
    assert "results" in j
    assert isinstance(j["results"], list)
    if j["results"]:
        item = j["results"][0]
        for field in ("content", "score", "session_id", "timestamp", "metadata"):
            assert field in item


def test_memories_endpoint_shape(client, fresh_user, fresh_session):
    client.post(
        "/turns",
        json={
            "session_id": fresh_session,
            "user_id": fresh_user,
            "messages": [
                {"role": "user", "content": "I'm vegetarian and allergic to shellfish."},
                {"role": "assistant", "content": "Noted."},
            ],
            "timestamp": "2026-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    r = client.get(f"/users/{fresh_user}/memories")
    assert r.status_code == 200
    j = r.json()
    assert "memories" in j and isinstance(j["memories"], list)
    if j["memories"]:
        m = j["memories"][0]
        for f in (
            "id",
            "type",
            "key",
            "value",
            "confidence",
            "source_session",
            "source_turn",
            "created_at",
            "updated_at",
            "supersedes",
            "active",
        ):
            assert f in m


def test_delete_session_204(client, fresh_user, fresh_session):
    client.post(
        "/turns",
        json={
            "session_id": fresh_session,
            "user_id": fresh_user,
            "messages": [{"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Hi."}],
            "timestamp": "2026-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    r = client.delete(f"/sessions/{fresh_session}")
    assert r.status_code == 204


def test_delete_user_204(client, fresh_user):
    r = client.delete(f"/users/{fresh_user}")
    assert r.status_code == 204
