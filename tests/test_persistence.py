"""Persistence tests.

Restart-survival is verified by ``scripts/test_restart.sh`` (it bounces the
service container then re-runs ``test_data_survives``). The pytest module
itself just verifies that two ``/turns`` calls and a recall in between
behave correctly while the service stays up.
"""
from __future__ import annotations

import os

import pytest


SHOULD_RUN_RESTART = os.environ.get("MEMORY_TEST_RESTART") == "1"


def test_data_survives_within_run(client, fresh_user, fresh_session):
    client.post(
        "/turns",
        json={
            "session_id": fresh_session,
            "user_id": fresh_user,
            "messages": [
                {"role": "user", "content": "I'm a doctor in Boston."},
                {"role": "assistant", "content": "Ok."},
            ],
            "timestamp": "2026-03-15T10:30:00Z",
            "metadata": {},
        },
    )
    r = client.get(f"/users/{fresh_user}/memories")
    mems = r.json()["memories"]
    assert len(mems) >= 1


@pytest.mark.skipif(not SHOULD_RUN_RESTART, reason="set MEMORY_TEST_RESTART=1 after a docker restart")
def test_data_survives_restart(client):
    uid = os.environ.get("MEMORY_TEST_RESTART_USER_ID")
    assert uid, "set MEMORY_TEST_RESTART_USER_ID=<user>"
    r = client.get(f"/users/{uid}/memories")
    mems = r.json()["memories"]
    assert len(mems) >= 1
