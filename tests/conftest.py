"""Test config — points pytest at a running memory service.

Most tests need a live service at ``$MEMORY_BASE_URL`` (default
``http://localhost:8080``). Pure unit tests skip that requirement by simply
not requesting the ``client`` fixture.
"""
from __future__ import annotations

import os
import time
import uuid

import httpx
import pytest


BASE_URL = os.environ.get("MEMORY_BASE_URL", "http://localhost:8080")


def _wait_ready(timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{BASE_URL}/health", timeout=2.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


_service_state: dict[str, bool] = {}


def _service_ready() -> bool:
    if "ready" not in _service_state:
        _service_state["ready"] = _wait_ready(timeout=30.0)
    return _service_state["ready"]


@pytest.fixture()
def client() -> httpx.Client:
    if not _service_ready():
        pytest.skip(f"memory service not reachable at {BASE_URL}")
    with httpx.Client(base_url=BASE_URL, timeout=httpx.Timeout(120.0, connect=5.0)) as c:
        yield c


@pytest.fixture()
def fresh_user(client: httpx.Client) -> str:
    uid = f"u-{uuid.uuid4().hex[:10]}"
    yield uid
    client.delete(f"/users/{uid}")


@pytest.fixture()
def fresh_session(client: httpx.Client) -> str:
    sid = f"s-{uuid.uuid4().hex[:10]}"
    yield sid
    client.delete(f"/sessions/{sid}")
