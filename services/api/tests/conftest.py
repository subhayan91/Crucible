import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="openlab-test-")
os.environ.update({
    "OPENLAB_DATABASE_URL": f"sqlite:///{_tmp}/test.db",
    "OPENLAB_DATA_DIR": f"{_tmp}/data",
    "OPENLAB_RUN_WORKER": "false",
    "OPENLAB_RUNNER_MODE": "mock",
    "OPENLAB_MOCK_STEP_DELAY": "0",
    "OPENLAB_ADMIN_EMAILS": "root@example.com",
})

import itertools  # noqa: E402
import time  # noqa: E402

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from openlab_api import worker  # noqa: E402
from openlab_api.main import app  # noqa: E402

_n = itertools.count()


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def user(client):
    """A fresh registered user with auth headers (own org => own isolation)."""
    email = f"u{next(_n)}@example.com"
    r = client.post("/api/v1/auth/register", json={"email": email, "password": "password123", "name": "Test"})
    assert r.status_code == 201, r.text
    return {"email": email, "headers": {"Authorization": f"Bearer {r.json()['token']}"}, "org": r.json()["user"]["orgs"][0]["id"]}


def wait_until(predicate, timeout=30):
    """Drive the worker by hand (deterministic) until predicate() is true."""
    end = time.time() + timeout
    while time.time() < end:
        worker.tick()
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("timed out waiting for worker")
