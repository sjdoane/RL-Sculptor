"""Saves that wait for a project's write lock must not stop the server."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

MJCF = b"<mujoco><worldbody><geom size='1'/></worldbody></mujoco>"
SEEDS = {"seeds": [{"arxiv_id": "2010.04159"}], "auto_extract": False}


@pytest.fixture
def ingest_gate(monkeypatch: pytest.MonkeyPatch):
    """Seed jobs keep running until the gate opens; nothing is fetched."""
    from sculptor.kg import ingest

    gate = threading.Event()
    monkeypatch.setattr(ingest, "ingest_from_seeds",
                        lambda *a, **k: gate.wait(20) and {})
    yield gate
    gate.set()


def _project_and_waiters(client: TestClient, monkeypatch):
    r = client.post("/projects", json={"name": "Lock", "adapter": "gym_sb3"})
    assert r.status_code == 201, r.text
    slug = r.json()["slug"]
    store = client.app.state.project_store
    acquire, waiters = store.acquire_lock, threading.Semaphore(0)

    def _acquire(*args, **kwargs):
        waiters.release()
        return acquire(*args, **kwargs)

    monkeypatch.setattr(store, "acquire_lock", _acquire)
    return slug, acquire, waiters


@pytest.mark.parametrize("path, request_kwargs, expected", [
    ("worlds/author/apply", {"json": {"session_id": "0" * 16, "answers": []}}, 404),
    ("worlds/variations", {"json": {"edits": [{
        "variation_id": "x", "distribution": {"kind": "constant", "value": 1}}]}}, 422),
    ("robot/urdf", {"files": {"model_file": ("m.xml", MJCF)}}, 201),
    ("kg/seeds", {"json": SEEDS}, 202),
])
def test_waiting_save_leaves_the_server_running(
        client: TestClient, monkeypatch, ingest_gate, path, request_kwargs, expected):
    slug, acquire, waiters = _project_and_waiters(client, monkeypatch)
    with ThreadPoolExecutor(1) as pool:
        with acquire(slug):
            save = pool.submit(
                client.post, f"/projects/{slug}/{path}", **request_kwargs)
            assert waiters.acquire(timeout=20)
            # Answered while the save still waits. A frozen server answers
            # only after the save has given up with 409 "project busy".
            assert client.get("/projects").status_code == 200
            assert not save.done()
        assert save.result().status_code == expected, save.result().text
    acquire(slug, timeout=0).release()  # the save let go of the lock


def test_two_seed_requests_at_once_start_one_job(
        client: TestClient, monkeypatch, ingest_gate):
    slug, acquire, waiters = _project_and_waiters(client, monkeypatch)
    with ThreadPoolExecutor(2) as pool:
        with acquire(slug):
            adds = [pool.submit(client.post, f"/projects/{slug}/kg/seeds", json=SEEDS)
                    for _ in range(2)]
            assert waiters.acquire(timeout=20) and waiters.acquire(timeout=20)
        replies = sorted((a.result() for a in adds), key=lambda r: r.status_code)
    assert [r.status_code for r in replies] == [202, 409]
    assert replies[1].json()["type"] == "/problems/job-busy"
    assert len(client.app.state.job_manager.list(project_slug=slug)) == 1
