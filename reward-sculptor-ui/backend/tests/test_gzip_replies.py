"""Big text replies are gzipped; every other reply keeps its exact bytes."""
from __future__ import annotations

import asyncio
import gzip
import threading
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.testclient import TestClient

from backend import gzip_replies

PAGE = b"<html>" + b"<p>node</p>" * 20_000
SCENE = {"mesh": [i / 7 for i in range(20_000)]}


def _app(page: Path) -> FastAPI:
    app = FastAPI()
    app.add_middleware(gzip_replies.GzipBigReplies)

    @app.get("/projects/{slug}/kg/graph.html")
    def graph(slug: str):
        return FileResponse(page, media_type="text/html")

    @app.get("/projects/{slug}/worlds/scene")
    async def scene(slug: str):
        return SCENE

    @app.get("/projects/{slug}/kg/papers")
    async def papers(slug: str):
        return []

    @app.get("/projects/{slug}/kg/techniques")
    async def techniques(slug: str):
        return JSONResponse({"detail": "x" * 50_000}, status_code=500)

    @app.get("/projects/{slug}/reports/{name}")
    def report(slug: str, name: str):
        return FileResponse(page, media_type="text/html", filename=name)

    return app


@pytest.fixture
def page(tmp_path: Path) -> Path:
    path = tmp_path / "kg.html"
    path.write_bytes(PAGE)
    return path


@pytest.fixture
def client(page: Path):
    with TestClient(_app(page)) as c:
        yield c


def _raw(
    client: TestClient, path: str, **headers: str,
) -> tuple[httpx.Response, bytes]:
    """The reply and its bytes as they crossed the wire."""
    with client.stream("GET", path, headers=headers) as r:
        return r, b"".join(r.iter_raw())


def test_the_real_app_gzips_the_graph_and_the_lists(
    tmp_projects_root: Path, monkeypatch: pytest.MonkeyPatch,
):
    from backend.config import Settings
    from backend.main import create_app

    monkeypatch.setattr(gzip_replies, "_MIN_BYTES", 1)
    with TestClient(create_app(settings=Settings())) as client:
        slug = client.post("/projects", json={
            "name": "Zip", "iteration_budget": 5, "behavior_goal": "hop",
        }).json()["slug"]
        for name in ("graph.html", "techniques", "papers"):
            path = f"/projects/{slug}/kg/{name}"
            plain, body = _raw(client, path, **{"accept-encoding": "identity"})
            zipped, wire = _raw(client, path, **{"accept-encoding": "gzip"})
            assert plain.status_code == 200, body
            assert "content-encoding" not in plain.headers
            assert zipped.headers["content-encoding"] == "gzip"
            assert gzip.decompress(wire) == body


@pytest.mark.parametrize("path", [
    "/projects/p/kg/graph.html", "/projects/p/worlds/scene"])
def test_same_body_and_correct_headers(client: TestClient, path: str):
    plain, body = _raw(client, path, **{"accept-encoding": "br"})
    zipped, wire = _raw(client, path, **{"accept-encoding": "gzip, br"})

    assert "content-encoding" not in plain.headers
    assert int(plain.headers["content-length"]) == len(body)
    assert gzip.decompress(wire) == body
    assert int(zipped.headers["content-length"]) == len(wire) < len(body) / 2
    for reply in (plain, zipped):
        assert reply.headers["vary"] == "Accept-Encoding"
    assert zipped.headers["content-type"] == plain.headers["content-type"]
    # The file's validator and byte ranges do not apply to the gzip bytes.
    assert "etag" not in zipped.headers
    assert "accept-ranges" not in zipped.headers


def test_what_must_not_be_gzipped(client: TestClient):
    accept = {"accept-encoding": "gzip"}
    small, body = _raw(client, "/projects/p/kg/papers", **accept)
    assert body == b"[]" and "content-encoding" not in small.headers

    error, _ = _raw(client, "/projects/p/kg/techniques", **accept)
    assert error.status_code == 500 and "content-encoding" not in error.headers

    part, body = _raw(client, "/projects/p/kg/graph.html",
                      range="bytes=6-16", **accept)
    assert part.status_code == 206 and body == b"<p>node</p>"
    assert "content-encoding" not in part.headers

    # A download outside the list keeps every byte and header.
    report, body = _raw(client, "/projects/p/reports/r.html", **accept)
    assert body == PAGE and int(report.headers["content-length"]) == len(PAGE)
    assert "content-encoding" not in report.headers
    assert "vary" not in report.headers and "etag" in report.headers


def test_a_body_cut_short_is_not_passed_off_as_complete():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-length", str(len(PAGE)).encode())]})
        await send({"type": "http.response.body", "body": PAGE[:50_000],
                    "more_body": True})
        await send({"type": "http.response.body", "body": b""})

    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    asyncio.run(gzip_replies.GzipBigReplies(app)({
        "type": "http", "method": "GET", "query_string": b"",
        "path": "/projects/p/kg/graph.html",
        "headers": [(b"accept-encoding", b"gzip")],
    }, receive, send))
    assert dict(sent[0]["headers"])[b"content-length"] == str(len(PAGE)).encode()
    assert sent[1]["body"] == PAGE[:50_000]


def test_compressing_runs_off_the_event_loop_and_once_per_body(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
):
    threads = []
    real = gzip.compress

    def compress(*args, **kwargs):
        threads.append(threading.current_thread())
        return real(*args, **kwargs)

    monkeypatch.setattr(gzip_replies.gzip, "compress", compress)
    gzip_replies._gzip.cache_clear()
    loops = []

    @client.app.get("/loop")
    async def loop():
        loops.append(threading.current_thread())

    client.get("/loop")
    for _ in range(3):
        client.get("/projects/p/worlds/scene")
    assert len(threads) == 1
    assert threads[0] is not loops[0]
