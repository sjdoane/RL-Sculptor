"""The startup prewarm must not take accelerator memory from an idle backend.

`sentence_transformers` is a stub, so no weights are loaded.
"""

from __future__ import annotations

import sys
import threading
import types

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def prewarm(tmp_projects_root, monkeypatch):
    """Start the app with the prewarm on; returns (client, loads, attempted)."""
    import sculptor.kg.query as qmod

    loads: list = []
    attempted = threading.Event()

    def start(error: Exception | None = None) -> TestClient:
        class SentenceTransformer:
            def __init__(self, name, device=None, local_files_only=False):
                loads.append(device)
                attempted.set()
                if error is not None:
                    raise error

        module = types.ModuleType("sentence_transformers")
        module.SentenceTransformer = SentenceTransformer
        monkeypatch.setitem(sys.modules, "sentence_transformers", module)

        from backend.config import Settings
        from backend.main import create_app

        return TestClient(create_app(settings=Settings()))

    monkeypatch.setattr(qmod, "_EMBEDDER_CACHE", {})
    monkeypatch.setenv("SCULPTOR_HF_NO_NETWORK", "1")
    monkeypatch.delenv("SCULPTOR_EMBED_DEVICE", raising=False)
    monkeypatch.delenv("RS_SKIP_EMBEDDER_PREWARM")
    return start, loads, attempted


def test_prewarm_loads_the_model_on_the_cpu(prewarm):
    start, loads, attempted = prewarm
    with start():
        assert attempted.wait(10)
    assert loads == ["cpu"]


def test_prewarm_respects_an_explicit_device(prewarm, monkeypatch):
    start, loads, attempted = prewarm
    monkeypatch.setenv("SCULPTOR_EMBED_DEVICE", "cuda:1")
    with start():
        assert attempted.wait(10)
    assert loads == ["cuda:1"]


def test_backend_starts_when_the_model_files_are_missing(prewarm):
    start, loads, attempted = prewarm
    with start(OSError("model files not found")) as client:
        assert attempted.wait(10)
        assert client.get("/health").status_code == 200
    assert loads == ["cpu"]
