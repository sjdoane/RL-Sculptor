"""Which device the knowledge-graph embedding model uses.

Offline: `sentence_transformers` is a stub that records every construction,
so no weights are loaded and no accelerator is needed.
"""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

import sculptor.kg.query as qmod
from sculptor.kg.schema import Technique, make_technique_id
from sculptor.kg.store import SculptorKG


class FakeLibrary:
    """Stands in for sentence_transformers; `log` holds what happened."""

    def __init__(self):
        self.log: list[tuple] = []
        self.on_load = lambda local_only: None


@pytest.fixture
def lib(monkeypatch):
    fake = FakeLibrary()

    class SentenceTransformer:
        def __init__(self, name, device=None, local_files_only=False):
            # Without a device the real library takes the accelerator.
            self.device = device or "accelerator"
            fake.log.append(("load", self.device))
            fake.on_load(local_files_only)

        def encode(self, texts, normalize_embeddings=False):
            assert normalize_embeddings
            single = isinstance(texts, str)
            batch = [texts] if single else list(texts)
            fake.log.append(("encode", self.device, len(batch)))
            vecs = np.array([[1.0, len(t)] for t in batch], dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs[0] if single else vecs

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = SentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(qmod, "_EMBEDDER_CACHE", {})
    monkeypatch.delenv("SCULPTOR_EMBED_DEVICE", raising=False)
    monkeypatch.delenv("SCULPTOR_HF_NO_NETWORK", raising=False)
    return fake


@pytest.fixture
def kg(tmp_path: Path):
    with SculptorKG(tmp_path / "kg.db") as store:
        for i in range(300):
            name = f"technique {i}"
            store.add_node(Technique(
                id=make_technique_id(name), name=name,
                description="d" * (i % 40)))
        yield store


def test_one_cpu_model_embeds_the_graph_and_the_query(lib, kg):
    assert qmod.query_semantic("walk", store=kg)

    assert lib.log == [
        ("load", "cpu"), ("encode", "cpu", 300), ("encode", "cpu", 1)]


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda:1"])
def test_explicit_device_wins(lib, kg, monkeypatch, device):
    monkeypatch.setenv("SCULPTOR_EMBED_DEVICE", device)

    assert qmod.query_semantic("walk", store=kg)

    assert {entry[1] for entry in lib.log} == {device}


def test_vectors_stored_from_another_device_are_kept(lib, kg, monkeypatch):
    """Upgrade: a graph embedded on the accelerator is not embedded again."""
    monkeypatch.setenv("SCULPTOR_EMBED_DEVICE", "mps")
    before = qmod.query_semantic("walk", store=kg)
    lib.log.clear()
    qmod._EMBEDDER_CACHE.clear()
    monkeypatch.delenv("SCULPTOR_EMBED_DEVICE")

    after = qmod.query_semantic("walk", store=kg)

    assert lib.log == [("load", "cpu"), ("encode", "cpu", 1)]
    assert after == before


def test_threads_asking_at_once_share_one_model(lib):
    loading, finish = threading.Event(), threading.Event()

    def slow_load(local_only):
        loading.set()
        assert finish.wait(10)

    lib.on_load = slow_load
    models: list = []
    threads = [
        threading.Thread(target=lambda: models.append(qmod._get_embedder()))
        for _ in range(4)]
    for t in threads:
        t.start()
    assert loading.wait(10)
    finish.set()
    for t in threads:
        t.join(10)

    assert lib.log == [("load", "cpu")]
    assert len(models) == 4 and len(set(map(id, models))) == 1


def test_missing_model_files_raise_offline_and_can_be_retried(
    lib, kg, monkeypatch,
):
    """Offline first start: one clear error, nothing half-loaded is cached.
    Later the files are there."""
    monkeypatch.setenv("SCULPTOR_HF_NO_NETWORK", "1")

    def no_files(local_only):
        raise OSError("model files not found")

    lib.on_load = no_files
    with pytest.raises(OSError, match="not found"):
        qmod.query_semantic("walk", store=kg)
    assert lib.log == [("load", "cpu")]

    lib.on_load = lambda local_only: None
    assert qmod.query_semantic("walk", store=kg)


def test_online_download_also_loads_on_the_cpu(lib):
    def only_online(local_only):
        if local_only:
            raise OSError("not in the local cache")

    lib.on_load = only_online
    assert qmod._get_embedder().device == "cpu"
    assert lib.log == [("load", "cpu"), ("load", "cpu")]
