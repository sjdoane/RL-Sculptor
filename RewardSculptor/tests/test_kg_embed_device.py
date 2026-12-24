"""Which device the knowledge-graph embedding model uses, and for how long.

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

ACCELERATOR = "fakegpu"
BULK = qmod._BULK_MIN_TEXTS


class FakeLibrary:
    """Stands in for sentence_transformers; `log` holds what happened."""

    def __init__(self, default_device: str):
        self.default_device = default_device
        self.models: list = []
        self.log: list[tuple] = []
        self.on_encode = lambda model, texts: None
        self.on_load = lambda device, local_only: None

    def on_device(self, device: str) -> list:
        return [m for m in self.models if m.device == device]


@pytest.fixture
def lib(monkeypatch):
    import torch

    fake = FakeLibrary(default_device=ACCELERATOR)

    class SentenceTransformer:
        def __init__(self, name, device=None, local_files_only=False):
            # The real library falls back to its default accelerator.
            self.device = device or fake.default_device
            fake.log.append(("load", self.device))
            fake.on_load(self.device, local_files_only)
            fake.models.append(self)

        def encode(self, texts, normalize_embeddings=False):
            assert normalize_embeddings
            single = isinstance(texts, str)
            batch = [texts] if single else list(texts)
            fake.log.append(("encode", self.device, len(batch)))
            fake.on_encode(self, batch)
            vecs = np.array([[1.0, len(t)] for t in batch], dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs[0] if single else vecs

        def to(self, device):
            fake.log.append(("move", self.device, device))
            self.device = device
            return self

    module = types.ModuleType("sentence_transformers")
    module.SentenceTransformer = SentenceTransformer
    util = types.ModuleType("sentence_transformers.util")
    util.get_device_name = lambda: fake.default_device
    module.util = util
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setitem(sys.modules, "sentence_transformers.util", util)
    monkeypatch.setattr(
        torch, ACCELERATOR,
        types.SimpleNamespace(
            empty_cache=lambda: fake.log.append(("empty_cache",))),
        raising=False)
    monkeypatch.setattr(qmod, "_EMBEDDER_CACHE", {})
    monkeypatch.delenv("SCULPTOR_EMBED_DEVICE", raising=False)
    monkeypatch.delenv("SCULPTOR_HF_NO_NETWORK", raising=False)
    return fake


@pytest.fixture
def kg(tmp_path: Path):
    with SculptorKG(tmp_path / "kg.db") as store:
        yield store


def _add_techniques(store: SculptorKG, n: int) -> None:
    for i in range(n):
        name = f"technique {i}"
        store.add_node(Technique(
            id=make_technique_id(name), name=name, description="d" * (i % 40)))


def _vectors(store: SculptorKG) -> dict[str, np.ndarray]:
    return {
        n.id: store.get_embedding(n.id, qmod.EMBEDDING_MODEL)
        for n in store.find_nodes(kind="Technique")}


def test_resident_model_and_small_batches_stay_on_the_cpu(lib, kg):
    _add_techniques(kg, BULK - 1)

    assert qmod.query_semantic("walk", store=kg)

    assert {e[1] for e in lib.log} == {"cpu"}
    assert len(lib.models) == 1


def test_bulk_batch_borrows_the_accelerator_and_gives_it_back(lib, kg):
    _add_techniques(kg, BULK)

    assert qmod.query_semantic("walk", store=kg)

    assert ("encode", ACCELERATOR, BULK) in lib.log
    assert lib.on_device(ACCELERATOR) == []
    released = lib.log.index(("move", ACCELERATOR, "meta"))
    assert lib.log[released + 1] == ("empty_cache",)
    # The query itself, and every later one, uses the resident CPU model.
    assert lib.log[-1] == ("encode", "cpu", 1)
    before = len(lib.models)
    qmod.query_semantic("run", store=kg)
    assert len(lib.models) == before


def test_bulk_batch_without_an_accelerator_uses_the_one_cpu_model(lib, kg):
    lib.default_device = "cpu"
    _add_techniques(kg, BULK)

    assert qmod.query_semantic("walk", store=kg)

    assert [e for e in lib.log if e[0] == "load"] == [("load", "cpu")]
    assert ("encode", "cpu", BULK) in lib.log


@pytest.mark.parametrize("device", ["cpu", ACCELERATOR, "otherdevice:1"])
def test_explicit_device_wins_for_queries_and_bulk(lib, kg, monkeypatch, device):
    monkeypatch.setenv("SCULPTOR_EMBED_DEVICE", device)
    _add_techniques(kg, BULK)

    assert qmod.query_semantic("walk", store=kg)

    assert lib.log == [
        ("load", device), ("encode", device, BULK), ("encode", device, 1)]


@pytest.mark.parametrize("stage", ["load", "encode"])
def test_failing_accelerator_falls_back_to_the_cpu(lib, kg, caplog, stage):
    def fail(*args):
        device = args[0] if stage == "load" else args[0].device
        if device == ACCELERATOR:
            raise RuntimeError("out of memory")

    setattr(lib, f"on_{stage}", fail)
    _add_techniques(kg, BULK)

    assert qmod.query_semantic("walk", store=kg)

    assert ("encode", "cpu", BULK) in lib.log
    assert ("empty_cache",) in lib.log
    assert lib.on_device(ACCELERATOR) == []
    assert "out of memory" in caplog.text
    assert all(v is not None for v in _vectors(kg).values())


def test_query_is_answered_while_a_bulk_job_runs(lib, kg):
    entered, finish = threading.Event(), threading.Event()

    def block_bulk(model, texts):
        if model.device == ACCELERATOR:
            entered.set()
            assert finish.wait(10)

    lib.on_encode = block_bulk
    texts = [f"text {i}" for i in range(BULK)]
    bulk: list = []
    job = threading.Thread(target=lambda: bulk.append(qmod._embed_texts(texts)))
    job.start()
    try:
        assert entered.wait(10)
        answer: list = []
        query = threading.Thread(
            target=lambda: answer.append(qmod._embed_text("walk")))
        query.start()
        query.join(5)
        assert answer, "query waited for the bulk job"
        assert not bulk
    finally:
        finish.set()
        job.join(10)
    assert bulk[0].shape == (BULK, 2)


def test_missing_model_files_raise_offline_and_can_be_retried(
    lib, kg, monkeypatch,
):
    """Offline first start: one clear error, nothing half-loaded is cached,
    and the accelerator is never tried. Later the files are there."""
    monkeypatch.setenv("SCULPTOR_HF_NO_NETWORK", "1")

    def no_files(device, local_only):
        raise OSError("model files not found")

    lib.on_load = no_files
    _add_techniques(kg, BULK)
    with pytest.raises(OSError, match="not found"):
        qmod.query_semantic("walk", store=kg)
    assert lib.log == [("load", "cpu")]
    assert qmod._EMBEDDER_CACHE == {}

    lib.on_load = lambda device, local_only: None
    assert qmod.query_semantic("walk", store=kg)


def test_online_download_also_loads_on_the_cpu(lib):
    def only_online(device, local_only):
        if local_only:
            raise OSError("not in the local cache")

    lib.on_load = only_online
    assert qmod._get_embedder().device == "cpu"
    assert lib.log == [("load", "cpu"), ("load", "cpu")]
