"""The reward detail view reuses a successful compute_reward probe.

These tests count probe subprocesses instead of timing them. The rules: same
bytes and same inputs run once; a failure, a changed file, a save, and a
reward that reads anything outside its own source always run again.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.models.reward import ComponentProbe
from backend.services import reward_store
from backend.tests.test_rewards import (
    _human_source,
    _make_project,
    _parent_hash,
    _tracking_clip,
)


@pytest.fixture(autouse=True)
def _empty_cache():
    reward_store._probe_cache.clear()
    yield
    assert reward_store._probe_inflight == {}
    reward_store._probe_cache.clear()


@pytest.fixture
def spawns(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """argv of every probe subprocess started by reward_store."""
    seen: list[list[str]] = []

    def run(argv, **kwargs):
        seen.append(argv)
        return subprocess.run(argv, check=False, **kwargs)

    monkeypatch.setattr(reward_store, "subprocess", SimpleNamespace(
        run=run, TimeoutExpired=subprocess.TimeoutExpired,
    ))
    return seen


def _reward(body: str, top: str = "") -> str:
    return (
        f"{top}\n"
        'REWARD_SPEC = {"version": "v0", "parent_hash": "", "author": "human",'
        ' "description": "", "hyperparameters": {}, "references": []}\n'
        "def compute_reward(state, action, next_state, info):\n"
        f"    {body}\n"
    )


def _write_v0(root: Path, source: str) -> Path:
    rewards = root / "rewards"
    rewards.mkdir(exist_ok=True)
    (rewards / "v0.py").write_text(source, encoding="utf-8")
    return rewards


def _probe(rewards: Path) -> ComponentProbe:
    detail = reward_store.load_detail(rewards, 0, [])
    assert detail is not None
    return detail.components_probe


# ── reuse ───────────────────────────────────────────────────────────
def test_repeated_views_run_one_probe(
    client: TestClient, tmp_projects_root: Path, spawns: list,
) -> None:
    slug = _make_project(client)
    first = client.get(f"/projects/{slug}/rewards/0")
    assert first.json()["components_probe"]["ok"] is True
    for _ in range(3):
        assert client.get(f"/projects/{slug}/rewards/0").content == first.content
    assert len(spawns) == 1


def test_schema_and_info_keys_are_part_of_the_key(
    tmp_path: Path, spawns: list, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A config change alters the dummy inputs without touching the source."""
    rewards = _write_v0(tmp_path, _reward(
        'return 1.0, {"n": state["qpos"].shape[1], "keys": len(info)}'))
    for schema, info, expected in [
        ({"qpos": (2,)}, ["a"], {"n": 2.0, "keys": 1.0}),
        ({"qpos": (3,)}, ["a"], {"n": 3.0, "keys": 1.0}),
        ({"qpos": (3,)}, ["a", "b"], {"n": 3.0, "keys": 2.0}),
    ]:
        monkeypatch.setattr(
            reward_store, "_resolve_probe_schema",
            lambda _dir, result=(schema, info): result,
        )
        assert _probe(rewards).components == expected
        assert _probe(rewards).components == expected
    assert len(spawns) == 3


def test_simultaneous_views_share_one_run_even_when_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewards = _write_v0(tmp_path, _reward("return 1.0, {}"))
    viewers = 6
    waiting = threading.Semaphore(0)
    runs: list[int] = []

    class CountedFuture(Future):
        def result(self, timeout=None):
            waiting.release()
            return super().result(timeout)

    def slow_probe(*_args, **_kwargs):
        runs.append(1)
        for _ in range(viewers - 1):  # hold until every other view waits
            assert waiting.acquire(timeout=30)
        if len(runs) == 1:
            return ComponentProbe(ok=False, error="subprocess timeout (15s)")
        if len(runs) == 2:
            raise OSError("cannot spawn")
        return ComponentProbe(ok=True, components={"a": 1.0}, total=1.0)

    monkeypatch.setattr(reward_store, "Future", CountedFuture)
    monkeypatch.setattr(reward_store, "probe_components", slow_probe)

    def view(_i):
        try:
            return _probe(rewards)
        except OSError as e:
            return str(e)

    with ThreadPoolExecutor(viewers) as pool:
        timeouts = list(pool.map(view, range(viewers)))
        assert [p.error for p in timeouts] == ["subprocess timeout (15s)"] * viewers
        assert list(pool.map(view, range(viewers))) == ["cannot spawn"] * viewers
        good = list(pool.map(view, range(viewers)))
    assert all(p.components == {"a": 1.0} for p in good)
    assert len(runs) == 3
    # Nobody shares a mutable object with the cache or with each other.
    good[0].components["a"] = 99.0
    assert good[1].components == {"a": 1.0}
    assert _probe(rewards).components == {"a": 1.0}
    assert len(runs) == 3


def test_cache_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs: list[bytes] = []

    def fake_probe(_path, _schema, _keys, *, source):
        runs.append(source)
        size = 5_000 if b"big" in source else 1
        return ComponentProbe(
            ok=True, components={f"c{i}": 0.0 for i in range(size)}, total=0.0)

    monkeypatch.setattr(reward_store, "probe_components", fake_probe)
    limit = reward_store._PROBE_CACHE_MAX_ENTRIES
    for i in range(limit + 40):
        _probe(_write_v0(tmp_path, _reward(f"return {i}.0, {{}}")))
    assert len(reward_store._probe_cache) == limit
    # The most recent version is still there, the oldest was dropped.
    _probe(_write_v0(tmp_path, _reward(f"return {limit + 39}.0, {{}}")))
    assert len(runs) == limit + 40
    _probe(_write_v0(tmp_path, _reward("return 0.0, {}")))
    assert len(runs) == limit + 41
    # One huge result is shown but not kept.
    big = _write_v0(tmp_path, _reward("return 0.0, {}  # big"))
    assert len(_probe(big).components) == len(_probe(big).components) == 5_000
    assert len(runs) == limit + 43


# ── never stale ─────────────────────────────────────────────────────
def test_file_edited_on_disk_is_probed_again(
    tmp_path: Path, spawns: list,
) -> None:
    """Same path, size and mtime, so only the content tells them apart."""
    rewards = _write_v0(tmp_path, _reward('return 1.0, {"a": 1.0}'))
    path = rewards / "v0.py"
    stamp = path.stat().st_mtime_ns
    assert _probe(rewards).total == 1.0
    path.write_text(_reward('return 2.0, {"a": 2.0}'), encoding="utf-8")
    os.utime(path, ns=(stamp, stamp))
    assert _probe(rewards).total == 2.0
    assert len(spawns) == 2


def test_shown_source_hash_and_probe_come_from_one_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The file is replaced after the view read it and before the probe."""
    old, new = _reward("return 1.0, {}"), _reward("return 2.0, {}")
    rewards = _write_v0(tmp_path, old)

    def replace_file(_dir):
        (rewards / "v0.py").write_text(new, encoding="utf-8")
        return None, None

    monkeypatch.setattr(reward_store, "_resolve_probe_schema", replace_file)
    detail = reward_store.load_detail(rewards, 0, [])
    assert (detail.source, detail.components_probe.total) == (old, 1.0)
    detail = reward_store.load_detail(rewards, 0, [])
    assert (detail.source, detail.components_probe.total) == (new, 2.0)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_shown_source_matches_read_text(tmp_path: Path, newline: str) -> None:
    rewards = _write_v0(tmp_path, "")
    path = rewards / "v0.py"
    path.write_bytes(
        _reward('return 1.0, {"höhe": 1.0}').replace("\n", newline).encode())
    detail = reward_store.load_detail(rewards, 0, [])
    assert detail.source == path.read_text(encoding="utf-8")
    assert detail.components_probe.components == {"höhe": 1.0}


def test_reward_that_reads_another_project_file_is_never_reused(
    tmp_path: Path, spawns: list,
) -> None:
    """A reward CAN load a sibling through `__file__`; its bytes then do not
    determine the result."""
    rewards = _write_v0(tmp_path, _reward(
        'return helper.K, {"k": helper.K}',
        top=(
            "import importlib.util, pathlib\n"
            "_s = importlib.util.spec_from_file_location(\n"
            "    'helper', pathlib.Path(__file__).with_name('helper.py'))\n"
            "helper = importlib.util.module_from_spec(_s)\n"
            "_s.loader.exec_module(helper)"
        ),
    ))
    (rewards / "helper.py").write_text("K = 1.0\n", encoding="utf-8")
    assert _probe(rewards).total == 1.0
    (rewards / "helper.py").write_text("K = 25.0\n", encoding="utf-8")
    assert _probe(rewards).total == 25.0
    assert len(spawns) == 2
    assert not reward_store._probe_cache


@pytest.mark.parametrize("top, body", [
    ("import os", "return 1.0, {}"),
    ("import time", "return time.time(), {}"),
    ("import random", "return random.random(), {}"),
    ("from pathlib import Path", "return 1.0, {}"),
    ("from . import v1", "return 1.0, {}"),
    ("from .numpy import x", "return 1.0, {}"),
    ("import backend.config", "return 1.0, {}"),
    ("import numpy as np", "return np.load('/data/targets.npy')[0], {}"),
    ("import numpy as np", "return np.random.rand(), {}"),
    ("import numpy.random as r", "return r.uniform(), {}"),
    ("from numpy import genfromtxt as g", "return g('/data/t.csv')[0], {}"),
    ("from torch import *", "return 1.0, {}"),
    ("import torch", "return torch.load('/data/t.pt'), {}"),
    ("import torch", "return torch.randn(1), {}"),
    ("", "return float(open('/data/k.txt').read()), {}"),
    ("", "return 1.0, {__file__: 1.0}"),
    ("", "return __import__('time').time(), {}"),
    ("", "return ("),
])
def test_sources_that_may_read_outside_themselves(top: str, body: str) -> None:
    assert not reward_store._is_self_contained(_reward(body, top).encode())


def test_rewards_the_app_writes_are_reusable() -> None:
    """Otherwise the cache would silently stop helping real projects."""
    from sculptor.mode_rewards import generate_mode_reward_scaffold
    from sculptor.modes import Guard, Mode, ModeGraph, Transition
    from sculptor.refs.track import generate_tracking_residual_reward_source
    from sculptor.sculpt import _V0_BATCHED_REWARD, _V0_SCALAR_REWARD

    graph = ModeGraph(
        modes=(Mode(name="run", frame_range=(0, 30)),
               Mode(name="jump", frame_range=(30, 60))),
        transitions=(Transition(
            from_mode="run", to_mode="jump",
            guard=Guard(kind="phase", at_phase=1.0)),),
        fps=30.0,
    )
    clip = {**_tracking_clip(), "joint_pos": np.ones((20, 2))}
    for source in (
        _V0_SCALAR_REWARD,
        _V0_BATCHED_REWARD,
        generate_mode_reward_scaffold(graph),
        generate_tracking_residual_reward_source(
            clip=clip, clip_id="clip-a", robot="test_robot"),
        _reward(
            "r = torch.exp(-state['qpos'].pow(2).sum(-1))\n"
            "    knee_load = math.sqrt(4.0)\n"
            "    return r, {'up': r, 'load': knee_load}",
            top="import math\nimport numpy as np\nimport torch\n"
                "import torch.nn.functional as F\nfrom typing import Any"),
    ):
        assert reward_store._is_self_contained(source.encode())


# ── failures ────────────────────────────────────────────────────────
def test_raising_reward_reports_its_failure_on_every_view(
    client: TestClient, tmp_projects_root: Path, spawns: list,
) -> None:
    slug = _make_project(client)
    _write_v0(tmp_projects_root / slug, _reward("raise RuntimeError('boom')"))
    for _ in range(3):
        probe = client.get(f"/projects/{slug}/rewards/0").json()["components_probe"]
        assert probe == {
            "ok": False, "components": None, "total": None,
            "error": "RuntimeError: boom",
        }
    assert len(spawns) == 3


def test_timeout_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spawns: list,
) -> None:
    rewards = _write_v0(tmp_path, _reward("return 1.0, {}"))
    real_run = reward_store.subprocess.run

    def hangs(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    for _ in range(2):
        monkeypatch.setattr(reward_store.subprocess, "run", hangs)
        assert _probe(rewards).error == "subprocess timeout (15s)"
    monkeypatch.setattr(reward_store.subprocess, "run", real_run)
    assert _probe(rewards).ok is True
    assert len(spawns) == 1


# ── save ────────────────────────────────────────────────────────────
def test_save_runs_one_live_probe_and_the_view_reuses_it(
    client: TestClient, tmp_projects_root: Path, spawns: list,
) -> None:
    slug = _make_project(client)
    v0 = tmp_projects_root / slug / "rewards" / "v0.py"
    saved = client.put(f"/projects/{slug}/rewards/0", json={
        "source": _human_source(v0), "expected_parent_version": 0,
    })
    assert saved.status_code == 201, saved.text
    assert saved.json()["components_probe"]["components"] == {"alive_bonus": 2.5}
    assert len(spawns) == 1
    assert spawns[0][3].endswith("_v1.pending.py")
    assert client.get(f"/projects/{slug}/rewards/1").json() == saved.json()
    assert len(spawns) == 1


def test_save_ignores_a_cached_success(
    client: TestClient, tmp_projects_root: Path, spawns: list,
) -> None:
    """The gate must run the code even if the cache claims it passed."""
    slug = _make_project(client)
    v0 = tmp_projects_root / slug / "rewards" / "v0.py"
    source = _reward("raise RuntimeError('boom')").replace(
        '"parent_hash": ""', f'"parent_hash": "{_parent_hash(v0)}"')
    key = (hashlib.sha256(source.encode()).hexdigest(),)
    assert key == reward_store._probe_key(source.encode(), None, None)
    reward_store._probe_cache[key] = ComponentProbe(
        ok=True, components={}, total=0.0)
    refused = client.put(f"/projects/{slug}/rewards/0", json={
        "source": source, "expected_parent_version": 0,
    })
    assert refused.status_code == 422, refused.text
    assert "RuntimeError: boom" in refused.json()["detail"]
    assert len(spawns) == 1
    assert not (v0.parent / "v1.py").exists()
