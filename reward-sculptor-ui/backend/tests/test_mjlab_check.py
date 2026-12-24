"""The background mjlab check behind the robot library.

The child process is real but never imports mjlab: `sys.executable` points
at a stub that runs a few lines of Python instead.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.services import robot_library

G1_TASK = "Mjlab-Velocity-Flat-Unitree-G1"
MJLAB_SLUG, GYM_SLUG, PREVIEW_SLUG = "unitree_g1", "hopper", "franka_fr3"
ANSWER = f"import json; print(json.dumps([{G1_TASK!r}]))"
HANG = "import time; time.sleep(60)"


def _wait_until(done: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + 30
    while not done():
        assert time.monotonic() < deadline, f"timed out waiting until {what}"
        time.sleep(0.01)


@pytest.fixture
def child_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`child_runs(code)`: from now on the check's child runs `code`."""
    monkeypatch.delenv("RS_SKIP_MJLAB_CHECK")
    python = sys.executable
    find_spec = robot_library.importlib.util.find_spec
    monkeypatch.setattr(
        robot_library.importlib.util, "find_spec",
        lambda name, *a: object() if name == "mjlab" else find_spec(name, *a),
    )
    stub = tmp_path / "python-stub"

    def use(code: str) -> None:
        new = tmp_path / "python-stub.new"
        new.write_text(
            f"#!/bin/sh\nexec {shlex.quote(python)} -c {shlex.quote(code)}\n"
        )
        new.chmod(0o755)
        new.replace(stub)  # a retry may be reading the old one
        monkeypatch.setattr(sys, "executable", str(stub))

    yield use
    robot_library.mjlab_check.stop()


@pytest.fixture
def live_client(tmp_projects_root: Path):
    """`live_client()` boots an app whose startup really starts the check.
    `live_client.shutdown()` runs its shutdown hooks early."""
    from backend.config import Settings
    from backend.main import create_app

    open_clients: list[TestClient] = []

    def boot() -> TestClient:
        client = TestClient(create_app(settings=Settings()))
        open_clients.append(client)
        return client.__enter__()

    def shutdown() -> None:
        while open_clients:
            open_clients.pop().__exit__(None, None, None)

    boot.shutdown = shutdown
    yield boot
    shutdown()


def _robot(client: TestClient, slug: str = MJLAB_SLUG) -> dict:
    return client.get(f"/library/robots/{slug}").json()


# ── requests while the check runs ──────────────────────────────────────────
def test_library_requests_do_not_wait_for_the_check(
    child_runs, live_client, tmp_path: Path,
) -> None:
    child_done = tmp_path / "child-done"
    child_runs(f"import time; time.sleep(15); open({str(child_done)!r}, 'w')")
    client = live_client()

    listed = client.get("/library/robots").json()
    detail = _robot(client)
    client.get(f"/library/robots/{MJLAB_SLUG}/thumbnail")
    assert not child_done.exists(), "a library request waited for the child"

    assert listed["support_pending"] is True
    support = {r["slug"]: r["training_support"] for r in listed["robots"]}
    assert support[MJLAB_SLUG] == detail["training_support"] == "checking"
    assert detail["preconfigured_tasks"] == []
    assert "mjlab_ready" not in support.values()
    # Robots that do not depend on mjlab are known at once.
    assert support[GYM_SLUG] == "gymnasium_compatible"
    assert support[PREVIEW_SLUG] == "preview_only"

    # A filtered list says that it may be incomplete.
    ready = client.get("/library/robots?training_support=mjlab_ready").json()
    assert (ready["total"], ready["support_pending"]) == (0, True)


def test_the_answer_shows_up_without_a_restart(child_runs, live_client) -> None:
    child_runs(ANSWER)
    client = live_client()
    _wait_until(
        lambda: not client.get("/library/robots").json()["support_pending"],
        "the check has an answer",
    )
    g1 = _robot(client)
    assert g1["training_support"] == "mjlab_ready"
    assert [t["task_id"] for t in g1["preconfigured_tasks"]] == [G1_TASK]
    # Not in the stub's answer, so certain to be missing.
    assert _robot(client, "unitree_go1")["training_support"] == "preview_only"


def test_missing_mjlab_is_certain_at_once_and_starts_no_child(
    child_runs, live_client, monkeypatch: pytest.MonkeyPatch,
) -> None:
    child_runs(HANG)
    monkeypatch.setattr(robot_library.importlib.util, "find_spec", lambda *a: None)
    client = live_client()
    assert client.get("/library/robots").json()["support_pending"] is False
    g1 = _robot(client)
    assert g1["training_support"] == "preview_only"
    assert g1["demote_note"] == (
        "mjlab task registry unavailable; treat as preview-only"
    )
    assert robot_library.mjlab_check._child is None


# ── creating a project in every state ──────────────────────────────────────
def _create(client: TestClient, slug: str):
    return client.post("/projects", json={"name": slug, "library_slug": slug})


@pytest.mark.parametrize("child", [HANG, "raise SystemExit(1)"])
def test_no_mjlab_project_while_the_check_has_no_answer(
    child_runs, live_client, tmp_projects_root: Path, child: str,
) -> None:
    """A failed check used to answer 201 with a gym_sb3 project."""
    child_runs(child)
    client = live_client()
    if child != HANG:
        _wait_until(
            lambda: _robot(client)["demote_note"] is not None, "the check failed",
        )

    r = _create(client, MJLAB_SLUG)
    assert r.status_code == 503, r.text
    assert r.json()["type"] == "/problems/mjlab-check-pending"
    assert r.headers["content-type"].startswith("application/problem+json")
    assert int(r.headers["Retry-After"]) > 0
    assert list(tmp_projects_root.iterdir()) == [], "a project was left behind"

    # Robots that do not depend on mjlab do not wait.
    for slug in (GYM_SLUG, PREVIEW_SLUG):
        r = _create(client, slug)
        assert r.status_code == 201, r.text
        assert r.json()["adapter_class"].endswith("GymSB3Adapter")


@pytest.mark.parametrize(
    ("tasks", "adapter", "ready"),
    [
        (frozenset({G1_TASK}), "MjlabAdapter", True),
        (frozenset({"Some-Other-Task"}), "GymSB3Adapter", False),
        (frozenset(), "GymSB3Adapter", False),
    ],
)
def test_mjlab_project_once_the_answer_is_known(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
    tasks: frozenset[str], adapter: str, ready: bool,
) -> None:
    from backend.routes import projects as projects_routes

    # Only the GPU gate is skipped; it has its own tests.
    monkeypatch.setattr(projects_routes, "_validate_mjlab_preflight", lambda body: None)
    robot_library.mjlab_check.registry = robot_library.MjlabRegistry(tasks=tasks)
    r = _create(client, MJLAB_SLUG)
    assert r.status_code == 201, r.text
    assert r.json()["adapter_class"].endswith(adapter)
    assert r.json()["ready_to_train"] is ready


# ── failures, retries and children ─────────────────────────────────────────
@pytest.mark.parametrize(
    "child",
    [
        "raise SystemExit(3)",
        "import os, signal; os.kill(os.getpid(), signal.SIGKILL)",
        "",
        "print('Warp 1.0 initialized')",
        "import sys; sys.stdout.buffer.write(bytes([255, 254, 0, 200]))",
        "print('{\"tasks\": []}')",
        "print('[[1], 2]')",
        HANG,  # slower than the time limit
    ],
)
def test_a_bad_child_proves_nothing_and_is_retried(child_runs, child: str) -> None:
    check = robot_library.mjlab_check
    check.TIMEOUT_S = 0.5 if child == HANG else 30
    check.RETRY_FIRST_S = 0.05
    child_runs(child)
    check.start()
    _wait_until(lambda: check.registry.note is not None, "the check failed")
    assert check.registry.tasks is None
    failed_child = check._child
    assert failed_child.wait(timeout=10) is not None

    check.TIMEOUT_S = 30
    child_runs(ANSWER)  # mjlab works again; nobody restarts the backend
    _wait_until(lambda: check.registry.tasks is not None, "a retry succeeded")
    assert check.registry == robot_library.MjlabRegistry(tasks=frozenset({G1_TASK}))


def test_retries_back_off_up_to_a_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    check = robot_library.mjlab_check
    outcomes: list = [RuntimeError("boom")] * 6 + [frozenset({G1_TASK})]
    waits: list[float] = []

    def ask() -> frozenset[str]:
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(check, "_ask_child", ask)
    monkeypatch.setattr(check._stopping, "wait", waits.append)
    check._run()
    assert waits == [5, 15, 45, 135, 300, 300]
    assert check.registry.tasks == {G1_TASK}


def test_only_one_child_at_a_time(
    child_runs, monkeypatch: pytest.MonkeyPatch,
) -> None:
    launched: list[subprocess.Popen] = []
    popen = subprocess.Popen

    def counting_popen(*args, **kwargs):
        assert all(p.poll() is not None for p in launched), "a second live child"
        launched.append(popen(*args, **kwargs))
        return launched[-1]

    monkeypatch.setattr(robot_library.subprocess, "Popen", counting_popen)
    child_runs(HANG)
    check = robot_library.mjlab_check
    starters = [threading.Thread(target=check.start) for _ in range(20)]
    for t in starters:
        t.start()
    for t in starters:
        t.join()
    _wait_until(lambda: bool(launched), "a child runs")
    check.start()
    assert len(launched) == 1


def test_shutdown_kills_the_child_and_ends_the_retries(
    child_runs, live_client,
) -> None:
    child_runs(HANG)
    check = robot_library.mjlab_check
    live_client()
    _wait_until(lambda: check._child is not None, "a child runs")
    assert check._child.poll() is None
    live_client.shutdown()
    assert check._child.returncode == -signal.SIGKILL
    assert not check._thread.is_alive()
    # Being stopped is not a failed check.
    assert check.registry == robot_library.MjlabRegistry()


def test_shutdown_between_two_attempts_does_not_wait(child_runs) -> None:
    child_runs("raise SystemExit(1)")
    check = robot_library.mjlab_check
    check.start()
    _wait_until(lambda: check.registry.note is not None, "the check failed")
    last = check._child
    check.stop()  # the next attempt would be 5 s away
    assert not check._thread.is_alive()
    assert check._child is last


def test_the_child_does_not_outlive_a_killed_backend(tmp_path: Path) -> None:
    """SIGKILL (run.sh frees a busy port that way) runs no shutdown hook."""
    beat = tmp_path / "beat"
    query = (
        "import time\n"
        f"while True: open({str(beat)!r}, 'a').write('.'); time.sleep(0.02)\n"
    )
    code = (
        "import sys, time\n"
        "from backend.services import robot_library as rl\n"
        "rl._REGISTRY_QUERY = sys.argv[1]\n"
        "rl.importlib.util.find_spec = lambda *a: object()\n"
        "rl.mjlab_check.start(); time.sleep(60)\n"
    )
    backend = subprocess.Popen(
        [sys.executable, "-c", code, query],
        env={k: v for k, v in os.environ.items() if k != "RS_SKIP_MJLAB_CHECK"},
        cwd=Path(__file__).resolve().parents[2],
    )
    try:
        _wait_until(beat.exists, "the child runs")
    finally:
        backend.kill()
        backend.wait()

    def stopped_beating() -> bool:
        size = beat.stat().st_size
        time.sleep(0.5)
        return beat.stat().st_size == size

    _wait_until(stopped_beating, "the child is gone")


def test_the_skip_switch_starts_no_child(child_runs, monkeypatch) -> None:
    child_runs(HANG)
    monkeypatch.setenv("RS_SKIP_MJLAB_CHECK", "1")
    check = robot_library.mjlab_check
    check.start()
    assert check._child is None and check._thread is None
    assert check.registry.tasks is None
    assert "RS_SKIP_MJLAB_CHECK" in check.registry.note


def test_run_sh_selects_egl_on_linux_only() -> None:
    """`import mujoco` raises on macOS when MUJOCO_GL is "egl"."""
    script = (Path(__file__).resolve().parents[2] / "run.sh").read_text()
    start = script.index('if [ "$(uname -s)" = "Linux" ]')
    block = script[start:script.index("\nfi\n", start) + 4]
    assert script.count("export MUJOCO_GL=") == block.count("export MUJOCO_GL=") == 1

    def chosen(system: str, preset: str = "") -> str:
        env = {"PATH": os.environ["PATH"], **({"MUJOCO_GL": preset} if preset else {})}
        return subprocess.run(
            ["bash", "-c", f'uname() {{ echo {system}; }}\n{block}echo "${{MUJOCO_GL-unset}}"'],
            capture_output=True, text=True, env=env, check=True,
        ).stdout.strip()

    assert chosen("Linux") == "egl"
    assert chosen("Linux", "osmesa") == "osmesa"
    assert chosen("Darwin") == "unset"
    assert chosen("Darwin", "cgl") == "cgl"
