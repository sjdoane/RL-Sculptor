"""The background mjlab check behind the robot library.

The child process is real but never imports mjlab: `sys.executable` points
at a stub that runs a few lines of Python instead.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.routes import projects as projects_routes
from backend.services import robot_library

G1_TASK = "Mjlab-Velocity-Flat-Unitree-G1"
MJLAB_SLUG, GYM_SLUG, PREVIEW_SLUG = "unitree_g1", "hopper", "franka_fr3"
ANSWER = f"import json; print(json.dumps([{G1_TASK!r}]))"
CRASH = "raise SystemExit('ImportError: libfoo is broken')"
PATIENCE = 100  # seconds; a busy machine can take many to start one child
HANG = f"import time; time.sleep({PATIENCE})"


def _wait_until(done: Callable[[], bool], what: str) -> None:
    deadline = time.monotonic() + PATIENCE
    while not done():
        assert time.monotonic() < deadline, f"timed out waiting until {what}"
        time.sleep(0.01)


@pytest.fixture
def child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A backend that has not checked mjlab yet. `child.runs(code, ...)`: the
    next child runs the first code, the one after it the second, and so on;
    the last one repeats. `child.started` lists the children."""
    monkeypatch.setattr(robot_library, "_check", None)
    monkeypatch.setattr(robot_library, "_CHECK_TRIES", ((0, PATIENCE),) * 3)
    find_spec = robot_library.importlib.util.find_spec
    monkeypatch.setattr(
        robot_library.importlib.util, "find_spec",
        lambda name, *a: object() if name == "mjlab" else find_spec(name, *a),
    )
    python, stub = sys.executable, tmp_path / "python-stub"
    monkeypatch.setattr(sys, "executable", str(stub))
    popen = subprocess.Popen
    self = SimpleNamespace(started=[], overlapped=False, codes=[ANSWER], over=False)
    self.runs = lambda *codes: setattr(self, "codes", list(codes))

    def start_stub(args, **kwargs):
        if args[0] != str(stub):
            return popen(args, **kwargs)
        if self.over:
            raise RuntimeError("the test is over")
        self.overlapped |= any(p.poll() is None for p in self.started)
        code = self.codes.pop(0) if len(self.codes) > 1 else self.codes[0]
        stub.write_text(f"#!/bin/sh\nexec {shlex.quote(python)} -c {shlex.quote(code)}\n")
        stub.chmod(0o755)
        self.started.append(popen(args, **kwargs))
        return self.started[-1]

    monkeypatch.setattr(subprocess, "Popen", start_stub)
    yield self
    self.over = True
    for p in self.started:
        p.kill()
    if robot_library._check is not None:
        robot_library._check.result(timeout=PATIENCE)  # its thread has ended


@pytest.fixture(autouse=True)
def _no_gpu_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The GPU gate for mjlab projects has its own tests."""
    monkeypatch.setattr(projects_routes, "_validate_mjlab_preflight", lambda body: None)


def _until(go: Path) -> str:
    """Code for a child that answers once `go` exists."""
    return (
        "import os, time\n"
        f"end = time.time() + {PATIENCE}\n"
        f"while time.time() < end and not os.path.exists({str(go)!r}): time.sleep(0.02)\n"
        + ANSWER
    )


def _robot(client: TestClient, slug: str = MJLAB_SLUG) -> dict:
    return client.get(f"/library/robots/{slug}").json()


def _create(client: TestClient, slug: str, name: str | None = None):
    return client.post("/projects", json={"name": name or slug, "library_slug": slug})


# ── when the check starts, and requests while it runs ──────────────────────
def test_nothing_starts_until_a_request_needs_it(child, client: TestClient) -> None:
    """Importing mjlab costs seconds of CPU and half a gigabyte."""
    client.get("/health")
    client.get("/projects")
    client.get("/library/categories")
    assert _robot(client, GYM_SLUG)["training_support"] == "gymnasium_compatible"
    assert _create(client, GYM_SLUG).status_code == 201
    assert _create(client, PREVIEW_SLUG).status_code == 201
    assert robot_library._check is None and child.started == []

    _robot(client)
    _wait_until(lambda: bool(child.started), "the check runs")


def test_library_requests_do_not_wait_for_the_check(
    child, client: TestClient, tmp_path: Path,
) -> None:
    child.runs(_until(tmp_path / "go"))
    listed = client.get("/library/robots").json()
    detail = _robot(client)
    client.get(f"/library/robots/{MJLAB_SLUG}/thumbnail")
    ready = client.get("/library/robots?training_support=mjlab_ready").json()
    assert not robot_library._check.done(), "a library request waited for the child"

    robots = {r["slug"]: r for r in listed["robots"]}
    assert robots[MJLAB_SLUG] == detail
    assert detail["training_support"] == "preview_only"
    assert detail["mjlab_check"] == listed["mjlab_check"] == "running"
    assert detail["preconfigured_tasks"] == []
    # Clients that do not know `mjlab_check` see only values they know.
    assert {r["training_support"] for r in robots.values()} == {
        "preview_only", "gymnasium_compatible",
    }
    # Robots that do not depend on mjlab are known at once.
    assert robots[GYM_SLUG]["mjlab_check"] is robots[PREVIEW_SLUG]["mjlab_check"] is None
    # A filtered list says that it may be incomplete.
    assert (ready["total"], ready["mjlab_check"]) == (0, "running")

    # The answer shows up without a restart.
    (tmp_path / "go").touch()
    _wait_until(
        lambda: client.get("/library/robots").json()["mjlab_check"] is None,
        "the check has an answer",
    )
    g1 = _robot(client)
    assert (g1["training_support"], g1["mjlab_check"]) == ("mjlab_ready", None)
    assert [t["task_id"] for t in g1["preconfigured_tasks"]] == [G1_TASK]
    # Not in the answer, so certain to be missing.
    go1 = _robot(client, "unitree_go1")
    assert (go1["training_support"], go1["mjlab_check"]) == ("preview_only", None)
    assert len(child.started) == 1


def test_missing_mjlab_is_certain_at_once_and_starts_no_child(
    child, client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(robot_library.importlib.util, "find_spec", lambda *a: None)
    assert client.get("/library/robots").json()["mjlab_check"] is None
    g1 = _robot(client)
    assert (g1["training_support"], g1["mjlab_check"]) == ("preview_only", None)
    assert g1["demote_note"] == "mjlab task registry unavailable; treat as preview-only"
    assert _create(client, MJLAB_SLUG).json()["adapter_class"].endswith("GymSB3Adapter")
    assert child.started == []


def test_many_first_requests_start_one_child(child) -> None:
    child.runs(HANG)
    with ThreadPoolExecutor(20) as pool:
        for check in pool.map(lambda _: robot_library.mjlab_registry().check, range(200)):
            assert check == "running"
    _wait_until(lambda: bool(child.started), "a child runs")
    running = robot_library._check
    robot_library.mjlab_registry(again=True)  # it runs, so there is nothing to repeat
    assert robot_library._check is running
    assert len(child.started) == 1


# ── creating a project in every state ──────────────────────────────────────
@pytest.mark.parametrize(
    ("answer", "adapter", "ready"),
    [(ANSWER, "MjlabAdapter", True), ("print('[]')", "GymSB3Adapter", False)],
)
def test_an_mjlab_project_waits_for_the_first_check(
    child, client: TestClient, answer: str, adapter: str, ready: bool,
) -> None:
    child.runs(f"import time; time.sleep(0.5); {answer}")
    r = _create(client, MJLAB_SLUG)
    assert r.status_code == 201, r.text
    assert r.json()["adapter_class"].endswith(adapter)
    assert r.json()["ready_to_train"] is ready
    assert len(child.started) == 1


def test_waiting_projects_do_not_block_other_requests(
    child, client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """45 of them: the server has 40 worker threads."""
    waiting: list[int] = []
    wait = projects_routes.wait_for_mjlab_check

    async def counted_wait() -> None:
        waiting.append(1)
        await wait()

    monkeypatch.setattr(projects_routes, "wait_for_mjlab_check", counted_wait)
    child.runs(_until(tmp_path / "go"))
    with ThreadPoolExecutor(45) as pool:
        created = [
            pool.submit(_create, client, MJLAB_SLUG, f"g1 {i}") for i in range(45)
        ]
        _wait_until(lambda: len(waiting) == 45, "all of them wait")
        assert client.get("/health").status_code == 200
        assert _create(client, GYM_SLUG).status_code == 201
        assert not robot_library._check.done(), "a request waited for the child"
        (tmp_path / "go").touch()
        for r in created:
            assert r.result().json()["adapter_class"].endswith("MjlabAdapter")


def test_the_wait_for_the_check_is_bounded(
    child, client: TestClient, tmp_projects_root: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timed-out check used to answer 201 with a gym_sb3 project, for good."""
    monkeypatch.setattr(robot_library, "_CHECK_WAIT_S", 0.2)
    child.runs(_until(tmp_path / "go"))
    r = _create(client, MJLAB_SLUG)
    assert r.status_code == 503, r.text
    assert r.headers["content-type"].startswith("application/problem+json")
    assert r.json()["type"] == "/problems/mjlab-not-checked"
    assert "still being checked" in r.json()["detail"]
    assert list(tmp_projects_root.iterdir()) == [], "a project was left behind"
    assert not robot_library._check.done()

    (tmp_path / "go").touch()
    robot_library._check.result(timeout=PATIENCE)
    assert _create(client, MJLAB_SLUG).json()["adapter_class"].endswith("MjlabAdapter")


# ── failures and tries ─────────────────────────────────────────────────────
def test_a_broken_mjlab_settles_and_can_be_checked_again(
    child, client: TestClient, tmp_projects_root: Path,
) -> None:
    child.runs(CRASH)
    client.get("/library/robots")
    robot_library._check.result(timeout=PATIENCE)
    assert len(child.started) == 1

    assert client.get("/library/robots").json()["mjlab_check"] == "failed"
    g1 = _robot(client)
    assert (g1["training_support"], g1["mjlab_check"]) == ("preview_only", "failed")
    assert "ImportError: libfoo is broken" in g1["demote_note"]
    r = _create(client, MJLAB_SLUG)
    assert r.status_code == 503, r.text
    assert "ImportError: libfoo is broken" in r.json()["detail"]
    assert list(tmp_projects_root.iterdir()) == [], "a project was left behind"
    assert _create(client, GYM_SLUG).status_code == 201
    assert len(child.started) == 1, "a settled failure starts no more children"

    child.runs(ANSWER)  # mjlab was repaired; nobody restarts the backend
    assert client.post("/library/mjlab-check").status_code == 202
    robot_library._check.result(timeout=PATIENCE)
    assert _robot(client)["training_support"] == "mjlab_ready"
    assert _create(client, MJLAB_SLUG).json()["adapter_class"].endswith("MjlabAdapter")

    answered = robot_library._check
    client.post("/library/mjlab-check")  # an answer is not asked for again
    assert robot_library._check is answered
    assert len(child.started) == 2


@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        (CRASH, "ImportError: libfoo is broken"),
        ("raise SystemExit(3)", "exit code 3"),
        ("", "the import printed no task list"),
        ("print('Warp 1.0 initialized')", "the import printed no task list"),
        ("print('{\"tasks\": []}')", "the import printed no task list"),
        ("print('[1, 2]')", "the import printed no task list"),
        ("import sys; sys.stdout.buffer.write(bytes([255, 254, 0]))", "can't decode"),
    ],
)
def test_a_child_without_an_answer_settles_with_the_reason(
    child, bad: str, reason: str,
) -> None:
    child.runs(bad)
    assert robot_library.mjlab_registry().check == "running"
    result = robot_library._check.result(timeout=PATIENCE)
    assert (result.check, result.tasks) == ("failed", frozenset())
    assert reason in result.note
    assert len(child.started) == 1


@pytest.mark.parametrize(
    ("cut_short", "reason"),
    [
        (HANG, "the import took longer than 1 s"),
        ("import os, signal; os.kill(os.getpid(), signal.SIGKILL)", "killed by signal 9"),
    ],
)
def test_a_child_that_was_cut_short_is_tried_again(
    child, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
    cut_short: str, reason: str,
) -> None:
    first_limit = 1 if cut_short == HANG else PATIENCE
    monkeypatch.setattr(robot_library, "_CHECK_TRIES", ((0, first_limit), (0, PATIENCE)))
    child.runs(cut_short, ANSWER)
    assert robot_library.mjlab_registry().check == "running"
    result = robot_library._check.result(timeout=PATIENCE)
    assert result == robot_library.MjlabRegistry(tasks=frozenset({G1_TASK}))
    assert reason in caplog.text
    assert (len(child.started), child.overlapped) == (2, False)


def test_a_hanging_import_settles_after_three_longer_tries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pauses: list[float] = []
    limits: list[float] = []

    def fetch(timeout: float) -> frozenset[str]:
        limits.append(timeout)
        raise TimeoutError(f"failure {len(limits)}")

    monkeypatch.setattr(robot_library, "_fetch_mjlab_tasks", fetch)
    monkeypatch.setattr(robot_library, "time", SimpleNamespace(sleep=pauses.append))
    check: Future = Future()
    robot_library._run_mjlab_check(check)
    assert (pauses, limits) == ([0, 5, 15], [60, 120, 240])
    assert check.result().check == "failed"
    assert "failure 3" in check.result().note


def test_the_child_does_not_outlive_a_killed_backend(tmp_path: Path) -> None:
    """Nothing in the backend can clean up after SIGKILL, and a stop during
    the check runs no cleanup either."""
    beat = tmp_path / "beat"
    package = tmp_path / "mjlab" / "tasks"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").touch()  # wins over an installed mjlab
    (package / "__init__.py").touch()
    (package / "registry.py").write_text(
        "import time\n"
        f"while True: open({str(beat)!r}, 'a').write('.'); time.sleep(0.02)\n"
    )
    ui_root = Path(__file__).resolve().parents[2]
    backend = subprocess.Popen(
        [sys.executable, "-c",
         "import time\n"
         "from backend.services import robot_library\n"
         f"robot_library.mjlab_registry(); time.sleep({PATIENCE})\n"],
        env={**os.environ, "PYTHONPATH": f"{tmp_path}{os.pathsep}{ui_root}"},
        cwd=ui_root,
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
