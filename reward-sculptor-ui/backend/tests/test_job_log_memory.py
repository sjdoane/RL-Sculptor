"""Training jobs print log lines for hours. `Job.events` keeps only a tail of
them, and nothing a reader sees may change: the event sockets, the iteration
summary and the event count must match a job that kept every line."""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import get_args

import pytest
from fastapi.testclient import TestClient

from backend.models.kg import JobKind
from backend.services.job_manager import Job
from backend.services.run_manager import build_iterations_summary

LINES_PER_ITER = 900


def _make_project(client: TestClient) -> str:
    r = client.post("/projects", json={"name": "Long Log", "adapter": "gym_sb3"})
    assert r.status_code == 201, r.text
    return r.json()["slug"]


def _emit_long_run(job: Job) -> list[dict]:
    """Three iterations of typed events between many log lines."""
    emitted = []
    for i in range(3):
        emitted.append(job.emit({"type": "iter_started", "iter": i}))
        for n in range(LINES_PER_ITER):
            emitted.append(job.emit({"type": "log_line", "text": f"{i}:{n}"}))
            if n % 300 == 0:
                emitted.append(job.emit({
                    "type": "iter_progress", "rl_iter": n,
                    "rl_total": LINES_PER_ITER, "mean_return": float(n),
                }))
        emitted.append(job.emit({
            "type": "iter_completed", "iter": i, "primary_metric": float(i)}))
    return emitted


def _expected_replay(emitted: list[dict]) -> list[dict]:
    """The last 200 log lines and every typed event, in emit order."""
    logs = [ev["seq"] for ev in emitted if ev["type"] == "log_line"]
    kept = set(logs[-200:])
    return [ev for ev in emitted
            if ev["type"] != "log_line" or ev["seq"] in kept]


@pytest.mark.parametrize("kind", ["sculpt_run", "mission_stage_run"])
def test_long_run_keeps_a_log_tail_and_reads_the_same(
    client: TestClient, tmp_projects_root: Path, kind: str,
) -> None:
    slug = _make_project(client)
    job = Job(job_id="job_long", kind=kind, project_slug=slug,
              status="completed",
              params={"behavior_goal": "run forward", "iterations": 3})
    emitted = _emit_long_run(job)
    client.app.state.job_manager._jobs[job.job_id] = job  # type: ignore[attr-defined]
    untrimmed = Job(job_id="job_long", kind=kind, project_slug=slug,
                    status="completed", events=list(emitted))

    assert [ev["seq"] for ev in emitted] == list(range(1, len(emitted) + 1))
    assert sum(ev["type"] == "log_line" for ev in job.events) < 2000
    assert build_iterations_summary(job) == build_iterations_summary(untrimmed)

    detail = client.get(f"/projects/{slug}/runs/{job.job_id}").json()
    assert detail["total_event_count"] == len(emitted)
    assert detail["stdout_tail"] == [
        ev["text"] for ev in emitted if ev["type"] == "log_line"][-200:]

    with client.websocket_connect(
        f"/ws/projects/{slug}/runs/{job.job_id}/events",
    ) as ws:
        connected = ws.receive_json()
        replay = [ws.receive_json() for _ in range(connected["replay_count"])]
        assert ws.receive_json()["type"] == "terminal"
    assert connected["total_event_count"] == len(emitted)
    assert replay == _expected_replay(emitted)  # same seq and ts


def test_long_mission_keeps_a_log_tail_and_reads_the_same(
    client: TestClient, tmp_projects_root: Path,
) -> None:
    slug = _make_project(client)
    job = Job(job_id="job_mission", kind="mission_execute", project_slug=slug,
              status="running", params={"mission_slug": "alpha"})
    emitted = _emit_long_run(job)
    client.app.state.job_manager._jobs[job.job_id] = job  # type: ignore[attr-defined]

    assert sum(ev["type"] == "log_line" for ev in job.events) < 2000
    with client.websocket_connect(
        f"/ws/projects/{slug}/missions/alpha/events",
    ) as ws:
        connected = ws.receive_json()
        replay = [ws.receive_json() for _ in range(connected["replay_count"])]
    assert connected["total_event_count"] == len(emitted)
    assert replay == _expected_replay(emitted)


def test_other_jobs_replay_their_full_log(client: TestClient) -> None:
    """/ws/jobs/{job_id}/events replays everything, so these keep it all."""
    trimmed = {"sculpt_run", "mission_execute", "mission_stage_run"}
    for kind in sorted(set(get_args(JobKind)) - trimmed):
        job = Job(job_id="job_other", kind=kind, project_slug="p",
                  status="completed")
        emitted = _emit_long_run(job)
        assert job.events == emitted, kind

    client.app.state.job_manager._jobs[job.job_id] = job  # type: ignore[attr-defined]
    with client.websocket_connect(f"/ws/jobs/{job.job_id}/events") as ws:
        connected = ws.receive_json()
        replay = [ws.receive_json() for _ in range(connected["replay_count"])]
    assert connected["total_event_count"] == len(emitted)
    assert replay == emitted


def test_events_from_many_threads_keep_order_and_every_typed_event() -> None:
    """`emit` runs on the event loop and in route worker threads at once."""
    job = Job(job_id="job_threads", kind="sculpt_run", project_slug="p",
              status="running")
    threads, lines = 8, 3000

    def work(worker: int) -> None:
        for n in range(lines):
            job.emit({"type": "log_line", "text": f"{worker}:{n}"})
            if n % 100 == 0:
                job.emit({"type": "iter_progress", "iter": n, "worker": worker})

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads inside `emit`, not around it
    try:
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(work, range(threads)))
    finally:
        sys.setswitchinterval(interval)

    seqs = [ev["seq"] for ev in job.events]
    assert seqs == sorted(set(seqs))
    assert job.total_event_count == threads * (lines + lines // 100)
    typed = [(ev["worker"], ev["iter"]) for ev in job.events
             if ev["type"] == "iter_progress"]
    assert sorted(typed) == [
        (w, n) for w in range(threads) for n in range(0, lines, 100)]
    assert 1000 <= sum(ev["type"] == "log_line" for ev in job.events) < 2000
