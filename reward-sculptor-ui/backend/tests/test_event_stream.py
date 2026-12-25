"""The run and mission event sockets: replay, resume, live tail.

Most tests drive the route on one event loop with an in-memory socket, so a
test can act at an exact moment, such as between two replayed events.
"""

from __future__ import annotations

import asyncio
import json
from bisect import bisect_right
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from backend.routes.missions import mission_events_ws
from backend.routes.runs import run_events_ws
from backend.services import event_stream
from backend.services.event_stream import VITALS_WINDOW, select_replay
from backend.services.job_manager import Job

# What the page needs, in a file that the frontend's tests read as well.
CONTRACT = (
    Path(__file__).parents[2] / "frontend" / "src" / "test"
    / "eventThinning.json"
)


class _Cut(Exception):
    """The test ends the connection."""


def _open(
    job: Job,
    *,
    on_message: Callable[[dict[str, Any]], None] | None = None,
    route: Callable[..., Any] = run_events_ws,
    **params: Any,
) -> list[dict[str, Any]]:
    """Run one connection to its end and return what the client received."""
    received: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        if message["type"] != "websocket.send":
            return
        decoded = json.loads(message["text"])
        received.append(decoded)
        if on_message is not None:
            try:
                on_message(decoded)
            except _Cut:
                raise OSError("connection lost") from None

    async def run() -> None:
        opened = False

        async def receive() -> dict[str, Any]:
            nonlocal opened
            if not opened:
                opened = True
                return {"type": "websocket.connect"}
            await asyncio.Event().wait()
            raise AssertionError

        jobs = SimpleNamespace(
            get=lambda _run_id: job, active_mission_job=lambda _slug, _m: job,
        )
        store = SimpleNamespace(get=lambda _slug: object())
        app = SimpleNamespace(
            state=SimpleNamespace(job_manager=jobs, project_store=store)
        )
        ws = WebSocket({"type": "websocket", "app": app}, receive, send)
        await asyncio.wait_for(route(ws, "p", "r", **params), timeout=20)

    asyncio.run(run())
    assert job._subscribers == [], "the socket left its queue subscribed"
    return received


def _job(status: str = "running", kind: str = "sculpt_run") -> Job:
    return Job(job_id="r", kind=kind, project_slug="p", status=status)  # type: ignore[arg-type]


def _train(job: Job, iterations: int, updates: int) -> None:
    for i in range(iterations):
        job.emit({"type": "iter_started", "iter": i})
        for u in range(updates):
            job.emit({
                "type": "learning_vitals", "rl_iter": u, "rl_total": updates,
                "mean_reward": i + u / updates, "action_std": 1.0 - u / 1e5,
            })
            if u % 50 == 49:
                job.emit({"type": "iter_progress", "iter": i, "pct": u})
        job.emit({"type": "iter_completed", "iter": i})


def _events(received: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in received:
        out += message["events"] if message["type"] == "batch" else [message]
    return [ev for ev in out if "seq" in ev]


def _seqs(received: list[dict[str, Any]]) -> list[int]:
    return [ev["seq"] for ev in _events(received)]


ROUTES = pytest.mark.parametrize(("route", "kind", "last"), [
    (run_events_ws, "sculpt_run", "run_completed"),
    (mission_events_ws, "mission_execute", "mission_completed"),
])


# ── nothing lost, nothing repeated ────────────────────────────────────
@ROUTES
def test_events_emitted_during_the_replay_arrive_once(
    route: Any, kind: str, last: str,
) -> None:
    job = _job(kind=kind)
    _train(job, 1, 20)

    def emit_meanwhile(message: dict[str, Any]) -> None:
        if message.get("seq") == 5:
            job.emit({"type": "iter_started", "iter": 1})
            job.emit({"type": last})

    received = _open(job, route=route, on_message=emit_meanwhile)

    assert _seqs(received) == [ev["seq"] for ev in job.events]
    assert received[-1]["type"] == "terminal"


@ROUTES
def test_a_full_queue_is_made_good_from_the_job(
    route: Any, kind: str, last: str,
) -> None:
    """The link stalls for longer than the subscriber queue can absorb."""
    job = _job(kind=kind)
    job.emit({"type": "run_started"})

    def stall(message: dict[str, Any]) -> None:
        if message["type"] == "run_started":
            job.emit({"type": "iter_started", "iter": 0})
        elif message["type"] == "iter_started":
            for i in range(10_050):
                job.emit({"type": "log_line", "text": f"line {i}"})
            job.emit({"type": last})

    received = _open(job, route=route, on_message=stall)

    assert _seqs(received) == [ev["seq"] for ev in job.events]
    assert received[-1]["type"] == "terminal"


def test_an_event_queued_late_by_another_thread_arrives_once_in_order() -> None:
    """The stop and control routes emit from worker threads, where another
    event can reach the queue between the append and the put."""
    job = _job()
    job.emit({"type": "run_started"})
    late: list[dict[str, Any]] = []

    def overtake(message: dict[str, Any]) -> None:
        if message["type"] == "run_started":
            queue = job._subscribers[0]
            job.emit({"type": "run_control_updated"})
            late.append(queue.get_nowait())
            job.emit({"type": "iter_started", "iter": 0})
        elif message["type"] == "iter_started":
            job._subscribers[0].put_nowait(late.pop())
            job.emit({"type": "run_completed"})

    assert _seqs(_open(job, on_message=overtake)) == [1, 2, 3, 4]


@pytest.mark.parametrize("since", [0, 30])
def test_a_log_trimmed_while_it_is_read_loses_no_event(
    monkeypatch: pytest.MonkeyPatch, since: int,
) -> None:
    """The job may drop old log lines at any time, also from another thread
    in the middle of the snapshot. Typed events stay, at other positions."""
    job = _job()
    for n in range(20):
        for _ in range(9):
            job.emit({"type": "log_line", "text": str(n)})
        job.emit({"type": "iter_started", "iter": n})
    typed = [ev["seq"] for ev in job.events if ev["type"] != "log_line"]

    def trim() -> None:
        lines = [ev for ev in job.events if ev["type"] == "log_line"]
        job.events = [
            ev for ev in job.events
            if ev["type"] != "log_line" or ev["seq"] >= lines[-5]["seq"]
        ]

    def bisect_then_trim(*args: Any, **kwargs: Any) -> int:
        index = bisect_right(*args, **kwargs)
        trim()
        return index

    monkeypatch.setattr(event_stream, "bisect_right", bisect_then_trim)

    def live(message: dict[str, Any]) -> None:
        trim()
        if message.get("seq") == 200:
            for n in range(9):
                job.emit({"type": "log_line", "text": f"live {n}"})
            job.emit({"type": "run_completed"})

    seqs = _seqs(_open(job, since=since, on_message=live))

    assert seqs == sorted(set(seqs))
    assert [seq for seq in typed if seq > since] == [
        seq for seq in seqs if seq in typed
    ]
    assert seqs[-10:] == list(range(201, 211)), "a live event is missing"


def test_a_run_that_ends_during_the_replay_still_reports_terminal() -> None:
    job = _job()
    job.emit({"type": "run_stopped", "source": "user"})

    def finish(message: dict[str, Any]) -> None:
        if message["type"] == "run_stopped":
            job.status = "stopped"
            job.emit({"type": "log_line", "text": "bye"})

    received = _open(job, on_message=finish)

    assert _seqs(received) == [1, 2]
    assert received[-1] == {"type": "terminal", "status": "stopped"}


@pytest.mark.parametrize("cut_after", range(1, 12))
def test_resuming_after_a_cut_completes_the_replay(cut_after: int) -> None:
    job = _job("completed")
    _train(job, 8, 400)
    seen: list[dict[str, Any]] = []
    omitted = since = connections = 0

    def track(message: dict[str, Any]) -> None:
        nonlocal omitted, since, budget
        if message["type"] == "batch":
            seen.extend(message["events"])
            omitted += message["omitted"]
            since = message["seq"]
        budget -= 1
        if budget == 0:
            raise _Cut

    done = False
    while not done:
        connections += 1
        assert connections < 40, "the replay never finishes"
        budget = cut_after + 1  # `connected` is one of them
        received = _open(
            job, on_message=track, since=since, batch=True, thin=True,
        )
        done = received[-1]["type"] == "terminal"

    seqs = [ev["seq"] for ev in seen]
    assert seqs == sorted(set(seqs))
    assert len(seqs) + omitted == len(job.events)


def test_a_client_that_leaves_mid_replay_is_unsubscribed() -> None:
    job = _job()
    _train(job, 1, 10)

    def leave(message: dict[str, Any]) -> None:
        if message.get("seq") == 3:
            raise _Cut

    assert _seqs(_open(job, on_message=leave)) == [1, 2, 3]


# ── since ─────────────────────────────────────────────────────────────
def test_since_sends_only_newer_events_and_the_whole_gap() -> None:
    job = _job("completed")
    for n in range(1_000):
        job.emit({"type": "log_line", "text": str(n)})

    received = _open(job, since=300)

    assert received[0]["replay_count"] == 700
    assert "reset" not in received[0]
    assert _seqs(received) == list(range(301, 1_001))
    assert _seqs(_open(job, since=1_000)) == []


def test_since_ahead_of_the_job_starts_over() -> None:
    job = _job("completed")
    _train(job, 1, 5)

    received = _open(job, since=len(job.events) + 1, batch=True)

    assert received[0]["reset"] is True
    assert _seqs(received) == [ev["seq"] for ev in job.events]


@pytest.mark.parametrize("query", ["since=-1", "since=x", "batch=maybe"])
def test_malformed_parameters_are_refused(
    client: TestClient, query: str,
) -> None:
    with (
        pytest.raises(WebSocketDisconnect) as refused,
        client.websocket_connect(f"/ws/projects/p/runs/r/events?{query}"),
    ):
        pass
    assert refused.value.code == 1008


# ── wire format ───────────────────────────────────────────────────────
@ROUTES
def test_a_client_without_parameters_gets_one_object_per_event(
    route: Any, kind: str, last: str,
) -> None:
    job = _job("completed", kind)
    for n in range(250):
        job.emit({"type": "log_line", "text": f"é {n}"})
    _train(job, 1, 300)
    extra = {} if route is run_events_ws else {"kind": kind, "job_id": "r"}

    received = _open(job, route=route)

    replay = job.events[50:]
    assert received == [
        {
            "type": "connected", "status": "completed", **extra,
            "total_event_count": len(job.events), "replay_count": len(replay),
        },
        *replay,
        {"type": "terminal", "status": "completed"},
    ]


@ROUTES
def test_batches_carry_the_same_events_in_far_fewer_messages(
    route: Any, kind: str, last: str,
) -> None:
    job = _job("completed", kind)
    _train(job, 2, 1_500)

    plain = _open(job, route=route)
    batched = _open(job, route=route, batch=True)
    thinned = _open(job, route=route, batch=True, thin=True)

    assert _events(batched) == _events(plain)
    assert len(plain) == 3_066
    assert len(batched) == 18
    assert len(thinned) == 3


def test_nan_costs_one_event_and_not_its_batch() -> None:
    """`json.dumps` writes NaN, which `JSON.parse` refuses."""
    job = _job("completed")
    job.emit({"type": "iter_started", "iter": 0})
    job.emit({"type": "learning_vitals", "mean_reward": float("nan")})
    job.emit({"type": "iter_completed", "iter": 0})

    received = _open(job, batch=True)

    def browser_can_parse(message: dict[str, Any]) -> bool:
        try:
            json.dumps(message, allow_nan=False)
        except ValueError:
            return False
        return True

    assert _seqs(received) == [1, 2, 3]
    assert _seqs([m for m in received if browser_can_parse(m)]) == [1, 3]
    assert [m["seq"] for m in received if m["type"] == "batch"] == [3]


@pytest.mark.parametrize("batch", [False, True])
def test_a_long_replay_lets_other_requests_run(batch: bool) -> None:
    job = _job("completed")
    _train(job, 4, 1_500)
    turns = 0

    async def other_requests() -> None:
        nonlocal turns
        while True:
            turns += 1
            await asyncio.sleep(0)

    def start(message: dict[str, Any]) -> None:
        nonlocal task
        if message["type"] == "connected":
            task = asyncio.get_running_loop().create_task(other_requests())

    task: Any = None
    _open(job, on_message=start, batch=batch)
    assert turns > len(job.events) / 250


# ── thinning ──────────────────────────────────────────────────────────
def _page(events: list[dict[str, Any]]) -> dict[str, Any]:
    """What RunsTab.tsx reads from the two event types that are thinned."""
    vitals = [ev for ev in events if ev["type"] == "learning_vitals"]
    std = [v for v in vitals if isinstance(v.get("action_std"), float)]
    both = [v for v in std if isinstance(v.get("mean_reward"), float)]
    return {
        "last": vitals[-1:],
        "std_at_start": std[:1],
        "ratchet": both[-120:],
        "progress": {
            ev["iter"]: ev for ev in events
            if ev["type"] == "iter_progress" and "iter" in ev
        },
    }


def test_thinning_keeps_every_number_the_page_shows() -> None:
    job = _job()
    job.emit({"type": "learning_vitals", "mean_reward": None})
    _train(job, 5, 700)
    job.emit({"type": "metric_generated", "gen_id": "g"})
    job.emit({"type": "iter_progress", "pct": 3})  # mjlab sends no `iter`
    job.emit({"type": "learning_vitals", "action_std": None})

    kept, thinned = select_replay(job.events, thin=True, log_lines=200)

    assert _page(kept) == _page(job.events)
    bulk = ("learning_vitals", "iter_progress")
    assert [e for e in kept if e["type"] not in bulk] == [
        e for e in job.events if e["type"] not in bulk
    ]
    assert len(kept) < VITALS_WINDOW + 25
    assert sorted([e["seq"] for e in kept] + thinned) == [
        e["seq"] for e in job.events
    ]


def test_the_server_and_the_page_agree_on_what_is_left_out() -> None:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    job = _job()
    for row in contract["history"]:
        for n in range(row.pop("count", 1)):
            job.emit({
                key: value["from"] + value["step"] * n
                if isinstance(value, dict) else value
                for key, value in row.items()
            })
    left_out = [
        seq for first, last in contract["left_out"]
        for seq in range(first, last + 1)
    ]

    kept, thinned = select_replay(job.events, thin=True, log_lines=200)

    assert thinned == left_out
    assert kept == [ev for ev in job.events if ev["seq"] not in left_out]
    assert sorted({job.events[seq - 1]["type"] for seq in left_out}) == (
        contract["thinned_types"]
    )


@ROUTES
@pytest.mark.parametrize("since", [0, 7])
def test_a_type_the_rule_does_not_name_is_sent_in_full(
    route: Any, kind: str, last: str, since: int,
) -> None:
    job = _job("completed", kind)
    for n in range(400):
        for name in (
            "learning_vitals_v2", "iter_progress_detail", "iter_completed",
            "metric_generation_progress", "added_next_year", "",
        ):
            job.emit({
                "type": name, "iter": 0, "rl_iter": n, "pct": 1,
                "action_std": 1.0, "mean_reward": 1.0,
            })
    resume = {"since": since} if route is run_events_ws else {}

    received = _open(job, route=route, batch=True, thin=True, **resume)

    assert _events(received) == job.events[sum(resume.values()):]
    assert sum(m.get("omitted", 0) for m in received) == 0


@ROUTES
def test_when_thinning_fails_the_plain_history_still_arrives(
    route: Any, kind: str, last: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The socket ends, and the page then asks for the plain format."""
    def broken(events: Any, *, thin: bool, log_lines: int) -> Any:
        if thin:
            raise KeyError("iter")
        return select_replay(events, thin=thin, log_lines=log_lines)

    monkeypatch.setattr(event_stream, "select_replay", broken)
    job = _job("completed", kind)
    _train(job, 1, 300)

    with pytest.raises(KeyError):
        _open(job, route=route, batch=True, thin=True)

    assert _events(_open(job, route=route)) == job.events


def test_updates_a_browser_cannot_parse_do_not_use_up_the_window() -> None:
    job = _job()
    _train(job, 1, 300)
    readable = list(job.events)
    for _ in range(200):
        job.emit({
            "type": "learning_vitals", "action_std": 1.0,
            "mean_reward": float("nan"),
        })

    kept, thinned = select_replay(job.events, thin=True, log_lines=200)

    assert _page(kept) == _page(readable)
    assert len(kept) + len(thinned) == len(job.events)


def test_a_short_run_is_not_thinned() -> None:
    job = _job()
    _train(job, 1, 49)
    assert select_replay(job.events, thin=True, log_lines=200) == (
        job.events, [],
    )
