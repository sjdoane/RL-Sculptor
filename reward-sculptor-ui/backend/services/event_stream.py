"""Replay and live tail of one job's events over a WebSocket.

Shared by the run and mission event sockets. Without parameters the wire
format is one JSON object per event. A client can ask for more:

  - `since`: resume. Send only events with a higher `seq`.
  - `batch`: send `{"type": "batch", "seq", "events", "omitted"}` messages.
    `seq` is the last one the batch covers, and is what to resume from.
  - `thin`: leave out the older training updates that no panel reads.
    `omitted` counts them, so the log can say so.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import sys
from bisect import bisect_right
from collections.abc import Awaitable, Callable, Collection
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from backend.services.job_manager import Job

# A first connection shows a tail of the log; the file on disk has the rest.
# A resumed one has the lines before the gap, so it gets the whole gap up to
# a bound that keeps an hours-long absence from sending the entire log.
OPEN_LOG_LINES = 200
RESUME_LOG_LINES = 5_000
BATCH_SIZE = 200
# RunsTab.tsx::isRatcheting compares the two halves of the last 120 updates
# that carry both numbers. Thinning must leave all of them in place.
VITALS_WINDOW = 120


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _browser_can_parse(event: dict[str, Any]) -> bool:
    """A diverging run reports NaN, which is not JSON: the page drops it."""
    return all(
        not isinstance(v, float) or math.isfinite(v) for v in event.values()
    )


def select_replay(
    events: list[dict[str, Any]], *, thin: bool, log_lines: int,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Return the events to send, oldest first, and the `seq` of every
    training update left out. Only `learning_vitals` and `iter_progress`
    are ever thinned; log lines are cut to the newest `log_lines`.

    Kept for the page: the first update with an action std (where the
    exploration noise started), the newest one, the ratchet window, and the
    newest progress of each iteration. frontend/src/test/eventThinning.json
    has a worked example that both sides' tests check, and the page's tests
    compare every panel with and without the updates left out.
    """
    first_std = next(
        (
            ev for ev in events
            if ev.get("type") == "learning_vitals"
            and _is_number(ev.get("action_std"))
            and _browser_can_parse(ev)
        ),
        None,
    ) if thin else None
    kept: list[dict[str, Any]] = []
    thinned: list[int] = []
    window = 0
    have_newest = False
    progress_seen: set[Any] = set()
    for ev in reversed(events):
        kind = ev.get("type")
        if kind == "log_line":
            if log_lines <= 0:
                continue
            log_lines -= 1
        elif thin and kind == "learning_vitals":
            wanted = ev is first_std
            if window < VITALS_WINDOW and _browser_can_parse(ev):
                in_window = _is_number(ev.get("action_std")) and _is_number(
                    ev.get("mean_reward")
                )
                window += in_window
                wanted = wanted or in_window or not have_newest
                have_newest = True
            if not wanted:
                thinned.append(ev.get("seq", 0))
                continue
        elif thin and kind == "iter_progress":
            iteration = ev.get("iter")
            if not isinstance(iteration, (int, float)):
                iteration = None
            if iteration in progress_seen or not _browser_can_parse(ev):
                thinned.append(ev.get("seq", 0))
                continue
            progress_seen.add(iteration)
        kept.append(ev)
    kept.reverse()
    thinned.reverse()
    return kept, thinned


async def stream_job_events(
    websocket: WebSocket,
    job: Job,
    *,
    send_connected: Callable[..., Awaitable[None]],
    terminal_types: Collection[str],
    since: int = 0,
    batch: bool = False,
    thin: bool = False,
) -> None:
    """Send `connected`, the replay, then live events until the job ends.

    The socket must already be accepted. `send_connected(events)` writes the
    route's own first message; it gets `reset=True` when `since` was void.
    The subscription starts before the replay's snapshot is taken, so an
    event is in one of them or in both, and `seq` removes the second copy.
    """
    queue = job.subscribe()

    def backlog(
        after: int, log_lines: int,
    ) -> tuple[list[dict[str, Any]], list[int], int]:
        """What the job holds past `after`; replaces whatever is queued."""
        while not queue.empty():
            queue.get_nowait()
        # One read of `job.events`: `emit` runs in other threads as well and
        # may bind a shorter list, where the same index is another event.
        held = job.events
        start = bisect_right(
            held, after, key=lambda ev: ev.get("seq", 0),
        ) if after else 0
        snapshot = held[start:]
        kept, thinned = select_replay(
            snapshot, thin=thin, log_lines=log_lines,
        )
        upto = snapshot[-1].get("seq", after) if snapshot else after
        return kept, thinned, upto

    async def send(
        events: list[dict[str, Any]], thinned: list[int], upto: int,
    ) -> None:
        counted = 0
        for start in range(0, len(events) or bool(thinned), BATCH_SIZE):
            chunk = events[start : start + BATCH_SIZE]
            if batch:
                more = start + BATCH_SIZE < len(events)
                seq = chunk[-1].get("seq", 0) if more else upto
                # A cut connection resumes from `seq`, so each batch counts
                # only the updates left out of the range it covers.
                total = bisect_right(thinned, seq)
                texts = _encode_batch(seq, chunk, total - counted)
                counted = total
            else:
                texts = [_dumps(ev) for ev in chunk]
            for text in texts:
                await websocket.send_text(text)
            # A send does not yield while the socket keeps up, so a long
            # replay would hold up every other request.
            await asyncio.sleep(0)

    recv_task: asyncio.Task[None] | None = None
    try:
        # Ahead of the job means the number came from another one, such as
        # before a restart. Start over and tell the client to do the same.
        reset = since > job._seq_counter
        if reset:
            since = 0
        events, thinned, upto = backlog(
            since, RESUME_LOG_LINES if since else OPEN_LOG_LINES,
        )
        await send_connected(events, **({"reset": True} if reset else {}))
        await send(events, thinned, upto)

        recv_task = asyncio.create_task(drain_client(websocket))
        ended = job.status in ("completed", "errored", "stopped")
        while not (ended and queue.empty()):
            get_task = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait(
                {get_task, recv_task}, return_when=asyncio.FIRST_COMPLETED,
            )
            if recv_task in done:
                get_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await get_task
                return
            queued = [get_task.result()]
            while not queue.empty():
                queued.append(queue.get_nowait())
            events = [ev for ev in queued if ev.get("seq", 0) > upto]
            in_order = all(
                ev.get("seq", 0) == seq for seq, ev in enumerate(events, upto + 1)
            )
            if len(queued) < queue.maxsize and in_order:
                thinned = []
                upto += len(events)
            else:
                # `Job.emit` drops events for a full queue without a word, and
                # one from another thread can be queued after a newer one. The
                # job has them all, so read on from what was sent. All of it:
                # this client is still here and nothing tells it of a gap.
                events, thinned, upto = backlog(upto, sys.maxsize)
            await send(events, thinned, upto)
            ended = ended or any(
                ev.get("type") in terminal_types for ev in (*queued, *events)
            )
        await websocket.send_text(
            _dumps({"type": "terminal", "status": job.status})
        )
    except (WebSocketDisconnect, RuntimeError):
        pass  # The client went away.
    finally:
        job.unsubscribe(queue)
        if recv_task is not None:
            recv_task.cancel()
        with contextlib.suppress(Exception):
            await websocket.close()


def _dumps(message: dict[str, Any], *, allow_nan: bool = True) -> str:
    # The encoding of starlette's `WebSocket.send_json`.
    return json.dumps(
        message, separators=(",", ":"), ensure_ascii=False, allow_nan=allow_nan,
    )


def _encode_batch(
    seq: int, events: list[dict[str, Any]], omitted: int,
) -> list[str]:
    message = {"type": "batch", "seq": seq, "events": events, "omitted": omitted}
    try:
        return [_dumps(message, allow_nan=False)]
    except ValueError:
        # A browser cannot parse NaN. Sent alone, it loses that one event, as
        # it always has; inside a batch it would lose the others as well.
        return [*map(_dumps, events), _dumps({**message, "events": []})]


async def drain_client(ws: WebSocket) -> None:
    """Keep the receive side pumping so the client can disconnect cleanly.
    We don't expect any inbound messages — the WS is one-directional —
    but the server must still await `receive` to notice close frames."""
    try:
        while True:
            await ws.receive_text()
    except (WebSocketDisconnect, RuntimeError):
        return
